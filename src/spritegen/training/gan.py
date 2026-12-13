"""Training des cDCGAN (Hinge-Loss, DiffAugment, Spectral Norm, EMA-Generator) mit Pause und Fortsetzen.

Aufruf:
    train-gan --run gan-001                 neuer Lauf, oder Fortsetzen, falls der Lauf-Ordner schon existiert
    train-gan --run gan-001 --stop-after 5000    nach 5000 Schritten dieser Sitzung pausieren
    train-gan --run gan-001 --steps 200000       Gesamtzahl der Schritte ändern (z. B. verlängern)
Pausieren: Strg+C, oder in einem zweiten Terminal `runs pause gan-001`.
"""

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from spritegen.data.loading import load_arrays
from spritegen.models.gan.cdcgan import Discriminator, Generator
from spritegen.models.gan.diffaugment import diff_augment
from spritegen.training.common import BatchSampler, pick_device, read_file_list, save_sheet
from spritegen.training.protocol import data_digest
from spritegen.training.runner import (
    RunDir,
    RunLocked,
    RunSettings,
    TrainingDiverged,
    atomic_write_text,
    run_training,
)
from spritegen.utils.config import load_config
from spritegen.utils.paths import runs_dir

SAMPLES_PER_CLASS = 8


class GanTask:
    def __init__(self, cfg: dict, images: torch.Tensor, labels: torch.Tensor, device: torch.device):
        self.cfg = cfg
        self.device = device
        self._images, self._labels = images, labels
        self.classes = list(cfg["data"]["classes"])

    def setup(self) -> None:
        model, train = self.cfg["model"], self.cfg["train"]
        self.seed = int(train["seed"])
        torch.manual_seed(self.seed)  # Startgewichte; beim Fortsetzen überschreibt der Checkpoint den Zufallszustand
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
        size, z_dim, base = int(model["image_size"]), int(model["z_dim"]), int(model["base_channels"])
        n_classes = len(self.classes)
        self.G = Generator(n_classes, size, z_dim, base).to(self.device)
        self.D = Discriminator(n_classes, size, base).to(self.device)
        self.G_ema = copy.deepcopy(self.G).eval().requires_grad_(False)
        betas = tuple(train["betas"])
        self.opt_g = torch.optim.Adam(self.G.parameters(), float(train["lr_g"]), betas=betas)
        self.opt_d = torch.optim.Adam(self.D.parameters(), float(train["lr_d"]), betas=betas)
        self.batch_size = int(train["batch_size"])
        self.ema_decay = float(train["ema_decay"])
        self.policy = tuple(train["diffaug"]["policy"])
        self.prob = float(train["diffaug"]["prob"])
        self.z_dim, self.size, self.base = z_dim, size, base

        self.images, self.labels = self._images.to(self.device), self._labels.to(self.device)
        self.sampler = BatchSampler(self._labels, self.batch_size, self.seed, bool(train["class_balanced"]), n_classes)
        self.present = self.sampler.present

        fixed = torch.Generator().manual_seed(12345)
        self.fixed_z = torch.randn(len(self.present) * SAMPLES_PER_CLASS, z_dim, generator=fixed).to(self.device)
        self.fixed_y = self.present.repeat_interleave(SAMPLES_PER_CLASS).to(self.device)

    def _batch_indices(self, step: int) -> torch.Tensor:
        return self.sampler.indices(step).to(self.device)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        return diff_augment(x, self.policy, self.prob)

    def step(self, step: int) -> dict[str, torch.Tensor]:
        index = self._batch_indices(step)
        real, labels = self.images[index], self.labels[index]
        z = torch.randn(self.batch_size, self.z_dim, device=self.device)
        fake = self.G(z, labels)

        self.opt_d.zero_grad(set_to_none=True)
        d_real = self.D(self._augment(real), labels)
        d_fake = self.D(self._augment(fake.detach()), labels)
        loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
        loss_d.backward()
        self.opt_d.step()

        self.opt_g.zero_grad(set_to_none=True)
        loss_g = -self.D(self._augment(fake), labels).mean()
        loss_g.backward()
        self.opt_g.step()

        self._update_ema(step)
        return {"loss_d": loss_d.detach(), "loss_g": loss_g.detach(), "d_real": d_real.detach().mean(), "d_fake": d_fake.detach().mean()}

    @torch.no_grad()
    def _update_ema(self, step: int) -> None:
        decay = min(self.ema_decay, (1 + step) / (10 + step))
        for ema, p in zip(self.G_ema.parameters(), self.G.parameters()):
            ema.lerp_(p, 1 - decay)
        for ema, b in zip(self.G_ema.buffers(), self.G.buffers()):
            ema.copy_(b)

    # --- Zustand, Beispiele, Auswertung ----------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"G": self.G.state_dict(), "D": self.D.state_dict(), "G_ema": self.G_ema.state_dict(),
                "opt_g": self.opt_g.state_dict(), "opt_d": self.opt_d.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])
        self.G_ema.load_state_dict(state["G_ema"])
        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])

    @torch.no_grad()
    def save_samples(self, directory: Path, step: int) -> None:
        images = self.G_ema(self.fixed_z, self.fixed_y).clamp(-1, 1)
        tiles = ((images + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        save_sheet(tiles, len(self.present), SAMPLES_PER_CLASS, directory / f"step_{step:08d}.png")

    def snapshot(self) -> dict:
        return {"generator": self.G_ema.state_dict(), "classes": self.classes,
                "model": {"image_size": self.size, "z_dim": self.z_dim, "base_channels": self.base}}

    def param_counts(self) -> dict[str, int]:
        g = sum(p.numel() for p in self.G.parameters())
        d = sum(p.numel() for p in self.D.parameters())
        return {"generator": g, "discriminator": d, "trainable": g + d}


def resolve_config(config_path: Path, data_config_path: Path, run: RunDir, steps: int | None) -> tuple[dict, bool]:
    """Konfiguration eines neuen Laufs aus gan.yaml und data.yaml, oder die gespeicherte eines bestehenden Laufs."""
    if run.config.exists():
        cfg, resumed = yaml.safe_load(run.config.read_text(encoding="utf-8")), True
    else:
        cfg, data = load_config(config_path), load_config(data_config_path)
        cfg["data"]["classes"] = cfg["data"].get("classes") or data["classes"]
        cfg["data"]["background"] = data["background"]
        cfg["data"]["augment_classes"] = data["augment_classes"]
        cfg["model"]["image_size"] = cfg["model"].get("image_size") or data["image_size"]
        resumed = False
    if steps:
        cfg["train"]["total_steps"] = steps
    return cfg, resumed


def build_task(cfg: dict, device: torch.device) -> GanTask:
    data = cfg["data"]
    images, labels = load_arrays(
        data["root"], data["classes"], cfg["model"]["image_size"], tuple(data["background"]),
        data["augment_classes"], read_file_list(data.get("file_list")), data.get("shape", "square"),
    )
    return GanTask(cfg, images, labels, device)


def settings_from(cfg: dict) -> RunSettings:
    return RunSettings(total_steps=int(cfg["train"]["total_steps"]), **cfg.get("runner", {}))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Name des Laufs (Ordner unter <ml_root>/runs)")
    ap.add_argument("--config", type=Path, default=Path("configs/gan.yaml"))
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--steps", type=int, help="Gesamtzahl der Schritte überschreiben")
    ap.add_argument("--stop-after", type=int, help="nach so vielen Schritten dieser Sitzung pausieren")
    ap.add_argument("--device", default="auto", help="auto, cuda oder cpu")
    ap.add_argument("--runs-dir", type=Path, help="Ordner der Läufe, Standard <ml_root>/runs")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace", line_buffering=True)

    run = RunDir((args.runs_dir or runs_dir()) / args.run)
    run.make()
    cfg, resumed = resolve_config(args.config, args.data_config, run, args.steps)
    device = pick_device(args.device)

    task = build_task(cfg, device)
    counts = {c: int((task._labels == i).sum()) for i, c in enumerate(cfg["data"]["classes"]) if (task._labels == i).any()}
    if resumed and cfg.get("data_counts") not in (None, counts):
        print(f"WARNUNG: Die Trainingsdaten haben sich seit dem Start des Laufs geändert ({cfg['data_counts']} gegen {counts}).")
    cfg["data_counts"] = counts
    atomic_write_text(run.config, yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    print(f"Lauf {run.path}\nGerät {device}, Daten {counts}")
    print("Pausieren: Strg+C, oder in einem zweiten Terminal `runs pause " + args.run + "`. Derselbe Befehl setzt fort.")
    try:
        run_training(task, run.path, settings_from(cfg), task_name="gan", stop_after=args.stop_after,
                     protocol={"data": data_digest(cfg["data"]["root"], cfg["data"]["classes"], read_file_list(cfg["data"].get("file_list")))})
    except TrainingDiverged:
        return 3
    except RunLocked as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
