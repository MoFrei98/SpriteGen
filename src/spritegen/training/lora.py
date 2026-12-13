"""Training eines LoRA auf Stable Diffusion 1.5 (UNet-Aufmerksamkeitsschichten) mit Pause und Fortsetzen.

Die 64×64-Sprites werden mit Nearest auf 512 px vergrößert (8 px je Sprite-Pixel) und einmal mit dem VAE in Latents
umgerechnet (Cache auf der Platte, gilt für alle Läufe mit denselben Bildern). Jede Klasse hat einen festen Prompt,
trainiert wird die übliche Rauschvorhersage. Batch, Rauschen und Zeitschritt hängen nur von (Seed, Schritt) ab, ein
fortgesetzter Lauf ist deshalb von einem ununterbrochenen nicht zu unterscheiden.

Aufruf:
    train-lora --run lora-001                      neuer Lauf, oder Fortsetzen, falls der Lauf-Ordner schon existiert
    train-lora --run lora-001 --stop-after 500     nach 500 Schritten dieser Sitzung pausieren
    train-lora --run lora-001 --steps 8000         Gesamtzahl der Schritte ändern
Pausieren: Strg+C, oder in einem zweiten Terminal `runs pause lora-001`.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from spritegen.data.loading import load_arrays
from spritegen.generation.snap import grid_snap
from spritegen.models.diffusion import sd
from spritegen.models.diffusion.sd import Components, load_sd15
from spritegen.training.common import BatchSampler, pick_device, read_file_list, save_sheet
from spritegen.training.protocol import data_digest
from spritegen.training.runner import (
    RunDir,
    RunLocked,
    RunSettings,
    TrainingDiverged,
    atomic_torch_save,
    atomic_write_text,
    run_training,
)
from spritegen.utils.config import load_config
from spritegen.utils.paths import ml_root, runs_dir

SAMPLE_BATCH = 8
ENCODE_BATCH = 16


class LoraTask:
    def __init__(self, cfg: dict, images: torch.Tensor, labels: torch.Tensor, device: torch.device,
                 cache_dir: Path | None = None, components: Components | None = None):
        self.cfg = cfg
        self.device = device
        self._images, self._labels = images, labels
        self.classes = list(cfg["data"]["classes"])
        self.cache_dir = cache_dir
        self.components = components

    def setup(self) -> None:
        model, train, sample = self.cfg["model"], self.cfg["train"], self.cfg["sample"]
        self.seed = int(train["seed"])
        torch.manual_seed(self.seed)  # Startwerte der LoRA-Matrizen; beim Fortsetzen überschreibt der Checkpoint sie
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        c = self.components or load_sd15(model["base"], sd.DTYPES[model["dtype"]], sd.DTYPES[model["vae_dtype"]])
        c.to(self.device)
        self.c = c
        self.dtype = next(c.unet.parameters()).dtype
        if c.scheduler.config.prediction_type != "epsilon":
            raise ValueError(f"Nur die Rauschvorhersage (epsilon) ist umgesetzt, nicht {c.scheduler.config.prediction_type}")
        captions = self.cfg["captions"]
        missing = [cls for cls in self.classes if cls not in captions]
        if missing:
            raise ValueError(f"Für die Klassen {missing} fehlt ein Prompt unter `captions`")

        c.vae.requires_grad_(False)
        c.text_encoder.requires_grad_(False)
        self.text = sd.encode_prompts(c, [captions[cls] for cls in self.classes], self.device)
        self.uncond = sd.encode_prompts(c, [sample["negative"]], self.device)
        self.params = sd.add_lora(c.unet, model)
        self.opt = torch.optim.AdamW(self.params, lr=float(train["lr"]), weight_decay=float(train["weight_decay"]))
        self.batch_size = int(train["batch_size"])
        self.warmup = int(train["warmup_steps"])
        self.max_grad_norm = float(train["max_grad_norm"])

        self.mean, self.std = self._latents()
        self.labels = self._labels.to(self.device)
        self.sampler = BatchSampler(self._labels, self.batch_size, self.seed, bool(train["class_balanced"]), len(self.classes))
        self.present = self.sampler.present

    # --- Latents: einmal rechnen, dann von der Platte -----------------------------------------------------------------
    def _latents(self) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.cfg["model"]
        pixels = ((self._images + 1) * 127.5).round().to(torch.uint8)
        key = hashlib.sha256(pixels.numpy().tobytes())
        key.update(f"{model['base']}|{model['upscale']}|{model['vae_dtype']}".encode())
        path = self.cache_dir / f"latents_{key.hexdigest()[:20]}.pt" if self.cache_dir else None
        if path is not None and path.exists():
            try:
                cached = torch.load(path, map_location="cpu", weights_only=True)
                if len(cached["mean"]) == len(pixels):
                    return cached["mean"].to(self.device), cached["std"].to(self.device)
            except Exception:  # noqa: BLE001  (beschädigte Cache-Datei: neu rechnen)
                pass
        means, stds = [], []
        for part in tqdm(pixels.split(ENCODE_BATCH), desc="Latents berechnen", unit="Batch", leave=False):
            images = sd.upscale(part.float() / 127.5 - 1, int(model["upscale"])).to(self.device)
            mean, std = sd.encode_latents(self.c.vae, images)
            means.append(mean.half().cpu())
            stds.append(std.half().cpu())
        mean, std = torch.cat(means), torch.cat(stds)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_torch_save({"mean": mean, "std": std}, path)
        return mean.to(self.device), std.to(self.device)

    # --- Training ---------------------------------------------------------------------------------------------------
    def _lr(self, step: int) -> float:
        base = float(self.cfg["train"]["lr"])
        return base * min(1.0, (step + 1) / self.warmup) if self.warmup > 0 else base

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda" and self.dtype != torch.float32)

    def step(self, step: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + step)
        index = self.sampler.indices(step)
        shape = (len(index), *self.mean.shape[1:])
        vae_noise = torch.randn(shape, generator=gen).to(self.device)
        noise = torch.randn(shape, generator=gen).to(self.device)
        t = torch.randint(0, self.c.scheduler.config.num_train_timesteps, (len(index),), generator=gen).to(self.device)

        index = index.to(self.device)
        latents = (self.mean[index].float() + self.std[index].float() * vae_noise) * self.c.scaling
        noisy = self.c.scheduler.add_noise(latents, noise, t)
        cond = self.text[self.labels[index]]
        with self._autocast():
            pred = self.c.unet(noisy.to(self.dtype), t, encoder_hidden_states=cond.to(self.dtype)).sample
        loss = F.mse_loss(pred.float(), noise)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        for group in self.opt.param_groups:
            group["lr"] = self._lr(step)
        self.opt.step()
        return {"loss": loss.detach(), "grad_norm": grad_norm.detach()}

    # --- Zustand, Beispiele, Auswertung -----------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"lora": sd.lora_state(self.c.unet), "opt": self.opt.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        sd.load_lora_state(self.c.unet, state["lora"])
        self.opt.load_state_dict(state["opt"])

    @torch.no_grad()
    def save_samples(self, directory: Path, step: int) -> None:
        """Beispiele je Klasse mit festem Startrauschen, auf das Pixelraster zurückgerechnet (Median je 8×8-Block)."""
        sample, cell = self.cfg["sample"], int(self.cfg["model"]["upscale"])
        per_class = int(sample["per_class"])
        cond = self.text[self.present.to(self.device).repeat_interleave(per_class)]
        noise = torch.randn((len(cond), *self.mean.shape[1:]), generator=torch.Generator().manual_seed(1234)).to(self.device)
        self._free_cache()  # Erzeugen braucht zusätzlichen Speicher, auf einer fast vollen Karte lagert Windows sonst aus
        try:
            images = []
            for cond_part, noise_part in zip(cond.split(SAMPLE_BATCH), noise.split(SAMPLE_BATCH)):
                latents = sd.sample_latents(self.c.unet, self.c.scheduler.config, cond_part, self.uncond, int(sample["steps"]),
                                            float(sample["cfg"]), noise_part, self.dtype)
                images.append(sd.decode_latents(self.c.vae, self.c.scaling, latents))
        finally:
            self._free_cache()  # sonst bleibt der Speicher des Erzeugens für das Training reserviert
        tiles = np.stack([grid_snap(image, cell) for image in np.concatenate(images)])
        save_sheet(tiles, len(self.present), per_class, directory / f"step_{step:08d}.png")

    def _free_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def snapshot(self) -> dict:
        model = self.cfg["model"]
        keys = ("base", "rank", "alpha", "target_modules", "upscale", "dtype", "vae_dtype")
        meta = {k: model[k] for k in keys} | {"image_size": int(self.cfg["data"]["image_size"])}
        return {"lora": sd.lora_state(self.c.unet), "model": meta, "classes": self.classes,
                "captions": {cls: self.cfg["captions"][cls] for cls in self.classes}, "sample": dict(self.cfg["sample"])}

    def param_counts(self) -> dict[str, int]:
        count = lambda module: sum(p.numel() for p in module.parameters())
        return {"trainable": sum(p.numel() for p in self.params), "unet": count(self.c.unet), "vae": count(self.c.vae),
                "text_encoder": count(self.c.text_encoder)}


def load_lora_snapshot(path: str | Path, device: str | torch.device = "cpu", components: Components | None = None):
    """Baut SD 1.5 mit dem trainierten LoRA aus einem Snapshot (`snapshots/step_*.pt`) für Erzeugen und Auswertung."""
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    model = snapshot["model"]
    c = components or load_sd15(model["base"], sd.DTYPES[model["dtype"]], sd.DTYPES[model["vae_dtype"]])
    c.to(torch.device(device))
    sd.add_lora(c.unet, model)
    sd.load_lora_state(c.unet, snapshot["lora"])
    return c, snapshot


def resolve_config(config_path: Path, data_config_path: Path, run: RunDir, steps: int | None) -> tuple[dict, bool]:
    """Konfiguration eines neuen Laufs aus lora.yaml und data.yaml, oder die gespeicherte eines bestehenden Laufs."""
    if run.config.exists():
        cfg, resumed = yaml.safe_load(run.config.read_text(encoding="utf-8")), True
    else:
        cfg, data = load_config(config_path), load_config(data_config_path)
        cfg["data"]["classes"] = cfg["data"].get("classes") or data["classes"]
        cfg["data"]["image_size"] = cfg["data"].get("image_size") or data["image_size"]
        cfg["data"]["background"] = data["background"]
        cfg["data"]["augment_classes"] = data["augment_classes"]
        resumed = False
    if steps:
        cfg["train"]["total_steps"] = steps
    return cfg, resumed


def build_task(cfg: dict, device: torch.device, cache_dir: Path | None = None) -> LoraTask:
    data = cfg["data"]
    images, labels = load_arrays(
        data["root"], data["classes"], data["image_size"], tuple(data["background"]),
        data["augment_classes"], read_file_list(data.get("file_list")), data.get("shape", "square"),
    )
    return LoraTask(cfg, images, labels, device, cache_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Name des Laufs (Ordner unter <ml_root>/runs)")
    ap.add_argument("--config", type=Path, default=Path("configs/lora.yaml"))
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--steps", type=int, help="Gesamtzahl der Schritte überschreiben")
    ap.add_argument("--stop-after", type=int, help="nach so vielen Schritten dieser Sitzung pausieren")
    ap.add_argument("--device", default="auto", help="auto, cuda oder cpu")
    ap.add_argument("--runs-dir", type=Path, help="Ordner der Läufe, Standard <ml_root>/runs")
    ap.add_argument("--latent-cache", type=Path, help="Ordner des Latent-Caches, Standard <ml_root>/latent-cache")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace", line_buffering=True)

    run = RunDir((args.runs_dir or runs_dir()) / args.run)
    run.make()
    cfg, resumed = resolve_config(args.config, args.data_config, run, args.steps)
    device = pick_device(args.device)

    task = build_task(cfg, device, args.latent_cache or ml_root() / "latent-cache")
    counts = {c: int((task._labels == i).sum()) for i, c in enumerate(cfg["data"]["classes"]) if (task._labels == i).any()}
    if resumed and cfg.get("data_counts") not in (None, counts):
        print(f"WARNUNG: Die Trainingsdaten haben sich seit dem Start des Laufs geändert ({cfg['data_counts']} gegen {counts}).")
    cfg["data_counts"] = counts
    atomic_write_text(run.config, yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    print(f"Lauf {run.path}\nGerät {device}, Daten {counts}")
    print("Pausieren: Strg+C, oder in einem zweiten Terminal `runs pause " + args.run + "`. Derselbe Befehl setzt fort.")
    try:
        run_training(task, run.path, RunSettings(total_steps=int(cfg["train"]["total_steps"]), **cfg.get("runner", {})),
                     task_name="lora", stop_after=args.stop_after,
                     protocol={"data": data_digest(cfg["data"]["root"], cfg["data"]["classes"], read_file_list(cfg["data"].get("file_list")))})
    except TrainingDiverged:
        return 3
    except RunLocked as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 4
    except RuntimeError as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 5
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
