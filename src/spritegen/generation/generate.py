"""Erzeugt Sprites aus dem Snapshot eines Trainingslaufs (cDCGAN oder LoRA) und bringt sie auf die Referenzpalette.

Aufruf:
    generate --run gan-001                       500 Sprites je Klasse aus dem neuesten Snapshot
    generate --run lora-001 --step 3000 --per-class 200 --cfg 5
    generate --run lora-001 --step 1000 2000 4000 --per-class 200     mehrere Snapshots (Verlauf über das Training)
    generate --run gan-001 --all-snapshots --per-class 200

Ergebnis in `<Lauf>/generated/step_<Schritt>/`:
    roh/<klasse>/        Ausgabe des Modells auf 64×64 (LoRA: nach Raster-Snap), Farben unverändert
    snap/<klasse>/       dasselbe nach Palette-Snap auf die Referenzpalette der Klasse (so landet es im Spiel)
    meta.json            Einstellungen, Paletten-Treue der Rohausgabe, Pixelraster-Treue (LoRA), Erzeugungszeit je Sprite

Das Erzeugen ist reproduzierbar: das Startrauschen hängt nur von Seed und Klasse ab.

Form, Hintergrundfarbe und Referenz stehen in der Konfiguration des Laufs (`config.yaml`). Bei Waben (`shape: hex`) wird
alles außerhalb der Wabe auf die Hintergrundfarbe gesetzt, Palette und Farbabstand zählen nur Pixel innerhalb.
"""

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from spritegen.data.shape import cut_to_shape, scale_mask, sprite_mask
from spritegen.evaluation.palette import Palette, reference_palettes
from spritegen.generation.snap import grid_fidelity, grid_snap
from spritegen.models.diffusion import sd
from spritegen.models.gan.cdcgan import load_generator
from spritegen.training.common import pick_device
from spritegen.training.lora import load_lora_snapshot
from spritegen.training.runner import RunDir, RunState
from spritegen.utils.paths import project_path, runs_dir

SAMPLE_BATCH = 8
GAN_BATCH = 250
RAW_PIXELS = 4096  # Pixel je LoRA-Rohbild (512 px), die in die Paletten-Treue der Rohausgabe eingehen


def list_snapshots(run: RunDir) -> list[tuple[int, Path]]:
    return sorted((int(p.stem.split("_")[1]), p) for p in run.snapshots.glob("step_*.pt"))


def pick_snapshot(run: RunDir, step: int | None = None) -> tuple[int, Path]:
    found = list_snapshots(run)
    if not found:
        raise FileNotFoundError(f"Keine Snapshots in {run.snapshots}")
    if step is None:
        return found[-1]
    for number, path in found:
        if number == step:
            return number, path
    raise FileNotFoundError(f"Kein Snapshot für Schritt {step}, vorhanden: {[n for n, _ in found]}")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def generate_gan(snapshot: Path, per_class: int, seed: int, device: torch.device, palettes: dict[str, Palette],
                 shape: str = "square") -> tuple[dict, dict]:
    """Gibt (Sprites je Klasse [n, H, W, 3] uint8, Messwerte) zurück."""
    generator, snap = load_generator(snapshot, device)
    z_dim = snap["model"]["z_dim"]
    mask = sprite_mask(shape, snap["model"]["image_size"])
    generator(torch.zeros(2, z_dim, device=device), torch.zeros(2, dtype=torch.long, device=device))  # Aufwärmen, nicht gemessen
    sprites, raw_dist, seconds = {}, {}, 0.0
    for index, cls in enumerate(snap["classes"]):
        noise = torch.randn(per_class, z_dim, generator=torch.Generator().manual_seed(seed * 1_000_003 + index))
        _sync(device)
        start = time.perf_counter()
        parts = []
        for part in noise.split(GAN_BATCH):
            labels = torch.full((len(part),), index, dtype=torch.long, device=device)
            images = generator(part.to(device), labels).clamp(-1, 1)
            parts.append(((images + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        _sync(device)
        seconds += time.perf_counter() - start
        sprites[cls] = np.concatenate(parts)
        raw_dist[cls] = palettes[cls].distance(sprites[cls], mask=mask)
    return sprites, {"palette_dist_raw": raw_dist, "seconds": seconds, "tiles": per_class * len(snap["classes"])}


@torch.no_grad()
def generate_lora(snapshot: Path, per_class: int, seed: int, device: torch.device, palettes: dict[str, Palette],
                  steps: int | None = None, cfg_scale: float | None = None, negative: str | None = None,
                  shape: str = "square") -> tuple[dict, dict]:
    """Erzeugt mit SD 1.5 und LoRA (512 px) und bringt die Bilder per Raster-Snap auf Spritegröße."""
    c, snap = load_lora_snapshot(snapshot, device)
    model, defaults = snap["model"], snap["sample"]
    steps = steps or int(defaults["steps"])
    cfg_scale = float(defaults["cfg"] if cfg_scale is None else cfg_scale)
    negative = defaults["negative"] if negative is None else negative
    cell, dtype = int(model["upscale"]), sd.DTYPES[model["dtype"]]
    vae_factor = 2 ** (len(c.vae.config.block_out_channels) - 1)
    size = int(model.get("image_size", 64))
    side = size * cell // vae_factor
    cell_mask = sprite_mask(shape, size)
    mask = scale_mask(cell_mask, cell)  # die Wabe im 512-px-Bild
    classes = snap["classes"]
    cond_all = sd.encode_prompts(c, [snap["captions"][cls] for cls in classes], device)
    uncond = sd.encode_prompts(c, [negative], device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Aufwärmen (Kernel, cuDNN-Autotuning) zählt nicht zur gemessenen Erzeugungszeit
    warm = sd.sample_latents(c.unet, c.scheduler.config, cond_all[:1], uncond, 2, cfg_scale,
                             torch.zeros(1, 4, side, side, device=device), dtype)
    sd.decode_latents(c.vae, c.scaling, warm)
    sprites, raw_dist, fidelity, seconds = {}, {}, {}, 0.0
    for index, cls in enumerate(classes):
        noise = torch.randn(per_class, 4, side, side, generator=torch.Generator().manual_seed(seed * 1_000_003 + index))
        snapped, distances, grid = [], [], []
        for part in tqdm(noise.split(SAMPLE_BATCH), desc=f"{cls}", unit="Batch", leave=False):
            _sync(device)
            start = time.perf_counter()
            cond = cond_all[index:index + 1].expand(len(part), -1, -1)
            latents = sd.sample_latents(c.unet, c.scheduler.config, cond, uncond, steps, cfg_scale, part.to(device), dtype)
            images = sd.decode_latents(c.vae, c.scaling, latents)
            _sync(device)
            seconds += time.perf_counter() - start
            for image in images:
                distances.append(palettes[cls].distance(image, RAW_PIXELS, seed=len(distances), mask=mask))
                grid.append(grid_fidelity(image, cell, cell_mask))
                snapped.append(grid_snap(image, cell))
        sprites[cls] = np.stack(snapped)
        raw_dist[cls], fidelity[cls] = float(np.mean(distances)), float(np.mean(grid))
    return sprites, {"palette_dist_raw": raw_dist, "grid_fidelity": fidelity, "seconds": seconds, "tiles": per_class * len(classes),
                     "sampling": {"steps": steps, "cfg": cfg_scale, "negative": negative}}


def write_sprites(folder: Path, sprites: dict[str, np.ndarray]) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    for cls, images in sprites.items():
        target = folder / cls
        target.mkdir(parents=True, exist_ok=True)
        for i, image in enumerate(images):
            Image.fromarray(image).save(target / f"{cls}_{i + 1:04d}.png")


def generate_run(run: RunDir, step: int | None, per_class: int, seed: int, device: torch.device, reference: Path | None = None,
                 out: Path | None = None, **sampling) -> Path:
    state = RunState.load(run.state)
    cfg = yaml.safe_load(run.config.read_text(encoding="utf-8"))
    data = cfg.get("data") or {}
    shape, background = data.get("shape", "square"), tuple(data.get("background", (255, 0, 255)))
    reference = Path(reference) if reference else project_path(data["root"])
    number, snapshot = pick_snapshot(run, step)
    snap = torch.load(snapshot, map_location="cpu", weights_only=True)
    classes, size = snap["classes"], int(snap["model"].get("image_size", 64))
    mask = sprite_mask(shape, size)
    palettes = reference_palettes(reference, classes, mask)
    if state.task == "gan":
        raw, stats = generate_gan(snapshot, per_class, seed, device, palettes, shape)
    elif state.task == "lora":
        raw, stats = generate_lora(snapshot, per_class, seed, device, palettes, shape=shape, **sampling)
    else:
        raise ValueError(f"Unbekannte Aufgabe {state.task}")
    raw = {cls: cut_to_shape(images, mask, background) for cls, images in raw.items()}
    folder = out or run.path / "generated" / f"step_{number:08d}"
    write_sprites(folder / "roh", raw)
    write_sprites(folder / "snap", {cls: palettes[cls].snap(images, mask, background) for cls, images in raw.items()})
    meta = {"run": run.path.name, "task": state.task, "step": number, "seed": seed, "per_class": per_class,
            "classes": classes, "shape": shape, "palette_sizes": {cls: len(p) for cls, p in palettes.items()},
            "palette_dist_raw": stats["palette_dist_raw"], "grid_fidelity": stats.get("grid_fidelity"),
            "tiles": stats["tiles"], "seconds": stats["seconds"],
            "latency_ms": 1000 * stats["seconds"] / stats["tiles"], "sampling": stats.get("sampling"),
            "reference": str(reference), "created": datetime.now().isoformat(timespec="seconds")}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Name des Laufs")
    ap.add_argument("--step", type=int, nargs="+", help="Snapshot-Schritt(e), Standard der neueste")
    ap.add_argument("--all-snapshots", action="store_true", help="alle Snapshots des Laufs nacheinander")
    ap.add_argument("--per-class", type=int, default=500, help="Sprites je Klasse (Richtwert im Design: 500)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, help="LoRA: Entrauschungsschritte, Standard aus dem Snapshot")
    ap.add_argument("--cfg", type=float, help="LoRA: Guidance-Stärke, Standard aus dem Snapshot")
    ap.add_argument("--negative", help="LoRA: Negativprompt, Standard aus dem Snapshot")
    ap.add_argument("--reference", type=Path, help="Ordner mit den Referenzsprites je Klasse, Standard der Trainingsordner des Laufs")
    ap.add_argument("--out", type=Path, help="Zielordner, Standard <Lauf>/generated/step_<Schritt>")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    run = RunDir((args.runs_dir or runs_dir()) / args.run)
    if not run.state.exists():
        print(f"Lauf {args.run} nicht gefunden in {run.path.parent}", file=sys.stderr)
        return 2
    sampling = {"steps": args.steps, "cfg_scale": args.cfg, "negative": args.negative}  # nur das LoRA nutzt sie
    steps = [n for n, _ in list_snapshots(run)] if args.all_snapshots else (args.step or [None])
    if args.out and len(steps) > 1:
        print("--out geht nur mit einem Snapshot.", file=sys.stderr)
        return 2
    for step in steps:
        try:
            folder = generate_run(run, step, args.per_class, args.seed, pick_device(args.device), args.reference, args.out,
                                  **sampling)
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            print(f"FEHLER {error}", file=sys.stderr)
            return 3
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        raw = ", ".join(f"{cls} {value:.2f}" for cls, value in meta["palette_dist_raw"].items())
        print(f"{meta['tiles']} Sprites aus Schritt {meta['step']} nach {folder}")
        print(f"Farbabstand der Rohausgabe zur Palette (CIELAB): {raw}")
        if meta.get("grid_fidelity"):
            print("Pixelraster-Treue der Rohausgabe (1 = jeder Block einfarbig): "
                  + ", ".join(f"{cls} {value:.3f}" for cls, value in meta["grid_fidelity"].items()))
        print(f"Erzeugungszeit {meta['latency_ms']:.1f} ms je Sprite")
    return 0


if __name__ == "__main__":
    sys.exit(main())
