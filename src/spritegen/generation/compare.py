"""Gegenüberstellung echter und erzeugter Sprites auf einem Bogen: je Klasse eine Zeile echt, dann je Modell eine Zeile.

Aufruf:
    compare-runs --gan gan-001 --lora lora-001             nach `generate` für beide Läufe
    compare-runs --gan gan-001 --stage roh --per-class 12
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from spritegen.utils.paths import project_path, runs_dir

LABEL_WIDTH = 120


def newest_generated(run_dir: Path, stage: str) -> Path:
    found = sorted((run_dir / "generated").glob("step_*"))
    if not found:
        raise FileNotFoundError(f"{run_dir.name} hat noch keine erzeugten Sprites, zuerst `generate --run {run_dir.name}` ausführen")
    return found[-1] / stage


def pick(folder: Path, count: int, seed: int | None = None) -> list[np.ndarray]:
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"Keine PNG-Dateien in {folder}")
    chosen = random.Random(seed).sample(paths, min(count, len(paths))) if seed is not None else paths[:count]
    return [np.asarray(Image.open(p).convert("RGB")) for p in chosen]


def comparison_sheet(blocks: list[tuple[str, list[np.ndarray]]], path: Path, scale: int = 2, gap: int = 3) -> None:
    """Zeilen aus (Beschriftung, Sprites). Jede Zeile bekommt links ihre Beschriftung."""
    size = blocks[0][1][0].shape[0] * scale
    width = LABEL_WIDTH + max(len(s) for _, s in blocks) * (size + gap) + gap
    sheet = Image.new("RGB", (width, len(blocks) * (size + gap) + gap), (252, 252, 251))
    draw = ImageDraw.Draw(sheet)
    for row, (label, sprites) in enumerate(blocks):
        y = gap + row * (size + gap)
        draw.text((6, y + size // 2 - 5), label, fill=(11, 11, 11))
        for col, sprite in enumerate(sprites):
            tile = Image.fromarray(sprite).resize((size, size), Image.NEAREST)
            sheet.paste(tile, (LABEL_WIDTH + gap + col * (size + gap), y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def default_real(run_dir: Path) -> Path:
    """Die echten Vergleichssprites liegen neben dem Trainingsordner des Laufs: <root>/../val."""
    config = run_dir / "config.yaml"
    if config.is_file():
        root = (yaml.safe_load(config.read_text(encoding="utf-8")).get("data") or {}).get("root")
        if root and (project_path(root).parent / "val").is_dir():
            return project_path(root).parent / "val"
    return Path("data/sdxl3_hex/val")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gan", help="Name des GAN-Laufs")
    ap.add_argument("--lora", help="Name des LoRA-Laufs")
    ap.add_argument("--stage", choices=("snap", "roh"), default="snap", help="nach Palette-Snap (Standard) oder Rohausgabe")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--real", type=Path, help="Ordner mit echten Sprites je Klasse, Standard der Validierungsordner zum Training des Laufs")
    ap.add_argument("--classes", nargs="+", default=["wiese", "wald", "feld"])
    ap.add_argument("--seed", type=int, default=0, help="Auswahl der echten Beispiele")
    ap.add_argument("--out", type=Path, default=Path("outputs/compare/vergleich.png"))
    ap.add_argument("--runs-dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")
    root = args.runs_dir or runs_dir()
    models = [(label, name) for label, name in (("cDCGAN", args.gan), ("LoRA", args.lora)) if name]
    if not models:
        print("Mindestens --gan oder --lora angeben.", file=sys.stderr)
        return 2
    try:
        real = args.real or default_real(root / models[0][1])
        blocks = []
        for cls in args.classes:
            blocks.append((f"{cls.capitalize()}: echt", pick(real / cls, args.per_class, args.seed)))
            for label, name in models:
                blocks.append((f"{cls.capitalize()}: {label}", pick(newest_generated(root / name, args.stage) / cls, args.per_class)))
    except FileNotFoundError as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 3
    comparison_sheet(blocks, args.out)
    print(f"Vergleichsbogen: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
