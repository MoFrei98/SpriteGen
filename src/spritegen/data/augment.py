"""Klassenabhängige Augmentation: nur Spiegelungen und Drehungen, die die Form erhalten, nur für richtungsneutrale Klassen."""

import argparse
from pathlib import Path

from PIL import Image

from spritegen.data.dataset import IMAGE_SUFFIXES
from spritegen.utils.config import load_config

ROTATIONS = (
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
)
# Eine Wabe mit Spitze oben (hexify) bilden nur diese auf sich selbst ab. Eine 90°-Drehung machte aus der Spitze eine
# flache Oberkante, und der Inhalt dafür fehlt in den abgeschnittenen Ecken.
HEX_SYMMETRIES = (
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.ROTATE_180,
)
SHAPES = ("square", "hex")


def dihedral_variants(image: Image.Image) -> list[Image.Image]:
    """Die 8 Varianten aus Spiegelung und 90°-Drehung, das Original zuerst."""
    variants = []
    for base in (image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
        variants.append(base)
        variants.extend(base.transpose(rotation) for rotation in ROTATIONS)
    return variants


def shape_variants(image: Image.Image, shape: str = "square") -> list[Image.Image]:
    """Die Varianten, die die Form des Sprites erhalten, das Original zuerst: 8 beim Quadrat, 4 bei der Wabe."""
    if shape == "square":
        return dihedral_variants(image)
    if shape == "hex":
        return [image, *(image.transpose(t) for t in HEX_SYMMETRIES)]
    raise ValueError(f"unbekannte Form {shape!r}, erlaubt sind {SHAPES}")


def unique_variants(image: Image.Image, shape: str = "square") -> list[Image.Image]:
    """Wie `shape_variants`, aber ohne exakte Duplikate (symmetrische Tiles ergeben weniger)."""
    seen, unique = set(), []
    for variant in shape_variants(image, shape):
        key = variant.tobytes()
        if key not in seen:
            seen.add(key)
            unique.append(variant)
    return unique


def augment_class(src_dir: Path, dst_dir: Path, augment: bool) -> int:
    """Schreibt die Tiles einer Klasse nach `dst_dir`, bei `augment` mit allen Varianten."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in sorted(src_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = Image.open(path).convert("RGBA")
        for k, variant in enumerate(unique_variants(image) if augment else [image]):
            variant.save(dst_dir / f"{path.stem}_v{k}.png")
            written += 1
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    args = ap.parse_args()

    config = load_config(args.config)
    src_root, dst_root = Path(config["processed_dir"]), Path(config["augmented_dir"])
    for name in config["classes"]:
        if not (src_root / name).is_dir():
            print(f"{name}: kein Ordner in {src_root}, übersprungen")
            continue
        written = augment_class(src_root / name, dst_root / name, name in config["augment_classes"])
        print(f"{name}: {written} Tiles -> {dst_root / name}")


if __name__ == "__main__":
    main()
