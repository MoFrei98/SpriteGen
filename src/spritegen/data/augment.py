"""Augmentiert Hex-Tile-Sprites entlang ihrer 6-zähligen Rotationssymmetrie."""

from pathlib import Path

from PIL import Image

from spritegen.data.dataset import IMAGE_SUFFIXES

HEX_ROTATIONS = (0, 60, 120, 180, 240, 300)


def augment_hex_rotations(src_dir: str | Path, dst_dir: str | Path) -> None:
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(src_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image = Image.open(path).convert("RGBA")
        for angle in HEX_ROTATIONS:
            rotated = image.rotate(-angle, resample=Image.BICUBIC, expand=False)
            rotated.save(dst_dir / f"{path.stem}_rot{angle}{path.suffix}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_dir")
    parser.add_argument("dst_dir")
    args = parser.parse_args()
    augment_hex_rotations(args.src_dir, args.dst_dir)
