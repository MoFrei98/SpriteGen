import math

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from spritegen.data import hexify
from spritegen.data.augment import unique_variants
from spritegen.data.hexify import WIDTH_PER_HEIGHT, apply_hex, hex_mask, outside_pixels
from spritegen.data.loading import load_arrays

BACKGROUND = (255, 0, 255)
CLASSES = ["wiese", "wald"]


def unity_signed_distance(x: float, y: float, height: float) -> float:
    """HexGeometry.SignedDistance aus DorfGen: Abstand zum Rand der Wabe mit Spitze oben, negativ innen."""
    apothem = height * WIDTH_PER_HEIGHT * 0.5
    px, py = abs(y), abs(x)
    kx, ky, kz = -0.8660254, 0.5, 0.57735027
    fold = 2 * min(kx * px + ky * py, 0)
    px, py = px - fold * kx, py - fold * ky
    px, py = px - min(max(px, -kz * apothem), kz * apothem), py - apothem
    return math.hypot(px, py) * math.copysign(1, py)


def noisy_sprite(seed: int, size: int = 64) -> Image.Image:
    rgb = np.random.default_rng(seed).integers(0, 200, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(np.dstack([rgb, np.full((size, size), 255, np.uint8)]), "RGBA")


def test_mask_matches_the_hexagon_of_the_game():
    mask = hex_mask(64, 64)
    for row in range(64):
        for col in range(64):
            distance = unity_signed_distance(col + 0.5 - 32, 32 - row - 0.5, 64)
            if distance <= 0:
                assert mask[row, col], (row, col)       # Mitte in der Wabe
            if distance >= math.sqrt(0.5):
                assert not mask[row, col], (row, col)   # ganzes Pixel außerhalb
    columns = np.flatnonzero(mask.any(axis=0))
    assert (columns[0], columns[-1]) == (4, 59) and mask.any(axis=1).all()


def test_mask_keeps_mirror_symmetry_but_not_quarter_turns():
    mask = hex_mask(64, 64)
    assert np.array_equal(mask, mask[:, ::-1]) and np.array_equal(mask, mask[::-1])
    assert not np.array_equal(mask, np.rot90(mask))


def test_apply_hex_clears_the_corners_to_background_and_keeps_the_inside():
    sprite = noisy_sprite(0)
    out = np.asarray(apply_hex(sprite, BACKGROUND))
    mask = hex_mask(64, 64)
    assert (out[..., 3][mask] == 255).all() and (out[..., 3][~mask] == 0).all()
    assert (out[..., :3][~mask] == BACKGROUND).all()
    assert np.array_equal(out[..., :3][mask], np.asarray(sprite)[..., :3][mask])
    assert outside_pixels(sprite) > 0 and outside_pixels(Image.fromarray(out, "RGBA")) == 0


def test_hex_augmentation_keeps_the_hexagon():
    tile = apply_hex(noisy_sprite(1), BACKGROUND)
    assert len(unique_variants(tile)) == 8
    variants = unique_variants(tile, "hex")
    assert len(variants) == 4 and all(outside_pixels(v) == 0 for v in variants)
    with pytest.raises(ValueError):
        unique_variants(tile, "kreis")


def make_dataset(root):
    for split in ("train", "val"):
        for k, cls in enumerate(CLASSES):
            (root / split / cls).mkdir(parents=True)
            for n in range(2):
                noisy_sprite(10 * k + n).save(root / split / cls / f"{cls}_{n + 1:04d}.png")
    (root / "levels").mkdir()
    (root / "levels" / "train_l050_s0.txt").write_text("wiese/wiese_0001.png\nwald/wald_0001.png\n", encoding="utf-8")
    (root / "manifest.csv").write_text("path,split\n", encoding="utf-8")


def run_main(tmp_path, src, dst):
    config = tmp_path / "data.yaml"
    config.write_text(yaml.safe_dump({"background": list(BACKGROUND)}), encoding="utf-8")
    return hexify.main(["--input", str(src), "--output", str(dst), "--data-config", str(config),
                        "--sheet", str(tmp_path / "vorschau.png")])


def test_main_mirrors_the_dataset_and_replaces_old_sprites(tmp_path):
    src, dst = tmp_path / "composed", tmp_path / "hex"
    make_dataset(src)
    (dst / "train" / "wiese").mkdir(parents=True)
    (dst / "train" / "wiese" / "alt.png").write_bytes(b"")

    assert run_main(tmp_path, src, dst) == 0
    pngs = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*.png"))
    assert pngs == sorted(p.relative_to(src).as_posix() for p in src.rglob("*.png"))
    assert all(outside_pixels(Image.open(dst / p)) == 0 for p in pngs)
    for other in ("levels/train_l050_s0.txt", "manifest.csv"):
        assert (dst / other).read_bytes() == (src / other).read_bytes()
    assert (tmp_path / "vorschau.png").is_file()


def test_main_refuses_nested_folders_and_missing_input(tmp_path):
    src = tmp_path / "composed"
    make_dataset(src)
    assert run_main(tmp_path, src, src / "hex") == 2
    assert run_main(tmp_path, src, src) == 2
    assert run_main(tmp_path, tmp_path / "fehlt", tmp_path / "hex") == 2


def test_load_arrays_trains_on_hexagons_and_rejects_square_sprites(tmp_path):
    src, dst = tmp_path / "composed", tmp_path / "hex"
    make_dataset(src)
    assert run_main(tmp_path, src, dst) == 0

    images, labels = load_arrays(dst / "train", CLASSES, 64, BACKGROUND, ["wiese"], shape="hex")
    assert (labels == 0).sum() == 2 * 4 and (labels == 1).sum() == 2
    background = (torch.tensor(BACKGROUND) / 127.5 - 1.0).view(1, 3, 1)
    assert (images[:, :, ~torch.from_numpy(hex_mask(64, 64))] == background).all()   # außerhalb nur Hintergrund
    listed, _ = load_arrays(dst / "train", CLASSES, 64, BACKGROUND, file_list=["wiese/wiese_0001.png"], shape="hex")
    assert len(listed) == 1
    with pytest.raises(ValueError, match="hexify"):
        load_arrays(src / "train", CLASSES, 64, BACKGROUND, shape="hex")
