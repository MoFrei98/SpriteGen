import numpy as np
import pytest
from PIL import Image

from spritegen.evaluation.palette import (Palette, lab_to_srgb, load_sprites, pack, reference_palettes, srgb_to_lab,
                                         unique_colors, unpack)


def test_lab_conversion_matches_known_reference_values():
    lab = srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]]))
    assert np.allclose(lab[0], [100, 0, 0], atol=0.05) and np.allclose(lab[1], [0, 0, 0], atol=0.05)
    assert np.allclose(lab[2], [53.24, 80.09, 67.20], atol=0.1)
    assert np.allclose(lab[3], [87.73, -86.18, 83.18], atol=0.1)
    assert np.allclose(lab[4], [32.30, 79.19, -107.86], atol=0.1)



def test_lab_to_srgb_inverts_the_conversion():
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, (500, 3), dtype=np.uint8)
    assert np.array_equal(lab_to_srgb(srgb_to_lab(pixels)), pixels)
    assert lab_to_srgb(np.array([[50.0, 200.0, 0.0]])).dtype == np.uint8  # außerhalb von sRGB: beschnitten, kein Fehler

def test_pack_unpack_roundtrip_and_unique_colors():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (5, 4, 3), dtype=np.uint8)
    assert np.array_equal(unpack(pack(pixels)), pixels)
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image[0, 0] = (1, 2, 3)
    image[1, 2] = (1, 2, 3)
    assert unique_colors(image).tolist() == [[0, 0, 0], [1, 2, 3]]


def test_snap_returns_only_palette_colors_and_the_nearest_one():
    palette = Palette(np.array([[10, 10, 10], [200, 30, 30], [30, 200, 30]], dtype=np.uint8))
    image = np.array([[[12, 9, 11], [190, 40, 35]], [[20, 180, 25], [10, 10, 10]]], dtype=np.uint8)
    snapped = palette.snap(image)
    assert snapped.shape == image.shape and snapped.dtype == np.uint8
    assert snapped.reshape(-1, 3).tolist() == [[10, 10, 10], [200, 30, 30], [30, 200, 30], [10, 10, 10]]
    assert np.array_equal(palette.snap(snapped), snapped)  # Snap ist idempotent
    dist, index = palette.nearest(image)
    assert dist[1, 1] == 0 and index.tolist() == [[0, 1], [2, 0]]


def test_distance_is_zero_for_palette_images_positive_otherwise_and_subsampling_is_deterministic():
    palette = Palette(np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8))
    exact = np.array([[[0, 0, 0], [255, 255, 255]]] * 4, dtype=np.uint8)
    assert palette.distance(exact) == 0
    grey = np.full((8, 8, 3), 128, dtype=np.uint8)
    full = palette.distance(grey)
    assert 40 < full < 60  # mittleres Grau liegt etwa 50 Lab-Einheiten von Schwarz entfernt
    noisy = np.random.default_rng(1).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert palette.distance(noisy, max_pixels=100, seed=3) == palette.distance(noisy, max_pixels=100, seed=3)
    assert palette.distance(noisy, max_pixels=100, seed=3) != palette.distance(noisy, max_pixels=100, seed=4)


def test_reference_palettes_come_from_the_class_folders(tmp_path):
    for cls, colors in {"a": [(1, 1, 1), (2, 2, 2)], "b": [(9, 9, 9)]}.items():
        (tmp_path / cls).mkdir()
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        image[0, 0], image[1, 1] = colors[0], colors[-1]
        Image.fromarray(image).save(tmp_path / cls / f"{cls}_1.png")
    palettes = reference_palettes(tmp_path, ["a", "b"])
    assert len(palettes["a"]) == 3 and len(palettes["b"]) == 2  # inklusive Schwarz der leeren Pixel
    assert load_sprites(tmp_path / "a").shape == (1, 2, 2, 3)
    with pytest.raises(FileNotFoundError):
        load_sprites(tmp_path / "gibt-es-nicht")
