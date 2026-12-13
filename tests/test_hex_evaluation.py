"""Form Wabe in Erzeugen und Auswerten: Maske, Referenzvarianten, Kantengeometrie, ganze Pipeline auf winzigen Läufen."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from spritegen.data.hexify import hex_mask
from spritegen.data.shape import cut_to_shape, scale_mask, sprite_mask
from spritegen.evaluation import evaluate, kid
from spritegen.evaluation.metrics import (
    expand_variants,
    hex_seam_pixels,
    hex_variants,
    seam_distance,
    seam_score,
)
from spritegen.evaluation.palette import Palette, load_sprites, reference_palettes, unique_colors
from spritegen.generation import compare, generate

from .test_generate import build_world, folder_of, gen_args
from .test_metrics import fake_extractor
from .tiny_sd import CLASSES, SIZE

BACKGROUND = (255, 0, 255)


@pytest.fixture
def hex_world(tmp_path, monkeypatch):
    return build_world(tmp_path, monkeypatch, shape="hex")


def eval_args(world, run, *extra):
    return ["--run", run, "--data-config", str(world / "data.yaml"), "--results", str(world / "results.csv"),
            "--runs-dir", str(world / "runs"), "--device", "cpu", "--subsets", "5", *extra]


# --- Form ------------------------------------------------------------------------------------------------------------
def test_mask_helpers():
    mask = sprite_mask("hex", 64)
    assert mask.shape == (64, 64) and mask.sum() == 2764 and sprite_mask("square", 64) is None
    with pytest.raises(ValueError, match="unbekannte Form"):
        sprite_mask("rund", 64)

    images = np.zeros((3, 2, 64, 64, 3), dtype=np.uint8)
    cut = cut_to_shape(images, mask, BACKGROUND)
    assert cut.shape == images.shape and images.max() == 0  # Kopie, das Original bleibt
    assert (cut[..., ~mask, :] == BACKGROUND).all() and (cut[..., mask, :] == 0).all()
    assert np.array_equal(cut_to_shape(images, None, BACKGROUND), images)
    big = scale_mask(mask, 8)
    assert big.shape == (512, 512) and big.sum() == mask.sum() * 64 and scale_mask(None, 8) is None


def test_palette_functions_only_look_at_pixels_inside_the_mask():
    mask = sprite_mask("hex", 16)
    image = np.full((16, 16, 3), BACKGROUND, dtype=np.uint8)
    image[mask] = (10, 200, 30)
    assert unique_colors(image, mask).tolist() == [[10, 200, 30]]  # Magenta außerhalb gehört nicht zur Palette
    assert len(unique_colors(image)) == 2

    palette = Palette(np.array([[10, 200, 30], [0, 0, 0]], dtype=np.uint8))
    assert palette.distance(image, mask=mask) == 0 and palette.distance(image) > 0
    snapped = palette.snap(image, mask, fill=BACKGROUND)
    assert (snapped[~mask] == BACKGROUND).all() and (snapped[mask] == (10, 200, 30)).all()
    kept = palette.snap(image, mask)  # ohne fill bleibt außerhalb, was war
    assert np.array_equal(kept[~mask], image[~mask])


def test_hex_variants_keep_the_shape_and_there_are_four_of_them():
    mask = hex_mask(64, 64)
    image = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for variant in hex_variants(image):
        assert variant.shape == image.shape
    for flipped in (mask[:, ::-1], mask[::-1], mask[::-1, ::-1]):
        assert np.array_equal(flipped, mask)  # die Wabe ist unter Spiegelung und 180° unverändert
    assert not np.array_equal(np.rot90(mask), mask)  # unter 90° nicht
    assert len(expand_variants(image[None], "hex")) == 4 and len(expand_variants(image[None], "square")) == 8
    with pytest.raises(ValueError):
        expand_variants(image[None], "rund")


def test_seam_pixels_lie_on_the_shared_edge_of_neighbouring_hexagons():
    for size in (64, 16, 32):
        mask = hex_mask(size, size)
        directions = hex_seam_pixels(size)
        assert len(directions) == 3
        for ya, xa, yb, xb in directions:
            assert 0.4 * size < len(ya) < 1.5 * size  # eine Kante ist etwa eine halbe Bildhöhe lang
            for coords in ((ya, xa), (yb, xb)):
                assert coords[0].min() >= 0 and coords[0].max() < size and coords[1].min() >= 0 and coords[1].max() < size
            assert mask[ya, xa].all() and mask[yb, xb].all()  # alle Paare liegen in der Wabe
    right, up_right, down_right = hex_seam_pixels(64)
    assert set(right[1]) == {59} and set(right[3]) == {5}  # senkrechte Kante: rechts am Rand, links beim Nachbarn
    assert right[0].min() == 16 and right[0].max() == 47  # nur die mittleren Zeilen
    assert up_right[0].max() < 20 < down_right[0].min()  # oben bzw. unten im Sprite


def test_hex_seam_is_zero_for_smooth_neighbours_and_large_for_clashing_ones():
    white = np.full((6, 16, 16, 3), 255, dtype=np.uint8)
    black = np.zeros((6, 16, 16, 3), dtype=np.uint8)
    assert seam_distance(white, pairs=300, shape="hex") == pytest.approx(0, abs=1e-6)
    assert seam_distance(np.concatenate([white, black]), pairs=600, shape="hex") > 30
    assert seam_score(white, np.concatenate([white, black]), pairs=300, shape="hex") == pytest.approx(0, abs=1e-6)
    reference = np.random.default_rng(0).integers(0, 256, (20, 16, 16, 3), dtype=np.uint8)
    assert seam_score(reference, reference, pairs=300, shape="hex") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        seam_distance(white, shape="rund")


def test_hex_seam_ignores_the_corners_outside_the_hexagon():
    mask = hex_mask(16, 16)
    rng = np.random.default_rng(1)
    base = rng.integers(0, 256, (10, 16, 16, 3), dtype=np.uint8)
    noisy_corners = base.copy()
    noisy_corners[:, ~mask] = rng.integers(0, 256, (10, int((~mask).sum()), 3), dtype=np.uint8)
    assert seam_distance(base, pairs=400, shape="hex") == pytest.approx(seam_distance(noisy_corners, pairs=400, shape="hex"))


# --- ganze Pipeline auf winzigen Wabenläufen ------------------------------------------------------------------------
def test_generated_hexagons_are_cut_to_shape_and_snapped_to_the_inside_palette(hex_world):
    mask = hex_mask(SIZE, SIZE)
    assert generate.main(gen_args(hex_world, "g", "--per-class", "6")) == 0
    assert generate.main(gen_args(hex_world, "l", "--per-class", "3")) == 0
    for run in ("g", "l"):
        folder = folder_of(hex_world, run)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert meta["shape"] == "hex" and all(v > 0 for v in meta["palette_dist_raw"].values())
        for cls in CLASSES:
            palette = reference_palettes(hex_world / "data", [cls], mask)[cls]
            assert not any((c == BACKGROUND).all() for c in palette.colors)  # Magenta außerhalb ist keine Palettenfarbe
            for stage in ("roh", "snap"):
                sprites = load_sprites(folder / stage / cls)
                assert (sprites[:, ~mask] == BACKGROUND).all()  # außerhalb der Wabe überall die Hintergrundfarbe
            snapped = load_sprites(folder / "snap" / cls)
            assert {tuple(c) for c in unique_colors(snapped, mask)} <= {tuple(c) for c in palette.colors}


def test_the_reference_defaults_to_the_training_folder_of_the_run(hex_world):
    assert generate.main(["--run", "g", "--per-class", "3", "--runs-dir", str(hex_world / "runs"), "--device", "cpu"]) == 0
    meta = json.loads((folder_of(hex_world, "g") / "meta.json").read_text(encoding="utf-8"))
    assert meta["reference"] == str(hex_world / "data")


def test_evaluation_of_hexagons_uses_hex_variants_and_the_hex_seam(hex_world, monkeypatch):
    monkeypatch.setattr(kid, "load_inception", lambda device: fake_extractor)
    generate.main(gen_args(hex_world, "g", "--per-class", "8"))
    assert evaluate.main(eval_args(hex_world, "g")) == 0
    df = pd.read_csv(hex_world / "results.csv")
    assert set(df["shape"]) == {"hex"} and np.isfinite(df["value"]).all()
    assert {"kid", "seam_score", "palette_dist_post", "dup_rate", "copy_rate"} <= set(df["metric"])
    value = lambda cls, metric: float(df[(df["class"] == cls) & (df["metric"] == metric)]["value"].iloc[0])
    assert value("wiese", "palette_dist_post") > 0 and value("pooled", "seam_score") > 0

    reference = evaluate.load_reference(hex_world / "data", CLASSES, ["wiese"], "hex")
    assert len(reference["wiese"]) > 6 and len(reference["wald"]) == 6  # Wiese mit Varianten, Wald unverändert
    assert len(reference["wiese"]) <= 4 * 6  # höchstens vier Varianten je Sprite statt acht


def test_exact_copies_of_hexagons_are_counted_with_the_hex_variants(hex_world, monkeypatch):
    monkeypatch.setattr(kid, "load_inception", lambda device: fake_extractor)
    generate.main(gen_args(hex_world, "g", "--per-class", "8"))
    original = np.asarray(Image.open(hex_world / "data" / "wiese" / "wiese_0.png").convert("RGB"))
    Image.fromarray(np.ascontiguousarray(original[:, ::-1])).save(folder_of(hex_world, "g") / "snap" / "wiese" / "wiese_0001.png")
    evaluate.main(eval_args(hex_world, "g"))
    df = pd.read_csv(hex_world / "results.csv")
    assert df[(df["class"] == "wiese") & (df["metric"] == "copy_rate")]["value"].iloc[0] >= 1 / 8  # gespiegelt zählt als Kopie


def test_noise_floor_for_hexagons_is_named_after_the_dataset(hex_world, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(kid, "load_inception", lambda device: fake_extractor)
    monkeypatch.chdir(tmp_path)
    (hex_world / "sets" / "waben").mkdir(parents=True)
    (hex_world / "data").rename(hex_world / "sets" / "waben" / "train")
    argv = ["--floor", "--shape", "hex", "--reference", str(hex_world / "sets" / "waben" / "train"), "--validation",
            str(hex_world / "val"), "--data-config", str(hex_world / "data.yaml"), "--subsets", "5", "--device", "cpu"]
    assert evaluate.main(argv) == 0
    floor = pd.read_csv(tmp_path / "outputs" / "results" / "kid_rauschboden_waben.csv")  # Ordner über train/
    assert {"kid", "kid_low", "kid_high", "fd"} <= set(floor.columns) and (floor["kid_low"] <= floor["kid_high"]).all()
    assert "Waben" in capsys.readouterr().out
    out = tmp_path / "quadrat.csv"
    assert evaluate.main(argv[:2] + ["square"] + argv[3:] + ["--floor-out", str(out), "--bootstrap", "0"]) == 0
    assert out.is_file() and pd.read_csv(out)["kid_low"].isna().all()


def test_the_comparison_sheet_shows_hexagons_without_extra_arguments(hex_world):
    generate.main(gen_args(hex_world, "g", "--per-class", "4"))
    generate.main(gen_args(hex_world, "l", "--per-class", "4"))
    out = hex_world / "waben.png"
    assert compare.main(["--gan", "g", "--lora", "l", "--per-class", "4", "--classes", "wiese", "wald", "--out", str(out), "--runs-dir", str(hex_world / "runs")]) == 0
    assert out.exists()
