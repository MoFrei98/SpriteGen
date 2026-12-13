import csv
import json

import numpy as np
import pytest
import yaml
from PIL import Image

from spritegen.data import hexify, image_import
from spritegen.data.image_import import (compress_chroma, crop_boxes, fit_palette, read_exclude, row_pattern, source_seed,
                                        subject_box)
from spritegen.evaluation.palette import srgb_to_lab, unique_colors

SIZE = 128          # Kantenlänge der Quellbilder im Test (echt: 1024)
GREEN, RED = (60, 150, 50), (200, 40, 40)


def texture(rng, base, size=SIZE):
    noise = rng.integers(-25, 26, (size, size, 3))
    return np.clip(np.array(base) + noise, 0, 255).astype(np.uint8)


def make_source(root, n_wiese=40, n_haus=40, seed=0):
    """Wiese: verrauschtes Grün. Haus: Grün mit einem roten Quadrat an zufälliger Stelle, ein Bild ohne Haus."""
    rng = np.random.default_rng(seed)
    (root / "wiese").mkdir(parents=True)
    (root / "haus").mkdir(parents=True)
    for i in range(n_wiese):
        Image.fromarray(texture(rng, GREEN)).save(root / "wiese" / f"wiese_{1000 + i:05d}.png")
    for i in range(n_haus):
        image = texture(rng, GREEN)
        if i != 3:  # haus_07003 hat kein Motiv
            side = int(rng.integers(16, 28))
            x, y = rng.integers(8, SIZE - side - 8, 2)
            image[y:y + side, x:x + side] = RED
        Image.fromarray(image).save(root / "haus" / f"haus_{7000 + i:05d}.png")
    (root / "generation_params_20261110_120000.json").write_text(json.dumps(
        {"start": "2026-11-10T12:00:00", "checkpoint": "test.safetensors", "lora": "tile.safetensors", "lora_scale": 0.8,
         "steps": 30, "cfg_scale": 6.5, "prompts": {"wiese": ["..."]}}), encoding="utf-8")


def config(tmp_path, **changes):
    cfg = {"source": str(tmp_path / "src"), "output_dir": str(tmp_path / "out"), "seed": 0, "classes": ["wiese", "haus"],
           "crop": {"size": 64, "subject": ["haus"], "subject_sizes": [64, 96, 128], "subject_threshold": 22,
                    "subject_margin": 1.2, "center": []},
           "sprite_size": 16, "palette_colors": 12, "per_class": {"train": 24, "val": 8},
           "levels": [25, 50, 100], "level_seeds": [0, 1], "exclude": str(tmp_path / "exclude.txt")}
    cfg.update(changes)
    path = tmp_path / "import.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture
def world(tmp_path):
    make_source(tmp_path / "src")
    (tmp_path / "exclude.txt").write_text("# Test\nwiese/wiese_01000.png  # zu hell\n", encoding="utf-8")
    return tmp_path


def run(world, *extra):
    sheet = [] if "--sheet" in extra else ["--sheet", str(world / "bogen" / "kontaktbogen.png")]
    return image_import.main(["--config", str(config(world)), *sheet, *extra])


def manifest(world):
    with open(world / "out" / "manifest.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_crop_boxes_are_the_four_quarters_or_one_centered_box():
    assert crop_boxes(1024, 1024, 512, False) == [(0, 0, 512, 512), (512, 0, 1024, 512), (0, 512, 512, 1024), (512, 512, 1024, 1024)]
    assert crop_boxes(1024, 1024, 512, True) == [(256, 256, 768, 768)]
    with pytest.raises(ValueError):
        crop_boxes(256, 256, 512, False)


def test_helpers_for_exclusions_and_seeds(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("# Kopf\n\nwald\\wald_03000.png   # Ruine\nhaus/haus_07001.png\n", encoding="utf-8")
    assert read_exclude(path) == {"wald/wald_03000.png", "haus/haus_07001.png"}
    assert read_exclude(tmp_path / "gibt-es-nicht.txt") == set()
    assert source_seed(tmp_path / "wiese_01234.png") == 1234 and source_seed(tmp_path / "bild.png") is None


def test_subject_box_finds_the_house_and_centres_on_it():
    rng = np.random.default_rng(1)
    image = texture(rng, GREEN)
    image[70:94, 20:44] = RED
    box = subject_box(Image.fromarray(image), sizes=(64, 96, 128))
    assert box is not None and box[2] - box[0] == 64
    assert box[0] <= 20 and box[2] >= 44 and box[1] <= 70 and box[3] >= 94  # das Haus liegt ganz im Ausschnitt
    assert subject_box(Image.fromarray(texture(rng, GREEN)), sizes=(64, 96, 128)) is None


def test_palette_has_real_colours_and_at_most_the_requested_number():
    rng = np.random.default_rng(2)
    sprites = np.stack([texture(rng, GREEN, 16) for _ in range(20)])
    palette = fit_palette(sprites, 12, seed=0)
    assert 1 < len(palette) <= 12
    assert {tuple(c) for c in palette} <= {tuple(c) for c in unique_colors(sprites)}
    few = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    assert len(fit_palette(few, 12, seed=0)) == 1


def test_dataset_is_split_by_source_image_and_snapped_to_the_class_palette(world, capsys):
    assert run(world) == 0
    assert (world / "bogen" / "paletten.png").exists()  # neben dem Kontaktbogen, nicht im Datensatz
    rows = manifest(world)
    for cls in ("wiese", "haus"):
        train = [r for r in rows if r["class"] == cls and r["split"] == "train"]
        val = [r for r in rows if r["class"] == cls and r["split"] == "val"]
        assert (len(train), len(val)) == (24, 8)
        assert not {r["source"] for r in train} & {r["source"] for r in val}  # kein Quellbild in beiden Teilen
        palette = image_import.load_palette(world / "out" / "palettes" / f"{cls}.json")
        sprites = np.stack([np.asarray(Image.open(world / "out" / r["path"]).convert("RGB")) for r in train + val])
        assert sprites.shape[1:] == (16, 16, 3)
        assert {tuple(c) for c in unique_colors(sprites)} <= {tuple(c) for c in palette}
        assert len(palette) <= 12
    wiese_train = [r for r in rows if r["class"] == "wiese" and r["split"] == "train"]
    assert len({r["source"] for r in wiese_train}) == 24  # bei genug Bildern stammt jedes Sprite aus einem anderen Bild
    assert "wiese/wiese_01000.png" not in {r["source"] for r in rows}  # aussortiert
    assert "haus/haus_07003.png" not in {r["source"] for r in rows}  # ohne Motiv
    assert {r["seed"] for r in rows if r["class"] == "haus"} <= {str(7000 + i) for i in range(40)}
    report = (world / "out" / "report.md").read_text(encoding="utf-8")
    assert "test.safetensors" in report and "| haus | 40 | 0 | 1 |" in report and "| wiese | 40 | 1 | 0 |" in report


def test_shared_palette_is_the_same_for_every_class(world):
    """palette: shared, eine Palette für alle Klassen: Wiese und Haus benutzen dieselben Farben."""
    path = config(world, palette="shared", palette_colors=16)
    assert image_import.main(["--config", str(path), "--sheet", str(world / "bogen" / "kontaktbogen.png")]) == 0
    wiese = image_import.load_palette(world / "out" / "palettes" / "wiese.json")
    haus = image_import.load_palette(world / "out" / "palettes" / "haus.json")
    assert np.array_equal(wiese, haus) and len(wiese) <= 16
    rows = manifest(world)
    for cls in ("wiese", "haus"):
        sprites = np.stack([np.asarray(Image.open(world / "out" / r["path"]).convert("RGB")) for r in rows if r["class"] == cls])
        assert {tuple(c) for c in unique_colors(sprites)} <= {tuple(c) for c in wiese}
    assert "gemeinsame Palette" in (world / "out" / "report.md").read_text(encoding="utf-8")


def test_shared_palette_gives_every_class_the_same_weight():
    """Eine Klasse mit viel mehr Sprites darf die gemeinsame Palette nicht allein bestimmen."""
    rng = np.random.default_rng(3)
    many_green = np.stack([texture(rng, GREEN, 8) for _ in range(200)])
    few_red = np.stack([texture(rng, RED, 8) for _ in range(10)])
    palettes = image_import.class_palettes({"wiese": many_green, "haus": few_red}, "shared", 8, seed=0)
    colors = palettes["wiese"].colors.astype(int)
    assert palettes["wiese"] is palettes["haus"]
    assert (colors[:, 0] > colors[:, 1]).sum() >= 2  # Rot bekommt genug eigene Farben
    with pytest.raises(ValueError):
        image_import.class_palettes({"wiese": many_green}, "irgendwas", 8, seed=0)


def test_house_sprites_contain_the_house(world):
    run(world)
    for row in manifest(world):
        if row["class"] == "haus":
            sprite = np.asarray(Image.open(world / "out" / row["path"]).convert("RGB")).astype(int)
            reddish = (sprite[..., 0] > 150) & (sprite[..., 1] < 100)
            assert reddish.sum() >= 4, row["source"]


def test_levels_are_nested_and_balanced(world):
    run(world)
    level = lambda pct, seed: set((world / "out" / "levels" / f"train_l{pct:03d}_s{seed}.txt").read_text(encoding="utf-8").split())
    for seed in (0, 1):
        assert level(25, seed) < level(50, seed) < level(100, seed)
        assert sum(p.startswith("haus/") for p in level(25, seed)) == sum(p.startswith("wiese/") for p in level(25, seed)) == 6


def test_import_is_reproducible(world):
    run(world)
    first = [(r["path"], r["digest"]) for r in manifest(world)]
    run(world)
    assert [(r["path"], r["digest"]) for r in manifest(world)] == first


def test_too_few_images_fail_cleanly(world, capsys):
    assert run(world, "--train", "120", "--val", "40") == 3
    assert "Quellbilder" in capsys.readouterr().err


def test_preview_writes_only_a_contact_sheet(world):
    sheet = world / "bogen.png"
    assert run(world, "--preview", "4", "--sheet", str(sheet)) == 0
    assert sheet.exists() and not (world / "out").exists()


def test_output_works_with_hexify(world):
    run(world)
    assert hexify.main(["--input", str(world / "out"), "--output", str(world / "out_hex"), "--sheet", str(world / "hex.png")]) == 0
    assert len(list((world / "out_hex" / "train" / "haus").glob("*.png"))) == 24
    assert not list((world / "out_hex" / "palettes").glob("*.png"))  # Paletten sind keine Sprites
    assert (world / "out_hex" / "palettes" / "haus.json").read_text(encoding="utf-8") == (world / "out" / "palettes" / "haus.json").read_text(encoding="utf-8")
    assert (world / "out_hex" / "levels" / "train_l050_s0.txt").exists()


YELLOW, OLIVE = (215, 185, 60), (120, 140, 70)


def field(kind, rng, size=64, period=8):
    """Feld-Ausschnitt: senkrechte oder waagerechte Reihen, Büschel im Gitter oder nur Rauschen."""
    y, x = np.mgrid[:size, :size]
    on = {"senkrecht": (x % period) < period // 2, "waagerecht": (y % period) < period // 2,
          "gitter": ((x % period) < period // 2) & ((y % period) < period // 2),
          "rauschen": rng.random((size, size)) < 0.5}[kind]
    image = np.where(on[..., None], np.array(YELLOW), np.array(OLIVE)) + rng.integers(-8, 9, (size, size, 3))
    return np.clip(image, 0, 255).astype(np.uint8)


def test_row_pattern_tells_rows_from_grids_and_noise():
    rng = np.random.default_rng(0)
    assert row_pattern(field("senkrecht", rng))[0] == "senkrecht"
    assert row_pattern(field("waagerecht", rng))[0] == "waagerecht"
    assert row_pattern(field("gitter", rng))[0] == "gitter"
    assert row_pattern(field("rauschen", rng))[0] == "unklar"
    assert row_pattern(np.rot90(field("waagerecht", rng)))[0] == "senkrecht"


def test_compress_chroma_damps_only_strong_colours_and_keeps_the_hue():
    pixels = np.array([[[215, 185, 60], [128, 128, 128], [120, 135, 110]]], dtype=np.uint8)
    before, after = srgb_to_lab(pixels), srgb_to_lab(compress_chroma(pixels, knee=30, slope=0.4))
    chroma = lambda lab: np.hypot(lab[..., 1], lab[..., 2])
    hue = lambda lab: np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    assert chroma(before)[0, 0] > 50 and abs(chroma(after)[0, 0] - (30 + (chroma(before)[0, 0] - 30) * 0.4)) < 1.5
    assert abs(hue(after)[0, 0] - hue(before)[0, 0]) < 1.5 and abs(after[0, 0, 0] - before[0, 0, 0]) < 1.0
    assert np.array_equal(compress_chroma(pixels, 30, 0.4)[0, 1:], pixels[0, 1:])  # unter der Schwelle unverändert


def test_fields_keep_only_vertical_rows_and_turn_clean_horizontal_ones(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "src" / "feld").mkdir(parents=True)
    for i in range(12):  # Viertel: oben links senkrecht, oben rechts waagerecht, unten links Gitter, unten rechts Rauschen
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        for (y, x), kind in zip([(0, 0), (0, 64), (64, 0), (64, 64)], ["senkrecht", "waagerecht", "gitter", "rauschen"]):
            image[y:y + 64, x:x + 64] = field(kind, rng)
        Image.fromarray(image).save(tmp_path / "src" / "feld" / f"feld_{3000 + i:05d}.png")
    path = config(tmp_path, classes=["feld"], sprite_size=64, per_class={"train": 8, "val": 4},
                  crop={"size": 64, "subject": [], "center": []},
                  adjust={"feld": {"rows": True, "chroma_knee": 30, "chroma_slope": 0.4}})
    assert image_import.main(["--config", str(path), "--sheet", str(tmp_path / "bogen" / "k.png")]) == 0
    rows = manifest(tmp_path)
    assert len(rows) == 12 and {r["crop"] for r in rows} <= {"0", "1"}
    assert all((r["turn"] == "90") == (r["crop"] == "1") for r in rows)
    for r in rows:
        sprite = np.asarray(Image.open(tmp_path / "out" / r["path"]).convert("RGB"))
        assert row_pattern(sprite)[0] == "senkrecht"
        lab = srgb_to_lab(sprite)
        assert np.hypot(lab[..., 1], lab[..., 2]).max() < 47  # Gelb gedämpft: Chroma vorher bis etwa 68, danach bis 45
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "nur senkrechte Reihen" in report and "Sättigung" in report
