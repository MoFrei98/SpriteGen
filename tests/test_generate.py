import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from spritegen.data.hexify import apply_hex
from spritegen.evaluation.palette import load_sprites, reference_palettes, unique_colors
from spritegen.generation import compare, generate
from spritegen.training import gan, lora
from spritegen.training.runner import RunDir

from .tiny_sd import CLASSES, SIZE, base_config, make_tiles, tiny_components


def gan_config(root):
    return {
        "data": {"root": str(root / "data"), "classes": None, "file_list": None},
        "model": {"image_size": None, "z_dim": 16, "base_channels": 8},
        "train": {"seed": 0, "batch_size": 8, "total_steps": 12, "lr_g": 2e-4, "lr_d": 2e-4, "betas": [0.0, 0.99],
                  "ema_decay": 0.9, "class_balanced": True, "diffaug": {"policy": ["translation"], "prob": 1.0}},
        "runner": {"log_every": 1, "sample_every": 6, "ckpt_every": 4, "ckpt_minutes": 1000, "keep_ckpts": 2,
                   "snapshot_every": 6, "poll_every": 1},
    }


def build_world(tmp_path, monkeypatch, shape: str = "square"):
    """Zwei fertig trainierte winzige Läufe: g (cDCGAN) und l (LoRA). Bei shape="hex" liegen Waben unter data/."""
    make_tiles(tmp_path / "data")
    make_tiles(tmp_path / "val", seed=7)
    if shape == "hex":
        for path in [*(tmp_path / "data").rglob("*.png"), *(tmp_path / "val").rglob("*.png")]:
            apply_hex(Image.open(path), (255, 0, 255)).save(path)
    gan_cfg, lora_cfg = gan_config(tmp_path), base_config(tmp_path)
    gan_cfg["data"]["shape"] = lora_cfg["data"]["shape"] = shape
    (tmp_path / "gan.yaml").write_text(yaml.safe_dump(gan_cfg), encoding="utf-8")
    (tmp_path / "lora.yaml").write_text(yaml.safe_dump(lora_cfg), encoding="utf-8")
    data = {"image_size": SIZE, "classes": CLASSES, "augment_classes": ["wiese"], "background": [255, 0, 255]}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(lora, "load_sd15", lambda *a, **k: tiny_components())
    common = ["--data-config", str(tmp_path / "data.yaml"), "--runs-dir", str(tmp_path / "runs"), "--device", "cpu"]
    assert gan.main(["--run", "g", "--config", str(tmp_path / "gan.yaml"), *common]) == 0
    assert lora.main(["--run", "l", "--config", str(tmp_path / "lora.yaml"), "--latent-cache", str(tmp_path / "cache"), *common]) == 0
    return tmp_path


@pytest.fixture
def world(tmp_path, monkeypatch):
    return build_world(tmp_path, monkeypatch)


def gen_args(world, run, *extra):
    return ["--run", run, "--reference", str(world / "data"), "--runs-dir", str(world / "runs"), "--device", "cpu", *extra]


def folder_of(world, run, step=12):
    return world / "runs" / run / "generated" / f"step_{step:08d}"


def test_gan_sprites_are_written_raw_and_snapped_to_the_class_palette(world):
    assert generate.main(gen_args(world, "g", "--per-class", "7")) == 0
    folder = folder_of(world, "g")
    for cls in CLASSES:
        assert len(list((folder / "roh" / cls).glob("*.png"))) == 7 and len(list((folder / "snap" / cls).glob("*.png"))) == 7
        palette = reference_palettes(world / "data", [cls])[cls]
        snapped = load_sprites(folder / "snap" / cls)
        assert snapped.shape == (7, SIZE, SIZE, 3)
        used = {tuple(c) for c in unique_colors(snapped)}
        assert used <= {tuple(c) for c in palette.colors}
        raw = load_sprites(folder / "roh" / cls)
        assert not np.array_equal(raw, snapped)  # zufällige Palette: der Snap verändert die Rohausgabe
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert (meta["run"], meta["task"], meta["step"], meta["tiles"]) == ("g", "gan", 12, 14)
    assert set(meta["palette_dist_raw"]) == set(CLASSES) and all(v > 0 for v in meta["palette_dist_raw"].values())
    assert meta["latency_ms"] > 0 and meta["palette_sizes"]["wiese"] > 1


def test_generation_is_reproducible_and_depends_on_seed_and_class(world):
    def run(seed):
        generate.main(gen_args(world, "g", "--per-class", "5", "--seed", str(seed)))
        return {cls: load_sprites(folder_of(world, "g") / "roh" / cls) for cls in CLASSES}

    first, again, other = run(0), run(0), run(1)
    assert all(np.array_equal(first[c], again[c]) for c in CLASSES)
    assert not np.array_equal(first["wiese"], other["wiese"])
    assert not np.array_equal(first["wiese"], first["wald"])


def test_snapshot_choice_and_errors(world, capsys):
    assert generate.main(gen_args(world, "g", "--per-class", "2", "--step", "6")) == 0
    assert (folder_of(world, "g", 6) / "meta.json").exists()
    assert generate.main(gen_args(world, "g", "--per-class", "2", "--step", "7")) == 3
    assert "Kein Snapshot für Schritt 7" in capsys.readouterr().err
    assert generate.main(gen_args(world, "gibt-es-nicht")) == 2

    empty = RunDir(world / "runs" / "g")
    assert [n for n, _ in generate.list_snapshots(empty)] == [6, 12]
    assert generate.pick_snapshot(empty)[0] == 12


def test_lora_sprites_use_the_snapshot_settings_and_can_be_overridden(world):
    assert generate.main(gen_args(world, "l", "--per-class", "3")) == 0
    folder = folder_of(world, "l")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["task"] == "lora" and meta["sampling"] == {"steps": 3, "cfg": 3.0, "negative": ""}
    assert all(v > 0 for v in meta["palette_dist_raw"].values())
    raw = load_sprites(folder / "roh" / "wiese")
    assert raw.shape == (3, SIZE, SIZE, 3)  # 32-px-Bild per Raster-Snap auf 16 px

    assert generate.main(gen_args(world, "l", "--per-class", "3", "--steps", "2", "--cfg", "1.5", "--negative", "blurry")) == 0
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["sampling"] == {"steps": 2, "cfg": 1.5, "negative": "blurry"}
    assert not np.array_equal(raw, load_sprites(folder / "roh" / "wiese"))
    palette = reference_palettes(world / "data", ["wiese"])["wiese"]
    assert {tuple(c) for c in unique_colors(load_sprites(folder / "snap" / "wiese"))} <= {tuple(c) for c in palette.colors}


def test_regenerating_replaces_old_files(world):
    generate.main(gen_args(world, "g", "--per-class", "6"))
    generate.main(gen_args(world, "g", "--per-class", "2"))
    assert len(list((folder_of(world, "g") / "roh" / "wiese").glob("*.png"))) == 2


def test_comparison_sheet_shows_real_gan_and_lora_rows(world, capsys, tmp_path):
    generate.main(gen_args(world, "g", "--per-class", "5"))
    generate.main(gen_args(world, "l", "--per-class", "5"))
    out = tmp_path / "bogen" / "vergleich.png"
    argv = ["--gan", "g", "--lora", "l", "--per-class", "4", "--real", str(world / "data"), "--classes", "wiese", "wald",
            "--out", str(out), "--runs-dir", str(world / "runs")]
    assert compare.main(argv) == 0
    scale, gap = 2, 3
    sheet = Image.open(out)
    assert sheet.width == compare.LABEL_WIDTH + 4 * (SIZE * scale + gap) + gap
    assert sheet.height == 2 * 3 * (SIZE * scale + gap) + gap  # zwei Klassen, je echt + GAN + LoRA

    assert compare.main(argv[:2] + argv[4:6] + argv[6:]) == 0  # nur ein Modell
    assert compare.main(["--out", str(out), "--runs-dir", str(world / "runs")]) == 2


def test_comparison_without_generated_sprites_names_the_command_to_run(world, capsys):
    argv = ["--gan", "g", "--real", str(world / "data"), "--classes", "wiese", "--runs-dir", str(world / "runs"),
            "--out", str(world / "x.png")]
    assert compare.main(argv) == 3
    assert "generate --run g" in capsys.readouterr().err


def test_default_real_sprites_are_the_validation_folder_next_to_the_training_folder(world, tmp_path):
    run = world / "runs" / "g"
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert config["data"]["root"] == str(world / "data")
    assert compare.default_real(run) == world / "val"
    assert compare.default_real(world / "gibt-es-nicht") == Path("data/sdxl3_hex/val")


def test_comparison_uses_the_default_real_folder_when_none_is_given(world):
    generate.main(gen_args(world, "g", "--per-class", "4"))
    out = world / "ohne_real.png"
    assert compare.main(["--gan", "g", "--per-class", "3", "--classes", "wiese", "--out", str(out), "--runs-dir", str(world / "runs")]) == 0
    assert out.exists()
