import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from spritegen.data.hexify import hexify_tree
from spritegen.data.loading import load_arrays
from spritegen.models.gan.cdcgan import Discriminator, Generator, load_generator, num_stages
from spritegen.models.gan.diffaugment import diff_augment, rand_cutout, rand_translation
from spritegen.training import gan, runs
from spritegen.training.runner import RunDir, RunState, list_checkpoints

CLASSES = ["wiese", "wald"]


def make_tiles(root: Path, per_class=(6, 6), size=16, seed=0):
    rng = np.random.default_rng(seed)
    for name, count in zip(CLASSES, per_class):
        (root / name).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            pixels = rng.integers(0, 256, (size, size, 4), dtype=np.uint8)
            pixels[..., 3] = 255
            Image.fromarray(pixels, "RGBA").save(root / name / f"{name}_{i}.png")


@pytest.fixture
def project(tmp_path):
    data = tmp_path / "data"
    make_tiles(data)
    gan_cfg = {
        "data": {"root": str(data), "classes": None, "file_list": None},
        "model": {"image_size": None, "z_dim": 16, "base_channels": 8},
        "train": {"seed": 0, "batch_size": 8, "total_steps": 12, "lr_g": 2e-4, "lr_d": 2e-4, "betas": [0.0, 0.99],
                  "ema_decay": 0.9, "class_balanced": True, "diffaug": {"policy": ["translation", "cutout"], "prob": 1.0}},
        "runner": {"log_every": 1, "sample_every": 6, "ckpt_every": 4, "ckpt_minutes": 1000, "keep_ckpts": 2,
                   "snapshot_every": 6, "poll_every": 1},
    }
    data_cfg = {"image_size": 16, "classes": CLASSES, "augment_classes": ["wiese"], "background": [255, 0, 255]}
    (tmp_path / "gan.yaml").write_text(yaml.safe_dump(gan_cfg), encoding="utf-8")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    return tmp_path


def args(project, name, *extra):
    return ["--run", name, "--config", str(project / "gan.yaml"), "--data-config", str(project / "data.yaml"),
            "--runs-dir", str(project / "runs"), "--device", "cpu", *extra]


def run_dir(project, name):
    return RunDir(project / "runs" / name)


def weights(run, step):
    return torch.load(run.ckpt / f"ckpt_{step:08d}.pt", weights_only=True)["task"]


def test_pause_and_resume_is_bit_identical_to_an_uninterrupted_gan_run(project):
    assert gan.main(args(project, "a")) == 0
    assert gan.main(args(project, "b", "--stop-after", "5")) == 0
    assert RunState.load(run_dir(project, "b").state).status == "pausiert"
    assert gan.main(args(project, "b", "--stop-after", "4")) == 0
    assert gan.main(args(project, "b")) == 0

    a, b = run_dir(project, "a"), run_dir(project, "b")
    state = RunState.load(b.state)
    assert (state.status, state.step, state.sessions) == ("fertig", 12, 3)
    wa, wb = weights(a, 12), weights(b, 12)
    for part in ("G", "D", "G_ema"):
        for key in wa[part]:
            assert torch.equal(wa[part][key], wb[part][key]), f"{part}.{key} weicht ab"
    rows = lambda run: [(r["step"], r["loss_d"], r["loss_g"]) for r in csv.DictReader(open(run.log, encoding="utf-8"))]
    assert rows(a) == rows(b)


def test_run_writes_samples_snapshot_costs_and_a_loadable_generator(project):
    gan.main(args(project, "a"))
    run = run_dir(project, "a")
    state = RunState.load(run.state)
    assert state.params["generator"] > 0 and state.params["discriminator"] > 0 and state.train_seconds > 0
    sheet = Image.open(run.samples / "step_00000012.png")
    assert sheet.height == 3 * (2 * (16 + 2) + 2)  # zwei Klassen, drei Mal vergrößert
    generator, snapshot = load_generator(run.snapshots / "step_00000012.pt")
    assert snapshot["classes"] == CLASSES and snapshot["step"] == 12
    out = generator(torch.randn(5, 16), torch.tensor([0, 1, 0, 1, 1]))
    assert out.shape == (5, 3, 16, 16) and out.abs().max() <= 1


def test_resumed_run_uses_its_stored_config_and_can_be_extended(project):
    gan.main(args(project, "a"))
    stored = yaml.safe_load(run_dir(project, "a").config.read_text(encoding="utf-8"))
    assert stored["data"]["classes"] == CLASSES and stored["model"]["image_size"] == 16
    assert stored["data_counts"]["wald"] == 6

    cfg = yaml.safe_load((project / "gan.yaml").read_text(encoding="utf-8"))
    cfg["train"]["batch_size"] = 4  # darf einen bestehenden Lauf nicht verändern
    (project / "gan.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert gan.main(args(project, "a", "--steps", "16")) == 0
    run = run_dir(project, "a")
    assert RunState.load(run.state).step == 16
    assert yaml.safe_load(run.config.read_text(encoding="utf-8"))["train"]["batch_size"] == 8


def test_hex_shape_from_the_config_reaches_the_loader(project):
    hexify_tree(project / "data", project / "hex", (255, 0, 255))
    cfg = yaml.safe_load((project / "gan.yaml").read_text(encoding="utf-8"))
    cfg["data"]["shape"] = "hex"
    (project / "gan.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="hexify"):  # root zeigt noch auf die quadratischen Sprites
        gan.main(args(project, "quadrat"))

    cfg["data"]["root"] = str(project / "hex")
    (project / "gan.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert gan.main(args(project, "wabe")) == 0
    assert yaml.safe_load(run_dir(project, "wabe").config.read_text(encoding="utf-8"))["data"]["shape"] == "hex"


def test_second_process_in_the_same_run_is_refused(project):
    from spritegen.training.runner import run_lock

    run = run_dir(project, "a")
    run.make()
    with run_lock(run.lock):
        assert gan.main(args(project, "a")) == 4


def test_runs_commands_list_status_pause_resume(project, capsys):
    gan.main(args(project, "a", "--stop-after", "4"))
    root = str(project / "runs")

    assert runs.main(["--runs-dir", root, "list"]) == 0
    listing = capsys.readouterr().out
    assert "a" in listing and "pausiert" in listing and "4/12" in listing

    assert runs.main(["--runs-dir", root, "status", "a"]) == 0
    assert "Schritt 4 von 12" in capsys.readouterr().out

    assert runs.main(["--runs-dir", root, "pause", "a"]) == 0
    assert "läuft gerade nicht" in capsys.readouterr().out
    assert not run_dir(project, "a").pause.exists()

    assert runs.main(["--runs-dir", root, "resume", "a", "--device", "cpu"]) == 0
    assert RunState.load(run_dir(project, "a").state).status == "fertig"
    assert runs.main(["--runs-dir", root, "status", "gibt-es-nicht"]) == 2


def test_runs_plot_draws_the_curves_of_a_paused_and_resumed_run(project, capsys):
    root = str(project / "runs")
    assert runs.main(["--runs-dir", root, "plot", "gibt-es-nicht"]) == 2

    gan.main(args(project, "a", "--stop-after", "1"))
    assert runs.main(["--runs-dir", root, "plot", "a"]) == 2  # eine Logzeile reicht nicht für eine Kurve
    assert not (run_dir(project, "a").path / "training.png").exists()

    gan.main(args(project, "a"))  # setzt bei Schritt 1 fort und läuft bis 12
    capsys.readouterr()
    assert runs.main(["--runs-dir", root, "plot", "a", "--smooth", "3"]) == 0
    target = run_dir(project, "a").path / "training.png"
    assert str(target) in capsys.readouterr().out and Image.open(target).width > 1000

    custom = project / "kurve.png"
    assert runs.main(["--runs-dir", root, "plot", "a", "--out", str(custom)]) == 0 and custom.exists()


def test_runs_shows_a_crashed_run_even_though_state_says_running(project, capsys):
    gan.main(args(project, "a", "--stop-after", "4"))
    run = run_dir(project, "a")
    state = RunState.load(run.state)
    state.status = "läuft"
    state.save(run.state)
    runs.main(["--runs-dir", str(project / "runs"), "list"])
    assert "abgestürzt" in capsys.readouterr().out


def test_batches_depend_only_on_seed_and_step_and_are_class_balanced(project):
    root = project / "unbalanced"
    make_tiles(root, per_class=(1, 20))
    images, labels = load_arrays(root, CLASSES, 16, (255, 0, 255))
    cfg = yaml.safe_load((project / "gan.yaml").read_text(encoding="utf-8"))
    cfg["data"]["classes"] = CLASSES
    cfg["model"]["image_size"] = 16
    task = gan.GanTask(cfg, images, labels, torch.device("cpu"))
    task.setup()
    assert torch.equal(task._batch_indices(7), task._batch_indices(7))
    assert not torch.equal(task._batch_indices(7), task._batch_indices(8))
    share = torch.cat([labels[task._batch_indices(s).cpu()] for s in range(200)]).float().mean()
    assert 0.45 < share < 0.55  # ohne Ausgleich wären es etwa 95 % Wald


def test_models_have_the_right_shapes_and_reject_bad_sizes():
    z, y = torch.randn(4, 32), torch.tensor([0, 1, 2, 3])
    for size in (16, 32, 64):
        g, d = Generator(4, size, 32, 8), Discriminator(4, size, 8)
        image = g(z, y)
        assert image.shape == (4, 3, size, size) and image.abs().max() <= 1
        assert d(image, y).shape == (4, 1)
    assert num_stages(64) == 4
    for bad in (48, 4, 100):
        with pytest.raises(ValueError):
            num_stages(bad)


def test_discriminator_is_class_conditional():
    d = Discriminator(2, 16, 8)
    x = torch.randn(3, 3, 16, 16)
    assert not torch.allclose(d(x, torch.zeros(3, dtype=torch.long)), d(x, torch.ones(3, dtype=torch.long)))


def test_diffaugment_keeps_shape_is_differentiable_and_respects_prob():
    x = torch.randn(6, 3, 16, 16, requires_grad=True)
    out = diff_augment(x, ("translation", "cutout", "brightness", "saturation", "contrast"))
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
    assert diff_augment(x, ("cutout",), prob=0) is x
    assert diff_augment(x, (), prob=1.0) is x
    with pytest.raises(ValueError):
        diff_augment(x, ("unbekannt",))
    half = diff_augment(torch.ones(2000, 1, 8, 8), ("cutout",), prob=0.5)
    untouched = (half.flatten(1).min(dim=1).values == 1).float().mean()
    assert 0.4 < untouched < 0.6


def test_translation_and_cutout_do_not_invent_new_values():
    x = torch.arange(1, 1 + 4 * 3 * 16 * 16, dtype=torch.float32).view(4, 3, 16, 16)
    assert set(rand_translation(x).unique().tolist()) <= set(x.unique().tolist()) | {0.0}
    cut = rand_cutout(x)
    assert (cut == 0).any() and set(cut.unique().tolist()) <= set(x.unique().tolist()) | {0.0}


def test_load_arrays_augments_only_the_listed_classes_and_rejects_empty_data(tmp_path):
    make_tiles(tmp_path, per_class=(2, 2))
    plain, labels = load_arrays(tmp_path, CLASSES, 16)
    assert plain.shape == (4, 3, 16, 16) and labels.tolist() == [0, 0, 1, 1]
    augmented, labels = load_arrays(tmp_path, CLASSES, 16, augment_classes=["wiese"])
    assert (labels == 1).sum() == 2 and (labels == 0).sum() > 2
    assert augmented.shape[0] == len(labels)
    with pytest.raises(ValueError):
        load_arrays(tmp_path, ["gibt-es-nicht"], 16)
