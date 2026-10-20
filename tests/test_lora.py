"""LoRA-Trainer auf winzigen Zufallsmodellen (CPU, keine echten SD-Gewichte)."""

import csv

import pytest
import torch
import yaml
from PIL import Image

from spritegen.models.diffusion import sd
from spritegen.training import lora, runs
from spritegen.training.runner import RunDir, RunState, list_checkpoints

from .tiny_sd import CLASSES, SIZE, base_config, make_tiles, tiny_components


@pytest.fixture
def project(tmp_path, monkeypatch):
    make_tiles(tmp_path / "data")
    (tmp_path / "lora.yaml").write_text(yaml.safe_dump(base_config(tmp_path)), encoding="utf-8")
    data = {"image_size": SIZE, "classes": CLASSES, "augment_classes": ["wiese"], "background": [255, 0, 255]}
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    monkeypatch.setattr(lora, "load_sd15", lambda *a, **k: tiny_components())
    return tmp_path


def args(project, name, *extra):
    return ["--run", name, "--config", str(project / "lora.yaml"), "--data-config", str(project / "data.yaml"),
            "--runs-dir", str(project / "runs"), "--latent-cache", str(project / "cache"), "--device", "cpu", *extra]


def run_dir(project, name):
    return RunDir(project / "runs" / name)


def task_for(project, **overrides) -> lora.LoraTask:
    cfg = base_config(project)
    cfg["data"].update(classes=CLASSES, image_size=SIZE, background=[255, 0, 255], augment_classes=["wiese"])
    for section, values in overrides.items():
        cfg[section].update(values)
    return lora.build_task(cfg, torch.device("cpu"), project / "cache")


def test_pause_and_resume_is_bit_identical_to_an_uninterrupted_lora_run(project):
    assert lora.main(args(project, "a")) == 0
    assert lora.main(args(project, "b", "--stop-after", "5")) == 0
    assert RunState.load(run_dir(project, "b").state).status == "pausiert"
    assert lora.main(args(project, "b", "--stop-after", "4")) == 0
    assert lora.main(args(project, "b")) == 0

    a, b = run_dir(project, "a"), run_dir(project, "b")
    state = RunState.load(b.state)
    assert (state.status, state.step, state.sessions) == ("fertig", 12, 3)
    load = lambda run: torch.load(run.ckpt / "ckpt_00000012.pt", weights_only=True)["task"]["lora"]
    wa, wb = load(a), load(b)
    assert wa.keys() == wb.keys() and any(v.abs().sum() > 0 for k, v in wa.items() if "lora_B" in k)
    for key in wa:
        assert torch.equal(wa[key], wb[key]), key
    rows = lambda run: [(r["step"], r["loss"], r["grad_norm"]) for r in csv.DictReader(open(run.log, encoding="utf-8"))]
    assert rows(a) == rows(b) and len(rows(a)) == 12


def test_only_lora_weights_train_in_float32_and_the_base_model_stays_untouched(project):
    task = task_for(project)
    task.setup()
    before = {k: v.clone() for k, v in task.c.unet.state_dict().items() if "lora" not in k}
    assert task.params and all(p.dtype == torch.float32 and p.requires_grad for p in task.params)
    assert not any(p.requires_grad for n, p in task.c.unet.named_parameters() if "lora" not in n)
    assert not any(p.requires_grad for p in task.c.vae.parameters())

    metrics = [task.step(s) for s in range(5)]

    assert all(torch.isfinite(m["loss"]) and m["grad_norm"] > 0 for m in metrics)
    after = task.c.unet.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    counts = task.param_counts()
    assert counts["trainable"] == sum(p.numel() for p in task.params) < counts["unet"]


def test_a_step_depends_only_on_seed_and_step_number(project):
    def loss_after(steps):
        task = task_for(project)
        task.setup()
        out = None
        for s in steps:
            out = task.step(s)
        return float(out["loss"])

    assert loss_after([0]) == loss_after([0])
    one = task_for(project, train={"seed": 1})
    one.setup()
    assert float(one.step(0)["loss"]) != loss_after([0])


def test_batches_are_class_balanced_even_with_many_more_augmented_wiese_images(project):
    task = task_for(project)
    task.setup()
    assert int((task._labels == 0).sum()) > 2 * int((task._labels == 1).sum())  # Wiese hat Flips und Drehungen
    share = torch.cat([task._labels[task.sampler.indices(s)] for s in range(200)]).float().mean()
    assert 0.45 < share < 0.55


def test_latents_are_cached_on_disk_and_reused(project):
    first = task_for(project)
    first.setup()
    files = list((project / "cache").glob("latents_*.pt"))
    assert len(files) == 1

    second = task_for(project)
    components = tiny_components()
    components.vae.encode = lambda *a, **k: pytest.fail("der VAE darf bei vorhandenem Cache nicht laufen")
    second.components = components
    second.setup()
    assert torch.equal(first.mean, second.mean) and torch.equal(first.std, second.std)

    other = task_for(project, model={"upscale": 1})  # andere Vorverarbeitung, anderer Cache-Eintrag
    other.setup()
    assert len(list((project / "cache").glob("latents_*.pt"))) == 2


def test_corrupt_latent_cache_is_recomputed(project):
    task = task_for(project)
    task.setup()
    (path,) = (project / "cache").glob("latents_*.pt")
    path.write_bytes(b"kaputt")
    again = task_for(project)
    again.setup()
    assert torch.equal(task.mean, again.mean)


def test_samples_snapshot_and_a_loadable_lora_unet(project):
    assert lora.main(args(project, "a")) == 0
    run = run_dir(project, "a")
    sheet = Image.open(run.samples / "step_00000012.png")
    assert sheet.height == 3 * (2 * (SIZE + 2) + 2)  # zwei Klassen, 16 px je Sprite, drei Mal vergrößert
    assert sheet.width == 3 * (3 * (SIZE + 2) + 2)  # drei Beispiele je Klasse

    components, snapshot = lora.load_lora_snapshot(run.snapshots / "step_00000012.pt", "cpu", tiny_components())
    assert snapshot["classes"] == CLASSES and snapshot["step"] == 12 and snapshot["captions"]["wald"] == "pixeltile, forest"
    stored = torch.load(run.ckpt / "ckpt_00000012.pt", weights_only=True)["task"]["lora"]
    loaded = sd.lora_state(components.unet)
    assert loaded.keys() == stored.keys() and all(torch.equal(loaded[k], stored[k]) for k in stored)


def test_missing_caption_and_unsupported_prediction_type_are_rejected(project):
    cfg = base_config(project)
    cfg["captions"].pop("wald")
    cfg["data"].update(classes=CLASSES, image_size=SIZE, background=[255, 0, 255], augment_classes=[])
    task = lora.build_task(cfg, torch.device("cpu"), None)
    with pytest.raises(ValueError, match="wald"):
        task.setup()

    components = tiny_components()
    components.scheduler.register_to_config(prediction_type="v_prediction")
    task = task_for(project)
    task.components = components
    with pytest.raises(ValueError, match="epsilon"):
        task.setup()


def test_runs_can_resume_a_lora_run_and_plot_its_curves(project):
    root = str(project / "runs")
    lora.main(args(project, "a", "--stop-after", "5"))
    assert RunState.load(run_dir(project, "a").state).task == "lora"
    assert runs.main(["--runs-dir", root, "resume", "a", "--latent-cache", str(project / "cache"), "--device", "cpu"]) == 0
    assert RunState.load(run_dir(project, "a").state).status == "fertig"

    assert runs.main(["--runs-dir", root, "plot", "a"]) == 0
    assert Image.open(run_dir(project, "a").path / "training.png").width > 1000


def test_run_needs_downloaded_weights_and_fails_cleanly(project, monkeypatch, capsys):
    def missing(*a, **k):
        raise RuntimeError("stable-diffusion-v1-5 liegt nicht im lokalen Cache. Zuerst `download-models` ausführen.")

    monkeypatch.setattr(lora, "load_sd15", missing)
    assert lora.main(args(project, "a")) == 5
    assert "download-models" in capsys.readouterr().err
    assert not run_dir(project, "a").lock.exists()  # die Sperre ist wieder frei


def test_loading_sd15_without_cache_names_the_fix(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="download-models"):
        sd.load_sd15("gibt-es/nicht-im-cache")
