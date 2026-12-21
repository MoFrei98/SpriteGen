import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from spritegen.evaluation import evaluate, kid, plots
from spritegen.generation import generate
from spritegen.training.runner import RunDir

from .test_generate import folder_of, gen_args, world  # noqa: F401  (Fixture `world`: zwei winzige trainierte Läufe)
from .test_metrics import fake_extractor
from .tiny_sd import make_tiles

METRICS = {"kid", "kid_std", "palette_dist_raw", "palette_dist_post", "dup_rate", "copy_rate", "seam_score"}
COST = {"gpu_hours", "vram_peak_gb", "trainable_params", "latency_ms"}


@pytest.fixture
def generated(world, monkeypatch):
    monkeypatch.setattr(kid, "load_inception", lambda device: fake_extractor)
    assert generate.main(gen_args(world, "g", "--per-class", "8")) == 0
    assert generate.main(gen_args(world, "l", "--per-class", "8")) == 0
    return world


def eval_args(world, run, *extra):
    return ["--run", run, "--reference", str(world / "data"), "--data-config", str(world / "data.yaml"),
            "--results", str(world / "results.csv"), "--runs-dir", str(world / "runs"), "--device", "cpu",
            "--subsets", "5", *extra]


def table(world) -> pd.DataFrame:
    return pd.read_csv(world / "results.csv")


def test_all_metrics_are_written_per_class_and_pooled_in_the_results_format(generated, capsys):
    assert evaluate.main(eval_args(generated, "g")) == 0
    df = table(generated)
    assert list(df.columns) == evaluate.COLUMNS
    assert set(df["model"]) == {"gan"} and set(df["data_level"]) == {100} and set(df["seed"]) == {0}
    for cls in ("wiese", "wald", "pooled"):
        assert METRICS <= set(df[df["class"] == cls]["metric"])
    assert set(df[df["class"] == "pooled"]["metric"]) >= COST
    assert not set(df[df["class"] != "pooled"]["metric"]) & COST
    assert df["step"].isna().all() and set(df["snapshot_step"]) == {12}  # Endstand: step bleibt leer
    value = lambda cls, metric: float(df[(df["class"] == cls) & (df["metric"] == metric)]["value"].iloc[0])
    assert 0 <= value("pooled", "dup_rate") <= 1 and 0 <= value("wiese", "copy_rate") <= 1
    assert value("wiese", "palette_dist_post") > 0 and value("pooled", "gpu_hours") > 0
    assert value("pooled", "palette_dist_raw") == pytest.approx((value("wiese", "palette_dist_raw") + value("wald", "palette_dist_raw")) / 2)
    out = capsys.readouterr().out
    assert "KID" in out and "wiese" in out and "pooled" in out and "Palettengröße" in out


def test_the_missing_noise_floor_is_only_mentioned_when_it_is_wanted(generated, capsys):
    assert evaluate.main(eval_args(generated, "g")) == 0
    assert "Kein Rauschboden" in capsys.readouterr().out
    assert evaluate.main(eval_args(generated, "g", "--no-floor")) == 0  # z. B. Tuning gegen das Validierungsset
    assert "Kein Rauschboden" not in capsys.readouterr().out


def test_lora_run_is_evaluated_the_same_way(generated):
    assert evaluate.main(eval_args(generated, "l")) == 0
    df = table(generated)
    assert set(df["model"]) == {"lora"} and METRICS <= set(df[df["class"] == "wald"]["metric"])
    assert float(df[(df["metric"] == "latency_ms")]["value"].iloc[0]) > 0


def test_rerunning_replaces_rows_and_other_runs_are_kept(generated):
    evaluate.main(eval_args(generated, "g"))
    first = len(table(generated))
    evaluate.main(eval_args(generated, "g"))
    assert len(table(generated)) == first
    evaluate.main(eval_args(generated, "l"))
    df = table(generated)
    assert set(df["run"]) == {"g", "l"} and len(df) > first


def test_an_earlier_snapshot_is_a_progress_point_without_cost_rows(generated):
    assert generate.main(gen_args(generated, "g", "--per-class", "8", "--step", "6")) == 0
    assert evaluate.main(eval_args(generated, "g", "--step", "6")) == 0
    df = table(generated)
    assert set(df["step"].dropna()) == {6} and set(df["snapshot_step"]) == {6}
    assert not set(df["metric"]) & COST

    evaluate.main(eval_args(generated, "g", "--step", "12"))
    df = table(generated)
    assert set(df["snapshot_step"]) == {6, 12} and set(df[df["metric"] == "gpu_hours"]["snapshot_step"]) == {12}


def test_exact_copies_of_reference_sprites_are_counted(generated):
    folder = folder_of(generated, "g")
    reference = Image.open(generated / "data" / "wald" / "wald_0.png").convert("RGB")
    reference.save(folder / "snap" / "wald" / "wald_0001.png")
    evaluate.main(eval_args(generated, "g"))
    df = table(generated)
    copies = df[(df["class"] == "wald") & (df["metric"] == "copy_rate")]["value"].iloc[0]
    assert copies >= 1 / 8


def test_without_kid_the_inception_weights_are_not_needed(generated, monkeypatch, tmp_path):
    monkeypatch.undo()  # echte load_inception, Gewichte fehlen im Testcache
    monkeypatch.setattr(kid, "inception_weights_path", lambda: tmp_path / "gibt-es-nicht.pth")
    assert evaluate.main(eval_args(generated, "g", "--no-kid")) == 0
    df = table(generated)
    assert "kid" not in set(df["metric"]) and "dup_rate" in set(df["metric"])


def test_errors_are_reported_with_the_command_to_run(world, capsys, monkeypatch, tmp_path):
    assert evaluate.main(eval_args(world, "g")) == 3
    assert "generate --run g" in capsys.readouterr().err
    assert evaluate.main(eval_args(world, "gibt-es-nicht")) == 2

    assert generate.main(gen_args(world, "g", "--per-class", "4")) == 0
    monkeypatch.setattr(kid, "inception_weights_path", lambda: tmp_path / "gibt-es-nicht.pth")
    assert evaluate.main(eval_args(world, "g")) == 3
    assert "download-models --models inception" in capsys.readouterr().err
    assert not (world / "results.csv").exists()


def test_balancing_gives_every_class_the_same_weight_in_pooled_values():
    rng = np.random.default_rng(0)
    centers = {"a": -1.0, "b": 0.0, "c": 1.0}
    reference = {"a": rng.normal(-1, 1, (900, 8)), "b": rng.normal(0, 1, (100, 8)), "c": rng.normal(1, 1, (100, 8))}
    generated = {c: rng.normal(m, 1, (100, 8)) for c, m in centers.items()}  # trifft jede Klasse perfekt

    same = evaluate.balanced(reference)
    assert {len(v) for v in same.values()} == {100} and evaluate.balanced(same).keys() == same.keys()
    assert all(np.array_equal(a, b) for a, b in zip(evaluate.balanced(reference).values(), same.values()))  # deterministisch
    assert np.array_equal(evaluate.balanced(generated)["a"], generated["a"])  # schon gleich groß: unverändert

    gen = np.concatenate(list(generated.values()))
    fair, _ = kid.kid(np.concatenate(list(same.values())), gen, subsets=30, subset_size=100)
    skewed, _ = kid.kid(np.concatenate(list(reference.values())), gen, subsets=30, subset_size=100)
    assert abs(fair) < 0.3 and skewed > 1.0  # ohne Ausgleich wirkt ein perfektes Modell schlecht, weil Klasse a überwiegt


def test_kid_noise_floor_compares_validation_sprites_with_the_reference(world, monkeypatch, capsys):
    real_loader = kid.load_inception
    monkeypatch.setattr(kid, "load_inception", lambda device: fake_extractor)
    make_tiles(world / "val", per_class=(4, 4), seed=7)
    out = world / "floor" / "rauschboden.csv"
    argv = ["--floor", "--reference", str(world / "data"), "--validation", str(world / "val"), "--data-config",
            str(world / "data.yaml"), "--floor-out", str(out), "--subsets", "5", "--device", "cpu"]
    assert evaluate.main(argv) == 0
    floor = pd.read_csv(out)
    assert list(floor["class"]) == ["wiese", "wald", "pooled"] and np.isfinite(floor["kid"]).all()
    assert floor.loc[floor["class"] == "wald", "reference"].iloc[0] == 6 and floor.loc[floor["class"] == "wiese", "validation"].iloc[0] > 4
    assert "Rauschboden" in capsys.readouterr().out

    monkeypatch.setattr(kid, "load_inception", real_loader)  # echter Lader, die Gewichte fehlen im Testcache
    monkeypatch.setattr(kid, "inception_weights_path", lambda: world / "gibt-es-nicht.pth")
    assert evaluate.main(argv) == 3
    assert "download-models --models inception" in capsys.readouterr().err
    assert evaluate.main(["--data-config", str(world / "data.yaml")]) == 2


def test_data_level_is_read_from_the_file_list_name():
    assert evaluate.data_level({"data": {"file_list": "data/composed/levels/train_l050_s1.txt"}}) == 50
    assert evaluate.data_level({"data": {"file_list": "levels/train_l025_s2.txt"}}) == 25
    assert evaluate.data_level({"data": {"file_list": None}}) == 100
    assert evaluate.data_level({"data": {"file_list": "irgendeine_liste.txt"}}) == 100


def test_the_results_file_feeds_plot_results(generated, tmp_path):
    evaluate.main(eval_args(generated, "g"))
    evaluate.main(eval_args(generated, "l"))
    df = plots.load_results(generated / "results.csv")
    written = plots.make_report(df, tmp_path)
    assert {p.name for p in written} >= {"kid_lernkurven.png", "aufwand.png", "paletten_treue.png"}
