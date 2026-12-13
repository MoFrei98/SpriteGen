"""Messinfrastruktur für das Forschungsdesign: Bootstrap-Intervall, Diversität, Pixelraster-Treue, Laufprotokoll,
Rauschboden-Abstand, Unbrauchbar-Kriterium und Auswertung mehrerer Snapshots."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy import ndimage

from spritegen.evaluation import evaluate, kid
from spritegen.generation import generate
from spritegen.generation.snap import grid_fidelity
from spritegen.training import protocol
from spritegen.training.runner import RunDir

from .test_evaluate import eval_args, generated, table  # noqa: F401  (Fixture `generated`)
from .test_generate import folder_of, gen_args, world  # noqa: F401  (Fixture `world`)
from .test_metrics import fake_extractor
from .test_runner import ToyTask, settings, train


# --- KID-Bootstrap und Diversität --------------------------------------------------------------------------------

def test_bootstrap_interval_contains_the_estimate_and_shrinks_with_more_images():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(400, 8))
    shifted = rng.normal(0.5, 1, size=(400, 8))
    low, high = kid.kid_interval(real, shifted, draws=300)
    estimate = kid.mmd2_unbiased(real, shifted)
    assert low < estimate < high and low > 0  # klar verschiedene Verteilungen: das Intervall schließt 0 aus
    small_low, small_high = kid.kid_interval(real[:60], shifted[:60], draws=300)
    assert small_high - small_low > high - low
    same_low, same_high = kid.kid_interval(real[:200], real[200:], draws=300)
    assert same_low < 0 < same_high  # gleiche Verteilung: 0 liegt im Intervall


def test_without_repeats_the_bootstrap_terms_give_the_unbiased_and_the_stratified_estimator():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(30, 5)), rng.normal(0.3, 1, size=(30, 5))
    ones = np.ones((1, 30))
    within = lambda data, g: kid._within_term(kid.polynomial_kernel(data, data), g)(ones)[0]
    across = kid.polynomial_kernel(x, y).mean()
    assert within(x, None) + within(y, None) - 2 * across == pytest.approx(kid.mmd2_unbiased(x, y))
    groups = np.array([0] * 20 + [1] * 10)  # geschichtet: jeder Klassenblock mit p_a·p_b gewichtet
    k, a, b = kid.polynomial_kernel(x, x), slice(0, 20), slice(20, 30)
    same = lambda block: (block.sum() - np.trace(block)) / (len(block) * (len(block) - 1))
    expected = (2 / 3) ** 2 * same(k[a, a]) + (1 / 3) ** 2 * same(k[b, b]) + 2 * (2 / 9) * k[a, b].mean()
    assert within(x, groups) == pytest.approx(expected)


def test_bootstrap_by_class_covers_zero_for_equal_distributions_even_with_very_different_classes():
    # Klassen weit auseinander (wie Wiese, Wald, Haus), verschieden viele Bilder je Klasse in beiden Mengen. Ein Gewicht
    # nach Paarzahlen statt nach Klassenanteilen verschiebt hier jedes Intervall weit unter 0 (Abdeckung 0 von 20).
    rng = np.random.default_rng(3)
    centres = rng.normal(scale=6, size=(3, 8))
    sample = lambda per_class: np.concatenate([c + rng.normal(size=(per_class, 8)) for c in centres])
    groups = lambda per_class: np.repeat(np.arange(3), per_class)
    intervals = [kid.kid_interval(sample(150), sample(50), 200, seed=i, real_groups=groups(150), generated_groups=groups(50))
                 for i in range(20)]
    covered = sum(low <= 0 <= high for low, high in intervals)
    centre = np.mean([(low + high) / 2 for low, high in intervals])
    half = np.mean([(high - low) / 2 for low, high in intervals])
    assert covered >= 18 and abs(centre) < 0.5 * half


def test_bootstrap_by_class_keeps_the_class_proportions():
    counts = kid._resample_counts(np.random.default_rng(0), 10, np.array([0] * 7 + [1] * 3), 50)
    assert counts.shape == (50, 10)
    assert (counts[:, :7].sum(1) == 7).all() and (counts[:, 7:].sum(1) == 3).all()


def test_diversity_is_one_for_real_like_and_near_zero_for_collapsed_sprites():
    rng = np.random.default_rng(1)
    real = rng.normal(size=(300, 16))
    assert kid.diversity(rng.normal(size=(300, 16)), real) == pytest.approx(1, abs=0.05)
    collapsed = np.repeat(rng.normal(size=(1, 16)), 300, axis=0) + rng.normal(scale=0.01, size=(300, 16))
    assert kid.diversity(collapsed, real) < 0.05


def test_frechet_distance_matches_the_matrix_square_root_formula():
    from scipy import linalg

    rng = np.random.default_rng(4)
    for n, d in ((40, 12), (30, 60)):  # mehr Bilder als Merkmale und umgekehrt (wie 500 gegen 2048)
        x, y = rng.normal(size=(n, d)), rng.normal(0.4, 1.3, size=(n + 5, d))
        s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
        expected = ((x.mean(0) - y.mean(0)) ** 2).sum() + np.trace(s1 + s2 - 2 * linalg.sqrtm(s1 @ s2).real)
        assert kid.frechet_distance(x, y) == pytest.approx(expected, rel=1e-6)
    shifted = rng.normal(size=(50, 4))
    assert kid.frechet_distance(shifted, shifted + 2) == pytest.approx(16)  # nur die Mittelwerte verschieden: ‖Δμ‖²


def test_fd_is_measured_at_a_fixed_number_of_images():
    rng = np.random.default_rng(5)
    real = rng.normal(size=(1000, 30))
    few, many = rng.normal(0.2, 1, size=(200, 30)), rng.normal(0.2, 1, size=(800, 30))
    assert kid.frechet_distance(real, few) > 1.3 * kid.frechet_distance(real, many)  # roh: hängt an der Bildzahl
    assert kid.fd_at(real, few) == pytest.approx(kid.frechet_distance(real, few))  # 200 Bilder: alle
    assert kid.fd_at(real, many) == pytest.approx(kid.fd_at(real, few), rel=0.15)  # bei gleicher Zahl gleich groß
    groups = np.repeat([0, 1], [600, 200])
    picked = kid._subsample(np.random.default_rng(0), 800, 200, groups)
    assert (groups[picked] == 0).sum() == 150 and (groups[picked] == 1).sum() == 50  # Klassenanteile bleiben
    assert np.isfinite(kid.fd_at(real, many, groups=groups))


# --- Pixelraster-Treue ---------------------------------------------------------------------------------------------

def test_grid_fidelity_is_one_for_clean_pixel_art_and_lower_for_soft_or_shifted_grids():
    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8).repeat(8, 0).repeat(8, 1)
    assert grid_fidelity(big) == pytest.approx(1)
    soft = ndimage.gaussian_filter(big.astype(float), (2, 2, 0)).round().astype(np.uint8)
    shifted = np.roll(big, 4, axis=(0, 1))
    noise = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    assert 1 > grid_fidelity(soft) > grid_fidelity(shifted) > grid_fidelity(noise) and grid_fidelity(noise) < 0.1
    assert grid_fidelity(np.full((16, 16, 3), 7, np.uint8)) == 1  # einfarbig: keine Streuung, nichts zu bemängeln
    mask = np.zeros((16, 16), bool)
    mask[4:12, 4:12] = True
    outside_noise = big.copy()
    outside_noise[:16] = noise[:16]  # Störung nur in Blöcken außerhalb der Maske
    assert grid_fidelity(outside_noise, mask=mask) == pytest.approx(1) and grid_fidelity(outside_noise) < 1
    with pytest.raises(ValueError):
        grid_fidelity(np.zeros((20, 16, 3), np.uint8))


def test_lora_generation_records_grid_fidelity_and_the_gan_does_not(world):
    assert generate.main(gen_args(world, "l", "--per-class", "3")) == 0
    assert generate.main(gen_args(world, "g", "--per-class", "3")) == 0
    lora_meta = json.loads((folder_of(world, "l") / "meta.json").read_text(encoding="utf-8"))
    gan_meta = json.loads((folder_of(world, "g") / "meta.json").read_text(encoding="utf-8"))
    assert set(lora_meta["grid_fidelity"]) == {"wiese", "wald"}
    assert all(0 <= v <= 1 for v in lora_meta["grid_fidelity"].values())
    assert gan_meta["grid_fidelity"] is None


# --- Laufprotokoll ---------------------------------------------------------------------------------------------------

def test_data_digest_depends_on_content_not_on_the_folder(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder / "wiese").mkdir(parents=True)
        Image.new("RGB", (4, 4), (10, 20, 30)).save(tmp_path / folder / "wiese" / "x.png")
    first = protocol.data_digest(tmp_path / "a", ["wiese", "wald"])
    assert first["files"] == 1 and first["per_class"] == {"wiese": 1, "wald": 0}
    assert protocol.data_digest(tmp_path / "b", ["wiese", "wald"])["sha256"] == first["sha256"]
    Image.new("RGB", (4, 4), (10, 20, 31)).save(tmp_path / "b" / "wiese" / "x.png")
    assert protocol.data_digest(tmp_path / "b", ["wiese", "wald"])["sha256"] != first["sha256"]
    assert protocol.data_digest(tmp_path / "a", ["wiese"], file_list=[])["files"] == 0


def test_games_are_recognised_by_their_install_folder(monkeypatch):
    class Process:
        def __init__(self, exe, name):
            self.info = {"exe": exe, "name": name}

    running = [Process("D:\\Steam\\steam.exe", "steam.exe"), Process("D:\\Steam\\steamapps\\common\\Spiel\\spiel.exe", "spiel.exe"),
               Process(None, "System"), Process("C:\\Program Files\\Epic Games\\Anderes\\anderes.exe", "anderes.exe")]
    monkeypatch.setattr(protocol.psutil, "process_iter", lambda attrs: running)
    assert protocol.game_processes() == ["anderes.exe", "spiel.exe"]  # der Steam-Client selbst ist kein Spiel


def test_every_session_is_recorded_with_code_versions_and_games(tmp_path, monkeypatch, capsys):
    seen = iter([[], ["spiel.exe"], ["spiel.exe"], [], [], []] + [[]] * 50)
    monkeypatch.setattr(protocol, "game_processes", lambda: next(seen))
    events = []
    path = tmp_path / "r"
    from spritegen.training.runner import run_training

    data = {"data": {"sha256": "abc", "files": 3}}
    assert run_training(ToyTask(), path, settings(12, watch_games_seconds=1e-9), task_name="toy", stop_after=5,
                        log=events.append, protocol=data) == "pausiert"
    assert run_training(ToyTask(), path, settings(12), task_name="toy", log=events.append,
                        protocol={"data": {"sha256": "anders"}}) == "fertig"
    records = protocol.load(RunDir(path).protocol)
    assert [r["session"] for r in records] == [1, 2]
    assert (records[0]["start_step"], records[0]["end_step"], records[0]["status"]) == (0, 5, "pausiert")
    assert (records[1]["start_step"], records[1]["end_step"], records[1]["status"]) == (5, 12, "fertig")
    assert records[0]["versions"]["torch"] and records[0]["gpu"]["device"] == "cpu" and records[0]["data"]["sha256"] == "abc"
    assert records[0]["games"] == ["spiel.exe"] and records[0]["game_seconds"] > 0
    assert any("Spiel läuft: spiel.exe" in e for e in events) and any("Kein Spiel mehr" in e for e in events)
    assert any("Trainingsdaten unterscheiden sich" in e for e in events)
    summary = protocol.summarize(records)
    assert summary["sessions"] == 2 and summary["games"] == ["spiel.exe"] and summary["data_sha256"] == "abc"
    from spritegen.training import runs

    capsys.readouterr()
    assert runs.main(["--runs-dir", str(tmp_path), "status", "r"]) == 0
    out = capsys.readouterr().out
    assert "Protokoll: Code" in out and "Spiele liefen während des Trainings: spiel.exe" in out


def test_git_state_is_empty_outside_a_repository():
    with tempfile.TemporaryDirectory() as outside:  # tmp_path liegt im Projekt, also in dessen Repository
        assert protocol.git_info(Path(outside)) == {}
    info = protocol.git_info()
    if info:  # im Projekt-Repository
        assert len(info["commit"]) == 40 and isinstance(info["dirty"], bool)
        assert all(not name.startswith((" ", "M ")) for name in info["changed"])


def test_crash_closes_the_session_record(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "game_processes", lambda: [])

    def boom():
        raise OSError("Festplatte voll")

    with pytest.raises(OSError):
        train(tmp_path / "r", ToyTask(hooks={6: boom}))
    record = protocol.load(RunDir(tmp_path / "r").protocol)[0]
    assert record["status"] == "abgestürzt" and record["end_step"] == 4


# --- Auswertung -----------------------------------------------------------------------------------------------------

def metric(df, name, cls="pooled", run=None):
    rows = df[(df["metric"] == name) & (df["class"] == cls)]
    if run:
        rows = rows[rows["run"] == run]
    return rows["value"].astype(float).tolist()


def test_new_metrics_and_the_data_column_are_written(generated):
    assert evaluate.main(eval_args(generated, "l", "--bootstrap", "50")) == 0
    df = table(generated)
    assert set(df["data"]) == {"data"}  # Referenzordner der Testwelt heißt data/
    for cls in ("wiese", "wald", "pooled"):
        (low,), (value,), (high,) = metric(df, "kid_low", cls), metric(df, "kid", cls), metric(df, "kid_high", cls)
        assert low <= high and np.isfinite([low, value, high]).all()
        assert metric(df, "diversity", cls)[0] > 0 and metric(df, "unusable", cls)[0] in (0, 1)
        assert 0 <= metric(df, "grid_fidelity", cls)[0] <= 1
        assert metric(df, "fd", cls)[0] > 0
    assert metric(df, "step_ms")[0] > 0 and metric(df, "game_share")[0] == 0
    assert not metric(df, "kid_over_floor")  # ohne Rauschboden-Datei kein Abstand


def test_distance_to_the_noise_floor_uses_the_file_of_the_same_dataset(generated, capsys):
    pd.DataFrame({"class": ["wiese", "wald", "pooled"], "kid": [0.001, 0.002, 0.003], "fd": [1.0, 2.0, 3.0]}).to_csv(
        generated / "kid_rauschboden_data.csv", index=False)
    assert evaluate.main(eval_args(generated, "g", "--bootstrap", "0")) == 0
    df = table(generated)
    assert metric(df, "kid_over_floor")[0] == pytest.approx(metric(df, "kid")[0] - 0.003)
    assert metric(df, "kid_over_floor", "wald")[0] == pytest.approx(metric(df, "kid", "wald")[0] - 0.002)
    assert metric(df, "fd_over_floor", "wald")[0] == pytest.approx(metric(df, "fd", "wald")[0] - 2.0)
    assert not metric(df, "kid_low")  # --bootstrap 0
    assert "Rauschboden aus" in capsys.readouterr().out
    assert evaluate.main(eval_args(generated, "g", "--bootstrap", "0", "--no-floor")) == 0
    assert not metric(table(generated), "kid_over_floor")  # z. B. im Tuning gegen das Validierungsset
    pd.DataFrame({"class": ["pooled"], "kid": [0.001]}).to_csv(generated / "kid_rauschboden_data.csv", index=False)
    assert evaluate.main(eval_args(generated, "g", "--bootstrap", "0")) == 0  # ältere Datei ohne FD
    assert metric(table(generated), "kid_over_floor") and not metric(table(generated), "fd_over_floor")


def test_runs_with_too_many_duplicates_are_flagged_unusable(generated, capsys):
    rng = np.random.default_rng(0)
    snap = folder_of(generated, "g") / "snap"
    for path in sorted((snap / "wiese").glob("*.png")):  # Wiese: lauter verschiedene Sprites
        Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)).save(path)
    first = next(iter(sorted((snap / "wald").glob("*.png"))))
    for path in sorted((snap / "wald").glob("*.png"))[1:]:
        path.write_bytes(first.read_bytes())  # Wald: alle gleich, Kollaps
    assert evaluate.main(eval_args(generated, "g", "--bootstrap", "0")) == 0
    df = table(generated)
    assert metric(df, "unusable", "wald") == [1.0] and metric(df, "unusable", "wiese") == [0.0]
    assert metric(df, "unusable") == [1.0]  # gepoolt: eine unbrauchbare Klasse reicht
    out = capsys.readouterr().out
    assert "UNBRAUCHBAR" in out and "wald" in out.split("UNBRAUCHBAR")[1]


def test_several_snapshots_are_generated_and_evaluated_in_one_pass(world, monkeypatch, capsys):
    loads = []
    monkeypatch.setattr(kid, "load_inception", lambda device: loads.append(1) or fake_extractor)
    assert generate.main(gen_args(world, "g", "--per-class", "4", "--all-snapshots")) == 0
    assert folder_of(world, "g", 6).is_dir() and folder_of(world, "g", 12).is_dir()
    assert evaluate.main(eval_args(world, "g", "--all", "--bootstrap", "0")) == 0
    df = table(world)
    assert sorted(set(df["snapshot_step"])) == [6, 12] and len(loads) == 1  # Inception nur einmal geladen
    assert set(df[df["snapshot_step"] == 6]["step"]) == {6} and df[df["snapshot_step"] == 12]["step"].isna().all()
    assert not metric(df[df["snapshot_step"] == 6], "gpu_hours")  # Aufwand nur beim Endstand
    assert generate.main(gen_args(world, "l", "--per-class", "2", "--step", "6", "12")) == 0
    assert evaluate.main(eval_args(world, "l", "--step", "6", "12", "--no-kid")) == 0
    assert sorted(set(table(world).query("run == 'l'")["snapshot_step"])) == [6, 12]
    assert generate.main(gen_args(world, "g", "--step", "6", "12", "--out", str(world / "x"))) == 2


def test_old_results_without_the_data_column_are_kept(generated):
    old = pd.DataFrame([{"model": "gan", "data_level": 100, "seed": 0, "class": "pooled", "metric": "kid", "value": 0.1,
                         "step": np.nan, "run": "alt", "snapshot_step": 5, "shape": "hex"}])
    old.to_csv(generated / "results.csv", index=False)
    assert evaluate.main(eval_args(generated, "g", "--bootstrap", "0", "--no-kid")) == 0
    df = table(generated)
    assert list(df.columns) == evaluate.COLUMNS and "alt" in set(df["run"]) and df[df["run"] == "alt"]["data"].isna().all()


def test_dataset_name_and_step_timing(tmp_path):
    assert evaluate.dataset_name("data/sdxl3_hex/train") == "sdxl3_hex"
    assert evaluate.dataset_name("data/hex/val") == "hex" and evaluate.dataset_name("irgendwo/sprites") == "sprites"
    log = tmp_path / "log.csv"
    log.write_text("step,train_seconds,loss\n50,2.0,1\n100,4.0,1\n150,6.0,1\n200,30.0,1\n250,32.0,1\n", encoding="utf-8")
    assert evaluate.step_timing(log) == pytest.approx(40.0)  # Median: ein gestörter Abschnitt zählt nicht
    assert evaluate.step_timing(tmp_path / "fehlt.csv") is None


# --- Zusammenfassung über Seeds und Datensätze --------------------------------------------------------------------

def long_rows(data, model, seed, kid_value, unusable=0.0, level=100):
    base = {"model": model, "data_level": level, "seed": seed, "class": "pooled", "step": np.nan, "data": data}
    return [{**base, "metric": "kid", "value": kid_value}, {**base, "metric": "unusable", "value": unusable}]


def test_seed_table_gives_mean_spread_and_unusable_runs():
    from spritegen.evaluation import plots

    rows = [*long_rows("a", "gan", 0, 0.010), *long_rows("a", "gan", 1, 0.014, unusable=1.0), *long_rows("a", "gan", 2, 0.012),
            *long_rows("a", "lora", 0, 0.020)]
    rows.append({**rows[0], "step": 500.0, "value": 0.5})  # Verlaufswert, zählt nicht
    table = plots.seed_table(pd.DataFrame(rows))
    gan = table[(table["model"] == "gan") & (table["metric"] == "kid")].iloc[0]
    assert (gan["n"], gan["min"], gan["max"]) == (3, 0.010, 0.014)
    assert gan["mean"] == pytest.approx(0.012) and gan["sd"] == pytest.approx(0.002) and gan["unusable_runs"] == 1
    lora = table[(table["model"] == "lora") & (table["metric"] == "kid")].iloc[0]
    assert lora["n"] == 1 and np.isnan(lora["sd"])


def test_only_one_dataset_is_plotted(tmp_path, capsys):
    from spritegen.evaluation import plots

    rows = [*long_rows("alt", "gan", 0, 0.5), *long_rows("neu", "gan", 0, 0.01), *long_rows("neu", "lora", 0, 0.02)]
    pd.DataFrame(rows).to_csv(tmp_path / "r.csv", index=False)
    picked, data = plots.pick_dataset(pd.DataFrame(rows))
    assert data == "neu" and set(picked["data"]) == {"neu"}
    assert plots.pick_dataset(pd.DataFrame(rows), "alt")[0]["value"].max() == 0.5
    with pytest.raises(ValueError, match="vorhanden: alt, neu"):
        plots.pick_dataset(pd.DataFrame(rows), "gibt-es-nicht")
    without = pd.DataFrame(rows).drop(columns="data")
    assert plots.pick_dataset(without) == (without, None) or plots.pick_dataset(without)[1] is None
    assert plots.main(["--results", str(tmp_path / "r.csv"), "--out", str(tmp_path / "fig")]) == 0
    assert "Datensatz neu (weitere in der Tabelle: alt" in capsys.readouterr().out
    table = pd.read_csv(tmp_path / "fig" / "seed_tabelle.csv")
    assert set(table["data"]) == {"neu"}
    assert plots.main(["--results", str(tmp_path / "r.csv"), "--data", "nix", "--out", str(tmp_path / "fig")]) == 2
