"""Versuchsplan: Reihenfolge, Konfiguration je Lauf, Fortsetzen, Überspringen, Pause und Divergenz."""

import importlib
import json

import pandas as pd
import pytest
import yaml

from spritegen.data.composer import write_levels
from spritegen.evaluation import kid
from spritegen.training import experiment, lora, protocol
from spritegen.training.runner import RunDir, RunState

from .test_generate import gan_config
from .test_metrics import fake_extractor
from .tiny_sd import CLASSES, base_config, make_tiles, tiny_components


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Datensatz mit train/, val/ und levels/, Grundkonfigurationen beider Modelle und ein Versuchsplan."""
    data = tmp_path / "sets" / "mini"
    make_tiles(data / "train")
    make_tiles(data / "val", seed=7)
    train = {cls: [p.relative_to(data / "train").as_posix() for p in sorted((data / "train" / cls).glob("*.png"))] for cls in CLASSES}
    write_levels(data, train, [100, 50], [0, 1], seed=0)
    (tmp_path / "gan.yaml").write_text(yaml.safe_dump(gan_config(tmp_path)), encoding="utf-8")
    (tmp_path / "lora.yaml").write_text(yaml.safe_dump(base_config(tmp_path)), encoding="utf-8")
    (tmp_path / "data.yaml").write_text(yaml.safe_dump({"image_size": 16, "classes": CLASSES, "augment_classes": ["wiese"],
                                                         "background": [255, 0, 255]}), encoding="utf-8")
    plan = {"name": "t", "data": data.as_posix(), "models": ["gan", "lora"], "levels": [100, 50], "seeds": [0],
            "configs": {"gan": str(tmp_path / "gan.yaml"), "lora": str(tmp_path / "lora.yaml")},
            "overrides": {"gan": {"train": {"lr_g": 1e-3}}, "lora": {}},
            "generate": {"per_class": 4, "seed": 0},
            "checkpoints": {"per_class": 3, "seeds": [0], "steps": {"gan": [6], "lora": [6]}},
            "evaluate": {"bootstrap": 20}, "results": str(tmp_path / "results" / "results.csv")}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    monkeypatch.setattr(lora, "load_sd15", lambda *a, **k: tiny_components())
    monkeypatch.setattr(kid, "load_inception", lambda device: fake_extractor)
    monkeypatch.setattr(protocol, "game_processes", lambda: [])
    return tmp_path


def in_process(calls):
    def execute(module, argv):
        calls.append((module.rsplit(".", 1)[1], argv))
        return importlib.import_module(module).main(list(argv))
    return execute


def make(lab, calls, **kw):
    return experiment.Experiment(lab / "plan.yaml", lab / "runs", lab / "data.yaml", "cpu", lab / "cache",
                                 execute=in_process(calls), out_dir=lab / "out", log=lambda m: None, **kw)


def test_plan_order_names_and_run_configs(lab):
    exp = make(lab, [])
    assert [r.name for r in exp.runs] == ["gan-t-l100-s0", "lora-t-l100-s0", "gan-t-l050-s0", "lora-t-l050-s0"]
    assert exp.runs[0].checkpoints == [6]
    cfg = experiment.run_config(exp.plan, exp.runs[2])
    assert cfg["data"]["root"].endswith("sets/mini/train") and cfg["data"]["file_list"].endswith("levels/train_l050_s0.txt")
    assert cfg["train"]["seed"] == 0 and cfg["train"]["lr_g"] == 1e-3 and cfg["train"]["lr_d"] == 2e-4  # Tuning ergänzt nur
    plan = dict(exp.plan, seeds=[0, 1], checkpoints={"seeds": [0], "steps": {"gan": [6]}})
    runs = experiment.make_plan(plan)
    assert [r.seed for r in runs] == [0, 0, 0, 0, 1, 1, 1, 1]  # Seeds außen
    assert all(r.checkpoints == ([6] if r.seed == 0 and r.model == "gan" else []) for r in runs)
    assert experiment.deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}, "d": 4}) == {"a": {"b": 3, "c": 2}, "d": 4}


def test_the_whole_plan_runs_once_and_is_skipped_afterwards(lab):
    calls = []
    exp = make(lab, calls)
    assert exp.run_all() == 0
    df = pd.read_csv(lab / "results" / "results.csv")
    for run in exp.runs:
        rows = df[df["run"] == run.name]
        assert set(rows["snapshot_step"]) == {6, 12}, run.name  # Endstand und Verlaufspunkt
        assert set(rows["data_level"]) == {run.level} and set(rows["data"]) == {"mini"}
        assert RunState.load(RunDir(lab / "runs" / run.name).state).status == "fertig"
        assert (RunDir(lab / "runs" / run.name).protocol).is_file()
    assert (lab / "results" / "kid_rauschboden_mini.csv").is_file()  # Rauschboden vor der ersten Auswertung
    stages = [name for name, _ in calls]
    assert stages.count("gan") == 2 and stages.count("lora") == 2 and stages.count("generate") == 8
    assert stages.count("evaluate") == 5  # Rauschboden + je Lauf eine Auswertung über beide Schritte
    final = json.loads((lab / "runs" / "gan-t-l100-s0" / "generated" / "step_00000012" / "meta.json").read_text(encoding="utf-8"))
    assert final["per_class"] == 4
    table = exp.status_table()
    assert list(table["Messwerte"]) == ["ja"] * 4 and list(table["Verlauf"]) == ["1/1"] * 4
    assert table["KID ×1000"].notna().all()
    log = (lab / "out" / "ablauf.log").read_text(encoding="utf-8")
    assert "gan-t-l100-s0: Training startet" in log and "Plan vollständig." in log

    calls.clear()
    assert exp.run_all() == 0 and calls == []  # alles erledigt, nichts läuft doppelt


def test_a_paused_training_stops_the_plan_and_the_same_command_resumes(lab):
    calls = []
    exp = make(lab, calls)
    pausing = in_process(calls)
    exp.execute = lambda module, argv: pausing(module, [*argv, "--stop-after", "5"] if module.endswith(".gan") else argv)
    assert exp.run_all(model="gan") == 130
    state = RunState.load(RunDir(lab / "runs" / "gan-t-l100-s0").state)
    assert (state.status, state.step) == ("pausiert", 5)
    assert [name for name, _ in calls] == ["gan"]  # kein Erzeugen nach einem pausierten Training
    calls.clear()
    exp.execute = in_process(calls)
    assert exp.run_all(model="gan", max_runs=1) == 0
    assert RunState.load(RunDir(lab / "runs" / "gan-t-l100-s0").state).status == "fertig"
    assert "gan-t-l050-s0" not in {argv[1] for name, argv in calls if name == "gan"}  # --max-runs 1


@pytest.mark.parametrize("stage", ["generate", "evaluate"])
def test_ctrl_c_while_generating_or_evaluating_is_a_pause_not_an_error(lab, stage):
    calls = []
    exp = make(lab, calls)
    running = in_process(calls)
    hit = []

    def interrupt_once(module, argv):  # Strg+C: run_module meldet 130, die Stufe hat nichts Fertiges geschrieben
        if module.endswith("." + stage) and not hit:
            hit.append(argv)
            return 130
        return running(module, argv)

    exp.execute = interrupt_once
    assert exp.run_all(model="gan") == 130
    log = (lab / "out" / "ablauf.log").read_text(encoding="utf-8")
    assert "Fehler" not in log and "unterbrochen (Strg+C), läuft beim Fortsetzen von vorn" in log
    assert "gan-t-l100-s0: pausiert, Plan angehalten. Derselbe Befehl setzt fort." in log
    exp.execute = in_process(calls)
    assert exp.run_all(model="gan") == 0  # derselbe Befehl setzt fort


def test_classes_set_in_the_plan_also_apply_to_the_noise_floor(lab):
    """Composer-Daten ohne Haus: data.yaml nennt eine Klasse ohne Ordner, der Plan legt die Klassen selbst fest."""
    data_cfg = yaml.safe_load((lab / "data.yaml").read_text(encoding="utf-8"))
    (lab / "data.yaml").write_text(yaml.safe_dump(dict(data_cfg, classes=[*CLASSES, "haus"])), encoding="utf-8")
    plan = yaml.safe_load((lab / "plan.yaml").read_text(encoding="utf-8"))
    plan["overrides"] = {model: {"data": {"classes": CLASSES}} for model in ("gan", "lora")}
    (lab / "plan.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    calls = []
    exp = make(lab, calls)
    assert exp.run_all(model="gan", max_runs=1) == 0
    floor = pd.read_csv(lab / "results" / "kid_rauschboden_mini.csv")
    assert list(floor["class"]) == [*CLASSES, "pooled"]
    argv = next(argv for name, argv in calls if "--floor" in argv)
    at = argv.index("--classes")
    assert argv[at + 1:at + 1 + len(CLASSES)] == CLASSES


def test_a_failing_stage_is_still_an_error(lab):
    exp = make(lab, [])
    running = in_process([])
    exp.execute = lambda module, argv: 1 if module.endswith(".generate") else running(module, argv)
    assert exp.run_all(model="gan") == 1
    assert "gan-t-l100-s0: Fehler, Plan angehalten." in (lab / "out" / "ablauf.log").read_text(encoding="utf-8")


def test_a_diverged_run_is_skipped_and_the_plan_goes_on(lab):
    run = RunDir(lab / "runs" / "gan-t-l100-s0")
    run.make()
    RunState("gan-t-l100-s0", "gan", status="divergiert", total_steps=12).save(run.state)
    calls = []
    exp = make(lab, calls)
    assert exp.run_all(model="gan") == 0
    assert {argv[1] for name, argv in calls if name == "gan"} == {"gan-t-l050-s0"}
    assert exp.status_table().set_index("Lauf").loc["gan-t-l100-s0", "Training"] == "divergiert"


def test_dry_run_changes_nothing(lab, capsys):
    calls, said = [], []
    exp = experiment.Experiment(lab / "plan.yaml", lab / "runs", lab / "data.yaml", "cpu", execute=in_process(calls),
                                out_dir=lab / "out", log=said.append)
    assert exp.run_all(dry_run=True, max_runs=1) == 0
    assert calls == [] and not (lab / "runs").exists() and not (lab / "out").exists()
    assert any(s.startswith("würde trainieren: train-gan --run gan-t-l100-s0") for s in said)


def test_the_plan_command_prints_the_status(lab, capsys, monkeypatch):
    monkeypatch.setattr(experiment, "runs_dir", lambda: lab / "runs")
    assert experiment.main(["plan", "--config", str(lab / "plan.yaml")]) == 0
    out = capsys.readouterr().out
    assert "gan-t-l100-s0" in out and "0 von 4 Läufen fertig" in out


def test_ctrl_c_waits_for_the_training_to_save_instead_of_killing_it(monkeypatch):
    class Child:
        killed = False

        def __init__(self, *a, **k):
            self.waits = 0

        def wait(self):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt  # Strg+C trifft den Plan, das Kind pausiert und speichert
            return 0

        def kill(self):
            Child.killed = True

    monkeypatch.setattr(experiment.subprocess, "Popen", Child)
    assert experiment.run_module("spritegen.training.gan", []) == 0 and not Child.killed

    class Failing(Child):
        def wait(self):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt
            return 1

    monkeypatch.setattr(experiment.subprocess, "Popen", Failing)
    assert experiment.run_module("spritegen.evaluation.evaluate", []) == 130


def test_tuning_variants_are_trained_measured_against_val_and_ranked(lab, capsys, monkeypatch):
    plan = yaml.safe_load((lab / "plan.yaml").read_text(encoding="utf-8"))
    plan.update(name="tune", models=["gan"], levels=[100], seeds=[0], checkpoints={},
                variants={"gan": {"G1": {}, "G2": {"train": {"lr_g": 5e-4, "diffaug": {"prob": 0.5}}}}},
                evaluate={"reference": "val", "bootstrap": 0}, results=str(lab / "results" / "tuning.csv"))
    (lab / "tune.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    calls = []
    exp = experiment.Experiment(lab / "tune.yaml", lab / "runs", lab / "data.yaml", "cpu", execute=in_process(calls),
                                out_dir=lab / "out-tune", log=lambda m: None)
    assert [r.name for r in exp.runs] == ["gan-tune-g1-l100-s0", "gan-tune-g2-l100-s0"]
    cfg = experiment.run_config(exp.plan, exp.runs[1])
    assert cfg["train"]["lr_g"] == 5e-4 and cfg["train"]["diffaug"] == {"policy": ["translation"], "prob": 0.5}
    assert exp.run_all() == 0
    evaluations = [argv for name, argv in calls if name == "evaluate"]
    assert len(evaluations) == 2  # kein Rauschboden beim Tuning
    assert all("--no-floor" in argv and argv[argv.index("--reference") + 1].endswith("sets/mini/val") for argv in evaluations)
    assert not (lab / "results" / "kid_rauschboden_mini.csv").exists()
    ranking = exp.ranking()
    assert list(ranking["Variante"]) == sorted(ranking["Variante"], key=lambda v: ranking.set_index("Variante").loc[v, "KID ×1000"])
    assert "Variante" in exp.status_table().columns

    monkeypatch.setattr(experiment, "runs_dir", lambda: lab / "runs")
    capsys.readouterr()
    results = pd.read_csv(lab / "results" / "tuning.csv")
    results.loc[results["metric"] == "unusable", "value"] = 1.0  # der winzige Test-GAN kollabiert ohnehin
    results.to_csv(lab / "results" / "tuning.csv", index=False)
    assert experiment.main(["best", "--config", str(lab / "tune.yaml")]) == 0
    out = capsys.readouterr().out
    assert "Validierungsset" in out and "Noch kein fertiger, brauchbarer Lauf für: gan" in out and "overrides:" not in out

    results.loc[results["metric"] == "unusable", "value"] = 0.0
    kid_rows = (results["metric"] == "kid") & (results["class"] == "pooled")
    results.loc[kid_rows & (results["run"] == "gan-tune-g2-l100-s0"), "value"] = 0.0  # G2 gewinnt
    results.to_csv(lab / "results" / "tuning.csv", index=False)
    assert experiment.main(["best", "--config", str(lab / "tune.yaml")]) == 0
    winner = yaml.safe_load(capsys.readouterr().out.split("für `overrides` in configs/experiment.yaml:")[1])
    assert winner == {"overrides": {"gan": {"train": {"lr_g": 5e-4, "diffaug": {"prob": 0.5}}}}}


def test_unknown_reference_is_refused(lab):
    plan = yaml.safe_load((lab / "plan.yaml").read_text(encoding="utf-8"))
    plan["evaluate"] = {"reference": "test"}
    (lab / "bad.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    with pytest.raises(ValueError, match="train oder val"):
        make(lab, [], ).__class__(lab / "bad.yaml", lab / "runs", log=lambda m: None)


def test_sampling_values_of_the_lora_winner_are_compared_on_val(lab, capsys, monkeypatch):
    plan = yaml.safe_load((lab / "plan.yaml").read_text(encoding="utf-8"))
    plan.update(name="tune", models=["lora"], levels=[100], seeds=[0], checkpoints={}, overrides={},
                variants={"lora": {"L1": {}, "L4": {"model": {"rank": 8, "alpha": 8}}}},
                evaluate={"reference": "val", "bootstrap": 0}, results=str(lab / "results" / "tuning.csv"),
                sampling={"cfg": [2.0, 4.0], "steps": [2, 3], "per_class": 3, "results": str(lab / "results" / "sampling.csv")})
    (lab / "tune.yaml").write_text(yaml.safe_dump(plan), encoding="utf-8")
    calls = []
    exp = experiment.Experiment(lab / "tune.yaml", lab / "runs", lab / "data.yaml", "cpu", lab / "cache",
                                execute=in_process(calls), out_dir=lab / "out-tune", log=lambda m: None)
    assert exp.run_sampling(exp.runs[0], exp.sampling_settings()) == 2  # noch nicht trainiert
    assert exp.run_all() == 0
    tuning = pd.read_csv(lab / "results" / "tuning.csv")
    tuning.loc[tuning["metric"] == "unusable", "value"] = 0.0
    tuning.loc[(tuning["metric"] == "kid") & (tuning["class"] == "pooled") & (tuning["run"] == "lora-tune-l4-l100-s0"), "value"] = -1.0
    tuning.to_csv(lab / "results" / "tuning.csv", index=False)
    winner = exp.lora_winner()
    assert winner.name == "lora-tune-l4-l100-s0" and winner.override == {"model": {"rank": 8, "alpha": 8}}

    calls.clear()
    settings = exp.sampling_settings()
    assert exp.sampling_combos(settings) == [(2.0, 2), (4.0, 2), (2.0, 3), (4.0, 3)]
    assert exp.sampling_estimate(winner, settings) > 0
    assert exp.run_sampling(winner, settings) == 0
    generates = [argv for name, argv in calls if name == "generate"]
    evaluations = [argv for name, argv in calls if name == "evaluate"]
    assert len(generates) == len(evaluations) == 4
    assert generates[1][generates[1].index("--cfg") + 1] == "4" and generates[1][generates[1].index("--steps") + 1] == "2"
    assert all("--no-floor" in a and a[a.index("--reference") + 1].endswith("sets/mini/val") for a in evaluations)
    folder = exp.sampling_folder(winner.name, 4.0, 3)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["sampling"]["cfg"] == 4.0 and meta["sampling"]["steps"] == 3 and meta["per_class"] == 3
    assert not (lab / "runs" / winner.name / "generated" / "step_00000012" / "sampling").exists()  # eigener Ordner
    results = pd.read_csv(lab / "results" / "sampling.csv")
    assert set(results["run"]) == {f"{winner.name}@cfg{c:g}-steps{s}" for c, s in exp.sampling_combos(settings)}
    table = exp.sampling_table(winner, settings)
    assert table["KID ×1000"].notna().all() and {"Rastertreue", "ms je Sprite"} <= set(table.columns)

    calls.clear()
    assert exp.run_sampling(winner, settings) == 0 and not calls  # alles da: nichts neu

    results.loc[results["metric"] == "unusable", "value"] = 0.0
    best = (results["metric"] == "kid") & (results["class"] == "pooled") & (results["run"] == f"{winner.name}@cfg2-steps3")
    results.loc[best, "value"] = -1.0
    results.to_csv(lab / "results" / "sampling.csv", index=False)
    monkeypatch.setattr(experiment, "runs_dir", lambda: lab / "runs")
    monkeypatch.setattr(experiment, "PROJECT_ROOT", lab)  # ablauf.log nicht ins Projekt
    capsys.readouterr()
    assert experiment.main(["sampling", "--config", str(lab / "tune.yaml")]) == 0
    block = yaml.safe_load(capsys.readouterr().out.split("(Tuning-Gewinner plus Erzeugungswerte):")[1])
    assert block == {"overrides": {"lora": {"model": {"rank": 8, "alpha": 8}, "sample": {"cfg": 2.0, "steps": 3}}}}
    assert experiment.main(["sampling", "--config", str(lab / "tune.yaml"), "--run", "gan-gibt-es-nicht", "--dry-run"]) == 2
    assert not (lab / "outputs" / "experiment" / "tune" / "ablauf.log").exists()  # nur angezeigt, nichts zu tun


def test_evaluate_can_store_a_generated_folder_under_its_own_name(lab, capsys):
    from spritegen.evaluation import evaluate
    assert evaluate.main(["--run", "x", "--folder", "a", "--step", "1"]) == 2
    assert "--folder geht nicht" in capsys.readouterr().err


def test_pipeline_tunes_enters_the_winners_and_runs_the_main_plan(lab, monkeypatch):
    from spritegen.evaluation import evaluate
    monkeypatch.setattr(evaluate, "UNUSABLE_DUP_RATE", 1.1)  # der winzige Test-GAN kollabiert sonst
    tune = yaml.safe_load((lab / "plan.yaml").read_text(encoding="utf-8"))
    tune.update(name="tune", levels=[100], seeds=[0], checkpoints={}, overrides={},
                variants={"gan": {"G1": {}, "G2": {"train": {"lr_g": 5e-4}}}, "lora": {"L1": {}, "L2": {"train": {"lr": 5e-4}}}},
                evaluate={"reference": "val", "bootstrap": 0}, results=str(lab / "results" / "tuning.csv"),
                sampling={"cfg": [2.0, 4.0], "steps": [2], "per_class": 3, "results": str(lab / "results" / "sampling.csv")})
    (lab / "tune.yaml").write_text(yaml.safe_dump(tune), encoding="utf-8")
    main_path = lab / "plan.yaml"
    main_path.write_text("# Hauptplan, der Kommentar bleibt\n" + main_path.read_text(encoding="utf-8"), encoding="utf-8")
    calls = []
    kw = dict(runs_root=lab / "runs", data_config=lab / "data.yaml", device="cpu", latent_cache=lab / "cache",
              execute=in_process(calls), log=lambda m: None, out_root=lab / "out")

    assert experiment.run_pipeline(lab / "tune.yaml", main_path, dry_run=True, **kw) == 0 and not calls
    # im Hauptplan stehen schon andere overrides: Tuning läuft, eingetragen wird nichts, Hauptplan startet nicht
    assert experiment.run_pipeline(lab / "tune.yaml", main_path, **kw) == 1
    assert "lr_g: 0.001" in main_path.read_text(encoding="utf-8")
    assert not any("-t-" in argv[argv.index("--run") + 1] for name, argv in calls if "--run" in argv)
    assert "andere overrides" in (lab / "out" / "tune" / "ablauf.log").read_text(encoding="utf-8")

    text = main_path.read_text(encoding="utf-8")
    plan = yaml.safe_load(text)
    plan["overrides"] = {"gan": {}, "lora": {}}
    main_path.write_text("# Hauptplan, der Kommentar bleibt\n" + yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    calls.clear()
    assert experiment.run_pipeline(lab / "tune.yaml", main_path, **kw) == 0
    tuned = experiment.Experiment(lab / "tune.yaml", lab / "runs", log=lambda m: None)
    gan_winner = tuned.ranking().query("Modell == 'gan'").iloc[0]["Variante"]
    entered = yaml.safe_load(main_path.read_text(encoding="utf-8"))["overrides"]
    assert entered["gan"] == ({} if gan_winner == "G1" else {"train": {"lr_g": 5e-4}})
    assert set(entered["lora"]["sample"]) == {"cfg", "steps"} and entered["lora"]["sample"]["steps"] == 2
    assert main_path.read_text(encoding="utf-8").startswith("# Hauptplan, der Kommentar bleibt")
    assert "eingetragen von `experiment pipeline`" in main_path.read_text(encoding="utf-8")
    trained = [argv[argv.index("--run") + 1] for name, argv in calls if name in ("gan", "lora")]
    assert trained == ["gan-t-l100-s0", "lora-t-l100-s0", "gan-t-l050-s0", "lora-t-l050-s0"]  # nur noch der Hauptplan
    lora_cfg = yaml.safe_load((lab / "out" / "t" / "configs" / "lora-t-l100-s0.yaml").read_text(encoding="utf-8"))
    assert lora_cfg["sample"]["cfg"] == entered["lora"]["sample"]["cfg"] and lora_cfg["sample"]["steps"] == 2

    calls.clear()
    assert experiment.run_pipeline(lab / "tune.yaml", main_path, **kw) == 0 and not calls  # alles fertig


def test_overrides_block_is_replaced_without_touching_the_rest(tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text("name: x\n# Kommentar\noverrides:\n  gan: {}\n  lora: {}\n\ngenerate:  # bleibt\n  per_class: 5\n", encoding="utf-8")
    experiment.write_overrides(path, {"gan": {"train": {"lr_d": 4e-4}}, "lora": {"sample": {"cfg": 5.0, "steps": 30}}}, "Test")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("name: x\n# Kommentar\noverrides:") and text.endswith("\ngenerate:  # bleibt\n  per_class: 5\n")
    plan = yaml.safe_load(text)
    assert plan["overrides"]["gan"] == {"train": {"lr_d": 4e-4}} and plan["generate"] == {"per_class": 5}
    assert experiment.keep_awake(False) in (True, False)
