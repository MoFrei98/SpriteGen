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
