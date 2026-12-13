"""Versuchsplan abarbeiten: jedes Modell auf jeder Datenstufe mit jedem Seed, je Lauf Training, Erzeugen, Auswerten.

Aufruf:
    experiment plan                          Stand aller Läufe des Plans (configs/experiment.yaml)
    experiment run                           alles Offene nacheinander, fortsetzbar
    experiment run --model gan --max-runs 2  nur GAN-Läufe, höchstens zwei Läufe in dieser Sitzung
    experiment run --dry-run                 nur zeigen, was als Nächstes liefe
    experiment run --config configs/tuning.yaml     Tuning: 6 Konfigurationen je Modell (`variants`)
    experiment best --config configs/tuning.yaml    Rangfolge nach KID auf dem Validierungsset, Gewinner für den Plan

Tuning: Ein Plan mit `variants` trainiert je Modell jede Variante (Laufname <modell>-<name>-<variante>-l…-s…) und
misst mit `evaluate: {reference: val}` gegen das Validierungsset statt gegen die Trainingsdaten (Forschungsdesign:
Auswahl per KID auf dem Validierungsset). Den Gewinner trägt man unter `overrides` in configs/experiment.yaml ein.

Fortsetzen: derselbe Befehl. Fertige Läufe, vorhandene Sprites und vorhandene Messwerte werden übersprungen,
ein pausierter oder abgebrochener Lauf macht beim letzten Checkpoint weiter. Strg+C pausiert das laufende Training
(wie bei train-gan/train-lora) und beendet den Plan danach.

Jede Stufe läuft als eigener Prozess (train-gan/train-lora, generate, evaluate), so bleibt kein Speicher eines
Laufs im nächsten hängen und ein Absturz trifft nur die Stufe. Die Konfiguration je Lauf liegt unter
outputs/experiment/<name>/configs/, das Ablaufprotokoll mit Start, Ende und Ergebnis jeder Stufe in ablauf.log daneben.
Vor dem ersten Auswerten wird der KID-Rauschboden des Datensatzes berechnet, falls er fehlt.

Laufende Spiele verfälschen die gemessene Trainingszeit: der Plan warnt beim Start, das Training vermerkt sie im
Laufprotokoll (siehe `runs status NAME`).
"""

import argparse
import copy
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from spritegen.evaluation.evaluate import dataset_name, floor_file
from spritegen.training import protocol
from spritegen.training.runner import RunDir, RunState
from spritegen.training.runs import effective_status
from spritegen.utils.config import load_config
from spritegen.utils.paths import PROJECT_ROOT, project_path, runs_dir

MODULES = {"gan": "spritegen.training.gan", "lora": "spritegen.training.lora",
           "generate": "spritegen.generation.generate", "evaluate": "spritegen.evaluation.evaluate"}

Execute = Callable[[str, list[str]], int]


@dataclass
class PlannedRun:
    model: str
    level: int
    seed: int
    name: str
    checkpoints: list[int] = field(default_factory=list)
    variant: str | None = None
    override: dict = field(default_factory=dict)


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        out[key] = deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def make_plan(plan: dict) -> list[PlannedRun]:
    """Reihenfolge: Seeds außen, dann Datenstufen, dann Modelle (und deren Varianten). So liegt nach dem ersten Seed ein
    vollständiger Vergleich beider Modelle über alle Stufen vor."""
    checkpoints = plan.get("checkpoints") or {}
    runs = []
    for seed in plan["seeds"]:
        for level in plan["levels"]:
            for model in plan["models"]:
                steps = (checkpoints.get("steps") or {}).get(model, []) if seed in (checkpoints.get("seeds") or []) else []
                variants = ((plan.get("variants") or {}).get(model) or {None: {}}).items()
                for variant, override in variants:
                    middle = f"{plan['name']}-{variant.lower()}" if variant else plan["name"]
                    runs.append(PlannedRun(model, int(level), int(seed), f"{model}-{middle}-l{int(level):03d}-s{seed}",
                                           list(steps), variant, override or {}))
    return runs


def run_config(plan: dict, run: PlannedRun) -> dict:
    """Konfiguration eines Laufs: Grundkonfiguration des Modells, Tuning-Ergebnis (`overrides`) bzw. Tuning-Variante,
    Datensatz, Datenstufe und Seed."""
    cfg = deep_merge(load_config(project_path(plan["configs"][run.model])), (plan.get("overrides") or {}).get(run.model) or {})
    cfg = deep_merge(cfg, run.override)
    data = Path(plan["data"]).as_posix()
    cfg["data"]["root"] = f"{data}/train"
    cfg["data"]["file_list"] = f"{data}/levels/train_l{run.level:03d}_s{run.seed}.txt"
    cfg["train"]["seed"] = run.seed
    return cfg


class Experiment:
    def __init__(self, plan_path: Path, runs_root: Path | None = None, data_config: Path | None = None, device: str = "auto",
                 latent_cache: Path | None = None, execute: Execute | None = None, out_dir: Path | None = None,
                 log: Callable[[str], None] = print):
        self.plan_path = Path(plan_path)
        self.plan = load_config(self.plan_path)
        self.runs_root = Path(runs_root) if runs_root else runs_dir()
        self.data_config = data_config
        self.device = device
        self.latent_cache = latent_cache
        self.execute = execute or run_module
        self.out_dir = Path(out_dir) if out_dir else PROJECT_ROOT / "outputs" / "experiment" / self.plan["name"]
        self.results = project_path(self.plan.get("results", "outputs/results/results.csv"))
        self.runs = make_plan(self.plan)
        self.say = log
        self.reference = (self.plan.get("evaluate") or {}).get("reference", "train")
        if self.reference not in ("train", "val"):
            raise ValueError(f"evaluate.reference muss train oder val sein, nicht {self.reference}")

    # --- Stand -------------------------------------------------------------------------------------------------
    def state(self, run: PlannedRun) -> RunState | None:
        path = RunDir(self.runs_root / run.name).state
        return RunState.load(path) if path.exists() else None

    def total_steps(self, run: PlannedRun) -> int:
        state = self.state(run)
        return state.total_steps if state and state.total_steps else int(run_config(self.plan, run)["train"]["total_steps"])

    def generated(self, run: PlannedRun, step: int, per_class: int) -> bool:
        meta = RunDir(self.runs_root / run.name).path / "generated" / f"step_{step:08d}" / "meta.json"
        if not meta.is_file():
            return False
        return int(json.loads(meta.read_text(encoding="utf-8")).get("per_class", 0)) == per_class

    def measured(self, run: PlannedRun, step: int, table: pd.DataFrame | None = None) -> bool:
        table = self.read_results() if table is None else table
        if table.empty:
            return False
        rows = table[(table["run"] == run.name) & (table["snapshot_step"] == step) & (table["metric"] == "kid")]
        return not rows.empty

    def read_results(self) -> pd.DataFrame:
        columns = ["run", "snapshot_step", "class", "metric", "value"]
        return pd.read_csv(self.results) if self.results.is_file() else pd.DataFrame(columns=columns)

    @staticmethod
    def final_value(table: pd.DataFrame, run: PlannedRun, step: int, metric: str) -> float | None:
        rows = table[(table["run"] == run.name) & (table["snapshot_step"] == step) & (table["metric"] == metric)
                     & (table["class"] == "pooled")]
        return float(rows["value"].iloc[-1]) if len(rows) else None

    def status_table(self) -> pd.DataFrame:
        table, rows = self.read_results(), []
        per_class = int(self.plan["generate"]["per_class"])
        for run in self.runs:
            state = self.state(run)
            status = effective_status(RunDir(self.runs_root / run.name), state) if state else "neu"
            total = self.total_steps(run)
            kid, unusable = self.final_value(table, run, total, "kid"), self.final_value(table, run, total, "unusable")
            rows.append({"Lauf": run.name, "Modell": run.model, **({"Variante": run.variant} if run.variant else {}),
                         "Stufe %": run.level, "Seed": run.seed,
                         "Training": status if status != "läuft" or not state else f"läuft ({state.step}/{total})",
                         "Sprites": "ja" if self.generated(run, total, per_class) else "",
                         "Messwerte": "ja" if self.measured(run, total, table) else "",
                         "Verlauf": f"{sum(self.measured(run, s, table) for s in run.checkpoints)}/{len(run.checkpoints)}" if run.checkpoints else "",
                         "KID ×1000": None if kid is None else round(kid * 1000, 2),
                         "unbrauchbar": "JA" if unusable else "",
                         "GPU-h": round(state.train_seconds / 3600, 2) if state and state.train_seconds else None})
        return pd.DataFrame(rows)

    def ranking(self) -> pd.DataFrame:
        """Läufe je Modell nach gepooltem KID sortiert (beim Tuning gegen das Validierungsset), mit Intervall, FD,
        Diversität und Unbrauchbar-Kennzeichen. Unbrauchbare und unfertige Läufe stehen hinten."""
        table, rows = self.read_results(), []
        for run in self.runs:
            total = self.total_steps(run)
            value = lambda metric: self.final_value(table, run, total, metric)
            kid = value("kid")
            rows.append({"Modell": run.model, "Variante": run.variant or "", "Lauf": run.name,
                         "KID ×1000": None if kid is None else kid * 1000,
                         "von": None if value("kid_low") is None else value("kid_low") * 1000,
                         "bis": None if value("kid_high") is None else value("kid_high") * 1000,
                         "FD": value("fd"), "Diversität": value("diversity"), "unbrauchbar": bool(value("unusable")),
                         "Änderung": yaml.safe_dump(run.override, default_flow_style=True, sort_keys=False).strip() if run.override else "{}"})
        frame = pd.DataFrame(rows)
        frame["_offen"] = frame["KID ×1000"].isna()
        frame = frame.sort_values(["Modell", "_offen", "unbrauchbar", "KID ×1000"]).drop(columns="_offen")
        return frame.reset_index(drop=True)

    def done(self, run: PlannedRun, table: pd.DataFrame | None = None) -> bool:
        state, total = self.state(run), self.total_steps(run)
        if not state or state.status != "fertig":
            return bool(state and state.status == "divergiert")
        table = self.read_results() if table is None else table
        return self.measured(run, total, table) and all(self.measured(run, s, table) for s in run.checkpoints)

    # --- Ablauf --------------------------------------------------------------------------------------------------
    def common(self) -> list[str]:
        return ["--runs-dir", str(self.runs_root), "--device", self.device]

    def note(self, message: str) -> None:
        self.say(message)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "ablauf.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] {message}\n")

    def stage(self, label: str, module: str, argv: list[str]) -> int:
        self.note(f"{label} startet")
        start = time.perf_counter()
        code = self.execute(module, argv)
        self.note(f"{label} beendet mit Code {code} nach {(time.perf_counter() - start) / 60:.1f} min")
        return code

    def ensure_floor(self, dry_run: bool) -> bool:
        data = dataset_name(f"{self.plan['data']}/train")
        if self.reference == "val" or floor_file(self.results, data).is_file():
            return True  # beim Tuning ist das Validierungsset die Referenz, ein Rauschboden passt dann nicht
        shape = (load_config(project_path(self.plan["configs"][self.plan["models"][0]])).get("data") or {}).get("shape", "square")
        argv = ["--floor", "--reference", f"{self.plan['data']}/train", "--validation", f"{self.plan['data']}/val",
                "--shape", shape, "--results", str(self.results), "--device", self.device,
                "--bootstrap", str((self.plan.get("evaluate") or {}).get("bootstrap", 1000))]
        if self.data_config:
            argv += ["--data-config", str(self.data_config)]
        if dry_run:
            self.say(f"würde Rauschboden rechnen: evaluate {' '.join(argv)}")
            return True
        return self.stage(f"Rauschboden {data}", MODULES["evaluate"], argv) == 0

    def run_one(self, run: PlannedRun, dry_run: bool = False) -> str:
        """Trainiert, erzeugt und wertet einen Lauf aus, soweit noch offen. Gibt "fertig", "pausiert",
        "divergiert" oder "fehler" zurück."""
        config_path = self.out_dir / "configs" / f"{run.name}.yaml"
        state = self.state(run)
        per_class = int(self.plan["generate"]["per_class"])
        gen_seed = str((self.plan.get("generate") or {}).get("seed", 0))
        bootstrap = str((self.plan.get("evaluate") or {}).get("bootstrap", 1000))
        extra = ["--data-config", str(self.data_config)] if self.data_config else []

        if not state or state.status != "fertig":
            if state and state.status == "divergiert":
                self.note(f"{run.name}: divergiert, übersprungen (zählt als unbrauchbar)")
                return "divergiert"
            argv = ["--run", run.name, "--config", str(config_path), *self.common(), *extra]
            if run.model == "lora" and self.latent_cache:
                argv += ["--latent-cache", str(self.latent_cache)]
            if dry_run:
                self.say(f"würde trainieren: train-{run.model} {' '.join(argv)}")
                return "pausiert"
            if not (state and RunDir(self.runs_root / run.name).config.exists()):
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_text(yaml.safe_dump(run_config(self.plan, run), allow_unicode=True, sort_keys=False),
                                       encoding="utf-8")
            code = self.stage(f"{run.name}: Training", MODULES[run.model], argv)
            state = self.state(run)
            if code == 3 or (state and state.status == "divergiert"):
                return "divergiert"
            if code != 0 or not state or state.status != "fertig":
                return "pausiert" if code in (0, 130) else "fehler"

        total = state.total_steps
        snapshots = [s for s in run.checkpoints if s < total]
        work = [(total, per_class), *((s, int(self.plan["checkpoints"]["per_class"])) for s in snapshots)]
        for step, count in work:
            if not self.generated(run, step, count):
                argv = ["--run", run.name, "--step", str(step), "--per-class", str(count), "--seed", gen_seed, *self.common()]
                if dry_run:
                    self.say(f"würde erzeugen: generate {' '.join(argv)}")
                    continue
                if self.stage(f"{run.name}: Erzeugen Schritt {step}", MODULES["generate"], argv) != 0:
                    return "fehler"
        table = self.read_results()
        todo = [step for step, _ in work if not self.measured(run, step, table)]
        if todo:
            argv = ["--run", run.name, "--step", *map(str, todo), "--results", str(self.results), "--bootstrap", bootstrap,
                    *self.common(), *extra]
            if self.reference == "val":
                argv += ["--reference", f"{Path(self.plan['data']).as_posix()}/val", "--no-floor"]
            if dry_run:
                self.say(f"würde auswerten: evaluate {' '.join(argv)}")
                return "pausiert"
            if not self.ensure_floor(dry_run):
                return "fehler"
            if self.stage(f"{run.name}: Auswertung {', '.join(map(str, todo))}", MODULES["evaluate"], argv) != 0:
                return "fehler"
        return "fertig"

    def run_all(self, model: str | None = None, max_runs: int | None = None, dry_run: bool = False) -> int:
        games = protocol.game_processes()
        if games and not dry_run:
            self.note(f"WARNUNG: Es läuft ein Spiel ({', '.join(games)}). Die GPU-Zeiten werden gestört, das Training vermerkt es.")
        started = 0
        for run in self.runs:
            if model and run.model != model:
                continue
            if self.done(run):
                continue
            if max_runs is not None and started >= max_runs:
                (self.say if dry_run else self.note)(f"--max-runs {max_runs} erreicht, Plan angehalten.")
                break
            started += 1
            result = self.run_one(run, dry_run)
            if dry_run:
                continue
            if result == "pausiert":
                self.note(f"{run.name}: pausiert, Plan angehalten. Derselbe Befehl setzt fort.")
                return 130
            if result == "fehler":
                self.note(f"{run.name}: Fehler, Plan angehalten. Ausgabe oben und ablauf.log prüfen.")
                return 1
        open_runs = [r.name for r in self.runs if (not model or r.model == model) and not self.done(r)]
        if not dry_run:
            self.note("Plan vollständig." if not open_runs else f"Noch offen: {len(open_runs)} Läufe.")
        return 0


def run_module(module: str, argv: list[str]) -> int:
    """Startet eine Stufe als eigenen Prozess im Projektordner (relative Datenpfade der Konfigurationen gelten dort).

    Strg+C erreicht auch den Kindprozess. Das Training pausiert dann selbst und speichert, deshalb wird hier weiter
    gewartet statt den Prozess zu beenden (subprocess.call würde ihn mitten im Speichern abschießen). Ein Kind, das
    nach Strg+C mit Fehler endet (Erzeugen, Auswerten), meldet 130.
    """
    process = subprocess.Popen([sys.executable, "-m", module, *argv], cwd=PROJECT_ROOT)
    interrupted = False
    while True:
        try:
            code = process.wait()
            break
        except KeyboardInterrupt:
            interrupted = True
    return 130 if interrupted and code != 0 else code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=("plan", "run", "best"), default="plan")
    ap.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    ap.add_argument("--model", choices=("gan", "lora"), help="nur Läufe dieses Modells")
    ap.add_argument("--max-runs", type=int, help="höchstens so viele Läufe in dieser Sitzung beginnen")
    ap.add_argument("--dry-run", action="store_true", help="nur zeigen, was liefe")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-config", type=Path, help="an alle Stufen weitergereicht, Standard configs/data.yaml")
    ap.add_argument("--latent-cache", type=Path, help="Latent-Cache für das LoRA-Training")
    ap.add_argument("--runs-dir", type=Path, help="Ordner der Läufe, Standard <ml_root>/runs")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace", line_buffering=True)

    experiment = Experiment(project_path(args.config), args.runs_dir, args.data_config, args.device, args.latent_cache)
    if args.command == "best":
        ranking = experiment.ranking()
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70):
            print(ranking.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.2f}"))
        reference = "Validierungsset" if experiment.reference == "val" else "Trainingsdaten"
        print(f"\nSortiert nach gepooltem KID gegen das {reference}, unbrauchbare und offene Läufe hinten.")
        winners = {model: group.iloc[0] for model, group in ranking.groupby("Modell", sort=False)
                   if pd.notna(group.iloc[0]["KID ×1000"]) and not group.iloc[0]["unbrauchbar"]}
        missing = [model for model in experiment.plan["models"] if model not in winners]
        if missing:
            print(f"Noch kein fertiger, brauchbarer Lauf für: {', '.join(missing)}")
        if winners:
            overrides = {model: next(r.override for r in experiment.runs if r.name == row["Lauf"]) for model, row in winners.items()}
            print("Gewinner je Modell, für `overrides` in configs/experiment.yaml:\n")
            print(yaml.safe_dump({"overrides": overrides}, allow_unicode=True, sort_keys=False))
        return 0
    if args.command == "plan":
        table = experiment.status_table()
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(table.fillna("").to_string(index=False))
        done = sum(experiment.done(r) for r in experiment.runs)
        print(f"\n{done} von {len(experiment.runs)} Läufen fertig ausgewertet. Datensatz {experiment.plan['data']}, "
              f"Ergebnisse in {experiment.results}")
        return 0
    return experiment.run_all(args.model, args.max_runs, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
