"""Versuchsplan abarbeiten: jedes Modell auf jeder Datenstufe mit jedem Seed, je Lauf Training, Erzeugen, Auswerten.

Aufruf:
    experiment plan                          Stand aller Läufe des Plans (configs/experiment.yaml)
    experiment run                           alles Offene nacheinander, fortsetzbar
    experiment run --model gan --max-runs 2  nur GAN-Läufe, höchstens zwei Läufe in dieser Sitzung
    experiment run --dry-run                 nur zeigen, was als Nächstes liefe
    experiment run --config configs/tuning.yaml     Tuning: 6 Konfigurationen je Modell (`variants`)
    experiment best --config configs/tuning.yaml    Rangfolge nach KID auf dem Validierungsset, Gewinner für den Plan
    experiment sampling --config configs/tuning.yaml    Erzeugungswerte (Guidance, Schritte) des LoRA-Gewinners
    experiment pipeline                      alles am Stück: Tuning, Gewinner, Erzeugungswerte, Eintragen, Hauptlauf

Tuning: Ein Plan mit `variants` trainiert je Modell jede Variante (Laufname <modell>-<name>-<variante>-l…-s…) und
misst mit `evaluate: {reference: val}` gegen das Validierungsset statt gegen die Trainingsdaten (Forschungsdesign:
Auswahl per KID auf dem Validierungsset). Den Gewinner trägt man unter `overrides` in configs/experiment.yaml ein.

Erzeugungswerte: `sampling` erzeugt mit dem fertigen LoRA-Gewinner des Tunings (oder `--run NAME`) für jede Kombination
aus `sampling.cfg` und `sampling.steps` des Plans Sprites aus demselben Startrauschen, ohne neues Training, und misst
sie wie im Tuning gegen das Validierungsset (Ergebnisse in `sampling.results`, Name in der Spalte run
<lauf>@cfg<wert>-steps<zahl>). Am Ende stehen die Rangfolge und der vollständige `overrides`-Block fürs LoRA
(Tuning-Gewinner plus `sample: {cfg, steps}`). Derselbe Befehl setzt fort und zeigt danach nur noch die Rangfolge.

Pipeline: `pipeline` arbeitet erst den Tuning-Plan ab (--tuning, Standard configs/tuning.yaml), nimmt je Modell den
Gewinner (gepoolter KID auf dem Validierungsset, brauchbar), bestimmt die Erzeugungswerte des LoRA-Gewinners
(`sampling`), trägt beides unter `overrides` in den Hauptplan (--config) ein und startet dann den Hauptplan. Sie hält
an, statt zu raten: wenn ein Modell keinen brauchbaren Gewinner hat, wenn im Hauptplan schon andere `overrides` stehen
oder wenn dort schon Läufe mit den alten Einstellungen begonnen haben. Derselbe Befehl setzt an jeder Stelle fort.

Fortsetzen: derselbe Befehl. Fertige Läufe, vorhandene Sprites und vorhandene Messwerte werden übersprungen,
ein pausierter oder abgebrochener Lauf macht beim letzten Checkpoint weiter. Strg+C pausiert das laufende Training
(wie bei train-gan/train-lora) und beendet den Plan danach. Beim Erzeugen oder Auswerten ist Strg+C ebenfalls eine
Pause (Code 130), die angefangene Stufe läuft beim Fortsetzen von vorn.

Jede Stufe läuft als eigener Prozess (train-gan/train-lora, generate, evaluate), so bleibt kein Speicher eines
Laufs im nächsten hängen und ein Absturz trifft nur die Stufe. Die Konfiguration je Lauf liegt unter
outputs/experiment/<name>/configs/, das Ablaufprotokoll mit Start, Ende und Ergebnis jeder Stufe in ablauf.log daneben.
Vor dem ersten Auswerten wird der KID-Rauschboden des Datensatzes berechnet, falls er fehlt.

Wach halten: Solange `run`, `sampling` oder `pipeline` arbeiten, schläft Windows im Leerlauf nicht ein (der Bildschirm
darf ausgehen). Wer selbst „Energie sparen“ wählt oder den Deckel schließt, hält den Plan trotzdem an.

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

SAMPLING_DEFAULTS = {"cfg": [3.0, 5.0, 7.5, 10.0], "steps": [20, 30], "per_class": 200}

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

    def lora_winner(self) -> PlannedRun | None:
        """Bester fertiger, brauchbarer LoRA-Lauf des Plans nach `ranking`, None ohne einen."""
        ranking = self.ranking()
        usable = ranking[(ranking["Modell"] == "lora") & ranking["KID ×1000"].notna() & ~ranking["unbrauchbar"].astype(bool)]
        return next((r for r in self.runs if r.name == usable.iloc[0]["Lauf"]), None) if len(usable) else None

    # --- Erzeugungswerte des LoRA ------------------------------------------------------------------------------
    def sampling_settings(self, cfgs: list[float] | None = None, steps: list[int] | None = None) -> dict:
        settings = dict(SAMPLING_DEFAULTS, **(self.plan.get("sampling") or {}))
        settings["cfg"] = [float(v) for v in (cfgs or settings["cfg"])]
        settings["steps"] = [int(v) for v in (steps or settings["steps"])]
        settings["results"] = project_path(settings.get("results") or self.results.parent / "sampling.csv")
        return settings

    @staticmethod
    def sampling_combos(settings: dict) -> list[tuple[float, int]]:
        return [(cfg, steps) for steps in settings["steps"] for cfg in settings["cfg"]]  # weniger Schritte zuerst

    @staticmethod
    def sampling_label(run_name: str, cfg: float, steps: int) -> str:
        return f"{run_name}@cfg{cfg:g}-steps{steps}"

    def sampling_folder(self, run_name: str, cfg: float, steps: int) -> Path:
        return self.runs_root / run_name / "generated" / "sampling" / f"cfg{cfg:g}_steps{steps}"

    @staticmethod
    def sampled(folder: Path, cfg: float, steps: int, per_class: int) -> bool:
        meta = folder / "meta.json"
        if not meta.is_file():
            return False
        info = json.loads(meta.read_text(encoding="utf-8"))
        used = info.get("sampling") or {}
        return (int(info.get("per_class", 0)) == per_class and int(used.get("steps", -1)) == steps
                and float(used.get("cfg", -1)) == cfg)

    @staticmethod
    def read_table(path: Path) -> pd.DataFrame:
        return pd.read_csv(path) if Path(path).is_file() else pd.DataFrame(columns=["run", "class", "metric", "value"])

    @staticmethod
    def pooled_value(table: pd.DataFrame, name: str, metric: str) -> float | None:
        rows = table[(table["run"] == name) & (table["metric"] == metric) & (table["class"] == "pooled")]
        return float(rows["value"].iloc[-1]) if len(rows) else None

    def sampling_estimate(self, run: PlannedRun, settings: dict) -> float | None:
        """Geschätzte Minuten für alle noch offenen Kombinationen, aus der Erzeugungszeit des Laufs (je Sprite und
        Schritt) plus etwa einer Minute Auswertung je Kombination. None, wenn der Lauf noch nichts erzeugt hat."""
        metas = sorted((self.runs_root / run.name / "generated").glob("step_*/meta.json"))
        if not metas:
            return None
        meta = json.loads(metas[-1].read_text(encoding="utf-8"))
        used = meta.get("sampling") or {}
        if not used.get("steps") or not meta.get("latency_ms"):
            return None
        per_step = meta["latency_ms"] / used["steps"] / 1000  # Sekunden je Sprite und Schritt
        sprites = int(settings["per_class"]) * len(meta["classes"])
        todo = [(c, s) for c, s in self.sampling_combos(settings)
                if not self.sampled(self.sampling_folder(run.name, c, s), c, s, int(settings["per_class"]))]
        return sum(per_step * steps * sprites / 60 + 1 for _, steps in todo)

    def run_sampling(self, run: PlannedRun, settings: dict, dry_run: bool = False) -> int:
        """Erzeugt und misst alle offenen Kombinationen aus Guidance und Schritten. 0 fertig, 1 Fehler, 2 Lauf nicht
        fertig, 130 unterbrochen."""
        state = self.state(run)
        if not state or state.status != "fertig":
            self.say(f"{run.name} ist nicht fertig trainiert (Status {state.status if state else 'neu'}).")
            return 2
        per_class, results = int(settings["per_class"]), settings["results"]
        seed = str(settings.get("seed", (self.plan.get("generate") or {}).get("seed", 0)))
        bootstrap = str((self.plan.get("evaluate") or {}).get("bootstrap", 1000))
        extra = ["--data-config", str(self.data_config)] if self.data_config else []
        reference = f"{Path(self.plan['data']).as_posix()}/val"
        open_work = [(c, s) for c, s in self.sampling_combos(settings)
                     if not self.sampled(self.sampling_folder(run.name, c, s), c, s, per_class)
                     or self.pooled_value(self.read_table(results), self.sampling_label(run.name, c, s), "kid") is None]
        if open_work and not dry_run:
            games = protocol.game_processes()
            if games:
                self.note(f"WARNUNG: Es läuft ein Spiel ({', '.join(games)}). Die gemessene Erzeugungszeit wird gestört.")
            minutes = self.sampling_estimate(run, settings)
            self.note(f"Erzeugungswerte für {run.name}: Guidance {settings['cfg']} × Schritte {settings['steps']}, "
                      f"{per_class} je Klasse" + (f", geschätzt {minutes:.0f} min" if minutes else ""))
        for cfg, steps in open_work:
            label, folder = self.sampling_label(run.name, cfg, steps), self.sampling_folder(run.name, cfg, steps)
            if not self.sampled(folder, cfg, steps, per_class):
                argv = ["--run", run.name, "--per-class", str(per_class), "--seed", seed, "--cfg", f"{cfg:g}",
                        "--steps", str(steps), "--out", str(folder), *self.common()]
                if dry_run:
                    self.say(f"würde erzeugen: generate {' '.join(argv)}")
                else:
                    code = self.stage(f"{label}: Erzeugen", MODULES["generate"], argv)
                    if code != 0:
                        return 130 if code == 130 else 1
            if self.pooled_value(self.read_table(results), label, "kid") is None:
                argv = ["--run", run.name, "--folder", str(folder), "--label", label, "--reference", reference, "--no-floor",
                        "--results", str(results), "--bootstrap", bootstrap, *self.common(), *extra]
                if dry_run:
                    self.say(f"würde auswerten: evaluate {' '.join(argv)}")
                else:
                    code = self.stage(f"{label}: Auswertung", MODULES["evaluate"], argv)
                    if code != 0:
                        return 130 if code == 130 else 1
        return 0

    def sampling_table(self, run: PlannedRun, settings: dict) -> pd.DataFrame:
        """Kombinationen nach gepooltem KID gegen das Validierungsset, unbrauchbare und offene hinten."""
        table, rows = self.read_table(settings["results"]), []
        for cfg, steps in self.sampling_combos(settings):
            label = self.sampling_label(run.name, cfg, steps)
            value = lambda metric: self.pooled_value(table, label, metric)
            scaled = lambda metric: None if value(metric) is None else value(metric) * 1000
            rows.append({"Guidance": cfg, "Schritte": steps, "KID ×1000": scaled("kid"), "von": scaled("kid_low"),
                         "bis": scaled("kid_high"), "FD": value("fd"), "Diversität": value("diversity"),
                         "Rastertreue": value("grid_fidelity"), "Farbabstand roh": value("palette_dist_raw"),
                         "ms je Sprite": value("latency_ms"), "unbrauchbar": bool(value("unusable"))})
        frame = pd.DataFrame(rows)
        frame["_offen"] = frame["KID ×1000"].isna()
        return frame.sort_values(["_offen", "unbrauchbar", "KID ×1000"]).drop(columns="_offen").reset_index(drop=True)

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

    def stopped(self, run: PlannedRun, label: str, code: int) -> str:
        """Ergebnis eines Laufs nach einer Stufe, die nicht mit 0 endete. Code 130 heißt Strg+C, also Pause: Erzeugen und
        Auswerten speichern nichts Halbes, die Stufe läuft beim Fortsetzen von vorn."""
        if code == 130:
            self.note(f"{run.name}: {label} unterbrochen (Strg+C), läuft beim Fortsetzen von vorn")
            return "pausiert"
        return "fehler"

    def ensure_floor(self, dry_run: bool) -> int:
        """Rechnet den Rauschboden des Datensatzes, falls er fehlt. Gibt den Code der Stufe zurück (0: vorhanden)."""
        data = dataset_name(f"{self.plan['data']}/train")
        if self.reference == "val" or floor_file(self.results, data).is_file():
            return 0  # beim Tuning ist das Validierungsset die Referenz, ein Rauschboden passt dann nicht
        cfg = run_config(self.plan, self.runs[0])["data"]  # mit `overrides`, z. B. andere Klassen als in data.yaml
        argv = ["--floor", "--reference", f"{self.plan['data']}/train", "--validation", f"{self.plan['data']}/val",
                "--shape", cfg.get("shape", "square"), "--results", str(self.results), "--device", self.device,
                "--bootstrap", str((self.plan.get("evaluate") or {}).get("bootstrap", 1000))]
        if cfg.get("classes"):
            argv += ["--classes", *cfg["classes"]]
        if self.data_config:
            argv += ["--data-config", str(self.data_config)]
        if dry_run:
            self.say(f"würde Rauschboden rechnen: evaluate {' '.join(argv)}")
            return 0
        return self.stage(f"Rauschboden {data}", MODULES["evaluate"], argv)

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
                code = self.stage(f"{run.name}: Erzeugen Schritt {step}", MODULES["generate"], argv)
                if code != 0:
                    return self.stopped(run, f"Erzeugen Schritt {step}", code)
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
            code = self.ensure_floor(dry_run)
            if code != 0:
                return self.stopped(run, "Rauschboden", code)
            code = self.stage(f"{run.name}: Auswertung {', '.join(map(str, todo))}", MODULES["evaluate"], argv)
            if code != 0:
                return self.stopped(run, "Auswertung", code)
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


def keep_awake(on: bool) -> bool:
    """Windows: verhindert das Einschlafen im Leerlauf (on) bzw. gibt es wieder frei. Gibt zurück, ob es gesetzt wurde."""
    if sys.platform != "win32":
        return False
    import ctypes
    es_continuous, es_system_required = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | (es_system_required if on else 0)))


def current_overrides(plan: dict, models: list[str]) -> dict:
    return {model: ((plan.get("overrides") or {}).get(model) or {}) for model in models}


def write_overrides(plan_path: Path, overrides: dict, note: str) -> None:
    """Ersetzt den Block `overrides:` der Plan-Datei. Kommentare und alle übrigen Zeilen bleiben, wie sie sind."""
    lines = plan_path.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if line.startswith("overrides:")), None)
    block = [f"overrides:                    # {note}\n"]
    block += [f"  {model}: {yaml.safe_dump(value or {}, default_flow_style=True, width=1000).strip()}\n"
              for model, value in overrides.items()]
    if start is None:
        lines += ["\n", *block]
    else:
        end = start + 1
        while end < len(lines) and lines[end][:1] in (" ", "\t"):
            end += 1
        lines[start:end] = block
    text = "".join(lines)
    if (yaml.safe_load(text).get("overrides") or {}) != overrides:
        raise ValueError(f"overrides in {plan_path} ließen sich nicht sauber eintragen")
    plan_path.write_text(text, encoding="utf-8")


def run_pipeline(tuning_path: Path, main_path: Path, dry_run: bool = False, out_root: Path | None = None, **kw) -> int:
    """Tuning, Gewinner, Erzeugungswerte, Eintragen, Hauptplan. 0 fertig, 1 angehalten (Grund im Ablauf), 130 pausiert."""
    make = lambda path: Experiment(path, out_dir=(out_root / load_config(path)["name"]) if out_root else None, **kw)
    tuning, main_plan = make(tuning_path), load_config(main_path)
    say = tuning.say if dry_run else tuning.note
    code = tuning.run_all(dry_run=dry_run)
    if dry_run:
        tuning.say(f"danach: Gewinner je Modell, Erzeugungswerte des LoRA-Gewinners, Eintragen unter `overrides` in "
                   f"{main_path.name}, dann der Hauptplan ({len(make_plan(main_plan))} Läufe)")
        return code
    if code != 0:
        return code
    if any(not tuning.done(run) for run in tuning.runs):
        say("Pipeline angehalten: Das Tuning ist nicht vollständig.")
        return 1

    ranking = tuning.ranking()
    winners = {}
    for model in main_plan["models"]:
        usable = ranking[(ranking["Modell"] == model) & ranking["KID ×1000"].notna() & ~ranking["unbrauchbar"].astype(bool)]
        if not len(usable):
            say(f"Pipeline angehalten: kein brauchbarer Tuning-Lauf für {model}. Bitte selbst entscheiden "
                f"(experiment best --config {tuning_path.name}).")
            return 1
        winners[model] = next(r for r in tuning.runs if r.name == usable.iloc[0]["Lauf"])
    overrides = {model: copy.deepcopy(run.override) for model, run in winners.items()}
    chosen = ", ".join(f"{model} {run.variant or run.name}" for model, run in winners.items())

    if "lora" in winners:
        settings = tuning.sampling_settings()
        code = tuning.run_sampling(winners["lora"], settings)
        if code != 0:
            return code
        table = tuning.sampling_table(winners["lora"], settings)
        best = table[table["KID ×1000"].notna() & ~table["unbrauchbar"]]
        if not len(best):
            say("Pipeline angehalten: keine brauchbaren Erzeugungswerte für das LoRA.")
            return 1
        sample = {"cfg": float(best.iloc[0]["Guidance"]), "steps": int(best.iloc[0]["Schritte"])}
        overrides["lora"] = deep_merge(overrides["lora"], {"sample": sample})
        chosen += f", Guidance {sample['cfg']:g}, {sample['steps']} Schritte"

    current = current_overrides(main_plan, list(overrides))
    if current != overrides:
        if any(current.values()):
            say(f"Pipeline angehalten: In {main_path.name} stehen schon andere overrides ({current}). Gewinner wären "
                f"{overrides}. Bitte selbst entscheiden und eintragen, dann denselben Befehl erneut starten.")
            return 1
        started = [run.name for run in make_plan(main_plan) if (tuning.runs_root / run.name / "state.json").exists()]
        if started:
            say(f"Pipeline angehalten: {len(started)} Läufe des Hauptplans haben schon ohne Tuning-Ergebnis begonnen "
                f"({', '.join(started[:3])} …). Bitte selbst entscheiden.")
            return 1
        write_overrides(main_path, overrides, f"eingetragen von `experiment pipeline` am {datetime.now():%d.%m.%Y}: {chosen}")
        say(f"Tuning-Ergebnis in {main_path.name} eingetragen ({chosen}): {overrides}")
    main = make(main_path)
    main.note(f"Hauptplan startet mit overrides {overrides}")
    return main.run_all()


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


def sampling_command(experiment: Experiment, args) -> int:
    if args.run:
        run = next((r for r in experiment.runs if r.name == args.run), None) or PlannedRun("lora", 0, 0, args.run)
        state = experiment.state(run)
        if state and state.task != "lora":
            print(f"{args.run} ist kein LoRA-Lauf.", file=sys.stderr)
            return 2
    else:
        run = experiment.lora_winner()
        if run is None:
            print("Noch kein fertiger, brauchbarer LoRA-Lauf in diesem Plan. Erst das Tuning laufen lassen "
                  "(experiment run --config ...) oder einen Lauf mit --run angeben.", file=sys.stderr)
            return 2
    settings = experiment.sampling_settings(args.cfg, args.steps)
    if args.dry_run:
        minutes = experiment.sampling_estimate(run, settings)
        print(f"Lauf {run.name}, Guidance {settings['cfg']} × Schritte {settings['steps']}, {settings['per_class']} je Klasse"
              + (f", geschätzt {minutes:.0f} min" if minutes else ""))
    code = experiment.run_sampling(run, settings, args.dry_run)
    if args.dry_run or code == 2:
        return code
    table = experiment.sampling_table(run, settings)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(f"\nErzeugungswerte für {run.name}, gemessen gegen das Validierungsset (KID ×1000, sortiert):")
        print(table.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.2f}"))
    best = table[table["KID ×1000"].notna() & ~table["unbrauchbar"]]
    if code == 0 and len(best):
        top = best.iloc[0]
        print("\nÜberlappen die Intervalle (von, bis) des Besten und eines Werts mit weniger Schritten, ist der Unterschied "
              "nicht gesichert; dann den schnelleren nehmen.")
        sample = {"sample": {"cfg": float(top["Guidance"]), "steps": int(top["Schritte"])}}
        print("Für `overrides` in configs/experiment.yaml (Tuning-Gewinner plus Erzeugungswerte):\n")
        print(yaml.safe_dump({"overrides": {"lora": deep_merge(run.override, sample)}}, allow_unicode=True, sort_keys=False))
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=("plan", "run", "best", "sampling", "pipeline"), default="plan")
    ap.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    ap.add_argument("--model", choices=("gan", "lora"), help="nur Läufe dieses Modells")
    ap.add_argument("--max-runs", type=int, help="höchstens so viele Läufe in dieser Sitzung beginnen")
    ap.add_argument("--dry-run", action="store_true", help="nur zeigen, was liefe")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-config", type=Path, help="an alle Stufen weitergereicht, Standard configs/data.yaml")
    ap.add_argument("--latent-cache", type=Path, help="Latent-Cache für das LoRA-Training")
    ap.add_argument("--runs-dir", type=Path, help="Ordner der Läufe, Standard <ml_root>/runs")
    ap.add_argument("--tuning", type=Path, default=Path("configs/tuning.yaml"), help="pipeline: Tuning-Plan")
    ap.add_argument("--run", help="sampling: dieser LoRA-Lauf statt des Tuning-Gewinners")
    ap.add_argument("--cfg", type=float, nargs="+", help="sampling: Guidance-Werte statt sampling.cfg des Plans")
    ap.add_argument("--steps", type=int, nargs="+", help="sampling: Schrittzahlen statt sampling.steps des Plans")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace", line_buffering=True)

    if args.command in ("run", "sampling", "pipeline") and not args.dry_run:
        awake = keep_awake(True)
        try:
            return dispatch(args)
        finally:
            if awake:
                keep_awake(False)
    return dispatch(args)


def dispatch(args) -> int:
    if args.command == "pipeline":
        return run_pipeline(project_path(args.tuning), project_path(args.config), args.dry_run, runs_root=args.runs_dir,
                            data_config=args.data_config, device=args.device, latent_cache=args.latent_cache)
    experiment = Experiment(project_path(args.config), args.runs_dir, args.data_config, args.device, args.latent_cache)
    if args.command == "best":
        ranking = experiment.ranking()
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70):
            print(ranking.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.2f}"))
        reference = "Validierungsset" if experiment.reference == "val" else "Trainingsdaten"
        print(f"\nSortiert nach gepooltem KID gegen das {reference}, unbrauchbare und offene Läufe hinten.")
        winners = {model: group.iloc[0] for model, group in ranking.groupby("Modell", sort=False)
                   if pd.notna(group.iloc[0]["KID ×1000"]) and not group.iloc[0]["unbrauchbar"]}
        if "lora" in winners:
            print("Erzeugungswerte des LoRA danach festlegen: "
                  f"experiment sampling --config {args.config.as_posix()} (ohne neues Training)\n")
        missing = [model for model in experiment.plan["models"] if model not in winners]
        if missing:
            print(f"Noch kein fertiger, brauchbarer Lauf für: {', '.join(missing)}")
        if winners:
            overrides = {model: next(r.override for r in experiment.runs if r.name == row["Lauf"]) for model, row in winners.items()}
            print("Gewinner je Modell, für `overrides` in configs/experiment.yaml:\n")
            print(yaml.safe_dump({"overrides": overrides}, allow_unicode=True, sort_keys=False))
        return 0
    if args.command == "sampling":
        return sampling_command(experiment, args)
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
