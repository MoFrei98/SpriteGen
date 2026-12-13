"""Läufe verwalten: auflisten, Status ansehen, von außen pausieren, fortsetzen.

    runs list                     alle Läufe mit Status und Fortschritt
    runs status gan-001           Einzelheiten, letzte Messwerte und Ereignisse
    runs plot gan-001             Kurven des Laufs als Bild (<Lauf>/training.png), auch während das Training läuft
    runs pause gan-001            bittet den laufenden Prozess um eine Pause (zweites Terminal)
    runs pause gan-001 --wait     wartet, bis der Lauf gespeichert hat und beendet ist
    runs resume gan-001           setzt fort (startet den passenden Trainer neu)
"""

import argparse
import csv
import importlib
import re
import sys
import time
from pathlib import Path

from spritegen.training import protocol
from spritegen.training.runner import RunDir, RunState, lock_holder
from spritegen.utils.paths import runs_dir

# Aufgabe aus state.json -> (Modul, Funktion), die den Lauf mit `--run NAME` fortsetzt
TRAINERS = {"gan": ("spritegen.training.gan", "main"), "lora": ("spritegen.training.lora", "main")}


def effective_status(run: RunDir, state: RunState) -> str:
    """state.json sagt „läuft“ auch nach einem harten Absturz oder Stromausfall, die Sperre sagt die Wahrheit."""
    if state.status == "läuft" and not lock_holder(run.lock):
        return "abgestürzt"
    return state.status


def find_runs(root: Path) -> list[tuple[RunDir, RunState]]:
    found = []
    for path in sorted(root.glob("*/state.json")):
        try:
            found.append((RunDir(path.parent), RunState.load(path)))
        except (OSError, ValueError, TypeError):
            continue
    return found


def last_log_row(run: RunDir) -> dict | None:
    if not run.log.exists():
        return None
    with open(run.log, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else None


def tail(path: Path, lines: int) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()[-lines:]


def cmd_list(root: Path) -> int:
    runs = find_runs(root)
    if not runs:
        print(f"Keine Läufe in {root}")
        return 0
    print(f"{'Name':<24}{'Aufgabe':<8}{'Status':<12}{'Schritt':>16}{'GPU-h':>8}{'VRAM':>8}  Zuletzt")
    for run, state in runs:
        progress = f"{state.step}/{state.total_steps}"
        print(f"{state.name:<24}{state.task:<8}{effective_status(run, state):<12}{progress:>16}"
              f"{state.train_seconds / 3600:>8.2f}{state.vram_peak_gb:>7.1f}G  {state.updated}")
    return 0


def cmd_status(root: Path, name: str) -> int:
    run = RunDir(root / name)
    if not run.state.exists():
        print(f"Lauf {name} nicht gefunden in {root}", file=sys.stderr)
        return 2
    state = RunState.load(run.state)
    status = effective_status(run, state)
    share = state.step / state.total_steps * 100 if state.total_steps else 0
    print(f"{state.name} ({state.task}): {status}, Schritt {state.step} von {state.total_steps} ({share:.1f} %)")
    print(f"Sitzungen {state.sessions}, GPU-Zeit {state.train_seconds / 3600:.2f} h, VRAM-Peak {state.vram_peak_gb:.2f} GiB, "
          f"Checkpoint bei Schritt {state.last_checkpoint}")
    if state.params:
        print("Parameter: " + ", ".join(f"{k} {v:,}".replace(",", ".") for k, v in state.params.items()))
    row = last_log_row(run)
    if row:
        print("Letzte Messwerte: " + ", ".join(f"{k} {v}" for k, v in row.items()))
    records = protocol.load(run.protocol)
    if records:
        last, summary = records[-1], protocol.summarize(records)
        git, gpu, data = last.get("git") or {}, last.get("gpu") or {}, last.get("data") or {}
        print(f"Protokoll: Code {str(git.get('commit', '?'))[:8]}{' mit Änderungen' if git.get('dirty') else ''}, "
              f"torch {(last.get('versions') or {}).get('torch')}, {gpu.get('name', gpu.get('device'))} "
              f"(Treiber {gpu.get('driver')}), Daten {data.get('files', '?')} Bilder, Prüfsumme {str(data.get('sha256', '?'))[:12]}")
        if summary["code_changed"]:
            print("  Der Code hat sich zwischen Sitzungen geändert (Einzelheiten in protokoll.json).")
        if summary["games"]:
            print(f"  Spiele liefen während des Trainings: {', '.join(summary['games'])} "
                  f"({summary['game_seconds'] / 60:.0f} min), die GPU-Zeit ist gestört.")
    print("Letzte Ereignisse:")
    for line in tail(run.events, 5):
        print("  " + line)
    if run.pause.exists():
        print("Eine Pause ist angefordert (Datei PAUSE).")
    return 0


def cmd_plot(root: Path, name: str, out: Path | None, smooth: int) -> int:
    run = RunDir(root / name)
    if not run.log.exists():
        print(f"Lauf {name} hat noch keine log.csv in {root}", file=sys.stderr)
        return 2
    import pandas as pd  # erst hier, damit `runs list` schnell bleibt

    from spritegen.evaluation.plots import plot_run

    log = pd.read_csv(run.log)
    resumes = [int(s) for line in tail(run.events, 10_000) for s in re.findall(r"Fortgesetzt bei Schritt (\d+)", line)]
    if len(log) < 2:
        print("Zu wenige Messpunkte, das Diagramm braucht mindestens zwei Zeilen in log.csv.", file=sys.stderr)
        return 2
    last = log.iloc[-1]
    steps = f"{int(last['step']):,}".replace(",", " ")
    hours = f"{last['train_seconds'] / 3600:.2f}".replace(".", ",")
    title = f"{name}: Schritt {steps}, {hours} GPU-Stunden"
    target = out or run.path / "training.png"
    plot_run(log, title, resumes, smooth).savefig(target)
    print(f"Diagramm: {target}")
    return 0


def cmd_pause(root: Path, name: str, wait: bool) -> int:
    run = RunDir(root / name)
    if not run.path.exists():
        print(f"Lauf {name} nicht gefunden in {root}", file=sys.stderr)
        return 2
    pid = lock_holder(run.lock)
    if not pid:
        print(f"Der Lauf {name} läuft gerade nicht, es gibt nichts zu pausieren.")
        return 0
    run.pause.write_text("pause\n", encoding="utf-8")
    print(f"Pause angefordert, Prozess {pid} speichert nach dem aktuellen Schritt.")
    if wait:
        while lock_holder(run.lock):
            time.sleep(1)
        state = RunState.load(run.state)
        print(f"Pausiert bei Schritt {state.step} (Status {state.status}).")
    return 0


def cmd_resume(root: Path, name: str, extra: list[str]) -> int:
    run = RunDir(root / name)
    if not run.state.exists():
        print(f"Lauf {name} nicht gefunden in {root}", file=sys.stderr)
        return 2
    state = RunState.load(run.state)
    if state.task not in TRAINERS:
        print(f"Für die Aufgabe „{state.task}“ ist kein Trainer eingetragen.", file=sys.stderr)
        return 2
    if state.status == "fertig":
        print(f"Der Lauf {name} ist fertig. Mit `--steps` ließe er sich verlängern.")
    module, function = TRAINERS[state.task]
    trainer = getattr(importlib.import_module(module), function)
    return trainer(["--run", name, "--runs-dir", str(root), *extra])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, help="Ordner der Läufe, Standard <ml_root>/runs")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="alle Läufe anzeigen")
    for name, text in (("status", "Einzelheiten eines Laufs"), ("pause", "laufenden Lauf pausieren"),
                       ("resume", "pausierten Lauf fortsetzen")):
        p = sub.add_parser(name, help=text)
        p.add_argument("name", help="Name des Laufs")
        if name == "pause":
            p.add_argument("--wait", action="store_true", help="warten, bis der Lauf beendet ist")
    plot = sub.add_parser("plot", help="Kurven eines Laufs als Bild")
    plot.add_argument("name", help="Name des Laufs")
    plot.add_argument("--out", type=Path, help="Zieldatei, Standard <Lauf-Ordner>/training.png")
    plot.add_argument("--smooth", type=int, default=10, help="Fenster des gleitenden Mittelwerts in Messpunkten")
    args, extra = ap.parse_known_args(argv)
    root = args.runs_dir or runs_dir()
    sys.stdout.reconfigure(errors="replace")

    if args.command == "list":
        return cmd_list(root)
    if args.command == "status":
        return cmd_status(root, args.name)
    if args.command == "plot":
        return cmd_plot(root, args.name, args.out, args.smooth)
    if args.command == "pause":
        return cmd_pause(root, args.name, args.wait)
    return cmd_resume(root, args.name, extra)


if __name__ == "__main__":
    sys.exit(main())
