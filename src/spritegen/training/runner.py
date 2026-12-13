"""Trainingsschleife, die sich jederzeit pausieren und fortsetzen lässt (unabhängig vom Modell).

Pausieren:  Strg+C im Terminal (speichert nach dem aktuellen Schritt, ein zweites Strg+C bricht sofort ab),
            `runs pause NAME` aus einem zweiten Terminal (legt die Datei PAUSE im Lauf-Ordner an),
            oder `--stop-after N` (pausiert nach N Schritten dieser Sitzung).
Fortsetzen: derselbe Befehl noch einmal. Der Lauf macht beim neuesten Checkpoint weiter, mit denselben
            Zufallszahlen, als wäre er nie unterbrochen worden.
Sicherheit: Checkpoints werden regelmäßig und atomar geschrieben (nie halbe Dateien), ein Absturz kostet
            höchstens die Schritte seit dem letzten Checkpoint. Ein Sperrfile verhindert zwei gleichzeitige Läufe
            im selben Ordner. Ein Lauf, dessen Verlust nicht mehr endlich ist, speichert nichts Kaputtes und stoppt.
Protokoll:  jede Sitzung schreibt Code-Stand, Versionen, GPU und Datenprüfsumme nach protokoll.json. Laufende Spiele
            werden jede Minute geprüft und in train.log vermerkt, weil sie die gemessene Trainingszeit verfälschen.

Ordner eines Laufs:
    config.yaml  state.json  log.csv  train.log  protokoll.json  PAUSE  run.lock  ckpt/  samples/  snapshots/
"""

import contextlib
import csv
import json
import math
import os
import re
import signal
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

import psutil
import torch

from spritegen.training import protocol as protocol_module

CKPT_PATTERN = re.compile(r"ckpt_(\d+)\.pt$")


class TrainingDiverged(RuntimeError):
    """Der Verlust ist nicht mehr endlich (NaN oder unendlich)."""


class RunLocked(RuntimeError):
    """Ein anderer Prozess trainiert gerade in diesem Ordner."""


class Task(Protocol):
    """Was ein Modell für die Schleife bereitstellen muss."""

    device: torch.device

    def setup(self) -> None: ...
    def step(self, step: int) -> dict[str, torch.Tensor]: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
    def save_samples(self, directory: Path, step: int) -> None: ...
    def snapshot(self) -> dict: ...
    def param_counts(self) -> dict[str, int]: ...


@dataclass
class RunSettings:
    total_steps: int
    log_every: int = 50
    sample_every: int = 1000
    ckpt_every: int = 1000
    ckpt_minutes: float = 10.0
    keep_ckpts: int = 2
    snapshot_every: int = 10000
    poll_every: int = 10
    watch_games_seconds: float = 60.0  # 0 schaltet die Beobachtung laufender Spiele ab


@dataclass
class RunState:
    name: str
    task: str
    status: str = "neu"  # neu, läuft, pausiert, fertig, divergiert, abgebrochen, abgestürzt
    step: int = 0
    total_steps: int = 0
    train_seconds: float = 0.0
    vram_peak_gb: float = 0.0
    sessions: int = 0
    last_checkpoint: int = 0
    params: dict = field(default_factory=dict)
    created: str = ""
    updated: str = ""
    pid: int | None = None

    @classmethod
    def load(cls, path: Path) -> "RunState":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        self.updated = now()
        atomic_write_text(path, json.dumps(asdict(self), indent=2, ensure_ascii=False))


class RunDir:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.config = self.path / "config.yaml"
        self.state = self.path / "state.json"
        self.log = self.path / "log.csv"
        self.events = self.path / "train.log"
        self.protocol = self.path / "protokoll.json"
        self.pause = self.path / "PAUSE"
        self.lock = self.path / "run.lock"
        self.ckpt = self.path / "ckpt"
        self.samples = self.path / "samples"
        self.snapshots = self.path / "snapshots"

    def make(self) -> None:
        for directory in (self.path, self.ckpt, self.samples, self.snapshots):
            directory.mkdir(parents=True, exist_ok=True)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lock_holder(path: Path) -> int | None:
    """PID des Prozesses, der die Sperre hält, oder None, wenn es keine gibt oder sie verwaist ist.

    Windows vergibt PIDs wieder, deshalb zählt die Sperre nur, wenn der Prozess auch zur Startzeit passt.
    """
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        pid, started = int(info["pid"]), float(info["started"])
        return pid if abs(psutil.Process(pid).create_time() - started) < 2 else None
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        return None


@contextlib.contextmanager
def run_lock(path: Path):
    """Sperre, damit nicht zwei Prozesse in denselben Lauf schreiben. Eine verwaiste Sperre (Prozess beendet) wird übernommen."""
    for attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pid = lock_holder(path)
            if pid:
                raise RunLocked(f"Der Lauf wird gerade von Prozess {pid} benutzt ({path}).") from None
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "started": psutil.Process().create_time(), "since": now()}, f)
        break
    else:
        raise RunLocked(f"Sperre {path} konnte nicht angelegt werden.")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


class StopController:
    """Fängt Strg+C, Strg+Break und SIGTERM ab. Das erste Signal bittet um Pause, das zweite bricht sofort ab."""

    def __init__(self, announce: Callable[[str], None]):
        self.requested = False
        self.reason = ""
        self._count = 0
        self._announce = announce
        self._previous: dict = {}

    def __enter__(self):
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            try:
                self._previous[sig] = signal.signal(sig, self._handle)
            except ValueError:  # nicht im Hauptthread
                pass
        return self

    def __exit__(self, *exc):
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        return False

    def _handle(self, signum, frame):
        self._count += 1
        if self._count == 1:
            self.requested = True
            self.reason = signal.Signals(signum).name
            self._announce("Pause angefordert, der aktuelle Schritt wird beendet und gespeichert. Strg+C noch einmal bricht sofort ab.")
        else:
            raise KeyboardInterrupt


def list_checkpoints(run: RunDir) -> list[tuple[int, Path]]:
    found = []
    for path in run.ckpt.glob("ckpt_*.pt"):
        match = CKPT_PATTERN.search(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def save_checkpoint(run: RunDir, step: int, payload: dict, keep: int) -> None:
    atomic_torch_save(payload, run.ckpt / f"ckpt_{step:08d}.pt")
    for _, old in list_checkpoints(run)[:-keep]:
        old.unlink(missing_ok=True)


def load_latest_checkpoint(run: RunDir, device, announce: Callable[[str], None]) -> dict | None:
    """Lädt den neuesten lesbaren Checkpoint, ein beschädigter wird übersprungen."""
    for step, path in reversed(list_checkpoints(run)):
        try:
            return torch.load(path, map_location=device, weights_only=True)
        except Exception as error:  # noqa: BLE001
            announce(f"Checkpoint {path.name} ist nicht lesbar ({type(error).__name__}), nehme den vorherigen.")
    return None


def rng_state(device: torch.device) -> dict:
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state: dict, device: torch.device) -> None:
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def trim_log(path: Path, step: int) -> None:
    """Entfernt Logzeilen nach dem Schritt, bei dem fortgesetzt wird (sie würden sonst doppelt vorkommen)."""
    if not path.exists():
        return
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    kept = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= step]
    if len(kept) != len(rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(kept)


def append_log(path: Path, step: int, seconds: float, values: dict[str, float]) -> None:
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["step", "train_seconds", *values])
        writer.writerow([step, f"{seconds:.1f}", *(f"{v:.6g}" for v in values.values())])


def run_training(
    task: Task,
    run_dir: str | Path,
    settings: RunSettings,
    *,
    task_name: str,
    stop_after: int | None = None,
    log: Callable[[str], None] = print,
    protocol: dict | None = None,
) -> str:
    """Trainiert oder setzt fort. Gibt "fertig" oder "pausiert" zurück.

    `protocol` ergänzt den Protokolleintrag der Sitzung (z. B. `{"data": data_digest(...)}`)."""
    run = RunDir(run_dir)
    run.make()

    def event(message: str) -> None:
        log(message)
        with open(run.events, "a", encoding="utf-8") as f:
            f.write(f"[{now()}] {message}\n")

    with run_lock(run.lock):
        state = RunState.load(run.state) if run.state.exists() else RunState(run.path.name, task_name, created=now())
        state.task, state.total_steps = task_name, settings.total_steps
        device = task.device
        task.setup()

        step, train_seconds, vram_peak = 0, 0.0, 0.0
        checkpoint = load_latest_checkpoint(run, device, event)
        if checkpoint is not None:
            task.load_state_dict(checkpoint["task"])
            restore_rng(checkpoint["rng"], device)
            step, train_seconds, vram_peak = checkpoint["step"], checkpoint["train_seconds"], checkpoint["vram_peak_gb"]
            event(f"Fortgesetzt bei Schritt {step} von {settings.total_steps} ({train_seconds / 3600:.2f} GPU-Stunden bisher).")
        else:
            event(f"Neuer Lauf, {settings.total_steps} Schritte.")
        trim_log(run.log, step)  # Zeilen nach dem Fortsetzungspunkt gehören zu verworfenen Schritten
        state.params = task.param_counts()
        state.sessions += 1
        state.status, state.pid, state.step = "läuft", os.getpid(), step
        state.last_checkpoint = step if checkpoint is not None else 0
        state.save(run.state)

        earlier = protocol_module.first_data_digest(run.protocol)
        current = ((protocol or {}).get("data") or {}).get("sha256")
        if earlier and current and earlier != current:
            event("WARNUNG: Die Trainingsdaten unterscheiden sich von denen der ersten Sitzung (andere Prüfsumme).")
        record = {"session": state.sessions, "started": now(), "start_step": step,
                  **protocol_module.session_record(device, protocol), "games": [], "game_seconds": 0.0}
        if record["git"].get("dirty"):
            event(f"Hinweis: Code mit nicht eingecheckten Änderungen ({len(record['git']['changed'])} Dateien), Stand im Protokoll.")
        protocol_module.save_record(run.protocol, record)
        games: list[str] = []
        games_checked = time.perf_counter()

        def watch_games(force: bool = False) -> None:
            """Prüft, ob Spiele laufen, und vermerkt Beginn und Ende. Zeit mit laufendem Spiel zählt als gestört."""
            nonlocal games, games_checked
            if not settings.watch_games_seconds:
                return
            elapsed = time.perf_counter() - games_checked
            if not force and elapsed < settings.watch_games_seconds:
                return
            if games:
                record["game_seconds"] += elapsed
            games_checked = time.perf_counter()
            found = protocol_module.game_processes()
            if found != games:
                if found:
                    event(f"Spiel läuft: {', '.join(found)}. Die Trainingszeit ab hier ist gestört.")
                else:
                    event("Kein Spiel mehr aktiv.")
                record["games"] = sorted(set(record["games"]) | set(found))
            games = found

        watch_games(force=True)
        if run.pause.exists():  # PAUSE wirkt nur auf einen laufenden Prozess, eine alte Datei würde das Fortsetzen blockieren
            run.pause.unlink()
            event("Alte Pause-Datei entfernt.")

        last_ckpt_step = state.last_checkpoint
        last_ckpt_time = last_state_write = time.monotonic()
        mark = time.perf_counter()
        session_steps = 0
        last_metrics: dict[str, torch.Tensor] = {}
        reason = None

        def sync() -> None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def account() -> None:
            nonlocal mark, train_seconds, vram_peak
            sync()
            now_mark = time.perf_counter()
            train_seconds += now_mark - mark
            mark = now_mark
            if device.type == "cuda":
                vram_peak = max(vram_peak, torch.cuda.max_memory_allocated(device) / 2**30)

        def values_of(metrics: dict[str, torch.Tensor]) -> dict[str, float]:
            values = {k: float(v) for k, v in metrics.items()}
            bad = [k for k, v in values.items() if not math.isfinite(v)]
            if bad:
                raise TrainingDiverged(f"{', '.join(bad)} ist nicht endlich bei Schritt {step}")
            return values

        def overhead(action: Callable[[], None]) -> None:
            """Beispielbögen, Snapshots und Checkpoints sind keine Trainingszeit und nicht der VRAM-Peak des Trainings."""
            nonlocal mark
            account()
            action()
            mark = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

        def checkpoint_now() -> None:
            nonlocal last_ckpt_step, last_ckpt_time

            def write() -> None:  # läuft nach account(): train_seconds und vram_peak sind aktuell
                if last_metrics:
                    values_of(last_metrics)
                payload = {"step": step, "task": task.state_dict(), "rng": rng_state(device),
                           "train_seconds": train_seconds, "vram_peak_gb": vram_peak}
                save_checkpoint(run, step, payload, settings.keep_ckpts)

            overhead(write)
            last_ckpt_step, last_ckpt_time = step, time.monotonic()
            state.step = state.last_checkpoint = step
            state.train_seconds, state.vram_peak_gb = train_seconds, vram_peak

        def save_snapshot() -> None:
            def write() -> None:
                snapshot = task.snapshot()
                snapshot["step"] = step
                atomic_torch_save(snapshot, run.snapshots / f"step_{step:08d}.pt")

            overhead(write)

        def close_record(status: str) -> None:
            watch_games(force=True)
            record.update(ended=now(), end_step=step if status in ("fertig", "pausiert") else last_ckpt_step, status=status,
                          train_seconds=train_seconds)
            protocol_module.save_record(run.protocol, record)

        try:
            with StopController(event) as stop:
                while step < settings.total_steps:
                    if stop.requested:
                        reason = f"Signal {stop.reason}"
                        break
                    if step % settings.poll_every == 0 and run.pause.exists():
                        reason = "Pause-Datei"
                        break
                    if stop_after is not None and session_steps >= stop_after:
                        reason = f"--stop-after {stop_after}"
                        break
                    last_metrics = task.step(step)
                    step += 1
                    session_steps += 1
                    if step % settings.log_every == 0 or step == settings.total_steps:
                        account()
                        append_log(run.log, step, train_seconds, values_of(last_metrics))
                        watch_games()
                        if time.monotonic() - last_state_write > 30:
                            state.train_seconds, state.vram_peak_gb = train_seconds, vram_peak
                            state.save(run.state)
                            last_state_write = time.monotonic()
                    if settings.sample_every and step % settings.sample_every == 0:
                        overhead(lambda: task.save_samples(run.samples, step))
                    if settings.snapshot_every and step % settings.snapshot_every == 0:
                        save_snapshot()
                    due_steps = settings.ckpt_every and step % settings.ckpt_every == 0
                    due_time = time.monotonic() - last_ckpt_time > settings.ckpt_minutes * 60
                    if due_steps or due_time:
                        checkpoint_now()
                        state.save(run.state)

            finished = step >= settings.total_steps
            if step > last_ckpt_step:
                checkpoint_now()
            if finished:
                save_snapshot()
                overhead(lambda: task.save_samples(run.samples, step))
            state.status = "fertig" if finished else "pausiert"
            state.save(run.state)
            close_record(state.status)
            run.pause.unlink(missing_ok=True)
            if finished:
                event(f"Fertig nach {step} Schritten, {train_seconds / 3600:.2f} GPU-Stunden, VRAM-Peak {vram_peak:.2f} GiB.")
            else:
                event(f"Pausiert bei Schritt {step} ({reason}). Derselbe Befehl setzt fort.")
            return state.status
        except TrainingDiverged as error:
            state.status, state.step = "divergiert", last_ckpt_step
            state.save(run.state)
            close_record(state.status)
            event(f"Divergiert: {error}. Letzter gültiger Checkpoint bei Schritt {last_ckpt_step}.")
            raise
        except KeyboardInterrupt:
            state.status, state.step = "abgebrochen", last_ckpt_step
            state.save(run.state)
            close_record(state.status)
            event(f"Abgebrochen. Letzter Checkpoint bei Schritt {last_ckpt_step}, Fortsetzen macht dort weiter.")
            raise
        except BaseException:
            state.status, state.step = "abgestürzt", last_ckpt_step
            state.save(run.state)
            with contextlib.suppress(Exception):
                close_record(state.status)
            event(f"Abgestürzt. Letzter Checkpoint bei Schritt {last_ckpt_step}.")
            raise
