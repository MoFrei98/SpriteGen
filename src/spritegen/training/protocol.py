"""Laufprotokoll: womit ein Trainingslauf entstanden ist (Forschungsdesign: Reproduzierbarkeit).

Jede Sitzung eines Laufs (Start und jedes Fortsetzen) bekommt einen Eintrag in `<Lauf>/protokoll.json`:
Git-Stand des Codes (Commit, ungespeicherte Änderungen), Paketversionen, GPU und Treiber, Prüfsumme der
Trainingsdaten und welche Spiele während der Sitzung liefen. Spiele teilen sich die GPU mit dem Training und
verfälschen die gemessene Trainingszeit (GPU-Stunden), deshalb werden sie während des Trainings beobachtet.
"""

import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import psutil
import torch

from spritegen.data.dataset import collect_samples
from spritegen.utils.paths import PROJECT_ROOT

PACKAGES = ("torch", "numpy", "diffusers", "transformers", "peft", "torch-fidelity", "pillow", "scipy")
# Prozesse, deren Programmdatei hier liegt, gelten als Spiel (Steam, Epic, GOG, Xbox-App)
GAME_FOLDERS = ("\\steamapps\\common\\", "\\epic games\\", "\\gog galaxy\\games\\", "\\xboxgames\\")


def git_info(root: Path = PROJECT_ROOT) -> dict:
    """Commit, Branch und ob es nicht eingecheckte Änderungen gibt. Leer, wenn git fehlt oder kein Repository vorliegt."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10, check=True).stdout.rstrip()

    try:
        changed = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines() if line.strip()]
        return {"commit": git("rev-parse", "HEAD").strip(), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                "dirty": bool(changed), "changed": changed[:30]}
    except (OSError, subprocess.SubprocessError):
        return {}


def versions() -> dict:
    found = {"python": platform.python_version(), "cuda": torch.version.cuda,
             "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    for package in PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def gpu_info(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"device": str(device), "cpu": platform.processor() or platform.machine()}
    props = torch.cuda.get_device_properties(device)
    info = {"device": str(device), "name": props.name, "memory_gb": round(props.total_memory / 2**30, 2)}
    try:
        info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                        capture_output=True, text=True, timeout=10, check=True).stdout.split()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        info["driver"] = None
    return info


def data_digest(root: str | Path, classes: list[str], file_list: list[str] | None = None) -> dict:
    """SHA-256 über die relativen Pfade und Inhalte aller Trainingsbilder (in fester Reihenfolge), dazu die Anzahl je Klasse.
    Gleiche Prüfsumme heißt: dieselben Bilder, auch wenn der Ordner inzwischen umbenannt oder neu erzeugt wurde."""
    root = Path(root)
    digest, counts = hashlib.sha256(), {cls: 0 for cls in classes}
    for path, label in collect_samples(root, classes, file_list):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
        counts[classes[label]] += 1
    return {"root": root.as_posix(), "file_list": None if file_list is None else len(file_list), "files": sum(counts.values()),
            "per_class": counts, "sha256": digest.hexdigest()}


def game_processes(folders: tuple[str, ...] = GAME_FOLDERS) -> list[str]:
    """Namen laufender Spiele (Programmdatei in einem Spieleordner), sortiert und ohne Doppelte."""
    found = set()
    for process in psutil.process_iter(["exe", "name"]):
        exe = (process.info.get("exe") or "").lower()
        if exe and any(folder in exe for folder in folders):
            found.add(process.info.get("name") or Path(exe).name)
    return sorted(found)


def session_record(device: torch.device, extra: dict | None = None) -> dict:
    return {"git": git_info(), "versions": versions(), "gpu": gpu_info(device), "platform": platform.platform(),
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]), **(extra or {})}


def load(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def save_record(path: Path, record: dict) -> None:
    """Schreibt den Eintrag einer Sitzung (ersetzt einen früheren Stand derselben Sitzung)."""
    records = [r for r in load(path) if r.get("session") != record["session"]] + [record]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(sorted(records, key=lambda r: r["session"]), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def first_data_digest(path: Path) -> str | None:
    """Prüfsumme der Daten aus der ersten Sitzung, um Änderungen beim Fortsetzen zu erkennen."""
    for record in load(path):
        if (record.get("data") or {}).get("sha256"):
            return record["data"]["sha256"]
    return None


def summarize(records: list[dict]) -> dict:
    """Kurzfassung für die Auswertung: Commit der ersten Sitzung, ob je mit ungespeicherten Änderungen trainiert wurde,
    ob der Code zwischen Sitzungen wechselte, und welche Spiele liefen."""
    commits = [r.get("git", {}).get("commit") for r in records if r.get("git")]
    games = sorted({game for r in records for game in r.get("games", [])})
    return {"sessions": len(records), "commit": commits[0] if commits else None, "code_changed": len(set(commits)) > 1,
            "dirty": any(r.get("git", {}).get("dirty") for r in records), "games": games,
            "game_seconds": sum(float(r.get("game_seconds", 0)) for r in records),
            "data_sha256": next((r["data"]["sha256"] for r in records if (r.get("data") or {}).get("sha256")), None)}
