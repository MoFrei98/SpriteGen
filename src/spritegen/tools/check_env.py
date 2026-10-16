"""Prüft, ob die Umgebung für Training und Auswertung bereit ist (GPU, Pakete, Speicherorte, Daten, Modelle)."""

import importlib.metadata as metadata
import os
import shutil
import sys
from pathlib import Path

from spritegen.tools.download_models import cache_dir
from spritegen.utils.config import load_config
from spritegen.utils.paths import PROJECT_ROOT, ml_root

PACKAGES = [
    "torch", "torchvision", "numpy", "pillow", "pyyaml", "tqdm",
    "diffusers", "transformers", "peft", "accelerate", "safetensors", "huggingface_hub",
    "torch-fidelity", "scipy", "pandas", "matplotlib",
]
MIN_FREE_GB = 15


def check_python() -> tuple[str, str]:
    version = sys.version.split()[0]
    return ("OK" if sys.version_info >= (3, 12) else "FAIL", f"Python {version}")


def check_packages() -> list[tuple[str, str, str]]:
    rows = []
    for name in PACKAGES:
        try:
            rows.append((f"Paket {name}", "OK", metadata.version(name)))
        except metadata.PackageNotFoundError:
            rows.append((f"Paket {name}", "FAIL", "nicht installiert (pip install -e .)"))
    return rows


def check_gpu() -> list[tuple[str, str, str]]:
    import torch

    if not torch.cuda.is_available():
        return [("GPU", "FAIL", f"CUDA nicht verfügbar (torch {torch.__version__}, evtl. CPU-Build)")]
    props = torch.cuda.get_device_properties(0)
    rows = [
        ("GPU", "OK", f"{props.name}, {props.total_memory / 2**30:.1f} GiB, Compute {props.major}.{props.minor}"),
        ("torch", "OK", f"{torch.__version__}, CUDA {torch.version.cuda}"),
        ("bf16", "OK" if torch.cuda.is_bf16_supported() else "WARN", "unterstützt" if torch.cuda.is_bf16_supported() else "nicht unterstützt"),
    ]
    try:
        x = torch.randn(64, 3, 32, 32, device="cuda")
        conv = torch.nn.Conv2d(3, 16, 3, padding=1).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = conv(x)
        y.float().square().mean().backward()
        torch.cuda.synchronize()
        rows.append(("GPU-Rechentest", "OK", "Faltung, bf16 und Backward laufen"))
    except Exception as error:  # noqa: BLE001 - jede Art von Fehler ist hier ein Befund
        rows.append(("GPU-Rechentest", "FAIL", str(error)[:120]))
    return rows


def free_gb(path: Path) -> float:
    anchor = path
    while not anchor.exists() and anchor != anchor.parent:
        anchor = anchor.parent
    return shutil.disk_usage(anchor).free / 1e9


def check_storage() -> list[tuple[str, str, str]]:
    root = ml_root()
    rows = [("ML-Ordner", "OK", str(root))]
    for var in ("HF_HOME", "TORCH_HOME"):
        value = os.environ.get(var, "")
        rows.append((var, "OK" if value.startswith(str(root)) else "WARN", value or "nicht gesetzt"))
    try:
        (root / "runs").mkdir(parents=True, exist_ok=True)
        probe = root / "runs" / ".schreibtest"
        probe.write_text("ok")
        probe.unlink()
        rows.append(("Schreibzugriff", "OK", f"{root / 'runs'}"))
    except OSError as error:
        rows.append(("Schreibzugriff", "FAIL", str(error)))
    for label, path in (("Platz ML-Ordner", root), ("Platz Projekt", PROJECT_ROOT)):
        gb = free_gb(path)
        rows.append((label, "OK" if gb >= MIN_FREE_GB else "WARN", f"{gb:.0f} GB frei"))
    return rows


def check_data_and_models() -> list[tuple[str, str, str]]:
    rows = []
    raw = Path(load_config(PROJECT_ROOT / "configs" / "data.yaml")["raw_dir"])
    raw = raw if raw.is_absolute() else PROJECT_ROOT / raw
    packs = [p.name for p in raw.glob("lpc_*") if p.is_dir()] if raw.is_dir() else []
    rows.append(("Daten data/raw", "OK" if packs else "WARN", f"{len(packs)} LPC-Packs (download-data lädt sie)"))
    processed = PROJECT_ROOT / "data" / "processed"
    tiles = len(list(processed.rglob("*.png"))) if processed.is_dir() else 0
    rows.append(("Daten data/processed", "OK" if tiles else "WARN", f"{tiles} Tiles (inventory --export schreibt sie)"))
    for name, repo in (("SD 1.5", "stable-diffusion-v1-5/stable-diffusion-v1-5"),):
        present = cache_dir(repo).is_dir()
        rows.append((f"Modell {name}", "OK" if present else "WARN", "im Cache" if present else "fehlt (download-models lädt es)"))
    return rows


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    rows = [("Python", *check_python())]
    rows += check_packages() + check_gpu() + check_storage() + check_data_and_models()
    width = max(len(name) for name, _, _ in rows)
    for name, status, detail in rows:
        print(f"{status:<5} {name:<{width}}  {detail}")
    failures = [name for name, status, _ in rows if status == "FAIL"]
    warnings = [name for name, status, _ in rows if status == "WARN"]
    print()
    print(f"{len(rows) - len(failures) - len(warnings)} OK, {len(warnings)} Hinweise, {len(failures)} Fehler")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
