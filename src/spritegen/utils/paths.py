"""Ablageorte für große Dateien (Modell-Caches, Checkpoints, Läufe), eingestellt in configs/paths.yaml."""

import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_VAR = "SPRITEGEN_ML_ROOT"


def ml_root() -> Path:
    """Wurzel für Caches und Läufe: Umgebungsvariable, sonst paths.yaml, sonst <Projekt>/.ml."""
    configured = os.environ.get(ENV_VAR)
    config_file = PROJECT_ROOT / "configs" / "paths.yaml"
    if not configured and config_file.is_file():
        configured = (yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}).get("ml_root")
    local = PROJECT_ROOT / ".ml"
    if not configured:
        return local
    root = Path(configured)
    if not root.is_absolute():
        return PROJECT_ROOT / root
    if not Path(root.anchor).exists():
        print(f"[spritegen] {root} ist nicht erreichbar, nutze {local}", file=sys.stderr)
        return local
    return root


def cache_env(root: Path) -> dict[str, str]:
    return {
        "HF_HOME": str(root / "hf-cache"),
        "TORCH_HOME": str(root / "torch-cache"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    }


def configure_environment() -> Path:
    """Setzt die Cache-Variablen, sofern sie nicht schon gesetzt sind.

    Läuft beim Import von spritegen und damit vor transformers, diffusers und huggingface_hub,
    die ihre Cache-Orte beim Import festlegen.
    """
    root = ml_root()
    for key, value in cache_env(root).items():
        os.environ.setdefault(key, value)
    return root


def runs_dir() -> Path:
    return ml_root() / "runs"
