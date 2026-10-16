"""Lädt Modelle aus configs/models.yaml in den Hugging-Face-Cache (HF_HOME, siehe configs/paths.yaml).

Beispiele:
    download-models --list                   Modelle und Cache-Status anzeigen
    download-models --dry-run                Dateien und Größen anzeigen, nichts laden
    download-models                          Standardmodelle laden (SD 1.5, fp16)
    download-models --models sd15 dinov2_base
"""

import argparse
import fnmatch
import os
import sys
from pathlib import Path

from spritegen.utils.config import load_config


def select_models(config: dict, names: list[str] | None) -> dict[str, dict]:
    models = config["models"]
    if names:
        unknown = [n for n in names if n not in models]
        if unknown:
            raise SystemExit(f"Unbekannte Modelle: {', '.join(unknown)}. Bekannt: {', '.join(models)}")
        return {n: models[n] for n in names}
    return {n: m for n, m in models.items() if m.get("default", False)}


def cache_dir(repo: str) -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))


def remote_files(repo: str, patterns: list[str]) -> list[tuple[str, int]]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    return [
        (s.rfilename, s.size or 0)
        for s in info.siblings
        if any(fnmatch.fnmatch(s.rfilename, p) for p in patterns)
    ]


def megabytes(n: int) -> str:
    return f"{n / 1_000_000:,.1f} MB".replace(",", " ")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    ap.add_argument("--models", nargs="+", metavar="NAME", help="nur diese Modelle, Standard: alle mit default: true")
    ap.add_argument("--list", action="store_true", help="Modelle und Cache-Status anzeigen und beenden")
    ap.add_argument("--dry-run", action="store_true", help="Dateien und Größen anzeigen, nichts laden")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(errors="replace")
    config = load_config(args.config)
    if args.list:
        for name, model in config["models"].items():
            state = "im Cache" if cache_dir(model["repo"]).is_dir() else "fehlt"
            marker = "Standard" if model.get("default") else "optional"
            print(f"{name:<14} {state:<9} {marker:<9} {model['repo']}  ({model['license']})")
        print(f"Cache: {os.environ.get('HF_HOME')}")
        return 0

    for name, model in select_models(config, args.models).items():
        files = remote_files(model["repo"], model["allow_patterns"])
        total = sum(size for _, size in files)
        print(f"{name}: {model['repo']}  ({model['license']})")
        for filename, size in files:
            print(f"  {filename:<52} {megabytes(size):>12}")
        print(f"  Summe {megabytes(total)} nach {os.environ.get('HF_HOME')}")
        if args.dry_run:
            continue
        from huggingface_hub import snapshot_download

        path = snapshot_download(model["repo"], allow_patterns=model["allow_patterns"])
        print(f"  geladen nach {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
