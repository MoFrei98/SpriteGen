"""Karten fürs Spiel (DorfGen): bringt Sprites in ein Format, das Unity ohne Randfehler und scharf zeigt, und legt sie in
die Kartenordner des Spiels.

Das Spiel schneidet aus jedem Bild die größte mittige Wabe als Geometrie aus und zeigt sie mit Trilinear-Filter und
Mipmaps (CardGenerator.cs). Mit einem Sprite aus `generate` (64 px, Magenta außerhalb der Wabe) hieße das:
- Filter und Mipmaps mischen das Magenta in die Randpixel, um jede Karte läge ein rosa Saum (bis 33 % Magenta).
- Eine Zelle ist am Bildschirm 34 bis 290 px hoch, Unity würde das 64-px-Sprite vergrößern und die Pixel weich zeichnen.

Deshalb bekommt jede Karte:
1. außerhalb der Wabe die Farbe des nächsten Pixels innerhalb. Sichtbar ist dort nichts, aber Filter und Mipmaps mischen
   nur noch Farben des Sprites. Die Karte ist deckend, ohne Alphakanal.
2. eine ganzzahlige Nearest-Vergrößerung auf etwa `card_size` aus configs/game.yaml (64 px -> 512 px). Unity verkleinert
   dann nur noch, die Pixel bleiben scharf.
3. PNG, 8 bit RGB. Innerhalb der Wabe bleibt jedes Pixel unverändert.

Aufruf:
    export-cards --run gan-001                      neueste Erzeugung des Laufs (snap/) in die Kartenordner des Spiels
    export-cards --run lora-001 --step 3000 --count 100
    export-cards --input data/hex/val --name echt   echte Sprites als Vergleich im Spiel
    export-cards --run gan-001 --clean              vorher auch alle anderen Bilder (Platzhalter) aus den Ordnern löschen

Ein Export ersetzt den vorigen: welche Dateien er geschrieben hat, steht in `.spritegen_export.json` im Kartenordner
(Unity übergeht Dateien mit Punkt am Anfang). Kartenarten ohne Klasse (leere Liste in game.yaml) bleiben unverändert.
"""

import argparse
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from spritegen.data.hexify import hex_mask
from spritegen.utils.config import load_config
from spritegen.utils.paths import PROJECT_ROOT, runs_dir

GAME_CONFIG = PROJECT_ROOT / "configs" / "game.yaml"
CARDS_ENV = "DORFGEN_CARDS_DIR"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")  # was FolderCardSource.cs liest
MANIFEST = ".spritegen_export.json"


def load_game_config(path: str | Path | None = None) -> dict:
    return load_config(path or GAME_CONFIG)


def cards_dir(cfg: dict, override: str | Path | None = None) -> Path:
    """Kartenordner des Spiels: --out, sonst DORFGEN_CARDS_DIR, sonst `cards_dir` aus game.yaml."""
    return Path(override or os.environ.get(CARDS_ENV) or cfg["cards_dir"])


def card_classes(card_types: dict[str, list[str] | None], classes: list[str]) -> dict[str, list[str]]:
    """Kartenart -> Klassen, die es tatsächlich gibt (Reihenfolge aus game.yaml)."""
    return {card_type: [cls for cls in (wanted or []) if cls in classes] for card_type, wanted in card_types.items()}


def visible_mask(height: int, width: int, alpha: np.ndarray | None = None) -> np.ndarray:
    """Pixel, die das Spiel zeigt: alle, die die größte mittige Wabe berühren (wie CardGenerator.cs), ohne durchsichtige."""
    mask = hex_mask(width, height)
    if alpha is not None:
        mask &= alpha > 0
    return mask


def to_card(image: Image.Image | np.ndarray, card_size: int = 512) -> Image.Image:
    """Karte fürs Spiel aus einem Sprite (PIL-Bild oder Array [H, W, 3|4] uint8), siehe Moduldoku."""
    if isinstance(image, Image.Image):
        image = image.convert("RGBA")
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"erwartet wird ein Bild [H, W, 3|4] uint8, nicht {array.shape} {array.dtype}")
    rgb = array[..., :3]
    mask = visible_mask(*rgb.shape[:2], array[..., 3] if array.shape[-1] == 4 else None)
    if not mask.any():
        raise ValueError("Das Bild hat innerhalb der Wabe keine sichtbaren Pixel")
    if not mask.all():
        # Für jedes Pixel außerhalb die Lage des nächsten Pixels innerhalb, innerhalb das Pixel selbst
        _, (rows, cols) = distance_transform_edt(~mask, return_indices=True)
        rgb = rgb[rows, cols]
    factor = max(1, card_size // max(rgb.shape[:2]))
    if factor > 1:
        rgb = rgb.repeat(factor, axis=0).repeat(factor, axis=1)
    return Image.fromarray(np.ascontiguousarray(rgb), "RGB")


def card_png(image: Image.Image | np.ndarray, card_size: int = 512) -> bytes:
    buffer = io.BytesIO()
    to_card(image, card_size).save(buffer, format="PNG")
    return buffer.getvalue()


def _remove_image(path: Path) -> None:
    """Löscht ein Kartenbild samt der .meta-Datei, die der Unity-Editor dazu anlegt."""
    for target in (path, path.with_name(path.name + ".meta")):
        target.unlink(missing_ok=True)


def _save_atomic(card: Image.Image, path: Path) -> None:
    # Unity übergeht Dateien mit ~ am Ende, und FolderCardSource liest kein halb geschriebenes PNG
    tmp = path.with_name(path.name + "~")
    card.save(tmp, format="PNG")
    os.replace(tmp, path)


def export_cards(source: Path, target: Path, card_types: dict[str, list[str] | None], label: str, card_size: int = 512,
                 count: int | None = None, clean: bool = False) -> dict[str, int]:
    """Schreibt die Sprites aus `source/<klasse>/` als Karten nach `target/<kartenart>/`. Gibt Karten je Kartenart zurück.

    Vorher werden die Karten des vorigen Exports gelöscht (laut Manifest), mit `clean` alle Bilder der beschriebenen
    Kartenordner. Kartenarten ohne vorhandene Klasse bleiben unberührt.
    """
    classes = sorted(p.name for p in source.iterdir() if p.is_dir()) if source.is_dir() else []
    mapping = {t: c for t, c in card_classes(card_types, classes).items() if c}
    if not mapping:
        raise FileNotFoundError(f"In {source} liegt keine Klasse aus game.yaml ({', '.join(sorted({c for v in card_types.values() for c in v or []}))})")

    manifest = target / MANIFEST
    if manifest.is_file():
        for name in json.loads(manifest.read_text(encoding="utf-8")).get("files", []):
            _remove_image(target / name)
        manifest.unlink()
    if clean:
        for card_type in mapping:
            for path in (target / card_type).glob("*"):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    _remove_image(path)

    written, counts = [], {}
    try:
        for card_type, type_classes in mapping.items():
            folder = target / card_type
            folder.mkdir(parents=True, exist_ok=True)
            counts[card_type] = 0
            for cls in type_classes:
                paths = sorted(p for p in (source / cls).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[:count]
                for i, path in enumerate(paths, start=1):
                    name = f"{label}_{cls}_{i:04d}.png"
                    with Image.open(path) as image:
                        _save_atomic(to_card(image, card_size), folder / name)
                    written.append(f"{card_type}/{name}")
                    counts[card_type] += 1
    finally:
        # auch nach einem Abbruch, damit der nächste Export die schon geschriebenen Karten findet
        manifest.write_text(json.dumps({"label": label, "source": str(source), "card_size": card_size,
                                        "created": datetime.now().isoformat(timespec="seconds"), "files": written},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
    return counts


def run_source(run_dir: Path, step: int | None, stage: str) -> tuple[Path, str]:
    """Ordner der erzeugten Sprites eines Laufs und die Kennung für die Dateinamen (`<Lauf>-s<Schritt>`)."""
    generated = run_dir / "generated"
    if step is None:
        found = sorted(generated.glob("step_*"))
        if not found:
            raise FileNotFoundError(f"{run_dir.name} hat noch keine erzeugten Sprites, zuerst `generate --run {run_dir.name}`")
        folder = found[-1]
    else:
        folder = generated / f"step_{step:08d}"
        if not folder.is_dir():
            have = [int(p.name.split("_")[1]) for p in sorted(generated.glob("step_*"))]
            raise FileNotFoundError(f"Keine Erzeugung für Schritt {step}, vorhanden: {have or 'keine'}")
    return folder / stage, f"{run_dir.name}-s{int(folder.name.split('_')[1])}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="Lauf, dessen erzeugte Sprites ins Spiel sollen (nach `generate`)")
    src.add_argument("--input", type=Path, help="beliebiger Ordner mit je einem Unterordner pro Klasse, z. B. data/hex/val")
    ap.add_argument("--step", type=int, help="mit --run: Schritt der Erzeugung, Standard die neueste")
    ap.add_argument("--stage", default="snap", choices=["snap", "roh"], help="mit --run: snap (Standard, wie ausgewertet) oder roh")
    ap.add_argument("--name", help="mit --input: Kennung in den Dateinamen, Standard der Ordnername")
    ap.add_argument("--count", type=int, help="höchstens so viele Karten je Klasse, Standard alle")
    ap.add_argument("--clean", action="store_true", help="vorher alle Bilder der beschriebenen Kartenordner löschen (auch Platzhalter)")
    ap.add_argument("--out", type=Path, help=f"Kartenordner des Spiels, Standard {CARDS_ENV} oder cards_dir aus game.yaml")
    ap.add_argument("--card-size", type=int, help="Kantenlänge der Karten in px, Standard card_size aus game.yaml")
    ap.add_argument("--config", type=Path, help="Standard configs/game.yaml")
    ap.add_argument("--runs-dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    cfg = load_game_config(args.config)
    target = cards_dir(cfg, args.out)
    if args.out:
        target.mkdir(parents=True, exist_ok=True)
    elif not target.is_dir():
        print(f"FEHLER Kartenordner des Spiels fehlt: {target}\n"
              f"Pfad mit --out, {CARDS_ENV} oder cards_dir in configs/game.yaml angeben.", file=sys.stderr)
        return 2
    try:
        if args.run:
            source, label = run_source((args.runs_dir or runs_dir()) / args.run, args.step, args.stage)
        else:
            source, label = args.input, args.name or args.input.resolve().name
        counts = export_cards(source, target, cfg["card_types"], label, args.card_size or int(cfg.get("card_size", 512)),
                              args.count, args.clean)
    except (FileNotFoundError, ValueError) as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 3

    for card_type, number in counts.items():
        print(f"{card_type:6s} {number:5d} Karten nach {target / card_type}")
    for card_type in cfg["card_types"]:
        if card_type not in counts:
            print(f"{card_type:6s}     - kein Modell dafür, der Ordner bleibt unverändert")
    print("Unity findet die neuen Karten beim nächsten Klick, ohne Neustart.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
