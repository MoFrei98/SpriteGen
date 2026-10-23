"""Hexify: bringt die Trainingssprites in die Wabenform des Spiels, bevor die Modelle damit trainieren.

Die Wabe ist dieselbe wie in DorfGen (HexGeometry.cs, CardGenerator.cs): regelmäßiges Sechseck mit Spitze oben,
so hoch wie das Bild und √3/2 so breit, mittig. Bei 64×64 px also 64 px hoch und 55,4 px breit, links und rechts
fallen je gut 4 px weg. Ein Pixel gehört zur Wabe, sobald es sie mit einer Fläche berührt: Das Spiel schneidet die
Wabe als Geometrie aus dem Bild, jedes dort auch nur teilweise sichtbare Pixel behält also seinen Inhalt. Die Maske
ist dadurch exakt spiegelsymmetrisch (waagerecht, senkrecht, 180°), aber nicht unter 90°-Drehungen.

Pixel außerhalb der Wabe werden durchsichtig (Alpha 0) und tragen die Farbe `background` aus data.yaml. So sieht ein
Sprite auch ohne Alphakanal gelesen (z. B. `load_sprites` der Auswertung) genauso aus, wie das Training es sieht.

Der Eingabeordner wird gespiegelt: jedes PNG wird maskiert, alle anderen Dateien (manifest.csv, levels/, LICENSES.md,
report.md) werden unverändert kopiert. Die Dateinamen bleiben gleich, die Dateilisten der Datenstufen gelten weiter.

Aufruf:
    hexify                                      data/composed -> data/hex, Vorschau outputs/hex/vorschau.png
    hexify --input data/composed --output data/hex
"""

import argparse
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from spritegen.data.hexmask import checkerboard
from spritegen.utils.config import load_config

# Breite (Kante zu Kante) je Höhe (Spitze zu Spitze), wie HexGeometry.WidthPerHeight im Spiel
WIDTH_PER_HEIGHT = math.sqrt(3) / 2


def hex_mask(width: int, height: int) -> np.ndarray:
    """Pixel [height, width] (bool), die die größte mittige Wabe mit Spitze oben mit einer Fläche berühren.

    Wabe und Pixel sind konvex, sie überlappen genau dann, wenn sich ihre Projektionen auf jede Kantennormale beider
    Formen überlappen (Trennachsensatz). Normalen der Wabe: (1, 0) und (1/2, ±√3/2), jeweils im Abstand des
    Inkreisradius, dazu die Achsen des Pixels.
    """
    hex_height = min(height, width / WIDTH_PER_HEIGHT)
    radius = hex_height / 2
    apothem = radius * WIDTH_PER_HEIGHT
    x0 = np.arange(width)[None, :] - width / 2
    y0 = np.arange(height)[:, None] - height / 2
    x1, y1 = x0 + 1, y0 + 1
    inside = (x1 > -apothem) & (x0 < apothem) & (y1 > -radius) & (y0 < radius)
    for ny in (WIDTH_PER_HEIGHT, -WIDTH_PER_HEIGHT):
        low = 0.5 * x0 + np.minimum(ny * y0, ny * y1)
        high = 0.5 * x1 + np.maximum(ny * y0, ny * y1)
        inside &= (high > -apothem) & (low < apothem)
    return inside


def apply_hex(image: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    """Wabe ausschneiden: außerhalb Alpha 0, und jedes durchsichtige Pixel trägt die Farbe `background`."""
    rgba = np.array(image.convert("RGBA"))
    rgba[..., 3][~hex_mask(image.width, image.height)] = 0
    rgba[rgba[..., 3] == 0, :3] = background
    return Image.fromarray(rgba, "RGBA")


def outside_pixels(image: Image.Image) -> int:
    """Zahl der sichtbaren Pixel außerhalb der Wabe, 0 bei einem Sprite aus `hexify`."""
    alpha = np.asarray(image.convert("RGBA"))[..., 3]
    return int(((alpha > 0) & ~hex_mask(image.width, image.height)).sum())


def hexify_tree(src: Path, dst: Path, background: tuple[int, int, int]) -> list[tuple[str, Path, Path]]:
    """Spiegelt `src` nach `dst`, PNGs als Wabe. Gibt je Sprite (Ordner relativ zu `src`, Quelle, Ziel) zurück.

    Was in `dst` unter denselben Namen wie in `src` liegt, wird vorher gelöscht, damit keine alten Sprites bleiben.
    """
    for entry in src.iterdir():
        target = dst / entry.name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    written = []
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".png":
            apply_hex(Image.open(path), background).save(target)
            written.append((path.parent.relative_to(src).as_posix(), path, target))
        else:
            shutil.copy2(path, target)
    return written


def preview_sheet(written: list[tuple[str, Path, Path]], path: Path, per_folder: int = 6, scale: int = 3) -> None:
    """Vorher und nachher nebeneinander, je Ordner eine Zeile mit den ersten `per_folder` Sprites, auf Schachbrett."""
    by_folder: dict[str, list[tuple[Path, Path]]] = {}
    for folder, src, dst in written:
        group = by_folder.setdefault(folder, [])
        if len(group) < per_folder:
            group.append((src, dst))
    size = max(Image.open(src).width for _, src, _ in written) * scale
    gap, label_h, left = 6, 12, 90
    pair = 2 * size + gap
    canvas = Image.new("RGB", (left + per_folder * (pair + 2 * gap), len(by_folder) * (size + label_h + gap) + gap),
                       (36, 36, 36))
    draw = ImageDraw.Draw(canvas)
    board = checkerboard(size, cell=4 * scale)
    for row, (folder, pairs) in enumerate(by_folder.items()):
        y = gap + row * (size + label_h + gap)
        draw.text((6, y + label_h), folder, fill=(255, 255, 255))
        for n, (src, dst) in enumerate(pairs):
            x = left + n * (pair + 2 * gap)
            draw.text((x, y), src.stem[:24], fill=(170, 170, 170))
            for k, file in enumerate((src, dst)):
                big = Image.open(file).convert("RGBA").resize((size, size), Image.NEAREST)
                tile = board.copy()
                tile.paste(big, (0, 0), big)
                canvas.paste(tile, (x + k * (size + gap), y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("data/composed"), help="quadratische Sprites (Ausgabe des Composers)")
    ap.add_argument("--output", type=Path, default=Path("data/hex"), help="Zielordner für die Waben")
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--sheet", type=Path, default=Path("outputs/hex/vorschau.png"), help="Vorschau vorher/nachher")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    src, dst = args.input.resolve(), args.output.resolve()
    if not src.is_dir():
        print(f"FEHLER {args.input} gibt es nicht, zuerst `compose` ausführen", file=sys.stderr)
        return 2
    if src == dst or src in dst.parents or dst in src.parents:
        print(f"FEHLER Ein- und Ausgabe dürfen nicht ineinander liegen: {args.input}, {args.output}", file=sys.stderr)
        return 2

    background = tuple(load_config(args.data_config)["background"])
    written = hexify_tree(src, dst, background)
    if not written:
        print(f"FEHLER keine PNG-Dateien in {args.input}", file=sys.stderr)
        return 2
    for folder, n in sorted(Counter(folder for folder, _, _ in written).items()):
        print(f"{folder}: {n} Sprites")
    preview_sheet(written, args.sheet)
    print(f"Waben: {args.output}")
    print(f"Vorschau: {args.sheet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
