"""Zeichnet das Ablaufdiagramm für LoRA-Pfad und GAN-Pfad (Abbildung im Forschungsdesign).

Aufruf:  python docs/figures/ablauf_lora_gan.py [Ausgabedatei]
Die Größe entspricht der Größe im Dokument (6,0 x 7,6 Zoll), die Schriftgrößen sind damit die gedruckten.
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

SURFACE, INK, INK_2, MUTED, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
BLUE, BLUE_TINT = "#2a78d6", "#e8f0fb"
ORANGE, ORANGE_TINT = "#eb6834", "#fdece4"
SHARED_TINT = "#f1f0ec"

W, H = 6.0, 7.6
LABEL_X = 0.70
LORA_X, GAN_X, COL_W = 0.78, 3.42, 2.50
SHARED_X, SHARED_W = LORA_X, GAN_X + COL_W - LORA_X
ROW_H, GAP = 0.62, 0.20


def box(ax, x, y, w, h, lines, edge, fill, dashed=False, lw=1.1, cx=None):
    """Kasten mit abgerundeten Ecken; y ist die Oberkante. Erste Zeile fett, Zeilen mit "misst:" kursiv."""
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec=edge, lw=lw,
                                ls=(0, (3, 2)) if dashed else "-", zorder=2))
    n = len(lines)
    step = 0.15
    top = y - h / 2 + (n - 1) * step / 2
    for i, text in enumerate(lines):
        is_tag = text.startswith("misst:")
        ax.text(cx if cx is not None else x + w / 2, top - i * step, text, ha="center", va="center", zorder=3,
                fontsize=8.2 if i == 0 else 7.3, fontweight="bold" if i == 0 else "normal",
                fontstyle="italic" if is_tag else "normal", color=INK if i == 0 else INK_2)


def arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.2, color=MUTED,
                                 ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=1))


def mosaic(ax, x, y, size, palette, seed, cells=8):
    """Kleine Pixel-Mosaik-Fläche als Platzhalter für ein Tile (eigene Zeichnung, kein Material aus Fremdquellen)."""
    rng = np.random.default_rng(seed)
    cell = size / cells
    picks = rng.choice(len(palette), size=(cells, cells), p=[0.5] + [0.5 / (len(palette) - 1)] * (len(palette) - 1))
    for r in range(cells):
        for c in range(cells):
            ax.add_patch(Rectangle((x + c * cell, y - (r + 1) * cell), cell, cell, fc=palette[picks[r, c]], ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y - size), size, size, fc="none", ec=INK_2, lw=0.6, zorder=4))


def build() -> Figure:
    fig = Figure(figsize=(W, H), dpi=300, facecolor=SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    ax.text(0.1, 7.42, "Ablauf von den Trainingsdaten bis zur Bewertung", fontsize=10.5, fontweight="bold", color=INK, va="center")

    def row_label(y_top, h, text):
        ax.text(LABEL_X, y_top - h / 2, text, ha="right", va="center", fontsize=7.6, color=MUTED, fontweight="bold")

    # Daten (gemeinsam), mit vier Beispielkacheln als Platzhalter
    data_top, data_h = 7.12, 0.62
    box(ax, SHARED_X, data_top, SHARED_W, data_h, ["Trainingsdaten", "aus LPC-Teilen zusammengesetzte Sprites, 64×64", "vier Klassen, fester Split, Datenstufen 25, 50, 100 %"],
        AXIS, SHARED_TINT, cx=2.66)
    row_label(data_top, data_h, "Daten")
    swatches = [["#3b8a34", "#4aa043", "#2f7a2c", "#e0c040"], ["#1d5a3a", "#27704a", "#133d28", "#3d8a4f"],
                ["#b5532f", "#d8d2c4", "#8a3f22", "#6b5a4a"], ["#c9a24a", "#a8803a", "#dcc078", "#7a5a2a"]]
    for i, palette in enumerate(swatches):
        mosaic(ax, 4.64 + i * 0.30, data_top - 0.18, 0.26, palette, seed=10 + i, cells=6)

    # Spaltenköpfe
    head_top, head_h = 6.38, 0.34
    for x, color, tint, title in ((LORA_X, BLUE, BLUE_TINT, "LoRA-Pfad: SD 1.5 vortrainiert"), (GAN_X, ORANGE, ORANGE_TINT, "GAN-Pfad: cDCGAN von null")):
        ax.add_patch(FancyBboxPatch((x, head_top - head_h), COL_W, head_h, boxstyle="round,pad=0,rounding_size=0.06", fc=tint, ec=color, lw=1.8, zorder=2))
        ax.text(x + COL_W / 2, head_top - head_h / 2, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK, zorder=3)
        arrow(ax, x + COL_W / 2, data_top - data_h, x + COL_W / 2, head_top)

    rows = [
        ("Eingabe", ["Tile 64×64 auf 512 px", "Nearest, 1 Art-Pixel = 8 px"], ["Tile 64×64, nativ", "DiffAugment nur beim Training"]),
        ("Bedingung", ["Caption", "„pixeltile, <Klasse>“"], ["Klassenlabel", "Embedding im Generator,", "Projection-Discriminator"]),
        ("Training", ["LoRA-Adapter trainieren", "SD 1.5 bleibt eingefroren", "misst: GPU-Stunden, VRAM, Parameter"],
         ["cDCGAN trainieren", "alle Gewichte, von Grund auf", "misst: GPU-Stunden, VRAM, Parameter"]),
        ("Erzeugen", ["512 px Rohausgabe", "feste CFG, Schritte, Negativprompt", "misst: Latenz pro Tile"],
         ["64×64 Rohausgabe", "Rauschen z plus Klassenlabel", "misst: Latenz pro Tile"]),
        ("Raster", ["Raster-Snap", "÷8 per Nearest auf 64×64", "misst: Pixelraster-Treue"], ["kein Snap nötig", "das Raster entsteht nativ"]),
    ]
    y = head_top - head_h - GAP
    tops = []
    for label, lora, gan in rows:
        tops.append(y)
        box(ax, LORA_X, y, COL_W, ROW_H, lora, BLUE, BLUE_TINT)
        is_skip = label == "Raster"
        box(ax, GAN_X, y, COL_W, ROW_H, gan, ORANGE if not is_skip else AXIS, ORANGE_TINT if not is_skip else SURFACE, dashed=is_skip)
        row_label(y, ROW_H, label)
        y -= ROW_H + GAP
    # Pfeile in den Spalten: Spaltenkopf -> Zeile 1 -> ... -> Zeile 5
    for x in (LORA_X, GAN_X):
        cx = x + COL_W / 2
        arrow(ax, cx, head_top - head_h, cx, tops[0])
    for i in range(len(tops) - 1):
        for x in (LORA_X, GAN_X):
            cx = x + COL_W / 2
            arrow(ax, cx, tops[i] - ROW_H, cx, tops[i + 1], dashed=(x == GAN_X and i == len(tops) - 2))

    # Palette-Snap (gemeinsam)
    pal_top, pal_h = y, 0.50
    box(ax, SHARED_X, pal_top, SHARED_W, pal_h, ["Palette-Snap, identisch für beide Pfade", "Paletten-Treue wird an Rohausgabe und nach dem Snap gemessen"], INK, SHARED_TINT, lw=1.5)
    row_label(pal_top, pal_h, "Palette")
    for x in (LORA_X, GAN_X):
        cx = x + COL_W / 2
        arrow(ax, cx, tops[-1] - ROW_H, cx, pal_top)

    # Bewertung (gemeinsam)
    ev_top, ev_h = pal_top - pal_h - GAP, 0.78
    box(ax, SHARED_X, ev_top, SHARED_W, ev_h,
        ["Bewertung am fertigen 64×64-Tile", "KID (Hauptmetrik), FD mit DINOv2, Paletten-Treue,", "Diversität, Naht-Score, Nutzerstudie", "3 Seeds und 3 Datenstufen, Mittel und Streuung"],
        AXIS, SHARED_TINT)
    row_label(ev_top, ev_h, "Bewertung")
    arrow(ax, SHARED_X + SHARED_W / 2, pal_top - pal_h, SHARED_X + SHARED_W / 2, ev_top)

    ax.text(SHARED_X, ev_top - ev_h - 0.17, "Sechseck-Maske erst am Ende, nur für die Darstellung im Spiel.",
            fontsize=7, color=INK_2, fontstyle="italic", va="center")
    return fig


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_suffix(".png")
    build().savefig(out)
    print(out)
