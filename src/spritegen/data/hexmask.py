#!/usr/bin/env python3
"""
hexmask.py -- Batch-Vorbereitung von Trainingsdaten fuer hexagon-foermige
Pixel-Art-Tile-Sprites (z.B. fuer LoRA-Finetuning oder GAN-Training).

Warum: Damit dein generatives Modell lernt, Inhalte zum Sechseck-Rand hin
"auslaufen" zu lassen statt dass ihnen nachtraeglich die Ecken abgeschnitten
werden, sollten die GROUND-TRUTH-Trainingsbilder schon in genau der Form
vorliegen, die du am Ende auch generierst: quadratische Leinwand (die
Aufloesung, die dein Diffusions-/GAN-Modell erzeugt), mit einem Sechseck
in der Mitte und transparenten Ecken drumherum (RGBA, Alpha=0 ausserhalb).

Das Skript:
  1. liest alle Bilder aus --input,
  2. schneidet/skaliert sie auf eine quadratische Zielgroesse (--size),
  3. legt eine Sechseck-Alphamaske drueber (flat-top oder pointy-top),
  4. schreibt das Ergebnis als RGBA-PNG nach --output,
  5. erzeugt zusaetzlich eine preview.png (Kontaktabzug einiger Beispiele
     vor/nach, auf Schachbrett-Hintergrund) zur schnellen Sichtkontrolle.

Beispiel:
    python hexmask.py --input ./raw_tiles --output ./hex_tiles \
        --size 512 --orientation flat --margin 0.0

Wichtig fuer Pixel-Art: Standardmaessig werden HARTE Kanten gezeichnet
(kein Anti-Aliasing), damit der Rand zur restlichen Pixel-Art passt.
Mit --antialias bekommst du stattdessen einen weich supersampleten Rand.
"""

import argparse
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tga"}


def hexagon_points(width: int, height: int, orientation: str, margin: float) -> list:
    """
    Liefert die 6 Eckpunkte eines regelmaessigen Sechsecks, zentriert in
    einer width x height Leinwand.

    orientation="flat"   -> flache Kante oben/unten (vertex bei 0 deg)
    orientation="pointy" -> Spitze oben/unten        (vertex bei 30 deg)

    Der Umkreisradius R wird so gewaehlt, dass das Sechseck in jedem Fall
    innerhalb der Leinwand bleibt (die jeweils engere Dimension begrenzt).
    margin (0..1) schrumpft R zusaetzlich nach innen.
    """
    cx, cy = width / 2, height / 2

    if orientation == "flat":
        r = min(width / 2, height / math.sqrt(3))
        angle_offset = 0
    elif orientation == "pointy":
        r = min(height / 2, width / math.sqrt(3))
        angle_offset = 30
    else:
        raise ValueError(f"unbekannte orientation: {orientation}")

    r *= (1 - margin)

    points = []
    for i in range(6):
        angle = math.radians(angle_offset + 60 * i)
        x = cx + r * math.cos(angle)
        y = cy + r * math.sin(angle)
        points.append((x, y))
    return points


def make_hex_mask(size: int, orientation: str, margin: float, antialias: bool,
                   pixel_size: int = 1) -> Image.Image:
    """Erzeugt eine L-Mode Maske (0/255) in Zielaufloesung `size` x `size`.

    pixel_size > 1: die Maske wird in der NATIVEN Pixel-Art-Aufloesung
    (size // pixel_size) gezeichnet und danach mit Nearest-Neighbor auf
    `size` hochskaliert. Dadurch folgt der Sechseckrand einer Treppenstufen-
    Silhouette aus ganzen Kunst-Pixel-Bloecken statt krummer Kanten quer
    durch einzelne Bloecke. --antialias wird in diesem Fall ignoriert,
    da harte Blockgrenzen der ganze Sinn der Uebung sind.
    """
    if pixel_size > 1:
        low = size // pixel_size
        low_mask = Image.new("L", (low, low), 0)
        draw = ImageDraw.Draw(low_mask)
        pts = hexagon_points(low, low, orientation, margin)
        draw.polygon(pts, fill=255)
        return low_mask.resize((size, size), Image.NEAREST)

    if antialias:
        supersample = 4
        big = size * supersample
        mask = Image.new("L", (big, big), 0)
        draw = ImageDraw.Draw(mask)
        pts = hexagon_points(big, big, orientation, margin)
        draw.polygon(pts, fill=255)
        mask = mask.resize((size, size), Image.LANCZOS)
    else:
        mask = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(mask)
        pts = hexagon_points(size, size, orientation, margin)
        draw.polygon(pts, fill=255)
    return mask


def fit_to_square(img: Image.Image, size: int, fit: str) -> Image.Image:
    """Bringt ein beliebiges Bild auf size x size (RGBA)."""
    img = img.convert("RGBA")
    w, h = img.size

    if fit == "crop":
        # zentriert auf das kleinere Seitenverhaeltnis zuschneiden, dann skalieren
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img = img.resize((size, size), Image.LANCZOS)
    elif fit == "pad":
        # auf Zielgroesse skalieren (laengere Seite passt), Rest transparent auffuellen
        scale = size / max(w, h)
        new_w, new_h = round(w * scale), round(h * scale)
        resized = img.resize((new_w, new_h), Image.LANCZOS)
        canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2), resized)
        img = canvas
    else:
        raise ValueError(f"unbekannter fit-Modus: {fit}")

    return img


def pixelate(img: Image.Image, native_res: int, palette: int, dither: bool) -> Image.Image:
    """
    Erzwingt ein echtes Pixel-Art-Raster: runterskalieren auf `native_res` x
    `native_res` (LANCZOS, fuer sauber gemittelte Farben beim Downsampling),
    Farbpalette auf `palette` Farben reduzieren, dann mit Nearest-Neighbor
    zurueck auf die urspruengliche Groesse hochskalieren. Danach hat das Bild
    ein festes Blockraster der Groesse (size // native_res) - genau das, was
    --pixel-size beim Maskieren braucht.

    dither=False (Standard): jeder native Pixel ist eine einzelne flache
    Farbe -> klar lesbare Bloecke. dither=True: Floyd-Steinberg-Dithering
    zwischen benachbarten nativen Pixeln fuer einen texturierteren Retro-Look
    (bleibt trotzdem rasterkonform, da nur ganze native Pixel gesetzt werden).
    """
    size = img.size[0]
    rgb = img.convert("RGB")
    small = rgb.resize((native_res, native_res), Image.LANCZOS)

    dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    quantized = small.quantize(colors=palette, method=Image.MEDIANCUT, dither=dither_mode).convert("RGB")

    big = quantized.resize((size, size), Image.NEAREST)

    if img.mode == "RGBA":
        alpha = img.split()[3]
        big_rgba = big.convert("RGBA")
        big_rgba.putalpha(alpha)
        return big_rgba
    return big.convert("RGBA")


def apply_hex_mask(img: Image.Image, mask: Image.Image) -> Image.Image:
    """Kombiniert bestehenden Alphakanal mit der Sechseckmaske (Schnittmenge)."""
    r, g, b, a = img.split()
    # Schnittmenge: ein Pixel ist nur sichtbar, wenn es VORHER schon sichtbar
    # war UND innerhalb des Sechsecks liegt.
    new_a = Image.composite(a, Image.new("L", img.size, 0), mask)
    return Image.merge("RGBA", (r, g, b, new_a))


def checkerboard(size: int, cell: int = 16) -> Image.Image:
    """Schachbrett-Hintergrund, um Transparenz in der Preview sichtbar zu machen."""
    bg = Image.new("RGB", (size, size), (200, 200, 200))
    draw = ImageDraw.Draw(bg)
    for y in range(0, size, cell):
        for x in range(0, size, cell):
            if (x // cell + y // cell) % 2 == 0:
                draw.rectangle([x, y, x + cell, y + cell], fill=(160, 160, 160))
    return bg


def build_preview(pairs: list, size: int, out_path: Path, max_items: int = 6) -> None:
    """pairs: Liste von (square_fitted_RGBA, masked_RGBA). Baut ein Vorher/Nachher-Kontaktblatt.

    WICHTIG: die 'Vorher'-Seite ist absichtlich schon dieselbe quadratisch
    zugeschnittene/skalierte Version, die auch tatsaechlich weiterverarbeitet
    wurde (nach fit_to_square, vor Pixelierung/Maskierung) - NICHT das rohe
    Originalbild. Ein rohes, nicht-quadratisches Original einfach auf ein
    Quadrat zu resizen wuerde es verzerren (stauchen/strecken) und damit
    einen falschen Eindruck erwecken, wie viel vom Bildinhalt durch den
    quadratischen Zuschnitt tatsaechlich verloren geht.
    """
    pairs = pairs[:max_items]
    if not pairs:
        return
    n = len(pairs)
    cell = min(size, 256)
    sheet = Image.new("RGB", (cell * 2, cell * n), (255, 255, 255))
    for i, (square_fitted, masked) in enumerate(pairs):
        o = square_fitted.convert("RGBA").resize((cell, cell))
        m = masked.convert("RGBA").resize((cell, cell))
        bg = checkerboard(cell)
        bg_o = bg.copy()
        bg_o.paste(o, (0, 0), o)
        bg_m = bg.copy()
        bg_m.paste(m, (0, 0), m)
        sheet.paste(bg_o, (0, i * cell))
        sheet.paste(bg_m, (cell, i * cell))
    sheet.save(out_path)


def main():
    ap = argparse.ArgumentParser(description="Sechseck-Maskierung fuer Tile-Trainingsdaten")
    ap.add_argument("--input", required=True, type=Path, help="Ordner mit Quellbildern")
    ap.add_argument("--output", required=True, type=Path, help="Zielordner fuer maskierte PNGs")
    ap.add_argument("--size", type=int, default=512, help="Zielaufloesung (quadratisch), Standard 512")
    ap.add_argument("--orientation", choices=["flat", "pointy"], default="flat",
                     help="flat-top oder pointy-top Sechseck (Standard: flat)")
    ap.add_argument("--margin", type=float, default=0.0,
                     help="0..1, schrumpft das Sechseck nach innen (Standard 0 = beruehrt den Rand)")
    ap.add_argument("--fit", choices=["crop", "pad"], default="crop",
                     help="wie nicht-quadratische Quellbilder auf --size gebracht werden")
    ap.add_argument("--antialias", action="store_true",
                     help="weiche statt harte Maskenkante (Standard: harte Kante, gut fuer Pixel-Art)")
    ap.add_argument("--pixel-size", type=int, default=1,
                     help="Groesse eines 'Kunst-Pixels' in Ausgabepixeln (z.B. 16, wenn 512px-Kacheln "
                          "eigentlich 32x32 native Pixel-Art sind). Richtet den Sechseckrand an ganzen "
                          "Kunst-Pixel-Bloecken aus statt an krummen Sub-Pixel-Kanten. Wird bei --native-res "
                          "automatisch passend gesetzt, falls nicht explizit angegeben.")
    ap.add_argument("--native-res", type=int, default=0,
                     help="Erzwingt ein echtes Pixel-Art-Raster: Downsampling auf diese native Aufloesung "
                          "+ Palettenreduktion + Nearest-Upscale, VOR der Maskierung. Noetig, wenn deine "
                          "Quellbilder 'pixel-art-stylisiert' sind, aber kein echtes festes Raster haben "
                          "(z.B. KI-generierte Bilder ohne explizite Pixelierung). 0 = aus.")
    ap.add_argument("--palette", type=int, default=32,
                     help="Anzahl Farben bei --native-res (Standard 32). Nur relevant, wenn --native-res gesetzt ist.")
    ap.add_argument("--dither", action="store_true",
                     help="Floyd-Steinberg-Dithering statt flacher Bloecke bei --native-res (Standard: aus).")
    ap.add_argument("--ext", default="", help="Kommagetrennte Liste erlaubter Endungen, z.B. png,jpg")
    args = ap.parse_args()

    if args.size % 8 != 0:
        print(f"[Warnung] --size {args.size} ist nicht durch 8 teilbar - "
              f"das kann mit manchen Diffusionsmodellen (Latent-Downsampling) Probleme geben.",
              file=sys.stderr)

    if args.native_res:
        if args.size % args.native_res != 0:
            sys.exit(f"--size ({args.size}) muss durch --native-res ({args.native_res}) teilbar sein.")
        if args.pixel_size == 1:  # nicht explizit vom Nutzer gesetzt -> automatisch ableiten
            args.pixel_size = args.size // args.native_res
            print(f"[Info] --pixel-size automatisch auf {args.pixel_size} gesetzt "
                  f"(= --size {args.size} / --native-res {args.native_res})")

    if args.pixel_size > 1 and args.size % args.pixel_size != 0:
        sys.exit(f"--size ({args.size}) muss durch --pixel-size ({args.pixel_size}) teilbar sein.")

    allowed_ext = SUPPORTED_EXT
    if args.ext:
        allowed_ext = {("." + e.strip().lstrip(".")).lower() for e in args.ext.split(",")}

    if not args.input.is_dir():
        sys.exit(f"Eingabeordner nicht gefunden: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)

    mask = make_hex_mask(args.size, args.orientation, args.margin, args.antialias, args.pixel_size)

    files = sorted(
        p for p in args.input.iterdir()
        if p.is_file() and p.suffix.lower() in allowed_ext
    )
    if not files:
        sys.exit(f"Keine passenden Bilder in {args.input} gefunden (Endungen: {sorted(allowed_ext)})")

    preview_pairs = []
    n_ok, n_fail = 0, 0
    for path in files:
        try:
            orig = Image.open(path)
            if args.fit == "crop":
                w, h = orig.size
                if max(w, h) and (abs(w - h) / max(w, h)) > 0.15:
                    lost_pct = round((1 - min(w, h) / max(w, h)) * 100)
                    print(f"[Warnung] {path.name}: Original ist {w}x{h} (nicht quadratisch) - "
                          f"--fit crop schneidet dabei ca. {lost_pct}% des Bildes am Rand ab.",
                          file=sys.stderr)
            square = fit_to_square(orig, args.size, args.fit)
            square_before = square.copy()  # fuer die Vorschau: Stand VOR Pixelierung/Maskierung
            if args.native_res:
                square = pixelate(square, args.native_res, args.palette, args.dither)
            masked = apply_hex_mask(square, mask)
            out_path = args.output / (path.stem + ".png")
            masked.save(out_path)
            if len(preview_pairs) < 6:
                preview_pairs.append((square_before, masked))
            n_ok += 1
        except Exception as e:
            print(f"[Fehler] {path.name}: {e}", file=sys.stderr)
            n_fail += 1

    preview_path = args.output / "_preview.png"
    build_preview(preview_pairs, args.size, preview_path)

    print(f"Fertig: {n_ok} Bilder maskiert -> {args.output}")
    if n_fail:
        print(f"{n_fail} Bilder fehlgeschlagen (siehe Meldungen oben)")
    print(f"Sichtkontrolle: {preview_path}")


if __name__ == "__main__":
    main()
