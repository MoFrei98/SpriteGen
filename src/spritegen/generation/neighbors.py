"""Nachbarn einer neuen Wabe: Bilder der belegten Nachbarzellen einlesen und um die neue Wabe legen.

Das Spiel schickt dem Live-Server zu einer Karte die Bilder ihrer belegten Nachbarzellen mit (server.py, POST /generate).
Das LoRA malt die neue Wabe dann in deren Ränder hinein (Inpainting, `sd.sample_latents` mit `known`). Dafür entsteht
hier eine Leinwand in Spritegröße: innen die neue Wabe (wird erzeugt), außen in den Ecken und an den Seiten des Quadrats
ein schmaler Streifen der Nachbarwaben, so wie sie im Spiel daneben liegen. Weiter außen und wo kein Nachbar liegt,
steht wie im Training die Hintergrundfarbe.

Warum nur ein Streifen (Versuch vom 07.12.2026, lora-sdxl-001, Wiese zwischen Wiesen und zwischen Wald und Feld): Das
LoRA kennt Waben nur mit Hintergrund ringsum. Ist das ganze Quadrat außen mit Nachbarn gefüllt, malt es große rote
Flächen in die Wabe (Rot nach Palette 21 % statt 4 % ohne Nachbarn). Mit Streifen bis 4 Pixel (bei 64 px) verschwinden
sie (0 %), ab 6 Pixeln kommen sie zurück (3 %, bei 8 Pixeln 6 %). Wald und Feld fügen sich bei jeder Breite ein.
Kleinere Klassifikator-freie Führung, Negativprompt und RePaint-Nachrauschen halfen weniger oder verschoben die Klasse.

Richtungen im Bild, oben ist Norden. Gitter mit Spitze oben wie in DorfGen; die Reihenfolge entspricht
EvenRowOffsets und OddRowOffsets in PlayfieldState.cs (Unity zählt y nach oben, ungerade Reihen sind nach rechts
versetzt):

    Richtung  Lage           Unity, gerade Reihe   Unity, ungerade Reihe
    e         rechts         (+1,  0)              (+1,  0)
    ne        rechts oben    ( 0, +1)              (+1, +1)
    nw        links oben     (-1, +1)              ( 0, +1)
    w         links          (-1,  0)              (-1,  0)
    sw        links unten    (-1, -1)              ( 0, -1)
    se        rechts unten   ( 0, -1)              (+1, -1)
"""

import io

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import distance_transform_edt

from spritegen.data.hexify import WIDTH_PER_HEIGHT, hex_mask

DIRECTIONS = ("e", "ne", "nw", "w", "sw", "se")
CONTEXT_BAND = 4 / 64  # Breite des Nachbarstreifens als Anteil der Spritegröße, siehe oben
# Versatz der Nachbarmitte in Wabenbreiten (x) und Reihenabständen (y, nach unten positiv)
_STEPS = {"e": (1.0, 0), "ne": (0.5, -1), "nw": (-0.5, -1), "w": (-1.0, 0), "sw": (-0.5, 1), "se": (0.5, 1)}


def neighbor_offsets(size: int) -> dict[str, tuple[float, float]]:
    """Versatz (dx, dy) in Pixeln von der Mitte der Wabe zur Mitte jedes Nachbarn, für Sprites mit Kantenlänge `size`.

    Die Wabe ist `size` hoch (Spitze zu Spitze) und `size`·√3/2 breit, Reihen liegen 3/4 der Höhe auseinander.
    """
    width, rows = size * WIDTH_PER_HEIGHT, size * 0.75
    return {d: (sx * width, sy * rows) for d, (sx, sy) in _STEPS.items()}


def lattice_owner(size: int) -> np.ndarray:
    """Je Pixel des Quadrats [size, size] die Wabe, zu der es im Gitter gehört: -1 die eigene, sonst der Index in
    DIRECTIONS. Maßgeblich ist der nächste Mittelpunkt (die Waben eines Gitters sind genau diese Zellen)."""
    centre = size / 2
    ys, xs = np.mgrid[0:size, 0:size] + 0.5 - centre
    offsets = neighbor_offsets(size)
    centres = [(0.0, 0.0)] + [offsets[d] for d in DIRECTIONS]
    distance = np.stack([(xs - cx) ** 2 + (ys - cy) ** 2 for cx, cy in centres])
    return distance.argmin(axis=0) - 1


def read_neighbor(data: bytes, size: int) -> np.ndarray:
    """Bild einer Nachbarkarte (PNG oder JPG, beliebige Größe) -> Sprite [size, size, 3] uint8.

    Wie im Spiel zählt die größte mittige Wabe (CardGenerator.cs). Karten aus `card_png` sind ganzzahlig vergrößerte
    Sprites, sie kommen hier pixelgenau zurück. Durchsichtige Pixel und Pixel außerhalb der Wabe bekommen die Farbe
    des nächsten sichtbaren Pixels, damit ein Rundungsfehler beim Nachschlagen am Wabenrand nie Hintergrund trifft.
    """
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError(f"kein lesbares Bild ({error})") from error
    rgba = image.convert("RGBA")
    side = min(rgba.height, rgba.width / WIDTH_PER_HEIGHT)  # Höhe der größten Wabe, ihr Quadrat ist side × side
    left, top = (rgba.width - side) / 2, (rgba.height - side) / 2
    box = tuple(round(v) for v in (left, top, left + side, top + side))
    rgba = np.asarray(rgba.crop(box).resize((size, size), Image.Resampling.NEAREST))
    visible = hex_mask(size, size) & (rgba[..., 3] >= 128)
    if not visible.any():
        raise ValueError("das Bild hat innerhalb der Wabe keine sichtbaren Pixel")
    rgb = rgba[..., :3]
    if not visible.all():
        _, (rows, cols) = distance_transform_edt(~visible, return_indices=True)
        rgb = rgb[rows, cols]
    return np.ascontiguousarray(rgb)


def context_band(size: int) -> int:
    """Breite des Nachbarstreifens in Pixeln für Sprites mit Kantenlänge `size` (4 bei 64 px, mindestens 1)."""
    return max(1, round(size * CONTEXT_BAND))


def compose(neighbors: dict[str, np.ndarray], mask: np.ndarray, background: tuple[int, int, int],
            band: float | None = None) -> np.ndarray:
    """Leinwand [size, size, 3] uint8 um die neue Wabe: innerhalb von `mask` die Hintergrundfarbe (dort wird erzeugt),
    außerhalb je Pixel die Farbe der Nachbarwabe, zu der es im Gitter gehört. Fehlt dieser Nachbar, steht dort die
    Hintergrundfarbe wie in den Trainingsdaten.

    `neighbors`: Richtung -> Sprite [size, size, 3] (aus `read_neighbor`).
    `band`: nur Pixel bis zu diesem Abstand von der Wabe zeigen den Nachbarn, weiter außen steht die Hintergrundfarbe
    (Server: `context_band`). Ohne `band` das ganze Quadrat.
    """
    size = mask.shape[0]
    unknown = sorted(set(neighbors) - set(DIRECTIONS))
    if unknown:
        raise ValueError(f"unbekannte Richtung {', '.join(unknown)}, erlaubt: {', '.join(DIRECTIONS)}")
    canvas = np.empty((size, size, 3), dtype=np.uint8)
    canvas[:] = background
    owner = lattice_owner(size)
    offsets = neighbor_offsets(size)
    ys, xs = np.mgrid[0:size, 0:size]
    for index, direction in enumerate(DIRECTIONS):
        sprite = neighbors.get(direction)
        if sprite is None:
            continue
        if sprite.shape != (size, size, 3):
            raise ValueError(f"Nachbar {direction}: erwartet [{size}, {size}, 3], nicht {list(sprite.shape)}")
        chosen = (owner == index) & ~mask
        dx, dy = offsets[direction]
        # Pixelmitte in Koordinaten des Nachbarn; die Ränder des Quadrats liegen höchstens einen Rundungsschritt außerhalb
        ny = np.clip(np.floor(ys[chosen] + 0.5 - dy), 0, size - 1).astype(int)
        nx = np.clip(np.floor(xs[chosen] + 0.5 - dx), 0, size - 1).astype(int)
        canvas[chosen] = sprite[ny, nx]
    if band is not None:
        canvas[distance_transform_edt(~mask) > band] = background
    return canvas


def known_latent_mask(mask: np.ndarray, cell: int, vae_factor: int) -> np.ndarray:
    """Maske [h, w] der Latent-Pixel, die vorgegeben bleiben (außerhalb der Wabe), für ein Sprite, das um `cell`
    vergrößert in einen VAE mit Verkleinerung `vae_factor` geht. Ein Latent-Pixel ist nur vorgegeben, wenn alle seine
    Bildpixel außerhalb der Wabe liegen; was die Wabe berührt, wird erzeugt. Bei SD 1.5 mit 8-facher Vergrößerung ist
    ein Latent-Pixel genau ein Sprite-Pixel."""
    outside = np.kron(~mask, np.ones((cell, cell), dtype=bool)).astype(bool)
    side = outside.shape[0]
    if side % vae_factor:
        raise ValueError(f"Bildgröße {side} ist nicht durch den VAE-Faktor {vae_factor} teilbar")
    n = side // vae_factor
    return outside.reshape(n, vae_factor, n, vae_factor).all(axis=(1, 3))


def mean_color(neighbors: dict[str, np.ndarray], mask: np.ndarray) -> tuple[int, int, int]:
    """Mittlere Farbe der Nachbarn innerhalb ihrer Wabe (für die einfarbigen Testkarten)."""
    pixels = np.concatenate([sprite[mask] for sprite in neighbors.values()]).astype(float)
    return tuple(int(round(v)) for v in pixels.mean(axis=0))
