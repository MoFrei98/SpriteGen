"""Metriken auf Sprites: Duplikatrate, Kopienrate, Naht-Score. Alle arbeiten auf Bildern [N, H, W, 3] (uint8).

Die Form der Sprites ist Quadrat oder Wabe (`shape`). Sie bestimmt, welche Spiegelungen und Drehungen die Form erhalten
und entlang welcher Kanten Nachbarn aneinandergrenzen.
"""

import hashlib
import math
from functools import lru_cache

import numpy as np

from spritegen.evaluation.palette import srgb_to_lab

SQRT3 = math.sqrt(3)


def digest(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]


def d4_variants(image: np.ndarray) -> list[np.ndarray]:
    """Die acht Spiegelungen und 90°-Drehungen eines Bildes (Duplikate möglich, wenn es symmetrisch ist)."""
    variants = []
    for k in range(4):
        rotated = np.rot90(image, k)
        variants += [rotated, rotated[:, ::-1]]
    return variants


def hex_variants(image: np.ndarray) -> list[np.ndarray]:
    """Das Bild und die Spiegelungen und die 180°-Drehung, die eine Wabe mit Spitze oben auf sich selbst abbilden."""
    return [image, image[:, ::-1], image[::-1], image[::-1, ::-1]]


def variants(image: np.ndarray, shape: str = "square") -> list[np.ndarray]:
    if shape == "square":
        return d4_variants(image)
    if shape == "hex":
        return hex_variants(image)
    raise ValueError(f"unbekannte Form {shape!r}, erlaubt sind 'square' und 'hex'")


def expand_variants(images: np.ndarray, shape: str = "square") -> np.ndarray:
    """Alle verschiedenen formerhaltenden Spiegelungen und Drehungen, in der Reihenfolge des ersten Auftretens."""
    seen, out = set(), []
    for image in images:
        for variant in variants(image, shape):
            key = digest(variant)
            if key not in seen:
                seen.add(key)
                out.append(np.ascontiguousarray(variant))
    return np.stack(out)


def expand_d4(images: np.ndarray) -> np.ndarray:
    return expand_variants(images, "square")


def duplicate_rate(images: np.ndarray) -> float:
    """Anteil der Bilder, die ein exaktes Duplikat eines anderen sind (1 minus verschiedene durch alle)."""
    return 1 - len({digest(i) for i in images}) / len(images)


def copy_rate(images: np.ndarray, reference_digests: set[str]) -> float:
    """Anteil der Bilder, die einem Referenzbild exakt entsprechen."""
    return float(np.mean([digest(i) in reference_digests for i in images]))


@lru_cache(maxsize=None)
def hex_seam_pixels(size: int) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...]:
    """Pixelpaare beiderseits der gemeinsamen Kante zweier Waben, für die drei Nachbarrichtungen (rechts, rechts oben,
    rechts unten). Ergebnis je Richtung: (y, x) des Pixels in Sprite A, (y, x) des Nachbarpixels in Sprite B.

    Das Wabengitter hat Spitze oben und ganzzahlige Versätze (bei 64 px: 55 px zur Seite, oder 28 px zur Seite und 48 px
    nach oben oder unten). Jedes Pixel der Leinwand gehört zur Wabe mit dem nächsten Mittelpunkt im ganzen Gitter, nicht nur
    zu A oder B: sonst liefe die Grenze über die ganze Höhe und nicht nur über die gemeinsame Kante. Ein Paar ist ein waagerecht
    oder senkrecht benachbartes Pixelpaar, das einmal A und einmal B gehört.
    """
    width, rows = size * SQRT3 / 2, size * 0.75
    centre = size / 2
    lattice = {(i, j): (i * width + j * width / 2, j * rows) for i in range(-2, 3) for j in range(-2, 3)}
    keys = list(lattice)
    a_index = keys.index((0, 0))
    result = []
    for neighbour in ((1, 0), (1, -1), (0, 1)):  # rechts, rechts oben, rechts unten
        b_index = keys.index(neighbour)
        dx, dy = (round(v) for v in lattice[neighbour])  # B liegt auf ganzen Pixeln
        ys, xs = np.mgrid[min(0, dy) - 1:max(size, dy + size) + 1, -1:dx + size + 1]
        distance = np.stack([(xs + 0.5 - centre - cx) ** 2 + (ys + 0.5 - centre - cy) ** 2 for cx, cy in lattice.values()])
        owner = distance.argmin(axis=0)
        is_a, is_b = owner == a_index, owner == b_index
        covered = np.where(is_b, (xs >= dx) & (xs < dx + size) & (ys >= dy) & (ys < dy + size),
                           (xs >= 0) & (xs < size) & (ys >= 0) & (ys < size))
        parts = ([], [], [], [])
        for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
            differs = ((is_a[first] & is_b[second]) | (is_b[first] & is_a[second])) & covered[first] & covered[second]
            a_first = is_a[first]
            at_a = lambda arr: np.where(a_first, arr[first], arr[second])[differs]
            at_b = lambda arr: np.where(a_first, arr[second], arr[first])[differs]
            parts[0].append(at_a(ys))
            parts[1].append(at_a(xs))
            parts[2].append(at_b(ys) - dy)
            parts[3].append(at_b(xs) - dx)
        result.append(tuple(np.concatenate(p) for p in parts))
    return tuple(result)


def seam_distance(images: np.ndarray, pairs: int = 2000, seed: int = 0, shape: str = "square") -> float:
    """Mittlerer Farbabstand (CIELAB) aneinandergrenzender Pixel zufälliger Bildpaare.

    Quadrat: rechter Rand gegen linken Rand und unterer gegen oberer, je zur Hälfte. Wabe: Paare mit zufälliger der drei
    Nachbarrichtungen, verglichen werden die Pixel beiderseits der gemeinsamen schrägen oder senkrechten Kante.
    """
    rng = np.random.default_rng(seed)
    n = len(images)
    first = rng.integers(0, n, pairs)
    second = (first + rng.integers(1, max(n, 2), pairs)) % n if n > 1 else first
    lab = srgb_to_lab(images)
    if shape == "hex":
        direction = rng.integers(0, 3, pairs)
        distances = np.empty(pairs)
        for d, (ya, xa, yb, xb) in enumerate(hex_seam_pixels(images.shape[1])):
            chosen = direction == d
            a, b = lab[first[chosen][:, None], ya[None, :], xa[None, :]], lab[second[chosen][:, None], yb[None, :], xb[None, :]]
            distances[chosen] = np.linalg.norm(a - b, axis=-1).mean(axis=1)
        return float(distances.mean())
    if shape != "square":
        raise ValueError(f"unbekannte Form {shape!r}, erlaubt sind 'square' und 'hex'")
    half = pairs // 2
    horizontal = np.linalg.norm(lab[first[:half], :, -1] - lab[second[:half], :, 0], axis=-1).mean(axis=1)
    vertical = np.linalg.norm(lab[first[half:], -1, :] - lab[second[half:], 0, :], axis=-1).mean(axis=1)
    return float(np.concatenate([horizontal, vertical]).mean())


def seam_score(images: np.ndarray, reference: np.ndarray, pairs: int = 2000, seed: int = 0, shape: str = "square") -> float:
    """Naht-Abstand der erzeugten Bilder relativ zu echten Bildern (1 heißt: so glatt wie echte Sprites)."""
    baseline = seam_distance(reference, pairs, seed, shape)
    return seam_distance(images, pairs, seed, shape) / baseline if baseline > 0 else float("inf")
