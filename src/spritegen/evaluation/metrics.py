"""Metriken auf Sprites: Duplikatrate, Kopienrate, Naht-Score. Alle arbeiten auf Bildern [N, H, W, 3] (uint8)."""

import hashlib

import numpy as np

from spritegen.evaluation.palette import srgb_to_lab


def digest(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]


def d4_variants(image: np.ndarray) -> list[np.ndarray]:
    """Die acht Spiegelungen und 90°-Drehungen eines Bildes (Duplikate möglich, wenn es symmetrisch ist)."""
    variants = []
    for k in range(4):
        rotated = np.rot90(image, k)
        variants += [rotated, rotated[:, ::-1]]
    return variants


def expand_d4(images: np.ndarray) -> np.ndarray:
    """Alle verschiedenen Spiegelungen und Drehungen, in der Reihenfolge des ersten Auftretens."""
    seen, out = set(), []
    for image in images:
        for variant in d4_variants(image):
            key = digest(variant)
            if key not in seen:
                seen.add(key)
                out.append(np.ascontiguousarray(variant))
    return np.stack(out)


def duplicate_rate(images: np.ndarray) -> float:
    """Anteil der Bilder, die ein exaktes Duplikat eines anderen sind (1 minus verschiedene durch alle)."""
    return 1 - len({digest(i) for i in images}) / len(images)


def copy_rate(images: np.ndarray, reference_digests: set[str]) -> float:
    """Anteil der Bilder, die einem Referenzbild exakt entsprechen."""
    return float(np.mean([digest(i) in reference_digests for i in images]))


def seam_distance(images: np.ndarray, pairs: int = 2000, seed: int = 0) -> float:
    """Mittlerer Farbabstand (CIELAB) aneinandergrenzender Randpixel zufälliger Bildpaare, waagerecht und senkrecht."""
    rng = np.random.default_rng(seed)
    n = len(images)
    first = rng.integers(0, n, pairs)
    second = (first + rng.integers(1, max(n, 2), pairs)) % n if n > 1 else first
    half = pairs // 2
    lab = srgb_to_lab(images)
    horizontal = np.linalg.norm(lab[first[:half], :, -1] - lab[second[:half], :, 0], axis=-1).mean(axis=1)
    vertical = np.linalg.norm(lab[first[half:], -1, :] - lab[second[half:], 0, :], axis=-1).mean(axis=1)
    return float(np.concatenate([horizontal, vertical]).mean())


def seam_score(images: np.ndarray, reference: np.ndarray, pairs: int = 2000, seed: int = 0) -> float:
    """Naht-Abstand der erzeugten Bilder relativ zu echten Bildern (1 heißt: so glatt wie echte Sprites)."""
    baseline = seam_distance(reference, pairs, seed)
    return seam_distance(images, pairs, seed) / baseline if baseline > 0 else float("inf")
