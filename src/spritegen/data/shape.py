"""Form der Sprites (Quadrat oder Wabe): Maske der Pixel, die zum Sprite gehören, und Zuschnitt auf die Form.

Bei der Wabe (Ausgabe von `hexify`) zählen Erzeugen und Auswerten nur die Pixel innerhalb der Wabe. Außerhalb liegt
überall die Hintergrundfarbe aus data.yaml, genau wie in den Trainingssprites.
"""

import numpy as np

from spritegen.data.hexify import hex_mask

SHAPES = ("square", "hex")


def sprite_mask(shape: str, size: int) -> np.ndarray | None:
    """Bool-Maske [size, size] der Pixel, die zum Sprite gehören, beim Quadrat None (alle Pixel)."""
    if shape == "square":
        return None
    if shape == "hex":
        return hex_mask(size, size)
    raise ValueError(f"unbekannte Form {shape!r}, erlaubt sind {SHAPES}")


def cut_to_shape(images: np.ndarray, mask: np.ndarray | None, background: tuple[int, int, int]) -> np.ndarray:
    """Kopie der Bilder [..., H, W, 3], bei der alle Pixel außerhalb der Maske die Hintergrundfarbe haben."""
    out = np.array(images, copy=True)
    if mask is not None:
        out[..., ~mask, :] = np.asarray(background, dtype=out.dtype)
    return out


def scale_mask(mask: np.ndarray | None, factor: int) -> np.ndarray | None:
    """Maske für ein um `factor` vergrößertes Bild (jedes Pixel wird ein Block)."""
    return None if mask is None else np.kron(mask, np.ones((factor, factor), dtype=bool)).astype(bool)
