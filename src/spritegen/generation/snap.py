"""Raster-Snap: bringt eine hochskalierte Ausgabe (z. B. 512 px von Stable Diffusion) zurück auf das Pixelraster."""

import numpy as np


def grid_snap(image: np.ndarray, cell: int = 8) -> np.ndarray:
    """Jeder Block aus `cell`×`cell` Pixeln wird zu einem Pixel mit dem Median je Farbkanal.

    Eingabe [H, W, C] (uint8), Ausgabe [H/cell, W/cell, C]. Der Median ist robuster als der Mittelwert, weil er
    einzelne abweichende Pixel am Blockrand ignoriert und die Kanten scharf lässt.
    """
    h, w, c = image.shape
    if h % cell or w % cell:
        raise ValueError(f"Bildgröße {w}×{h} ist nicht durch {cell} teilbar")
    blocks = image.reshape(h // cell, cell, w // cell, cell, c)
    return np.median(blocks, axis=(1, 3)).round().astype(np.uint8)


def grid_fidelity(image: np.ndarray, cell: int = 8, mask: np.ndarray | None = None) -> float:
    """Wie gut eine hochskalierte Ausgabe dem Pixelraster folgt (Forschungsdesign: Pixelraster-Treue, nur LoRA).

    1 − (Streuung innerhalb der Blöcke / Streuung im ganzen Bild), je Farbkanal summiert. Echte, per Nearest vergrößerte
    Pixel-Art erreicht genau 1 (jeder Block einfarbig), weiches oder verschobenes Raster liegt darunter, ein Bild ohne
    jede Blockstruktur nahe 0. `mask` [H/cell, W/cell] beschränkt auf Blöcke innerhalb der Form (z. B. der Wabe).
    """
    h, w, c = image.shape
    if h % cell or w % cell:
        raise ValueError(f"Bildgröße {w}×{h} ist nicht durch {cell} teilbar")
    blocks = image.astype(np.float64).reshape(h // cell, cell, w // cell, cell, c).transpose(0, 2, 1, 3, 4)
    blocks = blocks.reshape(h // cell, w // cell, cell * cell, c)
    if mask is not None:
        blocks = blocks[np.asarray(mask, dtype=bool)]
    pixels = blocks.reshape(-1, c)
    total = pixels.var(axis=0).sum()
    if total == 0:
        return 1.0
    within = blocks.var(axis=-2).mean(axis=tuple(range(blocks.ndim - 2))).sum()
    return float(1 - within / total)
