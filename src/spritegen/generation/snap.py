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
