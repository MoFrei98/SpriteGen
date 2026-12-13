"""Referenzpalette, Palette-Snap und Farbabstand (CIELAB).

Die Palette einer Klasse sind alle Farben ihrer Trainingssprites. Der Abstand zweier Farben ist die euklidische
Distanz in CIELAB (CIE76, D65), die Paletten-Treue der mittlere Abstand jedes Pixels zur nächsten Palettenfarbe.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

_M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_EPS, _KAPPA = (6 / 29) ** 3, 1 / (3 * (6 / 29) ** 2)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [..., 3] (0 bis 255) nach CIELAB [..., 3]."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (linear @ _M.T) / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), _KAPPA * xyz + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB [..., 3] nach sRGB [..., 3] (uint8), Umkehrung von srgb_to_lab. Farben außerhalb von sRGB werden beschnitten."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f ** 3, (f - 4 / 29) / _KAPPA) * _WHITE
    linear = np.clip(xyz @ np.linalg.inv(_M).T, 0.0, 1.0)
    c = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.clip(np.round(c * 255), 0, 255).astype(np.uint8)


def pack(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.uint32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def unpack(packed: np.ndarray) -> np.ndarray:
    return np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=-1).astype(np.uint8)


def unique_colors(images: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Alle verschiedenen Farben von Bildern [..., H, W, 3] (uint8) als [K, 3], bei `mask` nur innerhalb der Maske."""
    if mask is not None:
        images = images[..., mask, :]
    return unpack(np.unique(pack(images)))


class Palette:
    def __init__(self, colors: np.ndarray):
        self.colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
        self._tree = cKDTree(srgb_to_lab(self.colors))

    def __len__(self) -> int:
        return len(self.colors)

    def nearest(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Abstand (CIELAB) und Palettenindex der nächsten Farbe je Pixel, gerechnet über die verschiedenen Farben."""
        flat = pack(image).ravel()
        values, inverse = np.unique(flat, return_inverse=True)
        dist, index = self._tree.query(srgb_to_lab(unpack(values)))
        return dist[inverse].reshape(image.shape[:-1]), index[inverse].reshape(image.shape[:-1])

    def snap(self, image: np.ndarray, mask: np.ndarray | None = None, fill: tuple[int, int, int] | None = None) -> np.ndarray:
        """Ersetzt jedes Pixel durch die nächste Palettenfarbe. Pixel außerhalb der Maske bekommen `fill`, ohne `fill`
        bleiben sie, wie sie sind."""
        snapped = self.colors[self.nearest(image)[1]]
        if mask is not None:
            snapped[..., ~mask, :] = image[..., ~mask, :] if fill is None else np.asarray(fill, dtype=np.uint8)
        return snapped

    def distance(self, image: np.ndarray, max_pixels: int | None = None, seed: int = 0, mask: np.ndarray | None = None) -> float:
        """Mittlerer Abstand der Pixel zur Palette, bei `mask` nur der Pixel innerhalb. Bei `max_pixels` zählt eine feste
        Zufallsauswahl dieser Pixel."""
        pixels = (image[..., mask, :] if mask is not None else image).reshape(-1, 3)
        if max_pixels is not None and len(pixels) > max_pixels:
            pixels = pixels[np.random.default_rng(seed).choice(len(pixels), max_pixels, replace=False)]
        return float(self.nearest(pixels)[0].mean())


def load_sprites(folder: str | Path) -> np.ndarray:
    """Alle PNGs eines Ordners als [N, H, W, 3] (uint8), nach Dateiname sortiert."""
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"Keine PNG-Dateien in {folder}")
    return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])


def reference_palettes(reference_dir: str | Path, classes: list[str], mask: np.ndarray | None = None) -> dict[str, Palette]:
    """Eine Palette je Klasse aus den Sprites in `reference_dir/<klasse>/`, bei `mask` nur aus Pixeln innerhalb der Form
    (die Hintergrundfarbe außerhalb der Wabe gehört nicht zur Palette)."""
    return {cls: Palette(unique_colors(load_sprites(Path(reference_dir) / cls), mask)) for cls in classes}
