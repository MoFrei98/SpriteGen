"""Gemeinsame Bausteine der Trainer (cDCGAN und LoRA)."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image


def read_file_list(path: str | None) -> list[str] | None:
    """Zeilenweise relative Pfade (Datenstufe), None heißt: alle Dateien."""
    if not path:
        return None
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class BatchSampler:
    """Welche Bilder in Schritt `step` gezogen werden. Das Ergebnis hängt nur von (Seed, Schritt) ab, nicht von einem
    laufenden Zustand, deshalb setzt ein fortgesetzter Lauf mit genau denselben Batches fort."""

    def __init__(self, labels: torch.Tensor, batch_size: int, seed: int, balanced: bool, num_classes: int):
        self.labels, self.batch_size, self.seed, self.balanced = labels, batch_size, seed, balanced
        self.counts = torch.bincount(labels, minlength=num_classes)
        self.present = torch.nonzero(self.counts).flatten()
        self._order = torch.argsort(labels)
        self._offsets = torch.cumsum(self.counts, 0) - self.counts

    def indices(self, step: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + step)
        if self.balanced:  # jede Klasse gleich oft, wie bei der zufälligen Ziehung im Spiel
            cls = self.present[torch.randint(len(self.present), (self.batch_size,), generator=gen)]
            within = (torch.rand(self.batch_size, generator=gen) * self.counts[cls]).long()
            return self._order[self._offsets[cls] + within]
        return torch.randint(len(self.labels), (self.batch_size,), generator=gen)


def save_sheet(tiles: np.ndarray, rows: int, cols: int, path: Path, scale: int = 3, gap: int = 2) -> None:
    """Kachelbogen aus Sprites [n, H, W, 3] (uint8), zeilenweise, mit Nearest vergrößert."""
    size = tiles.shape[1]
    sheet = np.full((rows * (size + gap) + gap, cols * (size + gap) + gap, 3), 252, dtype=np.uint8)
    for i, tile in enumerate(tiles[: rows * cols]):
        r, c = divmod(i, cols)
        y, x = gap + r * (size + gap), gap + c * (size + gap)
        sheet[y:y + size, x:x + size] = tile
    image = Image.fromarray(sheet)
    image.resize((image.width * scale, image.height * scale), Image.NEAREST).save(path)
