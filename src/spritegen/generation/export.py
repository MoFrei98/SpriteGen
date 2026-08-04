from pathlib import Path

import torch
from torchvision.utils import save_image


def save_samples(batch: torch.Tensor, out_dir: str | Path, prefix: str = "sample") -> None:
    """Speichert einen Batch generierter Tiles (Werte in [-1, 1]) als PNGs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(batch):
        save_image(image, out_dir / f"{prefix}_{i:04d}.png", normalize=True, value_range=(-1, 1))
