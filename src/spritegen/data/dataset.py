from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


class TileSpriteDataset(Dataset):
    """Tiles aus `root/<klasse>/*.png` als (Tensor in [-1, 1], Klassenindex).

    Transparente Pixel liegen auf `background`. Tiles anderer Größe werden per
    Nearest-Neighbor auf `image_size` gebracht, damit das Pixelraster erhalten bleibt.
    """

    def __init__(
        self,
        root: str | Path,
        classes: list[str] | None = None,
        image_size: int = 32,
        background: tuple[int, int, int] = (255, 0, 255),
    ):
        root = Path(root)
        if classes is None:
            classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.classes = list(classes)
        self.image_size = image_size
        self.background = tuple(background)
        self.samples = [
            (path, label)
            for label, name in enumerate(self.classes)
            for path in sorted((root / name).glob("*"))
            if path.suffix.lower() in IMAGE_SUFFIXES
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGBA")
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.NEAREST)
        canvas = Image.new("RGBA", image.size, (*self.background, 255))
        canvas.alpha_composite(image)
        array = np.asarray(canvas.convert("RGB"), dtype=np.float32)
        return torch.from_numpy(array).permute(2, 0, 1) / 127.5 - 1.0, label
