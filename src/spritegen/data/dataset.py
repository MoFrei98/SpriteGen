from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def collect_samples(
    root: str | Path, classes: list[str], file_list: list[str] | None = None
) -> list[tuple[Path, int]]:
    """Bilder aus `root/<klasse>/` mit Klassenindex. `file_list` (relative Pfade) schränkt auf eine Teilmenge ein."""
    root = Path(root)
    allowed = None if file_list is None else {p.replace("\\", "/") for p in file_list}
    samples = []
    for label, name in enumerate(classes):
        for path in sorted((root / name).glob("*")):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if allowed is not None and path.relative_to(root).as_posix() not in allowed:
                continue
            samples.append((path, label))
    return samples


def image_to_tensor(image: Image.Image, image_size: int, background: tuple[int, int, int]) -> torch.Tensor:
    """RGBA-Bild auf `background` legen, per Nearest auf `image_size` bringen, Werte in [-1, 1]."""
    image = image.convert("RGBA")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.NEAREST)
    canvas = Image.new("RGBA", image.size, (*background, 255))
    canvas.alpha_composite(image)
    array = np.asarray(canvas.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1) / 127.5 - 1.0


class TileSpriteDataset(Dataset):
    """Tiles aus `root/<klasse>/*.png` als (Tensor in [-1, 1], Klassenindex).

    Transparente Pixel liegen auf `background`. Tiles anderer Größe werden per
    Nearest-Neighbor auf `image_size` gebracht, damit das Pixelraster erhalten bleibt.
    """

    def __init__(
        self,
        root: str | Path,
        classes: list[str] | None = None,
        image_size: int = 64,
        background: tuple[int, int, int] = (255, 0, 255),
        file_list: list[str] | None = None,
    ):
        root = Path(root)
        if classes is None:
            classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.classes = list(classes)
        self.image_size = image_size
        self.background = tuple(background)
        self.samples = collect_samples(root, self.classes, file_list)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        return image_to_tensor(Image.open(path), self.image_size, self.background), label
