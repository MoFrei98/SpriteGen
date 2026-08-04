from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


class TileSpriteDataset(Dataset):
    def __init__(self, image_dir: str | Path, image_size: int = 128):
        self.paths = sorted(
            p for p in Path(image_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
        )
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image)
