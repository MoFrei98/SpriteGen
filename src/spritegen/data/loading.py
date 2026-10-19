"""Lädt einen Trainingsdatensatz komplett in den Speicher (er ist klein), mit der Augmentation aus dem Design."""

from pathlib import Path

import torch
from PIL import Image

from spritegen.data.augment import unique_variants
from spritegen.data.dataset import collect_samples, image_to_tensor


def load_arrays(
    root: str | Path,
    classes: list[str],
    image_size: int = 64,
    background: tuple[int, int, int] = (255, 0, 255),
    augment_classes: tuple[str, ...] | list[str] = (),
    file_list: list[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gibt (Bilder [N, 3, H, W] in [-1, 1], Klassenindizes [N]) zurück.

    Für Klassen aus `augment_classes` kommen alle verschiedenen Spiegelungen und 90°-Drehungen dazu
    (identisch für beide Modelle, siehe Forschungsdesign). Alle anderen bleiben unverändert.
    """
    images, labels = [], []
    for path, label in collect_samples(root, classes, file_list):
        image = Image.open(path).convert("RGBA")
        variants = unique_variants(image) if classes[label] in augment_classes else [image]
        for variant in variants:
            images.append(image_to_tensor(variant, image_size, tuple(background)))
            labels.append(label)
    if not images:
        raise ValueError(f"Keine Trainingsbilder in {root} für die Klassen {classes}")
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)
