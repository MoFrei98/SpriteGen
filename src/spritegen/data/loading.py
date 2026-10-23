"""Lädt einen Trainingsdatensatz komplett in den Speicher (er ist klein), mit der Augmentation aus dem Design."""

from pathlib import Path

import torch
from PIL import Image

from spritegen.data.augment import unique_variants
from spritegen.data.dataset import collect_samples, image_to_tensor
from spritegen.data.hexify import outside_pixels


def load_arrays(
    root: str | Path,
    classes: list[str],
    image_size: int = 64,
    background: tuple[int, int, int] = (255, 0, 255),
    augment_classes: tuple[str, ...] | list[str] = (),
    file_list: list[str] | None = None,
    shape: str = "square",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gibt (Bilder [N, 3, H, W] in [-1, 1], Klassenindizes [N]) zurück.

    Für Klassen aus `augment_classes` kommen alle verschiedenen Spiegelungen und Drehungen dazu, die die Form erhalten
    (identisch für beide Modelle, siehe Forschungsdesign): beim Quadrat alle 90°-Drehungen, bei der Wabe (`shape="hex"`,
    Ausgabe von `hexify`) nur die Spiegelungen und die 180°-Drehung. Alle anderen Klassen bleiben unverändert.
    """
    images, labels = [], []
    for path, label in collect_samples(root, classes, file_list):
        image = Image.open(path).convert("RGBA")
        if shape == "hex" and (outside := outside_pixels(image)):
            raise ValueError(f"{path} hat {outside} sichtbare Pixel außerhalb der Wabe: zuerst `hexify` ausführen "
                             f"und root auf dessen Ausgabe stellen, oder shape: square")
        variants = unique_variants(image, shape) if classes[label] in augment_classes else [image]
        for variant in variants:
            images.append(image_to_tensor(variant, image_size, tuple(background)))
            labels.append(label)
    if not images:
        raise ValueError(f"Keine Trainingsbilder in {root} für die Klassen {classes}")
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)
