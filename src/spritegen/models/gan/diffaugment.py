"""Differenzierbare Augmentation für den Discriminator (DiffAugment, Zhao et al., 2020).

Sie wirkt nur auf die Eingaben des Discriminators, echte wie erzeugte, und bleibt dabei differenzierbar,
damit der Generator durch sie hindurch lernt. Die Operationen folgen der Veröffentlichung der Autoren.
Farboperationen können die Palette beeinflussen, deshalb ist die Standardrichtlinie nur Verschiebung
und Cutout, und `prob` begrenzt die Stärke.
"""

import torch
import torch.nn.functional as F


def rand_brightness(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5)


def rand_saturation(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    return (x - mean) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) * 2) + mean


def rand_contrast(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - mean) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) + 0.5) + mean


def rand_translation(x: torch.Tensor, ratio: float = 0.125) -> torch.Tensor:
    shift_x, shift_y = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    tx = torch.randint(-shift_x, shift_x + 1, size=[x.size(0), 1, 1], device=x.device)
    ty = torch.randint(-shift_y, shift_y + 1, size=[x.size(0), 1, 1], device=x.device)
    batch, gx, gy = torch.meshgrid(
        torch.arange(x.size(0), device=x.device),
        torch.arange(x.size(2), device=x.device),
        torch.arange(x.size(3), device=x.device),
        indexing="ij",
    )
    gx = torch.clamp(gx + tx + 1, 0, x.size(2) + 1)
    gy = torch.clamp(gy + ty + 1, 0, x.size(3) + 1)
    padded = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return padded.permute(0, 2, 3, 1).contiguous()[batch, gx, gy].permute(0, 3, 1, 2)


def rand_cutout(x: torch.Tensor, ratio: float = 0.5) -> torch.Tensor:
    size = int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5)
    ox = torch.randint(0, x.size(2) + (1 - size[0] % 2), size=[x.size(0), 1, 1], device=x.device)
    oy = torch.randint(0, x.size(3) + (1 - size[1] % 2), size=[x.size(0), 1, 1], device=x.device)
    batch, gx, gy = torch.meshgrid(
        torch.arange(x.size(0), device=x.device),
        torch.arange(size[0], device=x.device),
        torch.arange(size[1], device=x.device),
        indexing="ij",
    )
    gx = torch.clamp(gx + ox - size[0] // 2, min=0, max=x.size(2) - 1)
    gy = torch.clamp(gy + oy - size[1] // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[batch, gx, gy] = 0
    return x * mask.unsqueeze(1)


OPERATIONS = {
    "brightness": rand_brightness,
    "saturation": rand_saturation,
    "contrast": rand_contrast,
    "translation": rand_translation,
    "cutout": rand_cutout,
}


def diff_augment(x: torch.Tensor, policy: tuple[str, ...] | list[str] = ("translation", "cutout"), prob: float = 1.0) -> torch.Tensor:
    """Wendet die Operationen der Richtlinie an. `prob` ist der Anteil der Bilder, die augmentiert werden."""
    if not policy or prob <= 0:
        return x
    unknown = [name for name in policy if name not in OPERATIONS]
    if unknown:
        raise ValueError(f"Unbekannte DiffAugment-Operationen {unknown}, erlaubt: {sorted(OPERATIONS)}")
    out = x
    for name in policy:
        out = OPERATIONS[name](out)
    if prob >= 1:
        return out
    keep = torch.rand(x.size(0), 1, 1, 1, device=x.device) < prob
    return torch.where(keep, out, x)
