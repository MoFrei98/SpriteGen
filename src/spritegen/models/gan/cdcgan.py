"""cDCGAN: Generator mit Label-Embedding und Discriminator mit Spectral Norm und Projektion (Miyato und Koyama, 2018).

Die Bildgröße ist eine Zweierpotenz ab 8. Der Generator beginnt bei 4×4 und verdoppelt je Stufe, der Discriminator
halbiert entsprechend.
"""

import math
from pathlib import Path

import torch
import torch.nn as nn

spectral_norm = nn.utils.spectral_norm


def num_stages(image_size: int) -> int:
    stages = math.log2(image_size / 4)
    if image_size < 8 or stages != int(stages):
        raise ValueError(f"image_size muss eine Zweierpotenz ab 8 sein, nicht {image_size}")
    return int(stages)


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class Generator(nn.Module):
    def __init__(self, num_classes: int, image_size: int = 64, z_dim: int = 128, base_channels: int = 128):
        super().__init__()
        self.z_dim = z_dim
        stages = num_stages(image_size)
        channels = base_channels * 2 ** (stages - 1)
        self.start_channels = channels
        self.embed = nn.Embedding(num_classes, z_dim)
        self.project = nn.Linear(2 * z_dim, channels * 4 * 4)
        layers = []
        for _ in range(stages):
            layers += [nn.ConvTranspose2d(channels, channels // 2, 4, 2, 1, bias=False), nn.BatchNorm2d(channels // 2), nn.ReLU(True)]
            channels //= 2
        layers += [nn.Conv2d(channels, 3, 3, 1, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.project(torch.cat([z, self.embed(labels)], dim=1)).view(-1, self.start_channels, 4, 4)
        return self.net(h)


class Discriminator(nn.Module):
    def __init__(self, num_classes: int, image_size: int = 64, base_channels: int = 128):
        super().__init__()
        layers, cin, cout = [], 3, base_channels
        for _ in range(num_stages(image_size)):
            layers += [spectral_norm(nn.Conv2d(cin, cout, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
            cin, cout = cout, cout * 2
        self.net = nn.Sequential(*layers)
        self.linear = spectral_norm(nn.Linear(cin, 1))
        self.embed = spectral_norm(nn.Embedding(num_classes, cin))
        self.apply(init_weights)

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        h = self.net(x).sum(dim=(2, 3))
        return self.linear(h) + (self.embed(labels) * h).sum(dim=1, keepdim=True)


def load_generator(snapshot_path: str | Path, device: str | torch.device = "cpu") -> tuple[Generator, dict]:
    """Baut den (EMA-)Generator aus einem Snapshot (`snapshots/step_*.pt`) für Erzeugung und Auswertung."""
    snapshot = torch.load(snapshot_path, map_location=device, weights_only=True)
    model = snapshot["model"]
    generator = Generator(len(snapshot["classes"]), model["image_size"], model["z_dim"], model["base_channels"]).to(device)
    generator.load_state_dict(snapshot["generator"])
    return generator.eval(), snapshot
