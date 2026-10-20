"""KID (Kernel Inception Distance, Bińkowski et al., 2018): erwartungstreuer MMD²-Schätzer mit Polynomkernel auf
Inception-V3-Features, gemittelt über Teilstichproben.

Real- und Generiert-Bilder werden identisch pixelgenau (Nearest) um den Faktor 4 vergrößert, 64 px werden 256 px.
Den Rest auf die 299 px des Netzes erledigt der Extraktor von torch-fidelity bilinear. Absolute Werte gelten deshalb
nur zwischen den eigenen Modellen, nicht gegenüber der Literatur (Pixel-Art liegt außerhalb der Trainingsdomäne von Inception).
"""

from pathlib import Path
from typing import Callable

import numpy as np
import torch

INCEPTION_FILE = "weights-inception-2015-12-05-6726825d.pth"  # steht auch in configs/models.yaml
UPSCALE = 4

Extractor = Callable[[torch.Tensor], torch.Tensor]


class InceptionNotAvailable(RuntimeError):
    """Die Inception-Gewichte liegen nicht im Cache."""


def inception_weights_path() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / INCEPTION_FILE


def load_inception(device: torch.device) -> Extractor:
    """Inception-V3-Extraktor (2048 Merkmale je Bild) aus den heruntergeladenen Gewichten."""
    path = inception_weights_path()
    if not path.is_file():
        raise InceptionNotAvailable(f"Die Inception-Gewichte fehlen ({path}). Zuerst `download-models --models inception` ausführen.")
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    model = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"], feature_extractor_weights_path=str(path)).to(device).eval()
    return lambda batch: model(batch)[0]


@torch.no_grad()
def extract_features(images: np.ndarray, extractor: Extractor, device: torch.device, batch_size: int = 100,
                     upscale: int = UPSCALE) -> np.ndarray:
    """Merkmale von Bildern [N, H, W, 3] (uint8) als [N, D] (float64)."""
    out = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(images[start:start + batch_size])).permute(0, 3, 1, 2)
        batch = batch.repeat_interleave(upscale, dim=2).repeat_interleave(upscale, dim=3)
        out.append(extractor(batch.to(device)).double().cpu().numpy())
    return np.concatenate(out)


def polynomial_kernel(x: np.ndarray, y: np.ndarray, degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    return (x @ y.T / x.shape[1] + coef0) ** degree


def mmd2_unbiased(x: np.ndarray, y: np.ndarray) -> float:
    """Erwartungstreuer MMD² zweier gleich großer Stichproben (kann bei fast gleichen Verteilungen leicht negativ sein)."""
    m = len(x)
    k_xx, k_yy, k_xy = polynomial_kernel(x, x), polynomial_kernel(y, y), polynomial_kernel(x, y)
    off_diagonal = lambda k: (k.sum() - np.trace(k)) / (m * (m - 1))
    return float(off_diagonal(k_xx) + off_diagonal(k_yy) - 2 * k_xy.mean())


def kid(real: np.ndarray, generated: np.ndarray, subsets: int = 100, subset_size: int = 250, seed: int = 0) -> tuple[float, float]:
    """Mittelwert und Standardabweichung des MMD² über `subsets` Teilstichproben, jede höchstens so groß wie die kleinere Menge."""
    size = min(subset_size, len(real), len(generated))
    if size < 2:
        raise ValueError("Für KID braucht jede Menge mindestens zwei Bilder")
    rng = np.random.default_rng(seed)
    values = [mmd2_unbiased(real[rng.choice(len(real), size, replace=False)],
                            generated[rng.choice(len(generated), size, replace=False)]) for _ in range(subsets)]
    return float(np.mean(values)), float(np.std(values))
