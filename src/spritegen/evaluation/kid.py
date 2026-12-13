"""Abstände im Inception-Merkmalsraum: KID (Kernel Inception Distance, Bińkowski et al., 2018) als erwartungstreuer
MMD²-Schätzer mit Polynomkernel, gemittelt über Teilstichproben, mit Bootstrap-Intervall; Fréchet-Abstand (FD, wie FID)
bei fester Bildzahl; Diversität als mittlerer Abstand innerhalb einer Menge.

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


def _resample_counts(rng: np.random.Generator, n: int, groups: np.ndarray | None, draws: int) -> np.ndarray:
    """Wie oft jedes Bild in jeder Bootstrap-Ziehung vorkommt [draws, n]. Mit `groups` wird je Gruppe (Klasse) für sich
    gezogen, die Klassenanteile bleiben also fest."""
    counts = np.zeros((draws, n))
    blocks = [np.arange(n)] if groups is None else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rows = np.arange(draws)[:, None]
    for members in blocks:
        picks = members[rng.integers(0, len(members), (draws, len(members)))]
        np.add.at(counts, (np.broadcast_to(rows, picks.shape), picks), 1)
    return counts


def _within_term(k: np.ndarray, groups: np.ndarray | None) -> Callable[[np.ndarray], np.ndarray]:
    """Mittlerer Kern innerhalb einer Menge je Bootstrap-Ziehung (Zeilen von `counts`), ohne Paare aus zweimal demselben Bild.

    Ohne Klassen ist das der erwartungstreue Schätzer (alle Zähler 1 ergeben genau ihn). Mit Klassen ist die Menge
    geschichtet (feste Zahl je Klasse), dann wird jeder Klassenblock für sich gemittelt und mit dem Produkt der
    Klassenanteile p_a·p_b gewichtet: erwartungstreu für die Mischung, die auch der KID über zufällige Teilstichproben
    schätzt. Ein Gewicht nach Paarzahlen (n_a·(n_a − 1) für Paare in einer Klasse) hinge von der Mengengröße ab und
    verzerrte den Vergleich echter und erzeugter Mengen verschiedener Größe. Weil der KID eine kleine Differenz großer
    Kernsummen ist, verschiebt schon das das Intervall deutlich.
    """
    diagonal = np.diag(k)
    if groups is None:
        def plain(counts: np.ndarray) -> np.ndarray:
            total = np.einsum("dn,dn->d", counts @ k, counts) - (counts ** 2) @ diagonal
            return total / (counts.sum(1) ** 2 - (counts ** 2).sum(1))
        return plain
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    sizes = np.array([len(m) for m in members], dtype=float)
    share = sizes / sizes.sum()
    blocks = [[k[np.ix_(a, b)] for b in members] for a in members]

    def grouped(counts: np.ndarray) -> np.ndarray:
        total = np.zeros(len(counts))
        for i, a in enumerate(members):
            ca = counts[:, a]
            for j, b in enumerate(members):
                block = np.einsum("dn,dn->d", ca @ blocks[i][j], counts[:, b])
                if i == j:
                    mean = (block - (ca ** 2) @ diagonal[a]) / (sizes[i] ** 2 - (ca ** 2).sum(1))
                else:
                    mean = block / (sizes[i] * sizes[j])  # Zähler je Klasse summieren sich zu n_Klasse
                total += share[i] * share[j] * mean
        return total
    return grouped


def kid_interval(real: np.ndarray, generated: np.ndarray, draws: int = 1000, level: float = 0.95, seed: int = 0,
                 real_groups: np.ndarray | None = None, generated_groups: np.ndarray | None = None,
                 chunk: int = 100) -> tuple[float, float]:
    """Perzentil-Bootstrap-Intervall für den KID (Forschungsdesign: „Bootstrap-Intervalle“).

    Je Ziehung werden beide Mengen mit Zurücklegen neu gezogen (bei `*_groups` je Klasse für sich) und der MMD² über alle
    Paare berechnet. Paare aus zweimal demselben Bild zählen nicht, wie die Diagonale im erwartungstreuen Schätzer. Das
    Intervall beschreibt die Unsicherheit durch die endliche Zahl erzeugter und echter Bilder eines Laufs, nicht die
    Streuung zwischen Trainingsläufen (dafür sind die Seeds da).
    """
    k_rr, k_gg, k_rg = polynomial_kernel(real, real), polynomial_kernel(generated, generated), polynomial_kernel(real, generated)
    rng = np.random.default_rng(seed)
    within_rr, within_gg = _within_term(k_rr, real_groups), _within_term(k_gg, generated_groups)

    values = []
    with np.errstate(divide="ignore", invalid="ignore"):  # winzige Klassen: eine Ziehung kann keine gültigen Paare haben
        for start in range(0, draws, chunk):
            n = min(chunk, draws - start)
            cr = _resample_counts(rng, len(real), real_groups, n)
            cg = _resample_counts(rng, len(generated), generated_groups, n)
            across = np.einsum("dn,dn->d", cr @ k_rg, cg) / (cr.sum(1) * cg.sum(1))
            values.append(within_rr(cr) + within_gg(cg) - 2 * across)
    values = np.concatenate(values)
    values = values[np.isfinite(values)]
    if len(values) < draws / 2:  # zu wenige Bilder je Klasse für ein Intervall
        return float("nan"), float("nan")
    low, high = np.percentile(values, [50 * (1 - level), 50 * (1 + level)])
    return float(low), float(high)


def mean_pairwise_distance(features: np.ndarray, max_items: int = 1000, seed: int = 0) -> float:
    """Mittlerer euklidischer Abstand aller Paare (bei mehr als `max_items` Bildern auf einer Zufallsauswahl)."""
    if len(features) > max_items:
        features = features[np.random.default_rng(seed).choice(len(features), max_items, replace=False)]
    squared = (features ** 2).sum(1)
    d2 = np.maximum(squared[:, None] + squared[None, :] - 2 * features @ features.T, 0.0)
    upper = np.triu_indices(len(features), k=1)
    return float(np.sqrt(d2[upper]).mean())


def diversity(generated: np.ndarray, real: np.ndarray, max_items: int = 1000, seed: int = 0) -> float:
    """Intra-Klassen-Abstand im Merkmalsraum, relativ zu echten Sprites derselben Klasse: 1 heißt so vielfältig wie die
    echten, deutlich darunter deutet auf Mode Collapse (Forschungsdesign: Diversität, primäre Metrik)."""
    base = mean_pairwise_distance(real, max_items, seed)
    return mean_pairwise_distance(generated, max_items, seed) / base if base > 0 else float("nan")


def frechet_distance(real: np.ndarray, generated: np.ndarray) -> float:
    """Fréchet-Abstand zweier Merkmalsmengen (wie FID, hier auf denselben Inception-Merkmalen wie der KID):
    ‖μ₁ − μ₂‖² + tr(Σ₁ + Σ₂ − 2(Σ₁Σ₂)^½).

    Mit weniger Bildern als Merkmalen (500 gegen 2048) sind die Kovarianzen niedrigrangig. Statt der Matrixwurzel im
    Merkmalsraum (2048×2048, langsam und numerisch heikel) wird tr((Σ₁Σ₂)^½) exakt als Summe der Singulärwerte von BᵀA
    berechnet, mit Σ₁ = AAᵀ und Σ₂ = BBᵀ aus den zentrierten Merkmalen.
    """
    a = (real - real.mean(0)) / np.sqrt(len(real) - 1)
    b = (generated - generated.mean(0)) / np.sqrt(len(generated) - 1)
    root_trace = np.linalg.svd(b @ a.T, compute_uv=False).sum()
    return float(((real.mean(0) - generated.mean(0)) ** 2).sum() + (a ** 2).sum() + (b ** 2).sum() - 2 * root_trace)


def _subsample(rng: np.random.Generator, n: int, size: int, groups: np.ndarray | None) -> np.ndarray:
    """Zufällige Auswahl ohne Zurücklegen, bei `groups` je Klasse im selben Anteil wie in der ganzen Menge."""
    if groups is None:
        return rng.choice(n, size, replace=False)
    picked = []
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        picked.append(rng.choice(members, max(2, round(size * len(members) / n)), replace=False))
    return np.concatenate(picked)


FD_SIZE = 200  # Bilder je Klasse, bei denen die FD gemessen wird (so viele hat das Validierungsset je Klasse)


def fd_at(real: np.ndarray, generated: np.ndarray, size: int = FD_SIZE, repeats: int = 5, seed: int = 0,
          groups: np.ndarray | None = None) -> float:
    """FD bei fester Zahl erzeugter Bilder: Mittel über `repeats` Ziehungen von `size` Bildern (bei `groups` je Klasse
    im selben Anteil), die Referenz bleibt vollständig. Hat die Menge nicht mehr Bilder, zählt sie ganz.

    Die FD hängt stark von der Bildzahl ab (LoRA-Haus: 67 bei 200, 57 bei 500 Bildern), und die Hochrechnung auf
    unendlich viele Bilder (Chong & Forsyth, 2020) beseitigt das bei 200 bis 500 Bildern und 2048 Merkmalen nicht
    zuverlässig (geprüft am 13.12.2026). Mit fester Bildzahl sind Tuning (200 je Klasse), Versuchsplan (500) und
    Rauschboden (200 Validierungsbilder) direkt vergleichbar.
    """
    if len(generated) <= size:
        return frechet_distance(real, generated)
    rng = np.random.default_rng(seed)
    return float(np.mean([frechet_distance(real, generated[_subsample(rng, len(generated), size, groups)])
                          for _ in range(repeats)]))
