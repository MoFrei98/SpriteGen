import numpy as np
import pytest
import torch
import yaml
from pathlib import Path

from spritegen.evaluation import kid
from spritegen.evaluation.metrics import copy_rate, d4_variants, digest, duplicate_rate, expand_d4, seam_distance, seam_score


def fake_extractor(batch: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.adaptive_avg_pool2d(batch.float() / 255, 4).flatten(1)


def test_mmd_matches_the_textbook_formula_on_a_small_example():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    k = lambda a, b: (a @ b / 3 + 1) ** 3
    m = 4
    xx = sum(k(x[i], x[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    yy = sum(k(y[i], y[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    xy = sum(k(x[i], y[j]) for i in range(m) for j in range(m)) / (m * m)
    assert kid.mmd2_unbiased(x, y) == pytest.approx(xx + yy - 2 * xy)


def test_kid_is_near_zero_for_the_same_distribution_and_clearly_positive_for_different_ones():
    rng = np.random.default_rng(1)
    real = rng.normal(0, 1, (400, 16))
    same = rng.normal(0, 1, (400, 16))
    shifted = rng.normal(0.8, 1, (400, 16))
    near, spread = kid.kid(real, same, subsets=40, subset_size=100)
    far, _ = kid.kid(real, shifted, subsets=40, subset_size=100)
    assert abs(near) < 0.01 and spread > 0
    assert far > 10 * abs(near) and far > 0.05


def test_kid_is_reproducible_caps_the_subset_size_and_rejects_tiny_sets():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(30, 8)), rng.normal(size=(20, 8))
    assert kid.kid(a, b, subsets=10, subset_size=1000, seed=3) == kid.kid(a, b, subsets=10, subset_size=20, seed=3)
    assert kid.kid(a, b, subsets=10, seed=3) != kid.kid(a, b, subsets=10, seed=4)
    with pytest.raises(ValueError):
        kid.kid(a[:1], b, subsets=2)


def test_features_come_from_pixel_exact_upscaled_batches():
    images = np.arange(5 * 2 * 2 * 3, dtype=np.uint8).reshape(5, 2, 2, 3)
    seen = []

    def spy(batch):
        seen.append(batch)
        return batch.float().mean(dim=(1, 2, 3))[:, None]

    features = kid.extract_features(images, spy, torch.device("cpu"), batch_size=2, upscale=4)
    assert features.shape == (5, 1) and [len(b) for b in seen] == [2, 2, 1]
    assert seen[0].shape == (2, 3, 8, 8) and seen[0].dtype == torch.uint8
    corner = torch.from_numpy(images[0, 0, 0]).reshape(3, 1, 1).expand(3, 4, 4)
    assert torch.equal(seen[0][0, :, :4, :4], corner)  # ein Pixel wird zu einem 4×4-Block mit derselben Farbe
    assert torch.equal(seen[0][0, :, :4, 4:], torch.from_numpy(images[0, 0, 1]).reshape(3, 1, 1).expand(3, 4, 4))


def test_missing_inception_weights_name_the_download_command(monkeypatch, tmp_path):
    monkeypatch.setattr(kid, "inception_weights_path", lambda: tmp_path / "gibt-es-nicht.pth")
    with pytest.raises(kid.InceptionNotAvailable, match="download-models --models inception"):
        kid.load_inception(torch.device("cpu"))


def test_inception_file_name_matches_the_download_entry():
    models = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))["models"]
    assert models["inception"]["url"].endswith("/" + kid.INCEPTION_FILE)
    assert kid.INCEPTION_FILE.endswith(models["inception"]["hash_prefix"] + ".pth")


def test_d4_expansion_counts_distinct_orientations():
    asymmetric = np.arange(16, dtype=np.uint8).reshape(4, 4, 1).repeat(3, axis=2)
    assert len(d4_variants(asymmetric)) == 8 and len(expand_d4(asymmetric[None])) == 8
    assert len(expand_d4(np.zeros((1, 4, 4, 3), dtype=np.uint8))) == 1
    twice = expand_d4(np.stack([asymmetric, asymmetric]))
    assert len(twice) == 8  # gleiche Bilder zählen nicht doppelt


def test_duplicate_and_copy_rate():
    a, b, c = (np.full((4, 4, 3), v, dtype=np.uint8) for v in (1, 2, 3))
    assert duplicate_rate(np.stack([a, a, b])) == pytest.approx(1 / 3)
    assert duplicate_rate(np.stack([a, b, c])) == 0
    assert copy_rate(np.stack([a, b, c, c]), {digest(a), digest(c)}) == 0.75
    assert copy_rate(np.stack([a]), set()) == 0


def test_seam_distance_is_zero_for_matching_edges_and_the_score_is_relative_to_real():
    white = np.full((6, 8, 8, 3), 255, dtype=np.uint8)
    black = np.zeros((6, 8, 8, 3), dtype=np.uint8)
    mixed = np.concatenate([white, black])
    assert seam_distance(white) == pytest.approx(0, abs=1e-6)
    assert seam_distance(mixed, pairs=400) > 30  # weiß neben schwarz
    reference = np.concatenate([white, black])
    assert seam_score(reference, reference) == pytest.approx(1.0)
    rough = np.random.default_rng(0).integers(0, 256, (20, 8, 8, 3), dtype=np.uint8)
    smooth = np.full((20, 8, 8, 3), 120, dtype=np.uint8)
    assert seam_score(rough, smooth) == float("inf")  # echte Sprites ohne Nähte: Verhältnis nicht definiert
    assert seam_score(smooth, rough) < 0.05  # glatter als die rauen Referenzen
