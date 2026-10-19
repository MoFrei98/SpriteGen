import numpy as np
import pytest

from spritegen.generation.snap import grid_snap


def test_grid_snap_takes_the_median_of_each_block():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:8, :8] = (200, 100, 50)
    image[0, 0] = (0, 0, 0)  # einzelner Ausreißer im Block
    image[8:, 8:] = (10, 20, 30)
    image[8:, 8:11] = (255, 255, 255)  # weniger als die Hälfte des Blocks

    snapped = grid_snap(image, cell=8)

    assert snapped.shape == (2, 2, 3) and snapped.dtype == np.uint8
    assert snapped[0, 0].tolist() == [200, 100, 50]
    assert snapped[1, 1].tolist() == [10, 20, 30]
    assert snapped[0, 1].tolist() == [0, 0, 0]


def test_grid_snap_is_the_inverse_of_nearest_upscaling():
    rng = np.random.default_rng(0)
    sprite = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    big = sprite.repeat(8, axis=0).repeat(8, axis=1)
    assert np.array_equal(grid_snap(big, 8), sprite)


def test_grid_snap_rejects_sizes_that_do_not_fit():
    with pytest.raises(ValueError, match="nicht durch 8 teilbar"):
        grid_snap(np.zeros((12, 16, 3), dtype=np.uint8), 8)
