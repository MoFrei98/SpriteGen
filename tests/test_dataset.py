import torch
from PIL import Image

from spritegen.data.dataset import TileSpriteDataset


def make_tile(path, size, color=(200, 100, 50, 255), transparent_pixel=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGBA", (size, size), color)
    if transparent_pixel:
        image.putpixel(transparent_pixel, (0, 0, 0, 0))
    image.save(path)


def test_dataset_returns_labels_in_class_order_and_value_range(tmp_path):
    make_tile(tmp_path / "wiese" / "a.png", 4)
    make_tile(tmp_path / "wald" / "b.png", 4)
    make_tile(tmp_path / "wald" / "c.png", 4)
    dataset = TileSpriteDataset(tmp_path, classes=["wiese", "wald", "wasser"], image_size=4)

    assert len(dataset) == 3
    image, _ = dataset[0]
    assert image.shape == (3, 4, 4) and image.dtype == torch.float32
    assert image.min() >= -1 and image.max() <= 1
    assert [dataset[i][1] for i in range(3)] == [0, 1, 1]


def test_dataset_puts_transparency_on_background(tmp_path):
    make_tile(tmp_path / "wiese" / "a.png", 4, transparent_pixel=(0, 0))
    dataset = TileSpriteDataset(tmp_path, classes=["wiese"], image_size=4, background=(255, 0, 255))

    image, _ = dataset[0]
    assert torch.allclose(image[:, 0, 0], torch.tensor([1.0, -1.0, 1.0]))
    assert torch.allclose(image[:, 1, 1], torch.tensor([200 / 127.5 - 1, 100 / 127.5 - 1, 50 / 127.5 - 1]))


def test_dataset_upscales_with_nearest_so_no_new_colors_appear(tmp_path):
    path = tmp_path / "wiese" / "a.png"
    make_tile(path, 2, color=(0, 0, 0, 255))
    tile = Image.open(path)
    tile.putpixel((1, 0), (255, 255, 255, 255))
    tile.save(path)

    image, _ = TileSpriteDataset(tmp_path, classes=["wiese"], image_size=4)[0]
    assert set(image.unique().tolist()) == {-1.0, 1.0}
