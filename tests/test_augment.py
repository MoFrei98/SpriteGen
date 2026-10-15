from PIL import Image

from spritegen.data.augment import augment_class, dihedral_variants, unique_variants


def asymmetric_tile():
    image = Image.new("RGBA", (4, 4), (0, 0, 0, 255))
    image.putpixel((0, 0), (255, 0, 0, 255))
    image.putpixel((1, 0), (0, 255, 0, 255))
    return image


def test_dihedral_variants_start_with_original_and_keep_pixels():
    tile = asymmetric_tile()
    variants = dihedral_variants(tile)

    assert len(variants) == 8
    assert variants[0].tobytes() == tile.tobytes()
    assert all(sorted(v.getcolors()) == sorted(tile.getcolors()) for v in variants)


def test_unique_variants_drop_duplicates_of_symmetric_tiles():
    assert len(unique_variants(asymmetric_tile())) == 8
    assert len(unique_variants(Image.new("RGBA", (4, 4), (10, 20, 30, 255)))) == 1


def test_augment_class_only_adds_variants_when_requested(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    asymmetric_tile().save(src / "t.png")

    assert augment_class(src, tmp_path / "plain", augment=False) == 1
    assert augment_class(src, tmp_path / "aug", augment=True) == 8
    assert len(list((tmp_path / "aug").glob("*.png"))) == 8
