import io
import json
import math

import numpy as np
import pytest
from PIL import Image

from spritegen.data.hexify import apply_hex, hex_mask
from spritegen.generation import cards

MAGENTA = (255, 0, 255)
CARD_TYPES = {"natur": ["wiese", "wald"], "feld": ["feld"], "haus": []}


def sprite(size=16, seed=0, background=MAGENTA):
    """Wie ein Sprite aus `generate` (snap/): RGB, Farben aus einer kleinen Palette, außerhalb der Wabe Magenta."""
    rng = np.random.default_rng(seed)
    palette = np.array([[40, 120, 30], [60, 150, 40], [90, 70, 20], [20, 90, 25]], dtype=np.uint8)
    image = palette[rng.integers(0, len(palette), (size, size))]
    image[~hex_mask(size, size)] = background
    return image


def colors(image) -> set:
    return {tuple(c) for c in np.asarray(image).reshape(-1, 3)}


def test_card_has_no_background_left_and_keeps_every_visible_pixel():
    image = sprite(64)
    card = cards.to_card(image, 512)
    assert card.mode == "RGB" and card.size == (512, 512)
    out = np.asarray(card)
    assert MAGENTA not in colors(out)  # Filter und Mipmaps können kein Magenta mehr hineinmischen
    mask = hex_mask(64, 64)
    assert colors(out) <= colors(image[mask])
    blocks = out[::8, ::8]  # Nearest-Vergrößerung: jedes 8×8-Feld ist ein Sprite-Pixel
    assert np.array_equal(out, blocks.repeat(8, 0).repeat(8, 1))
    assert np.array_equal(blocks[mask], image[mask])


def test_outside_pixels_take_the_colour_of_the_nearest_visible_pixel():
    image = sprite(16)
    out = np.asarray(cards.to_card(image, 16))
    mask = hex_mask(16, 16)
    inside = np.argwhere(mask)
    for y, x in np.argwhere(~mask):
        distances = ((inside - (y, x)) ** 2).sum(1)
        nearest = {tuple(image[tuple(p)]) for p in inside[distances == distances.min()]}
        assert tuple(out[y, x]) in nearest


def test_every_point_of_the_games_hexagon_shows_a_sprite_pixel():
    """Das Spiel schneidet die Wabe exakt aus (HexGeometry.Corners). Jeder Punkt darin muss ein echtes Pixel treffen."""
    size, scale = 64, 8
    mask = hex_mask(size, size)
    h = size * scale
    half_width = h * math.sqrt(3) / 4
    ys, xs = np.meshgrid(np.linspace(0, h, 801), np.linspace(0, h, 801), indexing="ij")
    px, py = np.abs(xs - h / 2), np.abs(ys - h / 2)
    inside = (px <= half_width) & (py <= h / 2 - px / math.sqrt(3))  # Spitze oben, wie im Spiel
    rows = np.clip((ys[inside] / scale).astype(int), 0, size - 1)
    cols = np.clip((xs[inside] / scale).astype(int), 0, size - 1)
    assert mask[rows, cols].all()


def test_transparent_outside_from_hexify_is_filled_too():
    square = Image.fromarray(sprite(16, background=(10, 10, 10)))
    rgba = apply_hex(square, MAGENTA)  # Alpha 0 außerhalb, wie data/hex
    out = cards.to_card(rgba, 16)
    assert out.mode == "RGB" and MAGENTA not in colors(out)


def test_scale_is_a_whole_number_and_large_images_stay_as_they_are():
    for size, expected in [(16, 512), (64, 512), (100, 500), (512, 512), (600, 600)]:
        assert cards.to_card(sprite(size), 512).size == (expected, expected)
    assert cards.to_card(sprite(64), 256).size == (256, 256)


def test_png_is_plain_8_bit_rgb():
    data = cards.card_png(sprite(16), 64)
    image = Image.open(io.BytesIO(data))
    assert image.format == "PNG" and image.mode == "RGB" and image.size == (64, 64)


def test_invisible_or_malformed_images_are_rejected():
    with pytest.raises(ValueError, match="keine sichtbaren Pixel"):
        cards.to_card(np.zeros((8, 8, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        cards.to_card(np.zeros((8, 8, 3), dtype=np.float32))


def make_source(root, per_class=3, size=16):
    for index, cls in enumerate(["wiese", "wald", "feld"]):
        (root / cls).mkdir(parents=True)
        for i in range(per_class):
            Image.fromarray(sprite(size, seed=10 * index + i)).save(root / cls / f"{cls}_{i + 1:04d}.png")
    return root


def make_game(root):
    """Kartenordner wie in DorfGen: je Kartenart Platzhalter samt .meta-Datei des Unity-Editors."""
    for card_type in CARD_TYPES:
        (root / card_type).mkdir(parents=True)
        for i in (1, 2):
            Image.new("RGB", (8, 8)).save(root / card_type / f"platzhalter_0{i}.png")
            (root / card_type / f"platzhalter_0{i}.png.meta").write_text("guid", encoding="utf-8")
    return root


def files(folder):
    return sorted(p.name for p in folder.iterdir())


def test_export_maps_classes_to_card_types_and_leaves_other_files_alone(tmp_path):
    source, game = make_source(tmp_path / "snap"), make_game(tmp_path / "Cards")
    counts = cards.export_cards(source, game, CARD_TYPES, "gan-001-s12", card_size=64)
    assert counts == {"natur": 6, "feld": 3}
    natur = files(game / "natur")
    assert "gan-001-s12_wiese_0001.png" in natur and "gan-001-s12_wald_0003.png" in natur
    assert "platzhalter_01.png" in natur  # nicht von uns, bleibt
    assert files(game / "haus") == ["platzhalter_01.png", "platzhalter_01.png.meta", "platzhalter_02.png",
                                    "platzhalter_02.png.meta"]
    assert not list(game.rglob("*~"))  # keine halb geschriebenen Dateien
    card = Image.open(game / "feld" / "gan-001-s12_feld_0002.png")
    assert card.size == (64, 64) and card.mode == "RGB" and MAGENTA not in colors(card)
    manifest = json.loads((game / cards.MANIFEST).read_text(encoding="utf-8"))
    assert manifest["label"] == "gan-001-s12" and len(manifest["files"]) == 9


def test_a_new_export_replaces_the_previous_one_with_its_meta_files(tmp_path):
    source, game = make_source(tmp_path / "snap"), make_game(tmp_path / "Cards")
    cards.export_cards(source, game, CARD_TYPES, "alt", card_size=16)
    (game / "natur" / "alt_wiese_0001.png.meta").write_text("guid", encoding="utf-8")  # legt Unity an
    cards.export_cards(source, game, CARD_TYPES, "neu", card_size=16, count=1)
    assert files(game / "natur") == ["neu_wald_0001.png", "neu_wiese_0001.png", "platzhalter_01.png",
                                     "platzhalter_01.png.meta", "platzhalter_02.png", "platzhalter_02.png.meta"]


def test_clean_removes_placeholders_only_where_cards_were_written(tmp_path):
    source, game = make_source(tmp_path / "snap"), make_game(tmp_path / "Cards")
    cards.export_cards(source, game, CARD_TYPES, "x", card_size=16, clean=True)
    assert all(name.startswith("x_") for name in files(game / "natur") + files(game / "feld"))
    assert "platzhalter_01.png" in files(game / "haus")


def test_export_without_matching_classes_says_which_are_expected(tmp_path):
    (tmp_path / "snap" / "berg").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="wiese"):
        cards.export_cards(tmp_path / "snap", make_game(tmp_path / "Cards"), CARD_TYPES, "x")


def generated_run(runs, name="r", steps=(6, 12)):
    for step in steps:
        make_source(runs / name / "generated" / f"step_{step:08d}" / "snap", per_class=2)
    return runs


def cli(tmp_path, *extra):
    config = tmp_path / "game.yaml"
    if not config.exists():
        config.write_text(json.dumps({"cards_dir": str(tmp_path / "fehlt"), "card_types": CARD_TYPES, "card_size": 32}),
                          encoding="utf-8")
    return cards.main(["--config", str(config), "--runs-dir", str(tmp_path / "runs"), *extra])


def test_cli_exports_the_newest_generation_of_a_run(tmp_path, capsys):
    generated_run(tmp_path / "runs")
    game = make_game(tmp_path / "Cards")
    assert cli(tmp_path, "--run", "r", "--out", str(game)) == 0
    assert "r-s12_wiese_0002.png" in files(game / "natur")
    assert Image.open(game / "natur" / "r-s12_wiese_0002.png").size == (32, 32)  # card_size aus der Konfiguration
    out = capsys.readouterr().out
    assert "natur      4 Karten" in out and "haus" in out and "unverändert" in out

    assert cli(tmp_path, "--run", "r", "--step", "6", "--out", str(game), "--card-size", "16") == 0
    assert "r-s6_feld_0001.png" in files(game / "feld") and "r-s12_feld_0001.png" not in files(game / "feld")


def test_cli_errors_name_the_way_out(tmp_path, capsys, monkeypatch):
    generated_run(tmp_path / "runs")
    monkeypatch.delenv(cards.CARDS_ENV, raising=False)
    assert cli(tmp_path, "--run", "r") == 2  # cards_dir aus der Konfiguration gibt es nicht
    assert "cards_dir" in capsys.readouterr().err
    game = make_game(tmp_path / "Cards")
    monkeypatch.setenv(cards.CARDS_ENV, str(game))
    assert cli(tmp_path, "--run", "r", "--step", "7") == 3
    assert "vorhanden: [6, 12]" in capsys.readouterr().err
    assert cli(tmp_path, "--run", "ohne") == 3
    assert "generate --run ohne" in capsys.readouterr().err
    assert cli(tmp_path, "--input", str(make_source(tmp_path / "echt")), "--name", "echt") == 0
    assert "echt_wald_0001.png" in files(game / "natur")
