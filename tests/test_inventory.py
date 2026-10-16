import csv

import numpy as np
import pytest
from PIL import Image

from spritegen.data.inventory import (
    ClassStats,
    assign_classes,
    collect,
    cross_class_duplicates,
    cut_sheet,
    export,
    green_fraction,
    make_rules,
    parse_indices,
    recommend,
    render_report,
    summarize,
)

THRESHOLDS = {"alle_klassen": 150, "zusammenlegen": 50}


def solid(color, hidden_rgb=None):
    """Rot mit einem durchsichtigen Pixel, dessen verstecktes RGB variieren kann."""
    tile = np.zeros((4, 4, 4), dtype=np.uint8)
    tile[...] = (*color, 255)
    tile[3, 3] = (*(hidden_rgb or (0, 0, 0)), 0)
    return tile


def pattern():
    tile = np.zeros((4, 4, 4), dtype=np.uint8)
    tile[...] = (0, 0, 255, 255)
    tile[0, 0] = (255, 0, 0, 255)
    tile[0, 1] = (0, 255, 0, 255)
    return tile


def build_sheet(extra_width=0):
    right_half_yellow = np.zeros((4, 4, 4), dtype=np.uint8)
    right_half_yellow[:, 2:] = (255, 255, 0, 255)
    hidden_noise = np.zeros((4, 4, 4), dtype=np.uint8)
    hidden_noise[...] = (77, 77, 77, 0)
    tiles = [
        solid((200, 0, 0), hidden_rgb=(9, 9, 9)),  # 0
        solid((200, 0, 0), hidden_rgb=(50, 50, 50)),  # 1: sichtbar identisch zu 0
        pattern(),  # 2
        np.rot90(pattern()),  # 3: nur gedreht
        hidden_noise,  # 4: leer
        right_half_yellow,  # 5: teilweise transparent
    ]
    sheet = np.zeros((9, 14 + extra_width, 4), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        row, col = divmod(i, 3)
        sheet[row * 5 : row * 5 + 4, col * 5 : col * 5 + 4] = tile
    return Image.fromarray(sheet, "RGBA")


CONFIG = {
    "packs": [
        {
            "name": "test",
            "license": "CC0",
            "source": "https://example.org",
            "credits": "test/credits.txt",
            "sheets": [{"file": "sheet.png", "tile_size": 4, "spacing": 1, "classes": {"a": "0-3", "b": "5"}}],
        }
    ]
}


def test_parse_indices():
    assert parse_indices("0-2,5", 8) == {0, 1, 2, 5}
    assert parse_indices("all", 3) == {0, 1, 2}
    assert parse_indices(7, 8) == {7}
    with pytest.raises(ValueError):
        parse_indices("8", 8)


def test_assign_classes_rejects_overlap():
    with pytest.raises(ValueError):
        assign_classes({"a": "0-2", "b": "2"}, 4)


def test_cut_sheet_geometry_and_leftover():
    tiles, cols, leftover = cut_sheet(build_sheet(), 4, spacing=1)
    assert (len(tiles), cols, leftover) == (6, 3, (0, 0))
    assert cut_sheet(build_sheet(extra_width=2), 4, spacing=1)[2] == (2, 0)


def test_collect_and_summarize_count_distinct_tiles_per_class(tmp_path):
    build_sheet().save(tmp_path / "sheet.png")
    records, packs = collect(CONFIG, tmp_path)
    stats, unique = summarize(records)

    assert (packs[0].cut, packs[0].empty, packs[0].unassigned) == (5, 1, 0)
    a, b = stats["a"], stats["b"]
    assert (a.cut, a.distinct, a.distinct_sym) == (4, 3, 2)  # Tile 0 = 1, Tile 3 = Drehung von 2
    assert a.fully_opaque == 2  # Muster und gedrehtes Muster, Tile 0 hat ein durchsichtiges Pixel
    assert a.colors == 4
    assert (b.distinct, b.fully_opaque, b.colors) == (1, 0, 1)
    assert len(unique) == 4


def test_recommend_follows_the_rule_from_the_design():
    def stats(*counts):
        return {c: ClassStats(n, n, n, n, 1) for c, n in zip("abcdef", counts)}

    classes = list("abcdef")
    assert recommend(stats(*[200] * 6), classes, THRESHOLDS).startswith("Alle 6 Klassen")
    assert recommend(stats(200, 80, 60, 10, 0, 0), classes, THRESHOLDS).startswith("Klassen zusammenlegen")
    assert recommend(stats(200, 80, 10, 10, 0, 0), classes, THRESHOLDS).startswith("Weniger als drei Klassen")


def test_export_writes_tiles_and_manifest(tmp_path):
    build_sheet().save(tmp_path / "sheet.png")
    records, packs = collect(CONFIG, tmp_path)
    _, unique = summarize(records)
    processed = tmp_path / "processed"

    export(unique, packs, processed)

    assert sorted(p.name for p in (processed / "a").glob("*.png")) == [
        "test_sheet_0000.png",
        "test_sheet_0002.png",
        "test_sheet_0003.png",
    ]
    assert [p.name for p in (processed / "b").glob("*.png")] == ["test_sheet_0005.png"]
    with open(processed / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert {r["license"] for r in rows} == {"CC0"}
    assert {r["credits"] for r in rows} == {"test/credits.txt"}
    assert (processed / rows[0]["path"]).is_file()


def test_same_image_in_two_classes_goes_to_the_first_class_only(tmp_path):
    build_sheet().save(tmp_path / "sheet.png")
    config = {
        "packs": [
            {"name": "first", "sheets": [{"file": "sheet.png", "tile_size": 4, "spacing": 1, "classes": {"a": "2"}}]},
            {"name": "second", "sheets": [{"file": "sheet.png", "tile_size": 4, "spacing": 1, "classes": {"b": "2"}}]},
        ]
    }
    records, _ = collect(config, tmp_path)
    stats, unique = summarize(records)

    assert cross_class_duplicates(records) == 1
    assert set(stats) == {"a"} and stats["a"].distinct == 1
    assert [(r.cls, r.pack) for r in unique] == [("a", "first")]


def test_export_removes_tiles_of_the_previous_export_but_keeps_other_files(tmp_path):
    build_sheet().save(tmp_path / "sheet.png")
    records, packs = collect(CONFIG, tmp_path)
    _, unique = summarize(records)
    processed = tmp_path / "processed"
    export(unique, packs, processed)
    handmade = processed / "a" / "handgemacht.png"
    Image.new("RGBA", (4, 4)).save(handmade)

    export([r for r in unique if r.index != 3], packs, processed)

    assert not (processed / "a" / "test_sheet_0003.png").exists()
    assert (processed / "a" / "test_sheet_0002.png").exists()
    assert handmade.exists()


def flat_tile(color, alpha=255):
    tile = np.zeros((4, 4, 4), dtype=np.uint8)
    tile[...] = (*color, alpha)
    return tile


def test_green_fraction_and_rule_matching():
    assert green_fraction(flat_tile((60, 160, 40))) == 1.0
    assert green_fraction(flat_tile((150, 100, 50))) == 0.0
    assert green_fraction(flat_tile((60, 160, 40), alpha=0)) == 0.0
    assert green_fraction(flat_tile((190, 200, 170))) == 0.0  # graugrüner Steinboden
    assert green_fraction(flat_tile((10, 12, 10))) == 0.0  # fast schwarz
    shadowed = flat_tile((60, 160, 40))
    shadowed[:2] = (5, 8, 5, 255)  # Schattenpixel dürfen den Anteil nicht senken
    assert green_fraction(shadowed) == 1.0

    rule = make_rules({"wiese": {"indices": "0-3", "opaque": True, "min_green": 0.9}}, 8)[0]
    assert rule.matches(1, True, 1.0)
    assert not rule.matches(1, False, 1.0)  # nicht ganz deckend
    assert not rule.matches(1, True, 0.5)  # zu wenig Grün
    assert not rule.matches(5, True, 1.0)  # außerhalb der Indizes


def test_collect_assigns_by_filter_rules_and_leaves_the_rest_unassigned(tmp_path):
    see_through_grass = flat_tile((60, 160, 40))
    see_through_grass[0, 0] = (0, 0, 0, 0)
    tiles = [flat_tile((60, 160, 40)), see_through_grass, flat_tile((150, 100, 50))]
    sheet = np.zeros((4, 14, 4), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        sheet[:, i * 5 : i * 5 + 4] = tile
    Image.fromarray(sheet, "RGBA").save(tmp_path / "sheet.png")
    config = {
        "packs": [
            {
                "name": "t",
                "sheets": [
                    {
                        "file": "sheet.png",
                        "tile_size": 4,
                        "spacing": 1,
                        "classes": {"wiese": {"opaque": True, "min_green": 0.9}},
                    }
                ],
            }
        ]
    }
    records, packs = collect(config, tmp_path)

    assert [r.cls for r in records] == ["wiese"]
    assert packs[0].unassigned == 2


def test_report_lists_origin_per_class_and_pack(tmp_path):
    build_sheet().save(tmp_path / "sheet.png")
    records, packs = collect(CONFIG, tmp_path)
    stats, unique = summarize(records)

    report = render_report(packs, stats, unique, THRESHOLDS, ["a", "b"], image_size=4)

    assert "| a | test | 3 |" in report
    assert "| b | test | 1 |" in report
