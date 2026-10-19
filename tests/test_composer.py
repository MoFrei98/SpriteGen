import copy
import csv
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from spritegen.data import composer
from spritegen.data.composer import (
    CELL,
    SPRITE,
    Library,
    NotEnoughVariety,
    build_recipes,
    contact_sheet,
    generate,
    make_part,
)
from spritegen.data.loading import load_arrays

CLASSES = ["wiese", "wald", "haus", "feld"]
ATLAS = "pack_a/atlas.png"
HOUSE = "pack_a/house.png"


def solid(color, noise_seed):
    rng = np.random.default_rng(noise_seed)
    base = np.array(color, dtype=int) + rng.integers(-3, 4, (CELL, CELL, 3))
    return np.dstack([np.clip(base, 0, 255), np.full((CELL, CELL), 255)]).astype(np.uint8)


def paste(sheet, row, col, tile):
    sheet[row * CELL:(row + 1) * CELL, col * CELL:(col + 1) * CELL] = tile


def make_world(root: Path):
    raw, processed = root / "raw", root / "processed"
    (raw / "pack_a").mkdir(parents=True)
    atlas = np.zeros((8 * CELL, 8 * CELL, 4), dtype=np.uint8)
    for r in range(8):
        for c in range(8):
            paste(atlas, r, c, solid((90 + 10 * r, 60 + 12 * c, 40), r * 8 + c))
    for c in range(4):  # Zeile 1: freistehende Nutzpflanzen, nur die Mitte deckt
        tile = np.zeros((CELL, CELL, 4), dtype=np.uint8)
        tile[10:22, 10:22] = (20 + 30 * c, 140, 30, 255)
        paste(atlas, 1, c, tile)
    hole = solid((120, 80, 40), 99)
    hole[0:4, 0:4, 3] = 0
    paste(atlas, 2, 0, hole)  # Boden mit Loch
    Image.fromarray(atlas, "RGBA").save(raw / ATLAS)

    house = np.zeros((4 * CELL, 4 * CELL, 4), dtype=np.uint8)
    for r in range(4):
        for c in range(4):
            tile = solid((60 + 20 * r, 60 + 20 * c, 70), 200 + r * 4 + c)
            if r == 0:
                tile[:8, :, 3] = 0  # Dach: oben transparent, der Untergrund scheint durch
            paste(house, r, c, tile)
    Image.fromarray(house, "RGBA").save(raw / HOUSE)

    rows = []
    for cls, colors in {"wiese": [(50, 150, 50)] * 5 + [(200, 200, 60)] * 6, "wald": [(15, 70, 25)] * 8}.items():
        (processed / cls).mkdir(parents=True)
        for i, color in enumerate(colors):
            rel = f"{cls}/{cls}_{i:02d}.png"
            Image.fromarray(solid(color, 1000 + i), "RGBA").save(processed / rel)
            rows.append({"path": rel, "class": cls, "pack": "pack_w", "sheet": f"pack_w/{cls}.png", "row": i, "col": 0})
    with open(processed / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return raw, processed


def make_config():
    return {
        "seed": 0,
        "output_dir": "unused",
        "per_class": {"train": 12, "val": 4},
        "levels": [25, 50, 100],
        "level_seeds": [0, 1],
        "max_attempts": 60,
        "cohesion": {"max_color_distance": 20},
        "classes": {
            "wiese": {"source": "manifest"},
            "wald": {"source": "manifest"},
            "feld": {
                "sheet": ATLAS,
                "soils": {"a": [[0, 0], [0, 1]], "b": [[0, 2]]},
                "crops": {"rows": [1, 1], "cols": [0, 3], "exclude": [[1, 3]]},
                "fills": {"heu": [[0, 3]], "getreide": [[0, 4]]},
                "weights": {"beet": 3, "heu": 1, "getreide": 1},
                "mix": 0.25,
                "crop_density": 0.85,
            },
            "haus": {
                "sheet": HOUSE,
                "styles": {
                    "giebel": {"weight": 1, "roof": [[0, 0], [0, 1]], "wall": [[1, 0], [1, 1]]},
                    "schindel": {"weight": 2, "roof": [[0, 2], [0, 3]], "windows": [[2, 0], [2, 1]], "doors": [[3, 0], [3, 1]]},
                },
                "background": "wiese",
            },
        },
    }


@pytest.fixture
def world(tmp_path):
    raw, processed = make_world(tmp_path)
    return tmp_path, raw, processed


def write_configs(root: Path, cfg: dict):
    (root / "composer.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    data = {"seed": 0, "image_size": 64, "raw_dir": str(root / "raw"), "processed_dir": str(root / "processed"), "classes": CLASSES}
    (root / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    inventory = {"packs": [{"name": n, "license": f"Lizenz {n}", "source": f"https://quelle/{n}", "credits": f"{n}/credits.txt"}
                           for n in ("pack_a", "pack_w")]}
    (root / "inventory.yaml").write_text(yaml.safe_dump(inventory), encoding="utf-8")


def recipes_for(world, cfg=None):
    root, raw, processed = world
    return build_recipes(cfg or make_config(), Library(raw, processed), CLASSES)


def cell_means(image):
    array = np.asarray(image.convert("RGB"), dtype=float)
    return [array[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL].reshape(-1, 3).mean(0) for r in range(2) for c in range(2)]


def test_make_part_detects_opacity_containment_and_mean_color():
    full = make_part("k", "p", Image.new("RGBA", (CELL, CELL), (10, 20, 30, 255)))
    assert full.opaque and not full.contained and np.allclose(full.mean, (10, 20, 30))
    free = Image.new("RGBA", (CELL, CELL))
    free.paste((200, 0, 0, 255), (10, 10, 20, 20))
    part = make_part("k", "p", free)
    assert part.contained and not part.opaque and np.allclose(part.mean, (200, 0, 0))
    assert not make_part("k", "p", Image.new("RGBA", (CELL, CELL))).contained


def test_library_cuts_tiles_checks_bounds_and_filters_crops(world):
    root, raw, processed = world
    lib = Library(raw, processed)
    assert lib.tile(ATLAS, 3, 4).key == f"{ATLAS}@3,4" and lib.tile(ATLAS, 3, 4).pack == "pack_a"
    assert lib.tile(ATLAS, 3, 4) is lib.tile(ATLAS, 3, 4)
    with pytest.raises(ValueError):
        lib.tile(ATLAS, 8, 0)
    assert len(lib.crops(ATLAS, [0, 2], [0, 3])) == 4
    assert [p.key for p in lib.crops(ATLAS, [1, 1], [0, 3], exclude=[[1, 3]])] == [f"{ATLAS}@1,{c}" for c in range(3)]
    with pytest.raises(FileNotFoundError):
        Library(raw, root / "gibt-es-nicht").manifest_pool("wiese")


def test_sprites_are_64px_opaque_and_unique_across_all_classes(world):
    recipes = recipes_for(world)
    seen, everything = set(), []
    for cls in CLASSES:
        sprites, _ = generate(recipes[cls], cls, 16, 0, seen)
        assert len(sprites) == 16
        everything += sprites
    assert len({s.digest for s in everything}) == len(everything)
    for s in everything:
        assert s.image.size == (SPRITE, SPRITE)
        assert np.asarray(s.image)[..., 3].min() == 255
        assert s.parts and all("@" in k for k in s.parts)


def test_generation_is_deterministic_and_depends_on_the_seed(world):
    recipes = recipes_for(world)
    digests = lambda seed: [s.digest for s in generate(recipes["haus"], "haus", 8, seed, set())[0]]
    assert digests(0) == digests(0)
    assert digests(0) != digests(1)


def test_existing_sprites_do_not_change_when_more_are_requested(world):
    recipes = recipes_for(world)
    few = [s.digest for s in generate(recipes["feld"], "feld", 5, 0, set())[0]]
    many = [s.digest for s in generate(recipes["feld"], "feld", 12, 0, set())[0]]
    assert many[:5] == few


def test_cells_of_a_wiese_sprite_have_similar_colors(world):
    sprites, _ = generate(recipes_for(world)["wiese"], "wiese", 30, 0, set())
    for sprite in sprites:
        means = cell_means(sprite.image)
        assert max(np.linalg.norm(a - b) for a in means for b in means) <= 20 + 1e-6


def test_feld_uses_only_whole_crops_on_opaque_ground_and_all_kinds_appear(world):
    sprites, _ = generate(recipes_for(world)["feld"], "feld", 40, 0, set(), max_attempts=200)
    crop_keys = {f"{ATLAS}@1,{c}" for c in range(3)}
    used = {k for s in sprites for k in s.parts if k.startswith(f"{ATLAS}@1,")}
    assert used and used <= crop_keys  # (1,3) ist ausgeschlossen
    assert {s.recipe for s in sprites} == {"feld/beet", "feld/heu", "feld/getreide"}


def test_feld_rejects_ground_with_transparent_pixels(world):
    cfg = make_config()
    cfg["classes"]["feld"]["soils"]["a"] = [[2, 0]]
    with pytest.raises(ValueError, match="transparent"):
        recipes_for(world, cfg)


def test_haus_shows_the_backdrop_through_the_roof_and_ignores_it_in_the_structure(world):
    sprites, _ = generate(recipes_for(world)["haus"], "haus", 30, 0, set(), max_attempts=200)
    assert all(len(s.backdrop) == 4 for s in sprites)
    assert len({s.digest for s in sprites}) == 30
    by_structure = {}
    for s in sprites:
        by_structure.setdefault(s.structure, []).append(s)
    assert len(by_structure) < len(sprites)  # gleiche Bauweise, anderer Untergrund
    same = max(by_structure.values(), key=len)
    assert len({s.digest for s in same}) == len(same) and len({tuple(s.backdrop) for s in same}) > 1


def test_too_little_variety_is_reported_with_the_class_name(world):
    cfg = make_config()
    cfg["classes"]["haus"]["styles"] = {"giebel": {"weight": 1, "roof": [[1, 0], [1, 1]], "wall": [[2, 0], [2, 1]]}}  # alles deckend
    with pytest.raises(NotEnoughVariety, match="haus: nach 60 Versuchen nur 1 von 3"):
        generate(recipes_for(world, cfg)["haus"], "haus", 3, 0, set(), max_attempts=60)


def test_dataset_split_manifest_levels_and_licenses(world, capsys):
    root, raw, processed = world
    write_configs(root, make_config())
    out = root / "composed"
    argv = ["--config", str(root / "composer.yaml"), "--data-config", str(root / "data.yaml"),
            "--inventory-config", str(root / "inventory.yaml"), "--out", str(out)]
    assert composer.main(argv) == 0
    assert "| wiese |" in capsys.readouterr().out

    for cls in CLASSES:
        assert len(list((out / "train" / cls).glob("*.png"))) == 12 and len(list((out / "val" / cls).glob("*.png"))) == 4
    with open(out / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 64 and len({r["digest"] for r in rows}) == 64  # kein Bild in Train und Val gleichzeitig
    assert all(Image.open(out / r["path"]).size == (SPRITE, SPRITE) for r in rows)
    assert {r["split"] for r in rows} == {"train", "val"} and all(r["parts"] for r in rows)

    def level(pct, seed):
        text = (out / "levels" / f"train_l{pct:03d}_s{seed}.txt").read_text(encoding="utf-8").split()
        return set(text)

    for seed in (0, 1):
        l25, l50, l100 = level(25, seed), level(50, seed), level(100, seed)
        assert l25 < l50 < l100 and (len(l25), len(l50), len(l100)) == (12, 24, 48)  # je Klasse 3, 6, 12
        for cls in CLASSES:
            assert sum(p.startswith(cls + "/") for p in l25) == 3
    assert level(100, 0) == level(100, 1) and level(25, 0) != level(25, 1)

    licenses = (out / "LICENSES.md").read_text(encoding="utf-8")
    assert "pack_a" in licenses and "pack_w" in licenses and "Lizenz pack_a" in licenses
    assert "Bauweisen" in (out / "report.md").read_text(encoding="utf-8")


def test_levels_work_as_file_list_for_the_trainer_data_loading(world):
    root, raw, processed = world
    write_configs(root, make_config())
    out = root / "composed"
    composer.main(["--config", str(root / "composer.yaml"), "--data-config", str(root / "data.yaml"),
                   "--inventory-config", str(root / "inventory.yaml"), "--out", str(out)])
    listed = (out / "levels" / "train_l050_s0.txt").read_text(encoding="utf-8").split()
    images, labels = load_arrays(out / "train", CLASSES, 64, (255, 0, 255), file_list=listed)
    assert images.shape == (24, 3, 64, 64) and labels.bincount().tolist() == [6, 6, 6, 6]


def test_second_run_replaces_the_first_and_leaves_no_stale_files(world):
    root, raw, processed = world
    write_configs(root, make_config())
    out = root / "composed"
    argv = ["--config", str(root / "composer.yaml"), "--data-config", str(root / "data.yaml"),
            "--inventory-config", str(root / "inventory.yaml"), "--out", str(out)]
    composer.main(argv)
    composer.main(argv + ["--train", "6", "--val", "2"])
    assert len(list((out / "train" / "wald").glob("*.png"))) == 6 and len(list((out / "val" / "wald").glob("*.png"))) == 2


def test_dataset_run_fails_cleanly_when_a_class_has_too_little_variety(world, capsys):
    root, raw, processed = world
    cfg = copy.deepcopy(make_config())
    cfg["classes"]["haus"]["styles"] = {"giebel": {"weight": 1, "roof": [[1, 0], [1, 1]], "wall": [[2, 0], [2, 1]]}}
    write_configs(root, cfg)
    code = composer.main(["--config", str(root / "composer.yaml"), "--data-config", str(root / "data.yaml"), "--out", str(root / "composed")])
    assert code == 3 and "haus" in capsys.readouterr().err
    assert not (root / "composed" / "manifest.csv").exists()


def test_preview_writes_a_contact_sheet_without_a_dataset(world):
    root, raw, processed = world
    write_configs(root, make_config())
    sheet = root / "bogen.png"
    assert composer.main(["--config", str(root / "composer.yaml"), "--data-config", str(root / "data.yaml"),
                          "--preview", "6", "--sheet", str(sheet), "--out", str(root / "composed")]) == 0
    assert Image.open(sheet).width > 6 * SPRITE and not (root / "composed").exists()


def test_contact_sheet_handles_more_sprites_than_one_row(world, tmp_path):
    recipes = recipes_for(world)
    sprites, _ = generate(recipes["wald"], "wald", 14, 0, set())
    path = tmp_path / "sub" / "bogen.png"
    contact_sheet({"wald": sprites}, path, per_row=12, scale=2)
    assert Image.open(path).height > 2 * (SPRITE * 2)
