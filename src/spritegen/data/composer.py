"""Composer: setzt Trainingssprites aus echten 32×32-Teilen (LPC) zusammen.

Ein Sprite besteht aus 2×2 Zellen zu je 32 px, also 64×64 px. Die Teile werden nie verändert, nur platziert.
Jedes Sprite entsteht aus einem festen Seed (Seed, Klasse, laufende Nummer, Versuch), ist voll deckend und
einmalig im ganzen Datensatz. Das Manifest hält fest, welche Teile aus welchem Pack in jedem Sprite stecken.

Aufruf:
    compose --preview            Kontaktbogen zum Ansehen, schreibt keinen Datensatz
    compose                      Datensatz mit Train/Val-Split, Datenstufen, Manifest, Bericht und Lizenzliste
"""

import argparse
import csv
import hashlib
import random
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from spritegen.utils.config import load_config

CELL = 32
GRID = 2
SPRITE = CELL * GRID


class NotEnoughVariety(RuntimeError):
    """Es lassen sich nicht genug verschiedene Sprites zusammensetzen."""


@dataclass(eq=False)
class Part:
    key: str  # "<Sheet>@<Zeile>,<Spalte>", eindeutige Herkunft
    pack: str
    image: Image.Image = field(repr=False)
    mean: np.ndarray = field(repr=False)
    opaque: bool
    contained: bool  # Sprite berührt keinen Rand der Zelle (ein ganzes, freistehendes Objekt)


def make_part(key: str, pack: str, image: Image.Image) -> Part:
    image = image.convert("RGBA")
    array = np.asarray(image, dtype=float)
    alpha = array[..., 3]
    weight = alpha[..., None] / 255
    mean = (array[..., :3] * weight).sum(axis=(0, 1)) / max(weight.sum(), 1.0)
    edges = alpha[0].any() or alpha[-1].any() or alpha[:, 0].any() or alpha[:, -1].any()
    return Part(key, pack, image, mean, bool((alpha == 255).all()), bool(alpha.any() and not edges))


def color_distance(a: Part, b: Part) -> float:
    return float(np.linalg.norm(a.mean - b.mean))


class Library:
    """Holt Teile aus den Rohsheets (nach Zeile und Spalte) und aus dem Export der Inventur."""

    def __init__(self, raw_dir: str | Path, processed_dir: str | Path):
        self.raw_dir, self.processed_dir = Path(raw_dir), Path(processed_dir)
        self._sheets: dict[str, Image.Image] = {}
        self._tiles: dict[str, Part] = {}

    def sheet(self, rel: str) -> Image.Image:
        if rel not in self._sheets:
            self._sheets[rel] = Image.open(self.raw_dir / rel).convert("RGBA")
        return self._sheets[rel]

    def tile(self, rel: str, row: int, col: int) -> Part:
        key = f"{rel}@{row},{col}"
        if key not in self._tiles:
            sheet = self.sheet(rel)
            box = (col * CELL, row * CELL, (col + 1) * CELL, (row + 1) * CELL)
            if col < 0 or row < 0 or box[2] > sheet.width or box[3] > sheet.height:
                raise ValueError(f"{key} liegt außerhalb des Sheets ({sheet.width}×{sheet.height} px)")
            self._tiles[key] = make_part(key, rel.split("/")[0], sheet.crop(box))
        return self._tiles[key]

    def crops(self, rel: str, rows: list[int], cols: list[int], exclude=()) -> list[Part]:
        """Alle freistehenden Objekte in einem Bereich (Zeilen und Spalten einschließlich)."""
        skip = {tuple(e) for e in exclude}
        found = []
        for row in range(rows[0], rows[1] + 1):
            for col in range(cols[0], cols[1] + 1):
                if (row, col) not in skip:
                    part = self.tile(rel, row, col)
                    if part.contained:
                        found.append(part)
        return found

    def manifest_pool(self, cls: str) -> list[Part]:
        manifest = self.processed_dir / "manifest.csv"
        if not manifest.is_file():
            raise FileNotFoundError(f"{manifest} fehlt. Zuerst `inventory --export` ausführen.")
        pool = []
        with open(manifest, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["class"] == cls:
                    key = f"{row['sheet']}@{row['row']},{row['col']}"
                    pool.append(make_part(key, row["pack"], Image.open(self.processed_dir / row["path"])))
        if not pool:
            raise ValueError(f"Keine Teile der Klasse {cls} in {manifest}")
        return pool


@dataclass
class Draft:
    """Ein Entwurf: Teile pro Zelle (zeilenweise, von unten nach oben gelegt) und optional ein Untergrund."""

    recipe: str
    cells: list[list[Part]]
    backdrop: list[Part] = field(default_factory=list)

    def image(self) -> Image.Image:
        canvas = Image.new("RGBA", (SPRITE, SPRITE))
        for i, layers in enumerate(self.cells):
            origin = ((i % GRID) * CELL, (i // GRID) * CELL)
            for part in ([self.backdrop[i]] if self.backdrop else []) + layers:
                canvas.alpha_composite(part.image, origin)
        return canvas

    @property
    def parts(self) -> list[Part]:
        return [p for layers in self.cells for p in layers]


Recipe = Callable[[random.Random], Draft]


def same_family(rng: random.Random, pool: list[Part], max_distance: float) -> list[Part]:
    """Vier Teile mit ähnlicher Mittelfarbe, damit die Zellen zusammenpassen."""
    anchor = rng.choice(pool)
    near = [p for p in pool if color_distance(anchor, p) <= max_distance]
    cells = [anchor] + [rng.choice(near) for _ in range(GRID * GRID - 1)]
    rng.shuffle(cells)
    return cells


def require_opaque(parts: list[Part], what: str) -> None:
    bad = [p.key for p in parts if not p.opaque]
    if bad:
        raise ValueError(f"{what}: Teile mit transparenten Pixeln sind als Untergrund nicht erlaubt: {', '.join(bad)}")


def grid_recipe(name: str, pool: list[Part], max_distance: float) -> Recipe:
    def make(rng: random.Random) -> Draft:
        return Draft(name, [[p] for p in same_family(rng, pool, max_distance)])

    return make


def feld_recipe(cfg: dict, lib: Library) -> Recipe:
    sheet = cfg["sheet"]
    soils = {n: [lib.tile(sheet, r, c) for r, c in coords] for n, coords in cfg["soils"].items()}
    fills = {n: [lib.tile(sheet, r, c) for r, c in coords] for n, coords in cfg["fills"].items()}
    for group in (*soils.values(), *fills.values()):
        require_opaque(group, "Feld")
    crops_cfg = cfg["crops"]
    crops = lib.crops(sheet, crops_cfg["rows"], crops_cfg["cols"], crops_cfg.get("exclude", []))
    kinds = list(cfg["weights"])
    weights = [cfg["weights"][k] for k in kinds]
    missing = [k for k in kinds if k != "beet" and k not in fills]
    if missing or not crops:
        raise ValueError(f"Feld: Teile fehlen für {missing or 'Nutzpflanzen'}")

    def make(rng: random.Random) -> Draft:
        primary = rng.choices(kinds, weights)[0]
        soil = rng.choice(list(soils))
        crop_set = rng.sample(crops, min(len(crops), rng.choice([1, 2])))
        cells = []
        for _ in range(GRID * GRID):
            kind = primary if rng.random() >= cfg["mix"] else rng.choice(kinds)
            if kind == "beet":
                layers = [rng.choice(soils[soil])]
                if rng.random() < cfg["crop_density"]:
                    layers.append(rng.choice(crop_set))
            else:
                layers = [rng.choice(fills[kind])]
            cells.append(layers)
        return Draft(f"feld/{primary}", cells)

    return make


def haus_recipe(cfg: dict, lib: Library, grass: list[Part], max_distance: float) -> Recipe:
    sheet = cfg["sheet"]
    tiles = lambda coords: [lib.tile(sheet, r, c) for r, c in coords]
    styles = {
        name: {key: tiles(value) for key, value in style.items() if key != "weight"}
        for name, style in cfg["styles"].items()
    }
    names = list(styles)
    weights = [cfg["styles"][n]["weight"] for n in names]

    def make(rng: random.Random) -> Draft:
        name = rng.choices(names, weights)[0]
        style = styles[name]
        if "wall" in style:
            bottom = list(style["wall"])
        else:
            bottom = [rng.choice(style["windows"]), rng.choice(style["doors"])]
            if rng.random() < 0.5:
                bottom.reverse()
        roof = style["roof"]
        cells = [[roof[0]], [roof[1]], [bottom[0]], [bottom[1]]]
        return Draft(f"haus/{name}", cells, backdrop=same_family(rng, grass, max_distance))

    return make


def build_recipes(cfg: dict, lib: Library, classes: list[str]) -> dict[str, Recipe]:
    distance = cfg["cohesion"]["max_color_distance"]
    recipes: dict[str, Recipe] = {}
    pools: dict[str, list[Part]] = {}
    for cls in classes:
        spec = cfg["classes"].get(cls)
        if spec is None:
            raise ValueError(f"Klasse {cls} fehlt in composer.yaml")
        if spec.get("source") == "manifest":
            pools[cls] = lib.manifest_pool(cls)
            recipes[cls] = grid_recipe(cls, pools[cls], distance)
        elif cls == "feld":
            recipes[cls] = feld_recipe(spec, lib)
        elif cls == "haus":
            background = spec["background"]
            grass = pools.get(background) or lib.manifest_pool(background)
            recipes[cls] = haus_recipe(spec, lib, grass, distance)
        else:
            raise ValueError(f"Für die Klasse {cls} gibt es kein Rezept")
    return recipes


@dataclass
class Sprite:
    cls: str
    recipe: str
    image: Image.Image = field(repr=False)
    parts: list[str]
    backdrop: list[str]
    packs: set[str]
    digest: str

    @property
    def structure(self) -> str:
        """Bauweise ohne Untergrund: gleiche Teile in gleicher Anordnung, auch wenn der Untergrund abweicht."""
        text = self.recipe + "|" + "|".join(self.parts)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def image_digest(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()[:16]


def generate(recipe: Recipe, cls: str, count: int, seed: int, seen: set[str], max_attempts: int = 300) -> tuple[list[Sprite], Counter]:
    """`count` neue Sprites einer Klasse. `seen` sammelt die Bildprüfsummen aller Klassen (kein Bild kommt doppelt vor)."""
    sprites, stats = [], Counter()
    for index in range(count):
        for attempt in range(max_attempts):
            stats["versuche"] += 1
            draft = recipe(random.Random(f"{seed}/{cls}/{index}/{attempt}"))
            image = draft.image()
            if np.asarray(image)[..., 3].min() < 255:
                stats["transparent"] += 1
                continue
            digest = image_digest(image)
            if digest in seen:
                stats["doppelt"] += 1
                continue
            seen.add(digest)
            parts = draft.parts
            sprites.append(Sprite(cls, draft.recipe, image, [p.key for p in parts], [p.key for p in draft.backdrop],
                                  {p.pack for p in parts + draft.backdrop}, digest))
            break
        else:
            raise NotEnoughVariety(
                f"{cls}: nach {max_attempts} Versuchen nur {len(sprites)} von {count} verschiedenen Sprites möglich. "
                "Weniger Sprites je Klasse verlangen oder mehr Teile und Rezepte in configs/composer.yaml eintragen."
            )
    return sprites, stats


def contact_sheet(by_class: dict[str, list[Sprite]], path: Path, per_row: int = 12, scale: int = 3) -> None:
    gap, label_h, left = 6, 12, 54
    cell = SPRITE * scale + gap
    rows_total = sum(-(-len(s) // per_row) for s in by_class.values())
    canvas = Image.new("RGB", (left + per_row * cell, rows_total * (cell + label_h) + gap), (36, 36, 36))
    draw = ImageDraw.Draw(canvas)
    y = gap
    for cls, sprites in by_class.items():
        draw.text((6, y + label_h), cls.capitalize(), fill=(255, 255, 255))
        for n, sprite in enumerate(sprites):
            if n and n % per_row == 0:
                y += cell + label_h
            x = left + (n % per_row) * cell
            draw.text((x, y), sprite.recipe.split("/")[-1][:12], fill=(170, 170, 170))
            big = sprite.image.resize((SPRITE * scale, SPRITE * scale), Image.NEAREST)
            canvas.paste(big.convert("RGB"), (x, y + label_h))
        y += cell + label_h
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def write_levels(out_dir: Path, train: dict[str, list[str]], levels: list[int], level_seeds: list[int], seed: int) -> dict:
    """Listen der Trainingsdateien je Datenstufe und Seed. Innerhalb eines Seeds sind die Stufen ineinander enthalten."""
    folder = out_dir / "levels"
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for level_seed in level_seeds:
        orders = {}
        for cls, paths in train.items():
            orders[cls] = list(paths)
            random.Random(f"{seed}/levels/{level_seed}/{cls}").shuffle(orders[cls])
        for level in levels:
            chosen = []
            for cls, order in orders.items():
                chosen += sorted(order[: round(len(order) * level / 100)])
            sizes[(level, level_seed)] = len(chosen)
            (folder / f"train_l{level:03d}_s{level_seed}.txt").write_text("\n".join(chosen) + "\n", encoding="utf-8")
    return sizes


def write_licenses(path: Path, packs: set[str], inventory: dict) -> None:
    meta = {p["name"]: p for p in inventory["packs"]}
    lines = [
        "# Herkunft und Lizenzen der Teile",
        "",
        "Die Sprites in diesem Ordner sind Zusammensetzungen unveränderter Teile aus den folgenden Packs. Die Lizenz-",
        "bedingungen der Packs gelten weiter. Ob ein darauf trainiertes Modell als Bearbeitung zählt, ist rechtlich",
        "ungeklärt. Welches Sprite welche Teile enthält, steht in `manifest.csv`.",
        "",
    ]
    for name in sorted(packs):
        info = meta.get(name)
        if info is None:
            lines += [f"- **{name}**: nicht in inventory.yaml eingetragen", ""]
            continue
        lines += [f"- **{name}**", f"  - Lizenz: {info['license']}", f"  - Quelle: {info['source']}",
                  f"  - Credits: {info['credits']}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_dataset(out_dir: Path, sprites: dict[str, list[Sprite]], n_train: int, cfg: dict, inventory: dict | None, stats: dict) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "val", "levels"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    rows, train_paths = [], {}
    for cls, items in sprites.items():
        train_paths[cls] = []
        for k, sprite in enumerate(items):
            split, number = ("train", k + 1) if k < n_train else ("val", k - n_train + 1)
            rel = f"{split}/{cls}/{cls}_{number:04d}.png"
            target = out_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            sprite.image.save(target)
            if split == "train":
                train_paths[cls].append(f"{cls}/{cls}_{number:04d}.png")
            rows.append({"path": rel, "split": split, "class": cls, "recipe": sprite.recipe, "structure": sprite.structure,
                         "parts": "|".join(sprite.parts), "backdrop": "|".join(sprite.backdrop), "digest": sprite.digest})
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sizes = write_levels(out_dir, train_paths, cfg["levels"], cfg["level_seeds"], cfg["seed"])
    if inventory is not None:
        write_licenses(out_dir / "LICENSES.md", set().union(*(s.packs for items in sprites.values() for s in items)), inventory)
    report = render_report(sprites, n_train, stats, sizes, cfg)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def render_report(sprites: dict[str, list[Sprite]], n_train: int, stats: dict, sizes: dict, cfg: dict) -> str:
    lines = ["# Composer-Bericht", "", f"Seed {cfg['seed']}, Sprites {SPRITE}×{SPRITE} px aus {GRID}×{GRID} Zellen zu {CELL} px.", "",
             "| Klasse | Sprites | Train | Val | Bauweisen | Rezepte | Versuche | doppelt | transparent |",
             "|---|---|---|---|---|---|---|---|---|"]
    for cls, items in sprites.items():
        recipes = ", ".join(f"{r.split('/')[-1]} {n}" for r, n in sorted(Counter(s.recipe for s in items).items()))
        c = stats[cls]
        lines.append(f"| {cls} | {len(items)} | {min(n_train, len(items))} | {max(len(items) - n_train, 0)} | "
                     f"{len({s.structure for s in items})} | {recipes} | {c['versuche']} | {c['doppelt']} | {c['transparent']} |")
    lines += ["", "Bauweisen zählt verschiedene Teile in verschiedener Anordnung, ohne den sichtbaren Untergrund. Wenige",
              "Bauweisen bei vielen Sprites heißt: die Sprites unterscheiden sich kaum, das Modell kann sie auswendig lernen.", "",
              "Datenstufen (Sprites insgesamt über alle Klassen):", ""]
    for (level, level_seed), size in sorted(sizes.items()):
        lines.append(f"- {level} %, Seed {level_seed}: {size}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/composer.yaml"))
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--inventory-config", type=Path, default=Path("configs/inventory.yaml"))
    ap.add_argument("--preview", nargs="?", type=int, const=24, metavar="N", help="Kontaktbogen mit N Sprites je Klasse, ohne Datensatz")
    ap.add_argument("--sheet", type=Path, default=Path("outputs/composer/kontaktbogen.png"))
    ap.add_argument("--seed", type=int, help="Seed aus composer.yaml überschreiben")
    ap.add_argument("--train", type=int, help="Trainingssprites je Klasse")
    ap.add_argument("--val", type=int, help="Validierungssprites je Klasse")
    ap.add_argument("--out", type=Path, help="Ausgabeordner, Standard output_dir aus composer.yaml")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    cfg, data = load_config(args.config), load_config(args.data_config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    classes = list(data["classes"])
    lib = Library(data["raw_dir"], data["processed_dir"])
    recipes = build_recipes(cfg, lib, classes)

    if args.preview:
        shown = {cls: generate(recipes[cls], cls, args.preview, cfg["seed"], set(), cfg["max_attempts"])[0] for cls in classes}
        contact_sheet(shown, args.sheet)
        print(f"Kontaktbogen: {args.sheet}")
        return 0

    n_train, n_val = args.train or cfg["per_class"]["train"], args.val or cfg["per_class"]["val"]
    seen: set[str] = set()
    sprites, stats = {}, {}
    try:
        for cls in classes:
            sprites[cls], stats[cls] = generate(recipes[cls], cls, n_train + n_val, cfg["seed"], seen, cfg["max_attempts"])
            print(f"{cls}: {len(sprites[cls])} Sprites")
    except NotEnoughVariety as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 3
    inventory = load_config(args.inventory_config) if args.inventory_config.is_file() else None
    out_dir = args.out or Path(cfg["output_dir"])
    print(write_dataset(out_dir, sprites, n_train, cfg, inventory, stats))
    print(f"Datensatz: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
