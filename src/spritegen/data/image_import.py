"""Import großer, nahtloser Bilder (z. B. eigene SDXL-Erzeugungen) als Trainingssprites, Alternative zum Composer.

Je Quellbild entstehen Ausschnitte (vier Viertel, bei Motivklassen wie Haus einer um das Motiv), jeder Ausschnitt wird per
Raster-Snap (Median je Block) auf Spritegröße gebracht und danach auf eine Palette reduziert, damit echte Pixel-Art mit
begrenzter Farbzahl entsteht. Die Palette wird nur aus den Trainingssprites bestimmt, entweder eine für alle Klassen
(`palette: shared`, Standard seit 07.12.2026: das Gras von Wiese und Haus hat dann genau dieselben Farben, die Karten
passen im Spiel zusammen) oder eine je Klasse (`palette: class`, bis dahin).

Train und Val werden nach Quellbild getrennt: Ausschnitte desselben Bildes landen nie in beiden Teilen. Innerhalb eines
Teils kommt erst ein Ausschnitt aus jedem Bild, dann ein zweiter und so weiter (möglichst viele verschiedene Bilder).

Anpassungen je Klasse (`adjust` in import.yaml, seit 11.12.2026 für Feld), vor der Palette:
- `rows: true`: nur Ausschnitte mit senkrechten Reihen. Sehr saubere waagerechte Reihen werden um 90° gedreht, Büschel im
  Gitter und Ausschnitte ohne klares Muster fallen weg. Felder nebeneinander setzen sich dann im Spiel fort.
- `chroma_knee`, `chroma_slope`: Sättigung (CIELAB-Chroma) oberhalb der Schwelle wird gestaucht, Helligkeit und Farbton
  bleiben. Das Feld-Gelb war deutlich gesättigter als Gras, Wald und Haus.

Aufruf:
    import-images --preview          Kontaktbogen outputs/import/kontaktbogen.png, schreibt keinen Datensatz
    import-images                    Datensatz nach data/sdxl3 (train, val, levels, manifest.csv, report.md, palettes/)
    import-images --classes wiese feld haus --train 300 --val 100

Ergebnis wie beim Composer, dazu palettes/<klasse>.json, danach: hexify --input data/sdxl3 --output data/sdxl3_hex
"""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.cluster.vq import kmeans2

from spritegen.data.composer import write_levels
from spritegen.evaluation.palette import Palette, lab_to_srgb, srgb_to_lab, unique_colors
from spritegen.generation.snap import grid_snap
from spritegen.utils.config import load_config

QUADRANTS = 4

# Reihenmuster (row_pattern), abgestimmt am 11.12.2026 auf den 600 Feld-Trainingssprites von data/sdxl2_hex:
ROWS_MIN_ENERGY = 0.15      # Anteil der Energie in der stärkeren Richtung, darunter kein klares Muster
ROWS_RATIO = 0.25           # senkrecht: schwächere Richtung höchstens 25 % der stärkeren, darüber Büschel oder unklar
ROWS_TURN_RATIO = 0.05      # waagerecht wird nur so sauber gedreht. Darüber stecken oft Büschel im Gitter drin
ROWS_GRID_RATIO = 0.4       # ab hier beide Richtungen etwa gleich stark: Büschel im Gitter
ROWS_KEEP = ("senkrecht", "waagerecht")   # waagerecht heißt: wird gedreht


class NotEnoughImages(RuntimeError):
    """Für eine Klasse gibt es zu wenige (nicht aussortierte) Quellbilder."""


@dataclass(frozen=True)
class Crop:
    cls: str
    source: Path
    index: int          # Nummer des Ausschnitts im Bild (0-3 Viertel, 0 mittig oder um das Motiv)
    box: tuple[int, int, int, int]


def read_exclude(path: Path | None) -> set[str]:
    """Aussortierte Quellbilder als <klasse>/<datei>."""
    if not path or not Path(path).is_file():
        return set()
    lines = (line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return {line.replace("\\", "/") for line in lines if line}


def crop_boxes(width: int, height: int, size: int, center: bool) -> list[tuple[int, int, int, int]]:
    """Ausschnitte eines Bildes: mittig ein Ausschnitt, sonst die vier Viertel (bei 1024 px und 512 px genau die Viertel)."""
    if size > min(width, height):
        raise ValueError(f"Ausschnitt {size} px ist größer als das Bild ({width}×{height})")
    if center:
        x, y = (width - size) // 2, (height - size) // 2
        return [(x, y, x + size, y + size)]
    xs, ys = (0, width - size), (0, height - size)
    return [(x, y, x + size, y + size) for y in ys for x in xs]


def subject_box(image: Image.Image, sizes=(512, 640, 768, 896, 1024), threshold: float = 22.0, margin: float = 1.2,
                min_area: float = 0.002) -> tuple[int, int, int, int] | None:
    """Ausschnitt um das Motiv (z. B. ein Haus auf einer Wiese), oder None, wenn kein Motiv zu finden ist.

    Das Bild wird auf 128 px verkleinert. Hintergrund ist der Median der Randpixel (die Wiese), Motiv der größte
    zusammenhängende Bereich, der sich davon um mehr als `threshold` (CIELAB) abhebt. Der Ausschnitt ist der kleinste aus
    `sizes`, der das Motiv mit `margin` umfasst, und liegt mittig darauf (am Bildrand verschoben, nie darüber hinaus).
    """
    small = np.asarray(image.convert("RGB").resize((128, 128), Image.BOX))
    lab = srgb_to_lab(small)
    edge = 12
    border = np.concatenate([lab[:edge].reshape(-1, 3), lab[-edge:].reshape(-1, 3),
                             lab[:, :edge].reshape(-1, 3), lab[:, -edge:].reshape(-1, 3)])
    foreground = np.linalg.norm(lab - np.median(border, axis=0), axis=-1) > threshold
    foreground = ndimage.binary_opening(foreground, iterations=2)
    labels, count = ndimage.label(foreground)
    if count == 0:
        return None
    areas = ndimage.sum(foreground, labels, range(1, count + 1))
    if areas.max() < min_area * foreground.size:
        return None
    ys, xs = np.nonzero(labels == int(areas.argmax()) + 1)
    sx, sy = image.width / 128, image.height / 128
    x0, x1, y0, y1 = xs.min() * sx, (xs.max() + 1) * sx, ys.min() * sy, (ys.max() + 1) * sy
    side = max(x1 - x0, y1 - y0) * margin
    size = next((s for s in sizes if s >= side and s <= min(image.size)), None)
    if size is None:
        return None
    left = int(round(min(max((x0 + x1) / 2 - size / 2, 0), image.width - size)))
    top = int(round(min(max((y0 + y1) / 2 - size / 2, 0), image.height - size)))
    return left, top, left + size, top + size


def split_images(images: list[Path], per_image: int, n_train: int, n_val: int, seed: int, cls: str) -> tuple[list[Path], list[Path]]:
    """Teilt die Quellbilder (nicht die Ausschnitte) in Train und Val, im Verhältnis der gewünschten Spritezahlen."""
    order = list(images)
    random.Random(f"{seed}/{cls}/split").shuffle(order)
    need_val, need_train = math.ceil(n_val / per_image), math.ceil(n_train / per_image)
    if len(order) < need_val + need_train:
        raise NotEnoughImages(f"{cls}: {len(order)} Quellbilder, gebraucht werden mindestens {need_val + need_train} "
                              f"({n_train} Train und {n_val} Val bei {per_image} Ausschnitt(en) je Bild)")
    k = max(need_val, round(len(order) * n_val / (n_train + n_val)))
    k = min(k, len(order) - need_train)
    return order[k:], order[:k]


def row_pattern(sprite: np.ndarray) -> tuple[str, float]:
    """Reihenmuster eines Sprites: "senkrecht", "waagerecht", "gitter" (Büschel) oder "unklar", dazu das Verhältnis der
    schwächeren zur stärkeren Richtung.

    Gemessen wird die Helligkeit im mittleren Quadrat (bei 64 px die Pixel 12 bis 51, das liegt ganz in der Wabe), leicht
    geglättet, damit die Körnung der Ähren nicht zählt. Im Spektrum steht die Energie von Wellen entlang x (Perioden von
    etwa 3 bis 20 px bei 64 px) für senkrechte Reihen, entlang y für waagerechte. "waagerecht" gilt nur, wenn die Reihen
    sehr sauber sind (ROWS_TURN_RATIO), denn nur solche Ausschnitte werden gedreht.
    """
    n = sprite.shape[0]
    m = n * 3 // 16
    light = ndimage.gaussian_filter(srgb_to_lab(sprite[m:n - m, m:n - m])[..., 0], 1.0)
    power = np.abs(np.fft.fft2(light - light.mean())) ** 2
    total = power.sum()
    if total <= 0:
        return "unklar", 1.0
    hi = max(3, round((n - 2 * m) * 0.3))
    along_x = power[[0, 1, -1], 2:hi].sum() / total
    along_y = power[2:hi, [0, 1, -1]].sum() / total
    strong, weak = max(along_x, along_y), min(along_x, along_y)
    ratio = weak / strong if strong > 0 else 1.0
    if strong < ROWS_MIN_ENERGY:
        return "unklar", ratio
    if ratio >= ROWS_GRID_RATIO:
        return "gitter", ratio
    if along_x > along_y and ratio < ROWS_RATIO:
        return "senkrecht", ratio
    if along_y > along_x and ratio < ROWS_TURN_RATIO:
        return "waagerecht", ratio
    return "unklar", ratio


def compress_chroma(sprite: np.ndarray, knee: float, slope: float) -> np.ndarray:
    """Sättigung (CIELAB-Chroma) oberhalb von `knee` wird mit `slope` gestaucht: C' = knee + (C - knee) · slope.
    Helligkeit und Farbton bleiben, Pixel unterhalb der Schwelle ändern sich nicht."""
    lab = srgb_to_lab(sprite)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    target = np.where(chroma > knee, knee + (chroma - knee) * slope, chroma)
    scale = np.divide(target, chroma, out=np.ones_like(chroma), where=chroma > 0)
    lab[..., 1:] *= scale[..., None]
    return lab_to_srgb(lab)


def pick_crops(images: list[Path], cls: str, count: int, boxes_of, seed: int, keep=None) -> list[Crop]:
    """`count` Ausschnitte, erst einer aus jedem Bild, dann ein zweiter usw. Welcher Ausschnitt zuerst kommt, ist zufällig.
    `keep(path, index)` kann Ausschnitte ausschließen (Reihenmuster bei Feld)."""
    per_image = {}
    for path in images:
        boxes = [(i, box) for i, box in enumerate(boxes_of(path)) if keep is None or keep(path, i)]
        random.Random(f"{seed}/{cls}/{path.name}").shuffle(boxes)
        per_image[path] = boxes
    picked, rank = [], 0
    while len(picked) < count:
        layer = [Crop(cls, path, *per_image[path][rank]) for path in images if rank < len(per_image[path])]
        if not layer:
            raise NotEnoughImages(f"{cls}: nur {len(picked)} von {count} Ausschnitten möglich")
        picked += layer[:count - len(picked)]
        rank += 1
    return picked


def make_sprite(image: Image.Image, crop: Crop, sprite_size: int) -> np.ndarray:
    """Raster-Snap des Ausschnitts auf Spritegröße (Median je Block). Ausschnitte um ein Motiv sind verschieden groß,
    der Block ist dann entsprechend größer (z. B. 768 px -> 12×12-Blöcke)."""
    region = np.asarray(image.crop(crop.box).convert("RGB"))
    factor = region.shape[0] // sprite_size
    if factor * sprite_size != region.shape[0]:
        raise ValueError(f"Ausschnitt {region.shape[0]} px ist kein Vielfaches der Spritegröße {sprite_size}")
    return grid_snap(region, factor)


def fit_palette(sprites: np.ndarray, colors: int, seed: int, sample: int = 200_000) -> np.ndarray:
    """Palette mit höchstens `colors` Farben: k-Means in CIELAB über die Pixel. Die Palettenfarben sind echte Pixelfarben
    (je Gruppe die Farbe, die ihrem Mittelpunkt am nächsten liegt), keine gemittelten Zwischentöne."""
    pixels = sprites.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    if len(pixels) > sample:
        pixels = pixels[rng.choice(len(pixels), sample, replace=False)]
    if len(unique_colors(pixels)) <= colors:
        return unique_colors(pixels)
    lab = srgb_to_lab(pixels)
    centroids, labels = kmeans2(lab, colors, iter=30, minit="++", seed=rng)
    chosen = []
    for k in range(colors):
        members = np.flatnonzero(labels == k)
        if len(members):
            chosen.append(pixels[members[np.linalg.norm(lab[members] - centroids[k], axis=1).argmin()]])
    return np.unique(np.stack(chosen), axis=0)


def class_palettes(train: dict[str, np.ndarray], mode: str, colors: int, seed: int) -> dict[str, "Palette"]:
    """Palette je Klasse aus den Trainingssprites. mode "shared": eine Palette über alle Klassen, jede Klasse mit gleich
    vielen Pixeln (sonst bestimmte die größte Klasse die Farben), "class": je Klasse eine eigene."""
    if mode == "class":
        return {cls: Palette(fit_palette(sprites, colors, seed)) for cls, sprites in train.items()}
    if mode != "shared":
        raise ValueError(f"palette muss shared oder class sein, nicht {mode!r}")
    per_class = min(len(sprites) for sprites in train.values())
    rng = np.random.default_rng(seed)
    pool = np.concatenate([sprites[rng.choice(len(sprites), per_class, replace=False)] for sprites in train.values()])
    shared = Palette(fit_palette(pool, colors, seed))
    return {cls: shared for cls in train}


def digest(sprite: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(sprite).tobytes()).hexdigest()[:16]


def source_seed(path: Path) -> int | None:
    """Seed aus dem Dateinamen der Erzeugung (wiese_01000.png -> 1000)."""
    tail = path.stem.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def generation_info(source: Path) -> list[dict]:
    """Die Parameter der Erzeugungsläufe (generation_params_*.json), ohne die langen Prompt-Listen."""
    infos = []
    for path in sorted(source.glob("generation_params_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        infos.append({"datei": path.name, **{k: data.get(k) for k in ("start", "checkpoint", "lora", "lora_scale", "scheduler",
                                                                       "resolution", "steps", "cfg_scale", "git_commit")}})
    return infos


class Importer:
    def __init__(self, cfg: dict, classes: list[str]):
        self.cfg, self.classes = cfg, classes
        self.source = Path(cfg["source"])
        self.seed = int(cfg["seed"])
        self.crop_size, self.center = int(cfg["crop"]["size"]), set(cfg["crop"].get("center") or [])
        self.subject = set(cfg["crop"].get("subject") or [])
        self.subject_args = {k: cfg["crop"][k] for k in ("subject_threshold", "subject_margin", "subject_sizes") if k in cfg["crop"]}
        self._subject_boxes: dict[Path, tuple | None] = {}
        self.sprite_size = int(cfg["sprite_size"])
        self.exclude = read_exclude(cfg.get("exclude"))
        self._sizes: dict[Path, tuple[int, int]] = {}
        self.adjust = {cls: dict(values or {}) for cls, values in (cfg.get("adjust") or {}).items()}
        self.rows = {cls for cls, values in self.adjust.items() if values.get("rows")}
        self._rows: dict[Path, list[str]] = {}

    def row_info(self, cls: str, path: Path) -> list[str]:
        """Reihenmuster jedes Ausschnitts eines Bildes (Raster-Snap ohne Palette), einmal je Bild berechnet."""
        if path not in self._rows:
            with Image.open(path) as image:
                image.load()
                self._rows[path] = [row_pattern(make_sprite(image, Crop(cls, path, i, box), self.sprite_size))[0]
                                    for i, box in enumerate(self.boxes(cls)(path))]
        return self._rows[path]

    def turned(self, crop: Crop) -> bool:
        """Ausschnitt mit waagerechten Reihen, der um 90° gedreht wird."""
        return crop.cls in self.rows and self.row_info(crop.cls, crop.source)[crop.index] == "waagerecht"

    def adjusted(self, crop: Crop, sprite: np.ndarray) -> np.ndarray:
        if self.turned(crop):
            sprite = np.ascontiguousarray(np.rot90(sprite))
        values = self.adjust.get(crop.cls) or {}
        if "chroma_knee" in values:
            sprite = compress_chroma(sprite, float(values["chroma_knee"]), float(values.get("chroma_slope", 0.5)))
        return sprite

    def images(self, cls: str) -> tuple[list[Path], int]:
        folder = self.source / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"Quellordner fehlt: {folder}")
        all_images = sorted(folder.glob("*.png"))
        kept = [p for p in all_images if f"{cls}/{p.name}" not in self.exclude]
        return kept, len(all_images) - len(kept)

    def subject_of(self, path: Path) -> tuple | None:
        if path not in self._subject_boxes:
            with Image.open(path) as image:
                args = {"threshold": float(self.subject_args.get("subject_threshold", 22.0)),
                        "margin": float(self.subject_args.get("subject_margin", 1.2)),
                        "sizes": tuple(self.subject_args.get("subject_sizes", (512, 640, 768, 896, 1024)))}
                self._subject_boxes[path] = subject_box(image, **args)
        return self._subject_boxes[path]

    def boxes(self, cls: str):
        def of(path: Path):
            if cls in self.subject:
                box = self.subject_of(path)
                return [box] if box else []
            if path not in self._sizes:
                with Image.open(path) as image:
                    self._sizes[path] = image.size
            return crop_boxes(*self._sizes[path], self.crop_size, cls in self.center)
        return of

    def select(self, cls: str, n_train: int, n_val: int) -> tuple[list[Crop], list[Crop], dict]:
        images, excluded = self.images(cls)
        without_subject = without_rows = 0
        if cls in self.subject:
            with_subject = [p for p in images if self.subject_of(p)]
            without_subject, images = len(images) - len(with_subject), with_subject
        keep, patterns = None, {}
        if cls in self.rows:
            for path in images:
                for pattern in self.row_info(cls, path):
                    patterns[pattern] = patterns.get(pattern, 0) + 1
            with_rows = [p for p in images if any(k in ROWS_KEEP for k in self.row_info(cls, p))]
            without_rows, images = len(images) - len(with_rows), with_rows
            keep = lambda path, i: self.row_info(cls, path)[i] in ROWS_KEEP
        per_image = 1 if cls in self.center | self.subject else QUADRANTS
        train_images, val_images = split_images(images, per_image, n_train, n_val, self.seed, cls)
        train = pick_crops(train_images, cls, n_train, self.boxes(cls), self.seed, keep)
        val = pick_crops(val_images, cls, n_val, self.boxes(cls), self.seed, keep)
        stats = {"quellbilder": len(images) + excluded + without_subject + without_rows, "aussortiert": excluded,
                 "ohne_motiv": without_subject + without_rows, "train_bilder": len({c.source for c in train}),
                 "val_bilder": len({c.source for c in val})}
        if patterns:
            stats["muster"] = patterns
            stats["ohne_reihen"] = without_rows
            stats["gedreht"] = sum(self.turned(c) for c in train + val)
        return train, val, stats

    def render(self, crops: list[Crop]) -> np.ndarray:
        """Sprites in der Reihenfolge der Ausschnitte. Jedes Quellbild wird nur einmal geladen."""
        out = [None] * len(crops)
        by_source: dict[Path, list[int]] = {}
        for i, crop in enumerate(crops):
            by_source.setdefault(crop.source, []).append(i)
        for path, indices in by_source.items():
            with Image.open(path) as image:
                image.load()
                for i in indices:
                    out[i] = self.adjusted(crops[i], make_sprite(image, crops[i], self.sprite_size))
        return np.stack(out)


def contact_sheet(rows: list[tuple[str, np.ndarray]], path: Path, scale: int = 3, gap: int = 4, label: int = 110) -> None:
    size = rows[0][1].shape[1] * scale
    width = label + max(len(s) for _, s in rows) * (size + gap) + gap
    sheet = Image.new("RGB", (width, len(rows) * (size + gap) + gap), (36, 36, 36))
    draw = ImageDraw.Draw(sheet)
    for r, (text, sprites) in enumerate(rows):
        y = gap + r * (size + gap)
        draw.text((6, y + size // 2 - 5), text, fill=(255, 255, 255))
        for c, sprite in enumerate(sprites):
            sheet.paste(Image.fromarray(sprite).resize((size, size), Image.NEAREST), (label + gap + c * (size + gap), y))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def load_palette(path: Path) -> np.ndarray:
    """Palette aus palettes/<klasse>.json als [K, 3] (uint8)."""
    return np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in json.loads(Path(path).read_text(encoding="utf-8"))],
                    dtype=np.uint8)


def palette_sheet(palettes: dict, path: Path, cell: int = 16) -> None:
    """Je Klasse eine Zeile mit ihren Palettenfarben (zum Ansehen, nicht Teil des Datensatzes)."""
    width = max(len(p.colors) for p in palettes.values()) * cell
    sheet = Image.new("RGB", (width, len(palettes) * cell), (36, 36, 36))
    for r, palette in enumerate(palettes.values()):
        strip = Image.fromarray(palette.colors.reshape(1, -1, 3)).resize((len(palette.colors) * cell, cell), Image.NEAREST)
        sheet.paste(strip, (0, r * cell))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def write_dataset(out_dir: Path, classes: list[str], selected: dict, sprites: dict, palettes: dict, stats: dict, cfg: dict,
                  palette_png: Path = Path("outputs/import/paletten.png"), turned=None) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("train", "val", "levels", "palettes"):
        shutil.rmtree(out_dir / sub, ignore_errors=True)
    rows, train_paths, seen, duplicates = [], {}, set(), {}
    for cls in classes:
        train_paths[cls], duplicates[cls] = [], 0
        for split in ("train", "val"):
            number = 0
            for crop, sprite in zip(selected[cls][split], sprites[cls][split]):
                key = digest(sprite)
                if key in seen:
                    duplicates[cls] += 1
                    continue
                seen.add(key)
                number += 1
                rel = f"{split}/{cls}/{cls}_{number:04d}.png"
                (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(sprite).save(out_dir / rel)
                if split == "train":
                    train_paths[cls].append(f"{cls}/{cls}_{number:04d}.png")
                rows.append({"path": rel, "split": split, "class": cls, "source": f"{cls}/{crop.source.name}",
                             "seed": source_seed(crop.source), "crop": crop.index, "box": " ".join(map(str, crop.box)),
                             "turn": 90 if turned and turned(crop) else 0,
                             "palette_colors": len(palettes[cls].colors), "digest": key})
        (out_dir / "palettes").mkdir(exist_ok=True)  # JSON statt PNG: hexify maskiert jedes PNG im Datensatz
        colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in palettes[cls].colors.tolist()]
        (out_dir / "palettes" / f"{cls}.json").write_text(json.dumps(colors), encoding="utf-8")
    palette_sheet(palettes, palette_png)
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sizes = write_levels(out_dir, train_paths, cfg["levels"], cfg["level_seeds"], cfg["seed"])
    report = render_report(classes, rows, stats, duplicates, palettes, sizes, cfg)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def render_report(classes, rows, stats, duplicates, palettes, sizes, cfg) -> str:
    count = lambda cls, split: sum(1 for r in rows if r["class"] == cls and r["split"] == split)
    shared = cfg.get("palette", "class") == "shared"
    palette_text = (f"eine gemeinsame Palette für alle Klassen mit höchstens {cfg['palette_colors']} Farben" if shared
                    else f"Palette höchstens {cfg['palette_colors']} Farben je Klasse")
    lines = ["# Import-Bericht", "",
             f"Quelle `{cfg['source']}`, Seed {cfg['seed']}, Ausschnitt {cfg['crop']['size']} px, Sprites "
             f"{cfg['sprite_size']}×{cfg['sprite_size']} px, {palette_text}.", "",
             "| Klasse | Quellbilder | aussortiert | ohne Motiv | Bilder Train / Val | Sprites Train / Val | Farben | doppelt |",
             "|---|---|---|---|---|---|---|---|"]
    for cls in classes:
        s = stats[cls]
        lines.append(f"| {cls} | {s['quellbilder']} | {s['aussortiert']} | {s.get('ohne_motiv', 0)} | {s['train_bilder']} / {s['val_bilder']} | "
                     f"{count(cls, 'train')} / {count(cls, 'val')} | {len(palettes[cls].colors)} | {duplicates[cls]} |")
    palette_note = ("Die gemeinsame Palette stammt nur aus den Trainingssprites aller Klassen, jede Klasse mit gleich vielen "
                    "Sprites, und steht für jede Klasse in `palettes/<klasse>.json`. Die Spalte Farben nennt die Palette, "
                    "benutzt wird je Klasse ein Teil davon" if shared else
                    "Die Palette jeder Klasse stammt nur aus den Trainingssprites (`palettes/<klasse>.json`)")
    lines += ["", f"Train und Val sind nach Quellbild getrennt. {palette_note} (als Bild `outputs/import/paletten.png`).", ""]
    for cls in classes:
        values = (cfg.get("adjust") or {}).get(cls) or {}
        notes = []
        if "muster" in stats[cls]:
            m = stats[cls]["muster"]
            notes.append(f"nur senkrechte Reihen. Ausschnitte der Quellbilder: senkrecht {m.get('senkrecht', 0)}, "
                         f"waagerecht und sauber {m.get('waagerecht', 0)} (um 90° gedreht, Spalte `turn` in manifest.csv, "
                         f"im Datensatz {stats[cls]['gedreht']}), Büschel im Gitter {m.get('gitter', 0)} und ohne klares "
                         f"Muster {m.get('unklar', 0)} (beide weggelassen). {stats[cls]['ohne_reihen']} Bilder ohne "
                         f"passenden Ausschnitt stehen in der Spalte ohne Motiv")
        if "chroma_knee" in values:
            notes.append(f"Sättigung (CIELAB-Chroma) über {values['chroma_knee']} gestaucht auf "
                         f"{float(values.get('chroma_slope', 0.5)):.0%} des Überschusses, vor der Palette")
        if notes:
            lines.append(f"Anpassung {cls}: " + "; ".join(notes) + ".")
            lines.append("")
    lines += ["Erzeugung der Quellbilder:", ""]
    for info in generation_info(Path(cfg["source"])):
        lines.append("- " + ", ".join(f"{k} {v}" for k, v in info.items() if v is not None))
    lines += ["", "Lizenzen von Checkpoint und LoRA der Erzeugung gelten für die Bilder und sind noch zu prüfen.", "",
              "Datenstufen (Sprites insgesamt über alle Klassen):", ""]
    lines += [f"- {level} %, Seed {seed}: {size}" for (level, seed), size in sorted(sizes.items())]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/import.yaml"))
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--source", type=Path, help="Quellordner mit je einem Unterordner pro Klasse")
    ap.add_argument("--out", type=Path, help="Ausgabeordner, Standard output_dir aus import.yaml")
    ap.add_argument("--classes", nargs="+", help="nur diese Klassen, Standard classes aus import.yaml oder data.yaml")
    ap.add_argument("--train", type=int, help="Trainingssprites je Klasse")
    ap.add_argument("--val", type=int, help="Validierungssprites je Klasse")
    ap.add_argument("--palette-colors", type=int, help="Farben der Palette (shared: insgesamt, class: je Klasse)")
    ap.add_argument("--palette", choices=["shared", "class"], help="eine Palette für alle Klassen oder je Klasse eine")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--preview", nargs="?", type=int, const=12, metavar="N", help="Kontaktbogen mit N Sprites je Klasse, ohne Datensatz")
    ap.add_argument("--sheet", type=Path, default=Path("outputs/import/kontaktbogen.png"),
                    help="Kontaktbogen von --preview, daneben landet paletten.png")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    cfg = load_config(args.config)
    for key, value in (("source", args.source), ("seed", args.seed), ("palette_colors", args.palette_colors),
                       ("palette", args.palette)):
        if value is not None:
            cfg[key] = str(value) if key == "source" else value
    classes = args.classes or cfg.get("classes") or list(load_config(args.data_config)["classes"])
    n_train = args.train or int(cfg["per_class"]["train"])
    n_val = args.val or int(cfg["per_class"]["val"])
    importer = Importer(cfg, classes)

    mode, colors, seed = cfg.get("palette", "class"), int(cfg["palette_colors"]), int(cfg["seed"])
    try:
        if args.preview:
            raw = {cls: importer.render(importer.select(cls, args.preview, 1)[0]) for cls in classes}
            palettes = class_palettes(raw, mode, colors, seed)
            rows = [row for cls in classes for row in ((f"{cls}: roh", raw[cls]),
                                                       (f"{cls}: Palette", palettes[cls].snap(raw[cls])))]
            contact_sheet(rows, args.sheet)
            print(f"Kontaktbogen: {args.sheet} (je Klasse Raster-Snap und nach Palette-Snap, Palette nur aus diesen Beispielen)")
            return 0

        selected, raw, stats = {}, {}, {}
        for cls in classes:
            train, val, stats[cls] = importer.select(cls, n_train, n_val)
            selected[cls] = {"train": train, "val": val}
            raw[cls] = {"train": importer.render(train), "val": importer.render(val)}
        palettes = class_palettes({cls: r["train"] for cls, r in raw.items()}, mode, colors, seed)
        sprites = {cls: {split: palettes[cls].snap(images) for split, images in r.items()} for cls, r in raw.items()}
        for cls in classes:
            used = len(unique_colors(np.concatenate(list(sprites[cls].values()))))
            print(f"{cls}: {len(selected[cls]['train'])} Train, {len(selected[cls]['val'])} Val, {used} von "
                  f"{len(palettes[cls].colors)} Palettenfarben benutzt")
            if "muster" in stats[cls]:
                print(f"{cls}: Reihenmuster der Ausschnitte {stats[cls]['muster']}, im Datensatz {stats[cls]['gedreht']} "
                      f"gedreht, {stats[cls]['ohne_reihen']} Bilder ohne passenden Ausschnitt")
        if mode == "shared":
            print(f"Gemeinsame Palette für alle Klassen: {len(palettes[classes[0]].colors)} Farben")
    except (NotEnoughImages, FileNotFoundError, ValueError) as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 3
    out_dir = args.out or Path(cfg["output_dir"])
    print(write_dataset(out_dir, classes, selected, sprites, palettes, stats, cfg, args.sheet.with_name("paletten.png"),
                        importer.turned))
    print(f"Datensatz: {out_dir}\nWeiter mit: hexify --input {out_dir} --output {out_dir}_hex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
