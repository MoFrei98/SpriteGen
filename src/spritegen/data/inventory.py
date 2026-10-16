"""Inventur der Rohdaten: Sheets in Tiles schneiden, exakte Duplikate entfernen,
Tiles und Farben pro Klasse zählen und die Entscheidungsregel aus dem Forschungsdesign anwenden."""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from spritegen.utils.config import load_config


@dataclass
class TileRecord:
    pack: str
    sheet: str
    index: int
    row: int
    col: int
    cls: str
    digest: str
    sym_digest: str
    fully_opaque: bool
    colors: frozenset
    image: Image.Image = field(repr=False)


@dataclass
class PackStats:
    name: str
    license: str
    source: str
    credits: str = ""
    tile_sizes: set = field(default_factory=set)
    cut: int = 0
    empty: int = 0
    unassigned: int = 0
    warnings: list = field(default_factory=list)


@dataclass
class ClassStats:
    cut: int
    distinct: int
    distinct_sym: int
    fully_opaque: int
    colors: int


def parse_indices(spec, count: int) -> set[int]:
    """'all' oder eine Liste wie '0-2,12,14-16' (zeilenweise ab 0)."""
    if spec == "all":
        return set(range(count))
    indices = set()
    for part in str(spec).split(","):
        part = part.strip()
        if part:
            low, _, high = part.partition("-")
            indices.update(range(int(low), int(high or low) + 1))
    outside = sorted(i for i in indices if not 0 <= i < count)
    if outside:
        raise ValueError(f"Tile-Indizes außerhalb des Sheets (0-{count - 1}): {outside}")
    return indices


def assign_classes(spec: dict, count: int) -> dict[int, str]:
    assignment = {}
    for cls, indices in spec.items():
        for index in parse_indices(indices, count):
            if index in assignment:
                raise ValueError(f"Tile {index} ist den Klassen {assignment[index]} und {cls} zugeordnet")
            assignment[index] = cls
    return assignment


GREEN_MARGIN = 8
GREEN_SATURATION = 0.2
DARK_LEVEL = 50


def green_fraction(array: np.ndarray) -> float:
    """Anteil kräftig grüner Pixel (Gras, Laub) unter den sichtbaren, nicht fast schwarzen Pixeln.

    Graugrün (Steinboden) zählt nicht als grün, Schatten- und Umrisspixel bleiben außen vor.
    """
    visible = array[array[..., 3] > 0][:, :3].astype(np.int16)
    lit = visible[visible.max(axis=1) >= DARK_LEVEL] if len(visible) else visible
    if not len(lit):
        return 0.0
    r, g, b = lit[:, 0], lit[:, 1], lit[:, 2]
    green = (g - np.maximum(r, b) >= GREEN_MARGIN) & (g - np.minimum(r, b) >= GREEN_SATURATION * g)
    return float(green.mean())


@dataclass
class Rule:
    """Filterregel statt Indexliste: nur ganz deckende und/oder überwiegend grüne Tiles, optional in einem Indexbereich."""

    cls: str
    indices: set[int] | None
    opaque: bool
    min_green: float

    def matches(self, index: int, fully_opaque: bool, green: float) -> bool:
        return (
            (self.indices is None or index in self.indices)
            and (fully_opaque or not self.opaque)
            and green >= self.min_green
        )


def make_rules(spec: dict, count: int) -> list[Rule]:
    return [
        Rule(
            cls,
            parse_indices(rule["indices"], count) if "indices" in rule else None,
            bool(rule.get("opaque", False)),
            float(rule.get("min_green", 0.0)),
        )
        for cls, rule in spec.items()
    ]


def cut_sheet(sheet: Image.Image, tile_size: int, spacing: int = 0, margin: int = 0):
    """Schneidet zeilenweise. Gibt (Tiles, Spaltenzahl, ungenutzter Rest als (Breite, Höhe) in px) zurück."""
    step = tile_size + spacing
    cols = (sheet.width - 2 * margin + spacing) // step
    rows = (sheet.height - 2 * margin + spacing) // step
    if cols < 1 or rows < 1:
        raise ValueError(f"Sheet {sheet.size} ist kleiner als ein Tile ({tile_size} px)")
    tiles = []
    for r in range(rows):
        for c in range(cols):
            left, top = margin + c * step, margin + r * step
            tiles.append(sheet.crop((left, top, left + tile_size, top + tile_size)))
    leftover = (
        sheet.width - 2 * margin - (cols * tile_size + (cols - 1) * spacing),
        sheet.height - 2 * margin - (rows * tile_size + (rows - 1) * spacing),
    )
    return tiles, cols, leftover


def normalized_array(image: Image.Image) -> np.ndarray:
    """RGBA-Array mit auf 0 gesetzten unsichtbaren Pixeln, sonst zählt ihr verstecktes RGB als Unterschied."""
    array = np.array(image.convert("RGBA"))
    array[array[..., 3] == 0] = 0
    return array


def digest(array: np.ndarray) -> str:
    return hashlib.sha1(str(array.shape).encode() + array.tobytes()).hexdigest()[:16]


def symmetric_digest(array: np.ndarray) -> str:
    """Gleich für Tiles, die bis auf Spiegelung und 90°-Drehung identisch sind."""
    return min(
        digest(np.rot90(base, k))
        for base in (array, np.flip(array, axis=1))
        for k in range(4)
    )


def collect(config: dict, raw_dir: Path) -> tuple[list[TileRecord], list[PackStats]]:
    records, packs = [], []
    for pack in config["packs"]:
        stats = PackStats(pack["name"], pack.get("license", "?"), pack.get("source", ""), pack.get("credits", ""))
        for sheet_cfg in pack["sheets"]:
            tile_size = sheet_cfg["tile_size"]
            stats.tile_sizes.add(tile_size)
            with Image.open(raw_dir / sheet_cfg["file"]) as sheet:
                tiles, cols, leftover = cut_sheet(
                    sheet, tile_size, sheet_cfg.get("spacing", 0), sheet_cfg.get("margin", 0)
                )
            if any(leftover):
                stats.warnings.append(
                    f"{sheet_cfg['file']}: {leftover[0]}x{leftover[1]} px Rest am Rand, Schnittparameter prüfen"
                )
            classes = sheet_cfg.get("classes", {})
            assignment = assign_classes({c: s for c, s in classes.items() if not isinstance(s, dict)}, len(tiles))
            rules = make_rules({c: s for c, s in classes.items() if isinstance(s, dict)}, len(tiles))
            for index, tile in enumerate(tiles):
                array = normalized_array(tile)
                alpha = array[..., 3]
                if not alpha.any():
                    stats.empty += 1
                    continue
                stats.cut += 1
                fully_opaque = bool((alpha == 255).all())
                green = green_fraction(array)
                cls = assignment.get(index) or next(
                    (r.cls for r in rules if r.matches(index, fully_opaque, green)), None
                )
                if cls is None:
                    stats.unassigned += 1
                    continue
                rgb = array[alpha > 0][:, :3].astype(np.uint32)
                colors = frozenset(np.unique((rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]).tolist())
                records.append(
                    TileRecord(
                        pack=stats.name,
                        sheet=sheet_cfg["file"],
                        index=index,
                        row=index // cols,
                        col=index % cols,
                        cls=cls,
                        digest=digest(array),
                        sym_digest=symmetric_digest(array),
                        fully_opaque=fully_opaque,
                        colors=colors,
                        image=tile,
                    )
                )
        packs.append(stats)
    return records, packs


def cross_class_duplicates(records: list[TileRecord]) -> int:
    """Anzahl der Bilder, die in mehr als einer Klasse vorkommen (widersprüchliche Labels)."""
    classes = defaultdict(set)
    for r in records:
        classes[r.digest].add(r.cls)
    return sum(1 for c in classes.values() if len(c) > 1)


def summarize(records: list[TileRecord]) -> tuple[dict[str, ClassStats], list[TileRecord]]:
    """Entfernt exakte Duplikate (erstes Vorkommen bleibt, auch über Klassen hinweg) und zählt.

    Ein Bild, das in zwei Klassen gefunden wird, gehört der Klasse des ersten Packs. Sonst würde ein
    klassenkonditioniertes Modell dasselbe Bild mit zwei Labels sehen.
    """
    cut = Counter(r.cls for r in records)
    unique = {}
    for r in records:
        unique.setdefault(r.digest, r)
    by_class = defaultdict(list)
    for r in unique.values():
        by_class[r.cls].append(r)
    stats = {
        cls: ClassStats(
            cut=cut[cls],
            distinct=len(rs),
            distinct_sym=len({r.sym_digest for r in rs}),
            fully_opaque=sum(r.fully_opaque for r in rs),
            colors=len(frozenset().union(*(r.colors for r in rs))),
        )
        for cls, rs in by_class.items()
    }
    return stats, list(unique.values())


def band(distinct: int, thresholds: dict) -> str:
    if distinct >= thresholds["alle_klassen"]:
        return "alle Klassen"
    if distinct >= thresholds["zusammenlegen"]:
        return "zusammenlegen oder streichen"
    return "Datenstufen-Design ändern"


def recommend(stats: dict[str, ClassStats], design_classes: list[str], thresholds: dict) -> str:
    counts = {c: stats[c].distinct if c in stats else 0 for c in design_classes}
    if all(n >= thresholds["alle_klassen"] for n in counts.values()):
        return f"Alle {len(counts)} Klassen beibehalten."
    usable = [c for c, n in counts.items() if n >= thresholds["zusammenlegen"]]
    if len(usable) >= 3:
        return (
            "Klassen zusammenlegen oder streichen, Ziel drei. "
            f"Ausreichend belegt (ab {thresholds['zusammenlegen']}): {', '.join(usable)}."
        )
    return (
        f"Weniger als drei Klassen mit ab {thresholds['zusammenlegen']} verschiedenen Tiles "
        f"({', '.join(usable) or 'keine'}). Datenstufen-Design ändern oder weitere Packs ergänzen (Plan C)."
    )


def render_report(
    packs: list[PackStats],
    stats: dict[str, ClassStats],
    unique: list[TileRecord],
    thresholds: dict,
    design_classes: list[str],
    image_size: int,
    conflicts: int = 0,
) -> str:
    lines = ["# Inventur", "", "## Packs", ""]
    lines += ["| Pack | Lizenz | Kachelgröße | Tiles (nicht leer) | leer | nicht zugeordnet |", "|---|---|---|---|---|---|"]
    for p in packs:
        sizes = ", ".join(f"{s} px" for s in sorted(p.tile_sizes))
        lines.append(f"| {p.name} | {p.license} | {sizes} | {p.cut} | {p.empty} | {p.unassigned} |")
    lines.append("")
    for p in packs:
        for size in sorted(p.tile_sizes):
            if size != image_size:
                how = (
                    f"Hochskalierung x{image_size // size} per Nearest"
                    if image_size % size == 0
                    else "nicht ganzzahlig, das Pixelraster ginge verloren"
                )
                lines.append(f"- {p.name}: Kachelgröße {size} px, Zielgröße {image_size} px ({how})")
        lines += [f"- {p.name}: {w}" for w in p.warnings]
    lines += ["", "## Klassen", ""]
    lines += [
        "| Klasse | im Design | geschnitten | verschieden | davon verschieden bis auf Spiegel/Drehung | volle Kacheln | Farben | Richtwert |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cls in design_classes + sorted(c for c in stats if c not in design_classes):
        in_design = "ja" if cls in design_classes else "nein"
        s = stats.get(cls)
        if s is None:
            lines.append(f"| {cls} | {in_design} | 0 | 0 | 0 | - | 0 | {band(0, thresholds)} |")
        else:
            lines.append(
                f"| {cls} | {in_design} | {s.cut} | {s.distinct} | {s.distinct_sym} "
                f"| {s.fully_opaque / s.distinct:.0%} | {s.colors} | {band(s.distinct, thresholds)} |"
            )
    total_colors = len(frozenset().union(*(r.colors for r in unique))) if unique else 0
    lines += [
        "",
        "volle Kacheln: Anteil der verschiedenen Tiles ohne transparente Pixel, der Rest sind Freisteller oder Randstücke.",
        "",
        f"Farben über alle zugeordneten Tiles: {total_colors}. Gleiche Bilder in mehreren Klassen: {conflicts}, "
        "sie wurden jeweils der Klasse des ersten Packs zugeordnet.",
        "",
        "## Herkunft der verschiedenen Tiles",
        "",
        "Ein Tile, das in mehreren Packs vorkommt, wird dem ersten Pack in der Reihenfolge von inventory.yaml zugerechnet.",
        "",
        "| Klasse | Pack | Tiles |",
        "|---|---|---|",
    ]
    origin = Counter((r.cls, r.pack) for r in unique)
    lines += [f"| {cls} | {pack} | {n} |" for (cls, pack), n in sorted(origin.items())]
    lines += [
        "",
        "## Entscheidung",
        "",
        f"Regel aus dem Forschungsdesign (Richtwerte): ab {thresholds['alle_klassen']} verschiedenen Tiles pro Klasse alle Klassen, "
        f"{thresholds['zusammenlegen']} bis {thresholds['alle_klassen']} zusammenlegen oder streichen (Ziel drei), "
        "darunter das Datenstufen-Design ändern.",
        "",
        f"**Ergebnis:** {recommend(stats, design_classes, thresholds)}",
        "",
    ]
    return "\n".join(lines)


def export(unique: list[TileRecord], packs: list[PackStats], processed_dir: Path) -> None:
    """Schreibt die verschiedenen Tiles nach `processed_dir/<klasse>/` und die Herkunft in `manifest.csv`.

    Tiles aus einem früheren Export (laut altem Manifest) werden vorher entfernt, damit keine veralteten Dateien
    im Trainingsordner bleiben. Andere Dateien in den Klassenordnern bleiben unberührt.
    """
    meta = {p.name: p for p in packs}
    old_manifest = processed_dir / "manifest.csv"
    if old_manifest.is_file():
        root = processed_dir.resolve()
        with open(old_manifest, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                stale = (processed_dir / row["path"]).resolve()
                if stale.is_relative_to(root):
                    stale.unlink(missing_ok=True)
    rows = []
    for r in unique:
        name = f"{r.pack}_{Path(r.sheet).stem}_{r.index:04d}.png"
        target = processed_dir / r.cls / name
        target.parent.mkdir(parents=True, exist_ok=True)
        r.image.convert("RGBA").save(target)
        rows.append(
            {
                "path": f"{r.cls}/{name}",
                "class": r.cls,
                "pack": r.pack,
                "sheet": r.sheet,
                "index": r.index,
                "row": r.row,
                "col": r.col,
                "license": meta[r.pack].license,
                "source": meta[r.pack].source,
                "credits": meta[r.pack].credits,
                "digest": r.digest,
            }
        )
    with open(processed_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["path"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/inventory.yaml"))
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--report", type=Path, default=Path("outputs/inventory/inventur.md"))
    ap.add_argument("--export", action="store_true", help="verschiedene Tiles nach processed_dir schreiben")
    args = ap.parse_args()

    config, data_config = load_config(args.config), load_config(args.data_config)
    records, packs = collect(config, Path(data_config["raw_dir"]))
    stats, unique = summarize(records)
    report = render_report(
        packs, stats, unique, config["thresholds"], list(data_config["classes"]), data_config["image_size"],
        conflicts=cross_class_duplicates(records),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")
    print(report)
    print(f"Bericht: {args.report}")
    if args.export:
        export(unique, packs, Path(data_config["processed_dir"]))
        print(f"{len(unique)} Tiles exportiert nach {data_config['processed_dir']} (inkl. manifest.csv)")


if __name__ == "__main__":
    main()
