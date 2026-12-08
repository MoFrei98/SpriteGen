"""Wertet erzeugte Sprites eines Laufs aus und schreibt die Messwerte in results.csv (Langformat für `plot-results`).

Aufruf:
    evaluate --run gan-001                 neueste erzeugte Sprites (nach `generate`), mit KID
    evaluate --run lora-001 --step 3000 --no-kid
    evaluate --floor                       KID-Rauschboden der Waben: echte Validierungssprites gegen die Referenz
    evaluate --floor --shape square --reference data/composed/train --validation data/composed/val

Form (Quadrat oder Wabe), Referenz und Hintergrund stehen in der Konfiguration des Laufs. Bei Waben zählen nur Pixel
innerhalb der Wabe, die Referenz der Wiese hat Spiegelungen und 180°-Drehung statt aller 90°-Drehungen, und der Naht-Score
vergleicht die Pixel beiderseits der Wabenkanten statt der Bildränder.

Gemessen wird auf den palettengesnappten Sprites (`snap/`, so landen sie im Spiel), je Klasse und gepoolt:
    kid                 KID gegen die Referenz (volles Trainingsset, bei Wiese mit Spiegelungen und Drehungen);
                        gepoolt mit gleich vielen Referenzbildern je Klasse
    palette_dist_raw    Farbabstand der Rohausgabe zur Referenzpalette (CIELAB), LoRA bei 512 px
    palette_dist_post   dasselbe nach dem Raster-Snap auf 64 px, vor dem Palette-Snap (danach ist er per Konstruktion 0)
    dup_rate            Anteil exakter Duplikate unter den erzeugten Sprites
    copy_rate           Anteil erzeugter Sprites, die einem Referenzsprite exakt entsprechen
    seam_score          Farbabstand an den Kanten zufälliger Nachbarn relativ zu echten Sprites (1 = wie echt)
    gpu_hours, vram_peak_gb, trainable_params, latency_ms     Aufwand, nur beim Endstand des Trainings
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from spritegen.evaluation import kid as kid_module
from spritegen.evaluation import metrics
from spritegen.data.shape import sprite_mask
from spritegen.evaluation.palette import load_sprites, reference_palettes
from spritegen.training.common import pick_device
from spritegen.training.runner import RunDir, RunState
from spritegen.utils.config import load_config
from spritegen.utils.paths import runs_dir

COLUMNS = ["model", "data_level", "seed", "class", "metric", "value", "step", "run", "snapshot_step", "shape"]
POOLED = "pooled"


def data_level(cfg: dict) -> int:
    """Datenstufe in Prozent aus dem Namen der Dateiliste (`train_l050_s1.txt`), ohne Liste 100."""
    file_list = (cfg.get("data") or {}).get("file_list")
    match = re.search(r"_l(\d+)_s\d+", Path(file_list).name) if file_list else None
    return int(match.group(1)) if match else 100


def newest_generated(run: RunDir, step: int | None) -> Path:
    found = sorted(p for p in (run.path / "generated").glob("step_*") if (p / "meta.json").is_file())
    if step is not None:
        found = [p for p in found if int(p.name.split("_")[1]) == step]
    if not found:
        raise FileNotFoundError(f"{run.path.name} hat keine erzeugten Sprites{'' if step is None else f' für Schritt {step}'}, "
                                f"zuerst `generate --run {run.path.name}` ausführen")
    return found[-1]


def load_reference(reference_dir: Path, classes: list[str], augment_classes: list[str], shape: str = "square") -> dict[str, np.ndarray]:
    """Referenzsprites je Klasse. Bei richtungsneutralen Klassen mit allen formerhaltenden Spiegelungen und Drehungen, wie
    im Training (Quadrat: 8 Varianten, Wabe: 4)."""
    sprites = {}
    for cls in classes:
        images = load_sprites(Path(reference_dir) / cls)
        sprites[cls] = metrics.expand_variants(images, shape) if cls in augment_classes else images
    return sprites


def balanced(by_class: dict[str, np.ndarray], seed: int = 0) -> dict[str, np.ndarray]:
    """Gleich viele Einträge je Klasse (zufällige Auswahl). Gepoolte Werte gewichten so jede Klasse gleich, wie die
    zufällige Ziehung im Spiel und die gleiche Zahl erzeugter Sprites je Klasse, auch wenn die Referenz einer Klasse
    durch Spiegelungen und Drehungen viel größer ist."""
    size = min(len(values) for values in by_class.values())
    rng = np.random.default_rng(seed)
    return {cls: values if len(values) == size else values[np.sort(rng.choice(len(values), size, replace=False))]
            for cls, values in by_class.items()}


def evaluate_run(run: RunDir, step: int | None, reference_dir: Path | None, augment_classes: list[str], device: torch.device,
                 subsets: int = 100, subset_size: int = 250, seam_pairs: int = 2000, with_kid: bool = True,
                 extractor: kid_module.Extractor | None = None) -> tuple[list[dict], dict]:
    state = RunState.load(run.state)
    cfg = yaml.safe_load(run.config.read_text(encoding="utf-8"))
    folder = newest_generated(run, step)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    classes, snap_step = meta["classes"], int(meta["step"])
    final = snap_step == state.total_steps

    shape = (cfg.get("data") or {}).get("shape", "square")
    reference_dir = Path(reference_dir or cfg["data"]["root"])
    generated = {cls: load_sprites(folder / "snap" / cls) for cls in classes}
    raster = {cls: load_sprites(folder / "roh" / cls) for cls in classes}
    mask = sprite_mask(shape, generated[classes[0]].shape[1])
    reference = load_reference(reference_dir, classes, augment_classes, shape)
    palettes = reference_palettes(reference_dir, classes, mask)
    digests = {cls: {metrics.digest(i) for i in reference[cls]} for cls in classes}

    values: dict[str, dict[str, float]] = {cls: {} for cls in [*classes, POOLED]}
    for cls in classes:
        v = values[cls]
        v["palette_dist_raw"] = meta["palette_dist_raw"][cls]
        v["palette_dist_post"] = float(np.mean([palettes[cls].distance(i, mask=mask) for i in raster[cls]]))
        v["dup_rate"] = metrics.duplicate_rate(generated[cls])
        v["copy_rate"] = metrics.copy_rate(generated[cls], digests[cls])
        v["seam_score"] = metrics.seam_score(generated[cls], reference[cls], seam_pairs, shape=shape)
    all_generated = np.concatenate([generated[c] for c in classes])
    all_reference = np.concatenate(list(balanced(reference).values()))
    pooled = values[POOLED]
    pooled["palette_dist_raw"] = float(np.mean([values[c]["palette_dist_raw"] for c in classes]))
    pooled["palette_dist_post"] = float(np.mean([values[c]["palette_dist_post"] for c in classes]))
    pooled["dup_rate"] = metrics.duplicate_rate(all_generated)
    pooled["copy_rate"] = metrics.copy_rate(all_generated, set().union(*digests.values()))
    pooled["seam_score"] = metrics.seam_score(all_generated, all_reference, seam_pairs, shape=shape)

    if with_kid:
        extractor = extractor or kid_module.load_inception(device)
        features = lambda images: kid_module.extract_features(images, extractor, device)
        ref_features = {cls: features(reference[cls]) for cls in classes}
        gen_features = {cls: features(generated[cls]) for cls in classes}
        for cls in classes:
            values[cls]["kid"], values[cls]["kid_std"] = kid_module.kid(ref_features[cls], gen_features[cls], subsets, subset_size)
        pooled["kid"], pooled["kid_std"] = kid_module.kid(np.concatenate(list(balanced(ref_features).values())),
                                                          np.concatenate(list(gen_features.values())), subsets, subset_size)

    model, level, seed = state.task, data_level(cfg), int(cfg["train"]["seed"])
    rows = []

    def add(cls: str, metric: str, value: float, final_only: bool = False) -> None:
        if final_only and not final:
            return
        rows.append({"model": model, "data_level": level, "seed": seed, "class": cls, "metric": metric, "value": value,
                     "step": np.nan if final else snap_step, "run": run.path.name, "snapshot_step": snap_step, "shape": shape})

    for cls, metric_values in values.items():
        for metric, value in metric_values.items():
            add(cls, metric, value)
    add(POOLED, "gpu_hours", state.train_seconds / 3600, final_only=True)
    add(POOLED, "vram_peak_gb", state.vram_peak_gb, final_only=True)
    add(POOLED, "trainable_params", float(state.params.get("trainable", 0)), final_only=True)
    add(POOLED, "latency_ms", float(meta["latency_ms"]), final_only=True)
    summary = {"model": model, "run": run.path.name, "step": snap_step, "final": final, "classes": classes, "values": values, "shape": shape,
               "palette_sizes": {cls: len(palettes[cls]) for cls in classes}, "per_class": len(generated[classes[0]])}
    return rows, summary


def evaluate_floor(reference_dir: Path, val_dir: Path, classes: list[str], augment_classes: list[str], device: torch.device,
                   subsets: int = 100, subset_size: int = 250, extractor: kid_module.Extractor | None = None,
                   shape: str = "square") -> pd.DataFrame:
    """KID echter, im Training nicht gesehener Sprites (Validierungsset) gegen die Referenz, je Klasse und gepoolt.

    Das ist die Untergrenze, die ein perfektes Modell erreichen könnte: KID-Werte erzeugter Sprites sind nur relativ
    dazu zu lesen. Wie bei den Modellen mit gleich vielen Referenzbildern je Klasse im gepoolten Wert.
    """
    extractor = extractor or kid_module.load_inception(device)
    reference = load_reference(reference_dir, classes, augment_classes, shape)
    validation = load_reference(val_dir, classes, augment_classes, shape)
    ref_features = {cls: kid_module.extract_features(reference[cls], extractor, device) for cls in classes}
    val_features = {cls: kid_module.extract_features(validation[cls], extractor, device) for cls in classes}
    rows = []
    for cls in classes:
        value, spread = kid_module.kid(ref_features[cls], val_features[cls], subsets, subset_size)
        rows.append({"class": cls, "kid": value, "kid_std": spread, "reference": len(reference[cls]), "validation": len(validation[cls])})
    value, spread = kid_module.kid(np.concatenate(list(balanced(ref_features).values())),
                                   np.concatenate(list(balanced(val_features).values())), subsets, subset_size)
    rows.append({"class": POOLED, "kid": value, "kid_std": spread, "reference": sum(len(v) for v in reference.values()),
                 "validation": sum(len(v) for v in validation.values())})
    return pd.DataFrame(rows)


def append_results(path: Path, rows: list[dict]) -> None:
    """Hängt Zeilen an results.csv an. Zeilen desselben Laufs und Snapshots werden dabei ersetzt."""
    new = pd.DataFrame(rows, columns=COLUMNS)
    if path.is_file():
        old = pd.read_csv(path)
        if {"run", "snapshot_step"} <= set(old.columns):
            key = lambda run, step: (run, None if pd.isna(step) else int(step))
            replaced = {key(r, s) for r, s in zip(new["run"], new["snapshot_step"])}
            old = old[[key(r, s) not in replaced for r, s in zip(old["run"], old["snapshot_step"])]]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def render_summary(summary: dict) -> str:
    classes = summary["classes"]
    names = [*classes, POOLED]
    shown = (("kid", "KID (×1000)", 1000), ("palette_dist_raw", "Palettenabstand roh", 1), ("palette_dist_post", "Palettenabstand nach Raster-Snap", 1),
             ("dup_rate", "Duplikatrate (%)", 100), ("copy_rate", "Kopienrate (%)", 100), ("seam_score", "Naht-Score", 1))
    form = "Wabe" if summary["shape"] == "hex" else "Quadrat"
    lines = [f"{summary['run']} ({summary['model']}, {form}), Schritt {summary['step']}, {summary['per_class']} Sprites je Klasse",
             f"{'':<34}" + "".join(f"{n:>10}" for n in names)]
    for key, label, factor in shown:
        if key not in summary["values"][classes[0]]:
            continue
        lines.append(f"{label:<34}" + "".join(f"{summary['values'][n][key] * factor:>10.2f}" for n in names))
    lines.append(f"{'Palettengröße':<34}" + "".join(f"{summary['palette_sizes'].get(n, ''):>10}" for n in names))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="Name des Laufs (nicht nötig mit --floor)")
    ap.add_argument("--floor", action="store_true", help="KID-Rauschboden aus echten Validierungssprites berechnen")
    ap.add_argument("--validation", type=Path, help="Validierungssprites je Klasse für --floor, Standard neben --reference")
    ap.add_argument("--shape", choices=("square", "hex"), default="hex", help="Form der Sprites für --floor")
    ap.add_argument("--floor-out", type=Path, help="Zieldatei für --floor, Standard outputs/results/kid_rauschboden_<Form>.csv")
    ap.add_argument("--step", type=int, help="Snapshot-Schritt der erzeugten Sprites, Standard der neueste")
    ap.add_argument("--reference", type=Path, help="Referenzsprites je Klasse, Standard der Trainingsordner des Laufs")
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--results", type=Path, default=Path("outputs/results/results.csv"))
    ap.add_argument("--no-kid", action="store_true", help="KID auslassen (braucht die Inception-Gewichte)")
    ap.add_argument("--subsets", type=int, default=100, help="Teilstichproben für KID")
    ap.add_argument("--subset-size", type=int, default=250, help="Größe einer Teilstichprobe für KID")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    if args.floor:
        data = load_config(args.data_config)
        reference = args.reference or Path("data/sdxl2_hex/train" if args.shape == "hex" else "data/sdxl2/train")
        validation = args.validation or reference.parent / "val"
        floor_out = args.floor_out or Path(f"outputs/results/kid_rauschboden_{args.shape}.csv")
        try:
            floor = evaluate_floor(reference, validation, list(data["classes"]), list(data.get("augment_classes", [])),
                                   pick_device(args.device), args.subsets, args.subset_size, shape=args.shape)
        except (FileNotFoundError, kid_module.InceptionNotAvailable) as error:
            print(f"FEHLER {error}", file=sys.stderr)
            return 3
        floor_out.parent.mkdir(parents=True, exist_ok=True)
        floor.to_csv(floor_out, index=False)
        shown = floor.assign(kid=floor["kid"] * 1000, kid_std=floor["kid_std"] * 1000)
        print(f"KID-Rauschboden (×1000, {'Waben' if args.shape == 'hex' else 'Quadrate'}), echte Validierungssprites gegen die Referenz:")
        print(shown.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"Datei: {floor_out}")
        return 0
    if not args.run:
        print("--run NAME angeben (oder --floor).", file=sys.stderr)
        return 2
    run = RunDir((args.runs_dir or runs_dir()) / args.run)
    if not run.state.exists():
        print(f"Lauf {args.run} nicht gefunden in {run.path.parent}", file=sys.stderr)
        return 2
    augment = list(load_config(args.data_config).get("augment_classes", []))
    try:
        rows, summary = evaluate_run(run, args.step, args.reference, augment, pick_device(args.device), args.subsets,
                                     args.subset_size, with_kid=not args.no_kid)
    except (FileNotFoundError, kid_module.InceptionNotAvailable) as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 3
    append_results(args.results, rows)
    print(render_summary(summary))
    print(f"{len(rows)} Messwerte in {args.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
