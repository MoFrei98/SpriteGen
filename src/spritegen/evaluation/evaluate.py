"""Wertet erzeugte Sprites eines Laufs aus und schreibt die Messwerte in results.csv (Langformat für `plot-results`).

Aufruf:
    evaluate --run gan-001                 neueste erzeugte Sprites (nach `generate`), mit KID
    evaluate --run lora-001 --step 3000 --no-kid
    evaluate --run lora-001 --all          alle erzeugten Snapshots (Verlauf über das Training), Inception nur einmal geladen
    evaluate --floor                       KID-Rauschboden der Waben: echte Validierungssprites gegen die Referenz
    evaluate --floor --shape square --reference data/composed/train --validation data/composed/val

Form (Quadrat oder Wabe), Referenz und Hintergrund stehen in der Konfiguration des Laufs. Bei Waben zählen nur Pixel
innerhalb der Wabe, die Referenz der Wiese hat Spiegelungen und 180°-Drehung statt aller 90°-Drehungen, und der Naht-Score
vergleicht die Pixel beiderseits der Wabenkanten statt der Bildränder.

Gemessen wird auf den palettengesnappten Sprites (`snap/`, so landen sie im Spiel), je Klasse und gepoolt:
    kid                 KID gegen die Referenz (volles Trainingsset, bei Wiese mit Spiegelungen und Drehungen);
                        gepoolt mit gleich vielen Referenzbildern je Klasse
    kid_low, kid_high   95-%-Bootstrap-Intervall des KID (Unsicherheit durch die endliche Zahl an Bildern dieses Laufs)
    kid_over_floor      KID minus Rauschboden desselben Datensatzes (kid_rauschboden_<daten>.csv neben results.csv);
                        nur so sind Läufe auf verschiedenen Datensätzen vergleichbar
    fd                  Fréchet-Abstand auf denselben Inception-Merkmalen (wie FID), sekundäre Metrik. Immer bei 200
                        erzeugten Bildern je Klasse (gepoolt 800, Mittel aus 5 Ziehungen), weil die FD stark von der
                        Bildzahl abhängt; so sind Tuning, Versuchsplan und Rauschboden vergleichbar
    fd_over_floor       fd minus Rauschboden, wie kid_over_floor
    diversity           mittlerer Abstand zweier Sprites im Inception-Merkmalsraum relativ zu echten (1 = so vielfältig)
    palette_dist_raw    Farbabstand der Rohausgabe zur Referenzpalette (CIELAB), LoRA bei 512 px
    palette_dist_post   dasselbe nach dem Raster-Snap auf 64 px, vor dem Palette-Snap (danach ist er per Konstruktion 0)
    grid_fidelity       Pixelraster-Treue der 512-px-Rohausgabe (1 = jeder 8×8-Block einfarbig), nur LoRA
    dup_rate            Anteil exakter Duplikate unter den erzeugten Sprites
    copy_rate           Anteil erzeugter Sprites, die einem Referenzsprite exakt entsprechen
    seam_score          Farbabstand an den Kanten zufälliger Nachbarn relativ zu echten Sprites (1 = wie echt)
    unusable            1, wenn die Duplikatrate über 20 % liegt (Forschungsdesign); gepoolt 1, wenn eine Klasse es ist.
                        Sichtbarer Kollaps ohne exakte Duplikate bleibt Sichtprüfung (Hinweis bei geringer Diversität)
    gpu_hours, vram_peak_gb, trainable_params, latency_ms     Aufwand, nur beim Endstand des Trainings
    step_ms, game_share Median-Zeit je Trainingsschritt und Anteil der Trainingszeit mit laufendem Spiel (Laufprotokoll)

Die Spalte `data` nennt den Datensatz (Ordner über train/, z. B. sdxl3_hex).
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
from spritegen.training import protocol as protocol_module
from spritegen.training.common import pick_device
from spritegen.training.runner import RunDir, RunState
from spritegen.utils.config import load_config
from spritegen.utils.paths import project_path, runs_dir

COLUMNS = ["model", "data_level", "seed", "class", "metric", "value", "step", "run", "snapshot_step", "shape", "data"]
POOLED = "pooled"
UNUSABLE_DUP_RATE = 0.2  # Forschungsdesign: ab hier gilt ein Lauf als unbrauchbar
LOW_DIVERSITY = 0.5  # darunter Hinweis auf Sichtprüfung (Kollaps ohne exakte Duplikate)


def dataset_name(root: str | Path) -> str:
    """Name des Datensatzes: der Ordner über train/ bzw. val/ (`data/sdxl3_hex/train` wird `sdxl3_hex`)."""
    path = Path(root)
    return path.parent.name if path.name in ("train", "val", "test") else path.name


def floor_file(results: Path, data: str) -> Path:
    return Path(results).parent / f"kid_rauschboden_{data}.csv"


def load_floor(path: Path) -> dict[str, dict[str, float]] | None:
    """Rauschboden je Metrik (kid, fd) und Klasse aus einer Datei von `evaluate --floor`, None ohne Datei.
    Ältere Dateien haben nur den KID."""
    if not Path(path).is_file():
        return None
    floor = pd.read_csv(path)
    return {metric: dict(zip(floor["class"], floor[metric].astype(float))) for metric in ("kid", "fd") if metric in floor}


def step_timing(log: Path) -> float | None:
    """Median der Zeit je Trainingsschritt in ms aus log.csv (robust gegen kurze Störungen)."""
    if not Path(log).is_file():
        return None
    frame = pd.read_csv(log, usecols=["step", "train_seconds"])
    rate = (frame["train_seconds"].diff() / frame["step"].diff()).dropna()
    rate = rate[rate > 0]
    return float(rate.median() * 1000) if len(rate) else None


def data_level(cfg: dict) -> int:
    """Datenstufe in Prozent aus dem Namen der Dateiliste (`train_l050_s1.txt`), ohne Liste 100."""
    file_list = (cfg.get("data") or {}).get("file_list")
    match = re.search(r"_l(\d+)_s\d+", Path(file_list).name) if file_list else None
    return int(match.group(1)) if match else 100


def generated_folders(run: RunDir) -> list[Path]:
    return sorted(p for p in (run.path / "generated").glob("step_*") if (p / "meta.json").is_file())


def newest_generated(run: RunDir, step: int | None) -> Path:
    found = generated_folders(run)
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
                 extractor: kid_module.Extractor | None = None, floor: dict[str, dict[str, float]] | None = None,
                 bootstrap: int = 1000, cache: dict | None = None, folder: Path | None = None) -> tuple[list[dict], dict]:
    """Misst einen Snapshot. `cache` (ein leeres dict, über mehrere Aufrufe weitergereicht) hält Referenz, Paletten und
    Referenzmerkmale, damit mehrere Snapshots desselben Laufs sie nur einmal berechnen. `bootstrap` 0 lässt das
    KID-Intervall aus, `floor` (Rauschboden je Metrik und Klasse, siehe `load_floor`) ergibt kid_over_floor und fd_over_floor."""
    state = RunState.load(run.state)
    cfg = yaml.safe_load(run.config.read_text(encoding="utf-8"))
    folder = folder or newest_generated(run, step)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    classes, snap_step = meta["classes"], int(meta["step"])
    final = snap_step == state.total_steps

    shape = (cfg.get("data") or {}).get("shape", "square")
    reference_dir = Path(reference_dir) if reference_dir else project_path(cfg["data"]["root"])
    data = dataset_name(cfg["data"]["root"])
    generated = {cls: load_sprites(folder / "snap" / cls) for cls in classes}
    raster = {cls: load_sprites(folder / "roh" / cls) for cls in classes}
    mask = sprite_mask(shape, generated[classes[0]].shape[1])
    cache = {} if cache is None else cache
    key = (str(reference_dir), tuple(classes), shape)
    if cache.get("key") != key:
        extractor_kept = cache.get("extractor")
        cache.clear()
        cache.update(key=key, extractor=extractor_kept)
        cache["reference"] = load_reference(reference_dir, classes, augment_classes, shape)
        cache["palettes"] = reference_palettes(reference_dir, classes, mask)
        cache["digests"] = {cls: {metrics.digest(i) for i in cache["reference"][cls]} for cls in classes}
    reference, palettes, digests = cache["reference"], cache["palettes"], cache["digests"]

    values: dict[str, dict[str, float]] = {cls: {} for cls in [*classes, POOLED]}
    grid = meta.get("grid_fidelity") or {}
    for cls in classes:
        v = values[cls]
        v["palette_dist_raw"] = meta["palette_dist_raw"][cls]
        v["palette_dist_post"] = float(np.mean([palettes[cls].distance(i, mask=mask) for i in raster[cls]]))
        if cls in grid:
            v["grid_fidelity"] = float(grid[cls])
        v["dup_rate"] = metrics.duplicate_rate(generated[cls])
        v["copy_rate"] = metrics.copy_rate(generated[cls], digests[cls])
        v["seam_score"] = metrics.seam_score(generated[cls], reference[cls], seam_pairs, shape=shape)
        v["unusable"] = float(v["dup_rate"] > UNUSABLE_DUP_RATE)
    all_generated = np.concatenate([generated[c] for c in classes])
    all_reference = np.concatenate(list(balanced(reference).values()))
    pooled = values[POOLED]
    pooled["palette_dist_raw"] = float(np.mean([values[c]["palette_dist_raw"] for c in classes]))
    pooled["palette_dist_post"] = float(np.mean([values[c]["palette_dist_post"] for c in classes]))
    if grid:
        pooled["grid_fidelity"] = float(np.mean([values[c]["grid_fidelity"] for c in classes]))
    pooled["dup_rate"] = metrics.duplicate_rate(all_generated)
    pooled["copy_rate"] = metrics.copy_rate(all_generated, set().union(*digests.values()))
    pooled["seam_score"] = metrics.seam_score(all_generated, all_reference, seam_pairs, shape=shape)
    pooled["unusable"] = float(max(values[c]["unusable"] for c in classes))

    if with_kid:
        extractor = extractor or cache.get("extractor") or kid_module.load_inception(device)
        cache["extractor"] = extractor
        features = lambda images: kid_module.extract_features(images, extractor, device)
        if "ref_features" not in cache:
            cache["ref_features"] = {cls: features(reference[cls]) for cls in classes}
            cache["ref_balanced"] = balanced(cache["ref_features"])
        ref_features, ref_balanced = cache["ref_features"], cache["ref_balanced"]
        gen_features = {cls: features(generated[cls]) for cls in classes}
        for cls in classes:
            v = values[cls]
            v["kid"], v["kid_std"] = kid_module.kid(ref_features[cls], gen_features[cls], subsets, subset_size)
            if bootstrap:
                v["kid_low"], v["kid_high"] = kid_module.kid_interval(ref_features[cls], gen_features[cls], bootstrap)
            v["diversity"] = kid_module.diversity(gen_features[cls], ref_features[cls])
            v["fd"] = kid_module.fd_at(ref_features[cls], gen_features[cls])
        real_pooled = np.concatenate(list(ref_balanced.values()))
        gen_pooled = np.concatenate(list(gen_features.values()))
        pooled["kid"], pooled["kid_std"] = kid_module.kid(real_pooled, gen_pooled, subsets, subset_size)
        if bootstrap:
            pooled["kid_low"], pooled["kid_high"] = kid_module.kid_interval(
                real_pooled, gen_pooled, bootstrap, real_groups=class_groups(ref_balanced), generated_groups=class_groups(gen_features))
        pooled["diversity"] = float(np.mean([values[c]["diversity"] for c in classes]))
        pooled["fd"] = kid_module.fd_at(real_pooled, gen_pooled, kid_module.FD_SIZE * len(classes), groups=class_groups(gen_features))
        for metric, by_class in (floor or {}).items():
            for cls in [*classes, POOLED]:
                if cls in by_class:
                    values[cls][f"{metric}_over_floor"] = values[cls][metric] - by_class[cls]

    model, level, seed = state.task, data_level(cfg), int(cfg["train"]["seed"])
    rows = []

    def add(cls: str, metric: str, value: float | None, final_only: bool = False) -> None:
        if (final_only and not final) or value is None:
            return
        rows.append({"model": model, "data_level": level, "seed": seed, "class": cls, "metric": metric, "value": value,
                     "step": np.nan if final else snap_step, "run": run.path.name, "snapshot_step": snap_step, "shape": shape,
                     "data": data})

    for cls, metric_values in values.items():
        for metric, value in metric_values.items():
            add(cls, metric, value)
    record = protocol_module.summarize(protocol_module.load(run.protocol))
    add(POOLED, "gpu_hours", state.train_seconds / 3600, final_only=True)
    add(POOLED, "vram_peak_gb", state.vram_peak_gb, final_only=True)
    add(POOLED, "trainable_params", float(state.params.get("trainable", 0)), final_only=True)
    add(POOLED, "latency_ms", float(meta["latency_ms"]), final_only=True)
    add(POOLED, "step_ms", step_timing(run.log), final_only=True)
    if record["sessions"]:
        share = min(1.0, record["game_seconds"] / state.train_seconds) if state.train_seconds else 0.0
        add(POOLED, "game_share", share, final_only=True)
    summary = {"model": model, "run": run.path.name, "step": snap_step, "final": final, "classes": classes, "values": values, "shape": shape,
               "palette_sizes": {cls: len(palettes[cls]) for cls in classes}, "per_class": len(generated[classes[0]]),
               "data": data, "floor": floor is not None, "protocol": record}
    return rows, summary


def class_groups(by_class: dict[str, np.ndarray]) -> np.ndarray:
    """Klassenindex je Zeile der zusammengefügten Merkmale (für das Bootstrap je Klasse)."""
    return np.concatenate([np.full(len(values), i) for i, values in enumerate(by_class.values())])


def evaluate_floor(reference_dir: Path, val_dir: Path, classes: list[str], augment_classes: list[str], device: torch.device,
                   subsets: int = 100, subset_size: int = 250, extractor: kid_module.Extractor | None = None,
                   shape: str = "square", bootstrap: int = 1000) -> pd.DataFrame:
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
        low, high = kid_module.kid_interval(ref_features[cls], val_features[cls], bootstrap) if bootstrap else (np.nan, np.nan)
        fd = kid_module.fd_at(ref_features[cls], val_features[cls])
        rows.append({"class": cls, "kid": value, "kid_std": spread, "kid_low": low, "kid_high": high, "fd": fd,
                     "reference": len(reference[cls]), "validation": len(validation[cls])})
    ref_balanced, val_balanced = balanced(ref_features), balanced(val_features)
    real, val = np.concatenate(list(ref_balanced.values())), np.concatenate(list(val_balanced.values()))
    value, spread = kid_module.kid(real, val, subsets, subset_size)
    low, high = (kid_module.kid_interval(real, val, bootstrap, real_groups=class_groups(ref_balanced),
                                         generated_groups=class_groups(val_balanced)) if bootstrap else (np.nan, np.nan))
    fd = kid_module.fd_at(real, val, kid_module.FD_SIZE * len(classes), groups=class_groups(val_balanced))
    rows.append({"class": POOLED, "kid": value, "kid_std": spread, "kid_low": low, "kid_high": high, "fd": fd,
                 "reference": sum(len(v) for v in reference.values()), "validation": sum(len(v) for v in validation.values())})
    return pd.DataFrame(rows)


def append_results(path: Path, rows: list[dict]) -> None:
    """Hängt Zeilen an results.csv an. Zeilen desselben Laufs und Snapshots werden dabei ersetzt."""
    new = pd.DataFrame(rows, columns=COLUMNS)
    if path.is_file():
        old = pd.read_csv(path)
        old = old.reindex(columns=[*COLUMNS, *(c for c in old.columns if c not in COLUMNS)])
        if {"run", "snapshot_step"} <= set(old.columns):
            key = lambda run, step: (run, None if pd.isna(step) else int(step))
            replaced = {key(r, s) for r, s in zip(new["run"], new["snapshot_step"])}
            old = old[[key(r, s) not in replaced for r, s in zip(old["run"], old["snapshot_step"])]]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)


def render_summary(summary: dict, floor_wanted: bool = True) -> str:
    """Kurzbericht einer Auswertung. floor_wanted=False (--no-floor): kein Hinweis auf einen fehlenden Rauschboden."""
    classes = summary["classes"]
    names = [*classes, POOLED]
    values = summary["values"]
    shown = (("kid", "KID (×1000)", 1000), ("kid_low", "  95-%-Intervall unten", 1000), ("kid_high", "  95-%-Intervall oben", 1000),
             ("kid_over_floor", "KID über Rauschboden (×1000)", 1000), ("fd", "FD (200 je Klasse)", 1),
             ("fd_over_floor", "FD über Rauschboden", 1), ("diversity", "Diversität (1 = wie echt)", 1),
             ("palette_dist_raw", "Palettenabstand roh", 1), ("palette_dist_post", "Palettenabstand nach Raster-Snap", 1),
             ("grid_fidelity", "Pixelraster-Treue roh", 1), ("dup_rate", "Duplikatrate (%)", 100), ("copy_rate", "Kopienrate (%)", 100),
             ("seam_score", "Naht-Score", 1))
    form = "Wabe" if summary["shape"] == "hex" else "Quadrat"
    lines = [f"{summary['run']} ({summary['model']}, {form}, Daten {summary.get('data', '?')}), Schritt {summary['step']}, "
             f"{summary['per_class']} Sprites je Klasse",
             f"{'':<34}" + "".join(f"{n:>10}" for n in names)]
    for key, label, factor in shown:
        if not any(key in values[n] for n in names):
            continue
        cells = (f"{values[n][key] * factor:>10.2f}" if key in values[n] else f"{'':>10}" for n in names)
        lines.append(f"{label:<34}" + "".join(cells))
    lines.append(f"{'Palettengröße':<34}" + "".join(f"{summary['palette_sizes'].get(n, ''):>10}" for n in names))
    if floor_wanted and "kid" in values[POOLED] and not summary.get("floor"):
        lines.append(f"Kein Rauschboden für {summary.get('data')}: `evaluate --floor --reference data/{summary.get('data')}/train` "
                     "rechnen, dann erneut auswerten (für kid_over_floor und fd_over_floor).")
    bad = [n for n in classes if values[n].get("unusable")]
    if bad:
        lines.append(f"UNBRAUCHBAR nach Forschungsdesign (Duplikatrate über {UNUSABLE_DUP_RATE:.0%}): {', '.join(bad)}")
    low = [n for n in classes if values[n].get("diversity", 1) < LOW_DIVERSITY]
    if low:
        lines.append(f"Geringe Diversität (unter {LOW_DIVERSITY}): {', '.join(low)}. Sichtprüfung auf Kollaps.")
    record = summary.get("protocol") or {}
    if record.get("sessions"):
        notes = [f"Commit {str(record['commit'])[:8]}" if record.get("commit") else "ohne Git-Stand"]
        if record.get("dirty"):
            notes.append("mit nicht eingecheckten Änderungen")
        if record.get("code_changed"):
            notes.append("Code zwischen Sitzungen geändert")
        if record.get("games"):
            notes.append(f"Spiele liefen ({', '.join(record['games'])}, {record['game_seconds'] / 60:.0f} min): GPU-Zeit gestört")
        lines.append("Protokoll: " + ", ".join(notes))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="Name des Laufs (nicht nötig mit --floor)")
    ap.add_argument("--floor", action="store_true", help="KID-Rauschboden aus echten Validierungssprites berechnen")
    ap.add_argument("--validation", type=Path, help="Validierungssprites je Klasse für --floor, Standard neben --reference")
    ap.add_argument("--shape", choices=("square", "hex"), default="hex", help="Form der Sprites für --floor")
    ap.add_argument("--floor-out", type=Path, help="Zieldatei für --floor, Standard outputs/results/kid_rauschboden_<Form>.csv")
    ap.add_argument("--classes", nargs="+", help="Klassen für --floor, Standard aus --data-config (z. B. Composer-Daten ohne Haus)")
    ap.add_argument("--step", type=int, nargs="+", help="Snapshot-Schritt(e) der erzeugten Sprites, Standard der neueste")
    ap.add_argument("--all", action="store_true", help="alle erzeugten Snapshots des Laufs")
    ap.add_argument("--folder", type=Path, help="Ordner erzeugter Sprites (von `generate --out`) statt --step")
    ap.add_argument("--label", help="Name in der Spalte run statt des Laufnamens, z. B. für Erzeugungsvarianten "
                                    "desselben Snapshots (Zeilen mit demselben Namen und Schritt werden ersetzt)")
    ap.add_argument("--reference", type=Path, help="Referenzsprites je Klasse, Standard der Trainingsordner des Laufs")
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--results", type=Path, default=Path("outputs/results/results.csv"))
    ap.add_argument("--no-kid", action="store_true", help="KID auslassen (braucht die Inception-Gewichte)")
    ap.add_argument("--subsets", type=int, default=100, help="Teilstichproben für KID")
    ap.add_argument("--subset-size", type=int, default=250, help="Größe einer Teilstichprobe für KID")
    ap.add_argument("--bootstrap", type=int, default=1000, help="Ziehungen für das KID-Intervall, 0 lässt es aus")
    ap.add_argument("--floor-file", type=Path, help="Rauschboden für kid_over_floor, Standard kid_rauschboden_<daten>.csv neben --results")
    ap.add_argument("--no-floor", action="store_true", help="ohne Abstand zum Rauschboden (z. B. bei Referenz val im Tuning)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    if args.floor:
        data = load_config(args.data_config)
        reference = args.reference or Path("data/sdxl3_hex/train" if args.shape == "hex" else "data/sdxl3/train")
        validation = args.validation or reference.parent / "val"
        floor_out = args.floor_out or floor_file(args.results, dataset_name(reference))
        try:
            floor = evaluate_floor(project_path(reference), project_path(validation), list(args.classes or data["classes"]),
                                   list(data.get("augment_classes", [])), pick_device(args.device), args.subsets, args.subset_size,
                                   shape=args.shape, bootstrap=args.bootstrap)
        except (FileNotFoundError, kid_module.InceptionNotAvailable) as error:
            print(f"FEHLER {error}", file=sys.stderr)
            return 3
        floor_out.parent.mkdir(parents=True, exist_ok=True)
        floor.to_csv(floor_out, index=False)
        shown = floor.assign(**{c: floor[c] * 1000 for c in ("kid", "kid_std", "kid_low", "kid_high")})
        print(f"Rauschboden ({'Waben' if args.shape == 'hex' else 'Quadrate'}), echte Validierungssprites gegen die Referenz. "
              "KID ×1000, FD bei 200 Bildern je Klasse:")
        print(shown.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"Datei: {floor_out}")
        return 0
    if not args.run:
        print("--run NAME angeben (oder --floor).", file=sys.stderr)
        return 2
    if args.folder and (args.step or args.all):
        print("--folder geht nicht zusammen mit --step oder --all.", file=sys.stderr)
        return 2
    run = RunDir((args.runs_dir or runs_dir()) / args.run)
    if not run.state.exists():
        print(f"Lauf {args.run} nicht gefunden in {run.path.parent}", file=sys.stderr)
        return 2
    augment = list(load_config(args.data_config).get("augment_classes", []))
    cfg = yaml.safe_load(run.config.read_text(encoding="utf-8"))
    floor_path = args.floor_file or floor_file(args.results, dataset_name(cfg["data"]["root"]))
    floor = None if args.no_floor else load_floor(floor_path)
    try:
        if args.folder:
            folders = [project_path(args.folder)]
            if not (folders[0] / "meta.json").is_file():
                raise FileNotFoundError(f"{folders[0]} enthält keine erzeugten Sprites (meta.json fehlt)")
        elif args.all:
            folders = generated_folders(run)
            if not folders:
                raise FileNotFoundError(f"{run.path.name} hat keine erzeugten Sprites, zuerst `generate --run {run.path.name}` ausführen")
        else:
            folders = [newest_generated(run, step) for step in (args.step or [None])]
        device, cache, written = pick_device(args.device), {}, 0
        for folder in folders:
            rows, summary = evaluate_run(run, None, args.reference, augment, device, args.subsets, args.subset_size,
                                         with_kid=not args.no_kid, floor=floor, bootstrap=args.bootstrap, cache=cache,
                                         folder=folder)
            if args.label:
                rows = [dict(row, run=args.label) for row in rows]
                summary["run"] = args.label
            append_results(args.results, rows)
            written += len(rows)
            print(render_summary(summary, floor_wanted=not args.no_floor) + "\n")
    except (FileNotFoundError, kid_module.InceptionNotAvailable) as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 3
    print(f"{written} Messwerte in {args.results}" + (f", Rauschboden aus {floor_path}" if floor else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
