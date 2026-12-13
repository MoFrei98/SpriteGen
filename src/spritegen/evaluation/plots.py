"""Diagramme für die Messungen: KID-Lernkurven, Seed-Streuung, Trainingsverlauf, Aufwand, Paletten-Treue,
Klassenwerte, Inventur und Kachelbogen.

Eingabe ist eine Tabelle im Langformat (CSV), eine Zeile pro Messwert:

    model       lora oder gan
    data_level  Datenstufe in Prozent (25, 50, 100)
    seed        Seed des Laufs
    class       Klasse oder "pooled" (über alle Klassen), Standard "pooled"
    metric      kid, kid_over_floor, fd, diversity, palette_dist_raw, palette_dist_post, grid_fidelity, dup_rate,
                copy_rate, seam_score, unusable, gpu_hours, vram_peak_gb, trainable_params, latency_ms, ...
    value       Messwert
    step        Trainingsschritt bei Verlaufswerten, leer beim Endwert des Laufs
    data        Datensatz (optional). Stehen mehrere in der Tabelle, wird nur einer gezeichnet (--data, sonst der neueste)

Neben den Diagrammen entsteht seed_tabelle.csv: Mittel, Standardabweichung, Spannweite und Zahl der Seeds je
Modell, Datenstufe, Klasse und Metrik (Endstände), dazu wie viele Läufe nach Forschungsdesign unbrauchbar sind.

Aufruf:
    plot-results --results outputs/results/results.csv     Diagramme aus echten Messungen
    plot-results --results outputs/results/results.csv --data sdxl3_hex
    plot-results --demo                                    Diagramme aus Demodaten (mit Wasserzeichen)
    plot-results --inventory                               Klassenzahlen der Inventur
    plot-results --tiles data/processed                    Kachelbogen je Klasse
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from PIL import Image

# Validierte Palette: Slot 1 (blau) und Slot 2 (orange) bleiben in jedem Diagramm bei ihrem Modell.
MODELS = {"lora": ("LoRA (SD 1.5)", "#2a78d6"), "gan": ("cDCGAN", "#eb6834")}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
NEUTRAL_BAR = "#2a78d6"

LABELS = {
    "kid": "KID (niedriger ist besser)",
    "kid_over_floor": "KID über Rauschboden (niedriger ist besser)",
    "fd": "FD auf Inception-Merkmalen, 200 je Klasse (niedriger ist besser)",
    "fd_over_floor": "FD über Rauschboden (niedriger ist besser)",
    "diversity": "Diversität relativ zu echten Sprites (1 = gleich)",
    "grid_fidelity": "Pixelraster-Treue der Rohausgabe (1 = sauber)",
    "unusable": "Unbrauchbar (Duplikatrate über 20 %)",
    "fd_dino": "FD mit DINOv2 (niedriger ist besser)",
    "palette_dist_raw": "Farbabstand zur Palette, Rohausgabe (CIELAB)",
    "palette_dist_post": "Farbabstand zur Palette, nach Snap (CIELAB)",
    "dup_rate": "Duplikatrate",
    "copy_rate": "Kopienrate",
    "seam_score": "Naht-Score",
    "gpu_hours": "GPU-Stunden",
    "vram_peak_gb": "VRAM-Peak (GB)",
    "trainable_params": "Trainierte Parameter (Mio.)",
    "latency_ms": "Latenz pro Tile (ms)",
}
REQUIRED = {"model", "data_level", "seed", "metric", "value"}


def _comma(value, _=None) -> str:
    return f"{value:g}".replace(".", ",")


def _num(value: float) -> str:
    """Wert für Beschriftungen ohne wissenschaftliche Schreibweise, mit Dezimalkomma."""
    if abs(value) >= 100:
        return f"{value:,.0f}".replace(",", " ")
    return (f"{value:.1f}" if abs(value) >= 10 else f"{value:.3g}").replace(".", ",")


CLASS_ORDER = ("wiese", "wald", "haus", "feld")


def _figure(width=6.4, height=4.0, ncols=1, nrows=1, demo=False, footnote=None, **kwargs):
    fig = Figure(figsize=(width, height), dpi=200, facecolor=SURFACE, layout="constrained")
    if footnote:
        fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.94))
        fig.text(0.01, 0.012, footnote, fontsize=7, color=MUTED)
    axes = fig.subplots(nrows, ncols, squeeze=False, **kwargs)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=8, length=3)
        ax.xaxis.label.set_color(INK_2)
        ax.yaxis.label.set_color(INK_2)
        ax.yaxis.set_major_formatter(FuncFormatter(_comma))
    if demo:
        fig.text(0.5, 0.5, "DEMO-DATEN", rotation=28, fontsize=44, color=INK, alpha=0.08, ha="center", va="center")
    return fig, axes


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, fontweight="bold", color=INK)


def _legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    if len(labels) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)


def _final(df: pd.DataFrame, metric: str, cls: str = "pooled", level=None) -> pd.DataFrame:
    d = df[(df["metric"] == metric) & (df["class"] == cls) & df["step"].isna()]
    return d if level is None else d[d["data_level"] == level]


def pick_dataset(df: pd.DataFrame, data: str | None = None) -> tuple[pd.DataFrame, str | None]:
    """Nur die Zeilen eines Datensatzes: KID-Werte verschiedener Datensätze sind nicht direkt vergleichbar. Ohne `data`
    der Datensatz der zuletzt angehängten Zeile. Zeilen ohne Angabe (Tabellen ohne Spalte `data`) bleiben dabei."""
    if "data" not in df or df["data"].isna().all():
        return df, None
    known = df["data"].dropna()
    data = data or known.iloc[-1]
    if data not in set(known):
        raise ValueError(f"Datensatz {data} nicht in der Tabelle, vorhanden: {', '.join(sorted(set(known)))}")
    return df[df["data"] == data], data


def seed_table(df: pd.DataFrame) -> pd.DataFrame:
    """Endstände je Modell, Datenstufe, Klasse und Metrik über die Seeds: Mittel, Standardabweichung (n−1), Spannweite,
    Zahl der Seeds und wie viele davon unbrauchbar sind (Forschungsdesign: Mittel und Streuung über Seeds berichten)."""
    final = df[df["step"].isna()]
    keys = [k for k in ("data", "model", "data_level", "class", "metric") if k in final]
    table = final.groupby(keys, dropna=False)["value"].agg(n="count", mean="mean", sd="std", min="min", max="max").reset_index()
    flags = final[final["metric"] == "unusable"]
    if not flags.empty:
        bad = flags.groupby([k for k in keys if k != "metric"], dropna=False)["value"].sum().rename("unusable_runs").reset_index()
        table = table.merge(bad, on=[k for k in keys if k != "metric"], how="left")
    return table


def load_results(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"{path}: Spalten fehlen: {', '.join(sorted(missing))}")
    if "class" not in df:
        df["class"] = "pooled"
    if "step" not in df:
        df["step"] = np.nan
    df["class"] = df["class"].fillna("pooled")
    unknown = set(df["model"]) - set(MODELS)
    if unknown:
        raise ValueError(f"{path}: unbekannte Modelle {sorted(unknown)}, erlaubt: {sorted(MODELS)}")
    return df


def plot_learning_curves(df, metric="kid", cls="pooled", demo=False) -> Figure:
    """Metrik über die Datenstufen: Mittel über die Seeds als Linie, Spannweite und einzelne Seeds dahinter."""
    d = _final(df, metric, cls)
    fig, axes = _figure(demo=demo, footnote="Linie: Mittel der Seeds, Strich: Spannweite, Punkte: einzelne Seeds")
    ax = axes[0, 0]
    levels = sorted(d["data_level"].unique())
    pos = {level: i for i, level in enumerate(levels)}
    for offset, (key, (label, color)) in zip((-0.04, 0.04), MODELS.items()):
        m = d[d["model"] == key]
        if m.empty:
            continue
        g = m.groupby("data_level")["value"].agg(["mean", "min", "max"]).reindex(levels)
        x = np.array([pos[level] for level in g.index]) + offset
        ax.vlines(x, g["min"], g["max"], color=color, lw=1.6, alpha=0.5)
        ax.scatter([pos[v] + offset for v in m["data_level"]], m["value"], s=10, color=color, alpha=0.35, zorder=2)
        ax.plot(x, g["mean"], "-o", color=color, lw=1.8, ms=6, mec=SURFACE, mew=1.5, label=label, zorder=3)
        ax.annotate(label, (x[-1], g["mean"].iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, color=INK_2, va="center")
    ax.set_xticks(range(len(levels)), [f"{level:g} %" for level in levels])
    ax.set_xlim(-0.3, len(levels) - 1 + 0.9)
    ax.set_xlabel("Datenstufe (Anteil der Trainingsdaten)", fontsize=8.5)
    ax.set_ylabel(LABELS.get(metric, metric), fontsize=8.5)
    _title(ax, f"{LABELS.get(metric, metric).split(' (')[0]} über die Datenstufen")
    _legend(ax)
    return fig


def plot_seed_spread(df, metric="kid", level=100, cls="pooled", demo=False) -> Figure:
    """Streuung über die Seeds je Modell (Trainingsstabilität)."""
    d = _final(df, metric, cls, level)
    fig, axes = _figure(width=4.2, height=3.8, demo=demo)
    ax = axes[0, 0]
    rng = np.random.default_rng(0)
    for i, (key, (label, color)) in enumerate(MODELS.items()):
        m = d[d["model"] == key]["value"]
        if m.empty:
            continue
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(m)), m, s=34, color=color, alpha=0.85, ec=SURFACE, lw=1.2, zorder=3)
        ax.hlines(m.mean(), i - 0.22, i + 0.22, color=INK_2, lw=1.4, zorder=4)
        ax.annotate(f"s = {_comma(round(float(m.std(ddof=1)), 4)) if len(m) > 1 else 'n/a'}", (i, m.max()),
                    xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(range(len(MODELS)), [label for label, _ in MODELS.values()])
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.margins(y=0.2)
    ax.set_ylabel(LABELS.get(metric, metric), fontsize=8.5)
    _title(ax, f"Streuung über die Seeds ({level:g} % der Daten)")
    return fig


def plot_training_progress(df, metrics=("kid", "dup_rate"), level=100, cls="pooled", demo=False) -> Figure:
    """Verlauf über die Checkpoints: dünne Linien je Seed, kräftig das Mittel."""
    present = [m for m in metrics if not df[(df["metric"] == m) & df["step"].notna()].empty]
    fig, axes = _figure(width=3.4 * max(len(present), 1), height=3.6, ncols=max(len(present), 1), demo=demo)
    for ax, metric in zip(axes.flat, present):
        d = df[(df["metric"] == metric) & (df["class"] == cls) & df["step"].notna() & (df["data_level"] == level)]
        for key, (label, color) in MODELS.items():
            m = d[d["model"] == key]
            if m.empty:
                continue
            for _, run in m.groupby("seed"):
                run = run.sort_values("step")
                ax.plot(run["step"], run["value"], color=color, lw=0.9, alpha=0.4)
            mean = m.groupby("step")["value"].mean()
            ax.plot(mean.index, mean.values, color=color, lw=2, label=label)
        ax.set_xlabel("Trainingsschritt", fontsize=8.5)
        ax.set_ylabel(LABELS.get(metric, metric), fontsize=8.5)
        _title(ax, LABELS.get(metric, metric).split(" (")[0])
        _legend(ax)
    return fig


# Felder für die Kurven eines laufenden Trainings (log.csv eines Laufs), Spalten die es nicht gibt, entfallen.
RUN_PANELS = (
    ("Verlust", ("loss_d", "loss_g", "loss")),
    ("Ausgabe des Discriminators", ("d_real", "d_fake")),
    ("Norm des Gradienten", ("grad_norm",)),
)
RUN_LABELS = {"loss_d": "Discriminator", "loss_g": "Generator", "d_real": "echte Bilder", "d_fake": "erzeugte Bilder",
              "loss": "Rauschvorhersage (MSE)", "grad_norm": "Norm des Gradienten"}
RUN_COLORS = {"loss_g": MODELS["gan"][1], "d_real": MODELS["gan"][1], "loss_d": INK_2, "d_fake": INK_2,
              "loss": MODELS["lora"][1], "grad_norm": MODELS["lora"][1]}


def plot_run(log: pd.DataFrame, title: str, resumes=(), smooth: int = 10) -> Figure:
    """Verlauf eines Trainingslaufs aus log.csv: Rohwerte blass, gleitender Mittelwert kräftig, Fortsetzungen gestrichelt."""
    metrics = [c for c in log.columns if c not in ("step", "train_seconds")]
    if len(log) < 2 or not metrics:
        raise ValueError("Zu wenige Messpunkte für ein Diagramm (log.csv braucht mindestens zwei Zeilen).")
    panels = [(t, [c for c in cols if c in log]) for t, cols in RUN_PANELS]
    panels = [(t, cols) for t, cols in panels if cols] or [("Messwerte", metrics)]
    lo, hi = log["step"].min(), log["step"].max()
    marks = [s for s in resumes if lo < s < hi]
    note = f"Linie: gleitender Mittelwert über {smooth} Messpunkte, blass: Rohwerte"
    fig, axes = _figure(width=4.6 * len(panels), height=3.8, ncols=len(panels),
                        footnote=note + (", gestrichelt: Fortsetzung nach Pause" if marks else ""))
    fallback = [MODELS["lora"][1], INK_2, MUTED]
    for ax, (panel_title, cols) in zip(axes.flat, panels):
        for i, col in enumerate(cols):
            color = RUN_COLORS.get(col, fallback[i % len(fallback)])
            ax.plot(log["step"], log[col], color=color, lw=0.8, alpha=0.25)
            ax.plot(log["step"], log[col].rolling(smooth, min_periods=1).mean(), color=color, lw=1.8,
                    label=RUN_LABELS.get(col, col))
        for step in marks:
            ax.axvline(step, color=AXIS, lw=0.8, ls="--", zorder=1)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
        ax.set_xlabel("Trainingsschritt", fontsize=8.5)
        _title(ax, panel_title)
        _legend(ax)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    return fig


def plot_cost(df, level=100, demo=False) -> Figure:
    """Aufwand je Modell: jede Größe in einem eigenen Feld mit eigener Achse (keine Doppelachse)."""
    metrics = [m for m in ("gpu_hours", "vram_peak_gb", "trainable_params", "latency_ms")
               if not _final(df, m, level=level).empty]
    fig, axes = _figure(width=2.3 * max(len(metrics), 1), height=3.2, ncols=max(len(metrics), 1), demo=demo)
    for ax, metric in zip(axes.flat, metrics):
        d = _final(df, metric, level=level)
        scale = 1e6 if metric == "trainable_params" else 1
        values = {key: d[d["model"] == key]["value"] / scale for key in MODELS}
        positive = [v for vs in values.values() for v in vs if v > 0]
        use_log = bool(positive) and max(positive) / min(positive) > 30
        for i, (key, (label, color)) in enumerate(MODELS.items()):
            v = values[key]
            if v.empty:
                continue
            ax.scatter([i] * len(v), v, s=30, color=color, ec=SURFACE, lw=1.2, zorder=3)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK_2, lw=1.4, zorder=4)
            ax.annotate(_num(v.mean()), (i + 0.27, v.mean()), fontsize=8, color=INK_2, va="center")
        ax.set_xticks(range(len(MODELS)), [label.split(" (")[0] for label, _ in MODELS.values()], fontsize=8)
        ax.set_xlim(-0.6, len(MODELS) - 0.1)
        if use_log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(_comma))
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.margins(y=0.3)
        _title(ax, LABELS[metric] + (", log" if use_log else ""))
    return fig


def plot_palette(df, level=100, cls="pooled", demo=False) -> Figure:
    """Farbabstand zur Referenzpalette: Rohausgabe gegen Ergebnis nach dem Snap."""
    fig, axes = _figure(width=4.4, height=3.6, demo=demo)
    ax = axes[0, 0]
    stages = [("palette_dist_raw", "Rohausgabe"), ("palette_dist_post", "nach Palette-Snap")]
    width = 0.34
    for j, (key, (label, color)) in enumerate(MODELS.items()):
        for i, (metric, _) in enumerate(stages):
            v = _final(df, metric, cls, level)
            v = v[v["model"] == key]["value"]
            if v.empty:
                continue
            ax.bar(i + (j - 0.5) * width * 1.08, v.mean(), width=width, color=color, label=label if i == 0 else None, zorder=2)
            ax.scatter([i + (j - 0.5) * width * 1.08] * len(v), v, s=12, color=INK_2, zorder=3)
    ax.set_xticks(range(len(stages)), [name for _, name in stages])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("mittlerer Farbabstand (CIELAB)", fontsize=8.5)
    _title(ax, "Paletten-Treue")
    _legend(ax)
    return fig


def plot_per_class(df, metric="kid", level=100, demo=False) -> Figure:
    """Metrik je Klasse (nur Endwerte der gewählten Datenstufe)."""
    d = df[(df["metric"] == metric) & df["step"].isna() & (df["data_level"] == level) & (df["class"] != "pooled")]
    present = set(d["class"].unique())
    classes = [c for c in CLASS_ORDER if c in present] + sorted(present - set(CLASS_ORDER))
    fig, axes = _figure(width=max(4.6, 1.3 * len(classes) + 1.4), height=3.6, demo=demo)
    ax = axes[0, 0]
    width = 0.36
    for j, (key, (label, color)) in enumerate(MODELS.items()):
        for i, cls in enumerate(classes):
            v = d[(d["model"] == key) & (d["class"] == cls)]["value"]
            if v.empty:
                continue
            x = i + (j - 0.5) * width * 1.08
            ax.bar(x, v.mean(), width=width, color=color, label=label if i == 0 else None, zorder=2)
            ax.scatter([x] * len(v), v, s=12, color=INK_2, zorder=3)
    ax.set_xticks(range(len(classes)), [c.capitalize() for c in classes])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(LABELS.get(metric, metric), fontsize=8.5)
    _title(ax, f"{LABELS.get(metric, metric).split(' (')[0]} je Klasse ({level:g} % der Daten)")
    _legend(ax)
    return fig


def plot_inventory(stats, thresholds, design_classes) -> Figure:
    """Verschiedene Tiles und Farben je Klasse, mit den Richtwerten aus dem Forschungsdesign."""
    classes = list(design_classes) + sorted(c for c in stats if c not in design_classes)
    distinct = [stats[c].distinct if c in stats else 0 for c in classes]
    colors = [stats[c].colors if c in stats else 0 for c in classes]
    positive = [d for d in distinct if d]
    note = f"Verhältnis größte zu kleinste Klasse: {max(positive) / min(positive):.1f} : 1".replace(".", ",") if len(positive) > 1 else None
    fig, axes = _figure(width=7.0, height=0.55 * len(classes) + 1.8, ncols=2, sharey=True, footnote=note)
    left, right = axes[0, 0], axes[0, 1]
    y = np.arange(len(classes))
    for ax, values, title in ((left, distinct, "Verschiedene Tiles"), (right, colors, "Farben")):
        ax.barh(y, values, height=0.55, color=NEUTRAL_BAR, zorder=2)
        for yi, v in zip(y, values):
            ax.annotate(str(v), (v, yi), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        _title(ax, title)
    for name, value in (("50", thresholds["zusammenlegen"]), ("150", thresholds["alle_klassen"])):
        left.axvline(value, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        left.annotate(name, (value, len(classes) - 0.45), xytext=(3, 0), textcoords="offset points", fontsize=7, color=MUTED)
    left.set_yticks(y, [c.capitalize() for c in classes])
    left.invert_yaxis()
    return fig


def plot_tile_sheet(root, classes=None, per_class=16, scale=4, background=(236, 235, 230)) -> Figure:
    """Kachelbogen: je Klasse die ersten Tiles aus root/<klasse>/*.png, vergrößert per Nearest."""
    root = Path(root)
    if not classes:
        found = {p.name for p in root.iterdir() if p.is_dir()}
        classes = [c for c in CLASS_ORDER if c in found] + sorted(found - set(CLASS_ORDER))
    rows = []
    for cls in classes:
        files = sorted((root / cls).glob("*.png"))[:per_class]
        tiles = []
        for f in files:
            tile = Image.open(f).convert("RGBA")
            canvas = Image.new("RGBA", tile.size, (*background, 255))
            canvas.alpha_composite(tile)
            tiles.append(np.asarray(canvas.convert("RGB").resize((tile.width * scale, tile.height * scale), Image.NEAREST)))
        rows.append(tiles)
    fig, axes = _figure(width=0.62 * per_class + 1.0, height=0.7 * len(classes) + 0.4, nrows=len(classes))
    for ax, cls, tiles in zip(axes.flat, classes, rows):
        ax.grid(False)
        ax.axis("off")
        if tiles:
            gap = np.full((tiles[0].shape[0], 4, 3), 252, dtype=np.uint8)
            strip = np.concatenate([part for t in tiles for part in (t, gap)][:-1], axis=1)
            ax.imshow(strip, interpolation="nearest", aspect="equal")
        ax.set_title(f"{cls.capitalize()} ({len(list((root / cls).glob('*.png')))} Tiles)", loc="left", fontsize=8.5, color=INK)
    return fig


def demo_results(seed: int = 0) -> pd.DataFrame:
    """Erfundene Messwerte, nur um die Diagramme zu testen. Sie sind keine Ergebnisse."""
    rng = np.random.default_rng(seed)
    classes = ["wiese", "wald", "haus", "feld"]
    base = {"lora": 0.010, "gan": 0.020}
    growth = {"lora": 0.010, "gan": 0.045}
    noise = {"lora": 0.0008, "gan": 0.004}
    rows = []

    def add(model, level, run_seed, metric, value, cls="pooled", step=np.nan):
        rows.append(dict(model=model, data_level=level, seed=run_seed, **{"class": cls}, metric=metric, value=value, step=step))

    for model in MODELS:
        for level in (25, 50, 100):
            shrink = ((100 - level) / 75) ** 1.3
            for s in (0, 1, 2):
                add(model, level, s, "kid", base[model] + growth[model] * shrink + rng.normal(0, noise[model]))
                add(model, level, s, "fd_dino", 40 + 90 * (base[model] + growth[model] * shrink) * 10 + rng.normal(0, 3))
                for cls in classes:
                    add(model, level, s, "kid", base[model] + growth[model] * shrink + rng.normal(0, 0.003), cls)
                raw = 9.0 if model == "lora" else 4.5
                add(model, level, s, "palette_dist_raw", raw + rng.normal(0, 0.4))
                add(model, level, s, "palette_dist_post", 1.2 + rng.normal(0, 0.15))
                add(model, level, s, "dup_rate", (0.02 if model == "lora" else 0.08) + 0.1 * shrink + rng.normal(0, 0.01))
                add(model, level, s, "gpu_hours", (0.8 if model == "lora" else 1.6) * (0.4 + 0.6 * level / 100) + rng.normal(0, 0.05))
                add(model, level, s, "vram_peak_gb", (11.0 if model == "lora" else 3.2) + rng.normal(0, 0.1))
                add(model, level, s, "trainable_params", (4.2e6 if model == "lora" else 3.6e6) + rng.normal(0, 1e4))
                add(model, level, s, "latency_ms", (1400 if model == "lora" else 3) + rng.normal(0, 20 if model == "lora" else 0.2))
                if level == 100:
                    for step in range(0, 10001, 1000):
                        decay = np.exp(-step / 3500)
                        floor = base[model]
                        add(model, level, s, "kid", floor + 0.08 * decay + rng.normal(0, noise[model] * 1.5), step=step)
                        add(model, level, s, "dup_rate", (0.02 if model == "lora" else 0.05) + (0.0 if model == "lora" else 0.1) * (1 - decay) + rng.normal(0, 0.008), step=step)
    return pd.DataFrame(rows)


def make_report(df: pd.DataFrame, out_dir, demo: bool = False) -> list[Path]:
    """Schreibt alle Diagramme, für die die Tabelle passende Messwerte enthält."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def save(fig, name):
        path = out_dir / name
        fig.savefig(path)
        written.append(path)

    if not _final(df, "kid").empty:
        save(plot_learning_curves(df, "kid", demo=demo), "kid_lernkurven.png")
        save(plot_seed_spread(df, "kid", demo=demo), "kid_seed_streuung.png")
    for metric, name in (("kid_over_floor", "kid_ueber_rauschboden_lernkurven.png"), ("fd", "fd_lernkurven.png"),
                         ("diversity", "diversitaet_lernkurven.png")):
        if not _final(df, metric).empty:
            save(plot_learning_curves(df, metric, demo=demo), name)
    if not df[(df["metric"] == "kid") & (df["class"] != "pooled") & df["step"].isna()].empty:
        save(plot_per_class(df, "kid", demo=demo), "kid_je_klasse.png")
    if not df[df["step"].notna()].empty:
        save(plot_training_progress(df, demo=demo), "trainingsverlauf.png")
    if any(not _final(df, m).empty for m in ("gpu_hours", "vram_peak_gb", "trainable_params", "latency_ms")):
        save(plot_cost(df, demo=demo), "aufwand.png")
    if not _final(df, "palette_dist_raw").empty:
        save(plot_palette(df, demo=demo), "paletten_treue.png")
    if not df[df["step"].isna()].empty:
        path = out_dir / "seed_tabelle.csv"
        seed_table(df).to_csv(path, index=False)
        written.append(path)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, help="CSV im Langformat mit den Messwerten")
    ap.add_argument("--demo", action="store_true", help="Demodaten statt echter Messwerte (mit Wasserzeichen)")
    ap.add_argument("--inventory", action="store_true", help="Klassenzahlen der Inventur (liest configs/inventory.yaml)")
    ap.add_argument("--tiles", type=Path, help="Ordner mit Klassenunterordnern, z. B. data/processed")
    ap.add_argument("--data", help="Datensatz, der gezeichnet wird (Spalte data), Standard der neueste")
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    if not (args.results or args.demo or args.inventory or args.tiles):
        ap.error("Bitte --results, --demo, --inventory oder --tiles angeben")
    written: list[Path] = []
    if args.results or args.demo:
        df = demo_results() if args.demo else load_results(args.results)
        try:
            df, data = pick_dataset(df, args.data)
        except ValueError as error:
            print(f"FEHLER {error}", file=sys.stderr)
            return 2
        if data:
            others = sorted(set(load_results(args.results)["data"].dropna()) - {data}) if args.results else []
            print(f"Datensatz {data}" + (f" (weitere in der Tabelle: {', '.join(others)}, Auswahl mit --data)" if others else ""))
        written += make_report(df, args.out, demo=args.demo)
    if args.inventory:
        from spritegen.data.inventory import collect, summarize
        from spritegen.utils.config import load_config

        config, data_config = load_config("configs/inventory.yaml"), load_config("configs/data.yaml")
        records, _ = collect(config, Path(data_config["raw_dir"]))
        stats, _ = summarize(records)
        args.out.mkdir(parents=True, exist_ok=True)
        fig = plot_inventory(stats, config["thresholds"], list(data_config["classes"]))
        fig.savefig(args.out / "inventur.png")
        written.append(args.out / "inventur.png")
    if args.tiles:
        args.out.mkdir(parents=True, exist_ok=True)
        plot_tile_sheet(args.tiles).savefig(args.out / "kachelbogen.png")
        written.append(args.out / "kachelbogen.png")
    for path in written:
        print(path)
    if not written:
        print("Keine passenden Messwerte gefunden, nichts gezeichnet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
