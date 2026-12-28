"""Abbildungen und Tabellen zum Hauptplan (18 Läufe) für die Thesis. Liest nur outputs/results/results.csv.

Aufruf im Projektordner:  .venv\\Scripts\\python.exe outputs\\figures\\haupt\\abbildungen.py
"""
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image

from spritegen.utils.paths import runs_dir

matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
MODELS = {"gan": ("cDCGAN", "#eb6834"), "lora": ("LoRA (SD 1.5)", "#2a78d6")}   # Farben wie in plots.py
WHITE, INK, INK_2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#6f6d68", "#e6e5df", "#c3c2b7"
LEVELS = [25, 50, 100]
CLASSES = ["wiese", "wald", "feld", "haus"]
WIDTH = 6.3   # Zoll, Textbreite einer A4-Seite mit 2,5-cm-Rändern


def de(value, _=None):
    return f"{value:g}".replace(".", ",")


def load():
    df = pd.read_csv(ROOT / "outputs/results/results.csv")
    df = df[df["run"].str.contains("-haupt-")].copy()
    df.loc[df["metric"].isin(["kid", "kid_low", "kid_high", "kid_over_floor"]), "value"] *= 1000
    final = df[df["step"].isna()]
    assert final["run"].nunique() == 18, final["run"].nunique()
    floor = pd.read_csv(ROOT / "outputs/results/kid_rauschboden_sdxl3_hex.csv")
    return df, final, floor


def figure(height, ncols=1, width=WIDTH, **kwargs):
    fig = Figure(figsize=(width, height), dpi=300, facecolor=WHITE, layout="constrained")
    axes = fig.subplots(1, ncols, squeeze=False, **kwargs)[0]
    for ax in axes:
        ax.set_facecolor(WHITE)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=INK_2, labelsize=8.5, length=0, pad=4)
        ax.yaxis.set_major_formatter(FuncFormatter(de))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    return fig, axes


def title(ax, text, sub=None):
    ax.set_title(text + (f"\n" if sub else ""), loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=8)
    if sub:
        ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                    fontsize=8, color=INK_2)


def model_legend(fig, extra=()):
    handles = [Line2D([], [], color=c, marker="o", ms=6, lw=2, mec=WHITE, label=n) for n, c in MODELS.values()]
    fig.legend(handles=handles + list(extra), loc="outside upper left", ncols=5, frameon=False, fontsize=8.5,
               labelcolor=INK_2, handlelength=1.8, columnspacing=1.6)


SEEDS_KEY = Line2D([], [], color=MUTED, marker="o", ms=4, lw=0, alpha=0.6, label="einzelner Seed")


def levels_panel(ax, final, metric, reference=None, ref_label="", label_fmt="{:.1f}"):
    """Mittel der drei Seeds als Linie, einzelne Seeds als kleine Punkte."""
    for (key, (_, color)), off in zip(MODELS.items(), (-0.07, 0.07)):
        d = final[(final["model"] == key) & (final["metric"] == metric) & (final["class"] == "pooled")]
        x = np.arange(3) + off
        mean = d.groupby("data_level")["value"].mean().reindex(LEVELS)
        for i, level in enumerate(LEVELS):
            values = d[d["data_level"] == level]["value"]
            ax.scatter([x[i] + 1.4 * off] * len(values), values, s=15, color=color, alpha=0.55, lw=0, zorder=2)
        ax.plot(x, mean, color=color, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter(x, mean, s=48, color=color, ec=WHITE, lw=1.4, zorder=4)
        ax.annotate(label_fmt.format(mean.iloc[-1]).replace(".", ","), (2.28, mean.iloc[-1]), va="center", fontsize=8.5,
                    color=INK)
    if reference is not None:
        ax.axhline(reference, color=INK_2, lw=1.1, ls=(0, (5, 3)), zorder=1)
        ax.annotate(ref_label, (-0.38, reference), xytext=(0, 3), textcoords="offset points", fontsize=7.5, color=INK_2)
    ax.set_xticks(range(3), [f"{v} %" for v in LEVELS])
    ax.set_xlim(-0.4, 2.65)
    ax.set_xlabel("Anteil der Trainingsdaten", fontsize=8.5, color=INK_2)


def fig_main(final, floor):
    fig, (a, b) = figure(3.3, 2)
    levels_panel(a, final, "kid")
    a.set_ylim(0, 32)
    title(a, "KID ×1000")
    fd_floor = float(floor.set_index("class").loc["pooled", "fd"])
    levels_panel(b, final, "fd", fd_floor, f"Rauschboden {fd_floor:.1f}".replace(".", ","))
    b.set_ylim(0, 54)
    title(b, "Fréchet-Distanz (Inception)")
    model_legend(fig, [SEEDS_KEY])
    return fig


def paired(final, metric="kid"):
    d = final[(final["metric"] == metric) & (final["class"] == "pooled")]
    wide = d.pivot_table(index=["data_level", "seed"], columns="model", values="value")
    return (wide["lora"] - wide["gan"]).unstack("seed").reindex(LEVELS)


def fig_gap(final):
    """H2: gleicher Seed heißt gleiche Datenauswahl, deshalb Differenz je Seed."""
    fig, (ax,) = figure(3.0, 1, width=4.4)
    gap = paired(final)
    for seed in gap.columns:
        ax.plot(range(3), gap[seed], color=MUTED, lw=1, alpha=0.55, zorder=2)
        ax.scatter(range(3), gap[seed], s=15, color=MUTED, alpha=0.8, lw=0, zorder=2)
        ax.annotate(f"Seed {seed}", (2, gap[seed].iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK_2)
    mean = gap.mean(axis=1)
    ax.plot(range(3), mean, color=INK, lw=2, zorder=3)
    ax.scatter(range(3), mean, s=48, color=INK, ec=WHITE, lw=1.4, zorder=4)
    ax.annotate(f"Mittel {mean.iloc[-1]:.1f}".replace(".", ","), (2, mean.iloc[-1]), xytext=(9, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xticks(range(3), [f"{v} %" for v in LEVELS])
    ax.set_xlim(-0.2, 2.75)
    ax.set_ylim(0, 30)
    ax.set_xlabel("Anteil der Trainingsdaten", fontsize=8.5, color=INK_2)
    title(ax, "Abstand LoRA − cDCGAN in KID ×1000")
    return fig


def fig_curves(df, final):
    """Alle neun Läufe je Modell, Endstand aus der Hauptauswertung."""
    fig, axes = figure(3.2, 2, sharey=True)
    for ax, (key, (name, color)) in zip(axes, MODELS.items()):
        d = df[(df["model"] == key) & (df["metric"] == "kid") & (df["class"] == "pooled")]
        wide = d.pivot_table(index="snapshot_step", columns="run", values="value")
        assert wide.shape == (4, 9) and not wide.isna().any().any(), wide
        x = wide.index / 1000
        ax.plot(x, wide, color=color, lw=0.9, alpha=0.4, zorder=2)
        mean = wide.mean(axis=1)
        ax.plot(x, mean, color=color, lw=2.2, zorder=3)
        ax.scatter(x, mean, s=48, color=color, ec=WHITE, lw=1.4, zorder=4)
        ax.annotate(f"{mean.iloc[-1]:.1f}".replace(".", ","), (x[-1], mean.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
        ax.set_xticks(x)
        ax.set_xlim(x[0] - 0.06 * x[-1], x[-1] * 1.12)
        ax.set_ylim(0, 60)
        ax.set_xlabel("Trainingsschritte in Tausend", fontsize=8.5, color=INK_2)
        title(ax, f"{name}: KID ×1000")
        ax.tick_params(labelleft=True)
    keys = [Line2D([], [], color=MUTED, lw=2.2, marker="o", ms=6, mec=WHITE, label="Mittel der 9 Läufe"),
            Line2D([], [], color=MUTED, lw=0.9, alpha=0.6, label="einzelner Lauf")]
    fig.legend(handles=keys, loc="outside upper left", ncols=2, frameon=False, fontsize=8.5, labelcolor=INK_2)
    return fig


def fig_followup(df, level=100):
    """Nachprüfung: LoRA mit 8000 statt 4000 Schritten bei 100 % der Daten, drei Seeds, gegen das cDCGAN-Endstand."""
    follow = pd.read_csv(ROOT / "outputs/results/nachpruefung.csv")
    follow["value"] = np.where(follow["metric"] == "kid", follow["value"] * 1000, follow["value"])
    pick = lambda d, model: d[(d["model"] == model) & (d["metric"] == "kid") & (d["class"] == "pooled") & (d["data_level"] == level)]
    main = pick(df, "lora").pivot_table(index="snapshot_step", columns="seed", values="value")
    extra = pick(follow, "lora").pivot_table(index="snapshot_step", columns="seed", values="value")
    gan = pick(df[df["step"].isna()], "gan")["value"]
    assert main.shape == (4, 3) and extra.shape == (4, 3) and len(gan) == 3, (main.shape, extra.shape, len(gan))
    color, gan_color = MODELS["lora"][1], MODELS["gan"][1]
    fig, (ax,) = figure(3.0, 1, width=5.2)
    ax.axhspan(gan.min(), gan.max(), color=gan_color, alpha=0.12, lw=0, zorder=1)
    ax.axhline(gan.mean(), color=gan_color, lw=1.6, zorder=2)
    ax.text(0.65, gan.mean() - 1.2, f"cDCGAN nach 100 000 Schritten: {gan.mean():.1f}".replace(".", ","), va="top", fontsize=8, color=INK_2)
    ax.axvline(4.5, color=AXIS, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(4.6, 46, "Nachprüfung\n(eigene Läufe)", va="top", fontsize=8, color=INK_2)
    ax.text(4.4, 46, "Hauptplan", va="top", ha="right", fontsize=8, color=INK_2)
    for wide, offset, align in ((main, (0, -15), "center"), (extra, (10, 0), "left")):
        x = wide.index / 1000
        for seed in wide:
            ax.scatter(x, wide[seed], s=14, color=color, alpha=0.5, lw=0, zorder=2)
        mean = wide.mean(axis=1)
        ax.plot(x, mean, color=color, lw=2.2, zorder=3)
        ax.scatter(x, mean, s=48, color=color, ec=WHITE, lw=1.4, zorder=4)
        ax.annotate(f"{mean.iloc[-1]:.1f}".replace(".", ","), (x[-1], mean.iloc[-1]), xytext=offset, textcoords="offset points",
                    ha=align, va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(1, 9))
    ax.set_xlim(0.5, 8.9)
    ax.set_ylim(0, 52)
    ax.set_xlabel("Trainingsschritte des LoRA in Tausend", fontsize=8.5, color=INK_2)
    title(ax, f"LoRA (SD 1.5): KID ×1000 bei längerem Training, {level} % der Daten")
    keys = [Line2D([], [], color=color, lw=2.2, marker="o", ms=6, mec=WHITE, label="LoRA, Mittel der 3 Seeds"), SEEDS_KEY,
            Line2D([], [], color=gan_color, lw=1.6, label="cDCGAN, Mittel und Spanne")]
    fig.legend(handles=keys, loc="outside upper left", ncols=3, frameon=False, fontsize=8.5, labelcolor=INK_2)
    return fig


def fig_classes(final, level=100):
    fig, (ax,) = figure(3.1, 1, width=5.2)
    d = final[(final["metric"] == "kid") & (final["data_level"] == level)]
    for (key, (_, color)), off, side in zip(MODELS.items(), (-0.13, 0.13), ("right", "left")):
        for i, cls in enumerate(CLASSES):
            v = d[(d["model"] == key) & (d["class"] == cls)]["value"]
            assert len(v) == 3
            ax.scatter(np.full(3, i + off * 0.45), v, s=15, color=color, alpha=0.55, lw=0, zorder=2)
            ax.scatter(i + off, v.mean(), s=52, color=color, ec=WHITE, lw=1.4, zorder=3)
            ax.annotate(f"{v.mean():.0f}", (i + off, v.mean()), xytext=(-7 if side == "right" else 7, 0),
                        textcoords="offset points", ha=side, va="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(4), [c.capitalize() for c in CLASSES])
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(0, 125)
    title(ax, f"KID ×1000 je Klasse, {level} % der Daten")
    handles = [Line2D([], [], color=c, marker="o", ms=7, lw=0, mec=WHITE, label=f"{n}, Mittel") for n, c in MODELS.values()]
    fig.legend(handles=handles + [SEEDS_KEY], loc="outside upper left", ncols=3, frameon=False, fontsize=8.5, labelcolor=INK_2)
    return fig


def fig_samples(seed=2, count=8):
    """Seed 2 hat bei beiden Modellen den mittleren KID der drei Seeds (100 %). Erzeugte Sprites: die ersten je Klasse,
    echte: zufällig aus dem Validierungsset. Nichts von Hand ausgewählt."""
    runs = Path(runs_dir())
    sources = [("Echt", ROOT / "data/sdxl3_hex/val", True),
               ("cDCGAN", runs / f"gan-haupt-l100-s{seed}/generated/step_00100000/snap", False),
               ("LoRA", runs / f"lora-haupt-l100-s{seed}/generated/step_00004000/snap", False)]
    tile, gap, scale, block = 64, 6, 5, 16
    width = count * tile + (count - 1) * gap
    height = 12 * tile + 8 * gap + 3 * block
    sheet, centers, y = np.full((height, width, 3), 255, np.uint8), [], 0
    for c, cls in enumerate(CLASSES):
        for name, folder, shuffle in sources:
            files = sorted((folder / cls).glob("*.png"))
            files = random.Random(0).sample(files, count) if shuffle else files[:count]
            assert len(files) == count, folder / cls
            for i, file in enumerate(files):
                image = np.asarray(Image.open(file).convert("RGB")).copy()
                image[(image == (255, 0, 255)).all(axis=-1)] = 255
                sheet[y:y + tile, i * (tile + gap):i * (tile + gap) + tile] = image
            centers.append((y + tile / 2, name, cls))
            y += tile + gap
        y += block - gap
    fig = Figure(figsize=(WIDTH, WIDTH * 0.86 * height / width / 0.985), dpi=300, facecolor=WHITE)
    ax = fig.add_axes((0.14, 0, 0.86, 0.985))
    ax.imshow(np.repeat(np.repeat(sheet, scale, 0), scale, 1), interpolation="nearest", extent=(0, width, height, 0), aspect="auto")
    ax.axis("off")
    for j, (cy, name, cls) in enumerate(centers):
        ax.text(-8, cy, name, ha="right", va="center", fontsize=8.5, color=INK_2)
        if j % 3 == 0:
            ax.text(-8, cy - 22, cls.capitalize(), ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
    return fig


def fig_quality(final):
    fig, axes = figure(3.1, 3)
    for ax, (metric, name, ref, label, top) in zip(axes, (
            ("diversity", "Diversität", 1.0, "wie echt", 1.2),
            ("palette_dist_raw", "Palettenabstand (roh)", None, "", 7.5),
            ("seam_score", "Naht-Score", 1.0, "wie echt", 1.8))):
        levels_panel(ax, final, metric, ref, label, "{:.2f}" if ref else "{:.1f}")
        ax.set_ylim(0, top)
        ax.set_xlim(-0.4, 2.95)
        ax.set_xlabel("Trainingsdaten", fontsize=8.5, color=INK_2)
        title(ax, name)
    model_legend(fig, [SEEDS_KEY])
    return fig


def fig_motifs(level=100):
    """Verschiedene Motive unter 500 Sprites, aus beinahe_duplikate.py."""
    d = pd.read_csv(OUT / "beinahe_duplikate.csv", sep=";", decimal=",")
    real = d[d["modell"] == "echt"].set_index("klasse")["motive"]
    d = d[d["stufe"] == level]
    fig, (ax,) = figure(3.0, 1, width=5.2)
    for (key, (_, color)), off in zip(MODELS.items(), (-0.14, 0.14)):
        v = d[d["modell"] == key].groupby("klasse")["motive"].mean().reindex(CLASSES)
        ax.bar(np.arange(4) + off, v, width=0.24, color=color, zorder=2)
        for i, value in enumerate(v):
            ax.annotate(f"{value:.0f}", (i + off, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(4), [c.capitalize() for c in CLASSES])
    ax.set_ylim(0, 560)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    title(ax, f"Verschiedene Motive unter 500 Sprites, {level} % der Daten")
    handles = [Line2D([], [], color=c, marker="s", ms=7, lw=0, label=n) for n, c in MODELS.values()]
    fig.legend(handles=handles, loc="outside upper left", ncols=2, frameon=False, fontsize=8.5, labelcolor=INK_2)
    print("echte Sprites:", real.to_dict())
    return fig


def tables(final):
    names = {"kid": "KID ×1000", "fd": "FD", "diversity": "Diversität", "palette_dist_raw": "Palettenabstand roh (CIELAB)",
             "grid_fidelity": "Pixelraster-Treue roh", "seam_score": "Naht-Score", "dup_rate": "Duplikatrate", "copy_rate": "Kopienrate"}
    d = final[(final["class"] == "pooled") & final["metric"].isin(names)]
    t = d.groupby(["metric", "data_level", "model"])["value"].agg(["count", "mean", "std", "min", "max"]).reset_index()
    t["Metrik"] = pd.Categorical(t["metric"].map(names), list(names.values()), ordered=True)
    t["Modell"] = t["model"].map({k: v[0] for k, v in MODELS.items()})
    t = t.sort_values(["Metrik", "data_level", "model"], ascending=[True, False, True])
    t = t.rename(columns={"data_level": "Daten %", "count": "Seeds", "mean": "Mittel", "std": "Standardabweichung", "min": "Minimum", "max": "Maximum"})
    t[["Metrik", "Daten %", "Modell", "Seeds", "Mittel", "Standardabweichung", "Minimum", "Maximum"]].round(3).to_csv(
        OUT / "tabelle_ergebnisse.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    cost = {"gpu_hours": ("GPU-Stunden je Training", 1), "step_ms": ("Zeit je Trainingsschritt (ms)", 1), "vram_peak_gb": ("VRAM-Peak (GiB)", 1),
            "trainable_params": ("Trainierte Parameter (Mio.)", 1e6), "latency_ms": ("Erzeugungszeit je Sprite (ms)", 1)}
    rows = []
    for metric, (name, scale) in cost.items():
        row = {"Größe (Median über 9 Läufe)": name}
        for key, (label, _) in MODELS.items():
            row[label] = round(final[(final["metric"] == metric) & (final["model"] == key)]["value"].median() / scale, 2)
        rows.append(row)
    cost_table = pd.DataFrame(rows)
    cost_table.to_csv(OUT / "tabelle_aufwand.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
    return cost_table


def main():
    df, final, floor = load()
    for name, fig in (("abb1_kid_fd_datenstufen", fig_main(final, floor)), ("abb2_abstand_je_seed", fig_gap(final)),
                      ("abb3_verlauf_training", fig_curves(df, final)), ("abb4_kid_je_klasse", fig_classes(final)),
                      ("abb5_weitere_qualitaet", fig_quality(final)), ("abb6_beispiele", fig_samples()),
                      ("abb7_verschiedene_motive", fig_motifs()),
                      ("abb9_nachpruefung_8000", fig_followup(df))):
        fig.savefig(OUT / f"{name}.png")
        print(name)
    print(tables(final).to_string())
    print(paired(final).round(1).assign(Mittel=lambda g: g.mean(axis=1).round(1)).to_string())


if __name__ == "__main__":
    main()
