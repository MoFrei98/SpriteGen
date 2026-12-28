"""Prüfung auf Beinahe-Duplikate im Hauptplan (nachträglich, 20.12.2026). Nur lesend, ohne GPU.

Abstand zweier Sprites: mittlerer CIELAB-Abstand je Pixel (RMS) innerhalb der Wabe, nach Palette-Snap. Schwelle 10 für alle
Klassen: Darunter gelten zwei Sprites als fast gleich. (Die erste Fassung nahm je Klasse das 1-%-Quantil echter Sprites, beim
Haus 19. Das fasste sichtbar verschiedene Häuser zusammen und zählte zu wenige Motive.) `motive`: so viele Sprites bleiben übrig, wenn man nacheinander alle weglässt, die einem schon behaltenen
fast gleichen (von 500). `nah_train`: Anteil der Sprites, die einem Trainingssprite des Laufs (auch gespiegelt) fast gleichen.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from spritegen.evaluation.palette import srgb_to_lab
from spritegen.utils.paths import runs_dir

RUNS, DATA, OUT = Path(runs_dir()), Path("data/sdxl3_hex"), Path(__file__).resolve().parent
THRESHOLD = 10.0
STEP = {"gan": "00100000", "lora": "00004000"}


def load(files):
    return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])


def distances(a, b):
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d, 0) / (a.shape[1] / 3))


def motifs(d, threshold):
    kept = []
    for i in range(len(d)):
        if not kept or d[i, kept].min() >= threshold:
            kept.append(i)
    return len(kept)


rows = []
for cls in ("wiese", "wald", "feld", "haus"):
    names = sorted((DATA / "train" / cls).glob("*.png"))
    train = load(names)
    mask = ~(train[0] == (255, 0, 255)).all(-1)
    flat = lambda x: srgb_to_lab(x[:, mask].reshape(-1, 3)).reshape(len(x), -1).astype(np.float32)
    real = flat(train)
    d = distances(real, real); np.fill_diagonal(d, np.inf)
    threshold = THRESHOLD
    variants = {f: np.concatenate([flat(v) for v in (train, train[:, :, ::-1], train[:, ::-1], train[:, ::-1, ::-1])]) for f in (0,)}[0]
    index = {p.name: i for i, p in enumerate(names)}
    val = flat(load(sorted((DATA / "val" / cls).glob("*.png"))))
    pick = np.random.default_rng(0).permutation(len(real))[:500]
    rows.append(dict(klasse=cls, modell="echt", stufe=100, seed=-1, schwelle=threshold, nn_median=float(np.median(d.min(1))),
                     motive=motifs(d[np.ix_(pick, pick)], threshold), nah_train=float((distances(val, variants).min(1) < threshold).mean()),
                     abstand_train=float(np.median(distances(val, variants).min(1)))))
    for model, step in STEP.items():
        for level in (100, 50, 25):
            for seed in (0, 1, 2):
                run = f"{model}-haupt-l{level:03d}-s{seed}"
                gen = flat(load(sorted((RUNS / run / "generated" / f"step_{step}" / "snap" / cls).glob("*.png"))))
                assert len(gen) == 500, (run, len(gen))
                g = distances(gen, gen); np.fill_diagonal(g, np.inf)
                lines = (DATA / "levels" / f"train_l{level:03d}_s{seed}.txt").read_text(encoding="utf-8").split()
                used = np.array([index[Path(x).name] for x in lines if Path(x).name in index])
                t = distances(gen, np.concatenate([variants[used + k * len(real)] for k in range(4)])).min(1)
                rows.append(dict(klasse=cls, modell=model, stufe=level, seed=seed, schwelle=threshold, nn_median=float(np.median(g.min(1))),
                                 motive=motifs(g, threshold), nah_train=float((t < threshold).mean()), abstand_train=float(np.median(t)),
                                 trainingssprites=len(used)))
table = pd.DataFrame(rows)
table.round(4).to_csv(OUT / "beinahe_duplikate.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(table.groupby(["klasse", "modell", "stufe"])[["schwelle", "nn_median", "motive", "nah_train", "abstand_train", "trainingssprites"]].mean().round(2).to_string())
