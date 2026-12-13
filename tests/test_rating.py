"""Blinde Kachelbewertung: Bogen ohne Herkunft, Schlüssel getrennt, Auswertung je Quelle."""

import pandas as pd
from PIL import Image

from spritegen.evaluation import rating


def tiles(folder, classes, n, color):
    for cls in classes:
        (folder / cls).mkdir(parents=True)
        for i in range(n):
            Image.new("RGB", (8, 8), (color, i * 10, 0)).save(folder / cls / f"{cls}_{i}.png")


def test_sheet_hides_the_source_and_scoring_uses_the_key(tmp_path):
    tiles(tmp_path / "echt", ["wiese", "wald"], 5, 10)
    snap = tmp_path / "runs" / "gan-x" / "generated" / "step_00000012" / "snap"
    tiles(snap, ["wiese", "wald"], 5, 200)
    out = rating.make(["gan-x"], tmp_path / "echt", ["wiese", "wald"], 3, tmp_path / "bogen", 0, tmp_path / "runs")
    key = pd.read_csv(out / "schluessel.csv")
    assert len(key) == 12 and sorted(key["nr"]) == list(range(1, 13))
    assert key.groupby(["quelle", "klasse"]).size().eq(3).all()
    html = (out / "bogen.html").read_text(encoding="utf-8")
    assert "gan-x" not in html and str(tmp_path) not in html  # Herkunft nur im Schlüssel
    assert html.count("data:image/png;base64,") == 12
    answers = pd.DataFrame({"nr": key["nr"], "pixelart": [5 if q == "echt" else 2 for q in key["quelle"]],
                            "erkennbar": 4, "spiel": [None] * 11 + [3]})
    answers.to_csv(out / "bewertung.csv", index=False)
    assert rating.main(["score", "--sheet", str(out)]) == 0
    table = pd.read_csv(out / "bewertung_auswertung.csv")
    overall = table[(table["klasse"] == "alle") & (table["kriterium"] == "pixelart")].set_index("quelle")["mittel"]
    assert overall["echt"] == 5 and overall["gan-x"] == 2
    assert table[(table["klasse"] == "alle") & (table["kriterium"] == "spiel")]["n"].sum() == 1  # leere Noten zählen nicht


def test_too_few_tiles_and_missing_runs_are_reported(tmp_path, capsys):
    tiles(tmp_path / "echt", ["wiese"], 2, 10)
    assert rating.main(["make", "--runs", "fehlt", "--real", str(tmp_path / "echt"), "--classes", "wiese",
                        "--runs-dir", str(tmp_path / "runs"), "--name", "x"]) == 2
    assert "keine erzeugten Sprites" in capsys.readouterr().err
