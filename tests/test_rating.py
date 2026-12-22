"""Blinde Kachelbewertung: Bogen ohne Herkunft, Schlüssel getrennt, Auswertung je Quelle."""

import pandas as pd
import pytest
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


def snap_of(root, run):
    return root / run / "generated" / "step_00000012" / "snap"


def test_pairs_mix_both_models_balance_runs_and_sides_and_skip_the_sheet_tiles(tmp_path):
    runs = ["gan-a", "gan-b", "lora-a", "lora-b"]
    for i, run in enumerate(runs):
        tiles(snap_of(tmp_path / "runs", run), ["wiese", "wald"], 6, 40 * i)
    out = tmp_path / "bewertung" / "final"
    rating.make(runs, None, ["wiese", "wald"], 2, out, 0, tmp_path / "runs")  # Bogen zuerst, seine Kacheln bleiben draußen
    rating.make_pairs(runs, ["wiese", "wald"], 4, out, 0, tmp_path / "runs")
    key = pd.read_csv(out / "paare_schluessel.csv")
    assert len(key) == 8 and sorted(key["nr"]) == list(range(1, 9))
    assert (key[["links_modell", "rechts_modell"]].apply(sorted, axis=1).map(tuple) == ("gan", "lora")).all()
    assert key.groupby("klasse").size().eq(4).all()
    assert key.groupby("klasse")["links_modell"].apply(lambda s: (s == "gan").sum()).eq(2).all()  # Seiten ausgeglichen
    used = pd.concat([key["links_lauf"], key["rechts_lauf"]])
    assert used.value_counts().eq(4).all()  # je Lauf 2 Kacheln pro Klasse
    sheet = {rating.same_file(p) for p in pd.read_csv(out / "schluessel.csv")["datei"]}
    assert not sheet & {rating.same_file(p) for p in pd.concat([key["links_datei"], key["rechts_datei"]])}
    html = (out / "paare.html").read_text(encoding="utf-8")
    assert "gan-a" not in html and "lora" not in html and str(tmp_path) not in html
    assert html.count("data:image/png;base64,") == 16
    assert not [ph for ph in ("__STYLE__", "__NAME__", "__PAIRS__", "__QUESTION__", "__HINT__") if ph in html]

    lora_side = ["links" if m == "lora" else "rechts" for m in key["links_modell"]]
    pd.DataFrame({"nr": key["nr"], "wahl": lora_side[:7] + [""]}).to_csv(out / "paarvergleich.csv", index=False)
    assert rating.main(["score", "--sheet", str(out)]) == 0  # ohne bewertung.csv nur der Paarvergleich
    table = pd.read_csv(out / "paarvergleich_auswertung.csv")
    total = table[(table["klasse"] == "alle")].set_index("modell")
    assert total.loc["lora", "gewonnen"] == 7 and total.loc["gan", "gewonnen"] == 0 and total.loc["lora", "n"] == 7  # leere Wahl zählt nicht
    assert total.loc["lora", "p"] == pytest.approx(2 * 0.5 ** 7)
    assert 0.5 < total.loc["lora", "ci_low"] < total.loc["lora", "anteil"] == 1.0
    assert set(table["klasse"]) == {"alle", "wiese", "wald"}


def test_pairs_need_runs_of_exactly_two_models(tmp_path, capsys):
    for run in ("gan-a", "gan-b"):
        tiles(snap_of(tmp_path / "runs", run), ["wiese"], 4, 10)
    assert rating.main(["pairs", "--runs", "gan-a", "gan-b", "--classes", "wiese", "--per-class", "2",
                        "--runs-dir", str(tmp_path / "runs"), "--name", "x"]) == 2
    assert "genau zwei Modellen" in capsys.readouterr().err
