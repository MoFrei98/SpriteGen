import numpy as np
import pandas as pd
import pytest
from PIL import Image

from spritegen.data.inventory import ClassStats
from spritegen.evaluation import plots


def test_demo_results_have_the_documented_columns_and_models():
    df = plots.demo_results()

    assert plots.REQUIRED <= set(df.columns) and {"class", "step"} <= set(df.columns)
    assert set(df["model"]) == set(plots.MODELS)
    assert {25, 50, 100} == set(df["data_level"])


def test_make_report_writes_all_figures_for_the_demo(tmp_path):
    written = plots.make_report(plots.demo_results(), tmp_path, demo=True)

    names = {p.name for p in written}
    assert names == {"kid_lernkurven.png", "kid_seed_streuung.png", "kid_je_klasse.png",
                     "trainingsverlauf.png", "aufwand.png", "paletten_treue.png", "seed_tabelle.csv"}
    assert all(p.stat().st_size > 5_000 for p in written if p.suffix == ".png")


def test_make_report_skips_figures_without_matching_data(tmp_path):
    demo = plots.demo_results()
    only_kid = demo[(demo["metric"] == "kid") & (demo["class"] == "pooled") & demo["step"].isna()]

    written = plots.make_report(only_kid, tmp_path)

    assert {p.name for p in written} == {"kid_lernkurven.png", "kid_seed_streuung.png", "seed_tabelle.csv"}


def run_log(rows=60):
    step = np.arange(1, rows + 1) * 50
    return pd.DataFrame({"step": step, "train_seconds": step * 0.04, "loss_d": 1.5 + 0.1 * np.sin(step / 40),
                         "loss_g": 0.5 + 0.2 * np.cos(step / 30), "d_real": 0.4, "d_fake": -0.3})


def test_plot_run_draws_loss_and_discriminator_panels_with_resume_marks(tmp_path):
    fig = plots.plot_run(run_log(), "gan-001: Schritt 3 000", resumes=[500, 1500, 99999], smooth=5)

    assert len(fig.axes) == 2
    assert fig.axes[0].get_title(loc="left") == "Verlust"
    dashed = [line for line in fig.axes[0].lines if line.get_linestyle() == "--"]
    assert len(dashed) == 2  # 99999 liegt außerhalb des Verlaufs
    fig.savefig(tmp_path / "run.png")
    assert (tmp_path / "run.png").stat().st_size > 5_000


def test_plot_run_handles_unknown_columns_and_rejects_too_short_logs():
    generic = run_log()[["step", "train_seconds"]].assign(loss=1.0)
    assert len(plots.plot_run(generic, "lora-001").axes) == 1
    with pytest.raises(ValueError, match="mindestens zwei"):
        plots.plot_run(run_log(1), "zu kurz")
    with pytest.raises(ValueError):
        plots.plot_run(run_log()[["step", "train_seconds"]], "ohne Messwerte")


def test_load_results_roundtrip_and_validation(tmp_path):
    df = plots.demo_results()
    csv = tmp_path / "results.csv"
    df.to_csv(csv, index=False)
    assert len(plots.load_results(csv)) == len(df)

    pd.DataFrame({"model": ["lora"], "value": [1.0]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Spalten fehlen"):
        plots.load_results(tmp_path / "bad.csv")

    df.assign(model="ddpm").to_csv(tmp_path / "unknown.csv", index=False)
    with pytest.raises(ValueError, match="unbekannte Modelle"):
        plots.load_results(tmp_path / "unknown.csv")


def test_load_results_fills_optional_columns(tmp_path):
    csv = tmp_path / "min.csv"
    pd.DataFrame({"model": ["gan"], "data_level": [100], "seed": [0], "metric": ["kid"], "value": [0.02]}).to_csv(csv, index=False)

    df = plots.load_results(csv)

    assert df["class"].iloc[0] == "pooled" and np.isnan(df["step"].iloc[0])


def test_inventory_and_tile_sheet_figures_can_be_saved(tmp_path):
    stats = {"wiese": ClassStats(100, 41, 41, 41, 53), "wald": ClassStats(115, 100, 99, 100, 1109)}
    fig = plots.plot_inventory(stats, {"zusammenlegen": 50, "alle_klassen": 150}, ["wiese", "wald", "haus"])
    fig.savefig(tmp_path / "inv.png")

    for cls in ("wiese", "wald"):
        (tmp_path / "tiles" / cls).mkdir(parents=True)
        Image.new("RGBA", (32, 32), (60, 160, 40, 255)).save(tmp_path / "tiles" / cls / "a.png")
    plots.plot_tile_sheet(tmp_path / "tiles", per_class=4).savefig(tmp_path / "sheet.png")

    assert (tmp_path / "inv.png").stat().st_size > 5_000 and (tmp_path / "sheet.png").stat().st_size > 5_000


def test_number_formatting_uses_decimal_comma_without_exponent():
    assert plots._num(1396.5) == "1 396" or plots._num(1396.5) == "1 397"
    assert plots._num(0.821) == "0,821"
    assert plots._num(12.34) == "12,3"
