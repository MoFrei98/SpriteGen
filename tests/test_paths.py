import os

import pytest

from spritegen.utils import paths


def test_env_var_wins_over_config(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.ml_root() == tmp_path


def test_relative_root_is_resolved_against_the_project(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, "rel/ml")
    assert paths.ml_root() == paths.PROJECT_ROOT / "rel" / "ml"


@pytest.mark.skipif(os.name != "nt" or os.path.exists("Q:/"), reason="braucht Windows ohne Laufwerk Q:")
def test_missing_drive_falls_back_to_project_folder(monkeypatch, capsys):
    monkeypatch.setenv(paths.ENV_VAR, "Q:/ML")
    assert paths.ml_root() == paths.PROJECT_ROOT / ".ml"
    assert "nicht erreichbar" in capsys.readouterr().err


def test_configure_environment_sets_caches_but_keeps_user_values(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("TORCH_HOME", "von-hand")

    paths.configure_environment()

    assert os.environ["HF_HOME"] == str(tmp_path / "hf-cache")
    assert os.environ["TORCH_HOME"] == "von-hand"


def test_runs_dir_is_below_the_ml_root(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path))
    assert paths.runs_dir() == tmp_path / "runs"


def test_project_path_finds_config_paths_from_any_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # Server aus einem fremden Ordner gestartet
    assert paths.project_path("configs/game.yaml") == paths.PROJECT_ROOT / "configs" / "game.yaml"
    (tmp_path / "data").mkdir()
    assert paths.project_path("data") == paths.Path("data")  # gibt es im aktuellen Ordner: bleibt relativ dazu
    assert paths.project_path(tmp_path / "x") == tmp_path / "x"
