import yaml

from spritegen.tools import download_models


def write_config(path):
    config = {"models": {"inception": {"url": "https://example.org/dir/weights-1234abcd.pth", "hash_prefix": "1234abcd",
                                        "license": "Apache-2.0", "default": False}}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_list_shows_whether_a_single_file_model_is_cached(tmp_path, monkeypatch, capsys):
    config = write_config(tmp_path / "models.yaml")
    target = tmp_path / "weights-1234abcd.pth"
    monkeypatch.setattr(download_models, "checkpoint_path", lambda url: target)

    assert download_models.main(["--config", str(config), "--list"]) == 0
    assert "fehlt" in capsys.readouterr().out
    target.write_bytes(b"x")
    assert download_models.main(["--config", str(config), "--list"]) == 0
    assert "im Cache" in capsys.readouterr().out


def test_dry_run_reports_the_size_without_downloading(tmp_path, monkeypatch, capsys):
    config = write_config(tmp_path / "models.yaml")
    monkeypatch.setattr(download_models, "checkpoint_path", lambda url: tmp_path / "w.pth")
    monkeypatch.setattr(download_models, "remote_size", lambda url: 95_600_000)
    monkeypatch.setattr(download_models, "download_file", lambda *a: (_ for _ in ()).throw(AssertionError("Download im Probelauf")))

    assert download_models.main(["--config", str(config), "--models", "inception", "--dry-run"]) == 0
    assert "95.6 MB" in capsys.readouterr().out


def test_download_uses_the_hash_prefix_and_skips_existing_files(tmp_path, monkeypatch, capsys):
    config = write_config(tmp_path / "models.yaml")
    target = tmp_path / "w.pth"
    calls = []
    monkeypatch.setattr(download_models, "checkpoint_path", lambda url: target)
    monkeypatch.setattr(download_models, "remote_size", lambda url: 1000)
    monkeypatch.setattr(download_models, "download_file", lambda url, prefix: calls.append((url, prefix)) or target)

    assert download_models.main(["--config", str(config), "--models", "inception"]) == 0
    assert calls == [("https://example.org/dir/weights-1234abcd.pth", "1234abcd")]

    target.write_bytes(b"x")
    assert download_models.main(["--config", str(config), "--models", "inception"]) == 0
    assert len(calls) == 1 and "schon vorhanden" in capsys.readouterr().out
