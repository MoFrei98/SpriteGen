import hashlib
import re
import zipfile

import pytest

from spritegen.tools.download_data import DownloadError, run, select_packs
from spritegen.utils.config import load_config

SCHEMES = ("https", "file")


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    return path


def entry(path, name, **extra):
    return {"name": name, "url": path.as_uri(), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "extract": True, **extra}


def run_quiet(config, dest, **kwargs):
    log = []
    failures = run(config, dest, schemes=SCHEMES, log=log.append, **kwargs)
    return failures, "\n".join(log)


def test_download_verifies_extracts_and_skips_on_second_run(tmp_path):
    archive = make_zip(tmp_path / "a.zip", {"inner/tile.txt": "x", "__MACOSX/junk": "y"})
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": [entry(archive, "a.zip")]}]}
    dest = tmp_path / "raw"

    failures, log = run_quiet(config, dest)

    assert failures == 0
    assert (dest / "_downloads" / "p__a.zip").is_file()
    assert (dest / "p" / "inner" / "tile.txt").read_text() == "x"
    assert not (dest / "p" / "__MACOSX").exists()

    failures, log = run_quiet(config, dest)
    assert failures == 0 and "vorhanden, Prüfsumme ok" in log and "nicht erneut entpackt" in log


def test_dry_run_creates_nothing(tmp_path):
    archive = make_zip(tmp_path / "a.zip", {"t.txt": "x"})
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": [entry(archive, "a.zip")]}]}

    failures, log = run_quiet(config, tmp_path / "raw", dry_run=True)

    assert failures == 0 and "würde geladen" in log
    assert not (tmp_path / "raw").exists()


def test_hash_mismatch_stops_the_pack_unless_ignored(tmp_path):
    archive = make_zip(tmp_path / "a.zip", {"t.txt": "x"})
    bad = entry(archive, "a.zip", sha256="0" * 64)
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": [bad]}]}

    failures, log = run_quiet(config, tmp_path / "raw")
    assert failures == 1 and "Prüfsumme weicht ab" in log
    assert not (tmp_path / "raw" / "p").exists()

    failures, log = run_quiet(config, tmp_path / "raw2", ignore_hash=True)
    assert failures == 0 and "WARNUNG" in log
    assert (tmp_path / "raw2" / "p" / "t.txt").is_file()


def test_unsafe_archive_is_not_extracted(tmp_path):
    archive = make_zip(tmp_path / "evil.zip", {"../evil.txt": "x"})
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": [entry(archive, "evil.zip")]}]}

    failures, log = run_quiet(config, tmp_path / "raw")

    assert failures == 1 and "unsicherer Pfad" in log
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "raw" / "evil.txt").exists()


def test_only_https_is_allowed_by_default(tmp_path):
    archive = make_zip(tmp_path / "a.zip", {"t.txt": "x"})
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": [entry(archive, "a.zip")]}]}

    failures = run(config, tmp_path / "raw", log=lambda _: None)

    assert failures == 1


def test_size_limit_is_enforced(tmp_path):
    archive = make_zip(tmp_path / "a.zip", {"t.txt": "x" * 5000})
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": [entry(archive, "a.zip")]}]}

    failures, log = run_quiet(config, tmp_path / "raw", max_mb=0.0001)

    assert failures == 1 and "Limit" in log


def test_pack_with_plain_file_and_zip_gets_both(tmp_path):
    """Regression: das zweite Archiv eines Packs darf nicht übersprungen werden, weil der Ordner schon befüllt ist."""
    image = tmp_path / "plants.png"
    image.write_bytes(b"png")
    credits = make_zip(tmp_path / "credits.zip", {"credits.txt": "c"})
    files = [entry(image, "plants.png", extract=False), entry(credits, "credits.zip")]
    config = {"packs": [{"slug": "p", "license": "CC0", "default": True, "files": files}]}

    failures, _ = run_quiet(config, tmp_path / "raw")

    assert failures == 0
    assert (tmp_path / "raw" / "p" / "plants.png").is_file()
    assert (tmp_path / "raw" / "p" / "credits.txt").is_file()


def test_select_packs_defaults_names_and_unknown():
    config = {"packs": [{"slug": "a", "default": True}, {"slug": "b", "default": False}]}

    assert [p["slug"] for p in select_packs(config, None, False)] == ["a"]
    assert [p["slug"] for p in select_packs(config, None, True)] == ["a", "b"]
    assert [p["slug"] for p in select_packs(config, ["b"], False)] == ["b"]
    with pytest.raises(DownloadError):
        select_packs(config, ["x"], False)


def test_project_sources_are_well_formed_and_cover_the_inventory():
    sources = load_config("configs/sources.yaml")["packs"]
    slugs = [p["slug"] for p in sources]
    assert len(slugs) == len(set(slugs))
    for pack in sources:
        for f in pack["files"]:
            assert f["url"].startswith("https://")
            assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"])
            assert isinstance(f["bytes"], int) and f["bytes"] > 0
    inventory_packs = {p["name"] for p in load_config("configs/inventory.yaml")["packs"]}
    assert inventory_packs <= {p["slug"] for p in sources if p.get("default")}
