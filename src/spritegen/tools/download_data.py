"""Lädt die Trainingsdaten-Packs aus configs/sources.yaml, prüft sie und entpackt sie nach <dest>/<pack>/.

Beispiele:
    download-data --list                      Packs und Status anzeigen
    download-data --dry-run                   zeigen, was geladen würde, ohne etwas zu laden
    download-data                             alle Standard-Packs laden und entpacken
    download-data --packs lpc_trees --force   ein Pack erneut laden
"""

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from spritegen.utils.config import load_config

USER_AGENT = "spritegen-download/0.1 (Bachelorarbeit, github.com/MoFrei98/SpriteGenLM)"
CHUNK = 1 << 16
MAX_UNPACKED_BYTES = 500 * 1024 * 1024
MAX_UNPACKED_FACTOR = 200


class DownloadError(Exception):
    pass


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def local_name(slug: str, name: str) -> str:
    return f"{slug}__{name}"


def select_packs(config: dict, names: list[str] | None, everything: bool) -> list[dict]:
    packs = config["packs"]
    if names:
        by_slug = {p["slug"]: p for p in packs}
        unknown = [n for n in names if n not in by_slug]
        if unknown:
            raise DownloadError(f"Unbekannte Packs: {', '.join(unknown)}. Bekannt: {', '.join(by_slug)}")
        return [by_slug[n] for n in names]
    return packs if everything else [p for p in packs if p.get("default", False)]


def zip_problems(zf: zipfile.ZipFile, archive_size: int) -> list[str]:
    """Findet Pfade, die aus dem Zielordner ausbrechen, Symlinks und verdächtig große Archive."""
    problems, total = [], 0
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        mode = (info.external_attr >> 16) & 0xFFFF
        if name.startswith("/") or ".." in name.split("/") or ":" in name:
            problems.append(f"unsicherer Pfad: {info.filename}")
        if (mode & 0o170000) == 0o120000:
            problems.append(f"Symlink: {info.filename}")
        total += info.file_size
    if total > MAX_UNPACKED_BYTES or total > MAX_UNPACKED_FACTOR * max(archive_size, 1):
        problems.append(f"entpackt {total} Bytes, das ist verdächtig groß")
    return problems


def extract_zip(archive: Path, target: Path) -> int:
    with zipfile.ZipFile(archive) as zf:
        problems = zip_problems(zf, archive.stat().st_size)
        if problems:
            raise DownloadError(f"{archive.name} wird nicht entpackt: {'; '.join(problems)}")
        target.mkdir(parents=True, exist_ok=True)
        count = 0
        for info in zf.infolist():
            if info.filename.startswith("__MACOSX") or info.is_dir():
                continue
            zf.extract(info, target)
            count += 1
    return count


def download(url: str, target: Path, max_bytes: int, timeout: float, schemes: tuple[str, ...]) -> None:
    if urllib.parse.urlparse(url).scheme not in schemes:
        raise DownloadError(f"Nur {'/'.join(schemes)}-URLs sind erlaubt: {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as out:
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise DownloadError(f"{url}: {int(length)} Bytes sind mehr als das Limit von {max_bytes}")
            size = 0
            while chunk := response.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise DownloadError(f"{url}: Limit von {max_bytes} Bytes überschritten")
                out.write(chunk)
        os.replace(part, target)
    except (urllib.error.URLError, OSError) as error:
        raise DownloadError(f"{url}: {error}") from error
    finally:
        part.unlink(missing_ok=True)


def verify(path: Path, entry: dict, ignore_hash: bool, log) -> None:
    expected = entry.get("sha256")
    if not expected:
        return
    actual = sha256_of(path)
    if actual != expected:
        message = f"{path.name}: Prüfsumme weicht ab (erwartet {expected[:12]}..., erhalten {actual[:12]}...)"
        if not ignore_hash:
            raise DownloadError(message + ". Lizenz erneut prüfen und sources.yaml anpassen, oder --ignore-hash nutzen.")
        log(f"WARNUNG {message}")


def process_pack(pack: dict, dest: Path, *, dry_run, force, extract, max_bytes, timeout, ignore_hash, schemes, log) -> None:
    slug = pack["slug"]
    downloads = dest / "_downloads"
    target_dir = dest / slug
    log(f"{slug}  ({pack['license']})")
    unpacked_before = target_dir.is_dir() and any(target_dir.iterdir())
    skip_unpack = unpacked_before and not force
    for entry in pack["files"]:
        archive = downloads / local_name(slug, entry["name"])
        if dry_run:
            state = "vorhanden" if archive.exists() and not force else "würde geladen"
            log(f"  {entry['name']}: {entry.get('bytes', '?')} Bytes, {state} von {entry['url']}")
            continue
        if archive.exists() and not force:
            verify(archive, entry, ignore_hash, log)
            log(f"  {entry['name']}: vorhanden, Prüfsumme ok")
        else:
            download(entry["url"], archive, max_bytes, timeout, schemes)
            verify(archive, entry, ignore_hash, log)
            log(f"  {entry['name']}: geladen ({archive.stat().st_size} Bytes)")
        if not extract or skip_unpack:
            continue
        if entry.get("extract"):
            count = extract_zip(archive, target_dir)
            log(f"  entpackt: {count} Dateien nach {target_dir}")
        else:
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / entry["name"]).write_bytes(archive.read_bytes())
            log(f"  kopiert: {target_dir / entry['name']}")
    if extract and skip_unpack and not dry_run:
        log(f"  {target_dir} existiert schon, nicht erneut entpackt (--force überschreibt)")


def pack_status(pack: dict, dest: Path) -> str:
    downloads = dest / "_downloads"
    have = all((downloads / local_name(pack["slug"], f["name"])).exists() for f in pack["files"])
    extracted = (dest / pack["slug"]).is_dir() and any((dest / pack["slug"]).iterdir())
    return "geladen und entpackt" if have and extracted else "entpackt (ohne Archiv)" if extracted else "geladen" if have else "fehlt"


def run(config: dict, dest: Path, *, names=None, everything=False, dry_run=False, force=False, extract=True,
        max_mb=100.0, timeout=60.0, ignore_hash=False, schemes=("https",), log=print) -> int:
    """Gibt die Anzahl fehlgeschlagener Packs zurück."""
    failures = 0
    for pack in select_packs(config, names, everything):
        try:
            process_pack(pack, dest, dry_run=dry_run, force=force, extract=extract, max_bytes=int(max_mb * 1024 * 1024),
                         timeout=timeout, ignore_hash=ignore_hash, schemes=schemes, log=log)
        except DownloadError as error:
            failures += 1
            log(f"  FEHLER {error}")
    return failures


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/sources.yaml"))
    ap.add_argument("--dest", type=Path, default=None, help="Zielordner, Standard: raw_dir aus configs/data.yaml")
    ap.add_argument("--packs", nargs="+", metavar="SLUG", help="nur diese Packs, Standard: alle mit default: true")
    ap.add_argument("--all", action="store_true", help="alle Packs aus der Config, auch Entwicklungsdaten")
    ap.add_argument("--list", action="store_true", help="Packs und Status anzeigen und beenden")
    ap.add_argument("--dry-run", action="store_true", help="nichts laden, nur anzeigen")
    ap.add_argument("--force", action="store_true", help="auch vorhandene Dateien erneut laden und entpacken")
    ap.add_argument("--no-extract", action="store_true", help="nur laden, nicht entpacken")
    ap.add_argument("--max-mb", type=float, default=100.0, help="Größenlimit pro Datei in MB (Standard 100)")
    ap.add_argument("--timeout", type=float, default=60.0, help="Zeitlimit pro Verbindung in Sekunden")
    ap.add_argument("--ignore-hash", action="store_true", help="abweichende Prüfsummen nur melden statt abzubrechen")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(errors="replace")
    config = load_config(args.config)
    dest = args.dest or Path(load_config("configs/data.yaml")["raw_dir"])
    if args.list:
        for pack in config["packs"]:
            marker = "Standard" if pack.get("default") else "optional"
            print(f"{pack['slug']:<22} {pack_status(pack, dest):<24} {marker:<9} {pack['license']}")
        return 0
    try:
        failures = run(config, dest, names=args.packs, everything=args.all, dry_run=args.dry_run, force=args.force,
                       extract=not args.no_extract, max_mb=args.max_mb, timeout=args.timeout, ignore_hash=args.ignore_hash)
    except DownloadError as error:
        print(f"FEHLER {error}", file=sys.stderr)
        return 2
    if not args.dry_run and not failures:
        print("Fertig. Die Credits-Dateien der Packs aufbewahren, die Lizenzen verlangen Namensnennung (siehe docs/befehle.md).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
