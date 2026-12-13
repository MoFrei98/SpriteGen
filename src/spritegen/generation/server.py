"""Live-Server für DorfGen: erzeugt jede Karte auf Anfrage aus dem Snapshot eines Laufs (cDCGAN oder LoRA).

Protokoll wie HttpCardSource.cs im Spiel:
    GET /generate?type=<wiese|wald|feld|haus>   200 und PNG im Kartenformat (cards.py), sonst Status ab 400 und
                                                Klartext, den das Spiel im Panel zeigt
    POST /generate                              dasselbe mit den Nachbarn der Zelle, JSON (Content-Type
                                                application/json):
                                                {"type": "wald", "neighbors": {"e": "<PNG base64>", "nw": "..."}}
    GET /                                       Klartext: Lauf, Schritt, welche Klassen zu welcher Kartenart gehören
    GET /info                                   dasselbe als JSON, mit "neighbors": "inpaint" oder "none"

Jede Karte entsteht wie in `generate` (Modell, Zuschnitt auf die Wabe, Palette-Snap auf die Referenzpalette) und wird
dann ins Kartenformat gebracht. Der Seed jeder Karte steht im Protokoll und im Antwortkopf X-Seed. Er legt auch fest,
welche Klasse eine Kartenart bekommt, wenn configs/game.yaml ihr mehrere Klassen zuordnet.

Nachbarn (Entscheidung vom 07.12.2026: nur im Spiel, nur das LoRA, im Spiel zuschaltbar): Richtungen e, ne, nw, w, sw,
se wie in neighbors.py, jede höchstens einmal, nur belegte Zellen. Am einfachsten schickt das Spiel die PNG-Bytes
zurück, die es für die Nachbarkarte bekommen hat, sonst die Textur der Karte als PNG. Das LoRA malt die neue Wabe in
die Ränder der Nachbarn hinein (Inpainting). Das GAN kann das nicht, es nimmt die Anfrage an und erzeugt wie ohne
Nachbarn. Antwortkopf X-Neighbor-Mode: inpaint, ignored (Nachbarn kamen an, das Modell nutzt sie nicht) oder none,
X-Neighbors: die Richtungen, die ankamen. Ohne Nachbarn ist POST gleich GET.

Aufruf:
    card-server --run gan-001
    card-server --run lora-001 --step 3000 --cfg 5 --port 8000 --seed 7
    card-server --solid                     ohne Modell: einfarbige Waben, zum Prüfen der Verbindung zum Spiel

Der Server lauscht nur auf 127.0.0.1: Unity erlaubt unverschlüsseltes HTTP nur zu localhost.
"""

import argparse
import base64
import binascii
import json
import os
import random
import secrets
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import yaml

from spritegen.data.hexify import hex_mask
from spritegen.data.shape import cut_to_shape, sprite_mask
from spritegen.evaluation.palette import reference_palettes
from spritegen.generation.cards import card_classes, card_png, load_game_config
from spritegen.generation.generate import pick_snapshot
from spritegen.generation.neighbors import (DIRECTIONS, compose, context_band, known_latent_mask, mean_color,
                                           read_neighbor)
from spritegen.generation.snap import grid_snap
from spritegen.models.diffusion import sd
from spritegen.models.gan.cdcgan import load_generator
from spritegen.training.common import pick_device
from spritegen.training.lora import load_lora_snapshot
from spritegen.training.runner import RunDir, RunState
from spritegen.utils.paths import project_path, runs_dir

MAX_BODY = 32 * 1024 * 1024  # sechs Nachbarn als PNG, auch bei großen Karten weit darunter


class LiveModel:
    """Hält das Modell eines Laufs geladen und erzeugt einzelne Sprites, genau wie `generate` sie nach snap/ schreibt."""

    def __init__(self, run: RunDir, step: int | None = None, device: torch.device = torch.device("cpu"),
                 reference: Path | None = None, steps: int | None = None, cfg_scale: float | None = None,
                 negative: str | None = None):
        self.run, self.device = run.path.name, device
        self.task = RunState.load(run.state).task
        data = yaml.safe_load(run.config.read_text(encoding="utf-8")).get("data") or {}
        self.background = tuple(data.get("background", (255, 0, 255)))
        self.step, snapshot = pick_snapshot(run, step)
        snap = torch.load(snapshot, map_location="cpu", weights_only=True)
        self.classes = list(snap["classes"])
        self.size = int(snap["model"].get("image_size", 64))
        self.mask = sprite_mask(data.get("shape", "square"), self.size)
        self.palettes = reference_palettes(Path(reference) if reference else project_path(data["root"]),
                                           self.classes, self.mask)

        if self.task == "gan":
            self.generator, _ = load_generator(snapshot, device)
            self.z_dim = snap["model"]["z_dim"]
        elif self.task == "lora":
            c, snap = load_lora_snapshot(snapshot, device)
            model, defaults = snap["model"], snap["sample"]
            self.components, self.dtype, self.cell = c, sd.DTYPES[model["dtype"]], int(model["upscale"])
            self.steps = steps or int(defaults["steps"])
            self.cfg_scale = float(defaults["cfg"] if cfg_scale is None else cfg_scale)
            negative = defaults["negative"] if negative is None else negative
            self.vae_factor = 2 ** (len(c.vae.config.block_out_channels) - 1)
            self.side = self.size * self.cell // self.vae_factor
            with torch.no_grad():
                self.cond = sd.encode_prompts(c, [snap["captions"][cls] for cls in self.classes], device)
                self.uncond = sd.encode_prompts(c, [negative], device)
        else:
            raise ValueError(f"Unbekannte Aufgabe {self.task}")

    @property
    def title(self) -> str:
        return f"Lauf {self.run} ({self.task}), Schritt {self.step}"

    @property
    def supports_neighbors(self) -> bool:
        """Nur das LoRA kann Nachbarn nutzen (Inpainting), und nur bei Waben, die ein Gitter haben."""
        return self.task == "lora" and self.mask is not None

    @torch.no_grad()
    def sprite(self, cls: str, seed: int, neighbors: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Ein Sprite [H, W, 3] uint8 der Klasse `cls`: auf der Palette, außerhalb der Wabe die Hintergrundfarbe.

        `neighbors` (Richtung -> Sprite [H, W, 3], siehe neighbors.py): Das LoRA malt die Wabe in die Ränder der
        Nachbarn hinein. Ohne Nachbarn, beim GAN und bei Quadraten entsteht das Sprite wie in `generate`.
        """
        index = self.classes.index(cls)
        noise_gen = torch.Generator().manual_seed(seed)
        if self.task == "gan":
            noise = torch.randn(1, self.z_dim, generator=noise_gen).to(self.device)
            labels = torch.full((1,), index, dtype=torch.long, device=self.device)
            image = self.generator(noise, labels).clamp(-1, 1)
            raw = ((image + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()[0]
        else:
            c = self.components
            noise = torch.randn(1, 4, self.side, self.side, generator=noise_gen).to(self.device)
            known = keep = None
            if neighbors and self.supports_neighbors:
                known, keep = self._context_latents(neighbors)
            latents = sd.sample_latents(c.unet, c.scheduler.config, self.cond[index:index + 1], self.uncond, self.steps,
                                        self.cfg_scale, noise, self.dtype, known=known, keep=keep)
            raw = grid_snap(sd.decode_latents(c.vae, c.scaling, latents)[0], self.cell)
        raw = cut_to_shape(raw, self.mask, self.background)
        return self.palettes[cls].snap(raw, self.mask, self.background)

    def _context_latents(self, neighbors: dict[str, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """Latents der Leinwand mit den Nachbarn (wie im Training: vergrößert, VAE-Mittelwert, skaliert) und die Maske
        der Latent-Pixel, die vorgegeben bleiben."""
        c = self.components
        canvas = compose(neighbors, self.mask, self.background, band=context_band(self.size))
        pixels = torch.from_numpy(canvas).permute(2, 0, 1)[None].float() / 127.5 - 1
        mean, _ = sd.encode_latents(c.vae, sd.upscale(pixels, self.cell).to(self.device))
        keep = torch.from_numpy(known_latent_mask(self.mask, self.cell, self.vae_factor))[None, None]
        return mean.float() * c.scaling, keep.to(self.device)


class SolidModel:
    """Ohne Modell: einfarbige Waben, je Kartenart ein Farbton, jede Karte etwas heller oder dunkler (je nach Seed).

    Zum Prüfen der Verbindung zum Spiel, ohne GPU, Lauf oder Daten. Die Karten laufen durch dasselbe Kartenformat wie
    echte Sprites. Weil außerhalb der Wabe die Randfarbe steht, ist das PNG ganz einfarbig, die Wabe schneidet das Spiel.
    Mit Nachbarn liegt die Farbe in der Mitte zwischen der eigenen und der mittleren Farbe der Nachbarn. So zeigt sich
    im Spiel ohne GPU, ob die Nachbarn ankommen.
    """

    COLORS = {"wiese": (110, 170, 80), "wald": (45, 105, 50), "feld": (200, 165, 60), "haus": (170, 80, 60)}
    title = "einfarbige Testkarten (kein Modell)"
    run, task, step = "einfarbig", "test", 0
    supports_neighbors = True

    def __init__(self, card_types: list[str], size: int = 64, background: tuple[int, int, int] = (255, 0, 255)):
        self.classes = list(card_types)
        self.size, self.mask, self.background = size, hex_mask(size, size), background

    def color(self, card_type: str, seed: int, neighbors: dict[str, np.ndarray] | None = None) -> tuple[int, int, int]:
        base = self.COLORS.get(card_type) or tuple(random.Random(card_type).randrange(40, 216) for _ in range(3))
        shade = random.Random(seed).uniform(0.7, 1.3)
        own = tuple(min(255, round(c * shade)) for c in base)
        if not neighbors:
            return own
        return tuple(round((a + b) / 2) for a, b in zip(own, mean_color(neighbors, self.mask)))

    def sprite(self, cls: str, seed: int, neighbors: dict[str, np.ndarray] | None = None) -> np.ndarray:
        image = np.empty((*self.mask.shape, 3), dtype=np.uint8)
        image[:] = self.background
        image[self.mask] = self.color(cls, seed, neighbors)
        return image


class CardError(Exception):
    """Fehler, den das Spiel als Meldung zeigt (HttpCardSource zeigt höchstens 200 Zeichen)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class CardServer(ThreadingHTTPServer):
    daemon_threads = True
    # Unter Windows erlaubt SO_REUSEADDR einen zweiten Server auf demselben Port, ohne Fehler. Dann wüsste niemand,
    # welcher antwortet. Ohne die Option schlägt der zweite Start mit "Port belegt" fehl.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple[str, int], card_types: dict[str, list[str] | None], card_size: int, seed: int):
        super().__init__(address, CardHandler)
        self.card_types, self.card_size = card_types, card_size
        self.model = None  # wird nach dem Binden geladen, Anfragen warten so lange in der Warteschlange
        self.mapping: dict[str, list[str]] = {}
        self.base_seed, self.count = seed, 0
        self.lock = threading.Lock()  # eine GPU, eine Erzeugung zur Zeit

    def attach(self, model, mapping: dict[str, list[str]] | None = None) -> None:
        """Modell einhängen. Ohne `mapping` gilt die Zuordnung aus game.yaml, beschränkt auf die Klassen des Modells."""
        self.model = model
        self.mapping = mapping if mapping is not None else card_classes(self.card_types, list(model.classes))

    @property
    def neighbor_mode(self) -> str:
        """inpaint, wenn das Modell Nachbarn nutzt, sonst none."""
        return "inpaint" if getattr(self.model, "supports_neighbors", False) else "none"

    def read_neighbors(self, neighbors: dict[str, bytes]) -> dict[str, np.ndarray]:
        """Bilder der Nachbarn -> Sprites in der Größe des Modells. Fehler als CardError 400 mit der Richtung."""
        unknown = sorted(set(neighbors) - set(DIRECTIONS))
        if unknown:
            raise CardError(400, f"Unbekannte Richtung {', '.join(unknown)}, erlaubt: {', '.join(DIRECTIONS)}")
        size = getattr(self.model, "size", 64)
        sprites = {}
        for direction in DIRECTIONS:
            if direction in neighbors:
                try:
                    sprites[direction] = read_neighbor(neighbors[direction], size)
                except ValueError as error:
                    raise CardError(400, f"Nachbar {direction}: {error}") from error
        return sprites

    def card(self, card_type: str, neighbors: dict[str, bytes] | None = None) -> tuple[bytes, dict]:
        """Karte als PNG und Angaben dazu. `neighbors`: Richtung -> Bild (PNG/JPG) der belegten Nachbarzellen."""
        if card_type not in self.card_types:
            raise CardError(400, f"Unbekannte Kartenart '{card_type}', bekannt: {', '.join(self.card_types)}")
        classes = self.mapping.get(card_type)
        if not classes:
            raise CardError(404, f"Für {card_type.capitalize()}-Karten gibt es kein Modell (Lauf {self.model.run} kennt "
                                 f"{', '.join(self.model.classes)}). Zuordnung in configs/game.yaml, card_types.")
        sprites = self.read_neighbors(neighbors or {})  # auch beim GAN prüfen, damit Fehler im Protokoll auffallen
        if not sprites:
            mode = "none"
        elif self.neighbor_mode == "inpaint":
            mode = "inpaint"
        else:
            mode = "ignored"
        used = sprites if mode == "inpaint" else None
        with self.lock:
            seed = self.base_seed + self.count
            self.count += 1
            cls = random.Random(seed).choice(classes)
            start = time.perf_counter()
            sprite = self.model.sprite(cls, seed, neighbors=used) if used else self.model.sprite(cls, seed)
        data = card_png(sprite, self.card_size)
        info = {"class": cls, "seed": seed, "ms": 1000 * (time.perf_counter() - start), "mode": mode,
                "neighbors": list(sprites)}
        if isinstance(self.model, SolidModel):  # zum Vergleich mit dem, was das Spiel zeigt
            info["color"] = "#{:02x}{:02x}{:02x}".format(*self.model.color(cls, seed, used))
        return data, info

    def status(self) -> str:
        lines = [f"SpriteGen-Kartenserver: {self.model.title}"]
        for card_type in self.card_types:
            lines.append(f"  {card_type}: {', '.join(self.mapping.get(card_type) or []) or 'kein Modell'}")
        if self.neighbor_mode == "inpaint":
            lines.append("Nachbarn: werden genutzt (Inpainting), POST /generate mit neighbors")
        else:
            lines.append("Nachbarn: werden nicht genutzt (nur das LoRA auf Waben kann Inpainting)")
        lines.append(f"Karten bisher: {self.count}")
        return "\n".join(lines)

    def info(self) -> dict:
        """Wie die Statusseite, maschinenlesbar. Das Spiel kann daran den Schalter für die Nachbarn freigeben."""
        return {"run": self.model.run, "task": self.model.task, "step": self.model.step,
                "card_types": {t: list(self.mapping.get(t) or []) for t in self.card_types},
                "neighbors": self.neighbor_mode, "directions": list(DIRECTIONS), "cards": self.count}


class CardHandler(BaseHTTPRequestHandler):
    server: CardServer
    server_version = "SpriteGenCards/1"

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self._send(200, self.server.status().encode("utf-8"), "text/plain; charset=utf-8")
            return
        if url.path == "/info":
            self._send(200, json.dumps(self.server.info(), ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return
        if url.path != "/generate":
            self._text(404, "Unbekannter Pfad, erwartet wird /generate?type=<kartenart>")
            return
        self._generate(parse_qs(url.query).get("type", [""])[0], {})

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/generate":
            self._text(404, "Unbekannter Pfad, erwartet wird POST /generate")
            return
        try:
            card_type, neighbors = self._read_request(parse_qs(url.query).get("type", [""])[0])
        except CardError as error:
            print(f"POST   -> Fehler {error.status}: {error}")
            self._text(error.status, str(error))
            return
        self._generate(card_type, neighbors)

    def _read_request(self, query_type: str) -> tuple[str, dict[str, bytes]]:
        """JSON {"type": ..., "neighbors": {Richtung: PNG base64}} -> (Kartenart, Richtung -> Bildbytes)."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError as error:
            raise CardError(400, "Content-Length fehlt oder ist keine Zahl") from error
        if length > MAX_BODY:
            raise CardError(413, f"Anfrage zu groß ({length} Bytes, höchstens {MAX_BODY})")
        raw = self.rfile.read(length) if length else b""
        if not raw.strip():
            return query_type, {}
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CardError(400, f"Anfrage ist kein gültiges JSON ({error})") from error
        if not isinstance(body, dict):
            raise CardError(400, "Anfrage muss ein JSON-Objekt sein: {\"type\": ..., \"neighbors\": {...}}")
        neighbors = body.get("neighbors") or {}
        if not isinstance(neighbors, dict):
            raise CardError(400, "neighbors muss ein Objekt sein: {\"e\": \"<PNG base64>\", ...}")
        images = {}
        for direction, text in neighbors.items():
            if not isinstance(text, str):
                raise CardError(400, f"Nachbar {direction}: erwartet wird ein PNG als base64-Text")
            try:
                images[direction] = base64.b64decode(text.split(",", 1)[-1], validate=True)  # auch data:image/png;base64,...
            except (binascii.Error, ValueError) as error:
                raise CardError(400, f"Nachbar {direction}: kein gültiges base64 ({error})") from error
        return str(body.get("type") or query_type), images

    def _generate(self, card_type: str, neighbors: dict[str, bytes]) -> None:
        try:
            data, info = self.server.card(card_type, neighbors)
        except CardError as error:
            print(f"{card_type or '?':6s} -> Fehler {error.status}: {error}")
            self._text(error.status, str(error))
            return
        except Exception as error:  # das Spiel zeigt die Meldung, das Protokoll hier den ganzen Fehler
            traceback.print_exc()
            self._text(500, f"Erzeugung fehlgeschlagen: {type(error).__name__}: {error}")
            return
        color = f", Farbe {info['color']}" if "color" in info else ""
        context = ""
        if info["neighbors"]:
            how = "Inpainting" if info["mode"] == "inpaint" else "nicht genutzt"
            context = f", Nachbarn {','.join(info['neighbors'])} ({how})"
        print(f"{card_type:6s} -> {info['class']:6s} Seed {info['seed']}{color}{context}, {info['ms']:.0f} ms")
        headers = {"X-Sprite-Class": info["class"], "X-Seed": str(info["seed"]), "X-Neighbor-Mode": info["mode"],
                   "X-Neighbors": ",".join(info["neighbors"])}
        if "color" in info:
            headers["X-Color"] = info["color"]
        self._send(200, data, "image/png", headers)

    def _text(self, status: int, message: str) -> None:
        self._send(status, message.encode("utf-8"), "text/plain; charset=utf-8")

    def _send(self, status: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            print("       Spiel hat die Anfrage abgebrochen (Szene verlassen oder Zeitlimit)")

    def log_message(self, format, *args):  # eigenes, kürzeres Protokoll in do_GET
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="Name des Laufs")
    source.add_argument("--solid", action="store_true",
                        help="ohne Modell: einfarbige Waben je Kartenart, zum Prüfen der Verbindung zum Spiel")
    ap.add_argument("--step", type=int, help="Snapshot-Schritt, Standard der neueste")
    ap.add_argument("--port", type=int, help="Standard server.port aus game.yaml (8000)")
    ap.add_argument("--seed", type=int, help="Seed der ersten Karte, jede weitere +1. Standard zufällig")
    ap.add_argument("--steps", type=int, help="LoRA: Entrauschungsschritte, Standard aus dem Snapshot")
    ap.add_argument("--cfg", type=float, help="LoRA: Guidance-Stärke, Standard aus dem Snapshot")
    ap.add_argument("--negative", help="LoRA: Negativprompt, Standard aus dem Snapshot")
    ap.add_argument("--reference", type=Path, help="Referenzsprites für die Palette, Standard der Trainingsordner des Laufs")
    ap.add_argument("--card-size", type=int, help="Kantenlänge der Karten in px, Standard card_size aus game.yaml")
    ap.add_argument("--config", type=Path, help="Standard configs/game.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--runs-dir", type=Path)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace", line_buffering=True)

    cfg = load_game_config(args.config)
    run = None if args.solid else RunDir((args.runs_dir or runs_dir()) / args.run)
    if run and not run.state.exists():
        print(f"Lauf {args.run} nicht gefunden in {run.path.parent}", file=sys.stderr)
        return 2
    server_cfg = cfg.get("server") or {}
    host, port = server_cfg.get("host", "127.0.0.1"), args.port or int(server_cfg.get("port", 8000))
    seed = secrets.randbelow(2 ** 31) if args.seed is None else args.seed
    try:  # zuerst binden: ist der Port belegt, erfährt man es vor dem Laden des Modells
        server = CardServer((host, port), cfg["card_types"], args.card_size or int(cfg.get("card_size", 512)), seed)
    except OSError as error:
        print(f"FEHLER Port {port} ist nicht frei ({error}). Läuft schon ein Server? Sonst --port wählen und die Adresse "
              f"am Objekt Kartenquelle im Spiel anpassen.", file=sys.stderr)
        return 4

    if args.solid:
        # jede Kartenart des Spiels bekommt Karten, auch eine ohne Modell (leere Liste in game.yaml)
        server.attach(SolidModel(list(cfg["card_types"])), {card_type: [card_type] for card_type in cfg["card_types"]})
        print(server.status())
        print(f"Seeds ab {seed}. Jede Karte steht hier mit ihrer Farbe, die das Spiel zeigen sollte.")
    else:
        device = pick_device(args.device)
        print(f"Lade {args.run} auf {device} ...")
        try:
            model = LiveModel(run, args.step, device, args.reference, args.steps, args.cfg, args.negative)
            server.attach(model)
            start = time.perf_counter()
            first = model.sprite(model.classes[0], seed)  # Aufwärmen, auch damit Fehler vor der ersten Karte auffallen
            seconds = time.perf_counter() - start
            if model.supports_neighbors:  # der VAE-Encoder fürs Inpainting braucht beim ersten Mal mehrere Sekunden
                model.sprite(model.classes[0], seed, neighbors={"e": first})
        except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
            print(f"FEHLER {error}", file=sys.stderr)
            server.server_close()
            return 3
        if model.task == "lora" and device.type == "cpu":
            print("WARNUNG LoRA auf der CPU: eine Karte dauert womöglich länger als das Zeitlimit des Spiels (120 s)")
        for card_type, wanted in cfg["card_types"].items():
            missing = [cls for cls in wanted or [] if cls not in model.classes]
            if missing:
                print(f"Hinweis: {card_type} nennt {', '.join(missing)}, das kennt der Lauf nicht")
        print(server.status())
        print(f"Erste Karte in {seconds:.1f} s. Seeds ab {seed}.")
    print(f"Bereit: http://{host}:{port}/generate?type=wiese  (Strg+C beendet)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
