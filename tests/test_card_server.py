import io
import socket
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from spritegen.data.hexify import hex_mask
from spritegen.generation import generate, server
from spritegen.training.runner import RunDir

from .test_generate import build_world, folder_of, gen_args
from .tiny_sd import SIZE

CARD_TYPES = {"natur": ["wiese", "wald"], "feld": ["feld"], "haus": []}


class FakeModel:
    run, task, step, classes = "fake", "gan", 12, ["wiese", "wald"]
    title = "Lauf fake (gan), Schritt 12"

    def __init__(self):
        self.calls = []

    def sprite(self, cls, seed):
        self.calls.append((cls, seed))
        if seed == 999:
            raise RuntimeError("CUDA out of memory")
        image = np.full((SIZE, SIZE, 3), (seed % 256, 100 * self.classes.index(cls), 0), dtype=np.uint8)
        image[~hex_mask(SIZE, SIZE)] = (255, 0, 255)
        return image


@pytest.fixture
def live():
    card_server = server.CardServer(("127.0.0.1", 0), CARD_TYPES, card_size=64, seed=5)
    model = FakeModel()
    card_server.attach(model)
    thread = threading.Thread(target=card_server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{card_server.server_address[1]}", card_server, model
    card_server.shutdown()
    card_server.server_close()


def get(url):
    """(Status, Header, Inhalt), wie UnityWebRequest sie bekommt, auch bei Fehlerstatus."""
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def test_generate_answers_with_a_card_png(live):
    base, _, model = live
    status, headers, body = get(f"{base}/generate?type=natur")
    assert status == 200 and headers["Content-Type"] == "image/png" and int(headers["Content-Length"]) == len(body)
    card = Image.open(io.BytesIO(body))
    assert card.format == "PNG" and card.mode == "RGB" and card.size == (64, 64)
    assert (255, 0, 255) not in {tuple(c) for c in np.asarray(card).reshape(-1, 3)}
    assert headers["X-Seed"] == "5" and headers["X-Sprite-Class"] in ("wiese", "wald")
    assert get(f"{base}/generate?type=natur")[1]["X-Seed"] == "6"  # jede Karte ein neuer Seed
    assert model.calls[0] == (headers["X-Sprite-Class"], 5)


def test_card_types_with_several_classes_draw_each_of_them(live):
    base, _, _ = live
    drawn = {get(f"{base}/generate?type=natur")[1]["X-Sprite-Class"] for _ in range(30)}
    assert drawn == {"wiese", "wald"}


def test_errors_are_short_plain_text_for_the_panel(live):
    base, card_server, _ = live
    cases = {"type=haus": (404, "Haus-Karten"), "type=feld": (404, "kennt wiese, wald"),
             "type=berg": (400, "Unbekannte Kartenart 'berg'"), "": (400, "bekannt: natur, feld, haus")}
    for query, (code, text) in cases.items():
        status, headers, body = get(f"{base}/generate?{query}")
        message = body.decode("utf-8")
        assert status == code and headers["Content-Type"].startswith("text/plain") and text in message
        assert len(message) <= 200  # mehr zeigt HttpCardSource nicht
    status, _, body = get(f"{base}/karte")
    assert status == 404 and "/generate?type=" in body.decode("utf-8")

    card_server.base_seed, card_server.count = 999, 0
    status, _, body = get(f"{base}/generate?type=natur")
    assert status == 500 and "CUDA out of memory" in body.decode("utf-8")


def test_status_page_names_run_and_mapping(live):
    base, _, _ = live
    status, _, body = get(f"{base}/")
    text = body.decode("utf-8")
    assert status == 200 and "Lauf fake (gan), Schritt 12" in text
    assert "natur: wiese, wald" in text and "haus: kein Modell" in text


def test_second_server_on_the_same_port_fails_instead_of_sharing_it(tmp_path, live, capsys):
    base, card_server, _ = live
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "state.json").write_text("{}", encoding="utf-8")
    port = str(card_server.server_address[1])
    assert server.main(["--run", "r", "--runs-dir", str(tmp_path / "runs"), "--port", port, "--device", "cpu"]) == 4
    assert f"Port {port} ist nicht frei" in capsys.readouterr().err
    assert server.main(["--run", "gibt-es-nicht", "--runs-dir", str(tmp_path / "runs")]) == 2


def test_solid_sprites_are_one_colour_per_card_type_and_shade_per_seed():
    card_types = ["wiese", "wald", "feld"]  # drei der Arten aus configs/game.yaml
    model = server.SolidModel(card_types, size=SIZE)
    mask = hex_mask(SIZE, SIZE)
    image = model.sprite("wiese", 3)
    assert {tuple(c) for c in image[mask]} == {model.color("wiese", 3)}
    assert (image[~mask] == (255, 0, 255)).all()
    for card_type in ("wiese", "wald"):
        red, green, blue = model.color(card_type, 3)
        assert green > red and green > blue  # Wiese hellgrün, Wald dunkelgrün, Feld gelb
    # nicht Seed 4: der ist zufällig fast so hell wie Seed 3 (0,842 zu 0,843) und ergibt dieselbe Farbe
    assert model.color("wiese", 3) == model.color("wiese", 3) != model.color("wiese", 5)
    assert len({model.color(t, 0) for t in card_types}) == 3
    assert len(model.color("berg", 0)) == 3  # unbekannte Kartenart bekommt trotzdem eine feste Farbe


def test_solid_server_answers_every_card_type_with_a_single_colour_card():
    card_server = server.CardServer(("127.0.0.1", 0), CARD_TYPES, card_size=64, seed=0)
    card_server.attach(server.SolidModel(list(CARD_TYPES)), {t: [t] for t in CARD_TYPES})
    threading.Thread(target=card_server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{card_server.server_address[1]}"
    try:
        for card_type in CARD_TYPES:
            status, headers, body = get(f"{base}/generate?type={card_type}")
            assert status == 200 and headers["X-Sprite-Class"] == card_type
            card = Image.open(io.BytesIO(body))
            assert card.mode == "RGB" and card.size == (64, 64)
            (color,) = {tuple(c) for c in np.asarray(card).reshape(-1, 3)}  # ganz einfarbig, die Wabe schneidet das Spiel
            assert "#{:02x}{:02x}{:02x}".format(*color) == headers["X-Color"]
        assert "einfarbige Testkarten" in get(f"{base}/")[2].decode("utf-8")
    finally:
        card_server.shutdown()
        card_server.server_close()


def test_solid_mode_needs_no_run_but_one_of_the_two(live, capsys):
    _, card_server, _ = live
    port = str(card_server.server_address[1])
    assert server.main(["--solid", "--port", port]) == 4  # bindet vor allem anderen, kein Lauf nötig
    with pytest.raises(SystemExit):
        server.main([])
    with pytest.raises(SystemExit):
        server.main(["--solid", "--run", "g"])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        yield build_world(tmp_path_factory.mktemp("world"), monkeypatch, shape="hex")


def first_generated(world, run, cls):
    return np.asarray(Image.open(folder_of(world, run) / "snap" / cls / f"{cls}_0001.png").convert("RGB"))


def test_live_gan_sprite_is_the_sprite_generate_writes(world):
    assert generate.main(gen_args(world, "g", "--per-class", "3", "--seed", "0")) == 0
    model = server.LiveModel(RunDir(world / "runs" / "g"), reference=world / "data")
    assert (model.task, model.step, model.classes) == ("gan", 12, ["wiese", "wald"])
    for index, cls in enumerate(model.classes):
        # generate zieht das Rauschen der Klasse mit Seed seed * 1_000_003 + index, die erste Zeile ist das erste Sprite
        assert np.array_equal(model.sprite(cls, index), first_generated(world, "g", cls))


def test_live_lora_sprite_matches_generate(world):
    # build_world ersetzt SD 1.5 für das ganze Modul durch winzige Zufallsmodelle
    assert generate.main(gen_args(world, "l", "--per-class", "2", "--seed", "0")) == 0
    live = server.LiveModel(RunDir(world / "runs" / "l"), reference=world / "data").sprite("wald", 1)
    expected = first_generated(world, "l", "wald")
    assert live.shape == expected.shape == (SIZE, SIZE, 3)
    assert np.mean(live == expected) > 0.95  # Batch 1 statt 2 kann einzelne Pixel minimal verschieben
    outside = ~hex_mask(SIZE, SIZE)
    assert (live[outside] == (255, 0, 255)).all()
