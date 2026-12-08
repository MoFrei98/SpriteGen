import base64
import io
import json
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


# --- Nachbarn (POST /generate, LoRA-Inpainting) ---------------------------------------------------------------------

def neighbor_card(color, size=SIZE, card_size=64):
    sprite = np.full((size, size, 3), color, dtype=np.uint8)
    sprite[~hex_mask(size, size)] = (255, 0, 255)
    return server.card_png(sprite, card_size)


def post(url, body):
    """(Status, Header, Inhalt) einer POST-Anfrage; `body` als dict (JSON) oder schon als Bytes."""
    data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class FakeNeighborModel(FakeModel):
    """Wie das LoRA: nutzt Nachbarn und merkt sich, was ankam."""
    supports_neighbors, size = True, SIZE

    def __init__(self):
        super().__init__()
        self.received = []

    def sprite(self, cls, seed, neighbors=None):
        self.received.append(neighbors)
        return super().sprite(cls, seed)


@pytest.fixture
def live_neighbors():
    card_server = server.CardServer(("127.0.0.1", 0), CARD_TYPES, card_size=64, seed=5)
    model = FakeNeighborModel()
    card_server.attach(model)
    threading.Thread(target=card_server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{card_server.server_address[1]}", card_server, model
    card_server.shutdown()
    card_server.server_close()


def test_post_hands_the_neighbour_sprites_to_a_model_that_uses_them(live_neighbors):
    base, _, model = live_neighbors
    body = {"type": "natur", "neighbors": {"nw": b64(neighbor_card((10, 20, 30))),
                                           "e": "data:image/png;base64," + b64(neighbor_card((200, 100, 0)))}}
    status, headers, data = post(f"{base}/generate", body)
    assert status == 200 and headers["Content-Type"] == "image/png" and Image.open(io.BytesIO(data)).size == (64, 64)
    assert headers["X-Neighbor-Mode"] == "inpaint" and headers["X-Neighbors"] == "e,nw"  # Reihenfolge wie DIRECTIONS
    (received,) = model.received
    mask = hex_mask(SIZE, SIZE)
    assert set(received) == {"e", "nw"}
    assert {tuple(c) for c in received["e"][mask]} == {(200, 100, 0)}  # Karte von 64 px zurück auf 16 px
    assert {tuple(c) for c in received["nw"][mask]} == {(10, 20, 30)}
    assert headers["X-Seed"] == "5"


def test_post_without_neighbours_is_the_same_as_get(live_neighbors):
    base, _, model = live_neighbors
    for status, headers, _ in (post(f"{base}/generate", {"type": "natur"}), post(f"{base}/generate?type=natur", b""),
                               get(f"{base}/generate?type=natur")):
        assert status == 200 and headers["X-Neighbor-Mode"] == "none" and headers["X-Neighbors"] == ""
    assert model.received == [None, None, None]
    assert [seed for _, seed in model.calls] == [5, 6, 7]


def test_a_model_without_inpainting_takes_the_request_and_ignores_the_neighbours(live):
    base, _, model = live  # FakeModel wie das GAN: kennt keine Nachbarn
    status, headers, _ = post(f"{base}/generate", {"type": "natur", "neighbors": {"w": b64(neighbor_card((1, 2, 3)))}})
    assert status == 200 and headers["X-Neighbor-Mode"] == "ignored" and headers["X-Neighbors"] == "w"
    assert len(model.calls) == 1


def test_bad_neighbour_requests_get_a_short_message_and_cost_no_card(live_neighbors):
    base, card_server, model = live_neighbors
    good = b64(neighbor_card((1, 2, 3)))
    cases = [
        (b"{kein json", 400, "kein gültiges JSON"),
        (b"[1, 2]", 400, "JSON-Objekt"),
        ({"type": "natur", "neighbors": ["e"]}, 400, "neighbors muss ein Objekt sein"),
        ({"type": "natur", "neighbors": {"n": good}}, 400, "Unbekannte Richtung n"),
        ({"type": "natur", "neighbors": {"e": "%%%"}}, 400, "Nachbar e: kein gültiges base64"),
        ({"type": "natur", "neighbors": {"e": 5}}, 400, "Nachbar e: erwartet wird ein PNG"),
        ({"type": "natur", "neighbors": {"se": b64(b"kein Bild")}}, 400, "Nachbar se: kein lesbares Bild"),
        ({"neighbors": {"e": good}}, 400, "Unbekannte Kartenart ''"),
        ({"type": "haus", "neighbors": {"e": good}}, 404, "Haus-Karten"),
    ]
    for body, code, text in cases:
        status, headers, data = post(f"{base}/generate", body)
        message = data.decode("utf-8")
        assert status == code and headers["Content-Type"].startswith("text/plain") and text in message, (body, message)
        assert len(message) <= 200
    assert model.calls == [] and card_server.count == 0
    assert post(f"{base}/karte", {"type": "natur"})[0] == 404


def test_info_says_whether_the_model_uses_neighbours(live, live_neighbors):
    for (base, _, _), mode in ((live, "none"), (live_neighbors, "inpaint")):
        status, headers, data = get(f"{base}/info")
        info = json.loads(data)
        assert status == 200 and headers["Content-Type"].startswith("application/json")
        assert info["neighbors"] == mode and info["directions"] == ["e", "ne", "nw", "w", "sw", "se"]
        assert info["card_types"] == {"natur": ["wiese", "wald"], "feld": [], "haus": []}
        assert (info["run"], info["task"], info["step"], info["cards"]) == ("fake", "gan", 12, 0)
        status_page = get(f"{base}/")[2].decode("utf-8")
        assert ("werden genutzt (Inpainting)" in status_page) == (mode == "inpaint")


def test_solid_server_mixes_in_the_neighbour_colour_so_the_game_can_check_the_wiring():
    card_server = server.CardServer(("127.0.0.1", 0), CARD_TYPES, card_size=64, seed=0)
    model = server.SolidModel(list(CARD_TYPES))
    card_server.attach(model, {t: [t] for t in CARD_TYPES})
    threading.Thread(target=card_server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{card_server.server_address[1]}"
    try:
        black = neighbor_card((0, 0, 0), size=64, card_size=512)
        status, headers, body = post(f"{base}/generate", {"type": "feld", "neighbors": {"e": b64(black)}})
        assert status == 200 and headers["X-Neighbor-Mode"] == "inpaint"
        own = model.color("feld", 0)
        expected = tuple(round(c / 2) for c in own)  # Mitte zwischen eigener Farbe und Schwarz
        (color,) = {tuple(c) for c in np.asarray(Image.open(io.BytesIO(body))).reshape(-1, 3)}
        assert color == expected and headers["X-Color"] == "#{:02x}{:02x}{:02x}".format(*expected)
    finally:
        card_server.shutdown()
        card_server.server_close()


def test_live_lora_paints_into_its_neighbours_and_the_gan_ignores_them(world):
    lora = server.LiveModel(RunDir(world / "runs" / "l"), reference=world / "data")
    gan = server.LiveModel(RunDir(world / "runs" / "g"), reference=world / "data")
    assert lora.supports_neighbors and not gan.supports_neighbors
    mask = hex_mask(SIZE, SIZE)
    green = {d: np.full((SIZE, SIZE, 3), (20, 160, 40), dtype=np.uint8) for d in ("e", "ne", "w")}
    red = {d: np.full((SIZE, SIZE, 3), (220, 30, 30), dtype=np.uint8) for d in ("e", "ne", "w")}
    plain = lora.sprite("wald", 3)
    with_green = lora.sprite("wald", 3, neighbors=green)
    assert with_green.shape == (SIZE, SIZE, 3) and (with_green[~mask] == (255, 0, 255)).all()
    assert np.array_equal(with_green, lora.sprite("wald", 3, neighbors=green))  # gleiche Nachbarn, gleiches Sprite
    assert not np.array_equal(with_green, plain)
    assert not np.array_equal(with_green, lora.sprite("wald", 3, neighbors=red))
    assert np.array_equal(gan.sprite("wald", 3, neighbors=green), gan.sprite("wald", 3))
