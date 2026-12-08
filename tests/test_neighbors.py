import io

import numpy as np
import pytest
import torch
from PIL import Image

from spritegen.data.hexify import WIDTH_PER_HEIGHT, hex_mask
from spritegen.generation import neighbors as nb
from spritegen.generation.cards import card_png
from spritegen.models.diffusion import sd

from .tiny_sd import tiny_components

MAGENTA = (255, 0, 255)
COLORS = {"e": (200, 0, 0), "ne": (0, 200, 0), "nw": (0, 0, 200), "w": (200, 200, 0), "sw": (0, 200, 200),
          "se": (200, 0, 200)}


def solid(size, color):
    return np.full((size, size, 3), color, dtype=np.uint8)


def png(array: np.ndarray, mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("size", [16, 64])
def test_pixels_outside_the_hex_belong_to_the_six_neighbours_of_the_full_lattice(size):
    width, rows = size * WIDTH_PER_HEIGHT, size * 0.75
    lattice = {(i, j): (i * width + j * width / 2, j * rows) for i in range(-3, 4) for j in range(-3, 4)}
    ring = {"e": (1, 0), "ne": (1, -1), "nw": (0, -1), "w": (-1, 0), "sw": (-1, 1), "se": (0, 1)}
    offsets = nb.neighbor_offsets(size)
    for direction, key in ring.items():
        assert np.allclose(lattice[key], offsets[direction])  # dieselben Mittelpunkte wie das Gitter des Naht-Scores
    keys = list(lattice)
    ys, xs = np.mgrid[0:size, 0:size] + 0.5 - size / 2
    nearest = np.stack([(xs - cx) ** 2 + (ys - cy) ** 2 for cx, cy in lattice.values()]).argmin(axis=0)
    owner = nb.lattice_owner(size)
    mask = hex_mask(size, size)
    assert mask[owner == -1].all()  # was zur eigenen Wabe gehört, erzeugt das Modell
    for index, direction in enumerate(nb.DIRECTIONS):
        expected = np.vectorize(lambda k: keys[k] == ring[direction])(nearest)
        assert np.array_equal(owner == index, expected)
    assert set(np.unique(owner[~mask])) <= set(range(6))  # kein Pixel gehört zum zweiten Ring


@pytest.mark.parametrize("size", [16, 64])
def test_compose_puts_each_neighbour_on_its_side_and_leaves_the_hex_free(size):
    mask = hex_mask(size, size)
    canvas = nb.compose({d: solid(size, c) for d, c in COLORS.items()}, mask, MAGENTA)
    assert (canvas[mask] == MAGENTA).all()
    corners = {(size // 2, size - 1): "e", (0, size - 1): "ne", (0, 0): "nw", (size // 2, 0): "w",
               (size - 1, 0): "sw", (size - 1, size - 1): "se"}
    for (y, x), direction in corners.items():
        assert tuple(canvas[y, x]) == COLORS[direction], direction
    assert not (canvas[~mask] == MAGENTA).all(axis=-1).any()  # mit allen sechs Nachbarn bleibt außen nichts frei

    only_east = nb.compose({"e": solid(size, COLORS["e"])}, mask, MAGENTA)
    east = (only_east == COLORS["e"]).all(axis=-1)
    assert east.any() and (np.nonzero(east)[1] > size // 2).all()
    assert (only_east[~east] == MAGENTA).all()  # ohne Nachbar Hintergrund wie im Training


def test_compose_continues_the_neighbour_across_the_shared_edge():
    size = 64
    ys, xs = np.mgrid[0:size, 0:size]
    coded = np.stack([xs * 4, ys * 4, np.zeros_like(xs)], axis=-1).astype(np.uint8)  # Rot = Spalte, Grün = Zeile
    mask = hex_mask(size, size)
    canvas = nb.compose({d: coded for d in nb.DIRECTIONS}, mask, MAGENTA)
    owner = nb.lattice_owner(size)
    for index, (dx, dy) in enumerate(nb.neighbor_offsets(size).values()):
        chosen = (owner == index) & ~mask
        assert np.array_equal(canvas[chosen][:, 0] // 4, np.floor(xs[chosen] + 0.5 - dx).astype(int))
        assert np.array_equal(canvas[chosen][:, 1] // 4, np.floor(ys[chosen] + 0.5 - dy).astype(int))
    # ganz rechts in der Mittelzeile liegt der linke Rand des östlichen Nachbarn: dieselbe Zeile, seine Spalte 8
    assert canvas[32, 63, 0] // 4 == 8 and canvas[32, 63, 1] // 4 == 32


@pytest.mark.parametrize("size", [16, 64])
def test_compose_with_a_band_keeps_only_a_strip_of_the_neighbours(size):
    from scipy.ndimage import distance_transform_edt

    mask = hex_mask(size, size)
    band = nb.context_band(size)
    assert band == {16: 1, 64: 4}[size]
    full = nb.compose({d: solid(size, c) for d, c in COLORS.items()}, mask, MAGENTA)
    strip = nb.compose({d: solid(size, c) for d, c in COLORS.items()}, mask, MAGENTA, band=band)
    distance = distance_transform_edt(~mask)
    near = ~mask & (distance <= band)
    assert np.array_equal(strip[near], full[near])  # direkt an der Wabe dieselben Nachbarpixel
    assert (strip[distance > band] == MAGENTA).all()  # weiter außen Hintergrund wie im Training
    assert (strip[mask] == MAGENTA).all()
    assert (distance > band).any() and near.any()
    seen = {tuple(c) for c in strip[near]}
    assert seen == set(COLORS.values())  # jeder Nachbar ist im Streifen vertreten


def test_compose_rejects_unknown_directions_and_wrong_sizes():
    mask = hex_mask(16, 16)
    with pytest.raises(ValueError, match="unbekannte Richtung n"):
        nb.compose({"n": solid(16, (0, 0, 0))}, mask, MAGENTA)
    with pytest.raises(ValueError, match="Nachbar e"):
        nb.compose({"e": solid(8, (0, 0, 0))}, mask, MAGENTA)


@pytest.mark.parametrize("size,card_size", [(64, 512), (16, 64)])
def test_a_card_from_the_server_comes_back_as_the_same_sprite(size, card_size):
    rng = np.random.default_rng(0)
    sprite = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    mask = hex_mask(size, size)
    sprite[~mask] = MAGENTA
    back = nb.read_neighbor(card_png(sprite, card_size), size)
    assert back.shape == (size, size, 3) and np.array_equal(back[mask], sprite[mask])
    assert not (back == MAGENTA).all(axis=-1).any()  # außen die Farbe des nächsten Pixels, nie Hintergrund


def test_read_neighbor_takes_any_size_and_rejects_unusable_images():
    wide = np.zeros((70, 90, 4), dtype=np.uint8)
    wide[..., :3], wide[..., 3] = (10, 120, 30), 255
    assert {tuple(c) for c in nb.read_neighbor(png(wide, "RGBA"), 64).reshape(-1, 3)} == {(10, 120, 30)}
    tall = np.full((90, 50, 3), (90, 60, 30), dtype=np.uint8)  # schmaler als die Wabe: außen Transparenz, aufgefüllt
    assert {tuple(c) for c in nb.read_neighbor(png(tall), 16).reshape(-1, 3)} == {(90, 60, 30)}
    with pytest.raises(ValueError, match="keine sichtbaren Pixel"):
        nb.read_neighbor(png(np.zeros((32, 32, 4), dtype=np.uint8), "RGBA"), 16)
    with pytest.raises(ValueError, match="kein lesbares Bild"):
        nb.read_neighbor(b"kein Bild", 16)


def test_known_latent_mask_matches_the_hex_when_a_latent_is_one_sprite_pixel():
    mask = hex_mask(16, 16)
    assert np.array_equal(nb.known_latent_mask(mask, 8, 8), ~mask)
    assert np.array_equal(nb.known_latent_mask(mask, 2, 2), ~mask)
    coarse = nb.known_latent_mask(mask, 1, 2)  # ein Latent fasst 2×2 Sprite-Pixel: vorgegeben nur ganz außerhalb
    assert coarse.shape == (8, 8)
    assert np.array_equal(coarse, (~mask).reshape(8, 2, 8, 2).all(axis=(1, 3)))
    with pytest.raises(ValueError, match="nicht durch den VAE-Faktor"):
        nb.known_latent_mask(hex_mask(15, 15), 1, 2)


def test_mean_color_averages_the_neighbours_inside_their_hex():
    mask = hex_mask(16, 16)
    left, right = solid(16, (0, 0, 0)), solid(16, (200, 100, 50))
    left[~mask] = (255, 255, 255)  # außerhalb der Wabe zählt nicht
    assert nb.mean_color({"w": left, "e": right}, mask) == (100, 50, 25)


@pytest.fixture(scope="module")
def tiny():
    c = tiny_components()
    cond = sd.encode_prompts(c, ["pixeltile, forest"], torch.device("cpu"))
    uncond = sd.encode_prompts(c, [""], torch.device("cpu"))
    return c, cond, uncond


def sample(tiny, noise, **kw):
    c, cond, uncond = tiny
    return sd.sample_latents(c.unet, c.scheduler.config, cond, uncond, 4, 3.0, noise, **kw)


def test_inpainting_keeps_the_given_latents_and_generates_the_rest(tiny):
    noise = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(1))
    known = torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(2))
    plain = sample(tiny, noise)
    # alles vorgegeben: heraus kommt known selbst; nichts vorgegeben: wie ohne Inpainting
    assert torch.equal(sample(tiny, noise, known=known, keep=torch.ones(1, 1, 16, 16)), known)
    assert torch.equal(sample(tiny, noise, known=known, keep=torch.zeros(1, 1, 16, 16)), plain)

    keep = torch.from_numpy(~hex_mask(16, 16))[None, None]
    out = sample(tiny, noise, known=known, keep=keep)
    outside = keep.expand_as(out)
    assert torch.equal(out[outside], known[outside])
    assert not torch.allclose(out[~outside], plain[~outside])  # die Umgebung wirkt auf das Innere
    other = sample(tiny, noise, known=-known, keep=keep)
    assert not torch.allclose(other[~outside], out[~outside])  # andere Nachbarn, anderes Inneres
    with pytest.raises(ValueError, match="gehören zusammen"):
        sample(tiny, noise, known=known)
