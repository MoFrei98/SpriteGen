# SpriteGenLM

Python-Teil der Bachelorarbeit "Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites:
LoRA-Finetuning im Vergleich zu einer GAN-Baseline". Verglichen werden SD 1.5 mit LoRA und ein
von Grund auf trainiertes conditional GAN (cDCGAN mit DiffAugment). Das Spiel (Unity, DorfGen)
ist nicht Teil dieses Repos; es ruft die Modelle später über einen lokalen Python-Server auf.
Maßgeblich ist das Forschungsdesign (Word-Dokument, liegt nicht im Repo).

Die Tiles werden quadratisch trainiert und ausgewertet, die finale Hexform entsteht danach per
Maske (`hexmask`).

## Struktur

```
configs/
  data.yaml           Seed, Zielgröße, Klassen, Pfade, Hintergrund für transparente Pixel
  inventory.yaml      Packs, Schnittparameter, Lizenzen und Klassenzuordnung der Inventur
  inventory_tiny-town.yaml   dieselbe Inventur für das 16-px-Pack Tiny Town (nur Entwicklungsdaten)
data/                 nicht im Repo (Lizenzen, Größe)
  raw/                heruntergeladene Packs, je Pack ein Ordner (Originaldateien in _downloads/)
  processed/          verschiedene Tiles je Klasse plus manifest.csv (Herkunft pro Tile)
  augmented/          Flips und 90°-Drehungen, nur für richtungsneutrale Klassen
docs/                 Thesis-Handbuch
outputs/              Berichte, Checkpoints, Samples (nicht im Repo)
src/spritegen/
  data/               Dataset, Inventur, Augmentation, hexmask
  models/gan/         cDCGAN (noch leer)
  models/diffusion/   LoRA auf SD 1.5 (noch leer)
  training/           Trainingsläufe (noch leer)
  generation/         Export generierter Tiles als PNG
  evaluation/         KID, Paletten-Treue, Diversität (noch leer)
  utils/              Config, Seeding
tests/
```

## Setup

```bash
pip install -e ".[dev]"
```

PyTorch muss mit CUDA installiert sein (aktuell `2.13.0+cu130` auf der RTX 5070 Ti, 16 GB).
Falls pip die CPU-Variante zieht:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 --force-reinstall
```

## Datenquellen und Lizenzen

Die Trainingsdaten stammen aus Liberated-Pixel-Cup-Packs (OpenGameArt, 32×32). Sie liegen nicht im
Repo. Alle Packs erlauben Nutzung und Bearbeitung, verlangen aber Namensnennung (Credits-Datei des Packs
aufbewahren) und Share-Alike. Was das für ein darauf trainiertes Modell bedeutet, ist mit dem Betreuer zu klären.
Die genauen Lizenzen und Credits-Dateien je Pack stehen in `configs/inventory.yaml`, die Herkunft je Tile im
`manifest.csv` der Inventur.

| Pack | Lizenz |
|---|---|
| [LPC Base Assets](https://opengameart.org/content/liberated-pixel-cup-lpc-base-assets-sprites-map-tiles) | CC-BY-SA 3.0, GPL 3.0 (Sharm und Redshrike auch OGA-BY 3.0) |
| [Terrain Repack](https://opengameart.org/content/lpc-terrain-repack), [Tiled Terrains](https://opengameart.org/content/tiled-terrains), [Tile Atlas](https://opengameart.org/content/lpc-tile-atlas) | CC-BY-SA 3.0, GPL 3.0 (einzelne Beiträge nur GPL 3.0+ oder LGPL 3) |
| [Forest tiles](https://opengameart.org/content/lpc-forest-tiles), [Conifers](https://opengameart.org/content/lpc-conifers) | CC-BY-SA 3.0, GPL 3.0, GPL 2.0 |
| [Trees](https://opengameart.org/content/lpc-trees) | CC-BY-SA 3.0 (Quellen teils CC-BY 2.0/3.0, CC0) |
| [Plant Repack](https://opengameart.org/content/lpc-plant-repack) | CC-BY-SA 3.0, GPL 3.0 (Credits laut Autor unvollständig) |

Entwicklungsdaten: [Kenney Tiny Town](https://kenney.nl/assets/tiny-town), CC0, 16 px, nicht Teil der Experimente.

## Werkzeuge

Inventur: Sheets in Tiles schneiden, Duplikate entfernen, pro Klasse Tiles und Farben zählen und
die Entscheidungsregel aus dem Forschungsdesign anwenden. Der Bericht landet in
`outputs/inventory/inventur.md`, mit `--export` schreibt sie die Tiles nach `data/processed/`.

```bash
inventory            # nur Bericht
inventory --export   # zusätzlich Tiles und manifest.csv schreiben
```

Augmentation (nur Klassen aus `augment_classes`, alle anderen werden unverändert kopiert):

```bash
augment
```

Hexmaske für Rohbilder (Sechseck-Alpha, optional Pixelierung):

```bash
hexmask --input data/raw --output data/processed --size 512
```

Alle drei laufen auch als `python -m spritegen.data.<name>`.
