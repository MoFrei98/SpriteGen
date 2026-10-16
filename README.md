# SpriteGenLM

Python-Teil der Bachelorarbeit "Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites:
LoRA-Finetuning im Vergleich zu einer GAN-Baseline". Verglichen werden SD 1.5 mit LoRA und ein
von Grund auf trainiertes conditional GAN (cDCGAN mit DiffAugment). Das Spiel (Unity, DorfGen)
ist nicht Teil dieses Repos; es ruft die Modelle später über einen lokalen Python-Server auf.
Maßgeblich ist das Forschungsdesign (Word-Dokument, liegt nicht im Repo).

Die Sprites sind quadratisch (64×64, Entscheidung vom 16.10.2026) und werden aus echten 32×32-LPC-Teilen
zusammengesetzt (Composer, in Arbeit). Training und Auswertung laufen auf den quadratischen Sprites, die
finale Hexform entsteht danach per Maske (`hexmask`). Die Inventur zählt den Teile-Pool, aus dem
zusammengesetzt wird.

## Schnellstart

```bash
pip install -e ".[dev]"     # Paket und alle Abhängigkeiten
check-env                   # prüft GPU, Pakete, Speicherorte, Daten und Modelle
download-data               # lädt und entpackt die Trainingsdaten (siehe unten)
download-models             # lädt SD 1.5 (fp16, etwa 2,1 GB) in den Cache
inventory --export          # schneidet die Packs in Tiles nach data/processed
plot-results --demo         # Demo-Diagramme, prüft die Visualisierung
```

PyTorch muss mit CUDA installiert sein (aktuell `2.13.0+cu130` auf der RTX 5070 Ti, 16 GB).
Falls pip die CPU-Variante zieht:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 --force-reinstall
```

## Speicherorte

Modell-Caches, Checkpoints und Läufe liegen nicht auf dem Systemlaufwerk, sondern unter `ml_root`
(`configs/paths.yaml`, Standard `F:/ML`, überschreibbar mit der Umgebungsvariable `SPRITEGEN_ML_ROOT`).
Gibt es das Laufwerk nicht (zum Beispiel auf dem Laptop), nutzt `spritegen` den Ordner `.ml` im Projekt.
Beim Import von `spritegen` werden `HF_HOME` und `TORCH_HOME` dorthin gelegt, sofern sie nicht schon gesetzt sind.

```
<ml_root>/hf-cache      Hugging-Face-Cache (SD 1.5, DINOv2)
<ml_root>/torch-cache   Gewichte von torch-fidelity (Inception für KID)
<ml_root>/runs          Checkpoints, Samples und Logs der Trainingsläufe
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

## Daten und Modelle herunterladen

[`download-data`](src/spritegen/tools/download_data.py) lädt die Packs aus [`configs/sources.yaml`](configs/sources.yaml),
prüft Größenlimit, SHA-256-Prüfsumme und ZIP-Sicherheit (keine ausbrechenden Pfade, keine Symlinks, keine
Zip-Bomben) und entpackt jedes Pack in einen eigenen Ordner unter `data/raw/`. Vorhandene Dateien werden nicht
erneut geladen, sondern nur geprüft.

```bash
download-data --list                          # Packs und Status
download-data --dry-run                       # zeigen, was geladen würde
download-data                                 # alle Standard-Packs
download-data --packs lpc_trees --force       # ein Pack erneut laden
download-data --all                           # auch Entwicklungsdaten (Tiny Town)
download-data --max-mb 50 --timeout 30        # Limits ändern
download-data --ignore-hash                   # abweichende Prüfsumme nur melden
```

Weicht eine Prüfsumme ab, hat der Autor das Pack geändert: Lizenz erneut prüfen und `sources.yaml` anpassen.
Neue Packs kommen als Eintrag in `sources.yaml` dazu (URL, Größe, Prüfsumme, Lizenz).

[`download-models`](src/spritegen/tools/download_models.py) lädt Modelle aus [`configs/models.yaml`](configs/models.yaml)
in den Hugging-Face-Cache:

```bash
download-models --list                        # Modelle und Cache-Status
download-models --dry-run                     # Dateien und Größen, ohne zu laden
download-models                               # SD 1.5, nur fp16-Dateien
download-models --models sd15 dinov2_base     # zusätzlich DINOv2 für den FD
```

## Struktur

```
configs/
  data.yaml           Seed, Zielgröße (64), Klassen, Pfade, Hintergrund für transparente Pixel
  paths.yaml          Speicherort für Caches und Läufe (ml_root)
  sources.yaml        Download-Quellen der Trainingsdaten mit Prüfsummen
  models.yaml         Download-Quellen der Modelle
  inventory.yaml      Packs, Schnittparameter, Lizenzen und Klassenzuordnung der Inventur
  inventory_tiny-town.yaml   dieselbe Inventur für das 16-px-Pack Tiny Town (nur Entwicklungsdaten)
data/                 nicht im Repo (Lizenzen, Größe)
  raw/                heruntergeladene Packs, je Pack ein Ordner (Originaldateien in _downloads/)
  processed/          verschiedene Tiles je Klasse plus manifest.csv (Herkunft pro Tile)
  augmented/          Flips und 90°-Drehungen, nur für richtungsneutrale Klassen
docs/
  figures/            Skripte der Abbildungen, z. B. ablauf_lora_gan.py (Ablaufdiagramm im Forschungsdesign)
outputs/              Berichte, Diagramme (nicht im Repo)
src/spritegen/
  data/               Dataset, Inventur, Augmentation, hexmask
  models/gan/         cDCGAN (noch leer)
  models/diffusion/   LoRA auf SD 1.5 (noch leer)
  training/           Trainingsläufe (noch leer)
  generation/         Export generierter Tiles als PNG
  evaluation/         plots.py (Diagramme), KID und Paletten-Treue (noch leer)
  tools/              download_data, download_models, check_env
  utils/              Config, Seeding, Speicherorte
tests/
```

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

`inventory`, `augment` und `hexmask` laufen auch als `python -m spritegen.data.<name>`.

## Messungen visualisieren

[`plot-results`](src/spritegen/evaluation/plots.py) zeichnet die Diagramme aus dem Forschungsdesign nach `outputs/figures/`
(Farben: blau LoRA, orange cDCGAN, gleiche Zuordnung in jedem Diagramm):

```bash
plot-results --demo                                   # erfundene Demodaten, mit Wasserzeichen "DEMO-DATEN"
plot-results --results outputs/results/results.csv    # echte Messwerte
plot-results --inventory                              # Tiles und Farben je Klasse mit den Richtwerten
plot-results --tiles data/processed                   # Kachelbogen je Klasse
```

Die Ergebnistabelle ist eine CSV im Langformat, eine Zeile pro Messwert:

| Spalte | Inhalt |
|---|---|
| `model` | `lora` oder `gan` |
| `data_level` | Datenstufe in Prozent (25, 50, 100) |
| `seed` | Seed des Laufs |
| `class` | Klasse oder `pooled` (über alle Klassen), optional |
| `metric` | `kid`, `fd_dino`, `palette_dist_raw`, `palette_dist_post`, `dup_rate`, `copy_rate`, `seam_score`, `gpu_hours`, `vram_peak_gb`, `trainable_params`, `latency_ms` |
| `value` | Messwert |
| `step` | Trainingsschritt bei Verlaufswerten, leer beim Endwert |

Daraus entstehen KID-Lernkurven über die Datenstufen, die Seed-Streuung, der Trainingsverlauf, der Aufwand,
die Paletten-Treue und der KID je Klasse.
