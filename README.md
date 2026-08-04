# SpriteGenLM

Python-Teil der Bachelorarbeit zu "Kachelwelt": Vergleich zweier generativer ML-Modelle
(GAN vs. Diffusion Model) zur Erstellung von Hex-Tile-Sprites. Das eigentliche Spiel
(Unity/C#) ist nicht Teil dieses Repos; hier entstehen Training, Sprite-Generierung und
Auswertung. Generierte Sprites werden als PNG exportiert und in Unity als Assets importiert.

## Struktur

```
configs/            YAML-Konfigurationen für Training/Generierung (Hyperparameter etc.)
data/
  raw/               Unbearbeitete gesammelte/erstellte Tile-Sprites
  processed/         Vereinheitlichte Sprites (Größe, Format) als Trainingsgrundlage
  augmented/          Augmentierte Trainingsdaten (u.a. 60°-Rotationen für Hex-Symmetrie)
docs/                Thesis-bezogene Dokumente (Handbuch etc.)
notebooks/           Explorative Notebooks (Datensichtung, Experimente)
outputs/
  checkpoints/       Modell-Checkpoints
  samples/           Während/nach dem Training generierte Beispiel-Sprites
src/spritegen/
  data/              Dataset-Klassen, Augmentierung
  models/gan/        GAN-Architektur(en)
  models/diffusion/  Diffusion-Modell-Architektur(en)
  training/          Trainings-Skripte je Modelltyp
  generation/        Batch-Sprite-Generierung (Export als PNG für Unity)
  evaluation/         Metriken zum Modellvergleich (z.B. FID, Diversität)
  utils/             Config-Loading, Seeding etc.
tests/               Unit-Tests
```

## Setup

```bash
pip install -e ".[dev]"
```

## Hardware

Training läuft lokal auf einer RTX 2060 (6 GB VRAM) – Auflösung und Batchgröße der
Modelle sind entsprechend klein zu halten (siehe `configs/`).
