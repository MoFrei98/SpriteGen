# SpriteGen: Pixel-Art-Kacheln mit LoRA und GAN

Python-Teil der Bachelorarbeit **„Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im
Vergleich zu einer GAN-Baseline“** (IU Internationale Hochschule). Verglichen werden Stable Diffusion 1.5 mit LoRA
und ein von Grund auf trainiertes conditional DCGAN beim Erzeugen von 64×64-Kacheln in Wabenform (Wiese, Wald, Feld,
Haus) für das Aufbauspiel DorfGen. Das Repository enthält Datenaufbereitung, Training, Erzeugung, Auswertung und den
Kartenserver fürs Spiel. Es hieß früher SpriteGenLM.

## Wo finde ich was?

| Gesucht | Ort |
|---|---|
| Ergebnisse und Einordnung, nach Kapiteln der Arbeit | [docs/zusammenfassung_fuer_die_arbeit.md](docs/zusammenfassung_fuer_die_arbeit.md) |
| Messwerte, Abbildungen, Laufprotokolle, Einschätzung | [anhang/](anhang) |
| Chronik, Entscheidungen, behobene Probleme | [PROJEKTVERLAUF.md](PROJEKTVERLAUF.md) |
| Alle Befehle mit Optionen | [docs/befehle.md](docs/befehle.md) |
| Versuchspläne und Hyperparameter | [configs/](configs) |
| Modelle: cDCGAN, LoRA auf SD 1.5 | [models/gan/](src/spritegen/models/gan), [training/lora.py](src/spritegen/training/lora.py) |
| Metriken: KID, FD, Paletten-Treue und weitere | [evaluation/](src/spritegen/evaluation) |
| Lizenzen der LPC-Grafiken | [docs/anhang_lizenzen_lpc.md](docs/anhang_lizenzen_lpc.md) |

## Ergebnis in Kürze

| KID ×1000, Mittel ± SD über 3 Seeds | 25 % der Daten | 50 % | 100 % |
|---|---|---|---|
| cDCGAN | 6,5 ± 3,0 | 6,1 ± 3,1 | 8,7 ± 1,3 |
| LoRA (SD 1.5) | 19,3 ± 8,5 | 25,3 ± 5,7 | 24,8 ± 8,0 |

- **Das cDCGAN liegt beim KID überall vorn**, in allen 9 Seed-Paaren. Keine der drei Hypothesen wird gestützt.
- **Nachträglich geprüft:**
  - Mit 8000 statt 4000 Schritten verbessert sich das LoRA auf 18,7 ± 3,2, bleibt aber zurück.
  - Auf echter Pixel-Art (Composer-Sprites aus LPC-Teilen) ist der Abstand ähnlich groß.
- **Grenze der Metriken:** Auf den SDXL-Daten wiederholt das cDCGAN nur 11 bis 20 Motive je Klasse, was KID, FD und
  Diversität nicht zeigen.
- **Persönliche Einschätzung:** Gesamt kein klarer Sieger, je Klasse vorn: cDCGAN bei Wiese und Haus, LoRA beim Wald.
- **Aufwand (cDCGAN / LoRA):** 1,0 / 0,5 GPU-Stunden Training, 3,4 / 11,0 GiB VRAM, 0,1 ms / 1,2 s je Sprite.

## Ablauf

```mermaid
flowchart LR
    A["TrainDataGen<br>SDXL-Rohbilder"] --> B["import-images<br>hexify"]
    L["LPC-Packs<br>download-data, compose"] -.->|Gegenprobe| B
    B --> C["experiment<br>train · generate · evaluate"]
    C --> D["Messwerte<br>plot-results, rating-sheet"]
    C --> E["card-server<br>export-cards"]
    E --> F["DorfGen<br>(Unity)"]
```

| Schritt | Befehl | Code |
|---|---|---|
| Datensatz aus SDXL-Bildern: Ausschnitte, Raster-Snap auf 64×64, Palette, Wabe | `import-images`, `hexify` | [data/](src/spritegen/data) |
| Tuning, Hauptplan (18 Läufe), Nachprüfung, Gegenprobe, fortsetzbar | `experiment` | [training/experiment.py](src/spritegen/training/experiment.py) |
| Training, pausier- und bitgleich fortsetzbar | `train-gan`, `train-lora`, `runs` | [training/](src/spritegen/training) |
| Erzeugen mit Raster- und Paletten-Snap | `generate` | [generation/](src/spritegen/generation) |
| Auswerten und Zeichnen | `evaluate`, `plot-results` | [evaluation/](src/spritegen/evaluation) |
| Blinde Einschätzung: Notenbogen und Paarvergleich | `rating-sheet` | [evaluation/rating.py](src/spritegen/evaluation/rating.py) |
| Karten fürs Spiel, live oder vorgeneriert | `card-server`, `export-cards` | [generation/server.py](src/spritegen/generation/server.py) |

## Schnellstart

```bash
pip install -e ".[dev]"     # Paket mit allen Abhängigkeiten und Kurzbefehlen
check-env                   # prüft GPU, Pakete, Speicherorte, Daten und Modelle
pytest                      # 266 Tests
```

Die Trainingsdaten liegen nicht im Repo. Wer die Messungen wiederholen will, braucht die SDXL-Rohbilder aus
TrainDataGen, danach führt `experiment pipeline` Tuning und Hauptplan am Stück aus. Die Reihenfolge aller Schritte
steht unter [Ablauf im Überblick](docs/befehle.md#ablauf-im-überblick). Kartenserver fürs Spiel, immer nur einer
gleichzeitig:

```bash
card-server --run lora-haupt-l100-s0              # LoRA auf Port 8000
card-server --run gan-haupt-l100-s0 --port 8001   # cDCGAN auf Port 8001
```

## Aufbau

```
anhang/              Messwerte, Laufprotokolle, Abbildungen, Einschätzung (digitaler Anhang der Arbeit)
configs/             Daten, Modelle, Versuchspläne (experiment, tuning, nachpruefung, gegenprobe), Spiel
docs/                Befehlsreferenz, Zusammenfassung für die Arbeit, Lizenzen der LPC-Grafiken, alte Commit-Kennungen
notebooks/           workflow.ipynb, der Ablauf zum Durchklicken (Stand vor dem Versuchsplan)
src/spritegen/
  data/              Inventur, Composer, import-images, hexify, Dataset
  models/            cDCGAN mit DiffAugment, SD 1.5 mit LoRA
  training/          pausierbare Trainingsschleife, Trainer, Läufe, Laufprotokoll, Versuchsplan
  generation/        Erzeugen, Raster-Snap, Vergleichsbogen, Kartenexport, Live-Server mit Nachbar-Inpainting
  evaluation/        KID mit Bootstrap und Rauschboden, FD, weitere Metriken, Diagramme, Bewertungsbogen
  tools/, utils/     Downloads, Umgebungsprüfung, Konfiguration, Speicherorte
tests/               pytest, mit kleinem Ersatz für SD 1.5 (ohne Download)
```

`data/` und `outputs/` bleiben leer: Daten, Läufe und Zwischenergebnisse liegen außerhalb des Repos, Caches und
Checkpoints unter `ml_root` (Standard `F:/ML`, änderbar mit `SPRITEGEN_ML_ROOT`).

## Umgebung und verwandte Projekte

- Python 3.12, PyTorch 2.13 mit CUDA 13.0, gemessen auf einer RTX 5070 Ti (16 GB). Die genauen Paketversionen stehen in
  [requirements-lock.txt](requirements-lock.txt).
- **TrainDataGen** erzeugt die SDXL-Rohbilder und gleicht ihre Farben an. **DorfGen** ist das Spiel in Unity, das die
  Karten von hier holt. Beide sind eigene Projekte und liegen dem digitalen Anhang der Arbeit bei.
- **Daten und Lizenzen:** Basismodell ist Stable Diffusion 1.5. Für die SDXL-Bilder gelten die Bedingungen von
  Juggernaut XL und SomeTile, für die LPC-Grafiken CC BY-SA 3.0 mit Namensnennung
  ([docs/anhang_lizenzen_lpc.md](docs/anhang_lizenzen_lpc.md)). Trainierte Modelle und Trainingsdaten liegen nicht
  im Repo.
