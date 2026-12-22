# SpriteGenLM

## Schnellstart: Kartenserver fürs Spiel

Im Projektordner `F:\Projects\PycharmProjects\SpriteGenLM` mit aktiver `.venv` (das PyCharm-Terminal macht das selbst)
einen der beiden Server starten, **nie beide gleichzeitig**:

**LoRA** (Port 8000, im Panel von DorfGen „LoRA-Diffusion“):

```bash
card-server --run lora-sdxl-002
```

**GAN** (Port 8001, im Panel „GAN-Baseline“):

```bash
card-server --run gan-sdxl-002 --port 8001
```

Die `-002`-Läufe sind seit 09.12.2026 aktuell (neuer Datensatz: angeglichene Farben, eine Palette, Wald als Tannen
von oben). Die `-001`-Läufe auf den ersten SDXL-Bildern bleiben zum Vergleich erhalten.

Der Server ist bereit, wenn `Bereit: http://127.0.0.1:…` im Terminal steht (LoRA nach etwa einer halben Minute).
Strg+C beendet ihn, erst dann den anderen starten. Wer gerade läuft, zeigt <http://127.0.0.1:8000/> bzw.
<http://127.0.0.1:8001/>. Nur der LoRA-Server nutzt die Nachbarkarten (Inpainting, siehe
[Nachbarn](#nachbarn-lora-inpainting)). Ohne GPU und Modell, nur zum Prüfen der Verbindung: `card-server --solid`.

## Worum es geht

Python-Teil der Bachelorarbeit "Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites:
LoRA-Finetuning im Vergleich zu einer GAN-Baseline". Verglichen werden SD 1.5 mit LoRA und ein
von Grund auf trainiertes conditional GAN (cDCGAN mit DiffAugment). Das Spiel (Unity, DorfGen)
ist nicht Teil dieses Repos; es bekommt die Sprites als Karten über `export-cards` oder den Live-Server `card-server`
(siehe [Karten fürs Spiel](#karten-fürs-spiel-dorfgen)).
Maßgeblich ist das Forschungsdesign (Word-Dokument, liegt nicht im Repo).

Die Sprites sind 64×64 (Entscheidung vom 16.10.2026) und werden vor dem Training mit `hexify` in die Wabenform des
Spiels gebracht (Entscheidung vom 23.10.2026). Die Modelle lernen also Waben, nicht Quadrate. Seit dem 12.11.2026
stammen sie aus eigenen SDXL-Bildern ([`import-images`](#eigene-bilder-importieren-import-images), vier Klassen:
Wiese, Wald, Feld, Haus). Davor wurden sie aus echten 32×32-LPC-Teilen zusammengesetzt (Composer); die Inventur zählt
deren Teile-Pool.

Den ganzen Ablauf zum Durchklicken gibt es als Notebook: [`notebooks/workflow.ipynb`](notebooks/workflow.ipynb)
(siehe [Notebook](#notebook-der-ablauf-zum-durchklicken)).

## Einrichtung

```bash
pip install -e ".[dev]"     # Paket und alle Abhängigkeiten (mit ".[dev,notebook]" auch Jupyter fürs Notebook)
check-env                   # prüft GPU, Pakete, Speicherorte, Daten und Modelle
download-data               # lädt und entpackt die Trainingsdaten (siehe unten)
download-models             # lädt SD 1.5 (fp16, etwa 2,1 GB) in den Cache
inventory --export          # schneidet die Packs in Tiles nach data/processed
plot-results --demo         # Demo-Diagramme, prüft die Visualisierung
```

## Ablauf im Überblick

Vom Pixel-Art-Pack bis zur Karte im Spiel, jeder Schritt mit seinem Abschnitt weiter unten. Dauer auf der RTX 5070 Ti.

| # | Befehl | Ergebnis |
|---|---|---|
| 1 | `download-data`, `download-models --models sd15 inception` | LPC-Packs in `data/raw/`, SD 1.5 und Inception im Cache (einmalig) |
| 2 | `inventory --export` | Tiles je Klasse in `data/processed/`, Bericht `outputs/inventory/inventur.md` |
| 3 | `compose` | quadratische 64×64-Sprites mit Train/Val und Datenstufen in `data/composed/` |
| 4 | `hexify` | dieselben Sprites als Wabe in `data/hex/`, darauf wird trainiert |
| 5 | `train-gan --run gan-001`, `train-lora --run lora-001` | Läufe unter `<ml_root>/runs/` (GAN etwa 1,1 h, LoRA etwa 31 min) |
| 6 | `generate --run gan-001` | 500 Sprites je Klasse aus dem neuesten Snapshot (LoRA etwa 22 min) |
| 7 | `compare-runs --gan gan-001 --lora lora-001` | Vergleichsbogen echt, GAN, LoRA |
| 8 | `evaluate --floor`, dann `evaluate --run gan-001` | KID-Rauschboden und Messwerte in `outputs/results/` |
| 9 | `plot-results --results outputs/results/results.csv` | Diagramme und Seed-Tabelle in `outputs/figures/` |
| – | `experiment plan`, `experiment run` | der ganze Versuchsplan (18 Läufe) mit Schritt 5, 6 und 8, fortsetzbar |
| 10 | `export-cards --run gan-001 --out <Cards>/gan` oder `card-server --run gan-001 --port 8001` | Karten im Spiel DorfGen, vorgeneriert je Modell oder live (immer nur ein Server) |

## Notebook: der Ablauf zum Durchklicken

[`notebooks/workflow.ipynb`](notebooks/workflow.ipynb) geht den Ablauf oben Zelle für Zelle durch, mit kurzen
Erklärungen. Danach zeigt es die Ergebnisse direkt an: Kontaktbogen, Wabenvorschau, Trainingskurven,
Beispielbögen, Vergleichsbogen, Messwerttabelle und Diagramme.

```bash
pip install -e ".[dev,notebook]"       # einmalig: ipykernel und JupyterLab
jupyter lab notebooks/workflow.ipynb   # im Browser; in PyCharm oder VS Code das Notebook öffnen und die .venv als Kernel wählen
```

- **Einstellungen** stehen in der ersten Code-Zelle: Lauf-Namen (`gan-001`, `lora-001`), `SCHNELL` und `MIT_LORA`.
  `SCHNELL = True` ist ein Probedurchlauf in wenigen Minuten: GAN 200 Schritte, LoRA 20, 30 Sprites je Klasse, KID mit
  kleinen Teilstichproben. Die Läufe heißen dann `<Name>-test`. `MIT_LORA` steht ohne GPU auf aus, weil SD 1.5 auf der
  CPU praktisch nicht trainierbar ist.
- **Befehle** laufen wie im Terminal als eigene Prozesse mit dem Python des Kernels. Ihre Ausgabe erscheint live und
  steht zusätzlich in `outputs/notebook/logs/`.
- **Training:** Der Stopp-Knopf von Jupyter pausiert den Lauf sauber über die Pause-Datei, dieselbe Zelle setzt ihn
  fort. Ein fertiger Lauf wird übersprungen. Jede Minute erscheint eine Zeile mit Schritt und Verlusten aus `log.csv`.
- **Kernel nicht während eines Trainings neu starten.** ipykernel beendet dabei unter Windows alle gestarteten Prozesse
  hart. Der Lauf steht dann auf „abgestürzt“ und macht beim letzten Checkpoint weiter (höchstens 10 Minuten verloren).
  Vorher Stopp drücken.
- **Erzeugen und Auswerten** werden übersprungen, wenn es zum neuesten Snapshot schon Sprites oder Messwerte gibt.
  Neu messen geht mit `run("evaluate", "--run", NAME)`.
- **Versuchsplan** (letzter Abschnitt, optional; für die eigentlichen Messungen besser `experiment run`, siehe
  [Versuchsplan](#versuchsplan-experiment)): Jedes Modell trainiert auf jeder Datenstufe und mit jedem Seed aus
  `configs/composer.yaml` (`levels`, `level_seeds`). Die Läufe heißen z. B. `gan-l050-s1`, danach werden sie erzeugt
  und ausgewertet. Jeder Lauf bekommt `configs/<modell>.yaml` mit der Dateiliste der Stufe und demselben Seed fürs
  Training, abgelegt unter `outputs/notebook/configs/`. Mit drei Seeds sind das etwa 10 h GAN und 8 h LoRA. Die
  Schleife lässt sich jederzeit stoppen und macht beim nächsten Start dort weiter.
- **Ins Spiel:** `export-cards` schreibt in den git-Arbeitsbaum von DorfGen. Der Kartenserver läuft im Hintergrund,
  bis die Zelle danach ihn beendet.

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
<ml_root>/hf-cache      Hugging-Face-Cache (SD 1.5)
<ml_root>/torch-cache   Gewichte von torch-fidelity (Inception für KID)
<ml_root>/runs          Checkpoints, Samples und Logs der Trainingsläufe
```

## Datenquellen und Lizenzen

Die Trainingsdaten stammen aus Liberated-Pixel-Cup-Packs (OpenGameArt, 32×32). Sie liegen nicht im
Repo. Alle Packs erlauben Nutzung und Bearbeitung, verlangen aber Namensnennung (Credits-Datei des Packs
aufbewahren) und Share-Alike. Alle stehen unter CC-BY-SA 3.0, das genügt (bei mehreren Lizenzen auf OpenGameArt reicht
eine). Namensnennung für den Anhang und Prüfung vom 08.12.2026: [docs/anhang_lizenzen_lpc.md](docs/anhang_lizenzen_lpc.md).
Ob ein darauf trainiertes Modell als Bearbeitung zählt, ist offen, die Modelle werden nicht veröffentlicht.
Die genauen Lizenzen und Credits-Dateien je Pack stehen in `configs/inventory.yaml`, die Herkunft je Tile im
`manifest.csv` der Inventur.

| Pack | Lizenz |
|---|---|
| [LPC Base Assets](https://opengameart.org/content/liberated-pixel-cup-lpc-base-assets-sprites-map-tiles) | CC-BY-SA 3.0, GPL 3.0 (Sharm und Redshrike auch OGA-BY 3.0) |
| [Terrain Repack](https://opengameart.org/content/lpc-terrain-repack), [Tiled Terrains](https://opengameart.org/content/tiled-terrains), [Tile Atlas](https://opengameart.org/content/lpc-tile-atlas) | CC-BY-SA 3.0, GPL 3.0 (einzelne Beiträge zusätzlich GPL 3.0+ oder LGPL 3) |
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
download-models --models sd15 dinov2_base     # zusätzlich DINOv2 (nicht mehr gebraucht, der FD nutzt Inception)
```

## Struktur

```
configs/
  data.yaml           Seed, Zielgröße (64), Klassen, Pfade, Hintergrund für transparente Pixel
  paths.yaml          Speicherort für Caches und Läufe (ml_root)
  sources.yaml        Download-Quellen der Trainingsdaten mit Prüfsummen
  models.yaml         Download-Quellen der Modelle
  inventory.yaml      Packs, Schnittparameter, Lizenzen und Klassenzuordnung der Inventur
  composer.yaml       Teile (Sheet, Zeile, Spalte) und Regeln des Composers, Größe des Datensatzes
  gan.yaml            Standardkonfiguration des cDCGAN-Trainings
  lora.yaml           Standardkonfiguration des LoRA-Trainings (Basismodell, Rang, Prompts, Beispiele)
  inventory_tiny-town.yaml   dieselbe Inventur für das 16-px-Pack Tiny Town (nur Entwicklungsdaten)
  game.yaml           Übergabe an DorfGen: Kartenordner, Kartenart -> Klassen, Kartengröße, Port des Live-Servers
data/                 nicht im Repo (Lizenzen, Größe)
  raw/                heruntergeladene Packs, je Pack ein Ordner (Originaldateien in _downloads/)
  processed/          verschiedene Tiles je Klasse plus manifest.csv (Herkunft pro Tile)
  augmented/          Flips und 90°-Drehungen, nur für richtungsneutrale Klassen
  composed/           quadratische Sprites des Composers (train, val, levels, manifest.csv)
  hex/                dieselben Sprites als Wabe (hexify), bis 12.11.2026 die Trainingsdaten
  sdxl/, sdxl_hex/    erste SDXL-Bilder bis 08.12.2026 (Daten von gan-sdxl-001 und lora-sdxl-001), bleiben unverändert
  sdxl2/, sdxl2_hex/  farblich angeglichene SDXL-Bilder vom 09.12.2026 (Daten der -002-Läufe), bleiben unverändert
  sdxl3/              wie sdxl2, aber Felder nur mit senkrechten Reihen und gedämpftem Gelb (adjust in import.yaml)
  sdxl3_hex/          dieselben als Wabe (hexify --input data/sdxl3 --output data/sdxl3_hex), darauf trainieren GAN und LoRA
docs/
  figures/            Skripte der Abbildungen, z. B. ablauf_lora_gan.py (Ablaufdiagramm im Forschungsdesign)
notebooks/
  workflow.ipynb      der ganze Ablauf zum Durchklicken, mit Versuchsplan über Datenstufen und Seeds
outputs/              Berichte, Diagramme (nicht im Repo), notebook/: Logs und Versuchsplan-Konfigurationen des Notebooks
src/spritegen/
  data/               Dataset, Inventur, Composer, hexify, Augmentation, hexmask
  models/gan/         cDCGAN, DiffAugment
  models/diffusion/   sd.py: SD 1.5 laden, LoRA einsetzen, Prompts, Latents, Erzeugen
  training/           runner.py (pausierbare Schleife), gan.py und lora.py (Trainer), runs.py (Läufe verwalten),
                      protocol.py (Laufprotokoll), experiment.py (Versuchsplan)
  generation/         generate.py (Sprites aus Snapshots), compare.py (Vergleichsbogen), snap.py (Raster-Snap), export.py,
                      cards.py (Kartenformat, export-cards), server.py (Live-Server card-server)
  evaluation/         evaluate.py (Auswertung eines Laufs), kid.py (KID, Bootstrap, Diversität), metrics.py, palette.py, plots.py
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

Hexmaske für beliebige Rohbilder (Sechseck-Alpha, optional Pixelierung). Für den Trainingsdatensatz ist `hexify`
zuständig (siehe unten), es nutzt genau die Wabe des Spiels:

```bash
hexmask --input data/raw --output data/processed --size 512
```

`inventory`, `augment`, `hexmask` und `hexify` laufen auch als `python -m spritegen.data.<name>`.

## Composer: Trainingssprites zusammensetzen

Der [Composer](src/spritegen/data/composer.py) baut 64×64-Sprites aus 2×2 echten 32×32-LPC-Teilen. Die Teile bleiben
unverändert, nur Auswahl und Anordnung sind zufällig (fester Seed, deshalb reproduzierbar). Die Teile stehen in
[`configs/composer.yaml`](configs/composer.yaml): Wiese und Wald aus dem Export der Inventur, Feld (Ackerboden,
Nutzpflanzen, Heu, Getreide) als Zellen der Rohsheets. Haus ist vorerst gestrichen (nicht in `classes` von
`configs/data.yaml`), sein Rezept (Dach, Wand, Fenster, Tür) bleibt in `composer.yaml`.

```bash
compose --preview          # Kontaktbogen outputs/composer/kontaktbogen.png, schreibt keinen Datensatz
compose                    # Datensatz nach data/composed (600 Train + 200 Val je Klasse)
compose --train 300 --val 100 --seed 1
```

Regeln: jedes Sprite ist voll deckend und im ganzen Datensatz einmalig; die vier Zellen eines Sprites haben ähnliche
Mittelfarben (`cohesion`), sonst entsteht ein Flickenteppich; alle Klassen bekommen gleich viele Sprites.
Reicht die Vielfalt nicht, bricht der Composer mit der Klasse und der erreichten Zahl ab.

Ergebnis in `data/composed/`: `train/<klasse>/`, `val/<klasse>/`, `manifest.csv` (pro Sprite die verwendeten Teile
mit Sheet, Zeile und Spalte), `levels/train_l<Stufe>_s<Seed>.txt` (Dateilisten für die Datenstufen 25, 50, 100 %,
je Seed neu gezogen, innerhalb eines Seeds ineinander enthalten), `LICENSES.md` und `report.md`. Im Bericht zählt
„Bauweisen“ die verschiedenen Teilekombinationen ohne sichtbaren Untergrund: wenige Bauweisen bei vielen Sprites heißt,
dass sich die Sprites kaum unterscheiden. Eine Datenstufe trainiert man mit `file_list` in `configs/gan.yaml`.

## Eigene Bilder importieren (`import-images`)

Statt aus LPC-Teilen zusammensetzen kann man große, nahtlose Bilder einlesen, z. B. eigene Erzeugungen mit einem
SDXL-Checkpoint und LoRA (Quelle mit je einem Unterordner pro Klasse, Parameter in `generation_params_*.json`).
Einstellungen in [`configs/import.yaml`](configs/import.yaml), aussortierte Bilder in
[`configs/import_exclude.txt`](configs/import_exclude.txt).

| Befehl | Wirkung |
|---|---|
| `import-images --preview` | Kontaktbogen `outputs/import/kontaktbogen.png`: je Klasse Sprites roh und nach Palette-Snap, ohne Datensatz |
| `import-images` | Datensatz nach `data/sdxl3` (train, val, levels, manifest.csv, report.md, palettes/) |
| `import-images --classes wiese feld haus` | nur diese Klassen |
| `hexify --input data/sdxl3 --output data/sdxl3_hex` | danach als Wabe, darauf wird trainiert |

- **Anpassungen je Klasse** (`adjust` in `configs/import.yaml`, seit 11.12.2026 nur Feld): `rows: true` behält nur
  Ausschnitte mit senkrechten Reihen. Sehr saubere waagerechte Reihen werden um 90° gedreht (Spalte `turn` in
  `manifest.csv`), Büschel im Gitter und Ausschnitte ohne klares Muster fallen weg. Gemessen wird über das Spektrum der
  Helligkeit in der Wabenmitte. `chroma_knee` und `chroma_slope` stauchen die Sättigung (CIELAB-Chroma) oberhalb der
  Schwelle, Helligkeit und Farbton bleiben. Beides vor der Palette, `report.md` nennt die Zahlen.
- **Ausschnitte:** Gelände (Wiese, Wald, Feld) liefert die vier 512er-Viertel eines 1024er-Bildes. Haus liefert einen
  Ausschnitt um das Motiv: Das Haus ist der größte Bereich, der sich vom Wiesenhintergrund abhebt, der Ausschnitt
  (512 bis 1024 px) liegt mittig darauf. Bilder ohne erkennbares Motiv fallen heraus.
- **Pixel-Art:** Jeder Ausschnitt wird per Median je Block auf 64×64 gebracht (Raster-Snap) und auf eine Palette
  reduziert (k-Means in CIELAB über die Trainingssprites, Palettenfarben sind echte Pixelfarben). Seit 07.12.2026 eine
  gemeinsame Palette für alle Klassen (`palette: shared`, 64 Farben, jede Klasse gleich gewichtet), vorher 48 Farben je
  Klasse (`palette: class`).
- **Quelle:** seit 07.12.2026 die farblich angeglichenen Rohbilder aus `train_data_gen` (`grade_colors.py`, Ordner
  `dataset_graded`): gleiche Helligkeit und Farbe je Klasse, das Gras ums Haus wie die Wiese.
- **Split nach Quellbild:** Ausschnitte desselben Bildes landen nie zugleich in Train und Val. Innerhalb eines Teils
  kommt erst ein Ausschnitt aus jedem Bild, dann ein zweiter. Train und Val, Datenstufen und Manifest folgen dem Composer.
- **Herkunft:** `manifest.csv` nennt je Sprite Quellbild, Seed, Ausschnitt und Palettengröße, `report.md` die
  Parameter der Erzeugung. Die Lizenzen von Checkpoint und LoRA der Erzeugung gelten für die Bilder.

## Wabenform: Sprites vor dem Training als Sechseck

[`hexify`](src/spritegen/data/hexify.py) schneidet aus jedem Composer-Sprite die Wabe des Spiels aus. Es ist dieselbe
Wabe wie in DorfGen (`HexGeometry.cs`, `CardGenerator.cs`): regelmäßiges Sechseck mit Spitze oben, 64 px hoch und
55,4 px breit, mittig. Erst danach wird trainiert.

```bash
compose                    # quadratische Sprites nach data/composed
hexify                     # Waben nach data/hex, Vorschau outputs/hex/vorschau.png (vorher/nachher)
hexify --input data/composed --output data/hex
```

- **Maske:** Ein Pixel gehört zur Wabe, sobald es sie mit einer Fläche berührt (2764 von 4096 Pixeln). Das Spiel
  schneidet die Wabe als Geometrie aus dem Bild, jedes dort auch nur teilweise sichtbare Pixel hat also echten Inhalt.
- **Außerhalb:** Alpha 0, Farbe `background` aus `configs/data.yaml` (Magenta). Das Training legt die Sprites auf
  diesen Hintergrund, das Modell lernt also magentafarbene Ecken und damit die Form mit.
- **Ordner:** `data/hex` spiegelt `data/composed`. Die PNGs werden maskiert, `manifest.csv`, `levels/`, `LICENSES.md`
  und `report.md` unverändert kopiert. Die Dateinamen bleiben gleich, die Datenstufen gelten also weiter.
- **Augmentation:** `shape: hex` in `configs/gan.yaml` und `configs/lora.yaml`. Die Wiese bekommt dann nur die
  Spiegelungen und die 180°-Drehung (4 statt 8 Varianten), denn eine 90°-Drehung machte aus der Spitze oben eine
  flache Oberkante. Steht `shape: hex` in der Konfiguration, liegen unter `root` aber noch quadratische Sprites,
  bricht das Training mit einem Hinweis auf `hexify` ab.
- **Erzeugen und Auswerten** richten sich nach der Konfiguration des Laufs (`config.yaml`: `shape`, `root`,
  `background`), nicht nach festen Ordnern. Bei Waben setzt `generate` alles außerhalb der Wabe auf die Hintergrundfarbe,
  Palette, Farbabstand und KID-Eingabe zählen nur Pixel innerhalb, die Referenz der Wiese hat Spiegelungen und 180°-Drehung,
  und der Naht-Score vergleicht die Pixel beiderseits der drei Nachbarkanten des Wabengitters statt der Bildränder.
  Läufe ohne `shape` gelten als Quadrat, ältere Läufe lassen sich also weiter auswerten.

## Training pausieren und fortsetzen

Jeder Lauf bekommt einen Ordner unter `<ml_root>/runs/<name>` (Konfiguration, Checkpoints, Log, Sample-Bögen,
Snapshots des EMA-Generators). Der Trainer lässt sich jederzeit anhalten, der Rechner darf dazwischen aus sein.

`gan-001` und `lora-001` sind frei wählbare Lauf-Namen. Das Training blockiert sein Terminal bis zum Ende, die
`runs`-Befehle laufen in einem zweiten Terminal.

| Befehl | Wirkung |
|---|---|
| `train-gan --run gan-001` | startet den Lauf, oder setzt ihn fort, wenn der Ordner schon existiert (Standard 100 000 Schritte, ca. 1,1 h) |
| `train-gan --run gan-001 --stop-after 5000` | pausiert nach 5000 Schritten dieser Sitzung |
| `train-gan --run gan-001 --steps 200000` | ändert die Gesamtzahl der Schritte, verlängert auch fertige Läufe |
| `train-lora --run lora-001` | dasselbe für das LoRA auf SD 1.5 (`configs/lora.yaml`, Standard 4000 Schritte, ca. 31 min) |
| `runs list` | alle Läufe mit Status, Fortschritt und GPU-Stunden |
| `runs status gan-001` | Einzelheiten, letzte Messwerte, letzte Ereignisse |
| `runs plot gan-001` | Kurven als Bild `<Lauf>/training.png` (Verlust, Discriminator, Pausen), auch während des Trainings |
| `runs pause gan-001 --wait` | pausiert den laufenden Lauf und wartet, bis gespeichert ist |
| `runs resume gan-001` | setzt einen pausierten Lauf fort, wie derselbe `train-gan`-Befehl |

Sind die Befehle nicht gefunden, ist die virtuelle Umgebung nicht aktiv: `.venv\Scripts\activate` im Projektordner.
Fehlt nur ein einzelner Befehl (z. B. nach `git pull`, wenn ein neuer Kurzbefehl in `pyproject.toml` dazukam), erzeugt
`pip install -e . --no-deps` die Starter neu. Ohne Kurzbefehl geht jeder Trainer auch als `python -m spritegen.training.lora`.

- **Pausieren** geht mit Strg+C (das zweite Strg+C bricht sofort ab), mit `runs pause` oder mit `--stop-after`.
  Der Lauf beendet den aktuellen Schritt, schreibt einen Checkpoint (ca. 380 MB, 1 bis 2 s) und hält an.
  Direkt nach dem Fortsetzen dauert der erste Schritt einige Sekunden (cuDNN-Autotuning), eine Pause in dieser
  Phase wirkt erst danach.
- **Fortsetzen** ist exakt: Gewichte, Optimierer, EMA und Zufallszustand kommen aus dem Checkpoint, die Batches hängen
  nur von Seed und Schritt ab. Ein pausierter Lauf endet bitgleich mit einem ununterbrochenen (per Test geprüft).
- **Abstürze** (Stromausfall, Absturz) kosten höchstens die Schritte seit dem letzten Checkpoint (alle 2500 Schritte
  oder 10 Minuten). Checkpoints werden atomar geschrieben, ein beschädigter wird übersprungen, es bleiben die
  letzten zwei. Ein zweiter Prozess im selben Lauf-Ordner wird abgewiesen.
- **Divergenz**: ist ein Verlust nicht mehr endlich, speichert der Lauf nichts Kaputtes, hält an und steht auf „divergiert“.
- **Konfiguration** eines Laufs wird beim Start nach `config.yaml` im Lauf-Ordner kopiert und beim Fortsetzen von dort
  gelesen. Änderungen an `configs/gan.yaml` betreffen nur neue Läufe.
- **Aufwand** für die Arbeit steht in `state.json` (GPU-Sekunden über alle Sitzungen, VRAM-Peak, Parameterzahlen) und
  in `log.csv`. Läuft gleichzeitig ein Spiel oder anderes auf der GPU, sind die GPU-Zeiten nicht vergleichbar.
- **Laufprotokoll** (`protokoll.json`, je Sitzung ein Eintrag): Git-Commit des Codes und ob es nicht eingecheckte
  Änderungen gab, Paketversionen, GPU und Treiber, SHA-256 der Trainingsdaten (Pfade und Inhalte der Bilder der
  Datenstufe) und die Kommandozeile. Ändern sich die Daten zwischen zwei Sitzungen, warnt der Lauf. Jede Minute prüft
  er, ob ein Spiel läuft (Programm unter `steamapps\common`, Epic, GOG oder Xbox), vermerkt Beginn und Ende in
  `train.log` und zählt die gestörte Zeit. `runs status` zeigt die Kurzfassung, `evaluate` schreibt sie als `game_share`.

## LoRA auf Stable Diffusion 1.5

[`train-lora`](src/spritegen/training/lora.py) trainiert Adapter-Matrizen (Rang 16, 3,19 Mio. Parameter) in den
Aufmerksamkeitsschichten des UNet, das Basismodell bleibt eingefroren. Voraussetzung ist `download-models`
(SD 1.5 liegt dann im lokalen Cache). Pausieren, Fortsetzen, `runs list|status|plot|pause|resume` funktionieren
wie beim GAN.

- **Eingabe:** Die 64×64-Sprites werden mit Nearest auf 512 px vergrößert (8 px je Sprite-Pixel). Jede Klasse hat
  einen festen Prompt (`captions` in `configs/lora.yaml`, z. B. „pixeltile, meadow“).
- **Latent-Cache:** Der VAE rechnet die Bilder einmal in Latents um (6000 Bilder etwa 3 Minuten, 393 MB) und legt sie
  unter `<ml_root>/latent-cache/` ab. Läufe mit denselben Bildern nutzen den Cache.
- **Exakt fortsetzbar:** Batch, Rauschen und Zeitschritt hängen nur von Seed und Schritt ab.
- **Beispielbögen:** Alle `sample_every` Schritte erzeugt das LoRA je Klasse feste Beispiele und rechnet sie per
  Raster-Snap ([`grid_snap`](src/spritegen/generation/snap.py), Median je 8×8-Block) auf 64×64 zurück.
  Beispielbögen, Snapshots und Checkpoints zählen weder als Trainingszeit noch zum VRAM-Peak.
- **Speicher:** Training braucht etwa 11 GiB bei Batch 8 auf der 16-GB-Karte. Läuft nebenbei etwas anderes auf der
  GPU, kann Windows in den Hauptspeicher auslagern und das Training wird um ein Vielfaches langsamer.
- **Snapshots** (`snapshots/step_*.pt`) enthalten nur die LoRA-Gewichte und die Einstellungen. Mit
  `load_lora_snapshot` entsteht daraus SD 1.5 mit dem LoRA für Erzeugen und Auswertung.

## Erzeugen, vergleichen, auswerten

Ablauf nach dem Training: Sprites aus einem Snapshot erzeugen, ansehen, messen, zeichnen.

| Befehl | Wirkung |
|---|---|
| `generate --run gan-001` | 500 Sprites je Klasse aus dem neuesten Snapshot nach `<Lauf>/generated/step_<N>/` (`roh/`, `snap/`, `meta.json`). Das GAN braucht dafür Sekunden, das LoRA etwa 22 Minuten |
| `generate --run lora-001 --cfg 5 --steps 30` | LoRA mit anderer Guidance-Stärke und Schrittzahl (Standard aus dem Snapshot) |
| `generate --run lora-001 --step 1000 2000 --per-class 200` | mehrere Snapshots nacheinander (Verlauf über das Training), `--all-snapshots` für alle |
| `compare-runs --gan gan-001 --lora lora-001` | Bogen `outputs/compare/vergleich.png`: je Klasse eine Zeile echt, GAN, LoRA |
| `download-models --models inception` | einmalig: Inception-V3-Gewichte für KID (95,6 MB, mit Prüfsumme) nach `F:\ML\torch-cache` |
| `evaluate --run gan-001` | KID, Paletten-Treue, Duplikat- und Kopienrate, Naht-Score und Aufwand nach `outputs/results/results.csv` |
| `evaluate --run gan-001 --no-kid` | dasselbe ohne KID (braucht die Inception-Gewichte nicht) |
| `evaluate --run lora-001 --all` | alle erzeugten Snapshots des Laufs in einem Durchgang (Inception und Referenzmerkmale nur einmal), auch `--step 1000 2000` |
| `evaluate --floor` | KID-Rauschboden der Waben: echte Validierungssprites gegen die Referenz, nach `outputs/results/kid_rauschboden_<daten>.csv` (z. B. `_sdxl3_hex`, `--shape square` für Quadrate). Erst damit sind KID-Werte erzeugter Sprites einzuordnen |
| `plot-results --results outputs/results/results.csv` | Diagramme aus den Messwerten, nur ein Datensatz (`--data sdxl3_hex`, Standard der neueste) |

- **Zwei Stufen:** `roh/` ist die Ausgabe des Modells auf 64×64 (LoRA: nach Raster-Snap), `snap/` dasselbe nach
  Palette-Snap auf die Referenzpalette der Klasse. Gemessen wird auf `snap/`, so landen die Sprites im Spiel.
  Der Palette-Snap setzt jedes Pixel auf die nächste Farbe der Klassenpalette (Abstand in CIELAB, CIE76).
- **Reproduzierbar:** Das Startrauschen hängt nur von Seed und Klasse ab.
- **Metriken:** KID auf Inception-Features (pixelgenau 4× vergrößert, erwartungstreuer Schätzer, Mittel über 100
  Teilstichproben à 250), Referenz ist das volle Trainingsset des Laufs (Wiese mit den formerhaltenden Spiegelungen und
  Drehungen, bei Waben 4 statt 8 Varianten).
  `kid_low`/`kid_high` sind das 95-%-Bootstrap-Intervall (1000 Ziehungen, gepoolt je Klasse geschichtet), es zeigt
  die Unsicherheit durch die endliche Bildzahl eines Laufs, nicht die Streuung zwischen Läufen (dafür die Seeds).
  `kid_over_floor` zieht den Rauschboden desselben Datensatzes ab; nur so sind Läufe auf verschiedenen Datensätzen
  vergleichbar. `fd` ist der Fréchet-Abstand auf denselben Inception-Merkmalen (wie FID), sekundär. Er hängt stark von
  der Bildzahl ab und wird deshalb immer bei 200 Sprites je Klasse gemessen (gepoolt 800, Mittel aus 5 Ziehungen),
  so viele wie das Validierungsset hat; `fd_over_floor` ist der Abstand zum Rauschboden. `diversity` ist der mittlere Abstand zweier Sprites im Inception-Merkmalsraum relativ zu echten
  Sprites derselben Klasse (1 = so vielfältig wie echt, deutlich darunter deutet auf Mode Collapse).
  `palette_dist_raw` misst die Rohausgabe (LoRA bei 512 px), `palette_dist_post` nach dem Raster-Snap vor dem
  Palette-Snap (danach ist der Abstand per Konstruktion 0). `grid_fidelity` (nur LoRA) misst, wie gut die 512-px-Ausgabe
  dem 8×8-Pixelraster folgt: 1 minus Streuung innerhalb der Blöcke relativ zur Gesamtstreuung (1 = jeder Block
  einfarbig). `dup_rate` und `copy_rate` zählen exakte Duplikate unter den erzeugten Sprites und exakte Kopien von
  Referenzsprites. `seam_score` ist der Randfarbabstand zufälliger Nachbarn relativ zu echten Sprites (1 = wie echt).
  `unusable` ist 1 bei mehr als 20 % Duplikaten (Kriterium aus dem Forschungsdesign, gepoolt: eine Klasse reicht);
  bei Diversität unter 0,5 mahnt die Ausgabe eine Sichtprüfung auf Kollaps an.
- **results.csv:** Langformat für `plot-results`. Ein Snapshot vor dem Trainingsende liefert Verlaufswerte (`step`
  gefüllt), der Endstand liefert zusätzlich GPU-Stunden, VRAM-Peak, trainierte Parameter, Latenz je Sprite, Median
  der Zeit je Trainingsschritt (`step_ms`) und den Anteil der Trainingszeit mit laufendem Spiel (`game_share`).
  Die Spalte `data` nennt den Datensatz. Eine erneute Auswertung desselben Laufs und Schritts ersetzt die alten Zeilen.

## Versuchsplan (`experiment`)

[`experiment`](src/spritegen/training/experiment.py) arbeitet den Plan aus [`configs/experiment.yaml`](configs/experiment.yaml)
ab: jedes Modell auf jeder Datenstufe mit jedem Seed (2 × 3 × 3 = 18 Läufe), je Lauf Training, Erzeugen (500 je
Klasse) und Auswerten. Für alle drei Seeds kommen Verlaufspunkte über das Training dazu (200 je Klasse an festen
Snapshots, GAN nach 10 000, 30 000 und 60 000, LoRA nach 1000, 2000 und 3000 Schritten).
Vor der ersten Auswertung rechnet er den Rauschboden des Datensatzes, falls er fehlt.

| Befehl | Wirkung |
|---|---|
| `experiment plan` | Stand aller Läufe: Training, Sprites, Messwerte, Verlaufspunkte, KID, unbrauchbar, GPU-Stunden |
| `experiment run` | alles Offene nacheinander. Derselbe Befehl setzt nach Pause oder Absturz fort |
| `experiment run --model gan --max-runs 2` | nur GAN, höchstens zwei Läufe in dieser Sitzung |
| `experiment run --dry-run` | zeigt die nächsten Befehle, ändert nichts |
| `experiment run --config configs/tuning.yaml` | Tuning: 6 Konfigurationen je Modell, siehe unten |
| `experiment best --config configs/tuning.yaml` | Rangfolge nach KID auf dem Validierungsset und Gewinner je Modell |
| `experiment pipeline` | alles am Stück: Tuning, Gewinner, Erzeugungswerte, Eintragen unter `overrides`, Hauptlauf (siehe unten) |
| `experiment sampling --config configs/tuning.yaml` | Erzeugungswerte des LoRA-Gewinners (Guidance × Schritte) auf dem Validierungsset, `--dry-run` zeigt Befehle und Dauer, `--run NAME` für einen anderen LoRA-Lauf |

- **Laufnamen:** `<modell>-<name>-l<stufe>-s<seed>`, z. B. `gan-haupt-l025-s0`. Der Seed gilt fürs Training und für die
  Dateiliste der Stufe (`<data>/levels/train_l025_s0.txt`), die Stufen eines Seeds sind ineinander enthalten.
- **Tuning** ([`configs/tuning.yaml`](configs/tuning.yaml)): je Modell 6 Varianten auf voller Datenstufe mit Seed 0,
  200 Sprites je Klasse, gemessen gegen das Validierungsset (`evaluate: {reference: val}`, ohne Rauschboden), Ergebnisse
  in `outputs/results/tuning.csv`. Laufnamen `<modell>-tuning-<variante>-l100-s0`. Schritte und Batchgröße bleiben fest.

  | | cDCGAN: Lernrate G / D | DiffAugment-Anteil | | LoRA: Lernrate | Rang (= Alpha) |
  |---|---|---|---|---|---|
  | G1 | 2e-4 / 2e-4 (bisher) | 1,0 | L1 | 1e-4 (bisher) | 16 |
  | G2 | 1e-4 / 1e-4 | 1,0 | L2 | 5e-5 | 16 |
  | G3 | 1e-4 / 4e-4 (TTUR) | 1,0 | L3 | 2e-4 | 16 |
  | G4 | 2e-4 / 2e-4 | 0,5 | L4 | 1e-4 | 32 |
  | G5 | 1e-4 / 1e-4 | 0,5 | L5 | 5e-5 | 32 |
  | G6 | 1e-4 / 4e-4 | 0,5 | L6 | 2e-4 | 32 |

  `experiment best` sortiert je Modell nach gepooltem KID (mit Intervall, FD, Diversität, unbrauchbare und offene
  Läufe hinten) und gibt den Gewinner als `overrides`-Block aus, der in `configs/experiment.yaml` kommt.
- **Erzeugungswerte des LoRA** (`experiment sampling`, Abschnitt `sampling` in `configs/tuning.yaml`): Der fertige
  LoRA-Gewinner erzeugt ohne neues Training für jede Kombination aus Guidance 3, 5, 7,5, 10 und 20 oder 30 Schritten
  200 Sprites je Klasse aus demselben Startrauschen (nach `<lauf>/generated/sampling/cfg<wert>_steps<zahl>/`).
  Gemessen wird wie im Tuning gegen das Validierungsset (`outputs/results/sampling.csv`, in der Spalte `run` als
  `<lauf>@cfg<wert>-steps<zahl>`). Die Rangfolge zeigt KID mit Intervall, FD, Diversität, Rastertreue, Farbabstand der
  Rohausgabe und ms je Sprite; am Ende steht der vollständige `overrides`-Block fürs LoRA (Tuning-Gewinner plus
  `sample: {cfg, steps}`). Überlappen die Intervalle, ist der schnellere Wert genauso gut. 8 Kombinationen, etwa 2 h.
  Das muss vor dem Hauptlauf passieren, sonst müssten alle LoRA-Läufe neu erzeugt werden.
- **Pipeline** (`experiment pipeline`, seit 17.12.): arbeitet `configs/tuning.yaml` ab, nimmt je Modell den Gewinner
  (niedrigster gepoolter KID auf dem Validierungsset, brauchbar), bestimmt die Erzeugungswerte des LoRA-Gewinners,
  trägt beides unter `overrides` in `configs/experiment.yaml` ein (nur dieser Block wird ersetzt, mit Datum und
  Gewinnern als Kommentar) und startet den Hauptplan. Sie hält an, statt zu raten: ohne brauchbaren Gewinner, wenn
  dort schon andere `overrides` stehen oder schon Hauptläufe ohne Tuning-Ergebnis begonnen haben. Derselbe Befehl setzt
  an jeder Stelle fort, insgesamt etwa 38 h.
- **Wach halten:** Solange `run`, `sampling` oder `pipeline` arbeiten, schläft Windows im Leerlauf nicht ein, der
  Bildschirm darf ausgehen. „Energie sparen“ von Hand oder ein zugeklappter Deckel halten den Plan trotzdem an.
- **Reihenfolge:** Seeds außen, dann Stufen (100 zuerst), dann Modelle. Nach dem ersten Seed liegt ein vollständiger
  Vergleich beider Modelle über alle Stufen vor.
- **Prozesse:** jede Stufe läuft als eigener Prozess. Strg+C pausiert das Training sauber (der Plan wartet, bis
  gespeichert ist) und hält den Plan an. Ein divergierter Lauf wird übersprungen und zählt als unbrauchbar.
  Start, Ende und Ergebnis jeder Stufe stehen in `outputs/experiment/<name>/ablauf.log`, die Konfiguration je Lauf
  daneben unter `configs/`.
- **Dauer:** etwa 1,1 h je GAN-Lauf und 0,5 h Training plus 30 min Erzeugen je LoRA-Lauf, mit Verlaufspunkten für
  alle Seeds (LoRA etwa 35 min je Lauf) zusammen etwa 25 h. Das Tuning braucht etwa 11 h (6 × 1,1 h GAN, 6 × 0,75 h
  LoRA), die Erzeugungswerte etwa 2 h. Während der Läufe nicht spielen, sonst sind die GPU-Zeiten gestört (der Plan warnt).

## Karten fürs Spiel (DorfGen)

Das Spiel holt Karten aus einem Ordner (vorgeneriert) oder von einem laufenden Server (live). Beides bedient dieses
Repo, in beiden Fällen im selben Kartenformat ([`cards.py`](src/spritegen/generation/cards.py)).

Seit dem 04.11.2026 wählt das Panel in DorfGen das Modell (LoRA vorausgewählt, oder GAN). Jedes Modell hat einen eigenen
Kartenordner und einen eigenen Server:

| Modell | Kartenordner (vorgeneriert) | Server (live) |
|---|---|---|
| LoRA | `Cards/lora/<art>/` | Port 8000 (Standard aus `game.yaml`) |
| GAN | `Cards/gan/<art>/` | Port 8001 (`--port 8001`) |

`<Cards>` steht unten für `Assets/StreamingAssets/Cards` von DorfGen, auf dem Desktop
`F:/Unity/Projects/DorfGen/Assets/StreamingAssets/Cards`.

| Befehl | Wirkung |
|---|---|
| `export-cards --run gan-001 --out <Cards>/gan` | neueste Erzeugung des GAN-Laufs (`snap/`) als Karten in den GAN-Ordner des Spiels |
| `export-cards --run lora-001 --out <Cards>/lora --step 3000 --count 100` | LoRA, bestimmter Schritt, höchstens 100 Karten je Klasse |
| `export-cards --input data/hex/val --name echt --out <Cards>/gan` | echte Sprites als Vergleich ins Spiel (im Ordner des Modells, unter dem sie erscheinen sollen) |
| `export-cards --run gan-001 --out <Cards>/gan --clean` | vorher auch die Platzhalter aus den beschriebenen Ordnern löschen |
| `card-server --run lora-sdxl-002` | LoRA-Server auf `http://127.0.0.1:8000/generate?type=wiese`, erzeugt jede Karte auf Anfrage |
| `card-server --run gan-sdxl-002 --port 8001` | GAN-Server auf Port 8001, den das Panel fürs GAN anfragt |
| `card-server --run lora-sdxl-002 --cfg 5 --seed 7` | LoRA mit eigener Guidance, Seeds ab 7 (jede Karte +1) |
| `card-server --solid` | ohne Modell und Daten: einfarbige Waben (Wiese hellgrün, Wald dunkelgrün, Feld gelb, Haus rotbraun, jede Karte etwas heller oder dunkler), zum Prüfen der Verbindung. Die Farbe jeder Karte steht im Terminal. Mit Nachbarn liegt die Farbe zwischen der eigenen und der mittleren Farbe der Nachbarn |

- **Kartenformat:** Das Spiel schneidet die Wabe als Geometrie aus dem Bild und zeichnet sie mit Trilinear-Filter und
  Mipmaps (`CardGenerator.cs` in DorfGen). Mit den
  Sprites aus `snap/` mischte der Filter das Magenta der Ecken in die Randpixel (bis 33 %, rosa Fuge zwischen den
  Karten), und Unity vergrößerte die 64 px weich auf die Zelle (34 bis 290 px). Deshalb bekommt jede Karte außerhalb der
  Wabe die Farbe des nächsten Pixels innerhalb (deckend, ohne Alphakanal) und wird pixelgenau auf 512 px vergrößert
  (`card_size`). Innerhalb der Wabe bleibt jedes Pixel, wie es ausgewertet wurde. Kosten im Spiel: etwa 1,4 MB
  Grafikspeicher je gelegter Karte.
- **Kartenarten:** Das Spiel kennt dieselben Arten wie die Modelle: `wiese`, `wald`, `feld`, `haus`. Die Zuordnung steht in
  [`configs/game.yaml`](configs/game.yaml). Ordnet sie einer Kartenart mehrere Klassen zu, zieht jede Karte eine davon.
  Eine leere Liste heißt kein Modell: Dann lässt der Export den Ordner unverändert (Platzhalter bleiben), und der Server
  antwortet mit einer Meldung, die das Panel zeigt.
- **Ordner:** `cards_dir` in `configs/game.yaml` (überschreibbar mit `DORFGEN_CARDS_DIR`) ist der Ordner `Cards` von
  DorfGen. Das Modell steht nicht darin, deshalb beim Export immer `--out <Cards>/lora` oder `--out <Cards>/gan`
  angeben. Ohne `--out` schriebe `export-cards` nach `Cards/<art>/`, wo das Spiel nicht mehr sucht. Der Pfad in
  `game.yaml` gilt nur für einen Rechner. Unity findet neue Karten beim nächsten Klick. Ein Export ersetzt den vorigen samt
  der `.meta`-Dateien, die der Editor anlegt. Welche Dateien er geschrieben hat, steht in `.spritegen_export.json`.
  Andere Bilder bleiben, außer mit `--clean`. Die Dateien landen im git-Arbeitsbaum von DorfGen.
- **Ein Server zur Zeit:** Live läuft immer nur einer der beiden Server, nie beide gleichzeitig (Entscheidung vom
  04.11.2026). So konkurrieren die Modelle nicht um GPU und Grafikspeicher, und die gemessene Latenz je Karte bleibt
  unverfälscht. Zum Modellwechsel den laufenden Server beenden (Strg+C), den anderen starten und im Panel dasselbe
  Modell wählen.
- **Live:** Der Server lädt den Snapshot einmal, wärmt das Modell auf und erzeugt jede Karte wie `generate`
  (Wabe, Palette-Snap). Ein GAN-Sprite ist mit gleichem Seed pixelgleich mit dem ersten Sprite aus `generate`
  (per Test geprüft). Jede Anfrage steht mit Klasse, Seed und Dauer im Terminal, der Seed auch im Antwortkopf `X-Seed`.
  Wie lange eine LoRA-Karte live dauert (Batch 1), ist noch nicht gemessen. In `generate` sind es etwa 0,9 s je Sprite
  im Batch, das Zeitlimit des Spiels ist 120 s. `GET /` zeigt Lauf,
  Schritt und Zuordnung, `GET /info` dasselbe als JSON. Ist der Port belegt, bricht der Start vor dem Laden des Modells
  ab.

### Nachbarn (LoRA-Inpainting)

Damit eine neue Karte zu den Karten daneben passt, kann das Spiel die Bilder der belegten Nachbarzellen mitschicken
(Entscheidung vom 07.12.2026: nur im Spiel, nur das LoRA, im Spiel per Schalter zu- und abschaltbar). Die Auswertung
(KID usw.) bleibt davon unberührt, sie erzeugt ohne Nachbarn.

```
POST /generate
Content-Type: application/json

{"type": "wald", "neighbors": {"e": "<PNG als base64>", "nw": "<PNG als base64>"}}
```

- **Richtungen** im Bild, oben ist Norden: `e` rechts, `ne` rechts oben, `nw` links oben, `w` links, `sw` links unten,
  `se` rechts unten. Das ist die Reihenfolge von `EvenRowOffsets` und `OddRowOffsets` in `PlayfieldState.cs`
  (Unity zählt y nach oben): gerade Reihe `(1,0) (0,1) (-1,1) (-1,0) (-1,-1) (0,-1)`, ungerade Reihe
  `(1,0) (1,1) (0,1) (-1,0) (0,-1) (1,-1)`. Nur belegte Zellen schicken, jede Richtung höchstens einmal.
- **Bilder:** am einfachsten die PNG-Bytes, die das Spiel für die Nachbarkarte vom Server bekommen hat, sonst die Textur
  der Karte als PNG (Platzhalter, Startkarte). Jede Größe geht, es zählt wie im Spiel die größte mittige Wabe. Auch
  `data:image/png;base64,…` wird angenommen.
- **Was passiert:** [`neighbors.py`](src/spritegen/generation/neighbors.py) legt die Nachbarn so um die neue Wabe, wie
  sie im Spiel liegen. Im 64×64-Quadrat zeigt ein 4 Pixel breiter Streifen rings um die Wabe die angrenzenden Pixel
  der Nachbarn, weiter außen und ohne Nachbar steht wie im Training Magenta. Das LoRA erzeugt nur die Wabe neu: Nach
  jedem Entrauschungsschritt ersetzt `sample_latents` den Bereich außerhalb der Wabe durch die Latents dieser
  Leinwand, verrauscht auf den aktuellen Zeitpunkt. Ein eigenes Inpainting-Modell braucht es nicht. Bei 8-facher
  Vergrößerung ist ein Latent-Pixel genau ein Sprite-Pixel, die Wabenmaske passt also 1:1.
- **Warum nur ein Streifen:** Das LoRA kennt Waben nur mit Magenta ringsum. Füllen die Nachbarn das ganze Quadrat,
  malt es große rote Flächen in Wiesen (nach der Palette 21 % rote Pixel statt 4 % ohne Nachbarn). Mit 3–4 Pixeln
  Streifen sind es 0 %, ab 6 Pixeln kommt das Rot zurück. Wald und Feld fügen sich bei jeder Breite nahtlos ein.
  Kleinere Guidance, ein Negativprompt und RePaint-Nachrauschen halfen weniger oder verschoben die Klasse (Versuch vom
  07.12.2026 mit `lora-sdxl-001`, Details im Kopf von `neighbors.py`).
- **Dauer:** etwa so lang wie ohne Nachbarn (RTX-Messung 07.12.: 1,2 s je Karte mit sechs Nachbarn, 1,1 s ohne). Der
  Server wärmt den Inpainting-Weg beim Start mit auf, sonst bräuchte die erste Karte mit Nachbarn rund 6 s.
- **Antwort:** wie bei GET, dazu `X-Neighbor-Mode` (`inpaint`, `ignored` beim GAN oder `none` ohne Nachbarn) und
  `X-Neighbors` (die Richtungen, die ankamen). Das GAN nimmt die Anfrage an und erzeugt wie ohne Nachbarn.
  `GET /info` meldet `"neighbors": "inpaint"` oder `"none"`, daran kann das Spiel den Schalter freigeben.
- **Fehler:** kaputtes JSON, unbekannte Richtung, ungültiges base64 oder ein unlesbares Bild geben 400 mit einer
  Meldung fürs Panel, mehr als 32 MB 413.

## Persönliche Einschätzung (`rating-sheet`)

Statt einer Nutzerstudie bewertet Morris die Kacheln selbst, blind und nach festen Kriterien, als zusätzliche Tendenz
neben den Messwerten (Entscheidung vom 13.12.2026). [`rating-sheet`](src/spritegen/evaluation/rating.py) baut dafür
einen Bewertungsbogen:

| Befehl | Wirkung |
|---|---|
| `rating-sheet make --runs gan-sdxl-003 lora-sdxl-003` | Bogen nach `outputs/bewertung/<Datum>/`: je Quelle und Klasse 20 zufällige Kacheln (echte aus `data/sdxl3_hex/val`, erzeugte aus dem neuesten Snapshot), gemischt und neu nummeriert |
| `rating-sheet make --runs … --name final --per-class 20 --real none` | eigener Ordnername, andere Stichprobe, ohne echte Kacheln |
| `rating-sheet pairs --runs gan-… lora-… --per-class 15 --name final` | Paarvergleich in denselben Ordner: je Klasse 15 Paare aus einer GAN- und einer LoRA-Kachel (Modell = Laufname bis zum ersten `-`), Kacheln gleichmäßig über die Läufe, Seite zufällig und je Klasse ausgeglichen, ohne die Kacheln des Bogens |
| `rating-sheet score --sheet outputs/bewertung/final` | führt `bewertung.csv` mit dem Schlüssel zusammen: mittlere Note je Quelle und Kriterium, je Klasse in `bewertung_auswertung.csv`. Liegt `paarvergleich.csv` im Ordner, dazu der Anteil gewonnener Paare je Modell mit 95-%-Intervall (Wilson) und Binomialtest gegen 50 %, gesamt und je Klasse (`paarvergleich_auswertung.csv`) |

- **Bogen:** `bogen.html` ist eine einzige Datei mit allen Bildern, per Doppelklick im Browser öffnen. Gezeigt werden nur
  Nummer und Kartenart, die Herkunft steht in `schluessel.csv` (vor dem Bewerten nicht öffnen). Magenta außerhalb der
  Wabe ist transparent.
- **Kriterien,** je 1 (schlecht) bis 5 (sehr gut): saubere Pixel-Art, Klasse sofort erkennbar, würde ich im Spiel
  verwenden. „Saubere Pixel-Art“ hieß bis zum 22.12.2026 „Sieht aus wie Pixel-Art“; nach dem Snap ist technisch alles
  Pixel-Art, gemeint ist die Sauberkeit (5 wie von Hand gepixelt, 3 Sprenkel und Einzelpixel-Rauschen, 1 Pixelbrei).
- **Bedienung:** Tasten 1–5 bewerten das markierte Kriterium und springen weiter, Pfeiltasten blättern. Der Stand bleibt
  im Browser gespeichert. „Ergebnisse herunterladen“ schreibt `bewertung.csv`, die Datei in den Ordner des Bogens legen.
- **Paarvergleich** (`paare.html`, seit 22.12.2026): je Paar die Kachel wählen, die besser aussieht (erzwungene Wahl,
  kein Gleichstand). Tasten ← oder 1 links, → oder 2 rechts, Backspace zurück. „Ergebnisse herunterladen“ schreibt
  `paarvergleich.csv`. Erst den Notenbogen ausfüllen, dann die Paare: Nebeneinander erkennt man die Modelle leichter.
  `score` meldet auch den Anteil linker Wahlen (Seitenvorliebe).
- **Für die Arbeit:** eine Person, die das System selbst gebaut hat, also nur eine Tendenz und kein Beleg (Limitation).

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
| `metric` | `kid`, `kid_low`, `kid_high`, `kid_over_floor`, `fd`, `fd_over_floor`, `diversity`, `palette_dist_raw`, `palette_dist_post`, `grid_fidelity`, `dup_rate`, `copy_rate`, `seam_score`, `unusable`, `gpu_hours`, `vram_peak_gb`, `trainable_params`, `latency_ms`, `step_ms`, `game_share` |
| `value` | Messwert |
| `step` | Trainingsschritt bei Verlaufswerten, leer beim Endwert |
| `run`, `snapshot_step` | Lauf und Schritt des ausgewerteten Snapshots |
| `shape` | Form der Sprites des Laufs: `hex` oder `square` |
| `data` | Datensatz (Ordner über `train/`), z. B. `sdxl3_hex`, optional |

Daraus entstehen KID-Lernkurven über die Datenstufen (auch für `kid_over_floor`, `fd` und `diversity`), die Seed-Streuung,
der Trainingsverlauf, der Aufwand, die Paletten-Treue und der KID je Klasse. Dazu kommt `seed_tabelle.csv` mit
Mittel, Standardabweichung, Spannweite und Zahl der Seeds je Modell, Datenstufe, Klasse und Metrik sowie der Zahl
unbrauchbarer Läufe. Stehen mehrere Datensätze in der Tabelle, zeichnet `plot-results` nur einen (`--data`, sonst
den zuletzt ausgewerteten), denn KID-Werte verschiedener Datensätze sind nicht direkt vergleichbar.
