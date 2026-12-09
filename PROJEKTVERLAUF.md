# Projektverlauf SpriteGenLM

Stand: 09.12.2026 (217 Tests grün)

Python-Teil der Bachelorarbeit **„Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im
Vergleich zu einer GAN-Baseline“** (IU). Verglichen werden zwei Ansätze, die Sprites für das Dorfromantik-artige Spiel
**DorfGen** (Unity, eigenes Repo) erzeugen:

- **LoRA auf Stable Diffusion 1.5**: vortrainiertes Diffusionsmodell, nur kleine Adapter werden trainiert
- **cDCGAN**: von Grund auf trainiertes konditionales GAN mit DiffAugment, Spectral Norm und Projection-Discriminator

Hypothesen laut Forschungsdesign: H1 LoRA erreicht einen niedrigeren KID als das GAN, H2 der Abstand wächst bei
weniger Daten, H3 das GAN streut stärker über die Seeds. Maßgeblich ist das Forschungsdesign (Word-Dokument, siehe
[Wo liegt was](#wo-liegt-was)); bei Widerspruch gelten dessen Nachträge.

---

## Inhalt

1. [Stand auf einen Blick](#stand-auf-einen-blick)
2. [Vorgehen chronologisch](#vorgehen-chronologisch)
3. [Entscheidungen](#entscheidungen)
4. [Pipeline](#pipeline)
5. [Modelle und Training](#modelle-und-training)
6. [Auswertung und Metriken](#auswertung-und-metriken)
7. [Ergebnisse der Pilotläufe](#ergebnisse-der-pilotläufe)
8. [Erkenntnisse und behobene Probleme](#erkenntnisse-und-behobene-probleme)
9. [Offene Punkte](#offene-punkte)
10. [Wo liegt was](#wo-liegt-was)

---

## Stand auf einen Blick

| Bereich | Stand |
|---|---|
| Daten | bisher: 3 Klassen aus LPC-Teilen (Composer). Ab 12.11.: eigene SDXL-Bilder, importiert mit `import-images` (Wiese, Wald, Feld, Haus je 600 Train + 200 Val, 48 Farben je Klasse, als Wabe in `data/sdxl_hex`), darauf `*-sdxl-001`. Seit 09.12. der neue Datensatz in `data/sdxl2_hex`: alle vier Klassen neu erzeugt mit Farbanker und neuen Wald- und Feld-Prompts, farblich angeglichen, 940 von 4000 Rohbildern aussortiert, je Klasse 600 Train + 200 Val, eine Palette für alle Klassen (64 Farben). Darauf trainieren `gan-sdxl-002` und `lora-sdxl-002` |
| Modelle | cDCGAN und LoRA implementiert, pausier- und fortsetzbar trainierbar |
| Auswertung | KID, Paletten-Treue, Duplikat- und Kopienrate, Naht-Score, Aufwand, Rauschboden |
| Pilotläufe | je ein Lauf pro Modell auf den SDXL-Waben mit vier Klassen (`gan-sdxl-001`, `lora-sdxl-001`, noch nicht ausgewertet), davor auf LPC-Waben (`gan-hex-001`, `lora-hex-001`) und zwei ältere auf Quadraten |
| Spiel | Karten-Export und Live-Server für DorfGen, Kartenarten = Klassen, je Modell eigener Kartenordner und Server, live läuft immer nur ein Server. Erster Live-Test im Spiel am 04.11. erfolgreich. Seit 19.11. mit Kartenart Haus. Seit 07.12. nimmt der LoRA-Server auf Wunsch die Nachbarkarten mit (Inpainting, `POST /generate`), im Spiel seit 08.12. per Schalter „An Nachbarn anpassen“ |
| Notebook | `notebooks/workflow.ipynb` führt durch den ganzen Ablauf |
| Offen | Training und Auswertung der `*-sdxl-002`-Läufe, Versuchsplan mit zwei Datenquellen, Methodik und Share-Alike mit dem Betreuer, LoRA-Probleme auf Waben, Tuning, Nutzerstudie |

Hardware: RTX 5070 Ti (16 GB), PyTorch 2.13.0+cu130, Python 3.12.6. Große Dateien liegen unter `F:\ML`.

---

## Vorgehen chronologisch

| Datum | Schritt |
|---|---|
| 04.08.2026 | Repo und Python-Grundgerüst angelegt |
| 14.10. | `hexmask` ins Paket integriert, Forschungsdesign (Word) als Grundlage festgelegt |
| 15.10. | Datenquelle von Kenney (Tiny Town) auf LPC (OpenGameArt) umgestellt, 8 Packs geladen, Lizenzen geprüft. Klassen auf Wiese, Wald, Haus, Feld eingegrenzt. Inventur-Werkzeug gebaut |
| 16.10. | Zielgröße 64×64 und Zusammensetzen aus 32×32-LPC-Teilen beschlossen. Identische Tiles nur einer Klasse. Speicher nach `F:\ML`, Umgebung (diffusers, peft, torch-fidelity), Download-Werkzeuge, Diagramme, Rechenzeiten gemessen, Word-Dokument mit Nachträgen und Ablaufdiagramm |
| 19.10. | **Composer** gebaut, Prototyp begutachtet, **Haus gestrichen**. **Pausierbarer Trainer** (cDCGAN) und **LoRA-Trainer** gebaut, erster GAN-Lauf `gan-001` (quadratisch) |
| 20.10. | LoRA-Lauf `lora-001`. **Erzeugen, Vergleichsbogen, Auswertung** (KID, Palette, Duplikate, Naht) gebaut, Inception-Gewichte für KID geladen, erste Messwerte |
| 23.10. | **Training auf Waben** beschlossen: `hexify`, formerhaltende Augmentation (Commit von Morris) |
| 28.10. | Erzeugen und Auswerten auf Waben umgestellt, `gan-hex-001` und `lora-hex-001` trainiert, erzeugt und ausgewertet. Nachträge im Word-Dokument |
| 30.10. | **Karten fürs Spiel** (`export-cards`, `card-server`), Kartenarten des Spiels = Klassen, **Workflow-Notebook**. Nachtrag „Ausblick: Übergänge zwischen Nachbarn“ |
| 04.11. | DorfGen: Das Panel wählt das Modell (LoRA oder GAN), je Modell eigener Kartenordner (`Cards/lora/<art>/`, `Cards/gan/<art>/`) und eigener Server (LoRA Port 8000, GAN Port 8001). Beschlossen: **Live-Server laufen einzeln**. Nachtrag im Forschungsdesign. **Erster erfolgreicher Live-Test im Spiel** mit beiden Wabenmodellen, siehe [Erster Test im Spiel](#erster-test-im-spiel-04112026) |
| 10./11.11. | Morris erzeugt eigene Trainingsbilder: JuggernautXL (SDXL) mit dem LoRA „SomeTile Tile-set“ (0,8), 1024 px, 30 Schritte, CFG 6,5, nahtlos, je Klasse 1000 Bilder aus 4 Prompts (Wiese, Wald, Feld, Haus), unter `F:\ML\train_data_gen\dataset_raw` |
| 12.11. | Durchsicht: Wiese, Feld und Haus gut, Wald unbrauchbar. **`import-images`** gebaut: Ausschnitte, Raster-Snap auf 64×64, Palette je Klasse, Split nach Quellbild, Motivausschnitt fürs Haus. Alle vier Klassen importiert (Wald vorerst mit den alten Bildern) und als Waben unter `data/sdxl_hex`. **Training umgestellt:** Haus in `data.yaml`, `root` von GAN und LoRA auf `data/sdxl_hex/train` |
| 14.11. | Umzug aller Projekte von C: nach F: (SpriteGenLM unter `F:\Projects\PycharmProjects\SpriteGenLM`, DorfGen unter `F:\Unity\Projects\DorfGen`) |
| 18./19.11. | `gan-sdxl-001` (100 000 Schritte, 1,02 GPU-h) und `lora-sdxl-001` (4000 Schritte, 0,48 GPU-h) auf den SDXL-Waben trainiert. Der erste LoRA-Start am 18.11. brach nach 35 s ohne Meldung ab (Zugriffsverletzung in `torch_cpu.dll`, vor dem ersten Schritt), nachgestellt lief derselbe Start durch, der Neustart am 19.11. auch. **Kartenart Haus** im Spiel (DorfGen) und in `configs/game.yaml`, `cards_dir` zeigt jetzt auf den Desktop |
| 07.12. | **Nachbarbezug im Live-Server** (nur LoRA): `POST /generate` nimmt die Bilder der belegten Nachbarzellen mit, `neighbors.py` legt sie wie im Spiel um die neue Wabe, `sample_latents` hält den Bereich außerhalb der Wabe bei jedem Schritt fest (Inpainting ohne eigenes Modell). Erster Versuch mit `lora-sdxl-001`: Füllen die Nachbarn das ganze Quadrat, malt das LoRA große rote Flächen in Wiesen (21 % rote Pixel statt 4 %). Ursache: es kennt Waben nur mit Magenta ringsum. Lösung: nur ein 4-px-Streifen der Nachbarn, weiter außen Magenta (0 % Rot, Wald und Feld nahtlos). Verworfen: kleinere Guidance, Negativprompt, RePaint-Nachrauschen. 1,2 s je Karte wie ohne Nachbarn, Aufwärmen beim Start. Dazu `GET /info`, die einfarbigen Testkarten mischen die Farbe der Nachbarn ein, README beginnt mit einem Schnellstart für beide Server |
| 08.12. | Neuer Datensatz vorbereitet (in `train_data_gen`): Prompts mit Farbanker, Wald als Kronendach, Feld nur mit Reihen, Farbangleichung `grade_colors.py`. Die alten Rohbilder liegen im Archiv, der volle Lauf (4 × 1000 Bilder, etwa 8:20 h) steht aus. **Eigene Datenordner:** `import-images` schreibt jetzt nach `data/sdxl2`, GAN und LoRA trainieren auf `data/sdxl2_hex/train`. Im Spiel (DorfGen) der Schalter „An Nachbarn anpassen“. **Lizenzen der Composer-Daten** geprüft: Alle Pack-Seiten nennen CC-BY-SA 3.0, auf OpenGameArt genügt eine der genannten Lizenzen, der LPC verlangte die Doppellizenz CC BY-SA 3.0 und GPLv3. Die Notiz vom 15.10. „einzelne Beiträge nur GPL 3.0+ oder LGPL 3“ war eine Fehldeutung. Credits für den Anhang in `docs/anhang_lizenzen_lpc.md`. Im Forschungsdesign vermerkt: zwei Datenquellen und die mögliche Verzerrung zugunsten des LoRA |
| 09.12. | **Neuer Datensatz fertig** (in `train_data_gen`): voller Lauf 4 × 1000 Rohbilder, Farbangleichung, 940 Bilder nach Messwerten aussortiert (Streifen, braune Kästchen, Rohre, lange Stämme, Felder ohne Getreide, abgeschnittene Häuser; Liste mit Grund je Bild in `configs/import_exclude.txt`, Regeln im Projektverlauf von train_data_gen). Es bleiben Wiese 709, Wald 694, Feld 727, Haus 930 Rohbilder. `import-images` nach `data/sdxl2`, `hexify` nach `data/sdxl2_hex`: je Klasse 600 + 200, bei Wiese, Wald und Feld teils zwei Viertel eines Bildes. Geprüft: kein aussortiertes Bild im Datensatz. **Training gestartet** um 13:37, nacheinander `gan-sdxl-002` (100 000 Schritte) und `lora-sdxl-002` (4000 Schritte) |

---

## Entscheidungen

| Datum | Entscheidung | Begründung | Ersetzt |
|---|---|---|---|
| 15.10. | **LPC (OpenGameArt) statt Kenney.** Tiny Town bleibt nur als Entwicklungsdaten | mehr und passendere Motive; Hex-Packs (Kenney Hexagon, Toon Hex) haben zu wenige verschiedene Bilder | Kenney als Quelle |
| 15.10. | **Wasser und Dorf raus**, keine eigene Basis-Klasse | Wasser nicht gebraucht; das Basis-Sprite im Spiel wird zufällig aus den Klassen gezogen | 6 Klassen aus dem Design |
| 15.10. | **Klassen ausgeglichen**, Datenstufen je Klasse ziehen | die Spielklassen werden gleich oft gezogen | – |
| 15.10. | Lizenzen geprüft: alle Packs CC-BY-SA 3.0, teils GPL, kein NC/ND | Share-Alike-Folgen fürs Modell noch mit dem Betreuer klären | – |
| 16.10. | **64×64 statt 32×32**, Sprites **aus echten LPC-Teilen zusammengesetzt** | ein Haus braucht 2×2 Teile, fertige Einzelsprites gibt es in LPC nicht, 64 px sind fürs GAN bezahlbar; Pixel-Stil bleibt (Titel) | 32×32-Tiles |
| 16.10. | **Große Dateien nach `F:\ML`** | C: war fast voll (12 GB frei) | – |
| 19.10. | **Composer-Prototyp freigegeben** (Wiese, Wald, Feld) | stimmige Sprites aus 2×2 Teilen mit Farbnähe-Regel | – |
| 19.10. | **Haus gestrichen** (Rezept bleibt im Code) | Frontansicht statt Draufsicht, nur 17 verschiedene Bauweisen bei 800 Sprites | 4 Klassen |
| 19.10. | **Validierungsset 200 Sprites je Klasse**, Training 600 (25 % = 150) | 150 ist die Richtschwelle der Inventur | – |
| 19.10. | **Englische Prompts** fürs LoRA („pixeltile, meadow / forest / farmland“), Voreinstellung von Claude, nicht ausdrücklich bestätigt | SD 1.5 kennt englische Begriffe, Klassennamen bleiben deutsch | „pixeltile, <Klasse>“ |
| 23.10. | **Training auf Waben** (`hexify`), Wiese nur gespiegelt und 180° gedreht | die Modelle sollen die Form des Spiels lernen; eine 90°-Drehung bildet die Wabe nicht auf sich ab | „Hex nur am Ende per Maske“ |
| 28.10. | **Kopienrate** als zusätzliche Metrik übernommen (laut Word-Nachtrag) | synthetische Daten: Auswendiglernen sichtbar machen | – |
| 28.10. | **Unbrauchbar-Kriterium (Vorschlag):** Duplikatrate > 20 % oder Kollaps in der Sichtprüfung | vor den Hauptläufen festlegen | – |
| 28.10. | Fremde Stile als Zusatzdaten nur bei Datenmangel (Plan C) | würde die Referenz unscharf machen; bisher 0 % Duplikate | – |
| 30.10. | **Kartenarten im Spiel = Klassen** (wiese, wald, feld), Zuordnung in `configs/game.yaml` | 1:1-Abbildung zwischen Spiel und Modellen | – |
| 30.10. | Übergänge zwischen Nachbarn **nicht Teil der Arbeit**, nur Ausblick | Inpainting mit dem LoRA wäre möglich, Kandidatenwahl per Naht-Score als einfache Vorstufe | – |
| 04.11. | **Live-Server einzeln:** immer nur einer der beiden Kartenserver (LoRA Port 8000 oder GAN Port 8001), nie beide gleichzeitig. Beim Modellwechsel im Live-Modus erst den laufenden Server beenden, dann den anderen starten. Vorgenerierte Karten betrifft das nicht | die Modelle konkurrieren nicht um GPU und Grafikspeicher, die Latenz je Karte bleibt je Modell unverfälscht messbar | – |
| 12.11. | **Neue Datenquelle:** eigene SDXL-Bilder statt LPC-Komposition, eingelesen mit `import-images` | keine 2×2-Schnitte mehr, nahtlose Texturen, Haus wird möglich (Spieltest vom 04.11.). Folgen für die Arbeit siehe unten | LPC-Composer als Datenquelle |
| 12.11. | **Haus wieder als vierte Klasse** | mit den SDXL-Bildern gibt es ein Haus von oben auf Wiese, Motivausschnitt um das Haus | „Haus gestrichen“ vom 19.10. |
| 12.11. | **Palette je Klasse reduzieren** (48 Farben, k-Means in CIELAB über die Trainingssprites) | die SDXL-Bilder haben rund 200 000 Farben je Bild, erst die Reduktion macht echte Pixel-Art und hält die Paletten-Treue aussagekräftig | – |
| 07.12. | **Gemeinsame Palette** für alle Klassen (`palette: shared`, 64 Farben) und Quelle `dataset_graded` (farblich angeglichene Rohbilder aus train_data_gen) | im Spiel ergaben die Karten keine zusammenhängende Welt: Paletten der Klassen teilten nur 4 bis 19 % ihrer Farben, Wiese knallgrün, Gras ums Haus gelber als die Wiese. Messung siehe PROJEKTVERLAUF in train_data_gen (07.12.2026): die Angleichung senkt den Naht-ΔE zufällig gelegter Karten von 34 auf 27 (gleiche Klasse), die gemeinsame Palette allein ändert messbar nichts | Palette je Klasse (48 Farben), Quelle `dataset_raw` |
| 12.11. | **Wald aussortieren** | Ergebnis der Durchsicht (16 Ähnlichkeitsgruppen): kaum ein Bild zeigt Wald von oben, sondern Birkenstämme von der Seite, Ruinen, Mauern und Steinwege oder reinen Laubboden. Der Wald wird neu erzeugt | – |
| 07.12. | **Nachbarbezug als Option im Spiel**, nur fürs LoRA, im Spiel per Schalter zu- und abschaltbar. Im Spiel steht der Schalter zu Beginn aus (DorfGen, 08.12.) | einzelne Karten passten im Spiel nicht zu ihren Nachbarn; das GAN hat keinen Weg, Nachbarpixel vorzugeben. Die Auswertung (KID usw.) erzeugt weiter ohne Nachbarn, der Vergleich der Modelle bleibt also unberührt | teilweise „Übergänge nur Ausblick“ vom 30.10. (gilt weiter für die Auswertung) |
| 08.12. | **Neuer Datensatz in eigene Ordner** (`data/sdxl2`, `data/sdxl2_hex`), die alten bleiben unverändert | Läufe holen Palette (Kartenserver) und Referenz (Auswertung) aus ihrem Trainingsordner. Ein Import über die alten Ordner hätte `gan-sdxl-001` und `lora-sdxl-001` still verändert | `data/sdxl`, `data/sdxl_hex` als einziger SDXL-Datensatz |
| 08.12. | **Composer-Sprites bleiben als Vergleich** (Entscheidung von Morris, festgehalten in train_data_gen): echte LPC-Pixel-Art gegen SDXL-erzeugte Trainingsdaten, je mit cDCGAN und LoRA | die vier Läufe auf Composer-Daten (`gan-001`, `lora-001`, `gan-hex-001`, `lora-hex-001`) gibt es schon; der Vergleich zeigt, was die Datenquelle ausmacht | 12.11. „Neue Datenquelle“ nur insofern, als der Composer nicht mehr wegfällt |

Noch nicht entschieden: Dorf dauerhaft raus, Unbrauchbar-Kriterium endgültig, Format der Nutzerstudie, Share-Alike
mit dem Betreuer.

---

## Pipeline

| # | Befehl | Ergebnis |
|---|---|---|
| 1 | `download-data`, `download-models --models sd15 inception` | LPC-Packs in `data/raw/`, SD 1.5 und Inception im Cache |
| 2 | `inventory --export` | Tiles je Klasse in `data/processed/` (Teile-Pool: Wiese 37, Wald 99) |
| 3 | `compose` | 64×64-Sprites in `data/composed/` mit Train/Val, Datenstufen, Manifest, Lizenzliste |
| 4 | `hexify` | dieselben Sprites als Wabe in `data/hex/` (darauf wird trainiert) |
| 5 | `train-gan`, `train-lora` | Läufe in `F:\ML\runs\<name>` |
| 6 | `generate` | 500 Sprites je Klasse, roh und nach Palette-Snap |
| 7 | `compare-runs` | Vergleichsbogen echt, GAN, LoRA |
| 8 | `evaluate --floor`, `evaluate --run …` | Rauschboden und Messwerte in `outputs/results/` |
| 9 | `plot-results` | Diagramme in `outputs/figures/` |
| 10 | `export-cards --out …/Cards/<modell>`, `card-server` | Karten in DorfGen, vorgeneriert (je Modell ein Ordner) oder live (immer nur ein Server: LoRA auf Port 8000 oder GAN mit `--port 8001`) |

Läufe verwalten: `runs list | status | plot | pause | resume`. Einzelheiten stehen im [README](README.md).

**Composer:** Jedes Sprite besteht aus 2×2 unveränderten 32×32-Teilen. Wiese und Wald kommen aus der Inventur.
Feld kombiniert Ackerboden, Nutzpflanzen, Heu und Getreide aus dem Terrain-Atlas. Die vier Zellen müssen ähnliche
Mittelfarben haben (kein Flickenteppich). Jedes Sprite ist voll deckend, im Datensatz einmalig und aus dem Seed
reproduzierbar. Die Datenstufen 25/50/100 % sind je Seed ineinander enthalten.

**Waben:** Regelmäßiges Sechseck mit Spitze oben wie in DorfGen, 64 px hoch und 55,4 px breit (2764 von 4096
Pixeln). Außerhalb liegt Magenta als Hintergrundfarbe, die Modelle lernen die Form mit.

---

## Modelle und Training

**cDCGAN** (`src/spritegen/models/gan/`): Der Generator verbindet das Rauschen (128) mit einem Label-Embedding und
nutzt ConvTranspose, BatchNorm und tanh. Der Discriminator nutzt Spectral Norm und ein Projection-Embedding, dazu
Hinge-Loss und einen EMA-Generator. DiffAugment (Verschiebung, Cutout) arbeitet ohne Farbveränderung. Die Batches sind
klassenausgeglichen. Standard: Batch 64, Adam 2e-4, 100 000 Schritte, 26,4 Mio. Parameter.

**LoRA** (`src/spritegen/training/lora.py`): Basis ist SD 1.5 mit einem UNet in bf16. Adapter mit Rang 16 sitzen auf
den Aufmerksamkeitsschichten, das sind 3,19 Mio. trainierbare Parameter. Die Sprites werden per Nearest auf 512 px
vergrößert (8 px je Sprite-Pixel) und einmal in Latents umgerechnet, die auf der Platte zwischengespeichert werden.
Standard: Batch 8, Lernrate 1e-4, 4000 Schritte. Erzeugt wird mit DDIM (20 Schritte, CFG 7,5). Der Raster-Snap nimmt
den Median je 8×8-Block.

**Trainingsinfrastruktur** (`src/spritegen/training/runner.py`), gemeinsam für beide Modelle:

- **Pausieren:** jederzeit mit Strg+C, `runs pause` oder `--stop-after`.
- **Exaktes Fortsetzen:** Der Batch hängt nur von Seed und Schritt ab, dazu kommen der Zufallszustand und atomare
  Checkpoints. Ein fortgesetzter Lauf ist nachweislich bitgleich mit einem ununterbrochenen.
- **Absicherung:** Eine Sperre verhindert doppelte Prozesse, nicht endliche Verluste brechen den Lauf ab
  (Divergenzerkennung), die Logs werden beim Fortsetzen bereinigt.
- **Aufwandsmessung:** GPU-Stunden, VRAM-Peak und Parameter. Beispielbögen, Snapshots und Checkpoints zählen nicht mit.

---

## Auswertung und Metriken

Gemessen wird auf den palettengesnappten Sprites (so landen sie im Spiel), je Klasse und gepoolt, bei Waben nur
innerhalb der Wabe:

| Metrik | Umsetzung |
|---|---|
| **KID** (primär) | erwartungstreuer MMD²-Schätzer, Polynomkernel, Inception-V3-Features (torch-fidelity-Gewichte), Sprites identisch 4× pixelgenau vergrößert, Mittel über 100 Teilstichproben à 250. Referenz ist das volle Trainingsset, die Wiese mit ihren formerhaltenden Varianten |
| **Rauschboden** | KID echter Validierungssprites gegen die Referenz, die Untergrenze für ein perfektes Modell |
| **Paletten-Treue** | mittlerer CIELAB-Abstand (CIE76) jedes Pixels zur Klassenpalette, roh (LoRA bei 512 px) und nach dem Raster-Snap |
| **Duplikatrate** | Anteil exakter Duplikate unter den erzeugten Sprites (Kollaps-Indikator) |
| **Kopienrate** | Anteil erzeugter Sprites, die einem Trainingssprite exakt entsprechen, auch gespiegelt |
| **Naht-Score** | Farbabstand an den gemeinsamen Kanten zufälliger Nachbarn im Wabengitter, relativ zu echten Sprites (1 = wie echt) |
| **Aufwand** | GPU-Stunden, VRAM-Peak, trainierte Parameter, Latenz je Sprite (ohne Aufwärmen) |

Gepoolte Werte gewichten jede Klasse gleich, wie die zufällige Ziehung im Spiel.

---

## Ergebnisse der Pilotläufe

Je ein Lauf pro Modell mit ungetunten Standardwerten und willkürlichen Schrittzahlen, 500 Sprites je Klasse. **Das ist
noch keine Aussage zu H1.**

### Waben (maßgeblich)

| | cDCGAN `gan-hex-001` | LoRA `lora-hex-001` |
|---|---|---|
| KID ×1000 gepoolt | **7,2** | 53,3 |
| KID Wiese / Wald / Feld | 8,9 / 34,1 / 8,5 | 138,4 / 80,9 / 82,6 |
| Farbabstand zur Palette, roh | 2,2 | 12,4 |
| Farbabstand nach Raster-Snap | 2,2 | 11,9 |
| Naht-Score gepoolt | 1,02 | 1,13 |
| Duplikat- und Kopienrate | 0 % | 0 % |
| GPU-Stunden | 1,04 | 0,49 |
| VRAM-Peak | 3,4 GB | 11,1 GB |
| Trainierte Parameter | 26,4 Mio. | 3,19 Mio. |
| Erzeugung je Sprite | 0,2 ms | 908 ms |

Rauschboden der Waben (×1000): gepoolt etwa 0, Wiese 0,6, Wald 0,1, Feld 0,0. Quelle ist `outputs/results/results.csv`.
Der Word-Nachtrag vom 28.10. nennt für das GAN gepoolt 7,0, die Messdatei sagt 7,2.

### Quadrate (älterer Pilot, nicht vergleichbar)

`gan-001` gegen `lora-001`: KID ×1000 gepoolt 11,6 gegen 38,1, Farbabstand roh 1,9 gegen 7,5, Rauschboden etwa 0
(`outputs/results/results_quadrat_pilot.csv`).

### Erster Test im Spiel (04.11.2026)

Erster erfolgreicher Durchlauf von Ende zu Ende: Das Spiel DorfGen hat Karten live von den Wabenmodellen geholt und
auf dem Spielfeld gelegt. Nacheinander liefen die beiden Server, nie gleichzeitig:

- `card-server --run lora-hex-001` auf Port 8000, Panel auf „LoRA-Diffusion“
- `card-server --run gan-hex-001 --port 8001` auf Port 8001, Panel auf „GAN-Baseline“

Alle drei Kartenarten (Wiese, Wald, Feld) kamen an und wurden als Waben gelegt.

Eindruck von Morris: Das GAN sieht im Spiel deutlich besser aus als das LoRA. Es gibt aber noch ordentlich
Verbesserungsbedarf:

1. **Keine Schnitte mitten im Bild.** Innerhalb einer Karte sind die Kanten der vier 32×32-Teile zu sehen, aus denen
   der Composer jedes Sprite zusammensetzt. Beide Modelle haben diese 2×2-Struktur aus den Trainingsdaten mitgelernt.
2. **Neue Karten sollen im Idealfall aufeinander eingehen.** Heute entsteht jede Karte unabhängig von ihren Nachbarn,
   an den Kanten zwischen gelegten Karten passen die Inhalte nicht zusammen.

Beim ersten Versuch, den GAN-Server zu starten, lief der LoRA-Server noch. PyTorch konnte dann seine CUDA-Bibliotheken
nicht laden (`WinError 1455`, die Auslagerungsdatei ist zu klein): Der LoRA-Server belegte allein etwa 8,7 GB
zugesagten Speicher, frei waren nur noch 1,3 GB von 44 GB. Nach dem Beenden des LoRA-Servers startete der GAN-Server
problemlos. Das bestätigt die Regel, dass immer nur ein Server läuft.

### Beobachtungen

- Das GAN trifft Stil, Palette und Wabenform sehr gut.
- Das LoRA erzeugt auf der Wiese fast nur Blumenwiesen, obwohl die Daten überwiegend schlichtes Gras enthalten.
- Auf Waben „blutet“ beim LoRA das Magenta der Ecken ins Sprite: rote Flecken, verfälschte Farben, schlechterer
  Palettenabstand als auf Quadraten.
- Beide Modelle lernen die 2×2-Struktur des Composers mit. Das ist im Design als Limitation vermerkt, denn die Daten
  sind synthetisch.

---

## Erkenntnisse und behobene Probleme

| Problem | Lösung |
|---|---|
| Composer-Wiesen als Flickenteppich unterschiedlicher Grüntöne | Farbnähe-Regel (Mittelfarbabstand ≤ 20) |
| Teile mit unsichtbaren transparenten Pixeln | Prüfung: jedes Sprite muss voll deckend sein |
| Haus mit nur 17 Bauweisen | Klasse gestrichen |
| LoRA-Training nach Beispielbögen 5 bis 10× langsamer | Windows lagert bei voller GPU in den Hauptspeicher aus; jetzt wird der GPU-Cache vor und nach dem Erzeugen geleert |
| Beispielbögen und Checkpoints zählten als Trainingszeit | werden jetzt aus GPU-Stunden und VRAM-Peak herausgerechnet |
| Gepoolter KID verzerrt (Wiesen-Referenz durch Varianten 4- bis 8-mal so groß) | gepoolte Werte mit gleichem Gewicht je Klasse |
| Latenz enthielt das GPU-Aufwärmen | ungemessener Aufwärmschritt vor dem Erzeugen |
| Naht-Score an Bildrändern sinnlos für Waben | Paare beiderseits der Kanten im Wabengitter, Besitz über das ganze Gitter bestimmt |
| `compare` ist in PowerShell ein Alias | Befehl heißt `compare-runs` |
| Fehlende Kurzbefehle nach neuen Einträgen in `pyproject.toml` | `pip install -e . --no-deps` (steht im README) |
| GPU teilt sich mit Spielen (z. B. Enshrouded) | vor Läufen kein Spiel starten, sonst sind GPU-Zeiten unbrauchbar |
| Unity-Filter mischte Magenta in die Kartenränder | Karten bekommen außerhalb der Wabe die Farbe des nächsten Innenpixels und werden pixelgenau auf 512 px vergrößert |
| GAN-Server startete nicht (`WinError 1455`, Auslagerungsdatei zu klein), weil der LoRA-Server noch lief | zuerst den laufenden Server beenden; es läuft immer nur ein Server |

---

## Offene Punkte

**Neuer Datensatz (Stand 09.12.2026, Einzelheiten in train_data_gen)**

- Erledigt am 09.12.: voller Lauf, Farbangleichung, Kuratieren (940 Bilder, auch Wald-Viertel ohne Baum über
  `dunkel_min`), Import nach `data/sdxl2_hex`. Haus hat 930 Rohbilder, genug für 800 Sprites.
- Offen: `gan-sdxl-002` und `lora-sdxl-002` auswerten und mit `*-sdxl-001` vergleichen. Danach prüfen, ob der
  4-px-Streifen fürs Nachbar-Inpainting beim neuen LoRA weiter passt.
- Offen: Die Skripte fürs Kuratieren liegen nur unter `F:/ML/train_data_gen/preview/20261209_kuratieren_auto/skripte/`.
- Das Notebook nutzt für die Daten noch den Composer statt `import-images`.
- **Methodik mit dem Betreuer klären:** Die Referenz stammt jetzt selbst von einem Diffusionsmodell. Ein Diffusions-LoRA
  lernt also Daten aus einem Diffusionsmodell, das kann den Vergleich zugunsten des LoRA verzerren. Mindestens in die
  Limitationen, das Forschungsdesign braucht einen Nachtrag.
- **Zwei Datenquellen im Vergleich:** KID-Werte verschiedener Datensätze sind nicht direkt vergleichbar, jeder Lauf
  wird gegen seine eigenen Trainingsdaten gemessen. Je Datensatz einen Rauschboden bestimmen (`evaluate --floor
  --reference …`) und den Abstand dazu vergleichen, nur über die gemeinsamen Klassen Wiese, Wald, Feld (der Composer
  hat kein Haus).
- Erledigt: Lizenzen von Juggernaut XL, SomeTile und SDXL (08.12., Nachtrag im Forschungsdesign, siehe train_data_gen).

**Aus dem ersten Spieltest (04.11.2026)**

- Schnitte mitten im Bild vermeiden: Die Kanten der 2×2-Teile des Composers sind in den Karten zu sehen. Mit den
  importierten SDXL-Bildern gibt es diese Schnitte nicht mehr (12.11.). Ansatzpunkte
  sind Composer und Trainingsdaten, zum Beispiel Teile, die über die Zellgrenzen hinweg zusammenpassen, oder weniger
  sichtbare Teilgrenzen.
- Erledigt (07./08.12.): Karten gehen auf ihre Nachbarn ein, nur beim LoRA und per Schalter im Spiel (Inpainting,
  siehe Entscheidungen). Offen: mit dem neuen LoRA prüfen, ob der 4-px-Streifen weiter passt, und im Forschungsdesign
  nachtragen (bisher nur Ausblick, Nachtrag vom 30.10.).

**LoRA verbessern**

- Magenta-Ausbluten auf Waben untersuchen: andere Hintergrundfarbe, mehr Schritte, Lernrate.
- Feste Erzeugungswerte (CFG, Schritte, Negativprompt) auf dem Validierungsset bestimmen.
- Pixelraster-Treue als Metrik ergänzen.

**Experimente**

- Tuning mit 6 Konfigurationen je Modell, Auswahl per KID auf dem Validierungsset.
- 18 Läufe (2 Modelle × Datenstufen 25/50/100 % × Seeds 0/1/2), etwa 18 bis 24 GPU-Stunden. Das Notebook enthält
  schon eine Versuchsplan-Schleife, ein eigenständiger Experiment-Runner fehlt noch.
- Mit den Composer-Sprites als zweiter Datenquelle (08.12.) entscheiden: voller Versuchsplan auf beiden (36 Läufe)
  oder auf den Composer-Daten nur 100 % mit drei Seeds (6 Läufe).
- Datenstufen und Laufzahl nach dem Pilot anpassen (eventuell zwei statt drei Stufen).
- Optional FD mit DINOv2 (346 MB Download).

**Entscheidungen (Morris)**

- Unbrauchbar-Kriterium endgültig festlegen, Dorf dauerhaft raus.
- Wabensprites ansehen und als stimmig abhaken.

**Für die Arbeit**

- Lizenzen der Composer-Daten (08.12.): Alle Teile stehen unter CC BY-SA 3.0, reine GPL-Teile gibt es nicht (die
  GPL- und LGPL-Vermerke in den `Attribution.txt` sind zusätzliche Möglichkeiten). Namensnennung für den Anhang in
  [docs/anhang_lizenzen_lpc.md](docs/anhang_lizenzen_lpc.md). Mit dem Betreuer nur noch klären, ob ihm die Nennung
  im Anhang und CC BY-SA in den Bildunterschriften reichen.
- Nutzerstudie planen (Format, Stichprobe, Datenschutzerklärung).
- Forschungsdesign oben im Text angleichen (64×64, Komposition, drei Klassen, Waben).
- KID-Erklärung schreiben. Credits der Packs für den Anhang liegen in `docs/anhang_lizenzen_lpc.md`.
- Erledigt: Latenz einer LoRA-Karte im Live-Server, 1,1 s ohne und 1,2 s mit Nachbarn (07.12., RTX 5070 Ti).

---

## Wo liegt was

| Was | Ort |
|---|---|
| Code, Konfiguration, Tests | dieses Repo (`src/spritegen/`, `configs/`, `tests/`), GitHub `MoFrei98/SpriteGenLM` |
| Anleitung zu allen Befehlen | [README.md](README.md) |
| Ablauf zum Durchklicken | [notebooks/workflow.ipynb](notebooks/workflow.ipynb) |
| Daten | `data/` (nicht im Repo): `raw/`, `processed/`, `composed/`, `hex/` (LPC), `sdxl/`, `sdxl_hex/` (erste SDXL-Bilder, Daten von `*-sdxl-001`), `sdxl2/`, `sdxl2_hex/` (neuer Datensatz ab 08.12.); Quellbilder unter `F:\ML\train_data_gen\dataset_raw`, angeglichen in `dataset_graded`, die alten Rohbilder in `_archiv\` |
| Läufe, Caches | `F:\ML\runs\`, `F:\ML\hf-cache\` (SD 1.5), `F:\ML\torch-cache\` (Inception), `F:\ML\latent-cache\` |
| Messwerte, Bögen, Diagramme | `outputs/results/`, `outputs/compare/`, `outputs/figures/` (nicht im Repo) |
| Forschungsdesign | `C:\Users\morri\OneDrive\Documents\Uni\!BACHELOR!\DorfGen\Forschungsdesign Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites.docx`, Nachträge vom 16.10., 28.10., 30.10. und 04.11. |
| Abhakbare Checkliste | https://claude.ai/artifact/CS4BXV4kUx3xfobr7byKk6 |
| Spiel DorfGen | Desktop: `F:\Unity\Projects\DorfGen`, Karten unter `Assets/StreamingAssets/Cards/lora/<art>/` und `Cards/gan/<art>/`. `cards_dir` in `configs/game.yaml` zeigt seit dem 19.11. auf den Desktop, auf dem Laptop `DORFGEN_CARDS_DIR` setzen |
