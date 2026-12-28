# Projektverlauf SpriteGen

Stand: 28.12.2026 (266 Tests grün)

Python-Teil der Bachelorarbeit **„Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites: LoRA-Finetuning im
Vergleich zu einer GAN-Baseline“** (IU). Verglichen werden zwei Ansätze, die Sprites für das Dorfromantik-artige Spiel
**DorfGen** (Unity, eigenes Repo) erzeugen:

- **LoRA auf Stable Diffusion 1.5**: vortrainiertes Diffusionsmodell, nur kleine Adapter werden trainiert
- **cDCGAN**: von Grund auf trainiertes konditionales GAN mit DiffAugment, Spectral Norm und Projection-Discriminator

Hypothesen laut Forschungsdesign: H1 LoRA erreicht einen niedrigeren KID als das GAN, H2 der Abstand wächst bei
weniger Daten, H3 das GAN streut stärker über die Seeds. Maßgeblich ist das Forschungsdesign (Word-Dokument, siehe
[Wo liegt was](#wo-liegt-was)); bei Widerspruch gelten dessen Nachträge.

**Ergebnis (20./21.12.2026):** Keine der drei Hypothesen ist gestützt. Das cDCGAN erreicht in allen neun Seed-Paaren den
niedrigeren KID, auch gegen ein doppelt so lang trainiertes LoRA. Es wiederholt dabei aber wenige Motive. Einzelheiten
unter [Ergebnisse des Versuchsplans](#ergebnisse-des-versuchsplans).

---

## Inhalt

1. [Stand auf einen Blick](#stand-auf-einen-blick)
2. [Vorgehen chronologisch](#vorgehen-chronologisch)
3. [Entscheidungen](#entscheidungen)
4. [Pipeline](#pipeline)
5. [Modelle und Training](#modelle-und-training)
6. [Auswertung und Metriken](#auswertung-und-metriken)
7. [Ergebnisse des Versuchsplans](#ergebnisse-des-versuchsplans)
8. [Ergebnisse der Pilotläufe](#ergebnisse-der-pilotläufe)
9. [Erkenntnisse und behobene Probleme](#erkenntnisse-und-behobene-probleme)
10. [Offene Punkte](#offene-punkte)
11. [Wo liegt was](#wo-liegt-was)

---

## Stand auf einen Blick

| Bereich | Stand |
|---|---|
| Daten | bisher: 3 Klassen aus LPC-Teilen (Composer). Ab 12.11.: eigene SDXL-Bilder, importiert mit `import-images` (Wiese, Wald, Feld, Haus je 600 Train + 200 Val, 48 Farben je Klasse, als Wabe in `data/sdxl_hex`), darauf `*-sdxl-001`. Seit 09.12. der neue Datensatz in `data/sdxl2_hex`: alle vier Klassen neu erzeugt mit Farbanker und neuen Wald- und Feld-Prompts, farblich angeglichen, 940 von 4000 Rohbildern aussortiert, je Klasse 600 Train + 200 Val, eine Palette für alle Klassen (64 Farben). Darauf trainierten `gan-sdxl-002` und `lora-sdxl-002`. Seit 12.12. `data/sdxl3_hex`: dieselben Bilder, aber Felder nur mit senkrechten Reihen und gedämpftem Gelb, darauf `gan-sdxl-003` und `lora-sdxl-003` |
| Modelle | cDCGAN und LoRA implementiert, pausier- und fortsetzbar trainierbar |
| Auswertung | KID mit Bootstrap-Intervall und Abstand zum Rauschboden, FD auf Inception-Merkmalen, Diversität, Paletten-Treue, Pixelraster-Treue (LoRA), Duplikat- und Kopienrate, Naht-Score, Unbrauchbar-Kennzeichen, Aufwand, Laufprotokoll. Seit 13.12. arbeitet `experiment` den Versuchsplan (18 Läufe) fortsetzbar ab |
| Versuchsplan | fertig: Tuning (12 Läufe, 17.12.), Hauptplan (18 Läufe, 17. bis 20.12.), Nachprüfung des LoRA mit 8000 Schritten (3 Läufe, 20./21.12.), Gegenprobe auf den Composer-Daten (6 Läufe, 22.12.), alle ausgewertet. cDCGAN beim KID überall vorn, auch auf echter Pixel-Art, keine Hypothese gestützt. Abbildungen und Tabellen in `outputs/figures/haupt/`. Persönliche Einschätzung (22.12.): gesamt kein klarer Sieger, je Klasse das cDCGAN bei Wiese und Haus vorn, das LoRA beim Wald |
| Pilotläufe | je ein Lauf pro Modell auf den SDXL-Waben mit vier Klassen (`gan-sdxl-001`, `lora-sdxl-001`, nicht ausgewertet), seit 09.12. auf dem neuen Datensatz `data/sdxl2_hex` (`gan-sdxl-002`, `lora-sdxl-002`, ausgewertet), seit 12.12. auf `data/sdxl3_hex` (`gan-sdxl-003`, `lora-sdxl-003`), davor auf LPC-Waben (`gan-hex-001`, `lora-hex-001`) und zwei ältere auf Quadraten |
| Spiel | Karten-Export und Live-Server für DorfGen, Kartenarten = Klassen, je Modell eigener Kartenordner und Server, live läuft immer nur ein Server. Erster Live-Test im Spiel am 04.11. erfolgreich. Seit 19.11. mit Kartenart Haus. Seit 07.12. nimmt der LoRA-Server auf Wunsch die Nachbarkarten mit (Inpainting, `POST /generate`), im Spiel seit 08.12. per Schalter „An Nachbarn anpassen“ |
| Notebook | `notebooks/workflow.ipynb` führt durch den ganzen Ablauf |
| Offen | `*-sdxl-003`-Läufe im Spiel testen, Schwächen angehen (LoRA: dunkle Sprenkel, Kontrast; GAN: verwaschene Häuser), Ergebnisse des Versuchsplans in den Text übernehmen, Methodik und Share-Alike mit dem Betreuer, LoRA-Probleme auf Waben, persönliche Einschätzung in den Text übernehmen |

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
| 09.12. | **Neuer Datensatz fertig** (in `train_data_gen`): voller Lauf 4 × 1000 Rohbilder, Farbangleichung, 940 Bilder nach Messwerten aussortiert (Streifen, braune Kästchen, Rohre, lange Stämme, Felder ohne Getreide, abgeschnittene Häuser; Liste mit Grund je Bild in `configs/import_exclude.txt`, Regeln im Projektverlauf von train_data_gen). Es bleiben Wiese 709, Wald 694, Feld 727, Haus 930 Rohbilder. `import-images` nach `data/sdxl2`, `hexify` nach `data/sdxl2_hex`: je Klasse 600 + 200, bei Wiese, Wald und Feld teils zwei Viertel eines Bildes. Geprüft: kein aussortiertes Bild im Datensatz. **Trainiert**, nacheinander: `gan-sdxl-002` 13:37 bis 14:38 (100 000 Schritte, 1,00 GPU-h, VRAM-Peak 3,47 GiB), `lora-sdxl-002` 14:41 bis 15:14 (4000 Schritte, 0,48 GPU-h, 11,09 GiB). Erster Blick auf die Stichproben: Klassen gut zu erkennen, das Gras hat in allen Klassen dieselbe Farbe. Beim GAN sehen sich mehrere Häuser fast gleich, beim LoRA füllen 6 von 32 Rohbildern das ganze Quadrat statt der Wabe (vor Zuschnitt und Palette). **Ausgewertet** 15:52 bis 16:25 (Ergebnisse unten unter „Neuer SDXL-Datensatz“): GAN gepoolt KID 7,3, LoRA 26,6, Rauschboden etwa 0 |
| 11./12.12. | **Erster Test der `-002`-Läufe im Spiel** (vorher liefen dort versehentlich die `-001`-Läufe, der Schnellstart der README nannte sie noch; korrigiert): Untergrund, Stil und Wald passen, Morris ist zufrieden. Nur die Felder fallen heraus. Gemessen auf den Feld-Trainingssprites: Sättigung (CIELAB-Chroma) 47,6 gegen 30,7 bis 35,9 der anderen Klassen, Reihen in jeder Karte anders (55 % senkrecht, 21 % waagerecht, Büschel im Gitter, 20 % ohne klares Muster), dazu Felder nebeneinander ohne Fortsetzung. **Import erweitert** (`adjust` in `configs/import.yaml`): nur senkrechte Reihen, sehr saubere waagerechte um 90° gedreht, Sättigung über 30 auf 40 % des Überschusses gestaucht. Neuer Datensatz `data/sdxl3_hex`: Feld-Chroma 36,9, 559 von 600 Feld-Sprites mit senkrechten Reihen, 800 Feld-Sprites aus 449 Quellbildern (vorher etwa 700), 113 davon gedreht. Wiese, Wald und Haus unverändert. **Trainiert und ausgewertet** am 12.12.: `gan-sdxl-003` 14:22 bis 15:30 (1,10 GPU-h), `lora-sdxl-003` bis 16:07 (0,50 GPU-h), Auswertung bis 16:38. Erzeugte Felder jetzt einheitlich (Ergebnisse unter „Felder vereinheitlicht“). Kartenserver und Auswertung finden die Daten jetzt auch, wenn sie aus einem anderen Ordner gestartet werden (`project_path`) |
| 13.12. | **Messinfrastruktur fürs Forschungsdesign nachgerüstet** (Einzelheiten unter „Auswertung und Metriken“): KID-Bootstrap-Intervall, Abstand zum Rauschboden je Datensatz (Spalte `data` in `results.csv`, alte Zeilen nachgetragen), Diversität im Merkmalsraum, Pixelraster-Treue beim Erzeugen (LoRA), Unbrauchbar-Kennzeichen, mehrere Snapshots in einem Durchgang (`generate --step …`, `evaluate --all`), Laufprotokoll je Sitzung (Code-Stand, Versionen, GPU, Datenprüfsumme, laufende Spiele), Seed-Tabelle in `plot-results` (nur ein Datensatz je Zeichnung). **Versuchsplan-Runner** `experiment` mit `configs/experiment.yaml`. Rauschboden `sdxl3_hex` und beide `-003`-Läufe neu ausgewertet: GAN gepoolt 7,0 (Intervall 6,5 bis 8,1), LoRA 17,7 (17,2 bis 18,7), Diversität 0,88 und 0,92. Beim Bootstrap fiel auf: Mit fester Zahl Bilder je Klasse muss jeder Klassenblock nach Klassenanteil gewichtet werden, sonst rutscht das gepoolte Intervall weit unter die Schätzung (per Simulation geprüft und behoben) |
| 15.12. | **Erzeugungswerte des LoRA**: `experiment sampling` vergleicht für den Tuning-Gewinner Guidance 3, 5, 7,5 und 10 mit 20 und 30 Schritten auf dem Validierungsset, ohne neues Training, und gibt den fertigen `overrides`-Block aus. `evaluate` misst dafür beliebige Erzeugungsordner (`--folder`) unter eigenem Namen (`--label`). Vorher geprüft: Daten, Stufenlisten, Rauschboden mit FD, Snapshots, Platz und GPU sind bereit fürs Tuning |
| 17.12. | **Pipeline gestartet**: `experiment pipeline` verbindet Tuning, Gewinner, Erzeugungswerte, Eintragen unter `overrides` in `configs/experiment.yaml` und Hauptplan und hält an, statt zu raten (kein brauchbarer Gewinner, abweichende `overrides`, schon begonnene Hauptläufe). Solange der Plan arbeitet, verhindert er das Einschlafen im Leerlauf (Windows). Das Tuning startete um 03:52 mit `gan-tuning-g1-l100-s0`, wurde bei Schritt 4020 pausiert und von der Pipeline exakt fortgesetzt. Tuning fertig um 14:32, Erzeugungswerte des LoRA bis 16:27. Dann trug die Pipeline die Gewinner ein (G3, L3, Guidance 5, 30 Schritte) und startete den Hauptplan |
| 17. bis 20.12. | **Hauptplan**, 18 Läufe. Unterbrochen: am 17.12. um 18:37 pausiert (weiter am 18.12. um 01:58), am 18.12. von 18:22 bis 18:40 pausiert, beide Male mit Strg+C beim Erzeugen, der angefangene Teil begann neu. Am 19.12. um 03:40 brach `lora-haupt-l025-s2` bei Schritt 120 ab: Die Claude-App hatte sich im Leerlauf aktualisiert und dabei ihre Terminals geschlossen. Neu gestartet am 20.12. um 02:13 in einem eigenen PowerShell-Fenster, mit Herunterfahren bei vollständigem Plan. Plan vollständig am 20.12. um 04:22, der Rechner fuhr herunter |
| 20.12. | **Hauptplan ausgewertet**, Abbildungen und Tabellen für die Arbeit (`outputs/figures/haupt/`). Dabei aufgefallen: Das cDCGAN wiederholt wenige, fast pixelgleiche Motive, die Duplikatrate zählt nur exakte Kopien. **Nachprüfung** des LoRA mit 8000 Schritten (`configs/nachpruefung.yaml`) gestartet um 13:20, außerhalb der Claude-App |
| 21.12. | Nachprüfung fertig um 03:18 (pausiert vom 20.12. 18:08 bis 23:44) und ausgewertet. Bewertungsbogen `outputs/bewertung/final` erstellt (280 Kacheln). Gegenprobe auf den Composer-Daten (`configs/gegenprobe.yaml`) als geplante Aufgabe für den 22.12. um 04:00 eingerichtet, danach Projektverlauf nachtragen und herunterfahren. Zwei irreführende Meldungen korrigiert |
| 22.12. | **Gegenprobe auf den Composer-Daten** (`configs/gegenprobe.yaml`, 6 Läufe, geplante Aufgabe, außerhalb der Claude-App): Start 22.12. 04:00, neu gestartet 22.12. 12:12, letzte Meldung 22.12. 17:44. GAN 7,3 ± 0,3, LoRA 31,8 ± 4,7 (KID ×1000), GAN in 3 von 3 Paaren vorn. Automatisch nachgetragen nach dem Lauf, Deutung siehe Ergebnisse |
| 22.12. | Gegenprobe brach um 05:04 beim Rauschboden ab (Klassen, siehe Erkenntnisse), Ursache behoben (`349fb94`), um 12:12 über die geplante Aufgabe neu gestartet, ab 12:30 ohne Herunterfahren am Ende (Wunsch von Morris). **Paarvergleich** gebaut (`rating-sheet pairs`, 60 Paare in `outputs/bewertung/final/paare.html`) und im Forschungsdesign nachgetragen. Während des Trainings von `lora-gegenprobe-l100-s0` liefen die Tests etwa 1,5 min auf der GPU, dessen Training dauerte 34,2 statt 33,9 und 33,8 min wie bei Seed 1 und 2, also nur etwa 1 % länger. Paarvergleich um 12:36 ausgefüllt, vor dem Notenbogen (andere Reihenfolge als festgelegt), Notenbogen um 13:40, beides ausgewertet (siehe Ergebnisse, „Persönliche Einschätzung“) |
| 27.12. | Zusammenfassung für die Arbeit in `docs/zusammenfassung_fuer_die_arbeit.md`. Nachprüfung, Beinahe-Duplikate und Gegenprobe im Forschungsdesign nachgetragen (neue Fassung `Forschungsdesign (mit Nachtrag 2026-12-27).docx`, nachverfolgt). Dabei korrigiert: Nach der Regel des Forschungsdesigns ist der Abstand der Modelle auf beiden Datenquellen ähnlich, auf den Composer-Daten nicht größer. Ebenfalls korrigiert (Hinweis von Morris): Von der Schwelle der Beinahe-Duplikate hängt die Rangfolge der Modelle nicht ab, ihr Abstand aber schon |
| 28.12. | Repo öffentlich (GitHub `MoFrei98/SpriteGen`) und aufgeräumt: digitaler Anhang (Messwerte, Laufprotokolle, Abbildungen, Einschätzung, Motivzahlen) unter `anhang/`, README als kurze Übersicht, Befehle mit allen Einzelheiten in `docs/befehle.md`, Handbuch der Hochschule nicht mehr im Repo |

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
| 11.12. | **Felder vereinheitlichen: nur senkrechte Reihen, Gelb gedämpft** (Entscheidung von Morris, Weg A + B) | Im Spiel fielen die Felder als einzige Klasse heraus: zu gesättigt und mit Reihen in jede Richtung, Büscheln und Gittern. Wald und Wiese sind Texturen ohne Richtung und fügen sich deshalb nahtlos. Gelöst beim Import, ohne neue Bilder. Verworfen: Feldrain über neue SDXL-Bilder (zu teuer), Nachbearbeitung im Kartenserver (Spiel und Messwerte würden auseinanderlaufen) | `data/sdxl2_hex` als Trainingsdaten |
| 13.12. | **Persönliche Einschätzung statt Nutzerstudie** (Entscheidung von Morris) | Eine Befragung mit Teilnehmenden (Format, Tool, Datenschutz) ist für die Arbeit zu umfangreich. Morris bewertet die Kacheln selbst, blind (Herkunft nur im Schlüssel) nach drei Kriterien mit 1 bis 5 (`rating-sheet`), als Tendenz neben den Messwerten. Limitation: eine Person, die das System selbst gebaut hat. Im Forschungsdesign als Nachtrag vom 13.12. (nachverfolgte Änderung) | Nutzerstudie aus dem Forschungsdesign |
| 13.12. | **FD auf Inception-Merkmalen statt mit DINOv2** (Entscheidung von Morris) | kein weiteres Modell nötig. Weil die FD stark von der Bildzahl abhängt (LoRA-Haus 67 bei 200, 57 bei 500 Bildern), wird sie immer bei 200 Sprites je Klasse gemessen; eine Hochrechnung auf unendlich viele Bilder war bei 2048 Merkmalen nicht stabil. Nachteil: gleicher Merkmalsraum wie der KID, also keine unabhängige Sicht, der Einwand von Stein et al. (2023) gegen Inception trifft beide. Im Pilot ordnen KID und FD die Modelle nicht gleich (FD: LoRA vorn bei Wald und Haus). Nachtrag im Forschungsdesign | „FD mit DINOv2-Features“ (sekundäre Metrik) |
| 13.12. | **Tuning-Raster** (Vorschlag angenommen von Morris): cDCGAN Lernraten (2e-4/2e-4, 1e-4/1e-4, TTUR 1e-4/4e-4) × DiffAugment-Anteil (1,0, 0,5); LoRA Lernrate (5e-5, 1e-4, 2e-4) × Rang 16/32 (Alpha = Rang) | Lernraten entscheiden beim GAN über Stabilität und Kollaps, beim LoRA, ob es den Stil sauber annimmt oder übersteuert; Rang begrenzt, wie viel das LoRA lernen kann. Schritte, Batch und Erzeugungswerte bleiben fest, Farb-Augmentierungen bleiben weg (Palette) | – |
| 13.12. | **Verlaufspunkte für alle drei Seeds** (Entscheidung von Morris) | Stabilität über das Training auch über Seeds vergleichbar (H3), kostet etwa 4 h mehr | Verlaufspunkte nur für Seed 0 |
| 17.12. | **Tuning-Gewinner** G3 (TTUR, Generator 1e-4, Diskriminator 4e-4) und L3 (Lernrate 2e-4, Rang 16), das LoRA erzeugt mit Guidance 5 und 30 Schritten. Von der Pipeline nach der vorab festgelegten Regel eingetragen (niedrigster KID auf dem Validierungsset unter den brauchbaren Läufen), Commit `520330c` | G2 und L1 lagen nur knapp dahinter (7,5 gegen 7,4 und 19,5 gegen 19,3, je ein Lauf). Guidance 5 war bei 20 und 30 Schritten am besten, 30 Schritte etwas besser (16,1 gegen 16,7) bei 1,23 statt 0,84 s je Sprite | bisherige Standardwerte (G1, L1, Guidance und Schritte aus `configs/lora.yaml`) |
| 20.12. | **Nachprüfung: LoRA mit 8000 Schritten** (Vorschlag angenommen von Morris), 100 % der Daten, Seeds 0 bis 2, sonst wie der Hauptplan. Vorab festgelegt: Es zählt der Endstand bei 8000, nicht der beste Zwischenstand. In der Arbeit als nachträglich kennzeichnen | Der LoRA-Verlauf fiel bei 4000 Schritten noch deutlich, ohne Prüfung bliebe offen, ob das LoRA nur zu kurz trainiert war | – |
| 20.12. | **cDCGAN gilt nicht als unbrauchbar** (Einschätzung von Morris nach der Sichtprüfung: einzelne Sprites gut) | Die Wiederholung von 11 bis 20 Motiven je Klasse wird als Einschränkung berichtet (partieller Mode Collapse). Kein Motiv dominiert (höchstens 39 von 500), das GAN hat den besseren KID; das Kriterium soll ein unbrauchbares GAN aus dem Vergleich nehmen, das trifft hier nicht zu | – |
| 22.12. | **Paarvergleich zusätzlich zu den Noten** (Vorschlag angenommen von Morris, festgelegt vor dem Bewerten): je ein GAN- und ein LoRA-Sprite derselben Klasse nebeneinander, Seite zufällig, erzwungene Wahl „Welche Kachel sieht besser aus?“. 60 Paare (15 je Klasse, je Lauf 20 Kacheln) aus den sechs Hauptläufen mit 100 % der Daten, ohne die Kacheln des Notenbogens (`rating-sheet pairs`). Ausgewertet wird der Anteil gewonnener Paare je Modell mit 95-%-Intervall (Wilson) und zweiseitigem Binomialtest gegen 50 %, gesamt und je Klasse, dazu der Anteil linker Wahlen als Prüfung auf eine Seitenvorliebe. Reihenfolge: erst der Notenbogen, dann die Paare. Im Forschungsdesign als Nachtrag vom 22.12. in der neuen Fassung `Forschungsdesign (mit Nachtrag 2026-12-22).docx` (nachverfolgt) | Der direkte Vergleich passt zu H1 und unterscheidet feiner als Noten, bei denen beide Kacheln leicht dieselbe Note bekommen. Nebeneinander sind die Modelle leichter zu erkennen (Stil, wiederholte GAN-Motive), deshalb die Reihenfolge und die Einschränkung wie beim Notenbogen | nur Noten von 1 bis 5 |

Noch nicht entschieden: Dorf dauerhaft raus, Share-Alike mit dem Betreuer. Das Unbrauchbar-Kriterium (Duplikatrate
über 20 % oder Kollaps in der Sichtprüfung) wurde am 20.12. angewandt, kein Lauf ist betroffen.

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

Läufe verwalten: `runs list | status | plot | pause | resume`. Einzelheiten stehen in der [Befehlsreferenz](docs/befehle.md).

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
| **KID-Intervall** | 95-%-Perzentil-Bootstrap (1000 Ziehungen beider Mengen mit Zurücklegen, Paare aus zweimal demselben Bild zählen nicht). Gepoolt je Klasse geschichtet gezogen und jeder Klassenblock mit dem Produkt der Klassenanteile gewichtet. Beschreibt die Unsicherheit durch die endliche Bildzahl eines Laufs, nicht die Streuung zwischen Läufen. In der Simulation (gleiche Verteilung) deckt es 0 in 60 von 60 Fällen ab, ist also eher vorsichtig breit |
| **Rauschboden** | KID echter Validierungssprites gegen die Referenz, die Untergrenze für ein perfektes Modell. Je Datensatz eine Datei, `kid_over_floor` ist der Abstand eines Laufs dazu (vergleichbar über Datensätze hinweg) |
| **FD** (sekundär) | Fréchet-Abstand auf denselben Inception-Merkmalen (wie FID), exakt über die Singulärwerte von BᵀA statt Matrixwurzel. Immer bei 200 Sprites je Klasse (gepoolt 800, je Klasse anteilig gezogen, Mittel aus 5 Ziehungen), weil die FD stark von der Bildzahl abhängt. Auch im Rauschboden, `fd_over_floor` ist der Abstand dazu |
| **Diversität** | mittlerer euklidischer Abstand zweier Sprites einer Klasse im Inception-Merkmalsraum, geteilt durch denselben Wert echter Sprites (1 = so vielfältig wie echt). Unter 0,5 mahnt die Auswertung eine Sichtprüfung auf Kollaps an |
| **Paletten-Treue** | mittlerer CIELAB-Abstand (CIE76) jedes Pixels zur Klassenpalette, roh (LoRA bei 512 px) und nach dem Raster-Snap |
| **Pixelraster-Treue** | nur LoRA, auf der 512-px-Rohausgabe innerhalb der Wabe: 1 − Streuung innerhalb der 8×8-Blöcke / Gesamtstreuung, über die Farbkanäle summiert. Echte vergrößerte Pixel-Art hat 1, ein um 4 px verschobenes Raster etwa 0,25, Rauschen nahe 0. Wird beim Erzeugen gemessen, ältere Läufe haben den Wert nicht |
| **Duplikatrate** | Anteil exakter Duplikate unter den erzeugten Sprites (Kollaps-Indikator) |
| **Unbrauchbar** | 1 bei mehr als 20 % Duplikaten (Kriterium aus dem Forschungsdesign), gepoolt 1, wenn eine Klasse es ist. Sichtbarer Kollaps ohne exakte Duplikate bleibt Sichtprüfung |
| **Kopienrate** | Anteil erzeugter Sprites, die einem Trainingssprite exakt entsprechen, auch gespiegelt |
| **Naht-Score** | Farbabstand an den gemeinsamen Kanten zufälliger Nachbarn im Wabengitter, relativ zu echten Sprites (1 = wie echt) |
| **Aufwand** | GPU-Stunden, VRAM-Peak, trainierte Parameter, Latenz je Sprite (ohne Aufwärmen), Median der Zeit je Trainingsschritt, Anteil der Trainingszeit mit laufendem Spiel |

Gepoolte Werte gewichten jede Klasse gleich, wie die zufällige Ziehung im Spiel. Über die Seeds berichtet
`plot-results` Mittel, Standardabweichung und Spannweite (`seed_tabelle.csv`), Signifikanztests gibt es keine.

**Laufprotokoll** (`protokoll.json` je Lauf, seit 13.12.): je Sitzung Git-Commit und nicht eingecheckte Änderungen,
Paketversionen, GPU und Treiber, SHA-256 der Trainingsbilder der Datenstufe, Kommandozeile und laufende Spiele (jede
Minute geprüft, Programme unter `steamapps\common`, Epic, GOG, Xbox). Bisherige Läufe haben noch kein Protokoll.

---

## Ergebnisse des Versuchsplans

Endstände mit 500 Sprites je Klasse, gemessen gegen den vollen Trainingsdatensatz, gepoolt, Mittel ± Standardabweichung
über drei Seeds. KID ×1000, niedriger ist besser. Abbildungen, Tabellen (öffnen sich in Excel) und Bildunterschriften
liegen in `outputs/figures/haupt/`, erzeugt mit den Skripten `abbildungen.py`, `beinahe_duplikate.py` und
`motive_haus.py` im selben Ordner.

### Tuning (17.12.2026)

Je Variante ein Lauf (100 % der Daten, Seed 0), KID gegen das Validierungsset, 200 Sprites je Klasse:

| cDCGAN | KID | LoRA | KID |
|---|---|---|---|
| **G3** TTUR 1e-4/4e-4 | **7,4** | **L3** Lernrate 2e-4 | **19,3** |
| G2 1e-4/1e-4 | 7,5 | L1 1e-4 (bisher) | 19,5 |
| G1 2e-4/2e-4 (bisher) | 8,7 | L2 5e-5 | 21,0 |
| G6 TTUR, DiffAugment 0,5 | 37,9 | L6 2e-4, Rang 32 | 22,1 |
| G4 DiffAugment 0,5 | 109 | L5 5e-5, Rang 32 | 28,2 |
| G5 1e-4/1e-4, DiffAugment 0,5 | 136 | L4 Rang 32 | 28,8 |

DiffAugment mit Anteil 0,5 schadet dem GAN stark, Rang 32 hilft dem LoRA nicht. Erzeugungswerte für L3: Guidance 5 am
besten, mit 30 Schritten 16,1, mit 20 Schritten 16,7.

### Hauptplan (17. bis 20.12.2026, 18 Läufe)

| | 25 % | 50 % | 100 % |
|---|---|---|---|
| KID cDCGAN | 6,5 ± 3,0 | 6,1 ± 3,1 | 8,7 ± 1,3 |
| KID LoRA | 19,3 ± 8,5 | 25,3 ± 5,7 | 24,8 ± 8,0 |
| Abstand LoRA − GAN | 12,8 | 19,2 | 16,2 |
| FD cDCGAN | 29,1 ± 8,7 | 30,5 ± 9,5 | 36,3 ± 1,9 |
| FD LoRA | 38,3 ± 8,3 | 43,9 ± 4,5 | 44,4 ± 6,6 |

KID je Seed (0/1/2): GAN 25 % 9,1/3,2/7,2, 50 % 8,6/2,6/7,1, 100 % 9,9/7,4/8,8; LoRA 25 % 10,8/19,3/27,8,
50 % 18,9/29,8/27,2, 100 % 15,6/29,7/29,2. Abstand je Seed: 25 % 1,6/16,1/20,6, 50 % 10,3/27,2/20,1,
100 % 5,7/22,3/20,5. Der KID-Rauschboden liegt bei etwa 0, der FD-Rauschboden bei 11,6.

- **H1** (LoRA niedrigerer KID): nicht gestützt. Das GAN liegt in 9 von 9 Seed-Paaren vorn, die 95-%-Intervalle
  überlappen nie. Bei der FD liegt es in 8 von 9 vorn (Ausnahme 25 %, Seed 0).
- **H2** (Abstand wächst bei weniger Daten): nicht gestützt, 16,2, 19,2 und 12,8 bei 100, 50 und 25 %.
- **H3** (GAN streut stärker): nicht gestützt. Das LoRA streut absolut mehr. Relativ zum Mittel ist es gemischt: bei
  100 % streut das LoRA mehr (32 gegen 15 %), bei 50 % das GAN (51 gegen 23 %), bei 25 % beide gleich (44 und 46 %).
- **Trainingsverlauf** (Mittel der 9 Läufe, Zwischenstände mit 200 Sprites je Klasse): GAN 30,7, 14,0, 8,0, 7,1 bei
  10 000, 30 000, 60 000 und 100 000 Schritten, weitgehend gesättigt. LoRA 32,1, 30,4, 30,0, 23,1 bei 1000 bis 4000
  Schritten, fällt noch und springt stark.
- **Je Klasse** (100 %): GAN Wiese 8, Wald 15, Feld 12, Haus 57; LoRA 86, 46, 44, 64. Das Haus ist für beide am
  schwersten. Die Wiesen des LoRA sind oft verrauscht oder braun-weiß gestreift.
- **Weitere Werte** (100 %, GAN / LoRA): Diversität 0,86 / 0,93, Palettenabstand roh 2,3 / 5,7, Naht-Score 0,77 / 1,39,
  Pixelraster-Treue (nur LoRA) 0,93. Duplikat- und Kopienrate 0 % in allen Läufen, kein Lauf unbrauchbar.
- **Aufwand** (Median über 9 Läufe, GAN / LoRA): 1,01 / 0,47 GPU-Stunden, 36 / 425 ms je Trainingsschritt, VRAM-Peak
  3,37 / 10,96 GiB, 26,38 / 3,19 Mio. trainierte Parameter, 0,13 / 1229 ms Erzeugung je Sprite. Während keines Laufs
  lief ein Spiel. Reaper und ein Video bremsten zwei Läufe leicht (`gan-haupt-l025-s1`, `lora-haupt-l050-s1`, höchstens
  etwa 3 bis 5 %).

### Beinahe-Duplikate beim cDCGAN (nachträglich, 20.12.2026)

Die Duplikatrate zählt nur pixelgleiche Sprites. `beinahe_duplikate.py` zählt zusätzlich fast gleiche (mittlerer
CIELAB-Abstand je Pixel unter 10) und daraus die verschiedenen Motive unter 500 Sprites:

| 100 % der Daten, Mittel der Seeds | Wiese | Wald | Feld | Haus |
|---|---|---|---|---|
| cDCGAN | 11 | 11 | 13 | 20 |
| LoRA | 500 | 500 | 500 | 500 |
| echte Sprites | 445 | 497 | 473 | 500 |

Die genaue Zahl hängt von der Schwelle ab, auch der Abstand zum LoRA, die Rangfolge der Modelle aber nicht (Feld, Mittel der
Seeds: cDCGAN 13 gegen LoRA 500 bei Schwelle 10, 1 gegen 34 bei Schwelle 19, aus `Motivzahlen/motive_schwellen.csv`;
bis 27.12. stand hier irrtümlich, der Abstand hänge nicht von der Schwelle ab). Mit weniger Daten erzeugt das GAN etwas mehr
Motive (Haus bei 25 %: 83). Das häufigste Haus-Motiv kommt auf 39 von 500 (Seed 2). Kein Fehler beim Erzeugen, jedes
Sprite hat eigenes Startrauschen. KID, FD und Diversität zeigen die Wiederholung nicht. Die erste Fassung der Zählung
nahm je Klasse eine eigene Schwelle (beim Haus 19) und zählte so nur 7 Häuser; sie fasste sichtbar verschiedene Häuser
zusammen und ist verworfen. Bewertung siehe Entscheidungen (20.12.).

### Nachprüfung: LoRA mit 8000 Schritten (20./21.12.2026)

Drei neue Läufe (keine fortgesetzten) mit 8000 statt 4000 Schritten, 100 % der Daten, sonst wie der Hauptplan:

| KID ×1000 | Seed 0 | Seed 1 | Seed 2 | Mittel ± SD |
|---|---|---|---|---|
| LoRA, 4000 Schritte | 15,6 | 29,7 | 29,2 | 24,8 ± 8,0 |
| **LoRA, 8000 Schritte** | 21,9 | 15,5 | 18,8 | **18,7 ± 3,2** |
| cDCGAN | 9,9 | 7,4 | 8,8 | 8,7 ± 1,3 |

Zwischenstände (Mittel): 21,0, 21,6 und 19,4 bei 5000, 6000 und 7000 Schritten, ab 5000 also kaum noch Gewinn. FD
44,4 → 38,8 (GAN 36,3, bei Seed 1 liegt das LoRA mit 32,4 gegen 34,2 vorn). Je Klasse gewinnt vor allem die Wiese
(86 → 54), Feld 44 → 35, Wald 46 → 52, Haus 64 → 62. Der Abstand zum GAN schrumpft von 16,2 auf 10,0, das GAN bleibt
in allen drei Paaren vorn. Folgerung: Die 4000 Schritte haben das LoRA etwas benachteiligt, H1 bleibt nicht gestützt.

### Persönliche Einschätzung (22.12.2026)

Blinde Selbstbewertung durch Morris mit Kacheln aus den sechs Läufen mit 100 % der Daten (Seeds 0 bis 2).
Notenbogen: 280 Kacheln (je Lauf und Klasse 10, dazu je Klasse 10 echte aus dem Validierungsset), drei Kriterien von
1 (schlecht) bis 5 (sehr gut). Paarvergleich: 60 Paare cDCGAN gegen LoRA, 15 je Klasse, mit anderen Kacheln als im
Notenbogen. Ausgefüllt am 22.12., die Paare um 12:36, die Noten um 13:40, also in umgekehrter Reihenfolge als
festgelegt. Eine Note fehlt (Nr. 7, LoRA-Wiese, „erkennbar“). Rohdaten und Auswertung in `outputs/bewertung/final/`
(`bewertung_auswertung.csv`, `paarvergleich_auswertung.csv`), erzeugt mit `rating-sheet score`.

| Mittel ± SD | echt (n = 40) | cDCGAN (n = 120) | LoRA (n = 120) | GAN − LoRA | p je Kachel | p je Lauf |
|---|---|---|---|---|---|---|
| Saubere Pixel-Art | 4,50 ± 0,75 | 3,99 ± 1,10 | 4,03 ± 0,93 | −0,04 | 0,82 | 0,79 |
| Klasse erkennbar | 4,75 ± 0,63 | 4,30 ± 1,11 | 4,46 ± 1,00 | −0,16 | 0,14 | 0,46 |
| Würde ich im Spiel verwenden | 4,10 ± 1,10 | 3,94 ± 1,30 | 3,62 ± 1,26 | +0,33 | 0,02 | 0,15 |

p je Kachel: Mann-Whitney-U, zweiseitig. p je Lauf: Welch-t auf den Mittelwerten der Läufe (3 gegen 3). Beide Tests
sind nachträglich gewählt, festgelegt waren nur Mittelwert und Streuung (Noten) sowie Wilson-Intervall und
Binomialtest (Paare).

| Je Klasse | „im Spiel“ echt | cDCGAN | LoRA | p je Kachel | Paare: GAN gewinnt | p (Binomialtest) |
|---|---|---|---|---|---|---|
| Wiese | 4,6 | 4,07 | 3,07 | 0,001 | 13 von 15 | 0,007 |
| Wald | 3,2 | 2,83 | 4,10 | 0,003 | 4 von 15 | 0,12 |
| Feld | 4,6 | 4,77 | 4,33 | 0,45 | 7 von 15 | 1,00 |
| Haus | 4,0 | 4,10 | 2,97 | < 0,001 | 12 von 15 | 0,035 |
| alle | 4,10 | 3,94 | 3,62 | 0,02 | 36 von 60 (60 %, 95-%-Intervall 47 bis 71 %) | 0,16 |

- **Der Anker trägt:** Die echten Kacheln liegen bei allen drei Kriterien vorn, die Skala trennt also.
- **Gesamt kein klarer Sieger:** Bei Sauberkeit und Erkennbarkeit liegen die Modelle gleichauf. Beim Gesamturteil
  „im Spiel verwenden“ liegt das cDCGAN vorn (3,94 gegen 3,62, Note 4 oder 5 bei 72 gegen 57 % der Kacheln) und fast
  gleichauf mit den echten Kacheln. Im Paarvergleich gewinnt es 60 % der Paare, das Intervall schließt 50 % aber ein.
  Je Lauf ist auch der Notenabstand nicht gesichert: Die Seeds streuen so stark wie die Modelle auseinanderliegen
  (Mittel je Lauf GAN 4,03/4,12/3,68, LoRA 3,65/3,80/3,40). Der Test je Kachel überschätzt die Sicherheit, weil
  Kacheln aus demselben Lauf nicht unabhängig sind.
- **Die Klasse entscheidet:** Je Klasse kippt das Bild, und Noten und Paare zeigen in dieselbe Richtung, obwohl sie
  verschiedene Kacheln enthalten. Das cDCGAN ist bei Wiese und Haus klar besser (in den Paaren zusammen 25 von 30),
  das LoRA beim Wald (bei allen drei Kriterien), beim Feld sind beide gleichauf. In der Summe heben sich die Vorteile
  fast auf. Bei Wald und Haus liegen alle drei Läufe des besseren Modells über allen drei des anderen („im Spiel“,
  Wald LoRA 3,8 bis 4,3 gegen GAN 2,3 bis 3,5, Haus GAN 3,8 bis 4,3 gegen LoRA 2,2 bis 3,6), die Richtung hängt also
  nicht an einem Seed. Bei der Wiese überschneiden sich die Läufe (GAN 3,4 bis 4,8, LoRA 2,3 bis 3,9).
- **Wald:** die schwächste Klasse des cDCGAN (10 der 30 Waldkacheln mit Note 1 bei „im Spiel“, saubere Pixel-Art
  3,0). Die Wälder des LoRA werden sogar besser bewertet als die echten (4,10 gegen 3,2), die Trainingsdaten selbst
  sind beim Wald am schwächsten bewertet.
- **Haus:** Die Häuser des LoRA sind gut erkennbar (4,83), aber kaum spieltauglich (2,97). Die Häuser des cDCGAN
  liegen gleichauf mit den echten (4,10 gegen 4,0). Die „verwaschenen Häuser“ beim cDCGAN aus den Pilotläufen zeigen
  sich hier nicht.
- **Abgleich mit dem KID:** Der KID je Klasse sieht das cDCGAN überall vorn (Wiese 8 gegen 86, Wald 15 gegen 46, Feld
  12 gegen 44, Haus 57 gegen 64). Bei der Wiese stimmen Urteil und KID überein. Beim Wald widerspricht das Urteil:
  Die Wälder des LoRA liegen weiter von den Trainingsdaten entfernt, gefallen aber besser. Beim Haus ist es
  umgekehrt: KID fast gleich (FD sogar beim LoRA besser, 74 gegen 90), das Urteil klar für das cDCGAN. Der KID misst
  die Nähe zur Verteilung der Trainingsdaten, nicht die wahrgenommene Güte, und beides fällt je Klasse auseinander.
  An H1 ändert das nichts (H1 ist über den KID formuliert), es gehört aber in die Diskussion.
- **Die Kriterien hängen zusammen** (Spearman 0,59 bis 0,77), „im Spiel“ am stärksten mit „saubere Pixel-Art“
  (0,77). Es sind keine unabhängigen Messungen.
- **Keine Seitenvorliebe:** In genau 50 % der Paare wurde links gewählt.
- **Grenzen:** Es bewertet eine Person, die das System gebaut hat. Die Paare wurden vor den Noten ausgefüllt, die
  Noten sind dadurch weniger blind. Das erste Kriterium wurde erst unmittelbar vor dem Bewerten präzisiert. Je Modell
  gibt es nur drei Läufe. In der Arbeit als Tendenz berichten, nicht als Beleg.

### Gegenprobe auf den Composer-Daten (nachträglich, 22.12.2026)

Sechs neue Läufe auf den Composer-Waben (`data/hex`, echte LPC-Pixel-Art, nur Wiese, Wald und Feld), 100 % der
Daten, Seeds 0 bis 2, beide Modelle mit den Tuning-Gewinnern und Erzeugungswerten aus dem Hauptplan (auf den
SDXL-Daten getunt, hier nicht neu getunt). Konfiguration `configs/gegenprobe.yaml`, Messwerte in
`outputs/results/gegenprobe/results.csv`, gemessen gegen die Trainingsdaten wie im Hauptplan.
Stand: vollständig, `experiment` endete mit Code 0. Automatisch nachgetragen am 22.12.2026 um 17:44 von
`outputs/experiment/gegenprobe/projektverlauf_nachtragen.py`, Deutung von Hand ergänzt am 22.12.2026.

| KID ×1000 | Seed 0 | Seed 1 | Seed 2 | Mittel ± SD |
|---|---|---|---|---|
| cDCGAN | 7,7 | 7,1 | 7,2 | **7,3 ± 0,3** |
| LoRA | 36,3 | 32,3 | 26,9 | **31,8 ± 4,7** |
| FD cDCGAN | 26,0 | 26,9 | 26,7 | 26,5 ± 0,5 |
| FD LoRA | 58,0 | 53,1 | 53,5 | 54,9 ± 2,8 |

- **Abstand** LoRA minus GAN: 28,6, 25,2, 19,7 (Mittel 24,5), das GAN liegt in 3 von 3 Paaren vorn.
- **Je Klasse** (KID ×1000, Mittel der Seeds, Wiese / Wald / Feld): cDCGAN 12,8 / 24,2 / 9,6; LoRA 90,8 / 47,3 / 55,1.
- **Rauschboden** (KID ×1000): gepoolt −0,1, Wiese 0,6, Wald 0,1, Feld −0,0; FD gepoolt 12,3 (`outputs/results/gegenprobe/kid_rauschboden_hex.csv`).
- **Aufwand und Prüfungen:** cDCGAN 1,02 GPU-h (Median), Duplikatrate höchstens 0,0 %, unbrauchbar markiert: 0; LoRA 0,48 GPU-h (Median), Duplikatrate höchstens 0,0 %, unbrauchbar markiert: 0.
- **Zum Vergleich:** Hauptplan 100 % auf den SDXL-Daten (vier Klassen) GAN 8,7 ± 1,3, LoRA 24,8 ± 8,0; Pilot auf den Composer-Waben (ein Lauf, ungetunt) GAN 7,2, LoRA 53,3. Die KID-Werte selbst sind zwischen den Datensätzen nicht vergleichbar, nur die Abstände.
- **KID-Intervalle** (95 %, je Seed): cDCGAN 7,0 bis 8,4, 6,3 bis 7,8, 6,6 bis 8,0; LoRA 34,7 bis 38,4, 30,8 bis 33,9,
  25,2 bis 28,5. Sie überlappen nie.
- **Weitere Werte** (Mittel, GAN / LoRA): Diversität 0,98 / 0,97, Palettenabstand roh 2,3 / 9,3, Naht-Score 1,00 /
  1,13. Während keines Laufs lief ein Spiel. Die Tests während des Trainings von `lora-gegenprobe-l100-s0` kosteten
  etwa 1 % (34,2 statt 33,9 min).
- **H1 auch auf echter Pixel-Art nicht gestützt:** Das cDCGAN liegt in allen drei Seed-Paaren vorn, die Intervalle
  überlappen nie, die FD zeigt dasselbe (26,5 gegen 54,9 bei einem Rauschboden von 12,3).
- **Der Abstand hängt nicht an den SDXL-Daten:** Nach der Regel aus dem Forschungsdesign (Nachtrag vom 08.12.) zählt
  der Abstand zum Rauschboden über die gemeinsamen Klassen Wiese, Wald und Feld: cDCGAN 15,3 und LoRA 64,1 auf den
  Composer-Daten, 11,4 und 58,3 auf den SDXL-Daten (100 %). Der Abstand der Modelle ist also ähnlich (48,8 gegen
  46,9), das spricht eher gegen eine Verzerrung zugunsten des LoRA. Der Vorsprung des cDCGAN ist kein Effekt der
  KI-erzeugten Trainingsdaten. Die gepoolten Abstände (24,5 gegen 16,2) taugen für diesen Vergleich nicht, weil die
  SDXL-Werte das Haus enthalten, bei dem die Modelle nahe beieinanderliegen (bis 27.12. stand hier deshalb
  irrtümlich „größer“). Eine mögliche Erklärung, nicht geprüft: Die Composer-Sprites sind aus wenigen Einzelteilen zusammengesetzt und sehr
  einheitlich. Das liegt dem cDCGAN mehr als dem LoRA, das vom Bildwissen von SD 1.5 ausgeht. An wenigen Motiven
  liegt es nicht (siehe Beinahe-Duplikate in der Gegenprobe).
- **Tuning hilft dem LoRA auch hier:** Gegenüber dem ungetunten Pilot (ein Lauf) fällt sein KID von 53,3 auf 31,8,
  das cDCGAN bleibt bei etwa 7. Der Abstand bleibt trotzdem groß.
- **H3 wieder nicht gestützt:** Das LoRA streut zwischen den Seeds stärker, absolut (4,7 gegen 0,3) und relativ zum
  Mittel (15 gegen 4 %), wie bei 100 % im Hauptplan.
- **Je Klasse dasselbe Muster wie im Hauptplan:** Unter den drei gemeinsamen Klassen ist der Wald für das cDCGAN die schwerste (24 gegen 13 und
  10, Hauptplan 15 gegen 8 und 12), die Wiese für das LoRA (91, Hauptplan 86). Das spricht dafür, dass die
  Schwächen an den Modellen liegen und nicht am Datensatz.
- **Palette:** Das LoRA trifft die Palette vor dem Snap auf den Composer-Daten noch schlechter als auf den SDXL-Daten
  (9,3 gegen 5,7), das cDCGAN gleich gut (2,3). Nach dem Snap gilt die Palette für beide.
- **Grenzen:** Die Einstellungen sind auf den SDXL-Daten getunt und hier nicht neu getunt, es gibt nur drei Klassen
  und keine persönliche Einschätzung auf diesen Daten. Die Duplikatrate von 0 % erfasst wiederholte Motive nicht,
  die Beinahe-Duplikate sind deshalb nachträglich gezählt (nächster Abschnitt).

### Beinahe-Duplikate in der Gegenprobe (nachträglich, 22./23.12.2026)

Gleiches Verfahren wie im Hauptplan (mittlerer CIELAB-Abstand je Pixel unter 10, 500 Sprites je Klasse und Lauf),
gezählt mit KI-Unterstützung (Claude) außerhalb des Repos. Skripte und Werte für alle Schwellen von 3 bis 19 liegen
im Ordner `Motivzahlen` bei der Bachelorarbeit (`motive_schwellen_gegenprobe.csv`).

| Verschiedene Motive, 100 % der Daten, Mittel der Seeds | Wiese | Wald | Feld |
|---|---|---|---|
| cDCGAN | 309 | 472 | 453 |
| LoRA | 500 | 500 | 491 |
| echte Composer-Sprites | 315 | 488 | 435 |
| zum Vergleich: cDCGAN im Hauptplan (SDXL-Daten) | 11 | 11 | 13 |

- **Je Seed** (0 / 1 / 2): cDCGAN Wiese 315 / 307 / 306, Wald 470 / 478 / 468, Feld 457 / 454 / 448; LoRA Feld
  486 / 500 / 486, sonst immer 500.
- **Kein Mode Collapse auf den Composer-Daten:** Das cDCGAN erreicht etwa so viele Motive wie die echten Sprites. Es
  kombiniert wiederkehrende Einzelteile zu überwiegend verschiedenen Sprites, wie der Composer selbst. Der partielle
  Mode Collapse aus dem Hauptplan ist also keine feste Eigenschaft des Modells, sondern hängt von den Daten ab.
- **Andere Schwellen:** Von 3 bis 19 hat das LoRA in keinem Paar weniger Motive als das cDCGAN. Bei der Wiese liegt es
  deutlich über den echten Sprites, viele Motive allein sind also noch kein Zeichen für Nähe zu den Daten.
- **Grenzen:** Die Ursache ist nicht geprüft. Gezählt werden ganze Sprites, wiederholte Einzelteile erfasst das nicht.

---

## Ergebnisse der Pilotläufe

Je ein Lauf pro Modell mit ungetunten Standardwerten und willkürlichen Schrittzahlen, 500 Sprites je Klasse. **Das ist
noch keine Aussage zu H1.**

### Felder vereinheitlicht (12.12.2026)

`gan-sdxl-003` und `lora-sdxl-003` auf `data/sdxl3_hex` (wie `sdxl2`, aber Felder nur mit senkrechten Reihen und
gedämpftem Gelb). Vergleichsbogen: `outputs/compare/vergleich_sdxl3.png`.

Ziel der Änderung, gemessen an den erzeugten Feldern (500 je Modell, `row_pattern` aus dem Import):

| | `gan-sdxl-002` | `gan-sdxl-003` | `lora-sdxl-002` | `lora-sdxl-003` |
|---|---|---|---|---|
| Sättigung Feld (Chroma) | 46,9 | **36,8** | 46,7 | **34,9** |
| Sättigung Wiese zum Vergleich | 36,0 | 35,9 | 31,6 | 29,7 |
| senkrechte Reihen | 40 % | 70 % | 51 % | **99 %** |
| Büschel im Gitter | 16 % | 5 % | 25 % | 0 % |
| ohne klares Muster | 39 % | 25 % | 23 % | 1 % |

Beim GAN sind die übrigen 25 % meist weiche, schwach ausgeprägte senkrechte Reihen.

| KID ×1000 | Wiese | Wald | Feld | Haus | gepoolt |
|---|---|---|---|---|---|
| `gan-sdxl-003` | 4,3 | 17,8 | 10,7 | 42,2 | **7,0** |
| `lora-sdxl-003` | 81,9 | 31,8 | 47,1 | 54,8 | 17,7 |
| Rauschboden `sdxl3` | 0,2 | 0,3 | 1,0 | 0,1 | 0,0 |

Palettenabstand roh: GAN 2,4, LoRA 5,6 (vorher 6,9). Naht-Score: GAN 0,84, LoRA 1,44. Duplikate und Kopien 0 %.
GPU-Stunden 1,10 und 0,50, VRAM-Peak 3,5 und 11,1 GB, Erzeugung 0,2 ms und 860 ms je Sprite.

- Die Feld-KID steigt bei beiden Modellen (GAN 4,7 → 10,7, LoRA 31,0 → 47,1). Die Referenz ist aber eine andere
  (einheitlichere Felder), die Werte sind nicht direkt vergleichbar.
- **Streuung zwischen Läufen:** Wiese, Wald und Haus haben dieselben Bilder wie in `sdxl2`, nur die gemeinsame Palette hat
  sich leicht verschoben. Trotzdem ändert sich ihre KID deutlich (GAN Haus 66,2 → 42,2, LoRA Wald 47,1 → 31,8). Ein Lauf
  je Modell reicht für Aussagen also nicht, der Versuchsplan braucht mehrere Seeds.
- Das GAN bleibt je Klasse vorn (Faktor 1,3 bis 19).

### Neuer SDXL-Datensatz (09.12.2026)

`gan-sdxl-002` und `lora-sdxl-002` auf `data/sdxl2_hex` (vier Klassen, je 600 Train + 200 Val, eine Palette mit 64
Farben). Je 500 Sprites pro Klasse, ausgewertet gegen `data/sdxl2_hex/train`. Vergleichsbogen mit allen vier Klassen:
`outputs/compare/vergleich_sdxl2.png`.

| | cDCGAN `gan-sdxl-002` | LoRA `lora-sdxl-002` |
|---|---|---|
| KID ×1000 gepoolt (vier Klassen) | **7,3** | 26,6 |
| KID Wiese / Wald / Feld / Haus | 5,0 / 14,5 / 4,7 / 66,2 | 93,5 / 47,1 / 31,0 / 79,0 |
| Farbabstand zur Palette, roh | 2,6 | 6,9 |
| Farbabstand nach Raster-Snap | 2,6 | 6,4 |
| Naht-Score gepoolt (1 = so glatt wie echt) | 0,84 | 1,39 |
| Duplikat- und Kopienrate | 0 % | 0 % |
| GPU-Stunden | 1,00 | 0,48 |
| VRAM-Peak | 3,5 GB | 11,1 GB |
| Erzeugung je Sprite | 0,2 ms | 913 ms |

Rauschboden des neuen Datensatzes (×1000, `outputs/results/kid_rauschboden_sdxl2_hex.csv`): gepoolt 0,0, Wiese 0,3,
Wald 0,2, Feld 0,8, Haus 0,3. Wie bei den Composer-Waben liegt er bei etwa 0, die KID-Werte sind also fast vollständig
Abstand zu echten Sprites.

Gegen die Composer-Waben (`*-hex-001`, nur Wiese, Wald, Feld; andere Daten, daher nur über den Abstand zum jeweiligen
Rauschboden vergleichbar):

- Beide Modelle liegen je Klasse näher an ihren echten Daten. GAN: Wiese 8,9 → 5,0, Wald 34,1 → 14,5, Feld 8,5 → 4,7.
  LoRA: Wiese 138 → 93, Wald 81 → 47, Feld 83 → 31.
- Der Farbabstand des LoRA halbiert sich (12,4 → 6,9). Die gemeinsame Palette und die angeglichenen Farben helfen.
- Der Abstand zwischen den Modellen bleibt groß. Das GAN liegt je Klasse 1,2- bis 19-mal näher an den echten Daten.
  Die befürchtete Verzerrung zugunsten des LoRA (Daten aus einem Diffusionsmodell) dreht das Ergebnis also nicht um.
  Das ist ein einzelner Lauf je Modell mit Standardwerten, noch keine Aussage zu H1.

Beobachtungen im Vergleichsbogen:

- **GAN:** Wiese, Wald und Feld sind kaum von echten Sprites zu unterscheiden. Die Häuser sind verwaschen, Dächer und
  Fenster lösen sich in Flecken auf, viele sehen sich ähnlich (aber keine Duplikate nach der Metrik). Haus ist mit KID
  66 die schwächste Klasse. Naht-Score unter 1 heißt hier eher „weich“ als „besser“.
- **LoRA:** Häuser mit klarer Struktur (Dach, Giebel, Tür, Fenster), aber zu hart im Kontrast und mit weißen
  Sprenkeln. Wiese und Wald haben viele fast schwarze Pixel, die es in den echten Sprites nicht gibt, die Bäume sind
  dunkler. Feld zeigt fast nur Getreide in runden Büscheln. Das erklärt den hohen Naht-Score und die hohe KID der Wiese.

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
| Fehlende Kurzbefehle nach neuen Einträgen in `pyproject.toml` | `pip install -e . --no-deps` (steht in `docs/befehle.md`) |
| GPU teilt sich mit Spielen (z. B. Enshrouded) | vor Läufen kein Spiel starten, sonst sind GPU-Zeiten unbrauchbar |
| Unity-Filter mischte Magenta in die Kartenränder | Karten bekommen außerhalb der Wabe die Farbe des nächsten Innenpixels und werden pixelgenau auf 512 px vergrößert |
| GAN-Server startete nicht (`WinError 1455`, Auslagerungsdatei zu klein), weil der LoRA-Server noch lief | zuerst den laufenden Server beenden; es läuft immer nur ein Server |
| Die Claude-App aktualisiert sich im Leerlauf und schließt dabei alle ihre Terminals; so brach am 19.12. `lora-haupt-l025-s2` ab | lange Läufe in einem eigenen PowerShell-Fenster aus dem Startmenü starten, nicht im Terminal der App |
| Herunterfahren nach dem Plan klappte am 18./19.12. nicht: Der Wächter hing an der Prozessnummer und endete, als der Plan pausiert und neu gestartet wurde | im selben Fenster anhängen: `<Befehl>; if ($LASTEXITCODE -eq 0) { shutdown /s /t 0 }`, fährt nur bei vollständigem Plan herunter (am 20.12. bestätigt) |
| Strg+C beim Erzeugen meldet „Fehler, Plan angehalten“ | ist eine Pause (Code 130), derselbe Befehl setzt fort, das angefangene Erzeugen beginnt neu. Seit 21.12. meldet der Runner bei Code 130 im Erzeugen, Auswerten und Rauschboden „unterbrochen (Strg+C), läuft beim Fortsetzen von vorn“ und „pausiert“ |
| Die Duplikatrate übersieht fast gleiche Sprites (GAN mit 11 bis 20 Motiven je Klasse bei 0 % Duplikaten) | nachträgliche Zählung mit `outputs/figures/haupt/beinahe_duplikate.py`, siehe Ergebnisse |
| Gegenprobe brach am 22.12. um 05:04 nach dem ersten GAN-Lauf ab: Der Rauschboden nahm die Klassen aus `configs/data.yaml` (mit Haus), die Composer-Daten haben keinen Haus-Ordner (Code 3). Der Trockenlauf rechnet den Rauschboden nicht und zeigte es deshalb nicht | seit 22.12. gibt der Runner die Klassen des Plans (`overrides`) mit `--classes` an `evaluate --floor` weiter. Training und Sprites von `gan-gegenprobe-l100-s0` bleiben gültig, derselbe Befehl setzt fort |
| Notenkriterium „Sieht aus wie Pixel-Art“ trennt kaum, weil nach Raster- und Paletten-Snap technisch jede Kachel Pixel-Art ist (Einwand von Morris, 22.12.) | vor dem Ausfüllen präzisiert zu „Saubere Pixel-Art“ mit Ankern für 5, 3 und 1, Kacheln und Nummern blieben gleich |

---

## Offene Punkte

**Neuer Datensatz (Stand 09.12.2026, Einzelheiten in train_data_gen)**

- Erledigt am 09.12.: voller Lauf, Farbangleichung, Kuratieren (940 Bilder, auch Wald-Viertel ohne Baum über
  `dunkel_min`), Import nach `data/sdxl2_hex`. Haus hat 930 Rohbilder, genug für 800 Sprites.
- Erledigt am 09.12.: `gan-sdxl-002` und `lora-sdxl-002` trainiert und ausgewertet (siehe „Neuer SDXL-Datensatz“).
  `*-sdxl-001` liefen auf dem alten Datensatz und sind nie ausgewertet worden. Ein Vergleich ist nicht nötig.
- Offen: Die dunklen Sprenkel und den harten Kontrast des LoRA prüfen, zuerst mit kleinerer Guidance
  (`generate --cfg`). Beim GAN die verwaschenen Häuser.
- Offen: prüfen, ob der 4-px-Streifen fürs Nachbar-Inpainting beim neuen LoRA weiter passt.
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
- Feste Erzeugungswerte (CFG, Schritte) auf dem Validierungsset bestimmen. Erledigt (15.12.): Befehl
  `experiment sampling` (Guidance 3/5/7,5/10 × 20/30 Schritte, Gewinner des Tunings, gleiches Startrauschen). Erledigt
  (17.12.): Guidance 5 und 30 Schritte für den Hauptplan. Negativprompt bleibt leer.
- Erledigt (13.12.): Pixelraster-Treue als Metrik (`grid_fidelity`, beim Erzeugen gemessen).

**Experimente**

- Tuning mit 6 Konfigurationen je Modell, Auswahl per KID auf dem Validierungsset. Erledigt (13.12.): Raster
  festgelegt, `configs/tuning.yaml`, `experiment best`. Erledigt (17.12.): Tuning gelaufen, Gewinner G3 und L3
  unter `overrides` in `configs/experiment.yaml`.
- 18 Läufe (2 Modelle × Datenstufen 25/50/100 % × Seeds 0/1/2), etwa 25 Stunden mit Verlaufspunkten für alle Seeds.
  Erledigt (13.12.): Runner `experiment` (Plan, Fortsetzen, Pause, Divergenz, Rauschboden, Ablaufprotokoll),
  Verlaufspunkte für alle drei Seeds bestätigt. Erledigt (20.12.): alle 18 Läufe gelaufen und ausgewertet, dazu
  die Nachprüfung des LoRA mit 8000 Schritten (21.12.).
- Erledigt (22.12.): Composer-Sprites als zweite Datenquelle (08.12.) nur mit 100 % und drei Seeds (6 Läufe) als
  Gegenprobe, siehe Ergebnisse. Beinahe-Duplikate
  nachträglich gezählt (22./23.12.). Im Forschungsdesign nachgetragen (27.12.).
- Erledigt: drei Datenstufen beibehalten, so ist der Hauptplan gelaufen.
- Erledigt (13.12.): FD auf Inception-Merkmalen statt DINOv2 (Entscheidung von Morris), Nachtrag im Forschungsdesign.
- Erledigt (21.12.): zwei irreführende Meldungen korrigiert. `evaluate --no-floor` meldet keinen fehlenden Rauschboden
  mehr, Strg+C beim Erzeugen oder Auswerten gilt im Runner als Pause statt als Fehler (Code 130).
- Erledigt (28.12.): Die Skripte für die Abbildungen liegen mit Abbildungen, Tabellen und Messwerten auch im Repo unter
  `anhang/Auswertung/` (unverändert, wie im digitalen Anhang der Arbeit).

**Entscheidungen (Morris)**

- Unbrauchbar-Kriterium: am 20.12. angewandt, kein Lauf unbrauchbar, das GAN gilt trotz wiederholter Motive nicht als
  kollabiert (Einschätzung von Morris). Offen: Dorf dauerhaft raus.
- Wabensprites ansehen und als stimmig abhaken.

**Für die Arbeit**

- Lizenzen der Composer-Daten (08.12.): Alle Teile stehen unter CC BY-SA 3.0, reine GPL-Teile gibt es nicht (die
  GPL- und LGPL-Vermerke in den `Attribution.txt` sind zusätzliche Möglichkeiten). Namensnennung für den Anhang in
  [docs/anhang_lizenzen_lpc.md](docs/anhang_lizenzen_lpc.md). Mit dem Betreuer nur noch klären, ob ihm die Nennung
  im Anhang und CC BY-SA in den Bildunterschriften reichen.
- Erledigt (13.12.): Nutzerstudie ersetzt durch eine persönliche Einschätzung, Werkzeug `rating-sheet` steht,
  Nachtrag im Forschungsdesign (Word, nachverfolgte Änderung). Erledigt (21./22.12.): Notenbogen (280 Kacheln) und
  Paarvergleich (60 Paare) erstellt, am 22.12. ausgefüllt (Paare 12:36, Noten 13:40, also in umgekehrter
  Reihenfolge) und ausgewertet, siehe Ergebnisse. Paarvergleich, präzisiertes Kriterium und Reihenfolge im
  Forschungsdesign nachgetragen. Offen: Ergebnisse in den Text übernehmen, in der Methodik die Abweichungen und die
  nachträglich gewählten Tests nennen, eventuell eine Abbildung je Klasse.
- Ergebnisse schreiben: Abbildungen 1 bis 9, Tabellen und Bildunterschriften in `outputs/figures/haupt/` und `anhang/Auswertung/abbildungen/`. Erledigt
  (27.12.): Nachprüfung mit 8000 Schritten, Zählung der Beinahe-Duplikate und Gegenprobe im Forschungsdesign
  nachgetragen, als nachträglich gekennzeichnet.
- Forschungsdesign oben im Text angleichen (64×64, Komposition, drei Klassen, Waben).
- Forschungsdesign liegt in mehreren Fassungen: Die Hauptdatei ist vom 13.12., die Nachträge vom 14., 18., 22. und 27.12. stehen jeweils in einer neuen Kopie (`Forschungsdesign (mit Nachtrag <Datum>).docx`), die neueste enthält alle. Offen: in Word die Änderungen prüfen, annehmen und die neueste Fassung zur Hauptdatei machen.
- KID-Erklärung schreiben. Credits der Packs für den Anhang liegen in `docs/anhang_lizenzen_lpc.md`.
- Erledigt: Latenz einer LoRA-Karte im Live-Server, 1,1 s ohne und 1,2 s mit Nachbarn (07.12., RTX 5070 Ti).

---

## Wo liegt was

| Was | Ort |
|---|---|
| Code, Konfiguration, Tests | dieses Repo (`src/spritegen/`, `configs/`, `tests/`), GitHub `MoFrei98/SpriteGen` (öffentlich, früher SpriteGenLM) |
| Übersicht | [README.md](README.md) |
| Anleitung zu allen Befehlen | [docs/befehle.md](docs/befehle.md) |
| Digitaler Anhang: Messwerte, Laufprotokolle, Abbildungen, Einschätzung, Motivzahlen | [anhang/](anhang) |
| Ablauf zum Durchklicken | [notebooks/workflow.ipynb](notebooks/workflow.ipynb) |
| Daten | `data/` (nicht im Repo): `raw/`, `processed/`, `composed/`, `hex/` (LPC), `sdxl/`, `sdxl_hex/` (erste SDXL-Bilder, Daten von `*-sdxl-001`), `sdxl2/`, `sdxl2_hex/` (neuer Datensatz ab 08.12.), `sdxl3/`, `sdxl3_hex/` (Felder vereinheitlicht, Daten des Versuchsplans); Quellbilder unter `F:\ML\train_data_gen\dataset_raw`, angeglichen in `dataset_graded`, die alten Rohbilder in `_archiv\` |
| Läufe, Caches | `F:\ML\runs\`, `F:\ML\hf-cache\` (SD 1.5), `F:\ML\torch-cache\` (Inception), `F:\ML\latent-cache\` |
| Messwerte, Bögen, Diagramme | `outputs/results/` (`tuning.csv`, `sampling.csv`, `results.csv` mit dem Hauptplan, `nachpruefung.csv`), `outputs/compare/`, `outputs/figures/`, Abbildungen zum Hauptplan in `outputs/figures/haupt/` (alles nicht im Repo, der Stand für die Arbeit liegt in `anhang/`) |
| Ablauf der Versuchspläne | `outputs/experiment/<Plan>/ablauf.log` (`tuning`, `haupt`, `nachpruefung`) |
| Forschungsdesign | nicht im Repo, OneDrive `Documents\Uni\!BACHELOR!\DorfGen\Forschungsdesign Stilkonsistente Generierung von 2D-Pixel-Art-Tile-Sprites.docx` (Stand 13.12.). Die Nachträge vom 14., 18., 22. und 27.12. stehen in Kopien `Forschungsdesign (mit Nachtrag <Datum>).docx` im selben Ordner, die neueste enthält alle |
| Zusammenfassung für die Arbeit | [docs/zusammenfassung_fuer_die_arbeit.md](docs/zusammenfassung_fuer_die_arbeit.md) |
| Spiel DorfGen | Desktop: `F:\Unity\Projects\DorfGen`, Karten unter `Assets/StreamingAssets/Cards/lora/<art>/` und `Cards/gan/<art>/`. `cards_dir` in `configs/game.yaml` zeigt seit dem 19.11. auf den Desktop, auf dem Laptop `DORFGEN_CARDS_DIR` setzen |
