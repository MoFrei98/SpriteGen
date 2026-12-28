# Anhang: Auswertung und Motivzahlen

Messwerte, Laufprotokolle, Abbildungen und die persönliche Einschätzung zur Bachelorarbeit. Die Ordner `Auswertung` und
`Motivzahlen` sind unverändert die gleichnamigen Ordner des digitalen Anhangs der Arbeit (Stand 27.12.2026). Nicht
enthalten sind trainierte Modelle, die erzeugten Sprites der Läufe (außer in Bögen und Abbildungen) und die
Trainingsbilder. Wie die Zahlen entstanden sind, steht im [Projektverlauf](../PROJEKTVERLAUF.md), eine Kurzfassung
nach Kapiteln in der [Zusammenfassung für die Arbeit](../docs/zusammenfassung_fuer_die_arbeit.md).

| Ordner | Inhalt |
|---|---|
| [`Auswertung/messwerte`](Auswertung/messwerte) | alle Messwerte und Rauschböden als CSV |
| [`Auswertung/laeufe`](Auswertung/laeufe) | Konfiguration jedes Laufs und Ablaufprotokoll je Versuchsplan |
| [`Auswertung/abbildungen`](Auswertung/abbildungen) | Abbildungen 1 bis 9, Tabellen, Bildunterschriften und die Skripte dazu |
| [`Auswertung/einschaetzung`](Auswertung/einschaetzung) | Notenbogen und Paarvergleich der persönlichen Einschätzung mit Antworten und Auswertung |
| [`Motivzahlen`](Motivzahlen) | verschiedene Motive je Schwelle 3 bis 19 für Hauptplan und Gegenprobe |

## Messwerte

Die Dateien `results.csv`, `tuning.csv`, `sampling.csv` und `nachpruefung.csv` sind im Langformat (eine Zeile je
Messwert, Komma als Trenner, Punkt als Dezimalzeichen). Die Spalten erklärt die
[Befehlsreferenz](../docs/befehle.md#messungen-visualisieren). Endstände haben eine leere Spalte `step`, Zwischenstände
im Trainingsverlauf den Schritt.

| Datei | Inhalt |
|---|---|
| `results.csv` | Hauptplan, 18 Läufe `<modell>-haupt-l<stufe>-s<seed>`, mit Verlaufspunkten. Dazu die Pilotläufe `*-hex-001`, `*-sdxl-002`, `*-sdxl-003` |
| `tuning.csv` | Tuning, 12 Läufe (`gan-tuning-g1` bis `g6`, `lora-tuning-l1` bis `l6`), gemessen gegen das Validierungsset |
| `sampling.csv` | Erzeugungswerte des LoRA-Gewinners, Guidance 3/5/7,5/10 × 20/30 Schritte |
| `nachpruefung.csv` | Nachprüfung: LoRA mit 8000 Schritten, 3 Läufe |
| `gegenprobe/results.csv` | Gegenprobe auf den Composer-Daten, 6 Läufe |
| `kid_rauschboden_<daten>.csv` | Rauschboden je Datensatz: `sdxl3_hex` (Hauptdaten), `hex` (Composer-Waben, auch in `gegenprobe/`), `sdxl2_hex` und `square` (Pilotläufe) |
| `results_quadrat_pilot.csv` | erster Pilot auf quadratischen Sprites, nicht vergleichbar |
| `results_vor_datenspalte_2026-12-13.csv` | Pilotläufe im alten Format vor der Spalte `data` (Sicherung) |

## Läufe

Je Versuchsplan ein Ordner (`tuning` 12 Läufe, `haupt` 18, `nachpruefung` 3, `gegenprobe` 6). `ablauf.log` nennt
Start, Ende und Ergebnis jeder Stufe, `configs/<lauf>.yaml` die vollständige Konfiguration des Laufs, wie sie das
Training gelesen hat. Die Pläne selbst stehen in [`configs/`](../configs) (`tuning.yaml`, `experiment.yaml`,
`nachpruefung.yaml`, `gegenprobe.yaml`).

## Abbildungen

| Datei | Inhalt |
|---|---|
| `abb1_kid_fd_datenstufen.png` | KID und FD über die Datenstufen |
| `abb2_abstand_je_seed.png` | Abstand der Modelle im KID je Seed |
| `abb3_verlauf_training.png` | KID im Trainingsverlauf |
| `abb4_kid_je_klasse.png` | KID je Klasse bei 100 % der Daten |
| `abb5_weitere_qualitaet.png` | Diversität, Palettenabstand, Naht-Score |
| `abb6_beispiele.png` | echte und erzeugte Sprites |
| `abb7_verschiedene_motive.png` | verschiedene Motive unter 500 Sprites (Beinahe-Duplikate) |
| `abb8_haus_motive_gan.png` | die häufigsten Haus-Motive des cDCGAN |
| `abb9_nachpruefung_8000.png` | Nachprüfung des LoRA mit 8000 Schritten |
| `tabelle_ergebnisse.csv`, `tabelle_aufwand.csv` | Ergebnis- und Aufwandstabelle (Semikolon, Dezimalkomma, öffnen sich in Excel) |
| `bildunterschriften.md` | Bildunterschriften zu allen Abbildungen |

Die Skripte sind unverändert die, mit denen die Abbildungen entstanden sind: `abbildungen.py` zeichnet Abb. 1 bis 7 und
9 und schreibt die Tabellen, `beinahe_duplikate.py` zählt die Motive (`beinahe_duplikate.csv`, Grundlage für Abb. 7),
`motive_haus.py` zeichnet Abb. 8. Sie laufen im Projektordner und lesen die Messwerte aus `outputs/results/`,
für Abb. 6 bis 8 zusätzlich die erzeugten Sprites und die Trainingsdaten. Beides ist nicht veröffentlicht, die
Skripte dokumentieren also das Verfahren. Alle Zahlen hinter den Abbildungen und Tabellen stehen in den CSVs unter
`messwerte/` und in `beinahe_duplikate.csv`.

## Einschätzung

Blinde Selbstbewertung mit [`rating-sheet`](../src/spritegen/evaluation/rating.py). Ergebnisse und Grenzen stehen im
[Projektverlauf](../PROJEKTVERLAUF.md#persönliche-einschätzung-22122026).

| Datei | Inhalt |
|---|---|
| `bogen.html` | Notenbogen, 280 Kacheln, drei Kriterien von 1 bis 5 (im Browser öffnen) |
| `schluessel.csv` | Herkunft jeder Kachel des Notenbogens |
| `bewertung.csv`, `bewertung_auswertung.csv` | Noten und Mittelwerte je Quelle, Kriterium und Klasse |
| `paare.html` | Paarvergleich, 60 Paare cDCGAN gegen LoRA |
| `paare_schluessel.csv` | Herkunft und Seite jeder Kachel im Paarvergleich |
| `paarvergleich.csv`, `paarvergleich_auswertung.csv` | Wahl je Paar, Anteil gewonnener Paare mit Wilson-Intervall und Binomialtest |

Der Paarvergleich wurde vor dem Notenbogen ausgefüllt, anders als festgelegt (siehe Projektverlauf).

## Motivzahlen

Wie viele verschiedene Motive unter 500 Sprites je Klasse und Lauf bleiben, wenn zwei Sprites mit einem mittleren
CIELAB-Abstand je Pixel unter der Schwelle als dasselbe Motiv gelten, für alle Schwellen von 3 bis 19.
`motive_schwellen.csv` gilt für den Hauptplan (alle Klassen, Datenstufen und Seeds, dazu echte Sprites),
`motive_schwellen_gegenprobe.csv` für die Gegenprobe (Semikolon als Trenner). Die Rangfolge der Modelle hängt nicht von
der Schwelle ab, die Zahlen und ihr Abstand schon. `motive_cdcgan_haupt_und_gegenprobe.png` stellt die Motive des
cDCGAN auf beiden Datenquellen gegenüber. Die Skripte erwarten die Läufe und Daten als Argumente (Aufruf jeweils im
Kopf der Datei).

## Lizenzen

Die Sprites des Hauptdatensatzes sind mit Juggernaut XL und dem LoRA SomeTile erzeugt, deren Lizenzbedingungen gelten
(geprüft am 08.12.2026, Einzelheiten in TrainDataGen). Die Composer-Sprites der Gegenprobe bestehen aus LPC-Grafiken
unter CC BY-SA 3.0. Für Abbildungen, die sie oder Ausschnitte daraus zeigen, gilt die Namensnennung in
[`docs/anhang_lizenzen_lpc.md`](../docs/anhang_lizenzen_lpc.md).
