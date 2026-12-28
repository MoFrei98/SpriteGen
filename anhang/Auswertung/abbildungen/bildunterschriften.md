# Abbildungen zum Hauptplan (18 Läufe), Stand 20.12.2026

Alle Werte sind Endstände (cDCGAN nach 100 000, LoRA nach 4000 Schritten) mit 500 Sprites je Klasse, gemessen gegen den vollen
Trainingsdatensatz, gepoolt über vier Klassen, wenn nichts anderes dabeisteht. Neu erzeugen im Projektordner:
`.venv\Scripts\python.exe outputs\figures\haupt\beinahe_duplikate.py`, danach `abbildungen.py` im selben Ordner.

- **Abb. 1** (`abb1_kid_fd_datenstufen.png`): KID (×1000) und Fréchet-Distanz auf Inception-Merkmalen über die Datenstufen, niedriger
  ist besser. Linie: Mittel über drei Seeds, kleine Punkte: einzelne Seeds. Gestrichelt: Rauschboden echter Validierungssprites
  (beim KID etwa 0). FD bei 200 Sprites je Klasse.
- **Abb. 2** (`abb2_abstand_je_seed.png`): Abstand der Modelle im KID (×1000) je Seed. Beide Modelle sehen bei gleichem Seed dieselbe
  Datenauswahl. Über null: Das cDCGAN hat den niedrigeren KID.
- **Abb. 3** (`abb3_verlauf_training.png`): KID (×1000) im Trainingsverlauf, je neun Läufe (drei Seeds, drei Datenstufen). Zwischenstände mit
  200, Endstand mit 500 Sprites je Klasse. Die Schrittachsen unterscheiden sich.
- **Abb. 4** (`abb4_kid_je_klasse.png`): KID (×1000) je Klasse bei 100 % der Daten, Mittel und einzelne Seeds.
- **Abb. 5** (`abb5_weitere_qualitaet.png`): Diversität (mittlerer Abstand im Merkmalsraum relativ zu echten Sprites), Abstand der Rohausgabe zur
  Palette (CIELAB, niedriger ist besser) und Naht-Score (1 = wie echt).
- **Abb. 6** (`abb6_beispiele.png`): Echte und erzeugte Sprites bei 100 % der Daten, Seed 2 (bei beiden Modellen der Lauf mit dem mittleren KID).
  Echte zufällig aus dem Validierungsset, erzeugte die jeweils ersten acht je Klasse, nicht ausgewählt.
- **Abb. 7** (`abb7_verschiedene_motive.png`): Verschiedene Motive unter 500 erzeugten Sprites je Klasse, Mittel über drei Seeds. Zwei Sprites
  gelten als dasselbe Motiv, wenn ihr mittlerer CIELAB-Abstand je Pixel unter 10 liegt. Die Zahl hängt von dieser Schwelle ab.
  Nachträgliche Auswertung, nicht im Versuchsplan vorgesehen.
- **Abb. 8** (`abb8_haus_motive_gan.png`): Die acht häufigsten Haus-Motive des cDCGAN (100 % der Daten, Seed 2), je Zeile ein Motiv mit sieben
  zufällig gezogenen Sprites. Links: Anzahl unter 500 erzeugten Häusern.
- **Abb. 9** (`abb9_nachpruefung_8000.png`): Nachprüfung, vorab festgelegt nach dem Hauptplan: LoRA mit 8000 statt 4000 Schritten, 100 % der
  Daten, drei Seeds, sonst gleiche Einstellungen. Links die Läufe des Hauptplans (1000 bis 4000), rechts drei eigene, neu trainierte
  Läufe (5000 bis 8000). Zwischenstände mit 200, Endstände mit 500 Sprites je Klasse. Waagerecht: cDCGAN nach 100 000 Schritten,
  Mittel und Spanne der drei Seeds. Gewertet wird der Endstand bei 8000, nicht der beste Zwischenstand.

Tabellen (öffnen sich direkt in Excel): `tabelle_ergebnisse.csv`, `tabelle_aufwand.csv`, `beinahe_duplikate.csv`.
