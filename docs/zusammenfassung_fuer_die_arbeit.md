# Zusammenfassung für die schriftliche Arbeit

Stand 27.12.2026, verdichtet aus [PROJEKTVERLAUF.md](../PROJEKTVERLAUF.md) (Ergebnisse bis 23.12.2026). Einzelwerte,
Herleitungen und alle Entscheidungen stehen dort; diese Datei sortiert nur nach den Kapiteln der Arbeit.

## Kernaussage

Das cDCGAN schlägt das LoRA beim KID in jeder geprüften Bedingung: in allen 9 Seed-Paaren des Hauptplans, mit doppelt
so langem LoRA-Training und auch auf echter Pixel-Art. **Keine der drei Hypothesen wird gestützt.** Zwei Befunde machen
das Bild differenzierter:

- Auf den SDXL-Daten wiederholt das GAN nur 11 bis 20 Motive je Klasse. KID, FD und Diversität zeigen das nicht.
- Die persönliche Einschätzung weicht je Kartenart vom KID ab.

## 1. Methodik

**Daten**

- **Hauptdatensatz `sdxl3_hex`:** eigene SDXL-Bilder (Juggernaut XL mit SomeTile-LoRA). Die Farben sind angeglichen,
  940 von 4000 Rohbildern wurden nach Messwerten aussortiert. Vier Klassen (Wiese, Wald, Feld, Haus) mit je 600
  Sprites fürs Training und 200 zur Validierung, getrennt nach Quellbild. 64×64 px, eine gemeinsame Palette mit 64
  Farben. Die Felder sind vereinheitlicht: nur senkrechte Reihen, gedämpftes Gelb.
- **Zweite Quelle für die Gegenprobe:** Composer-Sprites aus je 2×2 unveränderten LPC-Teilen (CC BY-SA 3.0), nur
  Wiese, Wald und Feld.
- **Alles als Wabe wie im Spiel:** 64 × 55,4 px, außen Magenta. Die Modelle lernen die Form mit.

**Modelle**

- **cDCGAN:** Spectral Norm, Projection-Diskriminator, Hinge-Loss, EMA-Generator, DiffAugment ohne Farbänderung.
  100 000 Schritte, 26,4 Mio. Parameter.
- **LoRA auf SD 1.5:** Rang 16, 3,19 Mio. Parameter, trainiert auf 512 px (jeder Sprite-Pixel auf 8×8 vergrößert),
  4000 Schritte. Danach Raster-Snap (Median je 8×8-Block) und Paletten-Snap.
- **Tuning:** 6 Varianten je Modell, ein Lauf je Variante. Die Regel war vorab festgelegt: Es gewinnt der niedrigste
  KID auf dem Validierungsset. Gewinner beim GAN: TTUR (Generator 1e-4, Diskriminator 4e-4). Beim LoRA: Lernrate
  2e-4, Rang 16, Guidance 5, 30 Schritte.

**Versuchsplan:** 2 Modelle × 3 Datenstufen (25/50/100 %) × 3 Seeds = 18 Läufe, mit Zwischenständen für alle Seeds.

**Metriken:** Gemessen wird auf den gesnappten Sprites, nur innerhalb der Wabe, jede Klasse gleich gewichtet.

- **KID (primär):** erwartungstreu, auf Inception-Merkmalen, mit 95-%-Bootstrap-Intervall. Dazu je Datensatz ein
  Rauschboden (echte Validierungssprites gegen das Training); er liegt bei etwa 0.
- **FD (sekundär):** auf denselben Inception-Merkmalen statt DINOv2, immer bei 200 Sprites je Klasse, weil sie stark
  von der Bildzahl abhängt.
- **Weitere Metriken:** Diversität, Paletten- und Pixelraster-Treue, Duplikat- und Kopienrate, Naht-Score, Aufwand.
- **Über die Seeds:** Mittel, Streuung und Spannweite, keine Signifikanztests.
- **Begründung für mehrere Seeds:** In den Pilotläufen schwankte der KID schon zwischen zwei Läufen stark, ein Lauf
  je Modell reicht also nicht.

**Persönliche Einschätzung statt Nutzerstudie:** blind bewertet. Notenbogen mit 280 Kacheln und drei Kriterien von 1
bis 5 (saubere Pixel-Art, Klasse erkennbar, würde ich im Spiel verwenden), dazu ein Paarvergleich GAN gegen LoRA mit
60 Paaren und erzwungener Wahl.

## 2. Ergebnisse

| KID ×1000 | 25 % | 50 % | 100 % |
|---|---|---|---|
| cDCGAN | 6,5 ± 3,0 | 6,1 ± 3,1 | 8,7 ± 1,3 |
| LoRA | 19,3 ± 8,5 | 25,3 ± 5,7 | 24,8 ± 8,0 |
| FD GAN / LoRA | 29,1 / 38,3 | 30,5 / 43,9 | 36,3 / 44,4 |

Mittel ± Standardabweichung über drei Seeds. KID-Rauschboden etwa 0, FD-Rauschboden 11,6.

- **H1 (LoRA erreicht einen niedrigeren KID) nicht gestützt:** Das GAN liegt in 9 von 9 Seed-Paaren vorn, die
  Intervalle überlappen nie. Bei der FD liegt es in 8 von 9 vorn.
- **H2 (der Abstand wächst bei weniger Daten) nicht gestützt:** Der Abstand beträgt 12,8, 19,2 und 16,2 bei 25, 50
  und 100 %.
- **H3 (das GAN streut stärker) nicht gestützt:** Absolut streut das LoRA stärker, relativ zum Mittel ist es gemischt.
- **Trainingsverlauf:** Das GAN ist bei 100 000 Schritten gesättigt, das LoRA fällt bei 4000 Schritten noch.
- **Je Klasse (100 %):** GAN Wiese 8, Wald 15, Feld 12, Haus 57; LoRA 86, 46, 44, 64. Das Haus ist für beide am
  schwersten.
- **Aufwand (GAN / LoRA):** 1,01 / 0,47 GPU-Stunden, 3,4 / 11,0 GiB VRAM, 0,13 ms / 1,2 s je Sprite.
- **Tuning:** DiffAugment mit Anteil 0,5 schadet dem GAN massiv (KID 38 bis 136). Rang 32 hilft dem LoRA nicht.

**Nachträgliche Prüfungen** (in der Arbeit als nachträglich kennzeichnen)

- **LoRA mit 8000 Schritten:** 18,7 ± 3,2 statt 24,8. Der Abstand schrumpft von 16,2 auf 10,0, das GAN bleibt in
  allen drei Paaren vorn. Die 4000 Schritte haben das LoRA also etwas benachteiligt, das Ergebnis kippt aber nicht.
- **Beinahe-Duplikate:** Auf den SDXL-Daten erzeugt das GAN nur 11 bis 20 verschiedene Motive je 500 Sprites. Das
  LoRA kommt auf 500, die echten Sprites auf 445 bis 500. Das ist ein partieller Mode Collapse. Kein Motiv dominiert
  (höchstens 39 von 500), deshalb gilt das GAN nicht als unbrauchbar.
- **Gegenprobe auf den Composer-Daten:** GAN 7,3 ± 0,3, LoRA 31,8 ± 4,7. Über die gemeinsamen Klassen ist der Abstand der
  Modelle ähnlich wie auf den SDXL-Daten (Abstand zum Rauschboden 48,8 gegen 46,9). Hier gibt es keinen Mode Collapse: Das GAN erzeugt 309 bis 472 Motive, etwa so viele wie die echten
  Sprites.
- **Persönliche Einschätzung:** Gesamt gibt es keinen klaren Sieger. Bei „im Spiel verwenden“ liegt das GAN mit 3,94
  gegen 3,62 vorn, im Paarvergleich gewinnt es 60 % der Paare, beides nicht gesichert. Je Klasse ist das Bild klar:
  das GAN bei Wiese und Haus vorn, das LoRA beim Wald, Feld gleichauf.

## 3. Für die Diskussion

1. **Robustheit:** Der Vorsprung des GAN hält über Datenstufen, Seeds, längeres Training und eine zweite Datenquelle.
2. **Die befürchtete Verzerrung zugunsten des LoRA trat nicht ein.** Die Trainingsdaten stammen aus einem
   Diffusionsmodell, trotzdem liegt das LoRA zurück. Auf echter Pixel-Art ist der Abstand ähnlich groß.
3. **Grenzen der Verteilungsmetriken:** Den Mode Collapse sehen KID, FD und Diversität nicht. Außerdem misst der KID
   die Nähe zu den Trainingsdaten, nicht die wahrgenommene Güte. Beim Wald gefällt das LoRA besser, obwohl sein KID
   schlechter ist. Beim Haus ist der KID fast gleich, das Urteil fällt klar für das GAN aus.
4. **Der Mode Collapse hängt von den Daten ab:** auf den SDXL-Daten ja, auf den Composer-Daten nein. Er ist keine
   feste Eigenschaft des Modells.
5. **Praxis im Spiel:** Das GAN erzeugt rund 10 000-mal schneller und braucht wenig VRAM. Das LoRA trainiert in der
   halben GPU-Zeit, braucht aber etwa dreimal so viel VRAM und 1,1 bis 1,2 s je Karte. Dafür kann es die Nachbarkarten
   einbeziehen (Inpainting), das GAN kann das nicht.

## 4. Limitationen

- **Synthetische Trainingsdaten:** von SDXL erzeugt bzw. aus Teilen zusammengesetzt.
- **Wenige Läufe:** nur 3 Seeds je Bedingung und keine Signifikanztests bei den Metriken.
- **Tuning:** ein Lauf je Variante, die Gewinner nur knapp vorn (7,4 gegen 7,5 bzw. 19,3 gegen 19,5). Für die
  Composer-Daten wurde nicht neu getunt.
- **Gemeinsamer Merkmalsraum:** KID und FD nutzen beide Inception-Merkmale und sind damit keine unabhängigen Sichten
  (Stein et al. 2023).
- **Duplikate:** Die Duplikatrate erfasst nur exakte Kopien. Die genaue Zahl der Beinahe-Duplikate hängt von der
  Schwelle ab, die Rangfolge der Modelle nicht (Feld: 13 gegen 500 Motive bei Schwelle 10, 1 gegen 34 bei
  Schwelle 19).
- **Einschätzung:**
  - Es bewertet eine Person, die das System selbst gebaut hat.
  - Die Paare wurden vor den Noten ausgefüllt.
  - Das erste Kriterium wurde kurz vor dem Bewerten präzisiert.
  - Die Signifikanztests sind nachträglich gewählt.
- **Gegenprobe:** nur drei Klassen.

## 5. Abweichungen vom Forschungsdesign (offen benennen)

- **Daten:** SDXL-Bilder statt LPC-Composer als Hauptquelle. Der Composer dient nur noch zur Gegenprobe. Das Haus ist
  als vierte Klasse zurück. 64×64-Waben statt 32×32-Quadraten.
- **Bewertung:** Nutzerstudie ersetzt durch Selbstbewertung (13.12.), Paarvergleich ergänzt (22.12.).
- **FD:** auf Inception-Merkmalen statt DINOv2 (13.12.).
- **Nachträglich ergänzt:**
  - Nachprüfung mit 8000 Schritten
  - Zählung der Beinahe-Duplikate
  - Gegenprobe
  - Tests zur Einschätzung
- **Nachbarbezug im Spiel:** als Option eingebaut. Im Forschungsdesign war er nur ein Ausblick, ausgewertet wird er
  nicht.

## 6. Noch offen für die Arbeit

- **Forschungsdesign:**
  - Erledigt (27.12.): Nachprüfung, Beinahe-Duplikate und Gegenprobe nachgetragen.
  - Die Word-Fassungen zusammenführen.
  - Den Text oben angleichen (64×64, Waben, vier Klassen).
- **Mit dem Betreuer klären:**
  - die Verzerrung durch Daten aus einem Diffusionsmodell
  - Share-Alike und die Namensnennung der LPC-Teile
  - laut Nachtrag vom 18.12. die Lizenz von SD 1.5
- **Schreiben:** die KID-Erklärung. Die Abbildungen 1 bis 9 liegen in
  [anhang/Auswertung/abbildungen](../anhang/Auswertung/abbildungen), eine Abbildung zur Einschätzung fehlt noch.
- **Digitaler Anhang:** Erledigt (28.12.): Das Repo ist öffentlich, Messwerte, Laufprotokolle, Abbildungen,
  Einschätzung und Motivzahlen liegen unter [anhang/](../anhang). Die Credits der Packs stehen in
  [anhang_lizenzen_lpc.md](anhang_lizenzen_lpc.md).
