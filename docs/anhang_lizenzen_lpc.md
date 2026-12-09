# Anhang: Herkunft und Lizenzen der Composer-Sprites

Stand 08.12.2026. Gilt für die Composer-Sprites (`data/composed`, als Waben `data/hex`: Wiese, Wald und Feld je 800,
davon 600 Training und 200 Validierung) und für jede Abbildung, die sie oder Ausschnitte daraus zeigt. Die
SDXL-Daten haben eigene Lizenzen (Juggernaut XL, SomeTile, SDXL), siehe Forschungsdesign, Nachtrag vom 08.12.2026.

## Ergebnis der Prüfung

- **Gewählte Lizenz: CC BY-SA 3.0.** Alle Teile stammen aus sieben Packs des Liberated Pixel Cup (LPC) auf
  OpenGameArt (OGA). Jede dieser Pack-Seiten nennt CC-BY-SA 3.0 als Lizenz, meist zusammen mit GPL 3.0 oder GPL 2.0.
  Nennt ein Werk auf OGA mehrere Lizenzen, genügt es, eine davon einzuhalten (OGA-FAQ: „You must follow only one of
  the licenses.“).
- **Keine Teile nur unter GPL.** In den `Attribution.txt` von Terrain Repack, Tiled Terrains und Tile Atlas stehen bei
  Casper Nilsson und Daniel Eddeland „GNU GPL 3.0 or later“, bei Johann Charlot „GNU LGPL Version 3“. Diese Vermerke
  stehen unter der Überschrift „Additional license information“. Es sind also zusätzliche Möglichkeiten, keine
  Einschränkung. Dazu passt, dass der LPC für alle Grafik eine Doppellizenz aus CC BY-SA 3.0 und GPLv3 verlangte
  (lpc.opengameart.org). Die frühere Notiz „einzelne Beiträge nur GPL 3.0+ oder LGPL 3“ (15.10.2026) war eine
  Fehldeutung.
- **Quellen unter CC BY oder CC0** (in Conifers und Trees) stehen im Pack unter CC BY-SA 3.0. Ihre Autoren werden
  unten trotzdem genannt, weil die Pack-Seiten das verlangen.
- **Änderungen:** Die 32×32-Teile sind unverändert. Je 2×2 Teile, beim Feld mit Nutzpflanzen über dem Ackerboden,
  sind zu einem 64×64-Sprite zusammengesetzt. Für die Waben ist alles außerhalb der Wabe durch Magenta ersetzt. Welches
  Sprite welche Teile enthält (Datei und Kachel), steht in `data/composed/manifest.csv`.
- **Share-Alike:** Bearbeitungen, die weitergegeben werden, stehen ebenfalls unter CC BY-SA 3.0. Das betrifft
  Abbildungen in der Arbeit und den Datensatz, falls er veröffentlicht wird. Die Arbeit als Ganzes wird dadurch nicht
  CC BY-SA. Ob ein darauf trainiertes Modell und seine Ausgaben als Bearbeitung zählen, ist rechtlich offen. Die
  Modelle werden nicht veröffentlicht.

## Verwendete Teile

Gezählt über alle 2400 Sprites aus `manifest.csv`. Wiese und Wald bestehen aus genau vier Teilen, ein Feld aus vier
bis acht (Nutzpflanzen über dem Ackerboden).

| Pack | Datei | verschiedene Teile | Verwendungen |
|---|---|---:|---:|
| LPC Base Assets | `tiles/grass.png` | 4 | 429 |
| LPC Base Assets | `tiles/treetop.png` | 4 | 119 |
| [LPC] Terrain Repack | `terrain.png` | 16 | 1 301 |
| Tiled Terrains | `terrain.png` | 2 | 167 |
| LPC Tile Atlas | `terrain_atlas.png` | 35 | 5 098 |
| [LPC] Forest tiles | `forest_tiles.png` | 18 | 1 448 |
| [LPC] Conifers | `conifers.png` | 10 | 322 |
| [LPC] Trees | `trees-green.png` | 81 | 2 610 |

Das Plant Repack wurde geladen, aber nicht verwendet.

## Namensnennung je Pack

Alle Pack-Seiten abgerufen am 08.12.2026. Lizenz jeweils CC BY-SA 3.0,
https://creativecommons.org/licenses/by-sa/3.0/.

### Liberated Pixel Cup (LPC) Base Assets (sprites & map tiles)

- Seite: https://opengameart.org/content/liberated-pixel-cup-lpc-base-assets-sprites-map-tiles
- Verwendet: `grass.png` und `treetop.png`, beide laut `CREDITS.TXT` von **Lanea Zimmerman (Sharm)**. Ihre
  Grafiken stehen zusätzlich unter OGA-BY 3.0.

### [LPC] Terrain Repack, Tiled Terrains und LPC Tile Atlas

Die drei Packs sind Neuanordnungen derselben LPC-Kacheln. Ihre `Attribution.txt` ordnet nicht jede Kachel einem
Autor zu, deshalb werden alle dort genannten Autoren genannt.

- Seiten: https://opengameart.org/content/lpc-terrain-repack (neu angeordnet von William.Thompsonj),
  https://opengameart.org/content/tiled-terrains und https://opengameart.org/content/lpc-tile-atlas (beide
  eingestellt von adrix89)
- LPC-Teilnehmer: **Casper Nilsson**, **Daniel Eddeland**, **Johann Charlot**, **Skyler Robert Colladay**
- Base Assets: **Lanea Zimmerman (Sharm)**, **Stephen Challener (Redshrike)**, **Charles Sanchez (CharlesGabriel)**,
  **Manuel Riecke (MrBeast)**, **Daniel Armstrong (HughSpectrum)**
- Nur in Tiled Terrains zusätzlich: **Matthew Nash** (Straße), **Nushio** (Schnee und Eis umgefärbt),
  **William.Thompsonj** (Sand und Erde umgefärbt), **Adrix89** (Schnee umgefärbt)

### [LPC] Forest tiles

- Seite: https://opengameart.org/content/lpc-forest-tiles, von **Reemax**
- Laut `credits.txt` beruhen die Teile auf Grafiken von **Lanea Zimmerman (Sharm)**, **Hyptosis**,
  **Tuomo Untinen**, **Johann Charlot**, **Manuel Riecke (MrBeast)** und **William Thompson**.

### [LPC] Conifers

- Seite: https://opengameart.org/content/lpc-conifers, von **bluecarrot16**
- Die Seite verlangt, alle Autoren aus `CREDITS-conifers.txt` zu nennen und auf die Seite zu verlinken:

„[LPC] Conifer Trees Pack“ by bluecarrot16, b_o, Lanea Zimmerman (Sharm), Johann Charlot, Yar, Jetrel, Zabin,
Hyptosis, Surt, and KnoblePersona. CC-BY-SA 3.0 / GPL 2.0 / GPL 3.0. Enthaltene Quellen:

| Quelle | Autor | Lizenz | Link |
|---|---|---|---|
| Pine Tree Tiles | b_o | CC-BY-SA 3.0 / GPL 2.0 | https://opengameart.org/content/pine-tree-tiles |
| Liberated Pixel Cup (LPC) Base Assets | Lanea Zimmerman (Sharm) | CC-BY-SA 3.0 / CC-BY 3.0 / GPL 3.0 | https://opengameart.org/content/liberated-pixel-cup-lpc-base-assets-sprites-map-tiles |
| Shoot'em up graphic kit | Johann Charlot | CC-BY-SA 3.0 / GPL 3.0 | https://opengameart.org/content/shootem-up-graphic-kit |
| Isometric 64x64 Outside Tileset | Yar | CC-BY 3.0 | https://opengameart.org/content/isometric-64x64-outside-tileset |
| Lots of trees and plants from OGA (DB32) tilesets pack 1 | Jetrel, Zabin, Hyptosis, Surt | CC0 | https://opengameart.org/content/lots-of-trees-and-plants-from-oga-db32-tilesets-pack-1 |
| Pine Tree Pack | KnoblePersona | CC-BY 3.0 | https://opengameart.org/content/pine-tree-pack |

### [LPC] Trees

- Seite: https://opengameart.org/content/lpc-trees, von **bluecarrot16**
- Die Seite verlangt, alle Autoren aus `CREDITS-trees.txt` zu nennen und auf die Seite zu verlinken:

„[LPC] Trees Mega-Pack“ by bluecarrot16, Jetrel, Zabin, Hyptosis, Surt, Buch, Johann Charlot, Stephen Challener and
the Open Surge team (http://opensnc.sourceforge.net), Gaurav Munjal, Ivan Voirol (Silver IV), Guido Bos, Yar, Paulina
Riva (PauR), William.Thompsonj, Casper Nilsson, Hyptosis, ansimuz, qubodup, Bart K., Blarumyrran, Lanea Zimmerman
(Sharm), Leonard Pabin, Chris Phillips, Barbara Rivera, and Talosaurus. CC-BY-SA 3.0. Enthaltene Quellen:

| Quelle | Autor | Lizenz | Link |
|---|---|---|---|
| Lots of trees and plants from OGA (DB32) tilesets pack 1 | Jetrel, Zabin, Hyptosis, Surt | CC0 | https://opengameart.org/content/lots-of-trees-and-plants-from-oga-db32-tilesets-pack-1 |
| The Field of the Floating Islands | Buch | CC0 | https://opengameart.org/content/the-field-of-the-floating-islands |
| Outdoor tiles, again | Buch | CC-BY 2.0 | https://opengameart.org/content/outdoor-tiles-again |
| Shoot'em up graphic kit | Johann Charlot | CC-BY-SA 3.0 / GPL 3.0 | https://opengameart.org/content/shootem-up-graphic-kit |
| 32x32 (and 16x16) RPG Tiles--Forest and some Interior Tiles | Stephen Challener and the Open Surge team, commissioned by Gaurav Munjal | CC-BY 3.0 | https://opengameart.org/content/32x32-and-16x16-rpg-tiles-forest-and-some-interior-tiles |
| Orthographic outdoor tiles | Buch | CC0 | https://opengameart.org/content/orthographic-outdoor-tiles |
| Basic map 32x32 by Silver IV | Ivan Voirol (Silver IV) | CC-BY 3.0 / GPL 3.0 / GPL 2.0 | https://opengameart.org/content/basic-map-32x32-by-silver-iv |
| old frogatto tile art | Guido Bos | CC0 | https://opengameart.org/content/old-frogatto-tile-art |
| Generic Platformer Tiles | surt | CC0 | http://opengameart.org/content/generic-platformer-tiles |
| Isometric 64x64 Outside Tileset | Yar | CC-BY 3.0 | https://opengameart.org/content/isometric-64x64-outside-tileset |
| Nature tileset | Paulina Riva (PauR) | CC-BY 3.0 | https://opengameart.org/content/nature-tileset |
| [LPC] Tree Recolors | William.Thompsonj | CC-BY-SA 3.0 / GPL 3.0 | https://opengameart.org/content/lpc-tree-recolors |
| LPC C.Nilsson | Casper Nilsson | CC-BY-SA 3.0 / GPL 3.0 | https://opengameart.org/content/lpc-cnilsson |
| Lots of Hyptosis' tiles organized! | Hyptosis | CC-BY 3.0 | https://opengameart.org/content/lots-of-hyptosis-tiles-organized |
| Trees & Bushes | ansimuz | CC0 | http://opengameart.org/content/trees-bushes |
| OGA Community Tileset: Nature | qubodup, Bart K., Blarumyrran | GPL 2.0 / GPL 3.0 / CC-BY-SA 3.0 | https://opengameart.org/content/oga-community-tileset-nature |
| Liberated Pixel Cup (LPC) Base Assets | Lanea Zimmerman (Sharm) | CC-BY-SA 3.0 / CC-BY 3.0 / GPL 3.0 | https://opengameart.org/content/liberated-pixel-cup-lpc-base-assets-sprites-map-tiles |
| Whispers of Avalon: Grassland Tileset | Leonard Pabin | CC-BY 3.0 / GPL 3.0 / GPL 2.0 | https://opengameart.org/content/whispers-of-avalon-grassland-tileset |
| Team River Fox | Chris Phillips, Barbara Rivera | CC-BY-SA 3.0 / GPL 3.0 | https://opengameart.org/content/team-river-fox |
| Concept Art for LPC Entry | Barbara Rivera | CC-BY-SA 3.0 / GPL 3.0 | https://opengameart.org/content/concept-art-for-lpc-entry |
| Old Eastern Themed Building Tiles + Tree | Talosaurus | CC0 | https://opengameart.org/content/old-eastern-themed-building-tiles-tree |

## Vorschlag für Bildunterschriften

> Sprites zusammengesetzt aus Grafiken des Liberated Pixel Cup (OpenGameArt), Autoren siehe Anhang „Herkunft und
> Lizenzen der Composer-Sprites“. Lizenz: CC BY-SA 3.0.

Bei Abbildungen, die nur SDXL-Sprites oder Ausgaben der Modelle zeigen, gilt das nicht.

## Belege

- OpenGameArt, FAQ, Frage „Some artists have multiple licenses listed …“, https://opengameart.org/content/faq,
  abgerufen am 08.12.2026
- Liberated Pixel Cup, „The artwork“, https://lpc.opengameart.org/, abgerufen am 08.12.2026
- Pack-Seiten wie oben, Lizenzfelder und Hinweise zur Namensnennung abgerufen am 08.12.2026
- Credits-Dateien in den Packs: `data/raw/<pack>/…` (Stand des Downloads vom 15.10.2026, Prüfsummen in
  `configs/sources.yaml`)
