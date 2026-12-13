"""Persönliche Einschätzung (statt Nutzerstudie): Kacheln blind bewerten und auswerten.

Aufruf:
    rating-sheet make --runs gan-sdxl-003 lora-sdxl-003          Bewertungsbogen nach outputs/bewertung/<Datum>/
    rating-sheet make --runs gan-a lora-b --per-class 20 --real data/sdxl3_hex/val --name final
    rating-sheet score --sheet outputs/bewertung/final --answers bewertung.csv

`make` zieht je Quelle und Klasse zufällig Kacheln (die echten aus dem Validierungsset, die erzeugten aus dem neuesten
Snapshot des Laufs, Ordner snap/), mischt alle und nummeriert sie neu. Es entstehen:
    bogen.html       eine Datei mit allen Bildern zum Bewerten im Browser (Herkunft nicht sichtbar)
    schluessel.csv   Nummer -> Quelle, Lauf, Klasse, Datei. Vor dem Bewerten nicht öffnen.
Im Bogen bewertest du jede Kachel nach den Kriterien mit 1 bis 5 (Tasten 1-5, Pfeiltasten blättern). Der Stand bleibt
im Browser gespeichert, „Ergebnisse herunterladen“ schreibt bewertung.csv. `score` führt sie mit dem Schlüssel zusammen
und zeigt den Mittelwert je Quelle, Kriterium und Klasse (dazu bewertung_auswertung.csv neben dem Bogen).
"""

import argparse
import base64
import io
import json
import random
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image

from spritegen.training.runner import RunDir
from spritegen.utils.paths import PROJECT_ROOT, project_path, runs_dir

CRITERIA = [
    ("pixelart", "Sieht aus wie Pixel-Art", "sauberes Raster, klare Flächen, keine Unschärfe"),
    ("erkennbar", "Klasse sofort erkennbar", "passt zur angegebenen Kartenart"),
    ("spiel", "Würde ich im Spiel verwenden", "Gesamteindruck als Karte in DorfGen"),
]
BACKGROUND = (255, 0, 255)  # Hintergrund außerhalb der Wabe (data.yaml)
SCALE = 6  # Kacheln im Bogen pixelgenau vergrößert (64 px -> 384 px)


def newest_snap(run: RunDir) -> Path:
    found = sorted(p for p in (run.path / "generated").glob("step_*") if (p / "snap").is_dir())
    if not found:
        raise FileNotFoundError(f"{run.path.name} hat keine erzeugten Sprites, zuerst `generate --run {run.path.name}`")
    return found[-1] / "snap"


def collect(sources: dict[str, Path], classes: list[str], per_class: int, seed: int) -> list[dict]:
    """Zufällige Kacheln je Quelle und Klasse, gemischt und neu nummeriert."""
    rng = random.Random(seed)
    items = []
    for source, folder in sources.items():
        for cls in classes:
            files = sorted((folder / cls).glob("*.png"))
            if len(files) < per_class:
                raise ValueError(f"{folder / cls} hat nur {len(files)} Kacheln, gebraucht {per_class}")
            items += [{"quelle": source, "klasse": cls, "datei": str(p)} for p in rng.sample(files, per_class)]
    rng.shuffle(items)
    for number, item in enumerate(items, 1):
        item["nr"] = number
    return items


def image_uri(path: str, scale: int = SCALE) -> str:
    image = Image.open(path).convert("RGBA")
    image.putdata([(0, 0, 0, 0) if px[:3] == BACKGROUND else px for px in image.getdata()])  # Magenta um die Wabe weg
    image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render_html(items: list[dict], name: str) -> str:
    tiles = [{"nr": it["nr"], "klasse": it["klasse"], "bild": image_uri(it["datei"])} for it in items]
    criteria = [{"key": k, "label": label, "hint": hint} for k, label, hint in CRITERIA]
    return HTML.replace("__NAME__", name).replace("__TILES__", json.dumps(tiles)).replace("__CRITERIA__", json.dumps(criteria, ensure_ascii=False))


def make(runs: list[str], real: Path | None, classes: list[str], per_class: int, out: Path, seed: int, root: Path) -> Path:
    sources = {"echt": real} if real else {}
    for name in runs:
        sources[name] = newest_snap(RunDir(root / name))
    items = collect(sources, classes, per_class, seed)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(items)[["nr", "quelle", "klasse", "datei"]].to_csv(out / "schluessel.csv", index=False)
    (out / "bogen.html").write_text(render_html(items, out.name), encoding="utf-8")
    return out


def score(sheet: Path, answers: Path) -> pd.DataFrame:
    key = pd.read_csv(sheet / "schluessel.csv")
    rated = pd.read_csv(answers)
    merged = key.merge(rated, on="nr", how="inner")
    long = merged.melt(id_vars=["nr", "quelle", "klasse"], value_vars=[k for k, _, _ in CRITERIA if k in merged],
                       var_name="kriterium", value_name="note").dropna(subset=["note"])
    per_class = long.groupby(["quelle", "kriterium", "klasse"])["note"].agg(n="count", mittel="mean", sd="std").reset_index()
    overall = long.groupby(["quelle", "kriterium"])["note"].agg(n="count", mittel="mean", sd="std").reset_index().assign(klasse="alle")
    return pd.concat([overall, per_class], ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    mk = sub.add_parser("make", help="Bewertungsbogen erzeugen")
    mk.add_argument("--runs", nargs="+", required=True, help="Läufe, deren neueste Sprites bewertet werden")
    mk.add_argument("--real", type=Path, default=Path("data/sdxl3_hex/val"), help="echte Kacheln zum Vergleich, 'none' ohne")
    mk.add_argument("--classes", nargs="+", default=["wiese", "wald", "feld", "haus"])
    mk.add_argument("--per-class", type=int, default=20, help="Kacheln je Quelle und Klasse")
    mk.add_argument("--seed", type=int, default=0)
    mk.add_argument("--name", help="Ordnername unter outputs/bewertung, Standard das Datum")
    mk.add_argument("--runs-dir", type=Path)
    sc = sub.add_parser("score", help="Bewertung auswerten")
    sc.add_argument("--sheet", type=Path, required=True, help="Ordner des Bogens (mit schluessel.csv)")
    sc.add_argument("--answers", type=Path, help="heruntergeladene bewertung.csv, Standard im Ordner des Bogens")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")

    if args.command == "make":
        real = None if str(args.real).lower() == "none" else project_path(args.real)
        out = PROJECT_ROOT / "outputs" / "bewertung" / (args.name or date.today().isoformat())
        try:
            make(args.runs, real, args.classes, args.per_class, out, args.seed, args.runs_dir or runs_dir())
        except (FileNotFoundError, ValueError) as error:
            print(f"FEHLER {error}", file=sys.stderr)
            return 2
        total = args.per_class * len(args.classes) * (len(args.runs) + (real is not None))
        print(f"{total} Kacheln, Bogen: {out / 'bogen.html'}\nSchlüssel (nicht vorher ansehen): {out / 'schluessel.csv'}")
        return 0

    answers = args.answers or args.sheet / "bewertung.csv"
    if not answers.is_file():
        print(f"FEHLER {answers} fehlt: im Bogen „Ergebnisse herunterladen“ und die Datei in den Ordner legen", file=sys.stderr)
        return 2
    table = score(args.sheet, answers)
    table.to_csv(args.sheet / "bewertung_auswertung.csv", index=False)
    overall = table[table["klasse"] == "alle"].pivot(index="quelle", columns="kriterium", values="mittel")
    print("Mittlere Note (1 bis 5) je Quelle und Kriterium:")
    print(overall.round(2).to_string())
    print(f"\nJe Klasse: {args.sheet / 'bewertung_auswertung.csv'}")
    return 0


HTML = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kachelbewertung __NAME__</title>
<style>
:root{--bg:#f6f4ee;--fg:#1d1c19;--muted:#6d6a61;--card:#fffdf7;--line:#ddd8cb;--accent:#2f6f4e;--accent-fg:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#191a17;--fg:#ecebe4;--muted:#a19e94;--card:#23241f;--line:#3a3b34;--accent:#6fbf8f;--accent-fg:#10140f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 48px}
header{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:baseline;justify-content:space-between}
h1{font-size:20px;margin:0}.muted{color:var(--muted);font-size:13px}
.bar{height:6px;background:var(--line);border-radius:3px;margin:12px 0 20px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--accent);width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px;display:grid;grid-template-columns:auto 1fr;gap:24px;align-items:start}
@media (max-width:700px){.card{grid-template-columns:1fr}}
.tile{background:repeating-conic-gradient(var(--line) 0 25%,transparent 0 50%) 0 0/24px 24px;border-radius:6px;padding:8px;justify-self:center}
.tile img{display:block;width:384px;max-width:100%;image-rendering:pixelated}
.meta{font-size:13px;color:var(--muted);margin-bottom:12px}.meta b{color:var(--fg);font-size:16px}
.crit{margin-bottom:14px}.crit .label{font-weight:600}.crit .hint{font-size:12px;color:var(--muted)}
.crit.active .label::before{content:"▸ ";color:var(--accent)}
.scale{display:flex;gap:6px;margin-top:6px}.scale button{width:42px;height:36px;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:6px;font-size:15px;cursor:pointer}
.scale button.on{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
nav{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}nav button{padding:8px 14px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
nav button.primary{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
.help{margin-top:22px;font-size:13px;color:var(--muted)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
</style></head><body><main>
<header><h1>Kachelbewertung</h1><span class="muted" id="count"></span></header>
<div class="bar"><i id="progress"></i></div>
<div class="card"><div class="tile"><img id="img" alt="Kachel"></div><div>
<div class="meta">Kachel <b id="nr"></b> · Kartenart <b id="cls"></b></div><div id="crits"></div></div></div>
<nav><button id="prev">← zurück</button><button id="next">weiter →</button><button id="open">nächste offene</button>
<button class="primary" id="save">Ergebnisse herunterladen</button></nav>
<p class="help">Noten 1 (schlecht) bis 5 (sehr gut). Tasten: <kbd>1</kbd>–<kbd>5</kbd> bewertet das markierte Kriterium und springt weiter,
<kbd>←</kbd> <kbd>→</kbd> blättern. Der Stand wird im Browser gespeichert. Herkunft der Kacheln steht nur in schluessel.csv.</p>
</main><script>
const TILES=__TILES__, CRITERIA=__CRITERIA__, STORE="bewertung-__NAME__";
let marks={};try{marks=JSON.parse(localStorage.getItem(STORE)||"{}")}catch(e){}
let pos=0, active=0;
const $=id=>document.getElementById(id);
function persist(){try{localStorage.setItem(STORE,JSON.stringify(marks))}catch(e){}}
function done(t){const m=marks[t.nr]||{};return CRITERIA.every(c=>m[c.key])}
function render(){const t=TILES[pos],m=marks[t.nr]||{};$("img").src=t.bild;$("nr").textContent=t.nr;$("cls").textContent=t.klasse;
 const n=TILES.filter(done).length;$("count").textContent=n+" von "+TILES.length+" fertig";$("progress").style.width=(100*n/TILES.length)+"%";
 $("crits").innerHTML="";CRITERIA.forEach((c,i)=>{const d=document.createElement("div");d.className="crit"+(i===active?" active":"");
  d.innerHTML='<div class="label">'+c.label+'</div><div class="hint">'+c.hint+'</div>';const s=document.createElement("div");s.className="scale";
  for(let v=1;v<=5;v++){const b=document.createElement("button");b.textContent=v;if(m[c.key]===v)b.className="on";b.onclick=()=>rate(i,v);s.appendChild(b)}
  d.appendChild(s);$("crits").appendChild(d)})}
function rate(i,v){const t=TILES[pos];marks[t.nr]=Object.assign(marks[t.nr]||{},{[CRITERIA[i].key]:v});persist();
 if(i<CRITERIA.length-1){active=i+1}else{active=0;if(pos<TILES.length-1)pos++}render()}
function go(d){pos=Math.max(0,Math.min(TILES.length-1,pos+d));active=0;render()}
$("prev").onclick=()=>go(-1);$("next").onclick=()=>go(1);
$("open").onclick=()=>{const i=TILES.findIndex(t=>!done(t));if(i>=0){pos=i;active=0;render()}};
$("save").onclick=()=>{const rows=["nr,"+CRITERIA.map(c=>c.key).join(",")];TILES.forEach(t=>{const m=marks[t.nr]||{};rows.push(t.nr+","+CRITERIA.map(c=>m[c.key]||"").join(","))});
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}));a.download="bewertung.csv";a.click()};
document.addEventListener("keydown",e=>{if(e.key>="1"&&e.key<="5")rate(active,+e.key);else if(e.key==="ArrowRight")go(1);else if(e.key==="ArrowLeft")go(-1)});
const first=TILES.findIndex(t=>!done(t));pos=first<0?0:first;render();
</script></body></html>
"""


if __name__ == "__main__":
    sys.exit(main())
