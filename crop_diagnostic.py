"""Full page vs. tiles: is CHURRO failing because the page is too big/dense, or because it cannot read the characters?

No annotation needed. Each page is run (1) whole, as in the baseline, and (2) cut into an
R x C grid of overlapping tiles. Tile outputs are scored with ORDER-FREE metrics against the
full-page gold, because a tile's text is a subset of the page text:

  ngram4_precision  : of the 4-character sequences the model wrote, how many really exist on the page
                      (low = hallucination / misreading; valid per tile)
  char_f1, ngram4_recall : pooled over all tiles of a page vs. the page gold (coverage)
  dup_line_frac     : how much of the output is repeated lines

Reading: tiles >> full page  -> layout/resolution is the bottleneck (synthesis + page-level training helps)
         tiles ~ full page, both low -> character recognition itself is the bottleneck

Needs a running OpenAI-compatible server with CHURRO (vLLM), see README.

  python crop_diagnostic.py --pages data/real/dev --grid 2x2 3x3 --server http://localhost:8000/v1
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import io
import json
import os
import statistics
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import churro_eval as E

# Prompt used by the released CHURRO checkpoint (typo is original; keep it identical to the baseline).
SYSTEM_PROMPT = "Transcribe the entiretly of this historical documents to XML format."


def encode(img: Image.Image, max_side=2500) -> str:
    """Same transport as the baseline: max side 2500 px, LANCZOS, JPEG q95, RGB."""
    img = img.convert("RGB")
    s = max_side / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def call(server, model, img, max_tokens, temperature, timeout=1800) -> str:
    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image_url",
                                          "image_url": {"url": "data:image/jpeg;base64," + encode(img)}}]},
        ],
    }
    req = urllib.request.Request(server.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def tiles(img: Image.Image, rows: int, cols: int, overlap=0.06):
    """Yield (r, c, crop). Order: top row first; inside a row, right to left (vertical-text order)."""
    W, H = img.size
    tw, th = W / cols, H / rows
    ox, oy = tw * overlap, th * overlap
    for r in range(rows):
        for c in reversed(range(cols)):
            box = (max(0, int(c * tw - ox)), max(0, int(r * th - oy)),
                   min(W, int((c + 1) * tw + ox)), min(H, int((r + 1) * th + oy)))
            yield r, c, img.crop(box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="dir with <id>.jpg + <id>.xml (gold)")
    ap.add_argument("--grid", nargs="*", default=["2x2", "3x3"], help="tile grids, e.g. 2x2 3x3; pass --grid with nothing for full pages only")
    ap.add_argument("--server", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="churro")
    ap.add_argument("--max_tokens", type=int, default=20000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="only first N pages (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/crop_diagnostic")
    a = ap.parse_args()

    # only images that have a gold .xml next to them (skips *_debug.jpg etc.)
    pages = sorted(p for p in glob.glob(os.path.join(a.pages, "*.jpg")) if os.path.exists(p[:-4] + ".xml"))
    if a.limit:
        pages = pages[:a.limit]
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)

    # ---- build jobs (cached: rerunning the script skips finished requests)
    jobs = []
    for p in pages:
        pid = os.path.splitext(os.path.basename(p))[0]
        jobs.append((pid, "full", None, p))
        for g in a.grid:
            R, C = map(int, g.lower().split("x"))
            for r, c, _ in tiles(Image.open(p), R, C):
                jobs.append((pid, g, (r, c), p))

    def run(job):
        pid, mode, rc, path = job
        name = f"{pid}__{mode}" + (f"__r{rc[0]}c{rc[1]}" if rc else "") + ".xml"
        fp = os.path.join(a.out, "raw", name)
        if os.path.exists(fp):
            return
        img = Image.open(path)
        if rc:
            R, C = map(int, mode.split("x"))
            img = dict(((r, c), t) for r, c, t in tiles(img, R, C))[rc]
        out = call(a.server, a.model, img, a.max_tokens, a.temperature)
        open(fp, "w", encoding="utf-8").write(out)

    print(f"{len(pages)} pages, {len(jobs)} requests")
    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(run, jobs), 1):
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done")

    # ---- score
    rows = []
    for p in pages:
        pid = os.path.splitext(os.path.basename(p))[0]
        gold_xml = open(os.path.join(a.pages, pid + ".xml"), encoding="utf-8").read()
        gold = E.flat_text(gold_xml)
        full_xml = open(os.path.join(a.out, "raw", f"{pid}__full.xml"), encoding="utf-8").read()
        s = E.score(full_xml, gold_xml)
        rows.append({"page": pid, "mode": "full", **{k: round(v, 4) for k, v in s.items()}})
        for g in a.grid:
            R, C = map(int, g.split("x"))
            tile_xmls = [open(os.path.join(a.out, "raw", f"{pid}__{g}__r{r}c{c}.xml"), encoding="utf-8").read()
                         for r, c, _ in tiles(Image.open(p), R, C)]
            tile_lines = [l for x in tile_xmls for l in E.xml_to_lines(x)]
            pooled = E.normalize("\n".join(tile_lines))
            per_tile_prec = [E.ngram_pr(E.flat_text(x), gold)[0] for x in tile_xmls if E.flat_text(x)]
            np_, nr = E.ngram_pr(pooled, gold)
            rows.append({"page": pid, "mode": g,
                         "nls": "",  # not meaningful: tile order + overlap differ from gold order
                         "char_f1": round(E.char_f1(pooled, gold), 4),
                         "ngram4_precision": round(statistics.mean(per_tile_prec), 4) if per_tile_prec else 0.0,
                         "ngram4_recall": round(nr, 4),
                         "dup_line_frac": round(E.dup_line_frac(tile_lines), 4),
                         "repetition": round(statistics.mean(E.has_long_repetition(E.flat_text(x)) for x in tile_xmls), 4),
                         "complete_xml": round(statistics.mean(E.parses(x) for x in tile_xmls), 4),
                         "pred_chars": len(pooled.replace(" ", "")),
                         "gold_chars": len(gold.replace(" ", ""))})

    keys = list(rows[0].keys())
    with open(os.path.join(a.out, "per_page.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    print("\nmean over pages (higher is better except dup_line_frac / repetition):")
    cols = ["nls", "char_f1", "ngram4_precision", "ngram4_recall", "dup_line_frac", "complete_xml"]
    print(f"{'mode':8s}" + "".join(f"{c:>18s}" for c in cols))
    summary = {}
    for mode in ["full"] + a.grid:
        sel = [r for r in rows if r["mode"] == mode]
        vals = {c: (statistics.mean(float(r[c]) for r in sel) if sel and sel[0][c] != "" else None) for c in cols}
        summary[mode] = vals
        print(f"{mode:8s}" + "".join(f"{'-':>18s}" if v is None else f"{v * 100:17.2f}%" for v in vals.values()))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"\nper-page table: {a.out}/per_page.csv   raw outputs: {a.out}/raw/")


if __name__ == "__main__":
    main()
