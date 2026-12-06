"""Blocks at their enlarged size vs. blocks shrunk to whole-page size.

Question: when the pipeline cuts a spread into blocks and CHURRO reads them one at a time,
how much of the gain comes from the characters being larger, and how much from reading a
short piece instead of a whole page?

Design (one thing changes: the size of the crop the model sees):
  * Same spreads (dev), same boxes and same block order (from the pipeline's per-spread JSONs),
    same model (original CHURRO), same prompt, temperature 0.
  * Each block is read at several scales of its native crop:
        2.0   the pipeline's setting (crop enlarged twofold)
        1.0   native pixels
        0.5   half of native (a point on the size curve below whole-page size)
        page  the size the block has when the WHOLE spread is given to the model.
              This scale is measured, not assumed: the script sends each whole spread once with
              max_tokens=1 and reads how many image tokens the server used for it.
  * Block outputs are joined in the pipeline's order and scored against the page gold.
  * The whole spread is also read in one pass (baseline settings) and scored the same way, so
    three numbers line up:  whole spread  ->  blocks at whole-page size  ->  blocks enlarged 2x.
    The first step is the effect of splitting at the same character size; the second is the
    effect of character size.

Reading the result:
  score(page) far below score(2.0)  -> character size explains most of the gain from splitting
  score(page) close to score(2.0)   -> reading short pieces is what matters, not size

Needs a running OpenAI-compatible server with CHURRO (vLLM), as in crop_diagnostic.py, and
  --pages  dir with <id>.jpg + <id>.xml of the real dev pages (prepare_data.py real --split dev)
  --boxes  dir with the pipeline's per-spread JSONs (boxes, program_order, gold_order)

  python block_resolution.py --pages data/real/dev --boxes dev_boxes --limit 2     # try 2 spreads
  python block_resolution.py --pages data/real/dev --boxes dev_boxes               # all
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import io
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import churro_eval as E
from crop_diagnostic import SYSTEM_PROMPT

PATCH = 28            # Qwen2.5-VL: one image token covers a 28x28 pixel area after merging
MIN_PIXELS = 4 * PATCH * PATCH        # do not let the server enlarge small crops
MAX_PIXELS = 4_014_080                # same cap as the pipeline's block reader
Image.MAX_IMAGE_PIXELS = None


def b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def call(server, model, img, max_tokens, mm_kwargs=None, timeout=1800):
    """Returns (text, prompt_tokens). mm_kwargs go to the image processor (vLLM extra field)."""
    body = {
        "model": model, "temperature": 0.0, "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image_url",
                                          "image_url": {"url": "data:image/png;base64," + b64(img)}}]},
        ],
    }
    if mm_kwargs:
        body["mm_processor_kwargs"] = mm_kwargs
    req = urllib.request.Request(server.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.load(r)
            break
        except Exception as e:       # the server can fail under memory pressure; wait and try again
            detail = e.read().decode("utf-8", "replace")[:300] if hasattr(e, "read") else ""
            print(f"  request failed ({e}) {detail} -- try {attempt + 1} of 3", flush=True)
            if attempt == 2:
                raise
            time.sleep(float(os.environ.get("RETRY_WAIT", 15)) * (attempt + 1))
    ch = d["choices"][0]
    return ch["message"]["content"] or "", d.get("usage", {}).get("prompt_tokens", 0), ch.get("finish_reason", "")


def dump(obj, fp):
    """Write to a temporary name first so an interrupted run never leaves half a file."""
    with open(fp + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(fp + ".tmp", fp)


def server_alive(server):
    try:
        urllib.request.urlopen(server.rstrip("/") + "/models", timeout=20)
        return True
    except Exception:
        return False


def whole_page_transport(img: Image.Image, max_side=2500) -> Image.Image:
    """What the baseline sends for a whole spread: longest side at most 2500 px."""
    s = max_side / max(img.size)
    return img if s >= 1 else img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)


def scaled(img: Image.Image, s: float) -> Image.Image:
    w, h = max(PATCH, round(img.width * s)), max(PATCH, round(img.height * s))
    return img if (w, h) == img.size else img.resize((w, h), Image.LANCZOS)


def find_image(pages_dir: str, spread_id: str) -> str | None:
    """Match a pipeline spread id (jb_0130_1920-04-06_0002to0003) to a downloaded dev page."""
    stems = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(pages_dir, "*.jpg"))
             if os.path.exists(p[:-4] + ".xml")}
    key = re.sub(r"[^0-9a-z]", "", spread_id.lower())
    hits = [p for s, p in stems.items() if key in re.sub(r"[^0-9a-z]", "", s.lower())]
    if len(hits) != 1:
        m = re.match(r"jb_(\d+)_(\d{4}-\d{2}-\d{2})_(\d+)to(\d+)", spread_id)
        if m:
            seq, date, a, b = m.groups()
            want = [date.replace("-", ""), a, b]
            hits = [p for s, p in stems.items() if all(w in re.sub(r"[^0-9]", "", s) for w in want)]
    return hits[0] if len(hits) == 1 else None


def han(text: str) -> str:
    return "".join(c for c in text if "㐀" <= c <= "鿿" or "豈" <= c <= "﫿")


def bag(pred: str, gold: str):
    p, g = Counter(han(pred)), Counter(han(gold))
    ov = sum((p & g).values())
    return (ov / sum(g.values()) if g else 0.0), (ov / sum(p.values()) if p else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--scales", nargs="*", default=["2.0", "1.0", "page", "0.5"])
    ap.add_argument("--server", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="churro")
    ap.add_argument("--max_tokens", type=int, default=1536, help="per block; a block rarely needs more than a few hundred")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first N spreads (0 = all)")
    ap.add_argument("--whole_max_tokens", type=int, default=20000, help="0 = skip the whole-spread reading")
    ap.add_argument("--out", default="results/block_resolution")
    a = ap.parse_args()
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)

    spreads = []
    for f in sorted(glob.glob(os.path.join(a.boxes, "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        if "boxes" not in d:
            continue
        img = find_image(a.pages, d["spread_id"])
        if img is None:
            print(f"!! no unique dev image found for {d['spread_id']}; skipped. "
                  f"Files in {a.pages} look like: {sorted(os.listdir(a.pages))[:3]}")
            continue
        spreads.append((d, img))
    if a.limit:
        spreads = spreads[:a.limit]
    assert spreads, "no spread could be matched to an image; see the messages above"
    print(f"{len(spreads)} spreads matched")

    # ---- 1. measure how large the whole spread is when the model reads it whole
    #         (text tokens of the prompt are measured with a 28x28 image and subtracted)
    _, base, _ = call(a.server, a.model, Image.new("RGB", (PATCH * 2, PATCH * 2), "white"), 1,
                   {"min_pixels": MIN_PIXELS})
    overhead = base - 4
    page_scale = {}
    for d, path in spreads:
        fp = os.path.join(raw, d["spread_id"] + "__pagescale.json")
        if not os.path.exists(fp):
            img = Image.open(path)
            sent = whole_page_transport(img)
            _, ptok, _ = call(a.server, a.model, sent, 1)       # default processor limits, as in the baseline
            seen = max(1, ptok - overhead) * PATCH * PATCH   # pixels the model actually worked with
            s = min(1.0, math.sqrt(seen / (img.width * img.height)))
            dump({"native_wh": img.size, "sent_wh": sent.size, "image_tokens": ptok - overhead, "scale": s}, fp)
        page_scale[d["spread_id"]] = json.load(open(fp))["scale"]
    print("whole-page scale per spread: min %.2f  mean %.2f  max %.2f"
          % (min(page_scale.values()), statistics.mean(page_scale.values()), max(page_scale.values())))

    # ---- 2. read every block at every scale (cached; rerunning skips finished requests)
    jobs = [(d["spread_id"], path, b, sc) for d, path in spreads for b in d["boxes"] for sc in a.scales]

    def run(job):
        sid, path, b, sc = job
        fp = os.path.join(raw, f"{b['box_id']}__{sc}.json")
        if os.path.exists(fp):
            return
        s = page_scale[sid] if sc == "page" else float(sc)
        if sc == "page" and abs(s - 1.0) < 0.03 and "1.0" in a.scales:
            return          # same picture as the native crop: reuse that result when scoring
        x0, y0, x1, y1 = [int(round(v)) for v in b["box_native_xyxy"]]
        crop = scaled(Image.open(path).crop((x0, y0, x1, y1)), s)
        text, ptok, fin = call(a.server, a.model, crop, a.max_tokens,
                               {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS})
        dump({"text": text, "finish": fin, "scale": s, "sent_wh": crop.size, "image_tokens": ptok - overhead}, fp)

    failed = []

    def tolerant(fn):
        """One bad request must not stop the run. If the server itself is gone, stop with exit code 3
        (finished requests are on disk; start the server again and rerun)."""
        def g(item):
            try:
                fn(item)
            except Exception as e:
                if not server_alive(a.server):
                    print("!! the CHURRO server is not answering; stopping. Restart it and rerun.", flush=True)
                    log = "/content/vllm.log"
                    if os.path.exists(log):
                        print("---- last lines of the server log ----\n"
                              + open(log, errors="replace").read()[-2000:], flush=True)
                    os._exit(3)
                failed.append(str(e))
        return g

    print(f"{len(jobs)} block requests", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(tolerant(run), jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done", flush=True)

    # ---- 2b. read each whole spread in one pass, as the baseline does (long outputs; cached).
    #          After the blocks, so the main table does not depend on it.
    def run_whole(item):
        d, path = item
        fp = os.path.join(raw, d["spread_id"] + "__whole.json")
        if os.path.exists(fp):
            return
        text, _, fin = call(a.server, a.model, whole_page_transport(Image.open(path)), a.whole_max_tokens)
        dump({"text": text, "finish": fin}, fp)

    if a.whole_max_tokens:
        print(f"{len(spreads)} whole-spread requests", flush=True)
        with ThreadPoolExecutor(min(a.workers, 2)) as ex:   # whole spreads are large: more at once can exhaust GPU memory
            for i, _ in enumerate(ex.map(tolerant(run_whole), spreads), 1):
                print(f"  whole spread {i}/{len(spreads)} done", flush=True)

    # ---- 3. score
    rows, check = [], {sc: [] for sc in a.scales}
    limit_hits = {sc: [0, 0] for sc in a.scales}
    missing_blocks, missing_whole = 0, 0
    for d, path in spreads:
        gold = E.flat_text(open(path[:-4] + ".xml", encoding="utf-8").read())
        by_prog = sorted(d["boxes"], key=lambda b: b["program_order"])
        by_gold = sorted(d["boxes"], key=lambda b: (b["gold_order"] is None, b["gold_order"] or 0, b["program_order"]))
        variants = {sc: {} for sc in a.scales}
        for sc in a.scales:
            for b in d["boxes"]:
                fp = os.path.join(raw, f"{b['box_id']}__{sc}.json")
                if sc == "page" and not os.path.exists(fp):
                    fp = os.path.join(raw, f"{b['box_id']}__1.0.json")
                if not os.path.exists(fp):
                    missing_blocks += 1
                    variants[sc][b["box_id"]] = ""
                    continue
                r = json.load(open(fp, encoding="utf-8"))
                limit_hits[sc][0] += r.get("finish") == "length"
                limit_hits[sc][1] += 1
                variants[sc][b["box_id"]] = E.flat_text(r["text"])
                w, h = r["sent_wh"]
                if r["image_tokens"] > 0:
                    check[sc].append(r["image_tokens"] * PATCH * PATCH / (w * h))
        variants["pipeline_json"] = {b["box_id"]: E.normalize(b["pred_text"]) for b in d["boxes"]}
        wfp = os.path.join(raw, d["spread_id"] + "__whole.json")
        if a.whole_max_tokens and not os.path.exists(wfp):
            missing_whole += 1
        elif a.whole_max_tokens:
            wt = E.flat_text(json.load(open(wfp, encoding="utf-8"))["text"])
            rec, prec = bag(wt, gold)
            rows.append({"spread": d["spread_id"], "era": d.get("era", ""), "scale": "whole",
                         "page_scale": round(page_scale[d["spread_id"]], 3),
                         "nls": round(100 * E.nls(wt, gold), 2), "nls_gold_order": float("nan"),
                         "char_recall": round(100 * rec, 2), "char_precision": round(100 * prec, 2)})
        for sc, texts in variants.items():
            pred = " ".join(texts[b["box_id"]] for b in by_prog if texts[b["box_id"]])
            pred_gold_order = " ".join(texts[b["box_id"]] for b in by_gold if texts[b["box_id"]])
            rec, prec = bag(pred, gold)
            rows.append({"spread": d["spread_id"], "era": d.get("era", ""), "scale": sc,
                         "page_scale": round(page_scale[d["spread_id"]], 3),
                         "nls": round(100 * E.nls(pred, gold), 2),
                         "nls_gold_order": round(100 * E.nls(pred_gold_order, gold), 2),
                         "char_recall": round(100 * rec, 2), "char_precision": round(100 * prec, 2)})

    with open(os.path.join(a.out, "per_spread.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(sc, key, era=None):
        v = [r[key] for r in rows if r["scale"] == sc and (era is None or r["era"] == era)]
        return statistics.mean(v) if v else float("nan")

    by_size = sorted(a.scales, key=lambda s: statistics.mean(page_scale.values()) if s == "page" else float(s))
    order = (["whole"] if a.whole_max_tokens else []) + by_size + ["pipeline_json"]
    lines = [f"# Blocks read at different sizes ({len(spreads)} dev spreads, original CHURRO)", "",
             "| Block size | NLS, pipeline order | NLS, correct order | Characters found | Characters correct |",
             "|---|---|---|---|---|"]
    name = {"whole": "whole spread in one pass (no blocks)", "2.0": "enlarged 2x (pipeline setting)", "1.0": "native size", "page": "whole-page size",
            "0.5": "half of native size",
            "pipeline_json": "reference: text stored in the pipeline's JSON (fine-tuned reader)"}
    for sc in order:
        lines.append(f"| {name.get(sc, sc + 'x')} | {mean(sc, 'nls'):.1f} | "
                     + ("n/a" if sc == "whole" else f"{mean(sc, 'nls_gold_order'):.1f}") + " | "
                     f"{mean(sc, 'char_recall'):.1f}% | {mean(sc, 'char_precision'):.1f}% |")
    eras = sorted({r["era"] for r in rows if r["era"]})
    if eras:
        lines += ["", "NLS (pipeline order) by year:", "", "| Block size | " + " | ".join(eras) + " |",
                  "|---|" + "---|" * len(eras)]
        for sc in order:
            lines.append(f"| {name.get(sc, sc + 'x')} | " + " | ".join(f"{mean(sc, 'nls', e):.1f}" for e in eras) + " |")
    if "2.0" in a.scales and "page" in a.scales:
        diff = [x["nls"] - y["nls"] for x in rows if x["scale"] == "2.0"
                for y in rows if y["scale"] == "page" and y["spread"] == x["spread"]]
        rnd = random.Random(0)
        boots = sorted(statistics.mean(rnd.choices(diff, k=len(diff))) for _ in range(2000))
        lines += ["", f"Enlarged 2x minus whole-page size: {statistics.mean(diff):+.1f} NLS points "
                      f"(95% interval {boots[50]:+.1f} to {boots[1949]:+.1f}, paired bootstrap over spreads; "
                      f"{sum(x > 0 for x in diff)} of {len(diff)} spreads higher at 2x)."]
    lines += ["", "Whole-page scale (how much a block shrinks when the spread is read whole): "
                  f"mean {statistics.mean(page_scale.values()):.2f}, range {min(page_scale.values()):.2f} to "
                  f"{max(page_scale.values()):.2f}.",
              "", "Check that the server did not resize the crops (pixels the model used / pixels sent; should be near 1.0):"]
    for sc in a.scales:
        if check[sc]:
            m = statistics.median(check[sc])
            lines.append(f"- {name.get(sc, sc)}: median {m:.2f}" + ("  <-- NOT near 1.0: the size was changed by the server; "
                         "do not trust this row" if not 0.8 <= m <= 1.25 else ""))
    lines += ["", "Block outputs that ran into the token limit (the model kept writing, usually repeating):"]
    for sc in by_size:
        h, n = limit_hits[sc]
        lines.append(f"- {name.get(sc, sc)}: {h} of {n}")
    if missing_blocks or missing_whole:
        lines = [f"**INCOMPLETE: {missing_blocks} block readings and {missing_whole} whole-spread readings are missing.** "
                 "Missing blocks count as empty text; the whole-spread row averages only the spreads that were read. "
                 "Rerun to fill them in.", ""] + lines
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if missing_blocks or missing_whole:
        sys.exit(5)


if __name__ == "__main__":
    main()
