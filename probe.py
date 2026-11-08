"""Probe: which change to the layout rules hurts the model most?  (first version of the agent loop)

Takes a base config and a list of candidate changes (configs/candidates.json). For each candidate
it renders a small batch of pages, has the model read them, scores them, and compares with the
base batch. Output: a ranking of the candidates by how much they lower the score, plus a realism
check: the ORIGINAL model should find a candidate's pages about as hard as real pages, otherwise
the candidate is making pages that do not look like newspapers and is flagged, not kept.

This is the "hands" of the agent. Today the candidate list is written by hand; the next step is
to let an LLM propose candidates from analyze_errors.py's report and the worst pages.

Needs a running CHURRO server (vLLM, see README). Raw model outputs are cached, so an interrupted
run resumes.

  python probe.py --base configs/base.json --candidates configs/candidates.json --n 6 \
      --out results/probe_round0 --real results/expA_real/summary.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import churro_eval as E
from crop_diagnostic import call
from render import load_config, render_set

METRICS = ["nls", "char_f1", "ngram4_precision", "ngram4_recall", "dup_line_frac", "complete_xml"]


def apply_sets(base: dict, sets: dict) -> dict:
    C = copy.deepcopy(base)
    for key, val in sets.items():
        d = C
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return C


def transcribe(pages_dir: str, raw_dir: str, a) -> dict[str, str]:
    os.makedirs(raw_dir, exist_ok=True)
    ids = sorted(f[:-4] for f in os.listdir(pages_dir) if f.endswith(".xml"))

    def run(pid):
        fp = os.path.join(raw_dir, pid + ".xml")
        if os.path.exists(fp):
            return
        img = Image.open(os.path.join(pages_dir, pid + ".jpg"))
        for attempt in range(3):
            try:
                out = call(a.server, a.model, img, a.max_tokens, a.temperature)
                break
            except Exception as e:  # server busy / OOM: wait and retry
                if attempt == 2:
                    raise
                print(f"  {pid}: {type(e).__name__}, retrying in 30 s")
                time.sleep(30)
        open(fp, "w", encoding="utf-8").write(out)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, ids))
    return {pid: open(os.path.join(raw_dir, pid + ".xml"), encoding="utf-8").read() for pid in ids}


def score_set(pages_dir: str, preds: dict[str, str]) -> dict:
    rows = [E.score(preds[pid], open(os.path.join(pages_dir, pid + ".xml"), encoding="utf-8").read()) for pid in preds]
    return {m: statistics.mean(float(r[m]) for r in rows) for m in METRICS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="base config JSON")
    ap.add_argument("--candidates", required=True, help='JSON list of {"name": ..., "set": {"layout.p_ad": 0.5, ...}}')
    ap.add_argument("--n", type=int, default=6, help="pages per candidate (small: this is a probe, not a training set)")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default="results/probe")
    ap.add_argument("--corpus", nargs="*", help="override text.corpus")
    ap.add_argument("--metric", default="char_f1", help="metric to rank by (lower = hurts the model more)")
    ap.add_argument("--real", help="summary.json of a real-page run (crop_diagnostic on real dev pages); "
                                   "its 'full' row is the realism reference")
    ap.add_argument("--tol", type=float, default=0.10, help="realism: |candidate - real| on ngram4_precision must be <= tol")
    ap.add_argument("--server", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="churro")
    ap.add_argument("--max_tokens", type=int, default=20000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--render_only", action="store_true", help="render the batches and stop (no model calls)")
    a = ap.parse_args()

    base = load_config(a.base, [])
    if a.corpus:
        base["text"]["corpus"] = a.corpus
    cands = json.load(open(a.candidates, encoding="utf-8"))
    variants = [{"name": "base", "set": {}}] + cands
    real = json.load(open(a.real)).get("full") if a.real and os.path.exists(a.real) else None

    results = {}
    for v in variants:
        name = v["name"]
        C = apply_sets(base, v.get("set", {}))
        pages_dir = os.path.join(a.out, "pages", name)
        if not os.path.exists(os.path.join(pages_dir, "config.json")):
            print(f"[{name}] rendering {a.n} pages: {v.get('set', {})}")
            render_set(C, pages_dir, a.n, a.seed, quiet=True)
        if a.render_only:
            continue
        print(f"[{name}] transcribing")
        preds = transcribe(pages_dir, os.path.join(a.out, "raw", name), a)
        results[name] = {"set": v.get("set", {}), **score_set(pages_dir, preds)}
        print(f"[{name}] " + "  ".join(f"{m} {results[name][m] * 100:.1f}%" for m in METRICS))
    if a.render_only:
        print(f"rendered to {a.out}/pages/ (use without --render_only to score)")
        return

    # ---- ranking
    b = results["base"]
    rows = []
    for name, r in results.items():
        delta = r[a.metric] - b[a.metric]
        if real:
            gap = r["ngram4_precision"] - real["ngram4_precision"]
            realism = "ok" if abs(gap) <= a.tol else ("too easy" if gap > 0 else "too hard")
        else:
            gap, realism = None, "n/a (no --real)"
        rows.append({"name": name, "set": r["set"], **{m: r[m] for m in METRICS},
                     "delta": delta, "realism": realism, "real_gap": gap})
    ranked = sorted([r for r in rows if r["name"] != "base"], key=lambda r: r["delta"])
    keep = [r for r in ranked if r["delta"] < 0 and r["realism"] in ("ok", "n/a (no --real)")]

    lines = [f"# Probe: {a.out}  ({a.n} pages per candidate, ranked by drop in {a.metric})", ""]
    lines.append(f"base: " + "  ".join(f"{m} {b[m] * 100:.1f}%" for m in METRICS))
    if real:
        lines.append(f"real pages (reference): " + "  ".join(f"{m} {real[m] * 100:.1f}%" for m in METRICS if real.get(m) is not None))
    lines += ["", f"| candidate | change | {a.metric} | Δ vs base | ngram4_precision | ngram4_recall | realism |", "|---|---|---|---|---|---|---|"]
    for r in ranked:
        lines.append(f"| {r['name']} | `{json.dumps(r['set'], ensure_ascii=False)}` | {r[a.metric] * 100:.1f}% | "
                     f"{r['delta'] * 100:+.1f} | {r['ngram4_precision'] * 100:.1f}% | {r['ngram4_recall'] * 100:.1f}% | {r['realism']} |")
    lines += ["", "## Keep for the next training batch (hurts the model AND still looks like a newspaper)", ""]
    lines += [f"- {r['name']}: `{json.dumps(r['set'], ensure_ascii=False)}` ({r['delta'] * 100:+.1f} pts)" for r in keep] or ["- none"]
    lines += ["", f"Noise note: with {a.n} pages per candidate, differences of a few points are within noise; "
              "rerun with a larger --n before trusting a small difference."]
    md = "\n".join(lines)
    open(os.path.join(a.out, "probe.md"), "w", encoding="utf-8").write(md)
    json.dump({"base": b, "real": real, "metric": a.metric, "n": a.n, "ranked": ranked, "keep": [r["name"] for r in keep]},
              open(os.path.join(a.out, "probe.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n" + md)


if __name__ == "__main__":
    main()
