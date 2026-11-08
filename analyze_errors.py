"""Which kinds of synthetic pages does the model score worst on?

Joins per-page scores with the "features" each page got when it was rendered (character size,
aging strength, number of blocks, ads, continuations, column length, ...) and reports, for every
feature, the mean score in its low / mid / high bucket (or per value, for yes/no features).
Features are ranked by how much the score changes across buckets: the top ones are where the
model is weakest, i.e. what the next batch of training data should contain more of.

Scores come from either
  --results DIR   a crop_diagnostic.py output folder (uses DIR/per_page.csv, mode "full"), or
  --pred DIR      a folder of model outputs <id>.xml, scored here against the gold in --pages.

  python analyze_errors.py --pages data/synth/base --results results/base --metric ngram4_precision
  python analyze_errors.py --pages data/synth/base --pred results/round1/outputs --real results/expA_real/summary.json

Writes <out>/analysis.md (readable table), <out>/analysis.json (for the agent) and <out>/pages.csv
(one row per page: scores + features).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics

import churro_eval as E

METRICS = ["nls", "char_f1", "ngram4_precision", "ngram4_recall", "dup_line_frac", "complete_xml"]
LOWER_IS_BETTER = {"dup_line_frac"}
SKIP = {"n_pages", "degrade_blur_sigma", "degrade_rotation_deg", "degrade_downscale_factor"}  # tiny effects, noisy


def load_scores(a) -> dict[str, dict]:
    scores = {}
    if a.results:
        for r in csv.DictReader(open(os.path.join(a.results, "per_page.csv"), encoding="utf-8")):
            if r.get("mode", "full") == "full":
                scores[r["page"]] = {m: float(r[m]) for m in METRICS if r.get(m, "") != ""}
    else:
        for g in sorted(glob.glob(os.path.join(a.pages, "*.xml"))):
            pid = os.path.basename(g)[:-4]
            p = os.path.join(a.pred, pid + ".xml")
            if not os.path.exists(p):
                p = os.path.join(a.pred, pid + "__full.xml")
            if os.path.exists(p):
                s = E.score(open(p, encoding="utf-8").read(), open(g, encoding="utf-8").read())
                scores[pid] = {m: float(s[m]) for m in METRICS if m in s}
    if not scores:
        raise SystemExit("no scored pages found (check --results / --pred)")
    return scores


def load_features(pages_dir: str) -> dict[str, dict]:
    feats = {}
    for j in glob.glob(os.path.join(pages_dir, "*.json")):
        if os.path.basename(j) == "config.json":
            continue
        m = json.load(open(j, encoding="utf-8"))
        if "features" in m:
            feats[m["id"]] = m["features"]
    if not feats:
        raise SystemExit(f"no page .json files with 'features' in {pages_dir} (render them with render.py, not render_v0.py)")
    return feats


def buckets(values: list, n=3) -> list[str]:
    """Label each numeric value low / mid / high by terciles; constant features get one bucket."""
    s = sorted(values)
    q1, q2 = s[len(s) // 3], s[(2 * len(s)) // 3]
    if s[0] == s[-1]:
        return ["all"] * len(values)
    names = ["low", "mid", "high"]
    out = []
    for v in values:
        out.append(names[0] if v < q1 else names[1] if v < q2 else names[2])
    return out


def fmt(v, metric):
    return f"{v * 100:.1f}%" if v is not None else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", required=True, help="synthetic set folder (gold .xml + .json with features)")
    ap.add_argument("--results", help="crop_diagnostic.py output folder (per_page.csv)")
    ap.add_argument("--pred", help="folder of model outputs <id>.xml (scored here)")
    ap.add_argument("--metric", default="char_f1", help="metric used to rank features (char_f1 = how much of the page "
                    "was read correctly, order ignored; ngram4_precision = how much of the output is real text)")
    ap.add_argument("--real", help="optional summary.json of a real-page run, printed as the reference")
    ap.add_argument("--worst", type=int, default=5, help="list the N worst pages")
    ap.add_argument("--out", default=None, help="output folder (default: next to --results / --pred)")
    a = ap.parse_args()
    if not a.results and not a.pred:
        ap.error("give --results or --pred")
    out_dir = a.out or os.path.join(a.results or a.pred, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    scores = load_scores(a)
    feats = load_features(a.pages)
    ids = sorted(set(scores) & set(feats))
    if not ids:
        raise SystemExit("scored pages and rendered pages do not overlap (same folder?)")
    metrics = [m for m in METRICS if all(m in scores[i] for i in ids)]
    if a.metric not in metrics:
        raise SystemExit(f"metric {a.metric} not available; have {metrics}")

    # ---- one row per page
    feat_keys = [k for k in feats[ids[0]] if k not in SKIP]
    rows = [{"page": i, **{m: scores[i][m] for m in metrics}, **{k: feats[i].get(k) for k in feat_keys}} for i in ids]
    with open(os.path.join(out_dir, "pages.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    overall = {m: statistics.mean(scores[i][m] for i in ids) for m in metrics}

    # ---- per feature: mean metric per bucket
    report = []
    for k in feat_keys:
        vals = [feats[i].get(k) for i in ids]
        if any(v is None for v in vals):
            continue
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
        labels = buckets(vals) if numeric else [str(v) for v in vals]
        groups = {}
        for i, lab in zip(ids, labels):
            groups.setdefault(lab, []).append(i)
        if len(groups) < 2:
            continue
        order = ["low", "mid", "high"] if numeric else sorted(groups)
        stats = {}
        for lab in order:
            if lab not in groups:
                continue
            g = groups[lab]
            stats[lab] = {"n": len(g), **{m: statistics.mean(scores[i][m] for i in g) for m in metrics}}
            if numeric:
                stats[lab]["range"] = [min(feats[i][k] for i in g), max(feats[i][k] for i in g)]
        means = [stats[lab][a.metric] for lab in stats]
        spread = max(means) - min(means)
        worst_lab = min(stats, key=lambda l: stats[l][a.metric]) if a.metric not in LOWER_IS_BETTER \
            else max(stats, key=lambda l: stats[l][a.metric])
        report.append({"feature": k, "numeric": numeric, "spread": spread, "worst_bucket": worst_lab, "buckets": stats})
    report.sort(key=lambda r: -r["spread"])

    worst_pages = sorted(ids, key=lambda i: scores[i][a.metric], reverse=a.metric in LOWER_IS_BETTER)[:a.worst]

    # ---- write
    real = None
    if a.real and os.path.exists(a.real):
        real = json.load(open(a.real)).get("full")

    lines = [f"# Error analysis: {a.pages}  ({len(ids)} pages, ranked by {a.metric})", ""]
    lines.append("## Overall (mean over pages)")
    lines.append("| " + " | ".join(metrics) + " |")
    lines.append("|" + "---|" * len(metrics))
    lines.append("| " + " | ".join(fmt(overall[m], m) for m in metrics) + " |")
    if real:
        lines.append("| " + " | ".join(fmt(real.get(m), m) for m in metrics) + " |  <- real pages (reference)")
    lines += ["", f"## Features ranked by how much `{a.metric}` changes across buckets", ""]
    lines.append(f"| feature | bucket | n | range | {a.metric} | " + " | ".join(m for m in metrics if m != a.metric) + " |")
    lines.append("|---|---|---|---|---|" + "---|" * (len(metrics) - 1))
    for r in report:
        for j, (lab, st) in enumerate(r["buckets"].items()):
            name = f"**{r['feature']}** (spread {r['spread'] * 100:.1f} pts)" if j == 0 else ""
            rng = f"{st['range'][0]}–{st['range'][1]}" if "range" in st else ""
            mark = " ◀ worst" if lab == r["worst_bucket"] else ""
            lines.append(f"| {name} | {lab}{mark} | {st['n']} | {rng} | {fmt(st[a.metric], a.metric)} | "
                         + " | ".join(fmt(st[m], m) for m in metrics if m != a.metric) + " |")
    lines += ["", f"## Worst {len(worst_pages)} pages by {a.metric}", ""]
    show = [k for k in ("body_size", "degrade_strength", "n_blocks", "n_ads", "n_continuations", "mean_column_chars", "n_chars") if k in feat_keys]
    lines.append("| page | " + a.metric + " | " + " | ".join(show) + " |")
    lines.append("|---|---|" + "---|" * len(show))
    for i in worst_pages:
        lines.append(f"| {i} | {fmt(scores[i][a.metric], a.metric)} | " + " | ".join(str(feats[i].get(k)) for k in show) + " |")
    lines += ["", "How to read: for each feature the pages are split into three equal groups (low / mid / high value); "
              "a big spread means the model's score depends strongly on that feature, and the ◀ worst bucket is the "
              "kind of page it handles worst. Buckets have few pages each, so trust spreads only when they are much "
              "larger than the run-to-run noise (the baseline rerun moved NLS by about 0.5 points)."]
    md = "\n".join(lines)
    open(os.path.join(out_dir, "analysis.md"), "w", encoding="utf-8").write(md)
    json.dump({"pages_dir": a.pages, "metric": a.metric, "n_pages": len(ids), "overall": overall, "real": real,
               "features": report, "worst_pages": [{"page": i, **scores[i], "features": feats[i]} for i in worst_pages]},
              open(os.path.join(out_dir, "analysis.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(md)
    print(f"\nwritten: {out_dir}/analysis.md, analysis.json, pages.csv")


if __name__ == "__main__":
    main()
