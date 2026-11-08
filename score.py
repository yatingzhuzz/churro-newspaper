"""Score a folder of predictions against a folder of gold XML (matching file names).

  python score.py --pred results/preds --gold data/real/dev
  python score.py --pred some.jsonl --pred_field prediction --gold_field gold   # jsonl with both fields

Prints mean NLS (approx. official) next to the order-free metrics, and writes a per-page CSV.
"""
import argparse
import csv
import glob
import json
import os
import statistics

import churro_eval as E

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--gold")
ap.add_argument("--pred_field", default="prediction")
ap.add_argument("--gold_field", default="gold")
ap.add_argument("--out", default="results/score.csv")
a = ap.parse_args()

pairs = []
if a.pred.endswith(".jsonl"):
    for line in open(a.pred, encoding="utf-8"):
        r = json.loads(line)
        pairs.append((r.get("example_id", len(pairs)), r[a.pred_field], r[a.gold_field]))
else:
    for g in sorted(glob.glob(os.path.join(a.gold, "*.xml"))):
        name = os.path.basename(g)
        p = os.path.join(a.pred, name)
        if os.path.exists(p):
            pairs.append((name[:-4], open(p, encoding="utf-8").read(), open(g, encoding="utf-8").read()))

rows = [{"page": pid, **E.score(p, g)} for pid, p, g in pairs]
if not rows:
    raise SystemExit("no matching prediction/gold pairs found")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} pages")
for k in ["nls", "char_f1", "ngram4_precision", "ngram4_recall", "dup_line_frac", "repetition", "complete_xml"]:
    print(f"  {k:18s} {statistics.mean(r[k] for r in rows) * 100:6.2f}%")
print(f"per-page: {a.out}")
