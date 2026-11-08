"""Summarize the structure of real gold XML files, to match synthetic gold to them.

  python inspect_gold.py --gold data/real/dev

Prints pages per file (two-page spreads?), the order of page numbers, tag usage, line lengths,
punctuation, and the image aspect ratio. Also writes data/real/gold_structure.json, which the
notebook reads to decide whether to render two-page spreads.
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics

from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--gold", required=True)
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.gold, "*.xml")))
pages_per_file, tags, line_lens, punct, orders, ratios = [], collections.Counter(), [], collections.Counter(), [], []
for f in files:
    x = open(f, encoding="utf-8").read()
    pages_per_file.append(x.count("<Page>") + x.count("<Page "))
    tags.update(re.findall(r"<(\w+)", x))
    lines = re.findall(r"<Line>(.*?)</Line>", x, flags=re.S)
    line_lens += [len(l) for l in lines]
    punct.update(c for l in lines for c in l if not ("㐀" <= c <= "鿿") and not c.isspace())
    orders.append((os.path.basename(f)[:-4], re.findall(r"<PageNumber>(.*?)</PageNumber>", x)))
    jpg = f[:-4] + ".jpg"
    if os.path.exists(jpg):
        w, h = Image.open(jpg).size
        ratios.append(w / h)

dist = collections.Counter(pages_per_file)
print(f"{len(files)} gold files; <Page> elements per file: {dict(sorted(dist.items()))}")
print(f"image width/height: median {statistics.median(ratios):.2f}" if ratios else "")
print(f"characters per <Line>: median {statistics.median(line_lens)}, p10 {sorted(line_lens)[len(line_lens) // 10]}, "
      f"p90 {sorted(line_lens)[9 * len(line_lens) // 10]}")
print("tags:", dict(tags.most_common()))
print("non-CJK characters (punctuation etc.):", dict(punct.most_common(20)))
print("page-number order in the first files:")
for name, nums in orders[:8]:
    print(f"  {name}: {nums}")
spread = dist.most_common(1)[0][0] >= 2
json.dump({"spread": spread, "pages_per_file": dict(dist), "median_line_len": statistics.median(line_lens)},
          open(os.path.join(os.path.dirname(a.gold.rstrip("/")), "gold_structure.json"), "w"))
print(f"\n-> render synthetic pages as {'two-page spreads' if spread else 'single pages'}")
