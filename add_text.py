"""Add plain-text files (.txt, UTF-8) to the synthesis corpus, converting to Traditional characters.

  python add_text.py my_texts/*.txt --out data/corpus/extra.jsonl

Republican-era newspapers are printed in Traditional characters; if your source
is Simplified, it is converted with OpenCC (s2t). Pass --no_convert for text
that is already Traditional.
"""
import argparse
import json
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", default="data/corpus/extra.jsonl")
ap.add_argument("--no_convert", action="store_true")
a = ap.parse_args()

conv = None
if not a.no_convert:
    import opencc  # pip install opencc-python-reimplemented
    conv = opencc.OpenCC("s2t")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
n = 0
with open(a.out, "a", encoding="utf-8") as f:
    for path in a.files:
        raw = open(path, encoding="utf-8", errors="ignore").read()
        for para in re.split(r"\n\s*\n", raw):
            t = re.sub(r"\s+", "", para)
            if len(t) < 20:
                continue
            if conv:
                t = conv.convert(t)
            f.write(json.dumps({"id": os.path.basename(path), "text": t}, ensure_ascii=False) + "\n")
            n += 1
print(f"appended {n} passages to {a.out}")
