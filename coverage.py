"""How well does a synthesis corpus cover the characters of real newspaper pages?

  python coverage.py --gold data/real/dev --corpus data/corpus/churro_train_zh.jsonl data/corpus/wikisource_roc.jsonl

For every corpus it reports, over all Chinese characters in the real gold transcriptions:
  token coverage (>=1, >=5) : share of character occurrences whose character appears at least 1 / 5 times in the corpus
  type coverage (>=5)       : share of distinct gold characters that appear at least 5 times in the corpus
A character that never appears in the corpus never appears in a synthetic training image.
"""
import argparse
import collections
import glob
import json
import os

from churro_eval import xml_to_lines


def is_cjk(c):
    return "㐀" <= c <= "鿿"


ap = argparse.ArgumentParser()
ap.add_argument("--gold", required=True, help="folder with real gold .xml files")
ap.add_argument("--corpus", nargs="+", required=True)
a = ap.parse_args()

gold = collections.Counter()
for f in glob.glob(os.path.join(a.gold, "*.xml")):
    gold.update(c for line in xml_to_lines(open(f, encoding="utf-8").read()) for c in line if is_cjk(c))
total = sum(gold.values())
print(f"real gold: {len(gold):,} distinct characters, {total:,} occurrences\n")
print(f"{'corpus':42s}{'chars':>12s}{'token cov >=1':>15s}{'token cov >=5':>15s}{'type cov >=5':>14s}")
for path in a.corpus:
    if not os.path.exists(path):
        print(f"{os.path.basename(path):42s}  (missing)")
        continue
    cnt = collections.Counter(c for l in open(path, encoding="utf-8") for c in json.loads(l)["text"] if is_cjk(c))
    tok1 = sum(n for c, n in gold.items() if cnt[c] >= 1) / total
    tok5 = sum(n for c, n in gold.items() if cnt[c] >= 5) / total
    typ5 = sum(1 for c in gold if cnt[c] >= 5) / len(gold)
    print(f"{os.path.basename(path):42s}{sum(cnt.values()):>12,}{tok1:>15.1%}{tok5:>15.1%}{typ5:>14.1%}")
    missing = [c for c, _ in gold.most_common() if cnt[c] < 5][:30]
    print(f"{'':42s}frequent real characters rare in this corpus: {''.join(missing)}")
