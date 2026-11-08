"""Text extraction + metrics that mirror CHURRO's official evaluator.

Official logic (stanford-oval/churro, tooling/evaluation):
  XML -> drop Description/Deletion/Illegible/Gap -> text of Header/Body/Footer per Page
  -> normalize (NFKC, lowercase, collapse whitespace) -> NLS = 1 - lev / max(len)

On top of NLS we add metrics that do NOT care about order, so we can tell
"read the characters wrong" apart from "read them in the wrong order":
  char_f1      : bag-of-characters F1 (whitespace ignored). Order-free.
  ngram_p/r    : precision / recall of distinct character 4-grams. Only local order matters.
  dup_line_frac: fraction of output lines (>=6 CJK chars) that are repeats of an earlier line.
  repetition   : official tail-repetition flag.
"""
from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter

from rapidfuzz.distance import Levenshtein

# ---------- extraction (port of tooling/evaluation/xml_utils.py) ----------

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _remove_tag(xml: str, tag: str) -> str:
    if f"<{tag}" not in xml:
        return xml
    xml = re.sub(rf"<{tag}\b[^>]*>.*?</{tag}>", "", xml, flags=re.DOTALL)
    return re.sub(rf"<{tag}\b[^>]*/>", "", xml)


def strip_output_tag(text: str) -> str:
    # model sometimes wraps output in ```xml fences
    text = re.sub(r"^\s*```(?:xml)?\s*", "", text)
    return re.sub(r"\s*```\s*$", "", text)


def xml_to_lines(xml: str) -> list[str]:
    """Return the text lines in reading order (Header, Body, Footer of every Page)."""
    xml = strip_output_tag(xml)
    if "HistoricalDocument" not in xml:
        return [l for l in xml.splitlines() if l.strip()]
    for tag in ("Description", "Deletion", "Illegible", "Gap"):
        xml = _remove_tag(xml, tag)
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        # truncated output (hit max_tokens) -> salvage <Line> contents with regex
        return [re.sub(r"<[^>]+>", "", m).strip()
                for m in re.findall(r"<Line[^>]*>(.*?)</Line>", xml, flags=re.S)
                if re.sub(r"<[^>]+>", "", m).strip()]
    out: list[str] = []
    for page in root.iter():
        if _local(page.tag) != "Page":
            continue
        for sec in page.iter():
            if _local(sec.tag) in {"Header", "Body", "Footer"}:
                out += [t.strip() for t in sec.itertext() if t.strip()]
    return out


def flat_text(xml: str) -> str:
    """Flattened + normalized text as the evaluator sees it. Truncated XML
    (model hit max_tokens) is salvaged line by line, like the 2025 evaluator's
    XML recovery step, instead of scoring as empty."""
    return normalize("\n".join(xml_to_lines(xml)))


def parses(xml: str) -> bool:
    x = strip_output_tag(xml)
    if "HistoricalDocument" not in x:
        return True
    try:
        ET.fromstring(x)
        return True
    except ET.ParseError:
        return False


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[*_`~#]", "", text)
    text = re.sub(r"[–—−‑‒―‐]", "-", text)
    text = re.sub(r"-{3,}", "", text)
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- metrics ----------

def nls(pred: str, gold: str) -> float:
    d = max(len(pred), len(gold))
    return 1.0 if d == 0 else 1 - Levenshtein.distance(pred, gold) / d


def char_f1(pred: str, gold: str) -> float:
    p = Counter(c for c in pred if not c.isspace())
    g = Counter(c for c in gold if not c.isspace())
    if not p or not g:
        return 0.0
    overlap = sum((p & g).values())
    prec, rec = overlap / sum(p.values()), overlap / sum(g.values())
    return 0.0 if overlap == 0 else 2 * prec * rec / (prec + rec)


def _ngrams(text: str, n: int) -> set[str]:
    s = re.sub(r"\s+", "", text)
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def ngram_pr(pred: str, gold: str, n: int = 4) -> tuple[float, float]:
    P, G = _ngrams(pred, n), _ngrams(gold, n)
    if not P or not G:
        return 0.0, 0.0
    inter = len(P & G)
    return inter / len(P), inter / len(G)


CJK = re.compile(r"[㐀-鿿豈-﫿]")


def dup_line_frac(lines: list[str], min_cjk: int = 6) -> float:
    lines = [l for l in lines if len(CJK.findall(l)) >= min_cjk]
    if not lines:
        return 0.0
    seen, dup = set(), 0
    for l in lines:
        dup += l in seen
        seen.add(l)
    return dup / len(lines)


def has_long_repetition(text: str) -> bool:
    """Official tail-repetition check (tooling/evaluation/repetition.py)."""
    n = len(text)
    if n < 2:
        return False
    r = text[::-1]
    pf = [0] * n
    for i in range(1, n):
        j = pf[i - 1]
        while j and r[i] != r[j]:
            j = pf[j - 1]
        if r[i] == r[j]:
            j += 1
        pf[i] = j
    for k in range(1, int(0.8 * n) + 1):
        rem = n - k
        if rem < 2:
            continue
        b = pf[rem - 1]
        per = rem - b
        if b > 0 and rem % per == 0 and rem // per >= 2:
            return True
    return False


def score(pred_xml: str, gold_xml: str) -> dict:
    p, g = flat_text(pred_xml), flat_text(gold_xml)
    np_, nr = ngram_pr(p, g)
    return {
        "nls": nls(p, g),
        "char_f1": char_f1(p, g),
        "ngram4_precision": np_,
        "ngram4_recall": nr,
        "dup_line_frac": dup_line_frac(xml_to_lines(pred_xml)),
        "repetition": float(has_long_repetition(p)),
        "complete_xml": float(parses(pred_xml)),
        "pred_chars": len(p.replace(" ", "")),
        "gold_chars": len(g.replace(" ", "")),
    }
