"""Synthetic Republican-era Chinese newspaper pages, driven by a JSON config (v1).

Same renderer as the week-2 render_v0.py (rule-based layouts), but every rule
that used to be a number inside the code is now a knob in a config file, so an agent (or a
person) can change the rules without touching the code.

For each page it writes:
  <id>.jpg        degraded page image (a two-page spread if page.spread is true)
  <id>.xml        gold transcription in CHURRO HistoricalDocument XML (reading order)
  <id>.json       layout (every block / column with bbox, article id, reading order)
                  + "features": the values actually sampled for this page (character size,
                    aging strength, number of blocks, ...) so scores can be grouped by them
  <id>_debug.jpg  (with --debug) the clean image with block boxes + reading order drawn
  config.json     the resolved config used for the whole set

  python render.py --config configs/base.json --n 20 --seed 0 --out data/synth/base
  python render.py --config configs/base.json --set layout.p_ad=0.5 degrade.strength=1.4 --out data/synth/try1

Knobs (configs/base.json reproduces the week-2 set S2):
  page.width/height        pixels of one page (a spread is two pages side by side)
  page.spread              true = two-page spread, smaller page number on the left and first in the gold
  page.margin_frac         page margin as a fraction of the width
  page.masthead_h_frac     height of the masthead band as a fraction of the page height
  text.corpus              jsonl files with a "text" field
  text.punct               keep | sparse | none   (sparse = period style: 、 and 。 only)
  text.body_size           [lo, hi] body character size in px, sampled per page
  fonts.body / fonts.bold  font files "path[:ttc_index]"; one of each is chosen per image
  layout.max_depth         [lo, hi] how many times the body is split (more = smaller blocks)
  layout.min_block_w_chars / min_block_h_chars   smallest block, in body characters
  layout.early_stop_prob   chance to stop splitting early once depth >= 2
  layout.top_vertical_prob chance that the first cut is vertical (else horizontal bands)
  layout.cut_range         [lo, hi] where a cut lands along the side (0.5 = middle)
  layout.p_ad, p_figure    chance a block is an ad / a picture
  layout.p_continue        chance an article continues into the next article block
  layout.column_pitch      [lo, hi] distance between columns, in body characters
  layout.tiers             list to choose from: how many stacked tiers an article block has
  layout.max_column_chars  null, or force columns to at most N characters (adds tiers)
  layout.headline_scale    [lo, hi] headline size relative to body size
  layout.p_horizontal_headline   chance the headline runs horizontally across the block
  layout.p_subhead         chance of a sub-headline
  layout.block_borders     draw a thin line around every block
  layout.ad_border_styles  list to choose from: single | double | dotted | none
  degrade.strength         [lo, hi] overall aging strength, sampled per image (0 = clean)
  degrade.*                each aging effect separately (see DEGRADE_DOC below)
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import statistics
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

import cv2
import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont

DEGRADE_DOC = {
    "strength": "[lo, hi] global multiplier on every effect below; 0 = clean image",
    "ink_spread_prob": "chance of thick, blotchy type (ink spread)",
    "ink_erode_prob": "chance of thin, broken type (ink erosion)",
    "fade": "how much the ink fades in patches (0 = none)",
    "broken_type": "share of ink pixels knocked out at random",
    "show_through_prob": "chance that text from the back side shows through",
    "show_through": "how dark the show-through is",
    "paper_tones": "list of paper colours (RGB) to choose from",
    "paper_noise": "paper texture strength",
    "crease_prob": "chance of a horizontal fold crease",
    "vignette": "darkening towards the corners (uneven lighting)",
    "blur": "[lo, hi] blur radius in px",
    "rotation": "max rotation in degrees (either direction)",
    "scan_noise": "scanner noise strength",
    "grayscale_prob": "chance the scan is grayscale instead of colour",
    "downscale_prob": "chance the image was scanned at low resolution",
    "downscale": "[lo, hi] resolution factor used when downscaled",
    "jpeg_quality": "[lo, hi] JPEG quality of the saved scan",
}

DEFAULT_CONFIG = {
    "page": {"width": 1300, "height": 1850, "spread": True, "margin_frac": 0.04, "masthead_h_frac": 0.06},
    "text": {"corpus": ["data/corpus/wikisource_roc.jsonl"], "punct": "sparse", "body_size": [12, 18]},
    "fonts": {"body": ["/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc:3"],
              "bold": ["/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc:3"]},
    "layout": {
        "max_depth": [3, 5], "min_block_w_chars": 7, "min_block_h_chars": 9,
        "early_stop_prob": 0.25, "top_vertical_prob": 0.35, "cut_range": [0.3, 0.7],
        "p_ad": 0.25, "p_figure": 0.08, "p_continue": 0.4,
        "column_pitch": [1.3, 1.6], "tiers": [1, 1, 2, 3], "max_column_chars": None,
        "headline_scale": [1.6, 2.6], "p_horizontal_headline": 0.3, "p_subhead": 0.5,
        "block_borders": True, "ad_border_styles": ["single", "single", "double", "dotted", "none"],
    },
    "degrade": {
        "strength": [1.0, 1.6],
        "ink_spread_prob": 0.35, "ink_erode_prob": 0.10, "fade": 0.4, "broken_type": 0.03,
        "show_through_prob": 0.5, "show_through": 0.12,
        "paper_tones": [[236, 228, 205], [225, 220, 205], [240, 238, 232], [215, 205, 180]],
        "paper_noise": 8, "crease_prob": 0.35, "vignette": 0.25,
        "blur": [0.3, 1.2], "rotation": 0.8, "scan_noise": 4,
        "grayscale_prob": 0.6, "downscale_prob": 0.5, "downscale": [0.6, 0.9], "jpeg_quality": [45, 90],
    },
}

VERTICAL_FORMS = {"「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄", "（": "︵", "）": "︶", "(": "︵", ")": "︶",
                  "《": "︽", "》": "︾", "〈": "︿", "〉": "﹀", "【": "︻", "】": "︼", "—": "︱",
                  "…": "︙", "：": "︰", "－": "︱"}
PUNCT = set("，。、；：！？「」『』（）《》〈〉…—,.;:!?()")
PAPER_NAMES = ["晨鐘報", "華聲報", "申江晚報", "大同日報", "民聲報", "滬濱日報", "國風報", "新民晚報", "春申報", "時言報"]
NUMS = "〇一二三四五六七八九"


# --------------------------------------------------------------------------- config helpers

def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | None, sets: list[str]) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        deep_update(cfg, json.load(open(path, encoding="utf-8")))
    for s in sets:  # --set layout.p_ad=0.5 degrade.strength=[1.2,1.8] text.punct=none
        key, _, val = s.partition("=")
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass  # plain string
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return cfg


def sample(rng: random.Random, v):
    """A 2-number list [lo, hi] is a range sampled per page; anything else is used as is."""
    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
        lo, hi = v
        return rng.randint(int(lo), int(hi)) if isinstance(lo, int) and isinstance(hi, int) else rng.uniform(lo, hi)
    return v


# --------------------------------------------------------------------------- fonts

class Font:
    """A font file + face index, with a cmap for coverage checks and a size cache."""

    def __init__(self, spec: str):
        path, _, idx = spec.partition(":")
        self.path, self.index = path, int(idx or 0)
        if path.lower().endswith((".ttc", ".otc")):
            tt = TTCollection(path).fonts[self.index]
        else:
            tt = TTFont(path, lazy=True)
        self.cmap = set(tt.getBestCmap().keys())
        self._cache: dict[int, ImageFont.FreeTypeFont] = {}

    def at(self, size: int) -> ImageFont.FreeTypeFont:
        if size not in self._cache:
            self._cache[size] = ImageFont.truetype(self.path, size, index=self.index)
        return self._cache[size]

    def has(self, ch: str) -> bool:
        return ord(ch) in self.cmap


# --------------------------------------------------------------------------- text source

class TextSource:
    def __init__(self, files: list[str], rng: random.Random, punct: str):
        self.docs = []
        for f in files:
            for line in open(f, encoding="utf-8"):
                t = json.loads(line)["text"]
                if punct == "none":
                    t = "".join(c for c in t if c not in PUNCT)
                elif punct == "sparse":  # period style (as in real gold): 、 and 。, keep 『』「」（）
                    t = "".join("、" if c in "，,；;：:" else "。" if c in "！？!?.。" else
                                "（" if c == "(" else "）" if c == ")" else c
                                for c in t if c not in "《》〈〉")
                if len(t) >= 10:
                    self.docs.append(t)
        if not self.docs:
            raise SystemExit("corpus is empty")
        self.rng = rng

    def article(self, min_len: int) -> str:
        """Concatenate random documents until min_len characters."""
        out = ""
        while len(out) < min_len:
            d = self.rng.choice(self.docs)
            start = self.rng.randrange(0, max(1, len(d) // 2))
            cut = next((i + 1 for i in range(start, len(d)) if d[i] in "、。，；：！？"), start)
            out += d[cut:] if cut < len(d) else d
        return out

    def phrase(self, lo: int, hi: int) -> str:
        """A whole clause of lo..hi characters if one exists, else a random span."""
        import re as _re
        for _ in range(20):
            d = self.rng.choice(self.docs)
            clauses = [c for c in _re.split(r"[、。，；：！？「」『』（）]", d) if lo <= len(c) <= hi]
            if clauses:
                return self.rng.choice(clauses)
        d = self.rng.choice(self.docs)
        d = "".join(c for c in d if c not in PUNCT)
        n = self.rng.randint(lo, hi)
        if len(d) <= n:
            return d
        s = self.rng.randrange(0, len(d) - n)
        return d[s:s + n]


# --------------------------------------------------------------------------- layout model

@dataclass
class Column:
    bbox: tuple  # x0, y0, x1, y1
    text: str
    kind: str = "body"  # body | headline | subhead | ad | header | pageno


@dataclass
class Block:
    bbox: tuple
    kind: str  # article | ad | figure
    order: int = -1
    article_id: int = -1
    continuation: bool = False
    tiers: int = 0
    columns: list = field(default_factory=list)


def guillotine(rect, depth, rng, cfg, L, out):
    """Recursively split rect; appends leaves to out IN READING ORDER."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    can_v = w >= 2 * cfg["min_w"]
    can_h = h >= 2 * cfg["min_h"]
    stop = depth >= cfg["max_depth"] or (not can_v and not can_h) or \
        (depth >= 2 and rng.random() < L["early_stop_prob"])
    if stop:
        out.append(rect)
        return
    if can_v and can_h:
        vertical = rng.random() < (L["top_vertical_prob"] if depth == 0 else w / (w + h))
    else:
        vertical = can_v
    lo, hi = L["cut_range"]
    if vertical:
        cut = int(x0 + w * rng.uniform(lo, hi))
        cut = min(max(cut, x0 + cfg["min_w"]), x1 - cfg["min_w"])
        guillotine((cut, y0, x1, y1), depth + 1, rng, cfg, L, out)  # right first
        guillotine((x0, y0, cut, y1), depth + 1, rng, cfg, L, out)
    else:
        cut = int(y0 + h * rng.uniform(lo, hi))
        cut = min(max(cut, y0 + cfg["min_h"]), y1 - cfg["min_h"])
        guillotine((x0, y0, x1, cut), depth + 1, rng, cfg, L, out)  # top first
        guillotine((x0, cut, x1, y1), depth + 1, rng, cfg, L, out)


# --------------------------------------------------------------------------- drawing helpers

def draw_vertical(draw, font: Font, size, x_center, y_top, text, fill=0):
    f = font.at(size)
    step = int(size * 1.08)
    y = y_top
    for ch in text:
        g = VERTICAL_FORMS.get(ch, ch)
        if not font.has(g):
            g = ch
        draw.text((x_center, y + size / 2), g, font=f, fill=fill, anchor="mm")
        y += step
    return (int(x_center - size / 2), y_top, int(x_center + size / 2), y)


def draw_horizontal_rtl(draw, font: Font, size, x_right, y_center, text, fill=0, spacing=1.15):
    f = font.at(size)
    step = int(size * spacing)
    x = x_right - size / 2
    for ch in text:
        draw.text((x, y_center), ch, font=f, fill=fill, anchor="mm")
        x -= step
    return (int(x + step - size / 2), int(y_center - size / 2), int(x_right), int(y_center + size / 2))


def border(draw, rect, rng, styles, width=None):
    x0, y0, x1, y1 = rect
    style = rng.choice(styles)
    w = width or rng.choice([1, 2, 2, 3])
    if style == "single":
        draw.rectangle(rect, outline=0, width=w)
    elif style == "double":
        draw.rectangle(rect, outline=0, width=w)
        draw.rectangle((x0 + w + 3, y0 + w + 3, x1 - w - 3, y1 - w - 3), outline=0, width=1)
    elif style == "dotted":
        for x in range(x0, x1, 6):
            draw.line((x, y0, x + 3, y0), fill=0, width=2)
            draw.line((x, y1, x + 3, y1), fill=0, width=2)
        for y in range(y0, y1, 6):
            draw.line((x0, y, x0, y + 3), fill=0, width=2)
            draw.line((x1, y, x1, y + 3), fill=0, width=2)
    return style


def fit(text, font: Font):
    return "".join(c for c in text if font.has(VERTICAL_FORMS.get(c, c)) or font.has(c))


# --------------------------------------------------------------------------- block renderers

def render_article(draw, blk: Block, src: TextSource, fonts, rng, cfg, L, carry: str | None, feats: dict):
    """Fill an article block. Returns leftover text (for continuation) or None."""
    x0, y0, x1, y1 = blk.bbox
    pad = cfg["pad"]
    x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    body_font, bold_font = fonts["body"], fonts["bold"]
    s = cfg["body_size"]
    right = x1

    if carry is None:
        hsize = int(s * rng.uniform(*L["headline_scale"]))
        head = fit(src.phrase(4, max(4, min(12, (y1 - y0) // int(hsize * 1.08)))), bold_font)
        if rng.random() < L["p_horizontal_headline"] and (x1 - x0) > hsize * 8:
            n = min(len(head), (x1 - x0) // int(hsize * 1.15))
            head = head[:n]
            bb = draw_horizontal_rtl(draw, bold_font, hsize, x1, y0 + hsize * 0.6, head)
            blk.columns.append(Column(bb, head, "headline"))
            feats["n_horizontal_headlines"] += 1
            y0 = y0 + int(hsize * 1.4)
            draw.line((x0, y0 - 4, x1, y0 - 4), fill=0, width=1)
        else:
            n = min(len(head), (y1 - y0) // int(hsize * 1.08))
            head = head[:n]
            bb = draw_vertical(draw, bold_font, hsize, right - hsize * 0.6, y0, head)
            blk.columns.append(Column(bb, head, "headline"))
            right -= int(hsize * 1.3)
            if rng.random() < L["p_subhead"] and right - x0 > s * 6:
                ss = int(s * 1.2)
                sub = fit(src.phrase(5, max(5, min(14, (y1 - y0) // int(ss * 1.08)))), body_font)
                bb = draw_vertical(draw, body_font, ss, right - ss * 0.6, y0 + s, sub)
                blk.columns.append(Column(bb, sub, "subhead"))
                feats["n_subheads"] += 1
                right -= int(ss * 1.4)
            draw.line((right, y0, right, y1), fill=0, width=1)
            right -= int(s * 0.5)
        text = fit(src.article(4000), body_font)
    else:
        text = carry

    # body: vertical columns, possibly in stacked tiers (分段)
    pitch = int(s * rng.uniform(*L["column_pitch"]))
    height = y1 - y0
    max_tiers = max(1, height // (s * 12))
    tiers = rng.choice([t for t in L["tiers"] if t <= max_tiers] or [1])
    if L.get("max_column_chars"):  # force short columns by stacking more tiers
        rows_full = max(1, height // int(s * 1.08))
        need = math.ceil(rows_full / L["max_column_chars"])
        tiers = max(tiers, min(need, max(1, height // (s * 3))))
    blk.tiers = tiers
    tier_h = height // tiers
    pos = 0
    for t in range(tiers):
        ty0 = y0 + t * tier_h
        ty1 = ty0 + tier_h - (int(s * 0.6) if t < tiers - 1 else 0)
        rows = max(1, (ty1 - ty0) // int(s * 1.08))
        x = right - pitch / 2
        while x - s / 2 >= x0 and pos < len(text):
            chunk = text[pos:pos + rows]
            bb = draw_vertical(draw, body_font, s, x, ty0, chunk)
            blk.columns.append(Column(bb, chunk, "body"))
            pos += len(chunk)
            x -= pitch
        if t < tiers - 1:
            draw.line((x0, ty1 + int(s * 0.3), right, ty1 + int(s * 0.3)), fill=0, width=1)
    return text[pos:] if pos < len(text) else None


def render_ad(draw, blk: Block, src: TextSource, fonts, rng, cfg, L):
    x0, y0, x1, y1 = blk.bbox
    p = cfg["pad"] + 4
    x0, y0, x1, y1 = x0 + p, y0 + p, x1 - p, y1 - p
    border(draw, (x0 - 4, y0 - 4, x1 + 4, y1 + 4), rng, L["ad_border_styles"], width=rng.choice([2, 3, 4]))
    bold, body = fonts["bold"], fonts["body"]
    w, h = x1 - x0, y1 - y0
    n_big = rng.randint(2, 5)
    big = fit(src.phrase(n_big, n_big), bold)
    bs = int(min(w * 0.45, h / (len(big) + 1) / 1.08, cfg["body_size"] * 5))
    bs = max(bs, cfg["body_size"])
    if w > h * 1.3:  # wide ad: horizontal brand name
        bs = int(min(h * 0.4, w / (len(big) + 1) / 1.15))
        bb = draw_horizontal_rtl(draw, bold, bs, x1 - bs * 0.2, y0 + bs * 0.7, big)
        blk.columns.append(Column(bb, big, "ad"))
        top, right = y0 + int(bs * 1.5), x1
    else:
        bb = draw_vertical(draw, bold, bs, (x0 + x1) / 2, y0 + int(bs * 0.2), big)
        blk.columns.append(Column(bb, big, "ad"))
        top, right = y0, x1
    s = max(10, int(cfg["body_size"] * rng.uniform(0.8, 1.0)))
    rows = max(1, (y1 - top) // int(s * 1.08))
    x = right - s
    k = 0
    while x - s / 2 > x0 and k < rng.randint(1, 6):
        if blk.columns[0].bbox[0] - 4 < x < blk.columns[0].bbox[2] + 4:
            x = blk.columns[0].bbox[0] - s
            continue
        chunk = fit(src.phrase(min(rows, 6), rows), body)
        bb = draw_vertical(draw, body, s, x, top + 2, chunk)
        blk.columns.append(Column(bb, chunk, "ad"))
        x -= int(s * 1.5)
        k += 1


def render_figure(img_arr, blk: Block, rng, cfg):
    x0, y0, x1, y1 = blk.bbox
    p = cfg["pad"] + 6
    x0, y0, x1, y1 = x0 + p, y0 + p, x1 - p, y1 - p
    if x1 - x0 < 10 or y1 - y0 < 10:
        return
    small = np.random.default_rng(rng.randrange(1 << 30)).random(((y1 - y0) // 12 + 1, (x1 - x0) // 12 + 1))
    tex = cv2.resize((small * 255).astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(tex, (0, 0), 6)
    tex = cv2.normalize(tex, None, 40, 230, cv2.NORM_MINMAX)
    img_arr[y0:y1, x0:x1] = np.minimum(img_arr[y0:y1, x0:x1], tex)


# --------------------------------------------------------------------------- degradation

def degrade(clean: np.ndarray, rng: random.Random, D: dict, strength: float) -> tuple[np.ndarray, dict]:
    """clean: uint8 grayscale, 255 = paper. Returns (uint8 RGB, which effects fired)."""
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    h, w = clean.shape
    ink = 1.0 - clean.astype(np.float32) / 255.0  # 1 = ink
    fired = {}

    u = rng.random()
    if u < D["ink_spread_prob"]:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8), iterations=1)
        fired["ink"] = "spread"
    elif u < D["ink_spread_prob"] + D["ink_erode_prob"]:
        ink = np.maximum(cv2.erode(ink, np.ones((2, 2), np.uint8)), ink * 0.6)
        fired["ink"] = "erode"
    else:
        fired["ink"] = "normal"
    low = cv2.resize(nrng.random((h // 64 + 2, w // 64 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    ink *= np.clip(1.0 - strength * D["fade"] * low, 0.5, 1.0)
    ink *= (nrng.random((h, w)) > strength * D["broken_type"]).astype(np.float32)

    fired["show_through"] = rng.random() < D["show_through_prob"]
    if fired["show_through"]:
        back = cv2.GaussianBlur(np.fliplr(ink), (0, 0), 2.5)
        ink = np.maximum(ink, back * D["show_through"] * strength)

    tone = np.array(rng.choice(D["paper_tones"]), np.float32)
    paper_noise = cv2.GaussianBlur(nrng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2) * D["paper_noise"] * strength
    paper = np.clip(tone[None, None, :] + paper_noise[..., None], 0, 255)
    fired["crease"] = rng.random() < D["crease_prob"]
    if fired["crease"]:
        yc = int(h * rng.uniform(0.3, 0.7))
        band = np.exp(-((np.arange(h) - yc) ** 2) / (2 * (h * 0.01) ** 2))[:, None, None]
        paper = paper * (1 - 0.15 * band)
    ink_color = np.array([30, 28, 25], np.float32)
    out = paper * (1 - ink[..., None]) + ink_color * ink[..., None]

    yy, xx = np.mgrid[0:h, 0:w]
    d = ((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2
    out *= (1 - D["vignette"] * strength * d)[..., None]

    out = np.clip(out, 0, 255).astype(np.uint8)
    sigma = rng.uniform(*D["blur"]) * strength
    fired["blur_sigma"] = round(float(sigma), 3)
    if sigma > 0.2:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    ang = rng.uniform(-D["rotation"], D["rotation"]) * strength
    fired["rotation_deg"] = round(float(ang), 3)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(out.astype(np.float32) + nrng.normal(0, D["scan_noise"] * strength, out.shape), 0, 255).astype(np.uint8)
    fired["grayscale"] = rng.random() < D["grayscale_prob"]
    if fired["grayscale"]:
        g = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
        out = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    fired["downscale"] = rng.random() < D["downscale_prob"]
    if fired["downscale"]:
        f = rng.uniform(*D["downscale"])
        fired["downscale_factor"] = round(float(f), 3)
        out = cv2.resize(cv2.resize(out, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA), (w, h))
    q = int(rng.uniform(*D["jpeg_quality"]))
    fired["jpeg_quality"] = q
    _, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), fired


# --------------------------------------------------------------------------- page

def cn_num(n: int) -> str:
    if n < 10:
        return NUMS[n]
    if n < 20:
        return "十" + (NUMS[n % 10] if n % 10 else "")
    return NUMS[n // 10] + "十" + (NUMS[n % 10] if n % 10 else "")


def new_masthead(rng: random.Random) -> dict:
    year, month, day = rng.randint(9, 30), rng.randint(1, 12), rng.randint(1, 28)
    gy = 1911 + year
    ganzhi = "甲乙丙丁戊己庚辛壬癸"[(gy - 4) % 10] + "子丑寅卯辰巳午未申酉戌亥"[(gy - 4) % 12]
    return {"name": rng.choice(PAPER_NAMES),
            "date": f"民國{cn_num(year)}年{cn_num(month)}月{cn_num(day)}日",
            "week": f"{ganzhi}年{cn_num(rng.randint(1, 12))}月{cn_num(rng.randint(1, 29))}日　星期" + rng.choice("一二三四五六日")}


def render_page(src: TextSource, fonts, rng: random.Random, C: dict, mast=None, page_num=None):
    P, L = C["page"], C["layout"]
    W, H = P["width"], P["height"]
    cfg = {"body_size": sample(rng, C["text"]["body_size"]), "pad": 8, "max_depth": sample(rng, L["max_depth"])}
    cfg["min_w"] = cfg["body_size"] * L["min_block_w_chars"]
    cfg["min_h"] = cfg["body_size"] * L["min_block_h_chars"]
    feats = {"n_horizontal_headlines": 0, "n_subheads": 0}
    img = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(img)
    margin = int(W * P["margin_frac"])
    header_cols: list[Column] = []

    mast = mast or new_masthead(rng)
    name, date, week = mast["name"], mast["date"], mast["week"]
    page_no = f"第{cn_num(page_num or rng.randint(1, 12))}版"
    mh = int(H * P["masthead_h_frac"])
    ny = margin + mh // 2
    ns = int(mh * 0.8)
    nb = draw_horizontal_rtl(draw, fonts["bold"], ns, W // 2 + ns * len(name) * 0.6, ny, name)
    hs = max(12, int(cfg["body_size"] * 1.1))
    db = draw_horizontal_rtl(draw, fonts["body"], hs, W - margin, ny, date, spacing=1.05)
    wb = draw_horizontal_rtl(draw, fonts["body"], hs, nb[0] - hs * 2, ny, week)
    pb = draw_horizontal_rtl(draw, fonts["body"], hs, margin + hs * len(page_no) * 1.2, ny, page_no)
    header_cols.append(Column(pb, page_no, "pageno"))
    for bb, t in sorted([(db, date), (nb, name), (wb, week)], key=lambda z: -z[0][2]):
        header_cols.append(Column(bb, t, "header"))
    top = margin + mh
    draw.line((margin, top, W - margin, top), fill=0, width=3)
    draw.line((margin, top + 5, W - margin, top + 5), fill=0, width=1)

    body = (margin, top + 10, W - margin, H - margin)
    draw.rectangle(body, outline=0, width=2)
    rects: list = []
    guillotine(body, 0, rng, cfg, L, rects)
    blocks: list[Block] = []
    for i, r in enumerate(rects):
        w, h = r[2] - r[0], r[3] - r[1]
        u = rng.random()
        kind = "figure" if u < L["p_figure"] and w * h < (W * H) * 0.12 else \
               "ad" if u < L["p_figure"] + L["p_ad"] else "article"
        blocks.append(Block(r, kind, order=i))
        if L["block_borders"]:
            draw.rectangle(r, outline=0, width=1)

    arr = np.array(img)
    for b in blocks:
        if b.kind == "figure":
            render_figure(arr, b, rng, cfg)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    carry, art_id = None, -1
    for b in blocks:
        if b.kind == "article":
            if carry is not None and rng.random() < L["p_continue"]:
                b.continuation, b.article_id = True, art_id
                carry = render_article(draw, b, src, fonts, rng, cfg, L, carry, feats)
            else:
                art_id += 1
                b.article_id = art_id
                carry = render_article(draw, b, src, fonts, rng, cfg, L, None, feats)
        elif b.kind == "ad":
            render_ad(draw, b, src, fonts, rng, cfg, L)
            carry = None

    body_cols = [len(c.text) for b in blocks for c in b.columns if c.kind == "body"]
    feats.update({
        "body_size": cfg["body_size"], "max_depth": cfg["max_depth"],
        "n_blocks": len(blocks),
        "n_articles": sum(1 for b in blocks if b.kind == "article" and not b.continuation),
        "n_ads": sum(1 for b in blocks if b.kind == "ad"),
        "n_figures": sum(1 for b in blocks if b.kind == "figure"),
        "n_continuations": sum(1 for b in blocks if b.continuation),
        "mean_tiers": round(statistics.mean([b.tiers for b in blocks if b.kind == "article"] or [0]), 2),
        "n_columns": len(body_cols),
        "mean_column_chars": round(statistics.mean(body_cols), 1) if body_cols else 0,
        "n_chars": sum(len(c.text) for b in blocks for c in b.columns) + sum(len(c.text) for c in header_cols),
    })
    return np.array(img), header_cols, blocks, cfg, feats


# --------------------------------------------------------------------------- output

def to_xml(pages) -> str:
    return ('<HistoricalDocument xmlns="http://example.com/historicaldocument">\n'
            "  <Metadata>\n    <Language>Chinese</Language>\n    <WritingDirection>ttb-rtl</WritingDirection>\n"
            "    <Script>Han (Hanzi, Kanji, Hanja)</Script>\n  </Metadata>\n"
            + "".join(page_xml(h, b) for h, b in pages) + "</HistoricalDocument>\n")


def page_xml(header_cols, blocks) -> str:
    def lines(cols, indent):
        return "".join(f"{indent}<Line>{escape(c.text)}</Line>\n" for c in cols if c.text)

    def heading(cols, indent):
        return "".join(f"{indent}<Heading>\n{indent}  <Line>{escape(c.text)}</Line>\n{indent}</Heading>\n"
                       for c in cols if c.text)

    page_no = [c for c in header_cols if c.kind == "pageno"]
    mast = [c for c in header_cols if c.kind != "pageno"]
    out = ["  <Page>\n"]
    if header_cols:  # a crop of a page (one article, one block) has no masthead and so no Header
        out += ["    <Header>\n",
                "".join(f"      <PageNumber>{escape(c.text)}</PageNumber>\n" for c in page_no),
                heading(mast, "      "), "    </Header>\n"]
    out.append("    <Body>\n")
    for b in blocks:
        if b.kind == "figure":
            continue
        heads = [c for c in b.columns if c.kind == "headline"]
        subs = [c for c in b.columns if c.kind == "subhead"]
        rest = [c for c in b.columns if c.kind not in ("headline", "subhead")]
        out.append(heading(heads, "      "))
        if subs:
            out.append("      <Paragraph>\n" + lines(subs, "        ") + "      </Paragraph>\n")
        if rest:
            out.append("      <Paragraph>\n" + lines(rest, "        ") + "      </Paragraph>\n")
    out.append("    </Body>\n  </Page>\n")
    return "".join(out)


def debug_overlay(clean: np.ndarray, blocks, header_cols, bold_spec: str) -> Image.Image:
    im = Image.fromarray(clean).convert("RGB")
    d = ImageDraw.Draw(im)
    path, _, idx = bold_spec.partition(":")
    f = ImageFont.truetype(path, 28, index=int(idx or 0))
    colors = {"article": (220, 40, 40), "ad": (40, 120, 220), "figure": (40, 170, 70)}
    for b in blocks:
        d.rectangle(b.bbox, outline=colors[b.kind], width=4)
        label = f"{b.order}" + (f" A{b.article_id}" if b.article_id >= 0 else "") + (" 續" if b.continuation else "")
        d.text((b.bbox[2] - 8, b.bbox[1] + 6), label, fill=colors[b.kind], font=f, anchor="ra")
    for c in header_cols:
        d.rectangle(c.bbox, outline=(200, 0, 200), width=2)
    return im


def resolve_fonts(C: dict) -> tuple[list[str], list[str]]:
    out = []
    for group in ("body", "bold"):
        specs = C["fonts"][group]
        found = [s for s in specs if os.path.exists(s.split(":")[0])]
        for s in specs:
            if s not in found:
                print(f"warning: font not found, skipping: {s}")
        if not found:
            raise SystemExit(f"no {group} font found. Linux: sudo apt install fonts-noto-cjk, "
                             f"or set fonts.{group} in the config to a font file path[:index]")
        out.append(found)
    return out[0], out[1]


def render_set(C: dict, out_dir: str, n: int, seed: int, debug: bool = False, quiet: bool = False) -> list[dict]:
    """Render n images under config C into out_dir. Returns the per-image metadata."""
    body_specs, bold_specs = resolve_fonts(C)
    files = [f for pat in C["text"]["corpus"] for f in glob.glob(pat)]
    if not files:
        raise SystemExit(f"no corpus files match {C['text']['corpus']}")
    rng = random.Random(seed)
    src = TextSource(files, rng, C["text"]["punct"])
    body_fonts = [Font(s) for s in body_specs]
    bold_fonts = [Font(s) for s in bold_specs]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(C, open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    P, D = C["page"], C["degrade"]
    pairs = [(1, 4), (2, 3), (5, 8), (6, 7)]
    metas = []
    for i in range(n):
        pid = f"synth_{seed:03d}_{i:05d}"
        fi = rng.randrange(len(body_fonts))
        fonts = {"body": body_fonts[fi], "bold": rng.choice(bold_fonts)}
        mast = new_masthead(rng)
        nums = rng.choice(pairs) if P["spread"] else (rng.randint(1, 12),)
        pages = [render_page(src, fonts, rng, C, mast, k) for k in nums]
        clean = np.concatenate([p[0] for p in pages], axis=1)
        strength = sample(rng, D["strength"])
        if strength > 0:
            img, fired = degrade(clean, rng, D, strength)
        else:
            img, fired = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB), {}
        Image.fromarray(img).save(os.path.join(out_dir, pid + ".jpg"), quality=92)
        open(os.path.join(out_dir, pid + ".xml"), "w", encoding="utf-8").write(to_xml([(h, b) for _, h, b, _, _ in pages]))

        # features: the values this image actually got (what the error analysis groups by)
        feats = {"n_pages": len(pages), "degrade_strength": round(float(strength), 3),
                 "font_body": os.path.basename(fonts["body"].path) + f":{fonts['body'].index}"}
        for k in pages[0][4]:  # combine the two pages of a spread: counts add up, sizes average
            vals = [p[4][k] for p in pages]
            if k == "max_depth":
                feats[k] = max(vals)
            elif k == "body_size" or k.startswith("mean_"):
                feats[k] = round(statistics.mean(vals), 2)
            else:
                feats[k] = sum(vals)
        feats.update({f"degrade_{k}": v for k, v in fired.items()})

        meta = {"id": pid, "width": P["width"] * len(pages), "height": P["height"], "features": feats,
                "fonts": {"body": fonts["body"].path, "bold": fonts["bold"].path}, "pages": []}
        for k, (_, h, b, cfg, _) in enumerate(pages):
            meta["pages"].append({
                "x_offset": k * P["width"], "config": cfg,
                "header": [{"bbox": c.bbox, "kind": c.kind, "text": c.text} for c in h],
                "blocks": [{"order": bl.order, "kind": bl.kind, "bbox": bl.bbox, "article_id": bl.article_id,
                            "continuation": bl.continuation, "tiers": bl.tiers,
                            "columns": [{"bbox": c.bbox, "kind": c.kind, "text": c.text} for c in bl.columns]}
                           for bl in b]})
        json.dump(meta, open(os.path.join(out_dir, pid + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        metas.append(meta)
        if debug:
            dbg = [np.array(debug_overlay(c, b, h, bold_specs[0])) for c, h, b, _, _ in pages]
            Image.fromarray(np.concatenate(dbg, axis=1)).save(os.path.join(out_dir, pid + "_debug.jpg"), quality=85)
        if not quiet:
            print(f"{pid}: {len(pages)} page(s), {feats['n_chars']} chars, {feats['n_blocks']} blocks, "
                  f"char size {feats['body_size']}px, columns ~{feats['mean_column_chars']} chars, degrade {strength:.2f}")
    return metas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON config; missing keys fall back to the built-in defaults (= configs/base.json)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override config values, e.g. layout.p_ad=0.5 degrade.strength=[1.2,1.8] text.punct=none")
    ap.add_argument("--corpus", nargs="*", help="shortcut for --set text.corpus=[...]")
    ap.add_argument("--out", default="data/synth/base")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", action="store_true", help="also save the clean image with block boxes + order")
    ap.add_argument("--print_config", action="store_true", help="print the resolved config and exit")
    a = ap.parse_args()

    C = load_config(a.config, a.set)
    if a.corpus:
        C["text"]["corpus"] = a.corpus
    if a.print_config:
        print(json.dumps(C, ensure_ascii=False, indent=1))
        return
    render_set(C, a.out, a.n, a.seed, a.debug)
    print(f"\nwrote {a.n} images to {a.out}/ (config saved as {a.out}/config.json)")


if __name__ == "__main__":
    main()
