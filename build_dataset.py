"""Build a mixed training set with the synthetic page renderer (render.py).

A training set is several KINDS of examples in fixed proportions, each drawn at one of three
DIFFICULTY levels. Both are set in a mix file (configs/training_mix.json).

Kinds
  spread   a two-page spread read whole (what the real test pages look like)
  page     a single page
  article  one article cut out of a page: its headline block plus the blocks it continues into;
           the rest of the page is blanked
  block    one block of a page (an article block or an ad), or a few neighbouring text columns
  replay   pages from CHURRO's own training set (other languages and document types), so the
           model keeps what it can already read. These are chosen by `replay`, not rendered.

Difficulty (applies to the rendered kinds)
  real_like  the base rules plus a random few of the rule changes that probe.py found to make
             pages harder for the original model while still looking like newspapers
  standard   the base rules (configs/base.json)
  easy       large type and light aging

Text: the corpus is split by document into a training part and a held-out part that is never
rendered into training images. Rendering test pages from each part separately shows whether a
fine-tuned model reads the page or recites text it saw in training. The held-out part is decided
once and then frozen: `corpus` can be run again after collecting more text, and only the training
part grows.

Output: <out>/<split>/shard-00000/ (or shard-00000.tar with --tar) holding <id>.jpg + <id>.xml,
and <out>/<split>/shard-00000.jsonl with one line per example (kind, difficulty, rule changes,
size, characters, features, and the run that built it).

Growing, stopping, checking
  - Every shard holds the kinds and difficulty levels in the mix's proportions and depends only on
    the mix, the text, the fonts and its own number. Any number of finished shards is a usable set;
    `--total 10000` now and `--total 20000` later gives a 20,000 set that contains the first one.
  - A shard counts as finished when its .jsonl exists (written last). A rerun skips finished shards
    and redoes a half-built one from its start. `verify` checks finished shards against their
    recorded sizes (`--deep`: decodes every image) and `--fix` removes broken ones for rebuilding.
  - <out>/mix.json and drawing_rules.json record what the set is made of; build_log.jsonl has one
    line per run: time, machine, command, code version, text version, fonts, library versions.
    A run with another mix, other drawing rules or other fonts than the earlier shards stops with
    an explanation; changed code, libraries or training text are reported.

  python build_dataset.py corpus                               # split the text
  python build_dataset.py render --shards 0 --shard_size 24 --out data/training_set_preview
  python build_dataset.py check  --n 20                        # spreads per difficulty level -> data/synth/check/
  python build_dataset.py check_report                         # density and characters vs. real pages; model scores
  python build_dataset.py render --total 10000 --workers 2 --tar --tmp /content/tmp   # the training set
  python build_dataset.py render --split test_heldout_text --shards 0        # test pages, unseen text
  python build_dataset.py render --split test_seen_text --shards 0           # test pages, training text
  python build_dataset.py replay --total 10000                 # which CHURRO training pages to mix in
  python build_dataset.py verify                               # is everything that was built complete?
  python build_dataset.py stats                                # what was built, and how
  python build_dataset.py list --kinds spread,page --n 5000 --out_file subset.jsonl   # a subset for one training run

Mix file keys
  total, shard_size        examples in the whole set (all kinds); rendered examples per shard
  kinds                    share of each kind (sums to 1)
  difficulty               share of each level; `set` = config overrides, `n_changes` = [lo, hi]
                           how many of `changes` a real_like example gets
  changes, exclusive       the named rule changes; groups that are never combined on one example
  max_chars                an example with more gold characters is redrawn (keeps the
                           transcription within the model's sequence length)
  legible                  an example is aged again, or redrawn, until its body text can still be
                           read off the pixels: min_char_px = smallest character size after a
                           low-resolution scan, max_blur_per_char_px = largest blur (sigma) per
                           pixel of character size. Remove the key to switch this off.
  article, block           smallest article / block worth cutting out; how often a block example
                           is a run of columns instead of a whole block
  text                     corpus files, held-out share, and the length long documents are cut to
  fonts                    font files to choose from (a font that is not installed is left out, and
                           later runs must find the same fonts as the first)
  replay                   balance 1 = sample each source in proportion to its size, 0 = the same
                           number from every source; run_length = neighbouring rows taken together
"""
from __future__ import annotations

import argparse
import collections
import copy
import glob
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import cv2
import numpy as np
from PIL import Image

import render as R

RENDERED = ("spread", "page", "article", "block")
PAIRS = [(1, 4), (2, 3), (5, 8), (6, 7)]  # page numbers that share a printed sheet (as in render.py)
PUNCT_BREAK = "。！？；，、"


# --------------------------------------------------------------------------- mix file

def load_mix(path: str) -> dict:
    M = json.load(open(path, encoding="utf-8"))
    for key in ("kinds", "difficulty"):
        shares = [v if key == "kinds" else v["share"] for v in M[key].values()]
        if abs(sum(shares) - 1) > 1e-6:
            raise SystemExit(f"{path}: the shares in '{key}' sum to {sum(shares):.3f}, not 1")
    unknown = [k for k in M["kinds"] if k not in RENDERED + ("replay",)]
    if unknown:
        raise SystemExit(f"{path}: unknown kinds {unknown}")
    return M


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_json(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def without_total(M: dict) -> dict:
    """`total` only says how much to build; two mixes that differ in nothing else give the same shards."""
    return {k: v for k, v in M.items() if k != "total"}


def write_json(obj, path: str):
    json.dump(obj, open(path + ".part", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(path + ".part", path)


def split_dir(M: dict) -> str:
    return os.path.join("data", "corpus", "splits", M["name"])


def text_part(split: str) -> str:
    return "heldout" if split.startswith("test_heldout") else "train"


def largest_remainder(shares: dict, n: int) -> dict:
    """Whole-number counts that add up to n and follow the shares as closely as possible."""
    total = sum(shares.values())
    exact = {k: n * v / total for k, v in shares.items()}
    counts = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)[:n - sum(counts.values())]:
        counts[k] += 1
    return counts


def n_shards(M: dict, shard_size: int) -> int:
    rendered = M["total"] * sum(v for k, v in M["kinds"].items() if k != "replay")
    return math.ceil(rendered / shard_size)


def shard_plan(M: dict, split: str, shard: int, shard_size: int) -> list[dict]:
    """The examples of one shard: kind and difficulty of each, in a fixed shuffled order."""
    rng = random.Random(f"{M['seed']}|{split}|{shard}|plan")
    kinds = largest_remainder({k: v for k, v in M["kinds"].items() if k != "replay"}, shard_size)
    jobs = []
    for kind, n in kinds.items():
        levels = largest_remainder({k: v["share"] for k, v in M["difficulty"].items()}, n)
        jobs += [{"kind": kind, "difficulty": lv} for lv, m in levels.items() for _ in range(m)]
    rng.shuffle(jobs)
    for j, job in enumerate(jobs):
        job.update(id=f"{split}-{shard:05d}-{j:04d}", seed=f"{M['seed']}|{split}|{shard}|{j}")
    return jobs


def with_difficulty(base: dict, M: dict, level: str, rng: random.Random, drop: tuple = ()) -> tuple[dict, list[str]]:
    """Config for one example at this difficulty level, and the names of the rule changes it got."""
    C = copy.deepcopy(base)
    spec = M["difficulty"][level]
    sets = dict(spec.get("set", {}))
    chosen: list[str] = []
    if "n_changes" in spec:
        names = [n for n in M["changes"] if n not in drop]
        rng.shuffle(names)
        k = rng.randint(*spec["n_changes"])
        for name in names:
            if len(chosen) >= k:
                break
            if any(name in g and any(c in g for c in chosen) for g in M.get("exclusive", [])):
                continue
            chosen.append(name)
        for name in chosen:
            sets.update(M["changes"][name])
    for key, val in sets.items():
        d = C
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return C, sorted(chosen)


# --------------------------------------------------------------------------- text split

def cut_long(text: str, size: int) -> list[str]:
    """Cut a long document into pieces of about `size` characters, at punctuation."""
    out, i = [], 0
    while len(text) - i > size * 1.5:
        j = i + size
        k = next((p + 1 for p in range(j, min(j + 200, len(text))) if text[p] in PUNCT_BREAK), j)
        out.append(text[i:k])
        i = k
    out.append(text[i:])
    return out


def shares_passages(text: str, other: str, seed: str) -> bool:
    """True if at least 2 of 5 random 24-character passages of `text` also occur in `other`."""
    rng = random.Random(seed)
    probes = [text[i:i + 24] for i in (rng.randrange(0, max(1, len(text) - 24)) for _ in range(5))]
    return sum(p in other for p in probes) >= 2


def write_part(path: str, docs: list[dict], chunk: int) -> dict:
    n = 0
    with open(path + ".part", "w", encoding="utf-8") as fh:
        for d in docs:
            for i, piece in enumerate(cut_long(d["text"], chunk)):
                fh.write(json.dumps({"id": f"{d['id']}#{i}", "title": d["title"], "text": piece}, ensure_ascii=False) + "\n")
                n += 1
    os.replace(path + ".part", path)
    return {"documents": len(docs), "pieces": n, "characters": sum(len(d["text"]) for d in docs), "sha1": sha1_file(path)}


def cmd_corpus(a):
    """Split the text by document into a training part and a held-out part.

    The first run decides which documents are held out. From then on the held-out part is frozen:
    running this again (for example after collecting more text) only rebuilds the training part,
    and leaves out any document that shares passages with the held-out text. Test pages rendered
    from the held-out part therefore stay unseen however much the training set grows."""
    M = load_mix(a.mix)
    T = M["text"]
    files = [f for pat in T["corpus"] for f in sorted(glob.glob(pat))]
    if not files:
        raise SystemExit(f"no corpus files match {T['corpus']} (build one with prepare_data.py wikisource)")
    docs, seen = [], set()
    for f in files:
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            h = hashlib.sha1(d["text"].encode()).hexdigest()
            if h not in seen and len(d["text"]) >= 20:  # exact duplicates are kept once
                seen.add(h)
                docs.append({"id": str(d.get("id", h[:12])), "title": d.get("title"), "text": d["text"], "h": h})
    out = split_dir(M)
    os.makedirs(out, exist_ok=True)
    info = os.path.join(out, "split.json")
    old = json.load(open(info, encoding="utf-8")) if os.path.exists(info) else None
    if old and a.reset:
        print("WARNING: --reset draws a new held-out part. Test pages already rendered from the old one "
              "(test_heldout_text) are no longer guaranteed unseen: render them again.")
        old = None
    print(f"{len(docs)} distinct documents from {len(files)} file(s)")
    if old is None:
        held = [d for d in docs if int(d["h"][:8], 16) % 10000 < T["heldout_share"] * 10000]
        held_h = {d["h"] for d in held}
        train = [d for d in docs if d["h"] not in held_h]
        # a held-out document whose passages also occur in the training text is not unseen: keep it in train
        train_text = "\n".join(d["text"] for d in train)
        back = [d for d in held if shares_passages(d["text"], train_text, d["h"])]
        back_h = {d["h"] for d in back}
        held = [d for d in held if d["h"] not in back_h]
        train += back
        summary = {"corpus": files, "documents": len(docs),
                   "heldout": write_part(os.path.join(out, "heldout.jsonl"), held, T["chunk_chars"]),
                   "heldout_documents": sorted(d["h"] for d in held), "history": []}
        note = f"{len(back)} held-out candidates shared passages with the training text and stay in train"
    else:
        held_h = set(old["heldout_documents"])
        held_text = "\n".join(json.loads(l)["text"] for l in open(os.path.join(out, "heldout.jsonl"), encoding="utf-8"))
        if sha1_file(os.path.join(out, "heldout.jsonl")) != old["heldout"]["sha1"]:
            raise SystemExit(f"{out}/heldout.jsonl is not the file this split was made with (it was edited or replaced). "
                             "Restore it, or run with --reset to start a new split.")
        cand = [d for d in docs if d["h"] not in held_h]
        drop_h = {d["h"] for d in cand if shares_passages(d["text"], held_text, d["h"])}
        train = [d for d in cand if d["h"] not in drop_h]
        summary = {**old, "corpus": files, "documents": len(docs)}
        note = (f"held-out part kept as it was (frozen); {len(drop_h)} documents left out of train "
                "because they share passages with it")
    summary["train"] = write_part(os.path.join(out, "train.jsonl"), train, T["chunk_chars"])
    if not summary["history"] or summary["history"][-1]["train_sha1"] != summary["train"]["sha1"]:
        summary["history"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "train_sha1": summary["train"]["sha1"],
                                   "train_characters": summary["train"]["characters"]})
    write_json(summary, info)
    for name in ("train", "heldout"):
        p = summary[name]
        print(f"  {name:8s} {p['documents']:6d} documents  {p['characters']:>12,} characters  -> {out}/{name}.jsonl")
    print("  " + note)
    if old and len(summary["history"]) > 1 and summary["history"][-1]["train_sha1"] != old["train"]["sha1"]:
        print(f"  training text changed: {old['train']['characters']:,} -> {summary['train']['characters']:,} characters. "
              "Shards already built keep their pages; new shards draw from the new text.")
    if summary["heldout"]["characters"] < 50_000:
        print("NOTE: the held-out text is small; test pages rendered from it will repeat passages.")


# --------------------------------------------------------------------------- one example

def merge_features(per_page: list[dict]) -> dict:
    """Combine the pages of a spread: counts add up, sizes average (same rule as render.py)."""
    feats = {"n_pages": len(per_page)}
    for k in per_page[0]:
        vals = [p[k] for p in per_page]
        if k == "max_depth":
            feats[k] = max(vals)
        elif k == "body_size" or k.startswith("mean_"):
            feats[k] = round(statistics.mean(vals), 2)
        else:
            feats[k] = sum(vals)
    return feats


def n_chars(blocks) -> int:
    return sum(len(c.text) for b in blocks for c in b.columns)


def cut_out(clean: np.ndarray, rects: list, rng: random.Random) -> np.ndarray:
    """Keep only the given rectangles of a clean page (the rest becomes blank paper) and crop to them."""
    H, W = clean.shape
    canvas = np.full_like(clean, 255)
    rects = [tuple(int(v) for v in r) for r in rects]
    for x0, y0, x1, y1 in rects:
        x0, y0 = max(0, x0), max(0, y0)
        canvas[y0:y1 + 1, x0:x1 + 1] = clean[y0:y1 + 1, x0:x1 + 1]
    m = rng.randint(6, 24)
    X0, Y0 = max(0, min(r[0] for r in rects) - m), max(0, min(r[1] for r in rects) - m)
    X1, Y1 = min(W, max(r[2] for r in rects) + 1 + m), min(H, max(r[3] for r in rects) + 1 + m)
    out = canvas[Y0:Y1, X0:X1]
    ph, pw = max(0, 64 - out.shape[0]), max(0, 64 - out.shape[1])  # the model needs a minimum image size
    if ph or pw:
        out = np.pad(out, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)), constant_values=255)
    return np.ascontiguousarray(out)


def pick_article(clean, blocks, cfg, rng, A):
    arts = collections.OrderedDict()
    for b in blocks:
        if b.kind == "article":
            arts.setdefault(b.article_id, []).append(b)
    cands = [bl for bl in arts.values() if n_chars(bl) >= A["min_chars"]]
    if not cands:
        return None
    # articles that continue into another block are the harder case, so they are picked more often
    bl = rng.choices(cands, weights=[A["multi_block_weight"] if len(x) > 1 else 1 for x in cands])[0]
    return cut_out(clean, [b.bbox for b in bl], rng), bl, {"n_article_blocks": len(bl)}


def pick_block(clean, blocks, cfg, rng, B):
    cands = [b for b in blocks if b.kind in ("article", "ad") and n_chars([b]) >= B["min_chars"]]
    if not cands:
        return None
    b = rng.choice(cands)
    if b.kind == "article" and rng.random() < B["p_columns"]:
        tiers = collections.OrderedDict()  # body columns of one tier share the same top edge
        for c in b.columns:
            if c.kind == "body" and c.text:
                tiers.setdefault(c.bbox[1], []).append(c)
        runs = [t for t in tiers.values() if len(t) >= 2]
        if runs:
            t = rng.choice(runs)
            k = rng.randint(min(B["columns"][0], len(t)), min(B["columns"][1], len(t)))
            s = rng.randrange(len(t) - k + 1)
            cols = t[s:s + k]
            px = int(cfg["body_size"] * 0.15) + 1  # less than half the gap to the next column
            rect = (min(c.bbox[0] for c in cols) - px, min(c.bbox[1] for c in cols) - 2,
                    max(c.bbox[2] for c in cols) + px, max(c.bbox[3] for c in cols) + 2)
            part = R.Block(rect, "article", columns=cols)
            return cut_out(clean, [rect], rng), [part], {"block_kind": "columns", "n_columns": k}
    return cut_out(clean, [b.bbox], rng), [b], {"block_kind": b.kind}


def draw(ctx: dict, kind: str, C: dict, rng: random.Random):
    """One example under config C. Returns (clean image, gold XML, features, layout or None)."""
    src = ctx["text"]
    src.rng = rng
    body = ctx["body_fonts"][rng.randrange(len(ctx["body_fonts"]))]
    fonts = {"body": body, "bold": rng.choice(ctx["bold_fonts"])}
    font_name = os.path.basename(body.path) + f":{body.index}"
    mast = R.new_masthead(rng)
    if kind in ("spread", "page"):
        nums = rng.choice(PAIRS) if kind == "spread" else (rng.randint(1, 12),)
        pages = [R.render_page(src, fonts, rng, C, mast, k) for k in nums]
        clean = np.concatenate([p[0] for p in pages], axis=1)
        xml = R.to_xml([(h, b) for _, h, b, _, _ in pages])
        feats = merge_features([p[4] for p in pages])
        layout = [{"x_offset": k * C["page"]["width"], "config": cfg,
                   "header": [{"bbox": c.bbox, "kind": c.kind, "text": c.text} for c in h],
                   "blocks": [{"order": bl.order, "kind": bl.kind, "bbox": bl.bbox, "article_id": bl.article_id,
                               "continuation": bl.continuation, "tiers": bl.tiers,
                               "columns": [{"bbox": c.bbox, "kind": c.kind, "text": c.text} for c in bl.columns]}
                              for bl in b]}
                  for k, (_, h, b, cfg, _) in enumerate(pages)]
        smallest = min(p[3]["body_size"] for p in pages)
        return clean, xml, {**feats, "min_body_size": smallest, "font_body": font_name}, layout
    for _ in range(8):  # a page almost always has a usable article / block; if not, draw another page
        clean, _, blocks, cfg, _ = R.render_page(src, fonts, rng, C, mast, rng.randint(1, 12))
        got = (pick_article(clean, blocks, cfg, rng, ctx["mix"]["article"]) if kind == "article"
               else pick_block(clean, blocks, cfg, rng, ctx["mix"]["block"]))
        if got:
            crop, part, feats = got
            xml = R.to_xml([([], part)])
            return crop, xml, {**feats, "body_size": cfg["body_size"], "min_body_size": cfg["body_size"],
                               "n_chars": n_chars(part), "font_body": font_name}, None
    raise RuntimeError(f"no usable {kind} found in 8 pages; check the mix file's '{kind}' settings")


def legible(M: dict, char_px: float, fired: dict) -> bool:
    """Can the body text still be read off the pixels? Two limits (mix file, "legible"):
    the characters' size after a low-resolution scan, and the blur relative to that size."""
    G = M.get("legible")
    if not G:
        return True
    eff = char_px * (fired.get("downscale_factor", 1.0) if fired.get("downscale") else 1.0)
    return eff >= G["min_char_px"] and fired.get("blur_sigma", 0.0) <= G["max_blur_per_char_px"] * eff


def peek_aging(rng: random.Random, D: dict) -> dict:
    """The blur and resolution that render.degrade() would give for this random state, without
    doing the image work. Replays degrade()'s random draws, in its order, on a copy of the
    generator; make_example() checks the prediction against what degrade() then really did."""
    r = random.Random()
    r.setstate(rng.getstate())
    strength = R.sample(r, D["strength"])
    if not strength > 0:
        return {"blur_sigma": 0.0, "downscale": False}
    r.randrange(1 << 30)            # seed of the numpy generator
    r.random()                      # ink spread / erosion
    r.random()                      # show-through
    r.choice(D["paper_tones"])
    if r.random() < D["crease_prob"]:
        r.uniform(0.3, 0.7)
    out = {"blur_sigma": round(float(r.uniform(*D["blur"]) * strength), 3)}
    r.uniform(-D["rotation"], D["rotation"])
    r.random()                      # grayscale
    out["downscale"] = r.random() < D["downscale_prob"]
    if out["downscale"]:
        out["downscale_factor"] = round(float(r.uniform(*D["downscale"])), 3)
    return out


RELAX = ("low_res", "small_type", "heavy_aging")  # given up in this order when no aging stays legible


def make_example(ctx: dict, job: dict, folder: str, layout: bool = False) -> dict:
    """Render one planned example into `folder`; returns its manifest row.

    A draw is thrown away and repeated when its transcription is longer than max_chars, or when
    none of 12 agings of it would leave the body text legible. An example that keeps failing loses
    the rule changes that cause it: small type after three draws that were too long, and one of
    RELAX after every third draw that could not stay legible."""
    M = ctx["mix"]
    redrawn = {"too_long": 0, "not_legible": 0}
    for attempt in range(15):
        drop = RELAX[:redrawn["not_legible"] // 3] + (("small_type",) if redrawn["too_long"] >= 3 else ())
        rng = random.Random(f"{job['seed']}|{attempt}")
        C, changes = with_difficulty(ctx["base"], M, job["difficulty"], rng, drop)
        clean, xml, feats, lay = draw(ctx, job["kind"], C, rng)
        if feats["n_chars"] > M["max_chars"]:
            redrawn["too_long"] += 1
            continue
        D = C["degrade"]
        for t in range(12):  # the page is kept; only its aging is drawn again
            arng = random.Random(f"{job['seed']}|{attempt}|aging|{t}")
            ahead = peek_aging(arng, D)
            if legible(M, feats["min_body_size"], ahead):
                break
        else:
            redrawn["not_legible"] += 1
            continue
        strength = R.sample(arng, D["strength"])
        if strength > 0:
            img, fired = R.degrade(clean, arng, D, strength)
            if (fired["blur_sigma"], fired.get("downscale_factor")) != (ahead["blur_sigma"], ahead.get("downscale_factor")):
                raise RuntimeError("render.degrade() no longer draws its random numbers in the order "
                                   "peek_aging() assumes; update peek_aging() in build_dataset.py")
        else:
            img, fired = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB), {}
        break
    else:
        raise RuntimeError(f"{job['id']}: no acceptable draw in 15 attempts ({redrawn}); "
                           "loosen max_chars or legible in the mix file")
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=92)
    open(os.path.join(folder, job["id"] + ".jpg"), "wb").write(buf.getvalue())
    open(os.path.join(folder, job["id"] + ".xml"), "w", encoding="utf-8").write(xml)
    feats.update({"degrade_strength": round(float(strength), 3), **{f"degrade_{k}": v for k, v in fired.items()},
                  **{f"change_{name}": name in changes for name in M["changes"]}})
    row = {"id": job["id"], "kind": job["kind"], "difficulty": job["difficulty"], "changes": changes,
           "image": job["id"] + ".jpg", "gold": job["id"] + ".xml",
           "width": int(img.shape[1]), "height": int(img.shape[0]),
           "n_chars": feats["n_chars"], "n_lines": xml.count("<Line>"), "bytes": len(buf.getvalue()),
           "gold_bytes": len(xml.encode("utf-8")), "redrawn": redrawn, "features": feats}
    if layout and lay is not None:
        json.dump({"id": job["id"], "width": row["width"], "height": row["height"], "features": feats, "pages": lay},
                  open(os.path.join(folder, job["id"] + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    return row


# --------------------------------------------------------------------------- shards

CTX: dict = {}


def make_ctx(M: dict, split: str, quiet: bool = False) -> dict:
    base = R.load_config(M["base_config"], [])
    if "fonts" in M:
        base["fonts"] = M["fonts"]
    part = os.path.join(split_dir(M), text_part(split) + ".jsonl")
    if not os.path.exists(part):
        raise SystemExit(f"{part} not found: run `python build_dataset.py corpus` first")
    wanted = sorted(set(base["fonts"]["body"]) | set(base["fonts"]["bold"]))
    settings = copy.deepcopy(base)  # the drawing rules without machine-specific paths, for the record
    base["text"]["corpus"] = [part]
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        body, bold = R.resolve_fonts(base)
    found = sorted(set(body) | set(bold))
    if not quiet:
        print(f"fonts: {len(set(body))} for body text, {len(set(bold))} for headlines")
    return {"mix": M, "base": base, "settings": settings, "text_file": part,
            "text": R.TextSource([part], random.Random(0), base["text"]["punct"]),
            "body_fonts": [R.Font(s) for s in body], "bold_fonts": [R.Font(s) for s in bold],
            "fonts_found": found, "fonts_missing": [f for f in wanted if f not in found]}


def provenance(ctx: dict, split: str) -> dict:
    """Everything that decides what the pixels of a shard look like, in a form that can be compared."""
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        try:
            return subprocess.run(["git", "-C", here, *args], capture_output=True, text=True, timeout=30).stdout.strip() or None
        except Exception:
            return None

    import PIL
    from PIL import features
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_uncommitted_changes": bool(git("status", "--porcelain", "--", "build_dataset.py", "render.py", "configs")),
            "code": sha1_json([sha1_file(os.path.join(here, f)) for f in ("build_dataset.py", "render.py")])[:12],
            "mix": sha1_json(without_total(ctx["mix"]))[:12], "drawing_rules": sha1_json(ctx["settings"])[:12],
            "text_part": text_part(split), "text": sha1_file(ctx["text_file"])[:12],
            "fonts": ctx["fonts_found"], "fonts_missing": ctx["fonts_missing"],
            "versions": {"python": platform.python_version(), "pillow": PIL.__version__,
                         "freetype": features.version("freetype2"), "opencv": cv2.__version__, "numpy": np.__version__}}


def read_log(out: str) -> list[dict]:
    path = os.path.join(out, "build_log.jsonl")
    if not os.path.exists(path):
        return []
    runs = []
    for line in open(path, encoding="utf-8"):
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut off by a crash
    return runs


def check_against_earlier_runs(out: str, now: dict, force: bool):
    """Shards of one set must be drawn the same way. Different fonts or drawing rules stop the run;
    changed code, libraries or text are reported."""
    runs = read_log(out)
    if not runs:
        if now["fonts_missing"]:
            print("NOTE: these fonts of the mix file are not installed and will not be used in this set:")
            for f in now["fonts_missing"]:
                print("        " + f)
        return
    last = runs[-1]
    stop = []
    if last["fonts"] != now["fonts"]:
        gone = [f for f in last["fonts"] if f not in now["fonts"]]
        new = [f for f in now["fonts"] if f not in last["fonts"]]
        stop.append("the fonts found on this machine differ from the run that built the earlier shards"
                    + (f"\n    missing now: {gone}" if gone else "") + (f"\n    extra now: {new}" if new else "")
                    + "\n    Install the same fonts (notebook step 2) and run again.")
    if last["drawing_rules"] != now["drawing_rules"]:
        stop.append("the drawing rules (the base config, or the font list of the mix file) changed since the earlier shards were built")
    same_part = [r for r in runs if r["text_part"] == now["text_part"]]
    if now["text_part"] == "heldout" and same_part and same_part[-1]["text"] != now["text"]:
        stop.append("the held-out text is not the one the earlier test pages were rendered from")
    if stop:
        text = "This run would not match the earlier shards in " + os.path.abspath(out) + ":\n  - " + "\n  - ".join(stop)
        if not force:
            raise SystemExit(text + "\nUse another --out for a different set, or --force to mix them anyway.")
        print("WARNING: " + text)
    if last["code"] != now["code"]:
        print(f"NOTE: the code changed since the last run (commit {str(last['git_commit'])[:8]} -> {str(now['git_commit'])[:8]}); "
              "new shards may be drawn differently from the earlier ones.")
    if last["versions"] != now["versions"]:
        diff = {k: (last["versions"].get(k), v) for k, v in now["versions"].items() if last["versions"].get(k) != v}
        print(f"NOTE: library versions changed since the last run: {diff}")
    if now["text_part"] == "train" and same_part and same_part[-1]["text"] != now["text"]:
        print("NOTE: the training text changed since the last run (corpus was rebuilt); new shards draw from the new text.")


def init_worker(M, split):
    cv2.setNumThreads(1)  # one process per core already
    CTX.update(make_ctx(M, split, quiet=True))


def run_shard(task) -> dict:
    split, shard, shard_size, out, tmp, tar, layout, run = task
    name = f"shard-{shard:05d}"
    manifest = os.path.join(out, split, name + ".jsonl")
    t0 = time.time()
    work = os.path.join(tmp or os.path.join(out, split), name)
    shutil.rmtree(work, ignore_errors=True)  # a half-finished shard is redone from the start
    os.makedirs(work)
    rows = [{**make_example(CTX, job, work, layout), "split": split, "shard": name, "build": run}
            for job in shard_plan(CTX["mix"], split, shard, shard_size)]
    if tar:
        local = work + ".tar"
        with tarfile.open(local, "w") as t:
            for f in sorted(os.listdir(work)):
                t.add(os.path.join(work, f), arcname=f)
        size = os.path.getsize(local)
        for r in rows:
            r["tar_bytes"] = size  # lets `verify` notice a truncated upload without opening the file
        dest = os.path.join(out, split, name + ".tar")
        shutil.copyfile(local, dest + ".part")
        if os.path.getsize(dest + ".part") != size:
            raise OSError(f"{dest}: copy is incomplete (disk full?)")
        os.replace(dest + ".part", dest)
        os.remove(local)
        shutil.rmtree(work)
    elif tmp:  # rendered on a local disk, kept as plain files: move the whole folder over
        dest = os.path.join(out, split, name)
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(work, dest)
        shutil.rmtree(work)
    with open(manifest + ".part", "w", encoding="utf-8") as fh:  # written last: its presence means "done"
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(manifest + ".part", manifest)
    return {"shard": shard, "n": len(rows), "chars": sum(r["n_chars"] for r in rows),
            "bytes": sum(r["bytes"] for r in rows), "seconds": time.time() - t0}


def parse_shards(spec: str, total: int) -> list[int]:
    if spec == "all":
        return list(range(total))
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += range(int(lo), int(hi or lo) + 1)
    return out


def cmd_render(a):
    M = load_mix(a.mix)
    if a.total:
        M["total"] = a.total
    kept = os.path.join(a.out, "mix.json")  # one output folder = one mix: never blend two by accident
    earlier = json.load(open(kept, encoding="utf-8")) if os.path.exists(kept) else None
    size = a.shard_size or (earlier or M)["shard_size"]
    record = {**M, "shard_size": size}
    if earlier and without_total(earlier) != without_total(record) and not a.force:
        changed = sorted(k for k in set(earlier) | set(record) if k != "total" and earlier.get(k) != record.get(k))
        raise SystemExit(f"{a.out} was built with a different mix (changed: {', '.join(changed)}). "
                         "Use another --out for the new mix, or --force to continue anyway.")
    shards = parse_shards(a.shards, n_shards(M, size))
    os.makedirs(os.path.join(a.out, a.split), exist_ok=True)
    if a.tmp:
        os.makedirs(a.tmp, exist_ok=True)
    ctx = make_ctx(M, a.split)  # fails early if the text or every font is missing
    now = provenance(ctx, a.split)
    check_against_earlier_runs(a.out, now, a.force)
    write_json({**record, "total": max(record["total"], earlier["total"]) if earlier else record["total"]}, kept)
    write_json(ctx["settings"], os.path.join(a.out, "drawing_rules.json"))

    done = [s for s in shards if os.path.exists(os.path.join(a.out, a.split, f"shard-{s:05d}.jsonl"))]
    todo = [s for s in shards if s not in done]
    plan = shard_plan(M, a.split, shards[0], size)
    print(f"[{a.split}] {len(shards)} shard(s) of {size} ({len(shards) * size:,} rendered examples): per shard "
          + ", ".join(f"{k} {sum(j['kind'] == k for j in plan)}" for k in RENDERED)
          + f"; text = {text_part(a.split)} part")
    if done:
        print(f"  {len(done)} shard(s) already finished, skipped; {len(todo)} to build")
    if not todo:
        print(f"nothing to do: {a.out}/{a.split}/")
        return
    free = shutil.disk_usage(a.out).free
    need = len(todo) * 0.52e6 * size  # about half a megabyte of JPEG per example
    if free < need * 1.1:
        print(f"WARNING: about {need / 1e9:.1f} GB needed for {len(todo)} shard(s), {free / 1e9:.1f} GB free in {a.out}")
    run = time.strftime("%Y%m%dT%H%M%S") + "-" + os.urandom(2).hex()
    with open(os.path.join(a.out, "build_log.jsonl"), "a", encoding="utf-8") as fh:  # before any shard is built
        fh.write(json.dumps({"run": run, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
                             "command": sys.argv[1:], "split": a.split, "shards": todo, "shard_size": size, **now},
                            ensure_ascii=False) + "\n")
    tasks = [(a.split, s, size, a.out, a.tmp, a.tar, a.layout, run) for s in todo]
    t0, built = time.time(), 0
    with ProcessPoolExecutor(min(a.workers, len(todo)), initializer=init_worker, initargs=(M, a.split)) as pool:
        futures = [pool.submit(run_shard, t) for t in tasks]
        try:
            for f in as_completed(futures):
                r = f.result()
                built += 1
                left = (time.time() - t0) / built * (len(todo) - built)
                print(f"  shard {r['shard']:5d}: {r['n']} examples, {r['chars']:,} characters, {r['bytes'] / 1e6:.0f} MB, "
                      f"{r['seconds']:.0f} s ({built}/{len(todo)} done, about {left / 60:.0f} min left)", flush=True)
        except BrokenProcessPool:
            raise SystemExit("A worker process died (usually: out of memory). The finished shards are kept. "
                             "Run the same command again; use a smaller --workers if it happens again.")
        except OSError as e:
            for f in futures:
                f.cancel()
            raise SystemExit(f"Could not write a shard: {e}\nThe finished shards are kept. Free some space in "
                             f"{a.out} (or fix the drive connection) and run the same command again.")
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    print(f"finished: {a.out}/{a.split}/  (run {run})")


# --------------------------------------------------------------------------- realism check

def cmd_check(a):
    """Spreads at each difficulty level as plain folders, to be read by crop_diagnostic.py."""
    M = load_mix(a.mix)
    ctx = make_ctx(M, "check")
    for level in M["difficulty"]:
        folder = os.path.join(a.out, level)
        os.makedirs(folder, exist_ok=True)
        for i in range(a.n):
            pid = f"check_{level}_{i:03d}"
            if os.path.exists(os.path.join(folder, pid + ".json")):
                continue
            row = make_example(ctx, {"id": pid, "kind": "spread", "difficulty": level,
                                     "seed": f"{M['seed']}|check|{level}|{i}"}, folder)
            json.dump({"id": pid, "width": row["width"], "height": row["height"], "changes": row["changes"],
                       "features": row["features"]},
                      open(os.path.join(folder, pid + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{level}: {a.n} spreads in {folder}")


def text_density(folder: str) -> dict | None:
    """How much text a folder of pages (<id>.jpg + <id>.xml) holds per megapixel. Needs no model."""
    import churro_eval as E
    per_page = []
    for x in sorted(glob.glob(os.path.join(folder, "*.xml"))):
        if os.path.exists(x[:-4] + ".jpg"):
            w, h = Image.open(x[:-4] + ".jpg").size
            chars = len(E.flat_text(open(x, encoding="utf-8").read()).replace(" ", ""))
            per_page.append((chars, w * h / 1e6))
    if not per_page:
        return None
    sizes = [json.load(open(f, encoding="utf-8")).get("features", {}).get("min_body_size")
             for f in glob.glob(os.path.join(folder, "*.json"))]
    sizes = [v for v in sizes if v]
    return {"pages": len(per_page), "megapixels": statistics.median(m for _, m in per_page),
            "chars": statistics.median(c for c, _ in per_page),
            "chars_per_mp": statistics.median(c / m for c, m in per_page),
            "char_px": statistics.mean(sizes) if sizes else None}


def is_han(c: str) -> bool:
    return "\u3400" <= c <= "\u9fff" or "\U00020000" <= c <= "\U0002ffff"


def character_coverage(real_pages: str, M: dict) -> list[str]:
    """Which Chinese characters of the real pages never occur in the training text (so no rendered
    training image can show them)."""
    import churro_eval as E
    real = collections.Counter()
    for x in glob.glob(os.path.join(real_pages, "*.xml")):
        real.update(c for c in E.flat_text(open(x, encoding="utf-8").read()) if is_han(c))
    train_file = os.path.join(split_dir(M), "train.jsonl")
    if not real or not os.path.exists(train_file):
        return []
    train = collections.Counter()
    for line in open(train_file, encoding="utf-8"):
        train.update(c for c in json.loads(line)["text"] if is_han(c))
    missing = {c: n for c, n in real.items() if c not in train}
    rare = {c: n for c, n in real.items() if 0 < train.get(c, 0) < 20}
    occ = sum(real.values())
    # does the training text contain the real pages' own text? (it should not: they are what is tested)
    han = lambda t: "".join(c for c in t if is_han(c))
    train_text = han("".join(json.loads(l)["text"] for l in open(train_file, encoding="utf-8")))
    rng, probes = random.Random(0), []
    for x in sorted(glob.glob(os.path.join(real_pages, "*.xml"))):
        t = han(E.flat_text(open(x, encoding="utf-8").read()))
        probes += [t[i:i + 16] for i in (rng.randrange(0, max(1, len(t) - 16)) for _ in range(40)) if len(t) > 16]
    shared = sum(p in train_text for p in probes)
    return ["Characters (no model involved)", "",
            f"The real pages use {len(real):,} distinct Chinese characters ({occ:,} occurrences); the training text has {len(train):,}.",
            f"- {len(missing):,} of the real pages' characters ({sum(missing.values()) / occ:.1%} of occurrences) never occur in the training text: "
            + "".join(c for c, _ in sorted(missing.items(), key=lambda kv: -kv[1])[:60]),
            f"- a further {len(rare):,} ({sum(rare.values()) / occ:.1%} of occurrences) occur fewer than 20 times in it.",
            f"- {shared} of {len(probes)} 16-character passages sampled from the real pages also occur in the training text "
            "(it should be 0 or close: otherwise the training text contains the pages the model is tested on).", ""]


def cmd_check_report(a):
    """Comparisons with real pages: how densely the difficulty levels are printed and which characters
    of the real pages the training text lacks (no model needed), and how well the original model reads
    each level (after crop_diagnostic.py)."""
    out = []
    levels = sorted(d for d in glob.glob(os.path.join(a.pages, "*")) if os.path.isdir(d))
    rows = [("real dev pages", text_density(a.real_pages))] + [(os.path.basename(d), text_density(d)) for d in levels]
    rows = [(n, d) for n, d in rows if d]
    if rows:
        out += ["Text density (no model involved)", "",
                "| pages | images | megapixels | characters | characters per megapixel | body character size (px) |", "|---|---|---|---|---|---|"]
        out += [f"| {n} | {d['pages']} | {d['megapixels']:.1f} | {d['chars']:,.0f} | {d['chars_per_mp']:,.0f} | "
                + (f"{d['char_px']:.1f}" if d["char_px"] else "unknown") + " |" for n, d in rows]
        out += ["", "Medians per folder. If the real pages hold more characters per megapixel than every level, their "
                    "characters are smaller than anything rendered here; otherwise the level with the closest density "
                    "has about the same character size.", ""]
    out += character_coverage(a.real_pages, load_mix(a.mix))
    real = json.load(open(a.real)).get("full") if a.real and os.path.exists(a.real) else None
    cols = ["ngram4_precision", "ngram4_recall", "char_f1", "nls", "complete_xml"]
    found = sorted(glob.glob(os.path.join(a.results, "*", "summary.json")))
    if found:
        out += ["How the model reads them", "", "| pages | " + " | ".join(cols) + " | vs. real pages |", "|---|" + "---|" * (len(cols) + 1)]
        if real:
            out.append("| real dev pages | " + " | ".join(f"{real[c] * 100:.1f}%" if real.get(c) is not None else "-" for c in cols) + " | reference |")
        for f in found:
            s = json.load(open(f))["full"]
            if real:
                gap = s["ngram4_precision"] - real["ngram4_precision"]
                verdict = ("about as hard" if abs(gap) <= a.tol else "easier" if gap > 0 else "harder") + f" ({gap * 100:+.1f} pts)"
            else:
                verdict = "no real-page result given"
            out.append(f"| {os.path.basename(os.path.dirname(f))} | " + " | ".join(f"{s[c] * 100:.1f}%" for c in cols) + f" | {verdict} |")
        out += ["", "ngram4_precision = share of the 4-character sequences the model wrote that are really on the page. "
                    f"A level counts as about as hard as real pages when it is within {a.tol * 100:.0f} points."]
    else:
        out.append(f"No model results in {a.results}/ yet (run crop_diagnostic.py on each level, see the notebook).")
    text = "\n".join(out)
    os.makedirs(a.results, exist_ok=True)
    open(os.path.join(a.results, "check.md"), "w", encoding="utf-8").write(text)
    print(text)


# --------------------------------------------------------------------------- replay

def read_selected(fs, path: str, columns: list[str], rows: list[int]) -> dict:
    """Read some rows of a parquet file, touching only the row groups that hold them."""
    import pyarrow.parquet as pq
    out, start = {}, 0
    with fs.open(path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        cols = [c for c in columns if c in pf.schema_arrow.names]
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            local = sorted(r - start for r in rows if start <= r < start + n)
            if local:
                recs = pf.read_row_group(g, columns=cols).take(local).to_pylist()
                out.update({start + r: rec for r, rec in zip(local, recs)})
            start += n
    return out


def cmd_replay(a):
    """Choose pages of CHURRO's training set to mix in, spread over all of its sources.

    Asking for more than were chosen before keeps the earlier choice and adds to it, so a bigger
    set always contains the smaller one."""
    import churro_eval as E
    import prepare_data as P
    M = load_mix(a.mix)
    S = M.get("replay", {})
    n = a.n or round((a.total or M["total"]) * M["kinds"].get("replay", 0))
    out = os.path.join(a.out, "replay")
    os.makedirs(out, exist_ok=True)
    ids_file = os.path.join(out, "replay_ids.jsonl")
    fs, root = P.open_fs(a.root)
    picked = [] if a.force or not os.path.exists(ids_file) else [json.loads(l) for l in open(ids_file, encoding="utf-8")]
    if len(picked) >= n:
        print(f"already chosen: {len(picked)} examples in {ids_file}")
    else:
        files = P.split_files(fs, root, "train")  # the train split only: dev and test pages are never mixed in
        by_source = collections.defaultdict(list)
        for i, f in enumerate(files, 1):
            for row, r in enumerate(P.read_rows(fs, f, P.META)):
                by_source[str(r.get("dataset_id"))].append({"file": f, "row": row, **{k: r.get(k) for k in P.META}})
            if i % 10 == 0 or i == len(files):
                print(f"  read the metadata of {i}/{len(files)} files")
        have = collections.Counter(str(p.get("dataset_id")) for p in picked)
        used = {(p["file"], p["row"]) for p in picked}
        rng = random.Random(f"{M['seed']}|replay|{len(picked)}")
        n = min(n, sum(map(len, by_source.values())))
        weight = {s: len(v) ** S.get("balance", 0.5) for s, v in by_source.items()}
        quota = largest_remainder(weight, n)
        spare = {s: len(v) - have[s] for s, v in by_source.items()}
        want = {s: max(0, min(quota[s], len(by_source[s])) - have[s]) for s in by_source}
        short = (n - len(picked)) - sum(want.values())  # sources too small for their share: hand it to the others
        for s in sorted(by_source, key=lambda s: -weight[s]) * 50:
            if short <= 0:
                break
            if want[s] < spare[s]:
                want[s] += 1
                short -= 1
        added = []
        for s in sorted(by_source):
            rows = by_source[s]
            free = [i for i, r in enumerate(rows) if (r["file"], r["row"]) not in used]
            taken = set()
            while len(taken) < want[s]:  # short runs of neighbouring rows: they sit in the same part of the file
                start = rng.randrange(len(free))
                taken.update(free[start:start + min(S.get("run_length", 8), want[s] - len(taken))])
            added += [rows[i] for i in sorted(taken)]
        with open(ids_file + ".part", "w", encoding="utf-8") as fh:
            for p_ in picked + added:
                fh.write(json.dumps(p_, ensure_ascii=False) + "\n")
        os.replace(ids_file + ".part", ids_file)
        print(f"chose {len(added)} more examples ({len(picked)} kept from before): {len(picked) + len(added)} in all, "
              f"from {len({str(p_.get('dataset_id')) for p_ in picked + added})} of {len(by_source)} sources -> {ids_file}")
        picked += added
    for col in ("main_language", "document_type"):
        print(f"  {col}: {dict(collections.Counter(p.get(col) for p in picked).most_common(12))}")
    if not a.export:
        print("ids only. Add --export to save the images and transcriptions as well.")
        return
    folder = os.path.join(out, "files")
    os.makedirs(folder, exist_ok=True)
    name = lambda p: "replay-" + str(p["example_id"]).replace("/", "__")
    by_file = collections.defaultdict(list)
    for p in picked:
        if not (os.path.exists(os.path.join(folder, name(p) + ".jpg")) and os.path.exists(os.path.join(folder, name(p) + ".xml"))):
            by_file[p["file"]].append(p)
    print(f"  {len(picked) - sum(map(len, by_file.values()))} already saved, {sum(map(len, by_file.values()))} to download")
    for i, (f, ps) in enumerate(sorted(by_file.items()), 1):
        recs = read_selected(fs, f, ["example_id", "image"] + P.TEXT, [p["row"] for p in ps])
        for p in ps:
            r = recs[p["row"]]
            if str(r["example_id"]) != str(p["example_id"]):
                raise SystemExit(f"{f} row {p['row']} is now {r['example_id']}, not {p['example_id']}: the dataset changed; "
                                 "choose again with --force")
            data = r["image"].get("bytes") if isinstance(r["image"], dict) else r["image"]
            gold = r.get(S.get("gold_column", "cleaned_transcription")) or r.get("original_transcription") or ""
            open(os.path.join(folder, name(p) + ".xml"), "w", encoding="utf-8").write(gold)
            Image.open(io.BytesIO(data)).convert("RGB").save(os.path.join(folder, name(p) + ".jpg.part"), format="JPEG", quality=95)
            os.replace(os.path.join(folder, name(p) + ".jpg.part"), os.path.join(folder, name(p) + ".jpg"))  # the image last
        print(f"  [{i}/{len(by_file)}] {os.path.basename(f)}: {len(ps)} examples")
    rows_out = []
    for p in picked:
        gold = open(os.path.join(folder, name(p) + ".xml"), encoding="utf-8").read()
        w, h = Image.open(os.path.join(folder, name(p) + ".jpg")).size
        rows_out.append({"id": name(p), "kind": "replay", "difficulty": None, "changes": [], "image": name(p) + ".jpg",
                         "gold": name(p) + ".xml", "width": w, "height": h,
                         "n_chars": len(E.flat_text(gold).replace(" ", "")), "n_lines": gold.count("<Line"),
                         "bytes": os.path.getsize(os.path.join(folder, name(p) + ".jpg")), "split": "replay", "shard": "files",
                         "features": {k: p.get(k) for k in ("main_language", "document_type", "dataset_id")}})
    with open(os.path.join(out, "replay.jsonl.part"), "w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(os.path.join(out, "replay.jsonl.part"), os.path.join(out, "replay.jsonl"))
    print(f"saved: {len(rows_out)} examples in {folder}/ (manifest: {out}/replay.jsonl)")


# --------------------------------------------------------------------------- stats

def approx_tokens(row: dict) -> int:
    """Rough sequence length of one example for a Qwen 2.5 VL model: one image token per 28x28
    pixels (CHURRO caps images at 5,120 of them), about 1.1 tokens per character and 7 per line
    of XML. Use --tokenizer for exact text lengths."""
    image = min(5120, math.ceil(row["width"] / 28) * math.ceil(row["height"] / 28))
    return int(image + 1.1 * row["n_chars"] + 7 * row["n_lines"] + 40)


def cmd_stats(a):
    files = sorted(glob.glob(os.path.join(a.out, a.split, "shard-*.jsonl")))
    rows = [json.loads(l) for f in files for l in open(f, encoding="utf-8")]
    if not rows:
        raise SystemExit(f"no finished shards in {a.out}/{a.split}/")
    replay = os.path.join(a.out, "replay", "replay.jsonl")
    if a.split == "train" and os.path.exists(replay):
        rows += [json.loads(l) for l in open(replay, encoding="utf-8")]
    kinds = [k for k in RENDERED + ("replay",) if any(r["kind"] == k for r in rows)]
    levels = sorted({r["difficulty"] for r in rows if r["difficulty"]})
    print(f"{a.out}/{a.split}: {len(rows):,} examples in {len(files)} shard(s), "
          f"{sum(r['bytes'] for r in rows) / 1e9:.2f} GB of images\n")
    print(f"{'kind':9s}{'examples':>9s}{'share':>7s}" + "".join(f"{lv:>11s}" for lv in levels)
          + f"{'chars/ex':>10s}{'max chars':>10s}{'~tokens/ex':>11s}{'~tokens':>14s}")
    total_tokens = 0
    for k in kinds:
        sel = [r for r in rows if r["kind"] == k]
        tok = sum(approx_tokens(r) for r in sel)
        total_tokens += tok
        print(f"{k:9s}{len(sel):9,d}{len(sel) / len(rows):7.1%}"
              + "".join(f"{sum(r['difficulty'] == lv for r in sel):11,d}" for lv in levels)
              + f"{statistics.mean(r['n_chars'] for r in sel):10,.0f}{max(r['n_chars'] for r in sel):10,d}"
              + f"{tok / len(sel):11,.0f}{tok:14,d}")
    print(f"\napproximate tokens for one pass over these examples: {total_tokens:,}")
    rendered = [r for r in rows if r["kind"] in RENDERED]
    chars = sum(r["n_chars"] for r in rendered)
    info = os.path.join("data", "corpus", "splits", json.load(open(os.path.join(a.out, "mix.json")))["name"], "split.json")
    if os.path.exists(info):
        src = json.load(open(info))[text_part(a.split)]["characters"]
        print(f"text: {chars:,} characters rendered from a {src:,}-character source = each passage about {chars / src:.2f} times")
    hard = [r for r in rendered if r["changes"]]
    if hard:
        names = sorted({c for r in hard for c in r["changes"]})
        print("\nshare of real_like examples with each rule change:")
        print(f"{'':9s}" + "".join(f"{n[:19]:>21s}" for n in names))
        for k in RENDERED:
            sel = [r for r in hard if r["kind"] == k]
            if sel:
                print(f"{k:9s}" + "".join(f"{sum(n in r['changes'] for r in sel) / len(sel):21.0%}" for n in names))
    print()
    for why, text in (("too_long", "had more than max_chars characters"),
                      ("not_legible", "could not be aged and stay legible")):
        n = sum(r["redrawn"][why] > 0 for r in rendered)
        print(f"{n:,} of {len(rendered):,} rendered examples ({n / len(rendered):.0%}) were drawn again because a first draw {text}")
    runs = {r["run"]: r for r in read_log(a.out)}
    used = collections.Counter(r.get("build") for r in rendered)
    print(f"\nbuilt in {len(used)} run(s) (details: {a.out}/build_log.jsonl, mix.json, drawing_rules.json):")
    for run, n in sorted(used.items(), key=lambda kv: str(kv[0])):
        r = runs.get(run)
        if not r:
            print(f"  {run}: {n:,} examples (no record of this run in build_log.jsonl)")
            continue
        print(f"  {r['time']} on {r['host']}: {n:,} examples; code {str(r['git_commit'])[:8]}"
              + ("+uncommitted changes" if r["git_uncommitted_changes"] else "") + f" ({r['code']}), "
              f"text {r['text']}, {len(r['fonts'])} fonts, Pillow {r['versions']['pillow']} / OpenCV {r['versions']['opencv']}")
    for key, what in (("code", "code"), ("text", "training text"), ("fonts", "font set")):
        kinds_of = {json.dumps(runs[u][key]) for u in used if u in runs}
        if len(kinds_of) > 1:
            print(f"  NOTE: these shards were built with {len(kinds_of)} different versions of the {what}.")
    if a.tokenizer:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(a.tokenizer)
        rng = random.Random(0)
        print(f"\nexact text tokens with {a.tokenizer} (up to {a.sample} examples per kind):")
        for k in kinds:
            sel = [r for r in rows if r["kind"] == k]
            lens = []
            for r in rng.sample(sel, min(a.sample, len(sel))):
                lens.append(len(tk(read_gold(a.out, r))["input_ids"]))
            print(f"  {k:9s} mean {statistics.mean(lens):8,.0f}   95th pct {sorted(lens)[int(len(lens) * 0.95) - 1]:8,d}   max {max(lens):8,d}")


def read_gold(out: str, row: dict) -> str:
    base = os.path.join(out, row["split"])
    plain = os.path.join(base, row["shard"], row["gold"])
    if os.path.exists(plain):
        return open(plain, encoding="utf-8").read()
    with tarfile.open(os.path.join(base, row["shard"] + ".tar")) as t:
        return t.extractfile(row["gold"]).read().decode("utf-8")


def shard_files(base: str, name: str) -> dict | None:
    """{file name: size} of a finished shard, from its .tar or its folder; None if neither is there."""
    if os.path.exists(os.path.join(base, name + ".tar")):
        with tarfile.open(os.path.join(base, name + ".tar")) as t:
            return {m.name: m.size for m in t.getmembers()}
    if os.path.isdir(os.path.join(base, name)):
        return {f: os.path.getsize(os.path.join(base, name, f)) for f in os.listdir(os.path.join(base, name))}
    return None


def cmd_verify(a):
    """Check that every finished shard is complete on disk and belongs to this set's mix.
    Quick by default (file sizes); --deep opens every archive and decodes every image.
    --fix removes what is broken, so that the next `render` builds those shards again."""
    if not os.path.exists(os.path.join(a.out, "mix.json")):
        print(f"{a.out}: nothing built yet")
        return
    record = json.load(open(os.path.join(a.out, "mix.json"), encoding="utf-8"))
    base = os.path.join(a.out, a.split)
    bad, ok = {}, 0
    for m in sorted(glob.glob(os.path.join(base, "shard-*.jsonl"))):
        name = os.path.basename(m)[:-len(".jsonl")]
        problems = []
        try:
            rows = [json.loads(l) for l in open(m, encoding="utf-8")]
        except json.JSONDecodeError:
            rows, problems = [], ["the list of examples is cut off"]
        plan = shard_plan(record, a.split, int(name.split("-")[1]), record["shard_size"])
        if rows and [(r["id"], r["kind"], r["difficulty"]) for r in rows] != [(j["id"], j["kind"], j["difficulty"]) for j in plan]:
            problems.append("its examples are not the ones this mix plans for the shard")
        tar, folder = os.path.join(base, name + ".tar"), os.path.join(base, name)
        if rows and not os.path.exists(tar) and not os.path.isdir(folder):
            problems.append("the images are missing (neither a .tar nor a folder)")
        elif rows and os.path.exists(tar) and rows[0].get("tar_bytes") and os.path.getsize(tar) != rows[0]["tar_bytes"]:
            problems.append(f"the .tar is {os.path.getsize(tar):,} bytes, {rows[0]['tar_bytes']:,} expected (incomplete copy)")
        elif rows and (a.deep or not os.path.exists(tar)):
            try:
                files = shard_files(base, name)
                wrong = [r["id"] for r in rows if files.get(r["image"]) != r["bytes"] or files.get(r["gold"]) != r.get("gold_bytes", files.get(r["gold"]))]
                if wrong:
                    problems.append(f"{len(wrong)} example(s) missing or of the wrong size, e.g. {wrong[0]}")
                elif a.deep:
                    t = tarfile.open(tar) if os.path.exists(tar) else None
                    for r in rows:
                        fh = t.extractfile(r["image"]) if t else open(os.path.join(folder, r["image"]), "rb")
                        Image.open(fh).load()
            except Exception as e:
                problems.append(f"unreadable ({type(e).__name__}: {e})")
        if problems:
            bad[name] = problems
        else:
            ok += 1
    done = {os.path.basename(m)[:-len(".jsonl")] for m in glob.glob(os.path.join(base, "shard-*.jsonl"))}
    unfinished = sorted({os.path.basename(f).split(".")[0] for f in glob.glob(os.path.join(base, "shard-*"))} - done)
    parts = glob.glob(os.path.join(base, "*.part"))
    print(f"{a.out}/{a.split}: {ok} shard(s) complete" + (" (archives opened, images decoded)" if a.deep else " (sizes checked; --deep also decodes every image)"))
    for name, problems in bad.items():
        print(f"  BROKEN {name}: " + "; ".join(problems))
    if unfinished:
        print(f"  unfinished (no list of examples yet; `render` builds them again): {', '.join(unfinished)}")
    if a.fix:
        for name in list(bad) + unfinished:
            for path in (os.path.join(base, name + ".jsonl"), os.path.join(base, name + ".tar")):
                if os.path.exists(path):
                    os.remove(path)
            shutil.rmtree(os.path.join(base, name), ignore_errors=True)
        for f in parts:
            os.remove(f)
        if bad or unfinished or parts:
            print(f"  removed {len(bad)} broken and {len(unfinished)} unfinished shard(s); run `render` again to rebuild them")
    elif bad:
        print("  run again with --fix to remove the broken shards, then `render` to rebuild them")
    if text_part(a.split) == "heldout" and ok:
        strip = lambda t: "".join(c for c in t if is_han(c))
        parts_text = {k: strip("".join(json.loads(l)["text"] for l in open(os.path.join(split_dir(record), k + ".jsonl"), encoding="utf-8")))
                      for k in ("train", "heldout")}
        import churro_eval as E
        rows = [json.loads(l) for m in sorted(glob.glob(os.path.join(base, "shard-*.jsonl")))[:2] for l in open(m, encoding="utf-8")]
        lines = [strip(l) for r in random.Random(0).sample(rows, min(40, len(rows))) for l in E.xml_to_lines(read_gold(a.out, r))]
        lines = [l[:16] for l in lines if len(l) >= 18]
        hits = {k: sum(l in t for l in lines) for k, t in parts_text.items()}
        print(f"  text separation: of {len(lines):,} sampled lines of these test pages, {hits['heldout']:,} are found in the "
              f"held-out text and {hits['train']:,} in the training text (the second should be close to 0: only stock "
              "phrases that occur everywhere)")
    if bad and not a.fix:
        sys.exit(1)


def cmd_list(a):
    """Write one list of examples (a subset or everything) for a training run. Shards are shuffled
    and proportional, so the first --n examples of the list keep the mix's proportions."""
    rows = []
    for m in sorted(glob.glob(os.path.join(a.out, a.split, "shard-*.jsonl"))):
        if a.shards == "all" or int(os.path.basename(m)[6:11]) in parse_shards(a.shards, 0):
            rows += [json.loads(l) for l in open(m, encoding="utf-8")]
    kinds = a.kinds.split(",") if a.kinds else None
    levels = a.difficulty.split(",") if a.difficulty else None
    rows = [r for r in rows if (not kinds or r["kind"] in kinds) and (not levels or r["difficulty"] in levels)]
    if a.n:
        rows = rows[:a.n]
    for r in rows:
        r["archive"] = f"{a.split}/{r['shard']}.tar" if r.get("tar_bytes") else None
        r["folder"] = None if r.get("tar_bytes") else f"{a.split}/{r['shard']}"
    count = collections.Counter((r["kind"], r["difficulty"]) for r in rows)
    print(f"{len(rows):,} examples from {len({r['shard'] for r in rows})} shard(s)")
    for k in RENDERED:
        if any(key[0] == k for key in count):
            print(f"  {k:8s}" + "  ".join(f"{lv} {n:,}" for (kk, lv), n in sorted(count.items()) if kk == k))
    if a.out_file:
        with open(a.out_file, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"written to {a.out_file}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, out=None):
        p = sub.add_parser(name)
        p.add_argument("--mix", default="configs/training_mix.json")
        if out:
            p.add_argument("--out", default=out)
        p.set_defaults(fn=fn)
        return p

    co = add("corpus", cmd_corpus)
    co.add_argument("--reset", action="store_true", help="draw a new held-out part (invalidates test pages rendered from the old one)")
    r = add("render", cmd_render, "data/training_set")
    r.add_argument("--split", default="train",
                   help="train | test_seen_text | test_heldout_text | any other name (rendered from the training text)")
    r.add_argument("--total", type=int, default=0, help="size of the whole set, replay included (default: from the mix file). "
                   "Raising it later adds shards; the earlier ones are kept as they are")
    r.add_argument("--shards", default="all", help='"all" (as many as --total needs), or e.g. "0-9" or "3,7"; shards can be built in any order, on any machine')
    r.add_argument("--shard_size", type=int, default=0, help="rendered examples per shard (default: from the mix file)")
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    r.add_argument("--tar", action="store_true", help="pack each finished shard into one .tar (few big files instead of many small ones)")
    r.add_argument("--tmp", help="render here and only move finished shards to --out (use a local disk when --out is a network drive)")
    r.add_argument("--layout", action="store_true", help="also save <id>.json with block positions and reading order (spreads and pages)")
    r.add_argument("--force", action="store_true", help="continue although mix, fonts or drawing rules differ from the earlier shards")
    c = add("check", cmd_check, "data/synth/check")
    c.add_argument("--n", type=int, default=20, help="spreads per difficulty level")
    cr = add("check_report", cmd_check_report)
    cr.add_argument("--pages", default="data/synth/check", help="output folder of `check`")
    cr.add_argument("--real_pages", default="data/real/dev", help="real pages (jpg + xml) for the density comparison")
    cr.add_argument("--results", default="results/check", help="folder with one crop_diagnostic.py output per difficulty level")
    cr.add_argument("--real", default="results/expA_real/summary.json")
    cr.add_argument("--tol", type=float, default=0.10)
    rp = add("replay", cmd_replay, "data/training_set")
    rp.add_argument("--total", type=int, default=0, help="size of the whole set (default: from the mix file)")
    rp.add_argument("--n", type=int, default=0, help="how many replay pages (default: the replay share of the total)")
    rp.add_argument("--export", action="store_true", help="also save the images and transcriptions")
    rp.add_argument("--root", default=None, help="local folder with the dataset's parquet files instead of Hugging Face")
    rp.add_argument("--force", action="store_true", help="choose again")
    s = add("stats", cmd_stats, "data/training_set")
    s.add_argument("--split", default="train")
    s.add_argument("--tokenizer", help="e.g. stanford-oval/churro-3B: measure exact text token counts on a sample")
    s.add_argument("--sample", type=int, default=300)
    v = add("verify", cmd_verify, "data/training_set")
    v.add_argument("--split", default="train")
    v.add_argument("--deep", action="store_true", help="open every archive and decode every image (slow on a network drive)")
    v.add_argument("--fix", action="store_true", help="remove broken and unfinished shards so that `render` rebuilds them")
    ls = add("list", cmd_list, "data/training_set")
    ls.add_argument("--split", default="train")
    ls.add_argument("--shards", default="all")
    ls.add_argument("--kinds", help="e.g. spread,page")
    ls.add_argument("--difficulty", help="e.g. real_like,standard")
    ls.add_argument("--n", type=int, default=0, help="only the first n examples")
    ls.add_argument("--out_file", help="write the list here (one JSON line per example)")
    a = ap.parse_args()
    try:
        a.fn(a)
    except BrokenPipeError:  # output piped into `head`
        os._exit(0)


if __name__ == "__main__":
    main()
