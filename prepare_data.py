"""Pull what we need out of the CHURRO dataset (needs Hugging Face access).

  python prepare_data.py inspect                 # language / document-type counts per split (no images)
  python prepare_data.py real  --split dev       # save Chinese printed pages (image + gold XML) to data/real/dev
  python prepare_data.py corpus                  # text corpus for synthesis, from the TRAIN split only

How it reads the data: the dataset is stored as parquet files on Hugging Face. We open each file
remotely and read ONLY the columns we need (text and metadata, never the images unless saving a
real page), one file at a time, printing progress after every file. Each file is retried 3 times.

Never build the synthesis corpus from dev/test: the renderer would then print
test-page text into training images (= test leakage).
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import time

import pyarrow.parquet as pq

from churro_eval import xml_to_lines

DATASET = "stanford-oval/churro-dataset"
META = ["example_id", "main_language", "document_type", "dataset_id"]
TEXT = ["cleaned_transcription", "original_transcription"]
SPLIT_ALIASES = {"dev": ["dev", "validation", "val"], "train": ["train"], "test": ["test"]}


def open_fs(root: str | None):
    """Remote Hugging Face filesystem (default) or a local folder of parquet files (testing)."""
    root = root or os.environ.get("CHURRO_LOCAL_ROOT")
    if root:
        import fsspec
        return fsspec.filesystem("file"), root
    from huggingface_hub import HfFileSystem
    return HfFileSystem(), None


def split_files(fs, root: str | None, split: str) -> list[str]:
    names = SPLIT_ALIASES.get(split, [split])
    if root is None:
        # same file list the `datasets` library resolves (proven to work), read with pyarrow
        from datasets import load_dataset_builder
        data_files = getattr(load_dataset_builder(DATASET).config, "data_files", {}) or {}
        for n in names:
            if n in data_files:
                return [str(f).replace("hf://", "", 1) for f in data_files[n]]
        root = f"datasets/{DATASET}"
    files = sorted(fs.glob(f"{root}/**/*.parquet"))
    picked = [f for f in files
              if any(re.search(rf"(^|[/_-]){n}([/_.-]|$)", f[len(root):]) for n in names)]
    if not picked:
        raise SystemExit(f"no parquet files for split '{split}'; found: {files[:10]}")
    return picked


def read_rows(fs, path: str, columns: list[str], rows: list[int] | None = None):
    """Read some columns of one parquet file (optionally only some rows). Retries on network errors."""
    for attempt in range(3):
        try:
            with fs.open(path, "rb") as fh:
                pf = pq.ParquetFile(fh)
                cols = [c for c in columns if c in pf.schema_arrow.names]
                table = pf.read(columns=cols)
            if rows is not None:
                table = table.take(rows)
            return table.to_pylist()
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                print(f"  !! giving up on {path}: {e}")
                return []
            print(f"  retry {attempt + 1} for {path}: {e}")
            time.sleep(5 * (attempt + 1))


def is_target(r, lang: str, doctypes: list[str]) -> bool:
    return (lang in str(r.get("main_language", "")).lower()
            and any(d in str(r.get("document_type", "")).lower() for d in doctypes))


def cmd_inspect(a):
    fs, root = open_fs(a.root)
    for split in ("train", "dev", "test"):
        files = split_files(fs, root, split)
        rows = [r for f in files for r in read_rows(fs, f, META)]
        print(f"\n[{split}] {len(rows)} rows in {len(files)} files")
        for col in ("main_language", "document_type"):
            print(f"  {col}: {dict(collections.Counter(r.get(col) for r in rows).most_common(20))}")
        zh = [r for r in rows if "chin" in str(r.get("main_language", "")).lower()]
        print(f"  Chinese rows by document_type: {dict(collections.Counter(r.get('document_type') for r in zh))}")


def cmd_real(a):
    out = os.path.join(a.out, a.split)
    if os.path.isdir(out) and any(f.endswith(".xml") for f in os.listdir(out)) and not a.force:
        n = sum(f.endswith(".xml") for f in os.listdir(out))
        print(f"already have {n} pages in {out}, skipping (use --force to download again)")
        return
    os.makedirs(out, exist_ok=True)
    fs, root = open_fs(a.root)
    doctypes = [d.strip().lower() for d in a.doctype.split(",")]
    files = split_files(fs, root, a.split)
    n = 0
    for i, f in enumerate(files, 1):
        meta = read_rows(fs, f, META)
        idx = [j for j, r in enumerate(meta) if is_target(r, a.lang, doctypes)]
        if idx:
            for r in read_rows(fs, f, ["example_id", "image"] + TEXT, rows=idx):
                eid = str(r["example_id"]).replace("/", "__")
                img = r["image"]
                data = img.get("bytes") if isinstance(img, dict) else img
                from PIL import Image
                Image.open(io.BytesIO(data)).convert("RGB").save(os.path.join(out, eid + ".jpg"), quality=95)
                gold = r.get(a.gold_column) or r.get("original_transcription") or ""
                open(os.path.join(out, eid + ".xml"), "w", encoding="utf-8").write(gold)
                n += 1
        print(f"  [{i}/{len(files)}] {os.path.basename(f)}: +{len(idx)} pages (total {n})")
    print(f"saved {n} Chinese printed pages to {out}  (gold column: {a.gold_column})")


def cmd_corpus(a):
    """Text corpus from the TRAIN split + statistics: is there enough Chinese text to learn from?"""
    if os.path.exists(a.out_file) and os.path.getsize(a.out_file) > 0 and not a.force:
        print(f"already built: {a.out_file}, skipping (use --force to rebuild)")
        docs = [json.loads(l) for l in open(a.out_file, encoding="utf-8")]
        report(docs, a.out_file)
        return
    os.makedirs(os.path.dirname(a.out_file) or ".", exist_ok=True)
    fs, root = open_fs(a.root)
    files = split_files(fs, root, "train")
    if a.files:  # e.g. "65,84-89": only the parquet shards known to hold Chinese documents
        keep = set()
        for part in a.files.split(","):
            lo, _, hi = part.partition("-")
            keep.update(range(int(lo), int(hi or lo) + 1))
        files = [f for i, f in enumerate(files) if i in keep]
    docs = []
    t0 = time.time()
    for i, f in enumerate(files, 1):
        for r in read_rows(fs, f, META + TEXT):
            if a.lang not in str(r.get("main_language", "")).lower():
                continue
            gold = r.get("cleaned_transcription") or r.get("original_transcription") or ""
            text = "".join(xml_to_lines(gold))
            if len(text) >= 20:
                docs.append({"id": r["example_id"], "doc_type": r.get("document_type"),
                             "dataset_id": r.get("dataset_id"), "text": text})
        print(f"  [{i}/{len(files)}] {os.path.basename(f)}  Chinese docs so far: {len(docs)}  "
              f"({time.time() - t0:.0f}s)")
    tmp = a.out_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out_file)  # only a complete file ever appears under the real name
    report(docs, a.out_file)


CN_NUM = {"元": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def roc_year(s: str) -> int | None:
    """'二十六' -> 26, '元' -> 1, '十' -> 10; None if not a plain Chinese numeral."""
    if s == "元":
        return 1
    if not s or any(c not in "一二三四五六七八九十" for c in s):
        return None
    if "十" not in s:
        return CN_NUM.get(s) if len(s) == 1 else None
    tens, _, ones = s.partition("十")
    return (CN_NUM.get(tens, 1) if tens else 1) * 10 + (CN_NUM.get(ones, 0) if ones else 0)


def cmd_wikisource(a):
    """Republican-era Chinese text from Wikisource (not part of CHURRO's training data).

    Keeps a document if it mentions at least one 民國 year between 1 and 37 (1912-1948) and none
    after that (which filters out post-1949 government documents). Text is converted to
    Traditional characters, non-Chinese lines are dropped, and collection stops at --max_chars.
    """
    import re
    if os.path.exists(a.out_file) and os.path.getsize(a.out_file) > 0 and not a.force:
        print(f"already built: {a.out_file}, skipping (use --force to rebuild)")
        report([json.loads(l) for l in open(a.out_file, encoding="utf-8")], a.out_file)
        return
    from datasets import load_dataset
    import opencc
    conv = opencc.OpenCC("s2t")
    yr = re.compile(r"民國([元一二三四五六七八九十]{1,3})年")
    cjk = re.compile(r"[\u3400-\u9fff]")
    ds = load_dataset("wikimedia/wikisource", a.config, split="train", streaming=True)
    docs, n_chars, seen = [], 0, 0
    for r in ds:
        seen += 1
        t = r.get("text") or ""
        years = [y for y in (roc_year(m) for m in yr.findall(t)) if y]
        if years and max(years) <= 37 and len(t) >= a.min_len:
            lines = [l.strip() for l in t.splitlines()
                     if len(l.strip()) >= 6 and len(cjk.findall(l)) >= 0.7 * len(l.strip())]
            text = conv.convert("".join(lines))
            if len(text) >= a.min_len:
                docs.append({"id": r.get("id"), "title": r.get("title"), "doc_type": "wikisource", "text": text})
                n_chars += len(text)
        if seen % 20000 == 0:
            print(f"  scanned {seen} pages, kept {len(docs)} documents / {n_chars:,} characters")
        if n_chars >= a.max_chars:
            break
    os.makedirs(os.path.dirname(a.out_file) or ".", exist_ok=True)
    with open(a.out_file + ".part", "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    os.replace(a.out_file + ".part", a.out_file)  # an interrupted run never leaves a half-written corpus behind
    print(f"scanned {seen} Wikisource pages")
    print("example titles:", " | ".join(d["title"] for d in docs[:15]))
    report(docs, a.out_file)


def report(docs, path):
    chars = collections.Counter(c for d in docs for c in d["text"] if "㐀" <= c <= "鿿")
    n_chars = sum(len(d["text"]) for d in docs)
    print(f"\nwrote {len(docs)} Chinese training documents to {path}")
    print(f"  documents by type: {dict(collections.Counter(d.get('doc_type') for d in docs))}")
    print(f"  total characters: {n_chars:,}")
    print(f"  distinct Chinese characters: {len(chars):,}")
    print(f"  characters seen >= 5 times: {sum(1 for v in chars.values() if v >= 5):,}")
    print(f"  20 most common: {''.join(c for c, _ in chars.most_common(20))}")
    if n_chars < 300_000:
        print("NOTE: under 300k characters is thin for training; plan to add Republican-era text.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="local folder with parquet files instead of Hugging Face (testing)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    r = sub.add_parser("real")
    r.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    r.add_argument("--lang", default="chin")
    r.add_argument("--doctype", default="print,newspaper", help="comma-separated substrings of document_type")
    r.add_argument("--gold_column", default="cleaned_transcription")
    r.add_argument("--out", default="data/real")
    r.add_argument("--force", action="store_true")
    c = sub.add_parser("corpus")
    c.add_argument("--lang", default="chin")
    c.add_argument("--out_file", default="data/corpus/churro_train_zh.jsonl")
    c.add_argument("--force", action="store_true")
    c.add_argument("--files", default="", help='train shard indices to read, e.g. "65,84-89" (default: all)')
    w = sub.add_parser("wikisource")
    w.add_argument("--config", default="20231201.zh")
    w.add_argument("--max_chars", type=int, default=3_000_000)
    w.add_argument("--min_len", type=int, default=200)
    w.add_argument("--out_file", default="data/corpus/wikisource_roc.jsonl")
    w.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"inspect": cmd_inspect, "real": cmd_real, "corpus": cmd_corpus, "wikisource": cmd_wikisource}[a.cmd](a)
