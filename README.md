# churro-newspaper

CS 224V (Fall 2026) project: adapting [CHURRO-3B](https://huggingface.co/stanford-oval/churro-3B) to
Republican-era (1912–1949) printed Chinese newspapers, where it scores about 6% NLS.

The idea: real annotated pages are scarce, so we **render synthetic newspaper pages** whose
transcription is known (rule-based layouts, Republican-era text, print aging), fine-tune CHURRO on
them, and then let an **agent change the layout rules** to make pages the current model fails on,
while a check keeps the pages as hard as real ones for the original model. Loop: render → train →
find where it fails → change the rules → render again.

```
render.py            synthetic page renderer; every rule is a knob in a JSON config (configs/base.json)
build_dataset.py     builds a mixed training set from the renderer (kinds of examples x difficulty levels, configs/training_mix.json)
analyze_errors.py    which kinds of pages does the model score worst on? (joins scores with page features)
probe.py             tries candidate rule changes, ranks them by how much they hurt the model, flags unrealistic ones
crop_diagnostic.py   has CHURRO read a folder of pages (whole and/or in tiles) and scores them
score.py             scores any folder of predictions against gold XML
churro_eval.py       metrics: official-style NLS plus order-insensitive metrics
prepare_data.py      exports real Chinese printed dev pages; builds text corpora (CHURRO train split, Wikisource)
add_text.py          adds extra plain-text sources to the corpus (Simplified -> Traditional)
coverage.py          character coverage of the real transcriptions by a corpus
inspect_gold.py      structure of the real gold XML (pages per file, tags, line length, punctuation)
configs/             base.json (renderer settings of the week-2 set S2), candidates.json (rule changes for probe.py),
                     training_mix.json (what a training set is made of)
notebooks/           Colab notebooks: week 2 experiments (self-contained), week 3 tools, building a training set
samples/             small invented sample text for smoke tests (not used in experiments)
```

## How to run

On Colab: open `notebooks/CHURRO_week3_agent_tools.ipynb` (L4 runtime). It clones this repo, installs
everything, starts CHURRO with vLLM and runs the steps below in order. Cloning a private repo from
Colab needs a GitHub token in the Colab secret `GITHUB_TOKEN`.

Command-line equivalents (GPU only needed for the steps that call the model):

```bash
pip install -r requirements.txt            # plus fonts: apt install fonts-noto-cjk
python prepare_data.py real --split dev     # 30 Chinese printed dev pages -> data/real/dev
python prepare_data.py wikisource           # Republican-era text -> data/corpus/wikisource_roc.jsonl

# 1. render pages from a config (no GPU)
python render.py --config configs/base.json --n 20 --seed 0 --out data/synth/base --debug
python render.py --config configs/base.json --set layout.p_ad=0.5 degrade.strength=[1.4,2.0] --out data/synth/try1

# 2. have CHURRO read them (needs the vLLM server, see below)
python crop_diagnostic.py --pages data/synth/base --grid --out results/base --workers 2

# 3. where does it fail?  (no GPU)
python analyze_errors.py --pages data/synth/base --results results/base --real results/expA_real/summary.json

# 4. which rule change hurts it most?  (needs the server)
python probe.py --base configs/base.json --candidates configs/candidates.json --n 6 --out results/probe_round0 \
    --real results/expA_real/summary.json

vllm serve stanford-oval/churro-3B --served-model-name churro --dtype bfloat16 \
  --max-model-len 32768 --seed 0 --trust-remote-code --port 8000
```

To probe a **fine-tuned** model instead of the original, serve its checkpoint under the same name
(`vllm serve /path/to/checkpoint --served-model-name churro ...`); every script talks to the server.

## The config (what the agent can change)

`configs/base.json` reproduces the week-2 set S2 (two-page spreads, 12–18 px type, aging
strength 1.0–1.6, Wikisource text). Every value is documented at the top of `render.py`. The groups:

| group | knobs |
| --- | --- |
| `page` | page size, two-page spread, margins, masthead height |
| `text` | corpus files, punctuation style, body character size range |
| `fonts` | body / bold font files (one of each chosen per image) |
| `layout` | how finely the page is cut into blocks, block minimum size, where cuts land, share of ads / pictures, article continuation, column spacing, stacked tiers, **`max_column_chars`** (force short columns, real pages have ~8 characters per column), headline size / orientation, sub-headlines, block borders, ad border styles |
| `degrade` | overall strength, and separately: ink spread / erosion, fading, broken type, show-through, paper tone and texture, crease, vignette, blur, rotation, scan noise, grayscale, low resolution, JPEG quality |

A 2-number list `[lo, hi]` is a range sampled per page; a scalar is fixed. Any key can be changed
from the command line with `--set group.key=value` (JSON values), and `probe.py` candidates use the
same `"group.key": value` form.

Each rendered page writes a `.json` with its layout and a `features` block (the values it actually
got: character size, aging strength, number of blocks / ads / continuations, mean column length,
which aging effects fired, ...). `analyze_errors.py` groups scores by these features.

## Building a training set

`build_dataset.py` turns the renderer into a training set with a fixed composition, set in
`configs/training_mix.json`. On Colab: `notebooks/CHURRO_training_set.ipynb` (no GPU needed except
for the optional check against the model).

| in the mix file | meaning |
| --- | --- |
| `kinds` | share of two-page spreads, single pages, single articles (headline block plus the blocks the article continues into, rest of the page blanked), single blocks (or a few neighbouring columns), and `replay` = pages of CHURRO's own training set |
| `difficulty` | share of three levels: `real_like` (base rules plus a random 2–4 of the rule changes in `changes`, found with `probe.py`), `standard` (base rules), `easy` (large type, light aging) |
| `max_chars` | an example with a longer transcription is drawn again, so every example fits the model's sequence length |
| `legible` | an example is aged again or drawn again until its body text can still be read off the pixels (smallest character size after a low-resolution scan; largest blur relative to character size) |
| `text` | the corpus is split by document into a training part and a held-out part that is never rendered into training images |

```bash
python prepare_data.py wikisource --max_chars 12000000 --out_file data/corpus/wikisource_roc_12m.jsonl
python build_dataset.py corpus                        # split the text; the held-out part is then frozen
python build_dataset.py check --n 20                  # spreads per difficulty level -> data/synth/check/<level>/
python build_dataset.py check_report                  # density and character coverage vs. real dev pages; model scores once crop_diagnostic.py has run
python build_dataset.py render --total 10000 --workers 8                # the training set -> data/training_set/train/shard-*/
python build_dataset.py render --split test_heldout_text --shards 0     # test pages from unseen text
python build_dataset.py render --split test_seen_text --shards 0        # test pages from training text
python build_dataset.py replay --total 10000          # ids of the CHURRO training pages (train split) to mix in
python build_dataset.py verify                        # every finished shard complete? (--deep decodes all images, --fix removes broken ones)
python build_dataset.py stats                         # examples per kind and level, characters, approximate tokens, how each run built them
python build_dataset.py list --kinds spread,page --n 5000 --out_file subset.jsonl   # a subset for one training run
```

**Growing a set.** Each shard holds every kind and level in the mix's proportions and is rendered
independently. `--total 10000` now and `--total 20000` later (same `--out`) adds shards and keeps
the first ones, so the larger set contains the smaller one; `replay` extends its choice the same way.
Shards can also be split over machines (`--shards 0-9` here, `10-19` there).

**Stopping and resuming.** A shard is finished when its `.jsonl` exists (written last). A rerun
skips finished shards and redoes a half-built one. `--tar --tmp <local dir>` renders locally and
moves one archive per shard to `--out` (for network drives); `verify` compares each archive with
its recorded size.

**What a set was built with.** `<out>/mix.json` and `drawing_rules.json` hold the composition and
every renderer setting; `build_log.jsonl` has one line per run (time, machine, command, git commit,
text version, fonts, library versions) and every example row names its run. A run whose mix,
drawing rules or installed fonts differ from the earlier shards stops with an explanation.

**What is kept apart for evaluation.** Held-out text (5% of the documents) is never rendered into
training images and stays frozen when the corpus grows; `test_seen_text` and `test_heldout_text`
are rendered from the two parts with seeds of their own. Only real *dev* pages are used for the
checks, and `replay` reads only the dataset's *train* split. Characters are not held out: test
pages show unseen passages, not unseen characters (`check_report` lists the characters of the real
dev pages that the training text lacks).

## Where things are

- Code: this repo.
- Weekly reports, project notes and raw results (model outputs, rendered pages): the shared Google Drive folder `CS 224 V`.

## Data handling

- Real pages come from the **dev** split only; the test split is never read.
- The synthesis corpus never contains dev/test text (CHURRO train split or Wikisource).

## Metrics

| Metric | Definition | Question it answers |
| --- | --- | --- |
| NLS | 1 − Levenshtein distance / max length, after the official XML flattening and normalization (re-implemented; approximate) | Overall transcription quality (order-sensitive) |
| Char F1 | Bag-of-characters F1, whitespace ignored | How much of the page is read correctly, regardless of order |
| 4-gram precision | Share of distinct 4-character sequences in the output that occur in the gold | Is the model inventing text? |
| 4-gram recall | Share of distinct 4-character sequences in the gold that occur in the output | How much of the page is recovered? |
| Repeated lines | Share of output lines (≥ 6 CJK characters) that duplicate an earlier line | Is the model looping? |
| Complete XML | Share of outputs that parse as complete XML | Did the output hit the token limit? |

Reported baseline numbers come from the official evaluator; the NLS here is an approximation.

## History

- Week 1 (Oct 19–25): baseline reproduced, 5.6–7.7% NLS over six runs (paper: 6.2%).
- Week 2 (Oct 26–Nov 1): first renderer (`render_v0.py`, kept inside `notebooks/CHURRO_experiments_week1.ipynb`),
  order-free metrics, Experiment A (page size vs. recognition) and B (are synthetic pages as hard as real ones).
- Week 3 (Nov 2–8): config-driven renderer, error analysis, probe loop (this version).

## Blocks at enlarged size vs. whole-page size (`block_resolution.py`)

Asks how much of the gain from cutting a spread into blocks comes from larger characters. Every block of the
22 dev spreads (boxes and order from the pipeline's JSONs in `dev_boxes`) is read by the original CHURRO at
three sizes: enlarged 2x (the pipeline's setting), native, and shrunk to the size it has when the whole spread is
read at once. That last size is measured from the number of image tokens the server uses for the whole spread.
Outputs are joined in the pipeline's block order and scored against the page gold.

    python prepare_data.py real --split dev
    python block_resolution.py --pages data/real/dev --boxes dev_boxes --limit 2   # try first
    python block_resolution.py --pages data/real/dev --boxes dev_boxes

Colab: `notebooks/CHURRO_block_resolution.ipynb`. Results go to `results/block_resolution/summary.md`.
