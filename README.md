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
analyze_errors.py    which kinds of pages does the model score worst on? (joins scores with page features)
probe.py             tries candidate rule changes, ranks them by how much they hurt the model, flags unrealistic ones
crop_diagnostic.py   has CHURRO read a folder of pages (whole and/or in tiles) and scores them
score.py             scores any folder of predictions against gold XML
churro_eval.py       metrics: official-style NLS plus order-insensitive metrics
prepare_data.py      exports real Chinese printed dev pages; builds text corpora (CHURRO train split, Wikisource)
add_text.py          adds extra plain-text sources to the corpus (Simplified -> Traditional)
coverage.py          character coverage of the real transcriptions by a corpus
inspect_gold.py      structure of the real gold XML (pages per file, tags, line length, punctuation)
configs/             base.json (renderer settings of the week-2 set S2), candidates.json (rule changes for probe.py)
notebooks/           Colab notebooks: week 2 experiments (self-contained) and week 3 tools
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
