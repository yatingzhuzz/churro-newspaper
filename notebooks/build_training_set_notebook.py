"""Builds notebooks/CHURRO_training_set.ipynb (run from the repo root: python notebooks/build_training_set_notebook.py)."""
import nbformat as nbf

REPO = "yatingzhuzz/churro-newspaper"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(f"""# CHURRO on Republican-era Chinese newspapers: building a mixed training set

CS224V project. This notebook builds the training set described by `configs/training_mix.json` with `build_dataset.py`: synthetic two-page spreads, single pages, single articles and single blocks in fixed proportions, each at one of three difficulty levels, plus a list of pages from CHURRO's own training set to mix in. The code lives in GitHub ([{REPO}](https://github.com/{REPO})); this notebook only runs it.

1. Clone the repo and keep data in Google Drive.
2. Install dependencies and fonts.
3. Text: a larger Wikisource corpus, split by document into a training part and a held-out part.
4. Preview a few examples of every kind and difficulty level.
5. Compare the difficulty levels with real pages: text density (no GPU), then how the original CHURRO-3B reads them (L4 GPU).
6. Build the training set (no GPU). The size is `TOTAL` in the first cell; rerunning skips what is finished, and a larger `TOTAL` later adds to the same set.
7. Test pages rendered from training text and from held-out text.
8. Choose the pages of CHURRO's training set to mix in.
9. Summary of what was built and how.
10. Before closing: make sure everything has reached Drive.

Only step 5b needs a GPU. Everything else runs on a CPU runtime, and rendering is faster with more CPU cores.""")

md("## 1. Settings and clone\n`TOTAL` is the size of the whole training set: 90% rendered examples and 10% replay pages with the default mix (10,000 = 20 shards of 450 rendered examples + 1,000 replay pages).\n\nThe repo is private: cloning needs a fine-grained GitHub token (Contents: read) stored as the Colab secret `GITHUB_TOKEN`.")
code(f'''import subprocess, os
TOTAL = 10000     # size of the training set. Raise it later (e.g. 20000) and rerun steps 6, 8 and 9: the finished part is kept
BRANCH = "training-mix"   # the branch that holds build_dataset.py; set to "main" once it is merged

token = None
try:
    from google.colab import userdata
    token = userdata.get("GITHUB_TOKEN")
except Exception as e:
    print("Could not read the GITHUB_TOKEN secret (", type(e).__name__, "). Add it in the key icon on the left, "
          "switch on 'Notebook access', then rerun this cell. Or paste the token here:")
    from getpass import getpass
    token = getpass("GitHub token: ").strip()
assert token, "no GitHub token given"
if not os.path.exists("/content/churro-newspaper/.git"):
    r = subprocess.run(f"git clone https://{{token}}@github.com/{REPO} /content/churro-newspaper",
                       shell=True, capture_output=True, text=True)
    print(r.stdout, r.stderr.replace(token, "***"))
assert os.path.exists("/content/churro-newspaper/README.md"), \\
    "clone failed: check that the token has read access to the Contents of {REPO}"
%cd /content/churro-newspaper
!git fetch -q origin && git checkout -q {{BRANCH}} && git pull -q
assert os.path.exists("build_dataset.py"), f"build_dataset.py is not on branch {{BRANCH}}"
gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
HAS_GPU = bool(gpu) and "T4" not in gpu
print("repo ready on branch", BRANCH, "| CPU cores:", os.cpu_count(), "| GPU:", gpu or "none",
      "" if HAS_GPU else "(step 5b will be skipped: it needs an L4 runtime)")''')

md("## 1b. Keep data and results in Google Drive\nThe Colab machine's disk is wiped when the runtime is recycled. This cell mounts Google Drive and points the `data/` and `results/` folders at `My Drive/churro-newspaper/`. The finished training set is about 9 GB of images, so the Drive needs that much free space.")
code('''import os
from google.colab import drive
drive.mount("/content/drive")
store = "/content/drive/MyDrive/churro-newspaper"
for d in ("data", "results"):
    os.makedirs(f"{store}/{d}", exist_ok=True)
    link = f"/content/churro-newspaper/{d}"
    if os.path.islink(link):
        os.unlink(link)
    elif os.path.isdir(link):
        !rm -rf {link}
    os.symlink(f"{store}/{d}", link)
print("data/ and results/ now live in Google Drive:", store)''')

md("## 2. Dependencies and fonts\nThe mix file lists several Song/Ming-style body fonts, one Kai-style font and three headline fonts. The last lines show the name of each font as installed (the Traditional Chinese face is the intended one), or MISSING. A missing font is left out of the set. Later runs must find the same fonts as the first one: after a runtime restart, run this cell again before step 6.")
code('''%cd /content/churro-newspaper
!pip install -q -r requirements.txt
!apt-get -qq install -y fonts-noto-cjk fonts-noto-cjk-extra fonts-arphic-uming fonts-arphic-ukai > /dev/null
import json, os
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    from huggingface_hub import login; login(os.environ["HF_TOKEN"]); print("Logged in to Hugging Face")
except Exception as e:
    print("No HF_TOKEN secret; continuing without login (slower download)")
from PIL import ImageFont
mix = json.load(open("configs/training_mix.json"))
for group in ("body", "bold"):
    for spec in sorted(set(mix["fonts"][group])):
        path, _, index = spec.partition(":")
        name = " ".join(ImageFont.truetype(path, 20, index=int(index or 0)).getname()) if os.path.exists(path) else "MISSING"
        print(f"{group:5s} {name:32s} {spec}")''')

md("""## 3. Text
The first training rounds drew from a small amount of text, so the same passages were rendered many times. Here the Wikisource scan collects up to 12 million characters of Republican-era text (it stops earlier if Wikisource has less; the scan can take a while).

`build_dataset.py corpus` then removes exact duplicates and sets 5% of the documents aside as **held-out text** that is never rendered into training images (a candidate whose passages also occur in the training text stays in the training part). The held-out part is decided once and then frozen: if more text is collected later, running `corpus` again only enlarges the training part and leaves out anything that overlaps the held-out text.""")
code('''%cd /content/churro-newspaper
!python prepare_data.py wikisource --max_chars 12000000 --out_file data/corpus/wikisource_roc_12m.jsonl
!python build_dataset.py corpus''')

md("## 4. Preview\nOne small shard (24 examples) in the mix's proportions, as plain files. The grid shows one example of each kind at each difficulty level; the title lists the rule changes a `real_like` example got.")
code('''%cd /content/churro-newspaper
!python build_dataset.py render --split preview --shards 0 --shard_size 24 --out data/training_set_preview --workers 2''')
code('''import json, matplotlib.pyplot as plt
from PIL import Image
folder = "data/training_set_preview/preview"
rows = [json.loads(l) for l in open(f"{folder}/shard-00000.jsonl")]
kinds, levels = ["spread", "page", "article", "block"], ["easy", "standard", "real_like"]
fig, ax = plt.subplots(len(kinds), len(levels), figsize=(21, 24))
for i, k in enumerate(kinds):
    for j, lv in enumerate(levels):
        a = ax[i][j]; a.axis("off")
        r = next((r for r in rows if r["kind"] == k and r["difficulty"] == lv), None)
        if r:
            a.imshow(Image.open(f"{folder}/shard-00000/{r['image']}"))
            a.set_title(f"{k} / {lv}  {r['n_chars']} chars\\n{', '.join(r['changes'])}", fontsize=11)
plt.tight_layout(); plt.show()
r = next(r for r in rows if r["kind"] == "block")
print(open(f"{folder}/shard-00000/{r['gold']}", encoding="utf-8").read())''')

md("""## 5a. Difficulty levels vs. real pages: text density (no GPU)
`check` renders two-page spreads at each difficulty level into `data/synth/check/<level>/`. `check_report` compares how many characters they hold per megapixel with the real dev pages, which shows whether the real pages are printed more densely (= smaller characters at the same image size) than the synthetic ones. It also lists the Chinese characters of the real dev pages that never occur in the training text. Neither needs a model. Only the dev pages are used here; the real test pages are not touched by this notebook.""")
code('''%cd /content/churro-newspaper
N_CHECK = 12   # spreads per difficulty level
!python prepare_data.py real --split dev
!python build_dataset.py check --n {N_CHECK}
!python build_dataset.py check_report''')

md("""## 5b. Difficulty levels vs. real pages: how the original CHURRO-3B reads them (L4 GPU)
Starts CHURRO with vLLM, has it read the check spreads of every level whole, and compares the share of its output that is really on the page (4-gram precision) with the same number on real dev pages. `analyze_errors.py` then shows, inside the `real_like` level, which rule changes and page features go with the lowest scores. Skipped without a GPU.""")
code('''import os, subprocess, time, urllib.request
os.chdir("/content/churro-newspaper")
if HAS_GPU:
    !pip install -q vllm==0.10.2 "transformers==4.55.2"
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models", timeout=3)
        print("CHURRO server already running")
    except Exception:
        subprocess.Popen(
            "vllm serve stanford-oval/churro-3B --served-model-name churro --dtype bfloat16 "
            "--max-model-len 32768 --seed 0 --trust-remote-code --gpu-memory-utilization 0.9 --port 8000 "
            "> /content/vllm.log 2>&1", shell=True, start_new_session=True)
        print("CHURRO server starting; log at /content/vllm.log")
    for i in range(120):
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5); print("CHURRO server ready"); break
        except Exception:
            if i % 6 == 0: print(f"waiting… ({i * 10} s)")
            time.sleep(10)
    else:
        print("Server did not start within 20 minutes; last lines of the log:"); print(open("/content/vllm.log").read()[-3000:])
else:
    print("no L4 GPU: skipped")''')
code('''%cd /content/churro-newspaper
if HAS_GPU:
    for level in ("easy", "standard", "real_like"):
        !python crop_diagnostic.py --pages data/synth/check/{level} --grid --out results/check/{level} --workers 2
    if not os.path.exists("results/expA_real/summary.json"):
        !python crop_diagnostic.py --pages data/real/dev --grid --limit 10 --out results/expA_real --workers 2
    !python build_dataset.py check_report
    !python analyze_errors.py --pages data/synth/check/real_like --results results/check/real_like --real results/expA_real/summary.json --out results/check/real_like/analysis
else:
    print("no L4 GPU: skipped")''')

md("""## 6. Build the training set (no GPU)
Renders the shards that `TOTAL` needs (20 shards of 450 examples for 10,000). Each shard is rendered on the local disk, packed into one `.tar`, and moved to `data/training_set/train/` in Drive together with a `.jsonl` that lists its examples. Ten thousand take roughly 1 to 2 hours on two CPU cores and about 4.5 GB in Drive.

- **Stopping and continuing.** A shard counts as finished when its `.jsonl` exists. After a disconnect, run steps 1, 1b and 2 and then this cell again: finished shards are skipped, a half-built one is redone (at most a few minutes of work are lost).
- **Damaged uploads.** The first line checks every finished shard against its recorded size and removes any that did not reach Drive completely, so that it is built again.
- **More later.** Raise `TOTAL` in the first cell and run this cell again. The new shards are added; the first ones stay exactly as they are, so the larger set contains the smaller one. Every shard holds the kinds and difficulty levels in the mix's proportions.
- **Same set, same ingredients.** The run stops with an explanation if the mix file, the drawing rules or the installed fonts differ from the ones the earlier shards were built with.""")
code('''%cd /content/churro-newspaper
import os
!python build_dataset.py verify --fix
!python build_dataset.py render --total {TOTAL} --tar --tmp /content/tmp --workers {os.cpu_count()}
!python build_dataset.py verify''')

md("## 7. Test pages: training text vs. held-out text\nTwo shards that are never trained on, in the same proportions as the training set. `test_seen_text` is rendered from the training text (new pages, known passages), `test_heldout_text` from the text that was set aside. A fine-tuned model that scores clearly higher on the first is reciting text rather than reading the page. The last line samples lines from the held-out test pages and reports how many occur in the held-out text and how many in the training text.")
code('''%cd /content/churro-newspaper
!python build_dataset.py render --split test_seen_text --shards 0 --tar --tmp /content/tmp --workers {os.cpu_count()}
!python build_dataset.py render --split test_heldout_text --shards 0 --tar --tmp /content/tmp --workers {os.cpu_count()}
!python build_dataset.py verify --split test_seen_text
!python build_dataset.py verify --split test_heldout_text''')

md("## 8. Pages of CHURRO's training set to mix in\nChooses the replay share of `TOTAL` (1,000 pages for 10,000) from the **train** split of the CHURRO dataset, spread over all of its sources, and writes their ids to `data/training_set/replay/replay_ids.jsonl`. Only the metadata columns are read. With a larger `TOTAL` later, the earlier choice is kept and more pages are added. Add `--export` to also download the images and transcriptions; on a machine that already holds the dataset the id list is enough.")
code('''%cd /content/churro-newspaper
!python build_dataset.py replay --total {TOTAL}''')

md("## 9. What was built, and how\nExamples per kind and difficulty level, characters, how often each passage of the text was rendered, an approximate token count for one pass, and one line per run that built these shards (time, code version, text version, fonts, library versions). The second cell measures exact text token counts with the model's tokenizer on a sample, to compare with the training sequence-length limit.")
code('''%cd /content/churro-newspaper
!python build_dataset.py stats
!python build_dataset.py stats --split test_heldout_text''')
code('''%cd /content/churro-newspaper
!pip install -q transformers
!python build_dataset.py stats --tokenizer stanford-oval/churro-3B --sample 200 | tail -6''')

md("## 10. Before closing the runtime\nFiles written to Drive are uploaded in the background. This cell waits until everything has reached Drive and then disconnects it; closing the runtime earlier can leave the last shards incomplete (step 6 would detect and rebuild them next time). To continue working afterwards, run step 1b again.")
code('''from google.colab import drive
drive.flush_and_unmount()
print("Everything is in Drive.")''')

md("""## Where the set is
`My Drive/churro-newspaper/data/training_set/`:

- `mix.json`, `drawing_rules.json`: what the set is made of (kinds, difficulty levels, limits, every renderer setting)
- `build_log.jsonl`: one line per run: time, command, code version, text version, fonts, library versions
- `train/shard-000NN.tar`: `<id>.jpg` + `<id>.xml` (gold transcription in CHURRO's XML) for 450 examples; `train/shard-000NN.jsonl`: one line per example (kind, difficulty, rule changes, size, characters, features, the run that built it)
- `test_seen_text/`, `test_heldout_text/`: the two test shards
- `replay/replay_ids.jsonl`: the CHURRO training pages to mix in

The text split is in `My Drive/churro-newspaper/data/corpus/splits/mix_v1/` (`train.jsonl`, `heldout.jsonl`, `split.json`).

A subset for one training run (for example only spreads and pages, or the first 5,000 examples) is one command: `python build_dataset.py list --kinds spread,page --n 5000 --out_file subset.jsonl`.""")

nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/CHURRO_training_set.ipynb")
print("written notebooks/CHURRO_training_set.ipynb,", len(cells), "cells")
