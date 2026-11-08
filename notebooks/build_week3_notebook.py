"""Builds notebooks/CHURRO_week3_agent_tools.ipynb (run from the repo root: python notebooks/build_week3_notebook.py)."""
import nbformat as nbf

REPO = "yatingzhuzz/churro-newspaper"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md(f"""# CHURRO on Republican-era Chinese newspapers: agent tools (week of Nov 2)

CS224V project. Everything here uses the **original, untrained CHURRO-3B**; the fine-tuned model from Kevin's run plugs in later by changing the vLLM command (step 4). Real pages come only from the **dev** split.

The code lives in GitHub ([{REPO}](https://github.com/{REPO})); this notebook only runs it. Steps:

1. Clone the repo (private: needs a GitHub token in Colab secrets, see step 1).
2. Install dependencies, fonts, start CHURRO.
3. Prepare real dev pages and the Wikisource text corpus (same as last week).
4. **Render a base set** with `render.py` from `configs/base.json` (same settings as last week's best set S2, but every rule is now a knob in the config).
5. **CHURRO reads the base set** → per-page scores.
6. **`analyze_errors.py`**: which kinds of pages (character size, aging, blocks, ads, column length, ...) does the model score worst on?
7. **`probe.py`**: try the candidate rule changes in `configs/candidates.json`, rank them by how much they hurt the model, and flag the ones that no longer look like real newspapers.

Needs an **L4** runtime (Runtime → Change runtime type).""")

md("## 1. GPU check + clone the repo\nThe repo is private. Create a GitHub token (GitHub → Settings → Developer settings → Fine-grained tokens, repository access: this repo, permission: Contents read) and store it in Colab as a secret named `GITHUB_TOKEN` (key icon in the left sidebar, allow notebook access). Without the secret you are prompted for it.")
code(f'''import subprocess, os
gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
assert gpu, "No GPU found: select an L4 runtime (Runtime -> Change runtime type)"
assert "T4" not in gpu, "T4 does not support bf16: select an L4 runtime"
print("GPU:", gpu)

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
if os.path.exists("/content/churro-newspaper/.git"):
    !cd /content/churro-newspaper && git pull
    print("repo updated")
else:
    r = subprocess.run(f"git clone https://{{token}}@github.com/{REPO} /content/churro-newspaper",
                       shell=True, capture_output=True, text=True)
    print(r.stdout, r.stderr.replace(token, "***"))
assert os.path.exists("/content/churro-newspaper/README.md"), \\
    "clone failed: check that the token has read access to the Contents of yatingzhuzz/churro-newspaper"
print("repo ready")
%cd /content/churro-newspaper
!ls''')

md("## 1b. Keep data and results in Google Drive\nThe Colab machine's disk is wiped when the runtime is recycled. This cell mounts your Google Drive and points the `data/` and `results/` folders at `My Drive/churro-newspaper/`, so downloaded pages, rendered sets and model outputs survive. Every script caches its outputs, so after a crash rerunning a cell continues where it stopped.")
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
print("data/ and results/ now live in Google Drive:", store)
!ls -la /content/churro-newspaper | grep -E "data|results"''')

md("## 2. Install dependencies and fonts, start CHURRO\n`transformers` is pinned to 4.55.2 for vLLM 0.10.2. The server starts in the background and takes a few minutes; step 3 does not need it.")
code('''!pip install -q vllm==0.10.2 "transformers==4.55.2" -r requirements.txt
!apt-get -qq install -y fonts-noto-cjk fonts-arphic-uming > /dev/null
import os
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    from huggingface_hub import login; login(os.environ["HF_TOKEN"]); print("Logged in to Hugging Face")
except Exception as e:
    print("No HF_TOKEN secret; continuing without login (slower download)")
print("Dependencies installed")''')
code('''import os, subprocess, urllib.request
os.chdir("/content/churro-newspaper")
try:
    urllib.request.urlopen("http://localhost:8000/v1/models", timeout=3)
    print("CHURRO server already running")
except Exception:
    subprocess.Popen(
        "vllm serve stanford-oval/churro-3B --served-model-name churro --dtype bfloat16 "
        "--max-model-len 32768 --seed 0 --trust-remote-code --gpu-memory-utilization 0.9 --port 8000 "
        "> /content/vllm.log 2>&1", shell=True, start_new_session=True)
    print("CHURRO server starting; log at /content/vllm.log")''')

md("## 3. Real dev pages + text corpus\nSame as last week: 30 Chinese printed dev pages, and Republican-era text from Chinese Wikisource (not in CHURRO's training data). Takes a few minutes the first time.")
code('''%cd /content/churro-newspaper
!python prepare_data.py real --split dev
!python prepare_data.py wikisource --max_chars 3000000
!python inspect_gold.py --gold data/real/dev''')

md("## 4. Render the base set\n`configs/base.json` holds every rule as a knob (see the top of `render.py` for what each one means). `--set` changes any of them from the command line; the resolved config is saved next to the pages, and each page's `.json` records the values it actually got (its *features*).")
code('''%cd /content/churro-newspaper
!python render.py --config configs/base.json --n 20 --seed 0 --out data/synth/base --debug
!python render.py --config configs/base.json --print_config | head -40''')
code('''# look at one page (left: degraded image, right: clean image with block boxes and reading order)
import glob, matplotlib.pyplot as plt
from PIL import Image
p = sorted(x for x in glob.glob("data/synth/base/*.jpg") if not x.endswith("_debug.jpg"))[0]
fig, ax = plt.subplots(1, 2, figsize=(22, 8))
ax[0].imshow(Image.open(p)); ax[0].axis("off")
ax[1].imshow(Image.open(p[:-4] + "_debug.jpg")); ax[1].axis("off")
plt.tight_layout(); plt.show()
import json; print(json.dumps(json.load(open(p[:-4] + ".json"))["features"], ensure_ascii=False, indent=1))''')

md("## 5. CHURRO reads the base set\nWaits for the server, then transcribes the 20 pages whole (2 requests at a time; outputs are cached, so rerunning resumes). Also runs the real dev pages whole if last week's result is not there, because step 7 needs them as the realism reference.")
code('''import time, urllib.request
for i in range(120):
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5); print("CHURRO server ready"); break
    except Exception:
        if i % 6 == 0: print(f"waiting… ({i * 10} s)")
        time.sleep(10)
else:
    print("Server did not start within 20 minutes; last lines of the log:"); print(open("/content/vllm.log").read()[-3000:])''')
code('''%cd /content/churro-newspaper
!python crop_diagnostic.py --pages data/synth/base --grid --out results/base --workers 2
import os
if not os.path.exists("results/expA_real/summary.json"):
    !python crop_diagnostic.py --pages data/real/dev --grid --limit 10 --out results/expA_real --workers 2''')

md("## 6. Which pages does the model score worst on?\n`analyze_errors.py` joins each page's score with its features and ranks the features by how much the score changes across their low / mid / high buckets. Ranked by `char_f1` (how much of the page was read correctly, order ignored); add `--metric ngram4_precision` to rank by how much of the output is real text instead.")
code('''%cd /content/churro-newspaper
!python analyze_errors.py --pages data/synth/base --results results/base --real results/expA_real/summary.json --out results/base/analysis''')

md("## 7. Probe: which rule change hurts the model most?\nFor each candidate in `configs/candidates.json`, renders a few pages, has CHURRO read them, and compares with the base set. The realism column compares the candidate's 4-gram precision with the real pages: `ok` within 10 points, else `too easy` / `too hard`. Candidates that lower the score *and* stay realistic are the ones to put in the next training batch. 6 pages per candidate × 16 candidates ≈ 100 requests; with `--n 3` it is a quick first look.")
code('''%cd /content/churro-newspaper
!python probe.py --base configs/base.json --candidates configs/candidates.json --n 6 --seed 100 --out results/probe_round0 --real results/expA_real/summary.json --workers 2''')
code('''# edit a candidate here and rerun the cell above (new names are rendered + scored; finished ones are cached)
import json
cands = json.load(open("configs/candidates.json"))
print(json.dumps(cands, ensure_ascii=False, indent=1))''')

md("## 8. Export results")
code('''!cd /content/churro-newspaper && zip -qr /content/week3_results.zip results data/synth/base/config.json
from google.colab import files
files.download("/content/week3_results.zip")''')

md("## If the server dies (OOM) \nShow the log, restart the server, then rerun the cell that failed (outputs are cached).")
code('''import subprocess, time, urllib.request, os
os.chdir("/content/churro-newspaper")
print(open("/content/vllm.log").read()[-2500:]); print("=" * 80)
subprocess.run("pkill -f '[v]llm serve'", shell=True); time.sleep(20)
subprocess.Popen("vllm serve stanford-oval/churro-3B --served-model-name churro --dtype bfloat16 "
                 "--max-model-len 32768 --seed 0 --trust-remote-code --gpu-memory-utilization 0.9 --port 8000 "
                 ">> /content/vllm.log 2>&1", shell=True, start_new_session=True)
for i in range(120):
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5); print("server ready"); break
    except Exception:
        time.sleep(10)''')

nb["cells"] = cells
nb["metadata"] = {"colab": {"provenance": [], "gpuType": "L4"}, "accelerator": "GPU",
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
nbf.write(nb, "notebooks/CHURRO_week3_agent_tools.ipynb")
print("written notebooks/CHURRO_week3_agent_tools.ipynb,", len(cells), "cells")
