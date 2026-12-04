"""Generate the TR@CE Kaggle notebooks from one source, so their environment setup is identical.

    python kaggle/build_kaggle_notebooks.py

Writes:
  kaggle/kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li.ipynb
  kaggle/kaggle_gpu_mega_pna_seed0_recheck_and_li_small_speed_test.ipynb
  kaggle/kaggle_gpu_mega_pna_li_small_training_one_seed.ipynb
  kaggle/kaggle_gpu_mega_pna_hi_small_edge_score_export_for_identifier_sweep_3_seeds.ipynb

Edit this file, not the .ipynb files. See kaggle/HOW_TO_RUN_THE_KAGGLE_NOTEBOOKS.md.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

# --------------------------------------------------------------------------------------
# Shared cells
# --------------------------------------------------------------------------------------

HELPERS = r'''
import os, re, json, glob, time, hashlib, shutil, subprocess, threading
from pathlib import Path

# Official MEGA code, same commit as the lab PC (setup/mega_gnn_official_repo_commit_used.txt).
MEGA_REPO   = "https://github.com/hcagri/MEGA-GNN-TMLR.git"
MEGA_COMMIT = "770a8919cc64a19fdf4a4de470f3176d6a62ccbc"

ENV  = Path("/tmp/megagnn_env")         # Python 3.9 env, like conda env "megagnn" on the lab PC
PY   = ENV / "bin" / "python"
MEGA = Path("/tmp/MEGA-GNN-TMLR")
DATA = Path("/tmp/mega_data")           # = dataset.dir; files live in DATA/AML/<name>/{raw,processed}
WORK = Path("/kaggle/working")          # everything here is saved as notebook output
WORK.mkdir(parents=True, exist_ok=True)

# Kaggle sets MPLBACKEND to its inline backend; our Python 3.9 env does not have it, and
# matplotlib (imported by torchmetrics inside MEGA) refuses to start. Use a plain backend.
os.environ["MPLBACKEND"] = "Agg"

def sh(cmd, cwd=None, check=True, quiet=False):
    """Run a shell command; print the tail of its output; raise on failure."""
    if not quiet:
        print(f"$ {cmd}")
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if not quiet and p.stdout.strip():
        print(p.stdout[-3000:])
    if check and p.returncode != 0:
        raise RuntimeError(f"failed ({p.returncode}): {cmd}\n{p.stdout[-3000:]}")
    return p.stdout

SHOW = re.compile(r"^(train|val|test): |^> Epoch|Avg time|Total train|Traceback|Error|error:|"
                  r"Zero-shot|Start from epoch|Num parameters|built in|CUDA out of memory")

def stream(cmd, cwd, log_path, extra_env=None):
    """Run a long command, timestamp every output line (like the lab run script),
    write the full log, print only the important lines. Returns (returncode, [(t, line)])."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", **(extra_env or {}))
    print(f"$ {cmd}\n  (full log: {log_path})")
    lines = []
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        for line in p.stdout:
            t = time.time()
            line = line.rstrip("\n")
            lines.append((t, line))
            log.write(time.strftime("%H:%M:%S ", time.localtime(t)) + line + "\n")
            if SHOW.search(line):
                print(time.strftime("%H:%M:%S ", time.localtime(t)) + line[:220])
        p.wait()
    return p.returncode, lines

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def find_one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(f"{what} not found ({pattern}). Add it in the notebook's Input panel.")
    return hits[0]
'''

ENV_SETUP = r'''
# Same versions as the lab PC (setup/pip_packages_for_mega_gnn.txt), Python 3.9 like conda env "megagnn".
# torch_geometric 2.5.2 is inferred from the lab's conda build date; confirm on the lab PC with
#   python -c "import torch_geometric; print(torch_geometric.__version__)"
PYG_WHEELS = "https://data.pyg.org/whl/torch-2.2.0+cu118.html"
PINNED = ("torch-geometric==2.5.2 numpy==1.26.4 scipy==1.13.1 pandas==2.0.3 scikit-learn==1.3.0 "
          "torchmetrics==1.5.2 lightning-utilities==0.15.2 yacs==0.1.8 tensorboardX==2.6.5 ogb==1.3.6 "
          "deepsnap==0.2.1 networkx==3.2.1 seaborn==0.13.2 matplotlib==3.9.2 tabulate==0.9.0 "
          "pybind11==3.1.0 gdown==5.2.2 \"setuptools<81\" pyyaml munch tqdm wandb")

t0 = time.time()
if not PY.exists():
    sh("curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/1.5.10 | tar -xj -C /tmp bin/micromamba")
    sh(f"/tmp/bin/micromamba -r /tmp/mamba_root create -y -q -p {ENV} -c conda-forge "
       f"python=3.9 datatable pip", quiet=True)
    sh(f"{PY} -m pip install -q torch==2.2.2 --index-url https://download.pytorch.org/whl/cu118", quiet=True)
    sh(f"{PY} -m pip install -q pyg-lib==0.4.0+pt22cu118 torch-scatter==2.1.2+pt22cu118 "
       f"torch-sparse==0.6.18+pt22cu118 torch-cluster==1.6.3+pt22cu118 "
       f"torch-spline-conv==1.2.2+pt22cu118 -f {PYG_WHEELS}", quiet=True)
    sh(f"{PY} -m pip install -q {PINNED}", quiet=True)

if not MEGA.exists():
    sh(f"git clone -q {MEGA_REPO} {MEGA}")
sh(f"git checkout -q {MEGA_COMMIT}", cwd=MEGA)
sh(f"{PY} -m pip install -q .", cwd=MEGA / "genagg", quiet=True)          # NON-editable (lab setup step 5)
sh(f"{PY} setup.py build_ext --inplace", cwd=MEGA / "MegaGNN" / "cpp", quiet=True)

VERSIONS = json.loads(sh(f"""{PY} -c "
import json, torch, torch_geometric, numpy, pandas, sklearn, datatable
import MegaGNN  # checks the whole package imports
print(json.dumps(dict(python='3.9', torch=torch.__version__, cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(), torch_geometric=torch_geometric.__version__,
    numpy=numpy.__version__, pandas=pandas.__version__, sklearn=sklearn.__version__,
    datatable=datatable.__version__,
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)))
" """, cwd=MEGA, quiet=True).strip().splitlines()[-1])
VERSIONS["mega_commit"] = sh("git rev-parse HEAD", cwd=MEGA, quiet=True).strip()
print(json.dumps(VERSIONS, indent=1))
print(f"environment ready in {time.time() - t0:.0f}s")
'''

# --------------------------------------------------------------------------------------
# Notebook 1: CPU, build the processed dataset cache once
# --------------------------------------------------------------------------------------

CPU_INTRO = r'''
# TR@CE: build the MEGA processed-data cache for AMLworld Small-HI and Small-LI (CPU)

MEGA turns each raw CSV into a processed cache (`data.pt`, `simp_edge_batch.pt`, ...) on first use. That step is slow, pure-CPU Python work, so we do it **once here, on a CPU session, which uses no GPU quota**. The GPU notebooks then load the cache.

**Settings:** Accelerator **None (CPU)**. Internet **On**.
**Input:** the public dataset *IBM Transactions for Anti Money Laundering (AML)* (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`).
**Run:** Save Version → **Save & Run All**.
**Output:** `mega_processed_cache/AML/<name>/processed/*` and `mega_processed_cache_manifest.json`. After it finishes, add **this notebook's output** as an input to the GPU notebook.

Same code commit and same package versions as the lab PC; nothing in the MEGA repo is edited.
'''

CPU_PARAMS = r'''
DATASETS = {"Small-HI": "HI-Small_Trans.csv",   # recheck of seed 0 needs HI
            "Small-LI": "LI-Small_Trans.csv"}   # LI-Small runs on Kaggle
CONFIG_FOR = {name: f"configs/PNA/AML-{name}-MEGA-PNA.yaml" for name in DATASETS}
'''

CPU_RAW = r'''
import pandas as pd
manifest = {"versions": VERSIONS, "datasets": {}}
for name, csv in DATASETS.items():
    src = find_one(f"/kaggle/input/**/{csv}", csv)
    raw = DATA / "AML" / name / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    link = raw / csv
    if not link.exists():
        link.symlink_to(src)
    lab = pd.read_csv(src, usecols=["Is Laundering"])["Is Laundering"]
    manifest["datasets"][name] = {"raw_csv": csv, "raw_csv_sha256": sha256(src),
                                  "transactions": int(len(lab)), "laundering": int(lab.sum())}
    print(name, manifest["datasets"][name])
# lab PC reference for HI-Small: 5,078,345 transactions, 5,177 laundering
'''

CPU_BUILD = r'''
BUILD = r"""
import sys, time
import MegaGNN  # registers custom modules and config keys
from MegaGNN.graphgym.config import cfg, set_cfg
from MegaGNN.loader.master_loader import load_dataset_master
name, config = sys.argv[1], sys.argv[2]
set_cfg(cfg)
cfg.merge_from_file(config)
t = time.time()
load_dataset_master('AML', name, sys.argv[3])
print(f"built in {time.time() - t:.0f}s")
"""
(MEGA / "build_cache_once.py").write_text(BUILD)

for name in DATASETS:
    t0 = time.time()
    rc, _ = stream(f"{PY} build_cache_once.py {name} {CONFIG_FOR[name]} {DATA}", cwd=MEGA,
                   log_path=WORK / f"cache_build_{name}.log")
    if rc:
        raise RuntimeError(f"cache build failed for {name}, see {WORK}/cache_build_{name}.log")
    manifest["datasets"][name]["build_seconds"] = round(time.time() - t0)
'''

CPU_SAVE = r'''
OUT = WORK / "mega_processed_cache" / "AML"
for name in DATASETS:
    src = DATA / "AML" / name / "processed"
    dst = OUT / name / "processed"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    manifest["datasets"][name]["processed_files"] = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(dst.iterdir())}
(WORK / "mega_processed_cache_manifest.json").write_text(json.dumps(manifest, indent=1))
print(sh(f"du -sh {OUT}/*", quiet=True))
print("Done. Add this notebook's output as an input to the GPU notebook.")
'''

# --------------------------------------------------------------------------------------
# Notebook 2: GPU, recheck seed 0 + LI-Small speed test
# --------------------------------------------------------------------------------------

GPU_INTRO = r'''
# TR@CE: MEGA-PNA seed 0 recheck on Kaggle + LI-Small speed test (GPU)

**Part A: recheck.** Loads the HI-Small seed 0 best checkpoint (epoch 39, trained on the lab PC's RTX 4000 Ada) and evaluates it on Kaggle's GPU with the **unmodified MEGA code** (resume from epoch 39 with `optim.max_epoch 0`, which only evaluates). Evaluation samples neighbours at random, so it repeats with 3 sampling seeds to measure that noise, then checks the lab's numbers fall inside it.

**Part B: speed test.** 3 LI-Small epochs with the lab's settings (batch 4096 × accumulation 8, 512 iterations/epoch). Measures train time per epoch, eval time and peak GPU memory, then projects how many epochs fit in one Kaggle session. This answers whether an LI-Small seed fits in 12 h (MEGA's `auto_resume` reloads weights only, not the optimizer, so a run cannot be split across sessions).

**Settings:** Accelerator **GPU T4 x2** (MEGA uses one T4; keep the same type for every LI-Small seed). Internet **On**.
**Inputs:** (1) the output of `kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li`, (2) a private dataset holding `39.ckpt` (`results/mega_pna_seed0_100_epochs/best_model_checkpoint/39.ckpt`).
**Run:** Save Version → **Save & Run All**. **Output:** `mega_seed0_recheck_and_li_small_speed_test_report.json` + logs.
'''

GPU_PARAMS = r'''
# HI-Small seed 0, best-validation checkpoint, measured on the lab PC during training
# (results/mega_pna_seed0_100_epochs/{val,test}/stats.json, epoch 39)
LAB_EPOCH_39 = {"val":  {"f1": 0.6689, "pr-auc": 0.6168, "auc": 0.9889},
                "test": {"f1": 0.7712, "pr-auc": 0.763,  "auc": 0.9903}}
CKPT_SHA256 = "aca1261812c58000d4a03fdc73bf9023b3303b71bbd8e3f855c68b62a84dde31"
CKPT_EPOCH  = 39

EVAL_SAMPLING_SEEDS = [0, 1, 2]   # neighbour-sampling draws for the recheck
TOL_FLOOR = 0.01                  # pass if |lab - kaggle mean| <= max(TOL_FLOOR, 3 x kaggle std)

SPEED_TEST_EPOCHS = 3             # epoch 0 eval, epoch 1 train only, epoch 2 eval
NUM_WORKERS = 3                   # Kaggle GPU sessions have 4 vCPUs (lab used 6 of 28)
SESSION_BUDGET_H = 11.0           # leave ~1 h of the 12 h limit for setup and saving
LAB_SETTINGS = ("train.batch_size 4096 optim.batch_accumulation 8 train.iter_per_epoch 512 "
                "wandb.use False")
ALLOC = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
'''

GPU_INPUTS = r'''
cache = Path(find_one("/kaggle/input/**/mega_processed_cache", "processed cache (CPU notebook output)"))
manifest = json.loads(Path(find_one("/kaggle/input/**/mega_processed_cache_manifest.json",
                                    "cache manifest")).read_text())
for name in ["Small-HI", "Small-LI"]:
    dst = DATA / "AML" / name
    (dst / "raw").mkdir(parents=True, exist_ok=True)   # raw CSV not needed once processed exists
    if not (dst / "processed").exists():
        shutil.copytree(cache / "AML" / name / "processed", dst / "processed")
print("cache built with:", manifest["versions"].get("torch"), "| datasets:",
      {k: (v["transactions"], v["laundering"]) for k, v in manifest["datasets"].items()})

ckpt = find_one("/kaggle/input/**/39.ckpt", "seed 0 checkpoint 39.ckpt")
assert sha256(ckpt) == CKPT_SHA256, "39.ckpt is not the lab PC's seed 0 best checkpoint"
print("checkpoint OK:", ckpt)

GPU_NAME = VERSIONS["gpu"]
assert GPU_NAME, "No GPU: set Accelerator = GPU T4 x2 in the notebook settings"
print(sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", quiet=True))

class Sampler:
    """Peak GPU memory (MiB) and mean CPU load while a command runs."""
    def __enter__(self):
        self.mem_file = open("/tmp/gpu_mem.csv", "w")
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits", "-l", "1"],
                                  stdout=self.mem_file, stderr=subprocess.DEVNULL)
        self.load, self.stop = [], threading.Event()
        def watch():
            while not self.stop.wait(5):
                self.load.append(float(open("/proc/loadavg").read().split()[0]))
        threading.Thread(target=watch, daemon=True).start()
        return self
    def __exit__(self, *exc):
        self.p.terminate(); self.stop.set(); self.mem_file.close()
        used = [int(x) for x in open("/tmp/gpu_mem.csv").read().split() if x.isdigit()]
        self.peak_mib = max(used) if used else None
        self.mean_load = round(sum(self.load) / len(self.load), 2) if self.load else None
'''

GPU_RECHECK = r'''
CFG_HI = "configs/PNA/AML-Small-HI-MEGA-PNA.yaml"
recheck = {"val": [], "test": []}
for s in EVAL_SAMPLING_SEEDS:
    out = Path(f"/tmp/mega_recheck_sampling_seed{s}")
    run_dir = out / "AML-Small-HI-MEGA-PNA" / str(s)
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    shutil.copy(ckpt, run_dir / "ckpt" / f"{CKPT_EPOCH}.ckpt")
    cmd = (f"{PY} -u -m MegaGNN.main --cfg {CFG_HI} dataset.dir {DATA} out_dir {out} seed {s} "
           f"{LAB_SETTINGS} num_workers {NUM_WORKERS} "
           f"train.auto_resume True train.epoch_resume {CKPT_EPOCH} optim.max_epoch 0 "
           f"train.ckpt_clean False")
    with Sampler() as smp:
        rc, _ = stream(cmd, cwd=MEGA, log_path=WORK / f"recheck_seed0_ckpt_sampling_seed{s}.log",
                       extra_env=ALLOC)
    if rc:
        raise RuntimeError(f"recheck failed, see {WORK}/recheck_seed0_ckpt_sampling_seed{s}.log")
    for split in ["val", "test"]:
        rows = [json.loads(l) for l in (run_dir / split / "stats.json").read_text().splitlines() if l.strip()]
        row = [r for r in rows if r["epoch"] == CKPT_EPOCH][-1]
        recheck[split].append(row)
    print(f"sampling seed {s}: test f1 {recheck['test'][-1]['f1']}, pr-auc {recheck['test'][-1]['pr-auc']}"
          f" | peak GPU {smp.peak_mib} MiB")

import statistics as st
rows, recheck_pass = [], True
for split in ["val", "test"]:
    for m, lab in LAB_EPOCH_39[split].items():
        vals = [r[m] for r in recheck[split]]
        mean, sd = st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)
        tol = max(TOL_FLOOR, 3 * sd)
        ok = abs(mean - lab) <= tol
        recheck_pass &= ok
        rows.append({"split": split, "metric": m, "lab": lab, "kaggle_mean": round(mean, 4),
                     "kaggle_sd": round(sd, 4), "kaggle_values": vals, "tolerance": round(tol, 4),
                     "status": "PASS" if ok else "FAIL"})
print(f"\n{'split':5} {'metric':7} {'lab':>7} {'kaggle':>7} {'sd':>6} {'tol':>6}  status")
for r in rows:
    print(f"{r['split']:5} {r['metric']:7} {r['lab']:7.4f} {r['kaggle_mean']:7.4f} "
          f"{r['kaggle_sd']:6.4f} {r['tolerance']:6.4f}  {r['status']}")
print("\nRECHECK:", "PASS" if recheck_pass else "FAIL",
      "| note: the lab uses TF32 on Ada; the T4 computes in full FP32")
'''

GPU_SPEED = r'''
CFG_LI = "configs/PNA/AML-Small-LI-MEGA-PNA.yaml"
out = Path("/tmp/mega_li_small_speed_test")
cmd = (f"{PY} -u -m MegaGNN.main --cfg {CFG_LI} dataset.dir {DATA} out_dir {out} seed 0 "
       f"{LAB_SETTINGS} num_workers {NUM_WORKERS} optim.max_epoch {SPEED_TEST_EPOCHS} "
       f"train.eval_period 100")
t_start = time.time()
with Sampler() as smp:
    rc, lines = stream(cmd, cwd=MEGA, log_path=WORK / "li_small_speed_test_3_epochs.log", extra_env=ALLOC)
if rc:
    raise RuntimeError(f"speed test failed, see {WORK}/li_small_speed_test_3_epochs.log")

def t_of(pattern):
    hits = [t for t, l in lines if re.search(pattern, l)]
    return hits[0] if hits else None

t_train0, t_end0 = t_of(r"^train: \{'epoch': 0,"), t_of(r"^> Epoch 0:")
t_train1 = t_of(r"^train: \{'epoch': 1,")
train_epoch_s = t_train1 - t_end0          # epoch 1 has no evaluation: pure training
eval_s = t_end0 - t_train0                 # val + test pass after epoch 0
startup_s = t_train0 - t_start - train_epoch_s   # data loading + model summary, approx

li = manifest["datasets"]["Small-LI"]
train_tx_approx = round(0.64 * li["transactions"])   # day split gives ~64% train on HI-Small
iters_full_pass = -(-train_tx_approx // 4096)
eval_period = 4                                      # paper and lab
def plan(iters):
    epoch_s = train_epoch_s * iters / 512 + eval_s / eval_period
    fit = int((SESSION_BUDGET_H * 3600 - startup_s - 600) // epoch_s)   # 600 s env setup
    return {"iters_per_epoch": iters, "avg_epoch_s": round(epoch_s), "epochs_fit_in_session": fit,
            "hours_for_68_epochs": round(68 * epoch_s / 3600, 1),
            "hours_for_100_epochs": round(100 * epoch_s / 3600, 1)}

speed = {"gpu": GPU_NAME, "num_workers": NUM_WORKERS, "train_epoch_512_iters_s": round(train_epoch_s),
         "sec_per_iter": round(train_epoch_s / 512, 3), "eval_val_plus_test_s": round(eval_s),
         "startup_s": round(startup_s), "peak_gpu_mib": smp.peak_mib, "mean_cpu_load": smp.mean_load,
         "lab_hi_small_reference": {"gpu": "RTX 4000 Ada", "train_epoch_512_iters_s": "~285",
                                    "eval_val_plus_test_s": "~66", "peak_gpu_mib": "~10800"},
         "option_a_lab_settings_512_iters": plan(512),
         "option_b_paper_li_config_full_pass": plan(iters_full_pass),
         "note": "seed 0 on HI-Small: best epoch 39, early stop fired at 67 (100-epoch budget)"}
print(json.dumps(speed, indent=1))
'''

GPU_REPORT = r'''
report = {"versions": VERSIONS, "cache_manifest": manifest["datasets"],
          "recheck": {"verdict": "PASS" if recheck_pass else "FAIL", "rows": rows,
                      "per_seed": recheck},
          "li_small_speed_test": speed}
(WORK / "mega_seed0_recheck_and_li_small_speed_test_report.json").write_text(json.dumps(report, indent=1))
print("RECHECK:", report["recheck"]["verdict"])
for k in ["option_a_lab_settings_512_iters", "option_b_paper_li_config_full_pass"]:
    p = speed[k]
    print(f"{k}: {p['avg_epoch_s']} s/epoch -> {p['epochs_fit_in_session']} epochs per session, "
          f"68 epochs = {p['hours_for_68_epochs']} h, 100 epochs = {p['hours_for_100_epochs']} h")
'''

# --------------------------------------------------------------------------------------
# Notebook 3: GPU, LI-Small MEGA-PNA training (one seed per Kaggle session)
# --------------------------------------------------------------------------------------

TRAIN_INTRO = r'''
# TR@CE: MEGA-PNA training on AMLworld LI-Small, one seed (GPU)

Trains MEGA-PNA on **LI-Small** with the official, unmodified MEGA code and the paper's LI config (`AML-Small-LI-MEGA-PNA.yaml`), using **the same deviations and the same early-stop rule as the HI-Small runs on the lab PC**:

- batch 4096 × accumulation 8 (paper 8192 × 4), **512 iterations per epoch** (the paper's LI config does a full pass), 100-epoch budget;
- early stop, identical to `scripts/summarise_mega_validation_progress.py` (embedded below): never before epoch 40; stop when val F1 and val PR-AUC have not improved by 0.005 for 24 epochs, or train loss is flat (<1%) over 24 epochs and val F1 stalled. Validation and train only, never test;
- **Kaggle only:** a wall-clock cap stops training cleanly after `TRAIN_WALL_CAP_H` hours, because Kaggle kills a session at 12 h and MEGA cannot resume (its `auto_resume` resets the optimizer). Report it as a deviation if it fires.

MEGA keeps the best-validation-F1 checkpoint (`ckpt_best`), so stopping loses nothing.

**Settings:** Accelerator **GPU T4 x2** (same type for every LI-Small seed). Internet **On**.
**Input:** the output of `kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li`.
**Run:** set `SEED`, then Save Version → **Save & Run All**.
**Output:** `results/mega_pna_li_small_seed<S>_100_epochs_kaggle_t4/`, same layout as the lab's `results/mega_pna_seed0_100_epochs/`, ready to copy into the repo.
'''

TRAIN_PARAMS = r'''
SEED = 0                       # change per run: 0, 1, 2
MAX_EPOCH = 100                # same budget as the lab HI-Small runs
TRAIN_WALL_CAP_H = 11.25       # stop cleanly before Kaggle's 12 h limit (setup takes ~5 min before this)
NUM_WORKERS = 3                # Kaggle GPU sessions have 4 vCPUs
CFG_LI = "configs/PNA/AML-Small-LI-MEGA-PNA.yaml"
CFG_NAME = "AML-Small-LI-MEGA-PNA"
LAB_SETTINGS = ("train.batch_size 4096 optim.batch_accumulation 8 train.iter_per_epoch 512 "
                "wandb.use False")
ALLOC = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
RUN = f"mega_pna_li_small_seed{SEED}_{MAX_EPOCH}_epochs_kaggle_t4"
'''

TRAIN_INPUTS = r'''
cache = Path(find_one("/kaggle/input/**/mega_processed_cache", "processed cache (CPU notebook output)"))
manifest = json.loads(Path(find_one("/kaggle/input/**/mega_processed_cache_manifest.json",
                                    "cache manifest")).read_text())
dst = DATA / "AML" / "Small-LI"
(dst / "raw").mkdir(parents=True, exist_ok=True)
if not (dst / "processed").exists():
    shutil.copytree(cache / "AML" / "Small-LI" / "processed", dst / "processed")
li = manifest["datasets"]["Small-LI"]
assert (li["transactions"], li["laundering"]) == (6924049, 3565), li
print("LI-Small cache OK:", li["transactions"], "transactions,", li["laundering"], "laundering")
GPU_NAME = VERSIONS["gpu"]
assert GPU_NAME, "No GPU: set Accelerator = GPU T4 x2"
print("GPU:", GPU_NAME)
'''

# The lab rule file is embedded verbatim, so Kaggle applies exactly the same rule.
TRAIN_RULE = (
    "# Verbatim copy of scripts/summarise_mega_validation_progress.py (the lab early-stop rule)\n"
    'SUMMARISER = Path("/tmp/summarise_mega_validation_progress.py")\n'
    "SUMMARISER.write_text("
    + repr((HERE.parent / "scripts" / "summarise_mega_validation_progress.py").read_text())
    + ")\nprint('early-stop rule ready:', SUMMARISER)\n"
)

TRAIN_RUN = r'''
import signal
out = Path(f"/tmp/mega_{RUN}")
run_dir = out / CFG_NAME / str(SEED)
save_dir = WORK / "results" / RUN
save_dir.mkdir(parents=True, exist_ok=True)
log_path = WORK / "logs" / f"{RUN}.log"
log_path.parent.mkdir(exist_ok=True)

def snapshot():
    """Copy config, per-epoch stats and the best checkpoint to /kaggle/working; apply the rule."""
    if not run_dir.exists():
        return ""
    for item in ["config.yaml", "config_imp.yaml", "logging.log", "train", "val", "test"]:
        src = run_dir / item
        if src.is_dir():
            shutil.copytree(src, save_dir / item, dirs_exist_ok=True)
        elif src.exists():
            shutil.copy(src, save_dir / item)
    ck = sorted((run_dir / "ckpt").glob("*.ckpt"), key=lambda p: int(p.stem)) \
        if (run_dir / "ckpt").exists() else []
    if ck:
        best = save_dir / "best_model_checkpoint"
        shutil.rmtree(best, ignore_errors=True)
        best.mkdir()
        shutil.copy(ck[-1], best / ck[-1].name)
    if (save_dir / "val" / "stats.json").exists():
        r = subprocess.run(["python3", str(SUMMARISER), str(save_dir),
                            str(save_dir / "validation_progress.md")], capture_output=True, text=True)
        return r.stdout + r.stderr
    return ""

cmd = (f"{PY} -u -m MegaGNN.main --cfg {CFG_LI} dataset.dir {DATA} out_dir {out} seed {SEED} "
       f"optim.max_epoch {MAX_EPOCH} {LAB_SETTINGS} num_workers {NUM_WORKERS}")
print("$", cmd, "\n  (full log:", log_path, ")")
env = dict(os.environ, PYTHONUNBUFFERED="1", **ALLOC)
t0 = time.time()
stop_reason = {"why": None}
proc = subprocess.Popen(cmd, shell=True, cwd=MEGA, env=env, text=True, bufsize=1,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)

def stop(why):
    if stop_reason["why"] is None:
        stop_reason["why"] = why
        print(time.strftime("%H:%M:%S"), "STOPPING:", why, flush=True)
        os.killpg(proc.pid, signal.SIGINT)          # like Ctrl-C in tmux on the lab PC
        def hard_kill():
            time.sleep(120)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
        threading.Thread(target=hard_kill, daemon=True).start()

def watch():
    seen = None
    while proc.poll() is None:
        time.sleep(60)
        if time.time() - t0 > TRAIN_WALL_CAP_H * 3600:
            snapshot()
            stop(f"wall-clock cap {TRAIN_WALL_CAP_H} h (Kaggle 12 h limit)")
            return
        vs = run_dir / "val" / "stats.json"
        if vs.exists() and vs.stat().st_mtime != seen:
            seen = vs.stat().st_mtime
            summary = snapshot()
            if "EARLY_STOP: yes" in summary:
                stop("early-stop rule: " + summary.split("EARLY_STOP: yes")[1].strip().splitlines()[0])

threading.Thread(target=watch, daemon=True).start()
with open(log_path, "w") as log:
    for line in proc.stdout:
        line = line.rstrip("\n")
        stamp = time.strftime("%H:%M:%S ")
        log.write(stamp + line + "\n")
        log.flush()
        if SHOW.search(line):
            print(stamp + line[:220], flush=True)
proc.wait()
train_hours = (time.time() - t0) / 3600
summary = snapshot()
print(f"training process ended (code {proc.returncode}) after {train_hours:.2f} h; "
      f"stopped by: {stop_reason['why'] or 'reached max_epoch'}")
print(summary)
'''

TRAIN_REPORT = r'''
def rows(split):
    p = save_dir / split / "stats.json"
    if not p.exists():
        return {}
    return {r["epoch"]: r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())}

val, test, train = rows("val"), rows("test"), rows("train")
best_ep = max(val, key=lambda e: (val[e]["f1"], -e)) if val else None   # MEGA keeps best val F1
keep = ["f1", "pr-auc", "auc", "precision", "recall", "loss"]
result = {
    "run": RUN, "dataset": "AMLworld LI-Small", "model": "MEGA-PNA", "seed": SEED,
    "gpu": GPU_NAME, "versions": VERSIONS, "max_epoch": MAX_EPOCH,
    "epochs_trained": (max(train) + 1) if train else 0,
    "stopped_by": stop_reason["why"] or "reached max_epoch",
    "train_hours": round(train_hours, 2),
    "best_val_f1_epoch": best_ep,
    "val_at_best": {k: val[best_ep].get(k) for k in keep} if best_ep is not None else None,
    "test_at_best": {k: test.get(best_ep, {}).get(k) for k in keep} if best_ep is not None else None,
    "deviations": ["batch 4096 x accumulation 8 (paper 8192 x 4)",
                   "512 iterations/epoch (paper LI config: full pass)",
                   f"{MAX_EPOCH}-epoch budget + lab early-stop rule (paper 400 epochs)",
                   f"Kaggle wall-clock cap {TRAIN_WALL_CAP_H} h",
                   "GPU Tesla T4, FP32 (lab HI runs: RTX 4000 Ada, TF32)"],
}
(save_dir / "run_summary.json").write_text(json.dumps(result, indent=1))
print(json.dumps({k: result[k] for k in ["run", "epochs_trained", "stopped_by", "train_hours",
                                         "best_val_f1_epoch", "val_at_best", "test_at_best"]}, indent=1))
'''

# --------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------
# Notebook 4: GPU, export MEGA-PNA edge scores for the identifier sweep (E3)
# --------------------------------------------------------------------------------------

EXPORT_INTRO = r'''
# TR@CE: export MEGA-PNA scores for the identifier sweep (E3), HI-Small seeds 0, 1, 2 (GPU)

Loads each HI-Small best checkpoint (seed 0 epoch 39, seed 1 epoch 27, seed 2 epoch 35, trained on the lab PC) and scores every validation and test transfer with the **unmodified MEGA code**. **No training.** The export script (`identifier_sweep/export_mega_pna_edge_scores_from_checkpoint.py`) matches each score to its row of `HI-Small_Trans.csv` and stops if any key disagrees. As a self-check, it compares F1 and PR-AUC recomputed from the exported scores with the lab run's own `stats.json` (expected within 0.01; the 27 Nov recheck matched to 0.0001).

**Settings:** Accelerator **GPU T4 x2**. Internet **On**.
**Inputs:** (1) the public dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`; (2) the output of `kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li`; (3) a private dataset made from `kaggle/upload/trace_mega_pna_hi_small_runs_for_score_export.zip` (the three run folders from the team repo's `results/` plus the export script).
**Run:** Save Version → **Save & Run All** (environment ~10 min, export a few minutes per seed).
**Output:** `mega_pna_edge_scores/` with one `.csv.gz` and one `_manifest.json` per seed, logs, and `score_export_report.json`. Download the folder and run `identifier_sweep/run_identifier_sweep.py` on any CPU.
'''

EXPORT_PARAMS = r'''
# Best-validation checkpoint per seed (team repo results/mega_pna_seed<S>_100_epochs/best_model_checkpoint)
RUNS = {0: {"epoch": 39, "sha256": "aca1261812c58000d4a03fdc73bf9023b3303b71bbd8e3f855c68b62a84dde31"},
        1: {"epoch": 27, "sha256": "6d0265e2c9323bf866099852fdfdd3afa9e774faebe462829ca0b37bddd18e39"},
        2: {"epoch": 35, "sha256": "8a19ee68d187c5f4d74e206f32d7cd6fb5e06551cc3333ba4c843e926cdc29dc"}}
NUM_WORKERS = 3        # Kaggle GPU sessions have 4 vCPUs
SAMPLING_DRAWS = 1     # evaluation passes per seed (neighbour sampling is random); M = their mean
OUT = WORK / "mega_pna_edge_scores"
'''

EXPORT_INPUTS = r'''
cache = Path(find_one("/kaggle/input/**/mega_processed_cache", "processed cache (CPU notebook output)"))
dst = DATA / "AML" / "Small-HI"
(dst / "raw").mkdir(parents=True, exist_ok=True)
if not (dst / "processed").exists():
    shutil.copytree(cache / "AML" / "Small-HI" / "processed", dst / "processed")
CSV = find_one("/kaggle/input/**/HI-Small_Trans.csv", "HI-Small_Trans.csv (IBM AML dataset)")
SCRIPT = find_one("/kaggle/input/**/export_mega_pna_edge_scores_from_checkpoint.py", "export script (private dataset)")
for s, r in RUNS.items():
    r["dir"] = Path(find_one(f"/kaggle/input/**/mega_pna_seed{s}_100_epochs/config.yaml",
                             f"run folder mega_pna_seed{s}_100_epochs (private dataset)")).parent
    ckpt = r["dir"] / "best_model_checkpoint" / f"{r['epoch']}.ckpt"
    assert ckpt.exists(), f"missing {ckpt}"
    assert sha256(ckpt) == r["sha256"], f"{ckpt} is not the lab PC's seed {s} best checkpoint"
    print(f"seed {s}: {ckpt} OK")
print("CSV:", CSV)
assert VERSIONS["gpu"], "No GPU: set Accelerator = GPU T4 x2 in the notebook settings"
print(sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", quiet=True))
'''

EXPORT_RUN = r'''
OUT.mkdir(parents=True, exist_ok=True)
for s, r in RUNS.items():
    log_path = WORK / f"export_mega_pna_edge_scores_hi_small_seed{s}.log"
    cmd = (f"{PY} -u {SCRIPT} --run-dir {r['dir']} --mega-repo {MEGA} --data-dir {DATA} "
           f"--transactions-csv {CSV} --out-dir {OUT} --num-workers {NUM_WORKERS} "
           f"--sampling-draws {SAMPLING_DRAWS} --device cuda:0")
    print(f"$ {cmd}")
    t0 = time.time()
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, shell=True, cwd=MEGA, text=True, env=dict(os.environ, PYTHONUNBUFFERED="1"),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
        for line in p.stdout:
            log.write(line)
            if not line.startswith(("Warning", "  warnings.warn")):
                print(line.rstrip()[:240])
        p.wait()
    if p.returncode:
        raise RuntimeError(f"seed {s} export failed, see {log_path}")
    print(f"seed {s} done in {time.time() - t0:.0f}s\n")
'''

EXPORT_REPORT = r'''
report = {"versions": VERSIONS, "seeds": {}}
print(f"{'seed':>4} {'epoch':>5} {'split':>5} {'scored':>9} {'of':>9}  {'F1 export':>9} {'F1 lab':>7} "
      f"{'PR-AUC export':>13} {'PR-AUC lab':>10}  within 0.01")
for s, r in RUNS.items():
    m = json.loads(next(OUT.glob(f"*seed{s}_epoch{r['epoch']}_edge_scores_manifest.json")).read_text())
    report["seeds"][s] = m
    for split in ("val", "test"):
        c, chk = m["coverage"][split], m["self_check_against_training_run"][split]
        lab = chk["training_run"] or {}
        print(f"{s:>4} {r['epoch']:>5} {split:>5} {c['scored']:>9,} {c['transfers']:>9,}  "
              f"{chk['export']['f1']:>9.4f} {lab.get('f1', float('nan')):>7.4f} "
              f"{chk['export']['pr-auc']:>13.4f} {lab.get('pr-auc', float('nan')):>10.4f}  {chk['within_0.01']}")
report["all_within_0.01"] = all(m["self_check_against_training_run"][sp]["within_0.01"]
                                for m in report["seeds"].values() for sp in ("val", "test"))
(WORK / "score_export_report.json").write_text(json.dumps(report, indent=1))
print("\nall within 0.01 of the lab runs:", report["all_within_0.01"])
print(sh(f"ls -la {OUT}", quiet=True))
print("Download mega_pna_edge_scores/ and run identifier_sweep/run_identifier_sweep.py on any CPU.")
'''

# --------------------------------------------------------------------------------------
# Notebook 5: GPU, the same export for LI-Small (seeds trained on Kaggle T4)
# --------------------------------------------------------------------------------------

LI_EXPORT_INTRO = r'''
# TR@CE: export MEGA-PNA scores for the identifier sweep (E3), LI-Small (GPU)

Same as the HI-Small export notebook, for **LI-Small**: loads each LI-Small best checkpoint (trained on Kaggle T4 with the lab protocol: seed 0 epoch 67, seed 1 epoch 43) and scores every validation and test transfer with the **unmodified MEGA code**. **No training.** Each score is matched to its row of `LI-Small_Trans.csv`; the run stops if any key disagrees. Self-check: F1 and PR-AUC recomputed from the exported scores must be within 0.01 of the training run's own `stats.json`.

**Settings:** Accelerator **GPU T4 x2**. Internet **On**.
**Inputs:** (1) the public dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`; (2) the output of `kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li`; (3) a private dataset made from `kaggle/upload/trace_mega_pna_li_small_runs_for_score_export.zip` (the LI-Small run folders from the team repo's `kaggle/results/` plus the export script). Do **not** also add the HI-Small runs dataset.
**Run:** Save Version → **Save & Run All**.
**Output:** `mega_pna_edge_scores/` with one `.csv.gz` and one `_manifest.json` per seed, logs, and `score_export_report.json`.
'''

LI_EXPORT_PARAMS = r'''
# Best-validation checkpoint per seed (team repo kaggle/results/mega_pna_li_small_seed<S>_100_epochs_kaggle_t4)
RUNS = {0: {"epoch": 67, "sha256": "97b02e6b46d706ff1fe5c6897eefd61605edaaeba4819367757b690204758d2d"},
        1: {"epoch": 43, "sha256": "8bc823ae7dcf4a2047a5e5a5ec59205e1418e4646e2a887990403f015ad236c6"}}
NUM_WORKERS = 3        # Kaggle GPU sessions have 4 vCPUs
SAMPLING_DRAWS = 1     # evaluation passes per seed (neighbour sampling is random); M = their mean
OUT = WORK / "mega_pna_edge_scores"
'''

LI_EXPORT_INPUTS = (EXPORT_INPUTS.replace('"Small-HI"', '"Small-LI"').replace("HI-Small_Trans.csv", "LI-Small_Trans.csv")
                    .replace("mega_pna_seed{s}_100_epochs", "mega_pna_li_small_seed{s}_100_epochs_kaggle_t4")
                    .replace("is not the lab PC's seed {s} best checkpoint", "is not the Kaggle LI-Small seed {s} best checkpoint"))
LI_EXPORT_RUN = EXPORT_RUN.replace("_hi_small_seed", "_li_small_seed")
LI_EXPORT_REPORT = (EXPORT_REPORT.replace("of the lab runs", "of the training runs")
                    .replace("'F1 lab'", "'F1 run'").replace("'PR-AUC lab'", "'PR-AUC run'"))
assert LI_EXPORT_INPUTS.count("Small-LI") == 2 and "Small-HI" not in LI_EXPORT_INPUTS + LI_EXPORT_RUN


def notebook(cells, accelerator):
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        parts = src.split("\n")
        source = [l + "\n" for l in parts[:-1]] + [parts[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        out.append(cell)
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": accelerator, "isInternetEnabled": True}}}

NOTEBOOKS = {
    "kaggle_cpu_build_mega_processed_cache_small_hi_and_small_li.ipynb": notebook([
        ("markdown", CPU_INTRO), ("code", HELPERS), ("code", CPU_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Raw CSVs"), ("code", CPU_RAW),
        ("markdown", "## 3. Build the processed cache (slow, CPU only)"), ("code", CPU_BUILD),
        ("markdown", "## 4. Save the cache as notebook output"), ("code", CPU_SAVE),
    ], accelerator="none"),
    "kaggle_gpu_mega_pna_seed0_recheck_and_li_small_speed_test.ipynb": notebook([
        ("markdown", GPU_INTRO), ("code", HELPERS), ("code", GPU_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Inputs: cache, checkpoint, GPU"), ("code", GPU_INPUTS),
        ("markdown", "## 3. Part A: recheck seed 0 on Kaggle's GPU"), ("code", GPU_RECHECK),
        ("markdown", "## 4. Part B: LI-Small speed test"), ("code", GPU_SPEED),
        ("markdown", "## 5. Report"), ("code", GPU_REPORT),
    ], accelerator="gpu"),
    "kaggle_gpu_mega_pna_li_small_training_one_seed.ipynb": notebook([
        ("markdown", TRAIN_INTRO), ("code", HELPERS), ("code", TRAIN_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Input: LI-Small processed cache"), ("code", TRAIN_INPUTS),
        ("markdown", "## 3. Early-stop rule (same as the lab)"), ("code", TRAIN_RULE),
        ("markdown", "## 4. Train (early stop + wall-clock cap)"), ("code", TRAIN_RUN),
        ("markdown", "## 5. Result summary"), ("code", TRAIN_REPORT),
    ], accelerator="gpu"),
    "kaggle_gpu_mega_pna_hi_small_edge_score_export_for_identifier_sweep_3_seeds.ipynb": notebook([
        ("markdown", EXPORT_INTRO), ("code", HELPERS), ("code", EXPORT_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Inputs: cache, CSV, checkpoints, export script, GPU"), ("code", EXPORT_INPUTS),
        ("markdown", "## 3. Export M for every validation and test transfer, per seed"), ("code", EXPORT_RUN),
        ("markdown", "## 4. Self-check against the lab runs"), ("code", EXPORT_REPORT),
    ], accelerator="gpu"),
    "kaggle_gpu_mega_pna_li_small_edge_score_export_for_identifier_sweep.ipynb": notebook([
        ("markdown", LI_EXPORT_INTRO), ("code", HELPERS), ("code", LI_EXPORT_PARAMS),
        ("markdown", "## 1. Environment (same versions as the lab PC)"), ("code", ENV_SETUP),
        ("markdown", "## 2. Inputs: cache, CSV, checkpoints, export script, GPU"), ("code", LI_EXPORT_INPUTS),
        ("markdown", "## 3. Export M for every validation and test transfer, per seed"), ("code", LI_EXPORT_RUN),
        ("markdown", "## 4. Self-check against the training runs"), ("code", LI_EXPORT_REPORT),
    ], accelerator="gpu"),
}

if __name__ == "__main__":
    for name, nb in NOTEBOOKS.items():
        (HERE / name).write_text(json.dumps(nb, indent=1) + "\n")
        print("wrote", HERE / name)
