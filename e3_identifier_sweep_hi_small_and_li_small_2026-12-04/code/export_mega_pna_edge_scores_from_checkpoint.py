"""Export MEGA-PNA's laundering score M for every validation and test transfer (E3 input).

Runs MEGA's own, unmodified code from a trained run: the same processed cache, split,
normalisation, neighbour sampler and model as training. Nothing is trained. The only thing this
script adds is bookkeeping: which row of HI-Small_Trans.csv each score belongs to.

Output (one file per run, never commit it: it is data)
  <out-dir>/mega_pna_<dataset>_seed<S>_epoch<E>_edge_scores_val_test.csv.gz
      tx_id               0-based data row of the original transactions CSV
      timestamp, from_bank, from_account, to_bank, to_account, amount_received,
      receiving_currency, amount_paid, payment_currency, payment_format, is_laundering
                          copied from that CSV row
      split               val or test (MEGA's own day-based split)
      M                   MEGA's laundering probability, mean over the sampling draws;
                          empty when the transfer was never scored (see below)
      draws_scored        how many draws scored it
  <out-dir>/mega_pna_<dataset>_seed<S>_epoch<E>_edge_scores_manifest.json
      checkpoint hash, coverage, the self-check below, versions, runtime

How scores are matched to CSV rows (checked, never assumed)
  MEGA scores a transfer by its position in the processed cache, which is sorted by time and does
  not keep the CSV row number. The script rebuilds MEGA's own keys from the original CSV (account
  ids in order of first appearance, seconds since the first transaction, label), sorts both sides
  on (time, payer id, payee id, label) and pairs them; it stops if any key differs anywhere.
  Exact duplicates (same minute, same two accounts, same label) are interchangeable for E3.
  Needs only the processed cache and the original CSV (not formatted_transactions.csv), so it
  also runs on Kaggle from the cache notebook's output.

Coverage
  MEGA's evaluation scores a transfer only if neighbour sampling keeps it in its own batch, the
  same rule its F1 uses. Unscored transfers are written with an empty M and counted.

Self-check
  F1 at 0.5, PR-AUC and ROC AUC recomputed from the exported scores are compared with the run's
  val/test stats.json at the checkpoint epoch. Sampling is random, so they agree within noise
  (Kaggle recheck, 27 Nov: within 0.01), not exactly.

Run on the lab PC (conda env megagnn, inside tmux), once per seed:
  python identifier_sweep/export_mega_pna_edge_scores_from_checkpoint.py \\
      --run-dir ~/trace-fyp/results/mega_pna_seed0_100_epochs \\
      --mega-repo ~/MEGA-GNN-TMLR --data-dir ~/data \\
      --out-dir ~/data/AML/Small-HI/mega_pna_edge_scores_for_identifier_sweep
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAW_COLUMNS = ["timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
               "receiving_currency", "amount_paid", "payment_currency", "payment_format", "is_laundering"]
CSV_NAMES = {"Small-HI": "HI-Small_Trans.csv", "Small-LI": "LI-Small_Trans.csv",
             "Medium-HI": "HI-Medium_Trans.csv", "Medium-LI": "LI-Medium_Trans.csv"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path,
                    help="team-repo run folder holding config.yaml and best_model_checkpoint/<epoch>.ckpt")
    ap.add_argument("--mega-repo", default=Path.home() / "MEGA-GNN-TMLR", type=Path)
    ap.add_argument("--data-dir", default=Path.home() / "data", type=Path,
                    help="MEGA's dataset.dir (the dataset is under <data-dir>/AML/<name>)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--transactions-csv", type=Path,
                    help="original transactions CSV (default: <data-dir>/AML/<name>/raw/<name>_Trans.csv)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--sampling-draws", type=int, default=1,
                    help="evaluation passes with different neighbour samples; M is their mean")
    ap.add_argument("--sampling-seed", type=int, default=0)
    return ap.parse_args()


def load_mega(args: argparse.Namespace):
    """Build MEGA's config, data loaders and model exactly as the training run did."""
    sys.path.insert(0, str(args.mega_repo.expanduser().resolve()))
    import MegaGNN  # noqa: F401  registers MEGA's custom modules and config keys
    from MegaGNN.graphgym.config import cfg, set_cfg
    from MegaGNN.graphgym.loader import create_loader
    from MegaGNN.graphgym.model_builder import create_model
    from torch_geometric import seed_everything

    torch.backends.cuda.matmul.allow_tf32 = True  # as MegaGNN/main.py
    torch.backends.cudnn.allow_tf32 = True

    set_cfg(cfg)
    # A saved run config also holds keys MEGA adds while training (run_dir, ...), which a fresh
    # config does not have; MegaGNN/inference.py sets run_dir before merging for the same reason.
    import yaml
    saved = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    for key, value in saved.items():
        if key not in cfg and not isinstance(value, dict):
            cfg[key] = value
    if hasattr(cfg, "set_new_allowed"):
        cfg.set_new_allowed(True)
    cfg.merge_from_file(str(args.run_dir / "config.yaml"))
    cfg.dataset.task_entity = tuple(cfg.dataset.task_entity)
    cfg.dataset.dir = str(args.data_dir.expanduser().resolve())
    cfg.num_workers = args.num_workers
    cfg.device = args.device
    cfg.wandb.use = False
    torch.set_num_threads(cfg.num_threads)

    seed_everything(args.sampling_seed)
    loaders, dataset = create_loader(returnDataset=True)
    model = create_model(dataset=dataset)

    ckpts = sorted((args.run_dir / "best_model_checkpoint").glob("*.ckpt"))
    if len(ckpts) != 1:
        raise SystemExit(f"expected exactly one checkpoint in {args.run_dir / 'best_model_checkpoint'}, found {ckpts}")
    state = torch.load(ckpts[0], map_location=torch.device(cfg.device))
    model.load_state_dict(state["model_state"])
    model.eval()
    return cfg, loaders, dataset, model, ckpts[0], seed_everything


@torch.no_grad()
def score_split(cfg, loader, dataset, model, split: str, draws: int, base_seed: int, seed_everything):
    """Mean M per transfer of one split, indexed by position in the processed cache."""
    from MegaGNN.graphgym.loss import compute_loss
    from torch_geometric.utils import mask_to_index

    task = cfg.dataset.task_entity
    split_inds = mask_to_index(dataset[split][task].split_mask)  # same tensor MEGA's head holds
    y_all = dataset[split][task].y
    split_np = split_inds.numpy()
    m_sum = np.zeros(len(split_np))
    m_cnt = np.zeros(len(split_np), dtype=np.int32)
    for d in range(draws):
        seed_everything(base_seed + d)
        t0 = time.time()
        for batch in loader:
            batch.split = split
            e_id = batch[task].e_id
            # MegaGNN/head/hetero_edge.py scores exactly these edges, in this order
            keep = torch.isin(e_id, split_inds[batch[task].input_id])
            scored = e_id[keep]
            batch.to(torch.device(cfg.device))
            pred, true = model(batch)
            _, score = compute_loss(pred, true)
            score = score.detach().float().cpu()
            score = score[:, 1].exp() if score.ndim > 1 and score.shape[1] == 2 else score.reshape(-1)
            true = true.detach().cpu().reshape(-1)
            if score.numel() != scored.numel():
                raise SystemExit(f"{split}: {score.numel()} scores for {scored.numel()} edges; head rule changed?")
            if not torch.equal(true.long(), y_all[scored].long()):
                raise SystemExit(f"{split}: labels returned by the model do not match the cache at the scored edges")
            j = np.searchsorted(split_np, scored.numpy())
            if not np.array_equal(split_np[j], scored.numpy()):
                raise SystemExit(f"{split}: a scored edge is not a {split} edge")
            np.add.at(m_sum, j, score.double().numpy())
            np.add.at(m_cnt, j, 1)
        log(f"{split}: draw {d + 1}/{draws} done in {time.time() - t0:.0f} s, "
            f"{(m_cnt > 0).mean():.4%} of {len(split_np):,} transfers scored so far")
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(m_cnt > 0, m_sum / np.maximum(m_cnt, 1), np.nan)
    return split_np, m, m_cnt


def mega_keys_from_csv(raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild, from the original CSV alone, the keys MEGA stores for each transfer
    (MegaGNN/datasets/aml_dataset.py: format_dataset, then AMLDataset.process):
      account id = order of first appearance of the bank + account string, row by row, payer before
                   payee (format_dataset's get_dict_val);
      time       = seconds since the earliest transaction (process subtracts the minimum);
      label      = Is Laundering."""
    t = pd.to_datetime(raw["timestamp"], format="%Y/%m/%d %H:%M")
    ts = (t - t.min()).dt.total_seconds().to_numpy().astype(np.int64)
    both = np.empty(2 * len(raw), dtype=object)
    both[0::2] = (raw["from_bank"] + raw["from_account"]).to_numpy()
    both[1::2] = (raw["to_bank"] + raw["to_account"]).to_numpy()
    codes, _ = pd.factorize(both, sort=False)
    return ts, codes[0::2].astype(np.int64), codes[1::2].astype(np.int64), raw["is_laundering"].to_numpy(np.int64)


def match_rows(cache_keys, csv_keys) -> np.ndarray:
    """row[k] = CSV row of cache position k. Both sides are sorted on (time, from, to, label) and
    paired; any difference in any key stops the export. Exact duplicates are interchangeable."""
    (ts, src, dst, y), (cts, csrc, cdst, cy) = cache_keys, csv_keys
    if len(ts) != len(cts):
        raise SystemExit(f"the cache has {len(ts):,} transfers, the CSV {len(cts):,}")
    o_cache = np.lexsort((y, dst, src, ts))
    o_csv = np.lexsort((cy, cdst, csrc, cts))
    for a, b, what in ((ts, cts, "time"), (src, csrc, "payer id"), (dst, cdst, "payee id"), (y, cy, "label")):
        if not np.array_equal(a[o_cache], b[o_csv]):
            raise SystemExit(f"the cache and the CSV disagree on {what}: wrong CSV, or MEGA's processing changed")
    row = np.empty(len(ts), dtype=np.int64)
    row[o_cache] = o_csv
    return row


def position_to_csv_row(cfg, dataset, raw: pd.DataFrame):
    """For every edge position in the processed cache, the 0-based data row of the original CSV."""
    task = cfg.dataset.task_entity
    full = dataset["test"][task]  # the test graph holds every transfer, in cache order
    ei = full.edge_index.numpy()
    ts = np.rint(full.timestamps.double().numpy()).astype(np.int64)
    y = full.y.numpy().astype(np.int64)
    row = match_rows((ts, ei[0].astype(np.int64), ei[1].astype(np.int64), y), mega_keys_from_csv(raw))

    # val graph = first part of the test graph (train + val transfers, same order)
    v = dataset["val"][task].edge_index.numpy()
    if not np.array_equal(v, ei[:, : v.shape[1]]):
        raise SystemExit("val graph is not a prefix of the test graph; MEGA's split layout changed")
    return row, ei, y


def main() -> None:
    args = parse_args()
    args.run_dir = args.run_dir.expanduser().resolve()
    t_start = time.time()
    cfg, loaders, dataset, model, ckpt, seed_everything = load_mega(args)
    name = cfg.dataset.name
    raw_dir = Path(cfg.dataset.dir) / cfg.dataset.format / name / "raw"
    epoch = int(ckpt.stem)
    log(f"run {args.run_dir.name}: dataset {name}, seed {cfg.seed}, checkpoint epoch {epoch}, device {cfg.device}")

    raw_path = args.transactions_csv or raw_dir / CSV_NAMES[name]
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False, header=0, names=RAW_COLUMNS)
    row, ei, y = position_to_csv_row(cfg, dataset, raw)
    log(f"all {len(row):,} cache positions matched to rows of {Path(raw_path).name} "
        "(time, payer, payee and label agree on every transfer)")

    out_parts, coverage, metrics = [], {}, {}
    for k, split in ((1, "val"), (2, "test")):
        pos, m, cnt = score_split(cfg, loaders[k], dataset, model, split, args.sampling_draws,
                                  args.sampling_seed, seed_everything)
        part = raw.iloc[row[pos]].copy()
        part.insert(0, "tx_id", row[pos])
        part["split"] = split
        part["M"] = m
        part["draws_scored"] = cnt
        out_parts.append(part)
        coverage[split] = {"transfers": int(len(pos)), "scored": int((cnt > 0).sum()),
                           "laundering": int(y[pos].sum()), "laundering_scored": int(y[pos][cnt > 0].sum())}

        from sklearn.metrics import auc, f1_score, precision_recall_curve, roc_auc_score
        ok = cnt > 0
        yt, ms = y[pos][ok], m[ok]
        prec, rec, _ = precision_recall_curve(yt, ms)
        mine = {"f1": float(f1_score(yt, ms > 0.5)), "pr-auc": float(auc(rec, prec)), "auc": float(roc_auc_score(yt, ms))}
        lab = None
        stats = args.run_dir / split / "stats.json"
        if stats.exists():
            rows = [json.loads(line) for line in stats.read_text().splitlines() if line.strip()]
            at = [r for r in rows if r.get("epoch") == epoch]
            lab = {key: at[-1][key] for key in ("f1", "pr-auc", "auc")} if at else None
        diff = {key: round(mine[key] - lab[key], 4) for key in mine} if lab else None
        metrics[split] = {"export": {k2: round(v, 4) for k2, v in mine.items()}, "training_run": lab, "difference": diff,
                          "within_0.01": bool(diff and all(abs(v) <= 0.01 for v in diff.values()))}
        log(f"{split}: export F1 {mine['f1']:.4f} PR-AUC {mine['pr-auc']:.4f} | training run {lab} | "
            f"{'OK' if metrics[split]['within_0.01'] else 'CHECK: differs by more than 0.01 or no stats.json'}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"mega_pna_{name.split('-')[1].lower()}_{name.split('-')[0].lower()}_seed{cfg.seed}_epoch{epoch}_edge_scores"
    out_csv = args.out_dir / f"{stem}_val_test.csv.gz"
    pd.concat(out_parts).to_csv(out_csv, index=False, float_format="%.6g")
    log(f"wrote {out_csv}")

    try:
        mega_commit = subprocess.run(["git", "-C", str(args.mega_repo.expanduser()), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()
    except OSError:
        mega_commit = None
    import torch_geometric
    manifest = {
        "what": "MEGA-PNA edge scores for the identifier sweep (E3); M = mean laundering probability over draws",
        "run_dir": str(args.run_dir), "checkpoint": str(ckpt), "checkpoint_epoch": epoch,
        "checkpoint_sha256": sha256(ckpt), "training_seed": int(cfg.seed), "dataset": name,
        "transactions_csv": str(raw_path), "transactions_csv_sha256": sha256(raw_path),
        "output": str(out_csv), "output_sha256": sha256(out_csv),
        "sampling_draws": args.sampling_draws, "sampling_seed": args.sampling_seed,
        "device": cfg.device, "num_workers": args.num_workers, "batch_size": int(cfg.train.batch_size),
        "coverage": coverage, "self_check_against_training_run": metrics,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "torch_geometric": torch_geometric.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "mega_commit": mega_commit},
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (args.out_dir / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"done in {time.time() - t_start:.0f} s; manifest {stem}_manifest.json")


if __name__ == "__main__":
    main()
