"""TR@CE identifier sweep (E3): building blocks.

Follows identifier_sweep_E3_explained_v3.pdf (4 Dec 2026). Lines compared at every overlap level:

  B2 linkage alone   identifiers only: union-find groups over shared values are its rings
  GNN alone          transfers only: account M >= theta_M, Leiden on the transfers between them
  Full TR@CE         s = sigmoid(wM*M + wL*L + wN*log(1+N) + b) >= theta_s, Leiden on transfers
  Full TR@CE w/o N   ablation: s = sigmoid(wM*M + wL*L + b)

Definitions (v3 sections 3 and 8)
  owner         registration number (regno): a bank knows which accounts are one customer's
  shared value  a phone, device or email value held by accounts of 2+ different owners; a value
                held by one owner only is never a link, and regno itself is never a link key
  link          two accounts of DIFFERENT owners holding the same shared value (L uses these)
  B2 ring       union-find group over shared values, restricted to accounts active in the window
  M(v)          highest M among v's scored transfers in the window (register C4); 0 if none
  L(v)          highest M(u) over accounts u linked to v; 0 if none
  N(v)          number of other owners sharing one of v's phone, device or email values
  true ring     a laundering attempt (or merged group) from *_Patterns.txt. It belongs to the
                window holding its median pattern-transaction time; its members are the accounts
                of its pattern transactions inside that window; fewer than 2 members: dropped
  found         one predicted ring holds >= 50% of the true ring's members AND >= 50% of that
                predicted ring's members belong to the same true ring (two-sided rule, D9)
  ring precision  share of predicted rings that match a true ring under the same rule
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LINK_TYPES = ("phone", "device", "email")
TIME_FORMAT = "%Y/%m/%d %H:%M"


def account_key(bank, account) -> str:
    """One id per account for transfers, patterns and overlay: '<bank as int>_<ACCOUNT>'."""
    return f"{int(bank)}_{str(account).strip().upper()}"


def account_keys(banks: pd.Series, accounts: pd.Series) -> pd.Series:
    return banks.astype(str).str.strip().astype(int).astype(str) + "_" + accounts.astype(str).str.strip().str.upper()


# ------------------------------------------------------------------------- inputs

def load_edge_scores(path: str | Path) -> pd.DataFrame:
    """Read one MEGA score export (export_mega_pna_edge_scores_from_checkpoint.py)."""
    raw = pd.read_csv(path, dtype={"from_bank": str, "from_account": str, "to_bank": str, "to_account": str,
                                   "timestamp": str, "split": str})
    need = {"tx_id", "timestamp", "from_bank", "from_account", "to_bank", "to_account", "is_laundering", "split", "M"}
    if need - set(raw.columns):
        raise SystemExit(f"{path}: missing columns {sorted(need - set(raw.columns))}")
    return pd.DataFrame({
        "tx_id": raw["tx_id"].to_numpy(),
        "time": pd.to_datetime(raw["timestamp"], format=TIME_FORMAT),
        "src": account_keys(raw["from_bank"], raw["from_account"]).to_numpy(),
        "dst": account_keys(raw["to_bank"], raw["to_account"]).to_numpy(),
        "y": raw["is_laundering"].astype(int).to_numpy(),
        "split": raw["split"].to_numpy(),
        "M": raw["M"].astype(float).to_numpy(),
    })


def parse_patterns(path: str | Path) -> list[dict]:
    """AMLworld *_Patterns.txt -> one dict per laundering attempt, in file order (= attempt_id)."""
    attempts, cur = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("BEGIN"):
                m = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", line)
                cur = {"pattern": m.group(1) if m else "UNKNOWN", "time": [], "src": [], "dst": []}
            elif line.startswith("END"):
                cur["attempt_id"] = len(attempts)
                cur["time"] = pd.to_datetime(pd.Series(cur["time"]), format=TIME_FORMAT).to_numpy()
                cur["src"], cur["dst"] = np.array(cur["src"]), np.array(cur["dst"])
                attempts.append(cur)
                cur = None
            elif cur is not None:
                p = line.split(",")
                cur["time"].append(p[0])
                cur["src"].append(account_key(p[1], p[2]))
                cur["dst"].append(account_key(p[3], p[4]))
    return attempts


def attach_groups(attempts: list[dict], rings_csv: str | Path) -> list[dict]:
    """Read the overlay's rings.csv, check it lists the same accounts per attempt, and return the
    merged groups as ring units of the same shape as attempts (their pattern transactions pooled)."""
    rc = pd.read_csv(rings_csv, dtype={"bank_id": str, "account": str})
    rc["key"] = account_keys(rc["bank_id"], rc["account"])
    by_attempt = rc.groupby("attempt_id")["key"].apply(set)
    if len(by_attempt) != len(attempts):
        raise SystemExit(f"rings.csv has {len(by_attempt)} attempts, the patterns file {len(attempts)}")
    for a in attempts:
        if set(a["src"]) | set(a["dst"]) != by_attempt[a["attempt_id"]]:
            raise SystemExit(f"attempt {a['attempt_id']}: rings.csv accounts differ from the patterns file")
    group_of = rc.groupby("attempt_id")["group_id"].first()
    groups = {}
    for a in attempts:
        g = groups.setdefault(int(group_of[a["attempt_id"]]), {"group_id": int(group_of[a["attempt_id"]]),
                                                              "pattern": "GROUP", "parts": []})
        g["parts"].append(a)
    out = []
    for g in groups.values():
        out.append({"group_id": g["group_id"], "pattern": g["pattern"], "n_attempts": len(g["parts"]),
                    "time": np.concatenate([p["time"] for p in g["parts"]]),
                    "src": np.concatenate([p["src"] for p in g["parts"]]),
                    "dst": np.concatenate([p["dst"] for p in g["parts"]])})
    return sorted(out, key=lambda g: g["group_id"])


def load_overlay_report(path: str | Path) -> pd.DataFrame:
    rep = pd.read_csv(path)
    rep["level"] = (rep["level"] * 100).round().astype(int)
    return rep


# ------------------------------------------------------------------------- windows

@dataclass(frozen=True)
class Window:
    """A slice of one split: transfers of `split` with start <= time < end."""
    name: str
    split: str
    start: pd.Timestamp
    end: pd.Timestamp | None  # None: until the end of the data


def split_windows(tx: pd.DataFrame, test_cut: str | None = "2022-09-11") -> dict[str, Window]:
    val_start, test_start = tx.loc[tx["split"] == "val", "time"].min(), tx.loc[tx["split"] == "test", "time"].min()
    w = {"val": Window("val", "val", val_start, test_start), "test": Window("test", "test", test_start, None)}
    if test_cut is not None:
        w["test_before_cut"] = Window(f"test before {test_cut}", "test", test_start, pd.Timestamp(test_cut))
    return w


def in_window(times: np.ndarray, w: Window) -> np.ndarray:
    ok = times >= np.datetime64(w.start)
    if w.end is not None:
        ok &= times < np.datetime64(w.end)
    return ok


def window_transfers(tx: pd.DataFrame, w: Window) -> pd.DataFrame:
    return tx[(tx["split"] == w.split).to_numpy() & in_window(tx["time"].to_numpy(), w)]


def true_rings(units: list[dict], w: Window, wholly_inside: bool = False) -> list[set]:
    """Rings of a window: units whose median pattern time is in it; members = accounts of the
    unit's pattern transactions inside it (min 2). wholly_inside: only units with every pattern
    transaction inside the window."""
    rings = []
    for u in units:
        t = np.sort(u["time"])
        if not in_window(np.array([t[len(t) // 2]]), w)[0]:
            continue
        ok = in_window(u["time"], w)
        if wholly_inside and not ok.all():
            continue
        members = set(u["src"][ok]) | set(u["dst"][ok])
        if len(members) >= 2:
            rings.append(members)
    return rings


def account_view(t: pd.DataFrame) -> pd.DataFrame:
    """Per account active in the window: M = highest scored M (0 if none scored), y = 1 if it is
    party to a laundering transfer, scored = it has at least one scored transfer."""
    both = pd.concat([pd.DataFrame({"acct": t["src"].to_numpy(), "M": t["M"].to_numpy(), "y": t["y"].to_numpy()}),
                      pd.DataFrame({"acct": t["dst"].to_numpy(), "M": t["M"].to_numpy(), "y": t["y"].to_numpy()})])
    g = both.groupby("acct")
    m = g["M"].max()
    return pd.DataFrame({"M": m.fillna(0.0), "y": g["y"].max().astype(int), "scored": m.notna()})


# ------------------------------------------------------------------------- B2, L, N

@dataclass
class Linkage:
    shared: pd.DataFrame      # rows (key, owner, value) for shared values only
    n_other_owners: pd.Series  # N per account key (accounts with N > 0)
    groups: list[set]          # B2 union-find groups over all accounts (size >= 2)
    owner_check: dict


def build_linkage(identifier_file: str | Path) -> Linkage:
    """B2 links, union-find groups and N from one overlay file (identifiers_p<level>_s<seed>.csv.gz)."""
    import igraph as ig

    ids = pd.read_csv(identifier_file, dtype=str)
    ids["key"] = account_keys(ids["bank_id"], ids["account"])
    owner_check = {"accounts": int(len(ids)), "owners_regno": int(ids["regno"].nunique()),
                   "owners_entity_id": int(ids["entity_id"].nunique()),
                   "regno_to_entity_one_to_one": bool(ids.groupby("regno")["entity_id"].nunique().max() == 1
                                                      and ids.groupby("entity_id")["regno"].nunique().max() == 1)}
    long = pd.concat([pd.DataFrame({"key": ids["key"].to_numpy(), "owner": ids["regno"].to_numpy(),
                                    "value": ids[t].to_numpy()}) for t in LINK_TYPES], ignore_index=True)
    owners_per_value = long.groupby("value")["owner"].nunique()
    shared = long[long["value"].map(owners_per_value).to_numpy() >= 2].reset_index(drop=True)

    # N: distinct other owners over all of an account's shared values
    vo = shared[["value", "owner"]].drop_duplicates()
    pairs = shared[["key", "owner", "value"]].merge(vo.rename(columns={"owner": "other"}), on="value")
    pairs = pairs[pairs["owner"].to_numpy() != pairs["other"].to_numpy()]
    n_other = pairs.groupby("key")["other"].nunique()

    # B2 groups: every holder of a shared value joined to the value's first holder
    keys = pd.Index(shared["key"].unique())
    first = shared.groupby("value")["key"].transform("first")
    e = pd.DataFrame({"a": keys.get_indexer(shared["key"]), "b": keys.get_indexer(first)})
    e = e[e["a"] != e["b"]].drop_duplicates()
    g = ig.Graph(n=len(keys), edges=list(zip(e["a"], e["b"])))
    comps = {}
    for k, c in zip(keys, g.connected_components().membership):
        comps.setdefault(c, set()).add(k)
    groups = [c for c in comps.values() if len(c) >= 2]
    return Linkage(shared=shared, n_other_owners=n_other, groups=groups, owner_check=owner_check)


def linked_max_m(link: Linkage, m: pd.Series) -> pd.Series:
    """L(v): highest M among accounts of OTHER owners sharing a value with v (direct links only)."""
    s = link.shared.assign(M=link.shared["key"].map(m).fillna(0.0).to_numpy())
    vo = s.groupby(["value", "owner"], as_index=False)["M"].max().sort_values(["value", "M"], ascending=[True, False])
    vo["rank"] = vo.groupby("value").cumcount()
    top1 = vo[vo["rank"] == 0].set_index("value")
    top2 = vo[vo["rank"] == 1].set_index("value")["M"]
    best_owner = s["value"].map(top1["owner"]).to_numpy()
    best_m = s["value"].map(top1["M"]).to_numpy()
    second_m = s["value"].map(top2).fillna(0.0).to_numpy()
    other = np.where(best_owner != s["owner"].to_numpy(), best_m, second_m)
    return pd.Series(other, index=s["key"].to_numpy()).groupby(level=0).max()


def b2_rings(link: Linkage, active: set) -> list[set]:
    out = []
    for g in link.groups:
        r = g & active
        if len(r) >= 2:
            out.append(r)
    return out


def features(view: pd.DataFrame, link: Linkage | None) -> pd.DataFrame:
    """M, L, log(1+N) per active account of a window (L = N = 0 without identifiers)."""
    f = pd.DataFrame({"M": view["M"].to_numpy()}, index=view.index)
    if link is None:
        f["L"], f["logN"] = 0.0, 0.0
    else:
        # astype(float): with no shared values at all (e.g. bg0 at 0%) the empty Series is object-typed
        f["L"] = linked_max_m(link, view["M"]).reindex(view.index).fillna(0.0).to_numpy().astype(float)
        f["logN"] = np.log1p(link.n_other_owners.reindex(view.index).fillna(0.0).to_numpy().astype(float))
    return f


# ------------------------------------------------------------------------- fusion

def fit_logistic(X: np.ndarray, y: np.ndarray, iters: int = 100, l2: float = 1.0) -> np.ndarray:
    """Logistic regression by Newton's method; returns [w_1..w_k, b]. l2 (not on b) keeps the
    weights finite when a feature nearly separates the classes (N at high overlap)."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    reg = l2 * np.eye(len(w))
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + reg @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + reg + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def apply_logistic(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(np.hstack([X, np.ones((len(X), 1))]) @ w, -30, 30)))


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Threshold with the best F1 (flag score >= threshold), and that F1."""
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    last = np.r_[s[1:] != s[:-1], True]  # cut only between distinct scores
    tp = np.cumsum(y)[last]
    k = np.arange(1, len(y) + 1)[last]
    f1 = 2 * tp / (k + y.sum())
    i = int(np.argmax(f1))
    return float(s[last][i]), float(f1[i])


# ------------------------------------------------------------------------- ring assembly

class FlaggedTransferGraph:
    """Flagged accounts + the transfers between them, undirected, weight = number of transfers."""

    def __init__(self, t: pd.DataFrame, flagged: set):
        import igraph as ig
        src, dst = t["src"].to_numpy(), t["dst"].to_numpy()
        keep = pd.Index(list(flagged))
        ok = keep.get_indexer(src) >= 0
        ok &= keep.get_indexer(dst) >= 0
        ok &= src != dst
        a, b = src[ok], dst[ok]
        self.n_flagged = len(flagged)
        if len(a) == 0:
            self.names, self.graph = pd.Index([]), ig.Graph(n=0)
            return
        lo, hi = np.where(a < b, a, b), np.where(a < b, b, a)
        w = pd.DataFrame({"lo": lo, "hi": hi}).value_counts()
        self.names = pd.Index(sorted(set(w.index.get_level_values(0)) | set(w.index.get_level_values(1))))
        self.graph = ig.Graph(n=len(self.names), edges=list(zip(self.names.get_indexer(w.index.get_level_values(0)),
                                                              self.names.get_indexer(w.index.get_level_values(1)))))
        self.graph.es["weight"] = w.to_numpy().astype(float).tolist()

    def rings(self, algorithm: str, resolution: float, seed: int = 0) -> list[set]:
        if self.graph.vcount() == 0:
            return []
        if algorithm == "leiden":
            import leidenalg
            part = leidenalg.find_partition(self.graph, leidenalg.CPMVertexPartition, weights="weight",
                                            resolution_parameter=resolution, n_iterations=-1, seed=seed)
            membership = part.membership
        elif algorithm == "louvain":
            import random
            random.seed(seed)
            membership = self.graph.community_multilevel(weights="weight", resolution=resolution).membership
        else:
            raise ValueError(algorithm)
        comms = {}
        for n, c in zip(self.names, membership):
            comms.setdefault(c, set()).add(n)
        return [c for c in comms.values() if len(c) >= 2]


# ------------------------------------------------------------------------- scoring

def match_rings(pred: list[set], truth: list[set], rule: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """found[t]: true ring t is found; matched[p]: predicted ring p matches some true ring."""
    member_of: dict[str, list[int]] = {}
    for i, r in enumerate(truth):
        for a in r:
            member_of.setdefault(a, []).append(i)
    found = np.zeros(len(truth), dtype=bool)
    matched = np.zeros(len(pred), dtype=bool)
    for j, p in enumerate(pred):
        for i, c in Counter(i for a in p for i in member_of.get(a, ())).items():
            if c >= rule * len(p) and c >= rule * len(truth[i]):
                found[i] = matched[j] = True
    return found, matched


def ring_metrics(pred: list[set], truth: list[set], laundering: set, flagged: int | None = None) -> dict:
    found, matched = match_rings(pred, truth)
    rec = float(found.mean()) if len(found) else float("nan")
    prec = float(matched.mean()) if len(matched) else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) > 0 else 0.0
    purity = [len(p & laundering) / len(p) for p in pred]
    out = {"ring_recall": rec, "rings_found": int(found.sum()), "true_rings": len(truth),
           "ring_precision": prec, "predicted_rings_matching": int(matched.sum()), "predicted_rings": len(pred),
           "ring_f1": f1, "mean_ring_purity": float(np.mean(purity)) if purity else float("nan"),
           "_found": found}
    if flagged is not None:
        out["flagged_accounts"] = int(flagged)
    return out


def public(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, set):
            return sorted(o)
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


# ------------------------------------------------------------------------- option 1: identifier edges in ring assembly

def identifier_pairs(link: Linkage, active: set) -> pd.DataFrame:
    """Cross-owner account pairs sharing a value, both active in the window.
    Columns lo, hi (account keys, lo < hi) and w: sum over shared values of 1 / (owners holding it - 1),
    so a value shared by many owners (an office device, a big ring pool) adds little per pair."""
    owners = link.shared.groupby("value")["owner"].nunique()  # over all holders: what the bank sees
    s = link.shared[link.shared["key"].isin(active)]
    if s.empty:
        return pd.DataFrame({"lo": [], "hi": [], "w": []})
    s = s.assign(share=1.0 / np.maximum(s["value"].map(owners).to_numpy() - 1, 1))
    p = s[["value", "key", "owner", "share"]].merge(s[["value", "key", "owner"]], on="value", suffixes=("_a", "_b"))
    p = p[(p["owner_a"].to_numpy() != p["owner_b"].to_numpy()) & (p["key_a"].to_numpy() < p["key_b"].to_numpy())]
    return (p.rename(columns={"key_a": "lo", "key_b": "hi", "share": "w"})
             .groupby(["lo", "hi"], as_index=False)["w"].sum())


def expand_flagged(flagged: set, m: pd.Series, pairs: pd.DataFrame, floor: float) -> set:
    """Flagged accounts plus active accounts sharing an identifier with a flagged one whose M >= floor."""
    if pairs.empty:
        return set(flagged)
    lo_in, hi_in = pairs["lo"].isin(flagged).to_numpy(), pairs["hi"].isin(flagged).to_numpy()
    cand = set(pairs["hi"].to_numpy()[lo_in & ~hi_in]) | set(pairs["lo"].to_numpy()[hi_in & ~lo_in])
    return set(flagged) | {a for a in cand if m.get(a, 0.0) >= floor}


class FlaggedTransferAndIdentifierGraph(FlaggedTransferGraph):
    """Option 1: flagged accounts joined by transfers (weight = count) AND shared identifiers
    (weight = w_id * identifier_pairs weight). With w_id = 0 it equals FlaggedTransferGraph."""

    def __init__(self, t: pd.DataFrame, flagged: set, pairs: pd.DataFrame, w_id: float):
        import igraph as ig
        src, dst = t["src"].to_numpy(), t["dst"].to_numpy()
        keep = pd.Index(list(flagged))
        ok = (keep.get_indexer(src) >= 0) & (keep.get_indexer(dst) >= 0) & (src != dst)
        a, b = src[ok], dst[ok]
        tw = pd.DataFrame({"lo": np.where(a < b, a, b), "hi": np.where(a < b, b, a)}).value_counts().rename("w")
        tw = tw.reset_index().astype({"w": float})
        if w_id > 0 and not pairs.empty:
            ip = pairs[pairs["lo"].isin(flagged) & pairs["hi"].isin(flagged)].assign(w=lambda d: d["w"] * w_id)
            tw = pd.concat([tw, ip], ignore_index=True).groupby(["lo", "hi"], as_index=False)["w"].sum()
        self.n_flagged = len(flagged)
        if tw.empty:
            self.names, self.graph = pd.Index([]), ig.Graph(n=0)
            return
        self.names = pd.Index(sorted(set(tw["lo"]) | set(tw["hi"])))
        self.graph = ig.Graph(n=len(self.names), edges=list(zip(self.names.get_indexer(tw["lo"]),
                                                              self.names.get_indexer(tw["hi"]))))
        self.graph.es["weight"] = tw["w"].tolist()
