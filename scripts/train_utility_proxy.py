#!/usr/bin/env python3
"""Pre-registered offline proxy for the training utility of an `robocensus mix` group.

Question: for a target dataset T in a merge group, does adding the other datasets of the group
help predict T's actions on T's held-out episodes, compared with training on T alone with the
same compute? This is a state-only action-prediction proxy on held-out episodes. It does not
measure policy success, images, or any real robot.

Stages (each reads the committed design, so a rerun repeats the same experiment):

  design    plan.json from `robocensus mix --json` -> data/train-utility-design.json (metadata only:
            Hub revisions, sizes, target rule, held-out episodes). Commit it before training.
  download  parquet under meta/ and data/ at the pinned revisions (no videos).
  run       leakage guard, 3 arms x seeds x targets (MLP) + ridge, stats, verdict -> proof JSON.
  stats     recompute the paired tests from a proof JSON (uses scipy too, if importable).

Runs in a venv with torch, numpy, pyarrow and huggingface_hub (torch is imported lazily, so the
`stats` stage only needs numpy). Anonymous Hub access; nothing is pushed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

SCHEMA_DESIGN = "robocensus.train-utility-design/1"
SCHEMA_PROOF = "robocensus.train-utility-proof/1"
STATE_COL = "observation.state"
ACTION_COL = "action"
SCRATCH_TOKEN = "<scratch>"

# ---------------------------------------------------------------- design constants (sealed)
TARGET_SALT = "20261220"
TARGET_MIN_EPISODES = 20
N_TARGETS = 5
HELDOUT_SALT = "heldout20261220"
HELDOUT_FRACTION = 0.2
HELDOUT_MIN = 3
CHUNK = 10
PAST_STATES = 2
KEY_DECIMALS = 3
OVERLAP_DROP = 0.5
STD_FLOOR = 1e-2
HIDDEN = (256, 256, 256)
LR = 1e-3
WEIGHT_DECAY = 1e-4
STEPS = 20_000
BATCH = 256
SEEDS = (0, 1, 2)
EVAL_STEPS = (5_000, 10_000, 20_000)
RIDGE_LAMBDA = 1.0
THREADS = 3
ALPHA = 0.05
MIN_TARGETS_FOR_VERDICT = 4
ARMS = ("target_only", "target_plus_group", "group_only")
PRIMARY_METRIC = "l1_norm"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def _scrub(text: str, scratch: Path) -> str:
    return text.replace(str(scratch), SCRATCH_TOKEN)


# ---------------------------------------------------------------- design stage
def select_targets(datasets: list[dict]) -> tuple[list[dict], list[str]]:
    """Rule: datasets with >= 20 episodes, ordered by sha256(repo_id + '20261220'), first 5."""
    cands = [d for d in datasets if d["episodes"] >= TARGET_MIN_EPISODES]
    cands.sort(key=lambda d: _sha(d["repo_id"] + TARGET_SALT))
    order = [{"repo_id": d["repo_id"], "sha256_prefix": _sha(d["repo_id"] + TARGET_SALT)[:12]} for d in cands]
    return order, [d["repo_id"] for d in cands[:N_TARGETS]]


def heldout_episodes(repo_id: str, episode_ids: list[int]) -> list[int]:
    """Seeded 20 % (ceil, at least 3) of the sorted episode indices of one target."""
    eps = sorted(episode_ids)
    n_hold = max(HELDOUT_MIN, math.ceil(HELDOUT_FRACTION * len(eps)))
    rng = random.Random(int(_sha(repo_id + HELDOUT_SALT)[:16], 16))
    return sorted(rng.sample(eps, n_hold))


def _hub_meta(api, repo_id: str) -> dict:
    info = api.dataset_info(repo_id, files_metadata=True, token=False)
    data_bytes = sum(s.size or 0 for s in info.siblings if s.rfilename.startswith("data/"))
    meta_bytes = sum(s.size or 0 for s in info.siblings if s.rfilename.startswith("meta/"))
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, "meta/info.json", repo_type="dataset", revision=info.sha, token=False)
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "revision": info.sha,
        "data_bytes": data_bytes,
        "meta_bytes": meta_bytes,
        "codebase_version": meta.get("codebase_version"),
        "total_episodes": meta.get("total_episodes"),
        "total_frames": meta.get("total_frames"),
        "state_shape": meta.get("features", {}).get(STATE_COL, {}).get("shape"),
        "action_shape": meta.get("features", {}).get(ACTION_COL, {}).get("shape"),
    }


def build_design(plan: dict, plan_cmd: str) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    group = []
    for item in plan["included"]:
        hub = _hub_meta(api, item["repo_id"])
        group.append({"repo_id": item["repo_id"], "episodes": item["episodes"], "frames": item["frames"], **hub})
    order, targets = select_targets(group)
    by_id = {d["repo_id"]: d for d in group}
    held = {t: heldout_episodes(t, list(range(by_id[t]["total_episodes"]))) for t in targets}
    return design_document(plan, plan_cmd, group, order, targets, held)


def design_document(plan, plan_cmd, group, order, targets, held) -> dict:
    return {
        "schema": SCHEMA_DESIGN,
        "date": _now()[:10],
        "status": "pre-registered: written and committed before any model was trained",
        "question": (
            "For a target dataset T in a merge group, does adding the other datasets of the same group help "
            "predict T's actions on T's held-out episodes, compared with training on T alone with the same compute?"
        ),
        "wording": "a state-only action-prediction proxy on held-out episodes; not a policy success rate",
        "group": {
            "source_command": plan_cmd,
            "robot_type": plan["robot_type"],
            "signature": plan["signature"],
            "totals": plan["totals"],
            "exclusions": (
                "as done by robocensus mix: identical copies listed in data/duplicates.json and repo names that look "
                "like evaluation rollouts are not in the group; none of the 27 is in a duplicates.json group"
            ),
            "datasets": group,
        },
        "target_selection": {
            "rule": (
                f"datasets of the group with >= {TARGET_MIN_EPISODES} episodes (plan metadata), ordered by "
                f"sha256(repo_id + '{TARGET_SALT}') ascending hex; the first {N_TARGETS}"
            ),
            "ordering": order,
            "targets": targets,
        },
        "held_out": {
            "rule": (
                f"per target: sorted episode indices; n = max({HELDOUT_MIN}, ceil({HELDOUT_FRACTION} * episodes)); "
                f"random.Random(int(sha256(repo_id + '{HELDOUT_SALT}')[:16], 16)).sample(indices, n). If the "
                "episode indices in the data differ from range(total_episodes), the same rule runs on the indices "
                "found and the change is recorded as a deviation"
            ),
            "episodes": held,
        },
        "leakage_guard": {
            "rule": (
                f"a frame key is round(concat(state, action), {KEY_DECIMALS}); for every training-candidate episode "
                "e (T's own training episodes and every group episode) and every held-out episode h of T, with "
                "D = distinct keys: drop e from all training sets if |D_e & D_h| / |D_e| >= "
                f"{OVERLAP_DROP} or |D_e & D_h| / |D_h| >= {OVERLAP_DROP}. Catches copies, trims and clips of "
                "held-out episodes inside other datasets (exact values only). Episodes with non-finite "
                f"state/action values or fewer than {CHUNK} frames contribute no samples"
            ),
        },
        "data_loading": (
            "parquet only (no videos) at the pinned revision; columns observation.state, action, episode_index, "
            "frame_index; only files matching lerobot v3.0's data_path data/chunk-*/file-*.parquet (other "
            "parquet files under data/ are ignored and listed); rows sorted by (episode, frame); rows that "
            "repeat an (episode, frame) pair are dropped and counted; episodes found vs meta are recorded"
        ),
        "samples": {
            "input": f"observation.state at t, t-1, t-2 (clamped to the episode start): {3 * 6} numbers",
            "output": f"action at t .. t+{CHUNK - 1} (chunk of {CHUNK}): {CHUNK * 6} numbers",
            "valid_t": f"0 <= t <= episode_length - {CHUNK} (no padding of actions)",
        },
        "model": {
            "mlp": {
                "layers": f"Linear(18,{HIDDEN[0]})-ReLU-Linear-ReLU-Linear-ReLU-Linear({HIDDEN[-1]},60)",
                "hidden": list(HIDDEN),
                "loss": "L1 on normalized actions",
                "optimizer": f"AdamW lr={LR} weight_decay={WEIGHT_DECAY}, constant lr",
                "steps": STEPS,
                "batch_size": BATCH,
                "sampling": "uniform over the arm's training samples, with replacement (torch.randint)",
                "seeds": list(SEEDS),
                "seed_use": "torch.manual_seed(seed) for init (same init across arms), generator(seed) for batches",
                "threads": THREADS,
                "deterministic": "torch.use_deterministic_algorithms(True)",
                "eval_steps": list(EVAL_STEPS),
                "primary_eval_step": STEPS,
            },
            "ridge": {
                "what": "second, deterministic estimator: same inputs/outputs, standardized with the arm's stats",
                "lambda": RIDGE_LAMBDA,
                "fit": "closed form on all training samples of the arm, with intercept",
            },
            "normalization": (
                "per arm: mean/std of state and action over all frames of the arm's training episodes, "
                f"std floored at {STD_FLOOR}"
            ),
        },
        "arms": {
            "target_only": "T's training episodes",
            "target_plus_group": (
                "T's training episodes + all other group datasets; uniform sampling over all their samples, i.e. "
                "a frame-proportional mix; T's share of samples is recorded"
            ),
            "group_only": "all other group datasets, no T (transfer)",
        },
        "metric": {
            "primary": (
                "l1_norm: mean over held-out samples, chunk steps and the 6 action dims of |pred - true| / "
                f"std_T_train[dim] (std of T's training episodes, floored at {STD_FLOOR}), at step {STEPS}"
            ),
            "also": ["l1 (original units)", "mse", "mse_norm", "l1_norm_step0 (first action of the chunk)"],
        },
        "test": {
            "primary": (
                "paired differences d = l1_norm(target_plus_group) - l1_norm(target_only), 5 targets x 3 seeds "
                "= 15 pairs; exact two-sided Wilcoxon signed-rank (zeros dropped, average ranks for ties)"
            ),
            "secondary": [
                "exact two-sided sign test on the same 15 pairs",
                "the same tests for group_only vs target_only (descriptive, not part of the verdict)",
                "ridge: per-target differences (descriptive, one value per arm)",
                "l1_norm at eval steps 5000 and 10000 (descriptive, not part of the verdict)",
            ],
            "known_limit": (
                "the 3 seeds of a target share its split and data, so the 15 pairs are not independent and the "
                "p-value overstates the evidence; the per-target count below guards against that"
            ),
        },
        "decision_rule": {
            "per_target": (
                "mean over seeds of d; seed spread = max over the two arms of (max - min of l1_norm over the 3 "
                "seeds); outcome 'plus_group_lower' if mean d < -spread, 'plus_group_higher' if mean d > +spread, "
                "else 'no_clear_difference'"
            ),
            "verdict": (
                f"'mix helps' if >= {MIN_TARGETS_FOR_VERDICT} of 5 targets are plus_group_lower and the Wilcoxon "
                f"p < {ALPHA} with median d < 0; 'mix hurts' if >= {MIN_TARGETS_FOR_VERDICT} of 5 are "
                f"plus_group_higher and p < {ALPHA} with median d > 0; otherwise 'no clear difference'"
            ),
        },
        "budget": {"cpu_threads": THREADS, "gpu": False, "download_cap_gb": 6, "videos": "not downloaded"},
        "not_measured": [
            "images / video inputs",
            "real policy success rates",
            "ACT, diffusion, SmolVLA or any real LeRobot policy",
            "GPU training",
            "other robot types or groups",
        ],
    }


# ---------------------------------------------------------------- data
def download_all(design: dict) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    paths = {}
    for d in design["group"]["datasets"]:
        paths[d["repo_id"]] = snapshot_download(
            d["repo_id"], repo_type="dataset", revision=d["revision"],
            allow_patterns=["meta/*", "data/*"], token=False,
        )
    return paths


def _flat(col, width: int) -> np.ndarray:
    arr = col.combine_chunks()
    return np.asarray(arr.flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, width)


def load_dataset(root: str) -> dict:
    """All frames of one dataset, sorted by (episode, frame), with episode boundaries.

    Only files matching lerobot v3.0's data_path (data/chunk-*/file-*.parquet) are read; other
    parquet files under data/ (e.g. a stray Hub 'train-00000-of-00001.parquet' copy) are ignored and
    listed. Rows repeating an (episode, frame) pair are dropped and counted. Files are flattened one
    by one: within one dataset some files store list<float> and others fixed_size_list<float>[6].
    """
    import pyarrow.parquet as pq

    files = sorted(Path(root, "data").glob("chunk-*/file-*.parquet"))
    ignored = sorted(str(p.relative_to(root)) for p in Path(root, "data").rglob("*.parquet") if p not in files)
    cols = [STATE_COL, ACTION_COL, "episode_index", "frame_index"]
    parts = {c: [] for c in cols}
    for f in files:
        table = pq.read_table(f, columns=cols)
        parts[STATE_COL].append(_flat(table.column(STATE_COL), 6))
        parts[ACTION_COL].append(_flat(table.column(ACTION_COL), 6))
        for c in ("episode_index", "frame_index"):
            parts[c].append(table.column(c).to_numpy().astype(np.int64))
    ep, fr = np.concatenate(parts["episode_index"]), np.concatenate(parts["frame_index"])
    order = np.lexsort((fr, ep))
    ep, fr = ep[order], fr[order]
    keep = np.ones(len(ep), bool)
    keep[1:] = (ep[1:] != ep[:-1]) | (fr[1:] != fr[:-1])
    state = np.concatenate(parts[STATE_COL])[order][keep]
    action = np.concatenate(parts[ACTION_COL])[order][keep]
    ep = ep[keep]
    ids, starts = np.unique(ep, return_index=True)
    ends = np.append(starts[1:], len(ep))
    episodes = {int(i): (int(s), int(e)) for i, s, e in zip(ids, starts, ends)}
    load = {"files_read": len(files), "ignored_files": ignored, "duplicate_rows_dropped": int((~keep).sum()),
            "episodes_found": len(episodes), "frames_found": len(ep)}
    return {"state": state, "action": action, "episodes": episodes, "load": load}


def episode_keys(ds: dict, ep: int) -> set[bytes]:
    s, e = ds["episodes"][ep]
    x = np.concatenate([ds["state"][s:e], ds["action"][s:e]], axis=1).astype(np.float64)
    q = np.round(x * 10**KEY_DECIMALS).astype(np.int64)
    return {row.tobytes() for row in q}


def episode_ok(ds: dict, ep: int) -> bool:
    s, e = ds["episodes"][ep]
    return e - s >= CHUNK and bool(np.isfinite(ds["state"][s:e]).all() and np.isfinite(ds["action"][s:e]).all())


def guard(held: list[tuple[str, int]], cands: list[tuple[str, int]], keys: dict) -> tuple[set, list[dict]]:
    """Leakage guard: candidate episodes whose distinct frame keys overlap a held-out episode >= 50 %."""
    index: dict[bytes, list[int]] = {}
    for hi, h in enumerate(held):
        for k in keys[h]:
            index.setdefault(k, []).append(hi)
    dropped, log = set(), []
    for c in cands:
        counts: dict[int, int] = {}
        for k in keys[c]:
            for hi in index.get(k, ()):
                counts[hi] = counts.get(hi, 0) + 1
        for hi, n in counts.items():
            fe, fh = n / max(1, len(keys[c])), n / max(1, len(keys[held[hi]]))
            if max(fe, fh) >= OVERLAP_DROP:
                dropped.add(c)
                log.append({"dropped": f"{c[0]}#{c[1]}", "held_out": f"{held[hi][0]}#{held[hi][1]}",
                            "share_of_dropped": round(fe, 4), "share_of_held_out": round(fh, 4)})
                break
    return dropped, log


def make_samples(ds: dict, eps: list[int]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for ep in eps:
        s, e = ds["episodes"][ep]
        t = np.arange(s, e - CHUNK + 1)
        if len(t) == 0:
            continue
        past = [np.maximum(t - k, s) for k in range(PAST_STATES + 1)]
        xs.append(np.concatenate([ds["state"][p] for p in past], axis=1))
        ys.append(ds["action"][t[:, None] + np.arange(CHUNK)[None, :]].reshape(len(t), -1))
    if not xs:
        return np.zeros((0, 18), np.float32), np.zeros((0, CHUNK * 6), np.float32)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def frame_stats(data: dict, parts: list[tuple[str, list[int]]]) -> dict:
    st, ac = [], []
    for rid, eps in parts:
        ds = data[rid]
        for ep in eps:
            s, e = ds["episodes"][ep]
            st.append(ds["state"][s:e])
            ac.append(ds["action"][s:e])
    st, ac = np.concatenate(st).astype(np.float64), np.concatenate(ac).astype(np.float64)
    return {
        "state_mean": st.mean(0), "state_std": np.maximum(st.std(0), STD_FLOOR),
        "action_mean": ac.mean(0), "action_std": np.maximum(ac.std(0), STD_FLOOR),
        "frames": len(st),
    }


# ---------------------------------------------------------------- models
def _normalize(x: np.ndarray, y: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    xm, xs = np.tile(stats["state_mean"], PAST_STATES + 1), np.tile(stats["state_std"], PAST_STATES + 1)
    ym, ys = np.tile(stats["action_mean"], CHUNK), np.tile(stats["action_std"], CHUNK)
    return ((x - xm) / xs).astype(np.float32), ((y - ym) / ys).astype(np.float32)


def _denorm_y(yn: np.ndarray, stats: dict) -> np.ndarray:
    return yn * np.tile(stats["action_std"], CHUNK) + np.tile(stats["action_mean"], CHUNK)


def metrics(pred: np.ndarray, true: np.ndarray, t_std: np.ndarray) -> dict:
    err = (pred - true).reshape(len(true), CHUNK, 6).astype(np.float64)
    nerr = err / t_std[None, None, :]
    return {
        "l1": float(np.abs(err).mean()), "mse": float((err**2).mean()),
        "l1_norm": float(np.abs(nerr).mean()), "mse_norm": float((nerr**2).mean()),
        "l1_norm_step0": float(np.abs(nerr[:, 0, :]).mean()),
    }


def build_mlp(torch):
    dims = (18, *HIDDEN)
    layers = []
    for a, b in pairwise(dims):
        layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    layers.append(torch.nn.Linear(HIDDEN[-1], CHUNK * 6))
    return torch.nn.Sequential(*layers)


def train_mlp(train: tuple, stats: dict, held: tuple, t_std: np.ndarray, seed: int) -> dict:
    import torch

    xn, yn = _normalize(train[0], train[1], stats)
    hx, _ = _normalize(held[0], held[1], stats)
    x_t, y_t, hx_t = torch.from_numpy(xn), torch.from_numpy(yn), torch.from_numpy(hx)
    torch.manual_seed(seed)
    model = build_mlp(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    gen = torch.Generator().manual_seed(seed)
    curve, t0 = {}, time.time()
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(x_t), (BATCH,), generator=gen)
        loss = (model(x_t[idx]) - y_t[idx]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in EVAL_STEPS:
            with torch.no_grad():
                pred = _denorm_y(model(hx_t).numpy().astype(np.float64), stats)
            curve[str(step)] = metrics(pred, held[1], t_std)
    return {"final": curve[str(STEPS)], "curve": curve, "seconds": round(time.time() - t0, 1),
            "final_train_loss": float(loss.item())}


def fit_ridge(train: tuple, stats: dict, held: tuple, t_std: np.ndarray) -> dict:
    xn, yn = _normalize(train[0], train[1], stats)
    hx, _ = _normalize(held[0], held[1], stats)
    xa = np.concatenate([xn, np.ones((len(xn), 1), np.float32)], axis=1).astype(np.float64)
    reg = RIDGE_LAMBDA * np.eye(xa.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(xa.T @ xa + reg, xa.T @ yn.astype(np.float64))
    ha = np.concatenate([hx, np.ones((len(hx), 1), np.float32)], axis=1).astype(np.float64)
    return metrics(_denorm_y(ha @ w, stats), held[1], t_std)


# ---------------------------------------------------------------- stats (pure python, exact)
def _avg_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def wilcoxon_exact(diffs: list[float]) -> dict:
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "p_two_sided": 1.0}
    ranks2 = [round(2 * r) for r in _avg_ranks([abs(x) for x in d])]
    w2 = sum(r for r, x in zip(ranks2, d) if x > 0)
    dist = {0: 1}
    for r in ranks2:
        nxt = dict(dist)
        for s, c in dist.items():
            nxt[s + r] = nxt.get(s + r, 0) + c
        dist = nxt
    total = 2**n
    lo = sum(c for s, c in dist.items() if s <= w2) / total
    hi = sum(c for s, c in dist.items() if s >= w2) / total
    return {"n": n, "w_plus": w2 / 2, "w_minus": n * (n + 1) / 2 - w2 / 2, "p_two_sided": min(1.0, 2 * min(lo, hi))}


def sign_test_exact(diffs: list[float]) -> dict:
    pos = sum(1 for x in diffs if x > 0)
    neg = sum(1 for x in diffs if x < 0)
    n = pos + neg

    def cdf(k: int) -> float:
        return sum(math.comb(n, i) for i in range(k + 1)) / 2**n

    p = min(1.0, 2 * min(cdf(pos), 1 - cdf(pos - 1) if pos > 0 else 1.0)) if n else 1.0
    return {"n": n, "positive": pos, "negative": neg, "p_two_sided": p}


def scipy_check(diffs: list[float]) -> dict:
    try:
        import scipy
        from scipy import stats as ss
    except ImportError:
        return {"available": False}
    w = ss.wilcoxon(diffs, alternative="two-sided", method="exact")
    nz = [x for x in diffs if x != 0]
    b = ss.binomtest(sum(1 for x in nz if x > 0), len(nz), 0.5, alternative="two-sided")
    return {"available": True, "scipy": scipy.__version__, "wilcoxon_statistic": float(w.statistic),
            "wilcoxon_p": float(w.pvalue), "sign_p": float(b.pvalue)}


def paired(results: dict, arm_a: str, arm_b: str, metric: str = PRIMARY_METRIC) -> dict:
    """d = metric(arm_a) - metric(arm_b) per (target, seed), with per-target outcome labels."""
    diffs, per_target = [], {}
    for tgt, res in results.items():
        a = [res["mlp"][arm_a][str(s)]["final"][metric] for s in SEEDS]
        b = [res["mlp"][arm_b][str(s)]["final"][metric] for s in SEEDS]
        d = [x - y for x, y in zip(a, b)]
        diffs += d
        mean_d = sum(d) / len(d)
        spread = max(max(a) - min(a), max(b) - min(b))
        label = "no_clear_difference"
        if mean_d < -spread:
            label = f"{arm_a}_lower"
        elif mean_d > spread:
            label = f"{arm_a}_higher"
        per_target[tgt] = {"diffs": d, "mean_diff": mean_d, "seed_spread": spread, "outcome": label}
    srt = sorted(diffs)
    median = (srt[len(srt) // 2] + srt[(len(srt) - 1) // 2]) / 2
    return {"d": f"{metric}({arm_a}) - {metric}({arm_b})", "diffs": diffs, "median_diff": median,
            "pairs_lower": sum(1 for x in diffs if x < 0), "pairs": len(diffs),
            "wilcoxon_exact": wilcoxon_exact(diffs), "sign_test_exact": sign_test_exact(diffs),
            "scipy_cross_check": scipy_check(diffs), "per_target": per_target}


def verdict(primary: dict) -> str:
    labels = [v["outcome"] for v in primary["per_target"].values()]
    p = primary["wilcoxon_exact"]["p_two_sided"]
    lower = labels.count("target_plus_group_lower")
    higher = labels.count("target_plus_group_higher")
    if lower >= MIN_TARGETS_FOR_VERDICT and p < ALPHA and primary["median_diff"] < 0:
        return "mix helps"
    if higher >= MIN_TARGETS_FOR_VERDICT and p < ALPHA and primary["median_diff"] > 0:
        return "mix hurts"
    return "no clear difference"


# ---------------------------------------------------------------- run stage
def prepare_target(tgt: str, design: dict, data: dict, keys: dict, ok: dict) -> dict:
    tds = data[tgt]
    found = sorted(tds["episodes"])
    deviations = []
    held_ids = design["held_out"]["episodes"][tgt]
    expected = list(range(next(d["total_episodes"] for d in design["group"]["datasets"] if d["repo_id"] == tgt)))
    if found != expected:
        held_ids = heldout_episodes(tgt, found)
        deviations.append(f"{tgt}: episode indices in data differ from range(total_episodes); split re-drawn")
    held = [(tgt, e) for e in held_ids]
    cands = [(tgt, e) for e in found if e not in held_ids]
    others = [d["repo_id"] for d in design["group"]["datasets"] if d["repo_id"] != tgt]
    cands += [(r, e) for r in others for e in sorted(data[r]["episodes"])]
    dropped, log = guard(held, cands, keys)
    keep = [c for c in cands if c not in dropped and ok[c]]
    t_train = [e for r, e in keep if r == tgt]
    group = {}
    for r, e in keep:
        if r != tgt:
            group.setdefault(r, []).append(e)
    held_ok = [e for e in held_ids if ok[(tgt, e)]]
    return {"held": held_ids, "held_ok": held_ok, "t_train": t_train, "group": group, "guard_log": log,
            "not_ok": [f"{r}#{e}" for r, e in cands + held if not ok[(r, e)]], "deviations": deviations}


def arm_parts(arm: str, tgt: str, prep: dict) -> list[tuple[str, list[int]]]:
    t_part = [(tgt, prep["t_train"])]
    g_parts = sorted(prep["group"].items())
    return {"target_only": t_part, "target_plus_group": t_part + g_parts, "group_only": g_parts}[arm]


def samples_for(parts, data) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = zip(*(make_samples(data[r], eps) for r, eps in parts))
    return np.concatenate(xs), np.concatenate(ys)


def run_target(tgt: str, prep: dict, data: dict, done: dict, sink, deadline: float) -> dict:
    held = make_samples(data[tgt], prep["held_ok"])
    t_std = frame_stats(data, [(tgt, prep["t_train"])])["action_std"]
    t_samples = len(make_samples(data[tgt], prep["t_train"])[0])
    out = {"mlp": {a: {} for a in ARMS}, "ridge": {}, "arm_info": {}}
    arms = {}
    for arm in ARMS:
        parts = arm_parts(arm, tgt, prep)
        x, y = samples_for(parts, data)
        stats = frame_stats(data, parts)
        arms[arm] = (x, y, stats)
        t_n = t_samples if arm != "group_only" else 0
        out["arm_info"][arm] = {"train_samples": len(x), "train_frames": stats["frames"],
                                "target_share_of_samples": round(t_n / len(x), 4)}
        out["ridge"][arm] = fit_ridge((x, y), stats, held, t_std)
    for seed in SEEDS:
        for arm in ARMS:
            key = f"{tgt}|{arm}|{seed}"
            if key not in done:
                if time.time() > deadline:
                    raise TimeoutError(key)
                x, y, stats = arms[arm]
                done[key] = train_mlp((x, y), stats, held, t_std, seed)
                sink.write(json.dumps({"key": key, **done[key]}) + "\n")
                sink.flush()
                print(key, done[key]["final"][PRIMARY_METRIC], done[key]["seconds"], flush=True)
            out["mlp"][arm][str(seed)] = done[key]
    out["held_out_samples"] = len(held[0])
    out["t_train_action_std"] = [round(float(v), 4) for v in t_std]
    return out


def load_all(design: dict, paths: dict) -> tuple[dict, dict, dict]:
    data = {rid: load_dataset(p) for rid, p in paths.items()}
    keys, ok = {}, {}
    for rid, ds in data.items():
        for ep in ds["episodes"]:
            keys[(rid, ep)] = episode_keys(ds, ep)
            ok[(rid, ep)] = episode_ok(ds, ep)
    return data, keys, ok


def versions() -> dict:
    import huggingface_hub
    import pyarrow
    import torch

    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "pyarrow": pyarrow.__version__, "huggingface_hub": huggingface_hub.__version__}


def cmd_run(args) -> int:
    import torch

    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    design = json.loads(Path(args.design).read_text(encoding="utf-8"))
    scratch = Path(args.scratch).resolve()
    deadline = dt.datetime.fromisoformat(args.deadline).timestamp() if args.deadline else float("inf")
    t0 = time.time()
    paths = download_all(design)
    data, keys, ok = load_all(design, paths)
    t_load = time.time() - t0
    ckpt = scratch / "runs.jsonl"
    done = {}
    if ckpt.exists():
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec.pop("key")] = rec
    results, preps, status, reason = {}, {}, "complete", None
    with ckpt.open("a", encoding="utf-8") as sink:
        try:
            for tgt in design["target_selection"]["targets"]:
                preps[tgt] = prepare_target(tgt, design, data, keys, ok)
                results[tgt] = run_target(tgt, preps[tgt], data, done, sink, deadline)
        except TimeoutError as exc:
            status, reason = "incomplete", f"hard stop reached before run {exc}"
    proof = assemble(design, args, data, preps, results, status, reason, t_load, time.time() - t0, scratch)
    Path(args.out).write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    print("verdict:", proof.get("verdict"), "status:", status)
    return 0


def assemble(design, args, data, preps, results, status, reason, t_load, t_total, scratch) -> dict:
    complete = status == "complete"
    primary = paired(results, "target_plus_group", "target_only") if complete else None
    transfer = paired(results, "group_only", "target_only") if complete else None
    per_target = {}
    for tgt, res in results.items():
        p = preps[tgt]
        per_target[tgt] = {
            "held_out_episodes": p["held"], "held_out_episodes_with_samples": len(p["held_ok"]),
            "train_episodes_target": len(p["t_train"]),
            "group_datasets": len(p["group"]), "group_episodes": sum(len(v) for v in p["group"].values()),
            "leakage_guard_dropped": len(p["guard_log"]), "leakage_guard_log": p["guard_log"],
            "episodes_without_samples": p["not_ok"], **res,
        }
    return {
        "schema": SCHEMA_PROOF, "date": _now()[:10], "finished_at": _now(), "status": status,
        "incomplete_reason": reason,
        "wording": design["wording"],
        "where": f"local container, CPU only ({os.cpu_count()} vCPU visible, torch threads {THREADS}), no GPU; "
                 "anonymous Hugging Face access, no token; nothing pushed",
        "versions": versions(), "design_file": "data/train-utility-design.json",
        "design_sha": args.design_sha, "design_sha256": _sha(Path(args.design).read_text(encoding="utf-8")),
        "command": _scrub(" ".join([Path(sys.argv[0]).name, *sys.argv[1:]]), scratch),
        "env": {"HF_HOME": f"{SCRATCH_TOKEN}/hf-home", "HF_LEROBOT_HOME": f"{SCRATCH_TOKEN}/hf-lerobot"},
        "downloaded_bytes": sum(d["data_bytes"] + d["meta_bytes"] for d in design["group"]["datasets"]),
        "run_seconds": {"download_and_load": round(t_load, 1), "total": round(t_total, 1)},
        "datasets_loaded": {
            d["repo_id"]: {**data[d["repo_id"]]["load"], "meta_episodes": d["total_episodes"],
                           "meta_frames": d.get("total_frames")}
            for d in design["group"]["datasets"]
        },
        "targets": per_target,
        "primary_test": primary, "transfer_test": transfer,
        "verdict": verdict(primary) if complete else None,
        "deviations": sorted({d for p in preps.values() for d in p["deviations"]}),
        "not_measured": design["not_measured"],
    }


def cmd_design(args) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    design = build_design(plan, args.plan_command)
    Path(args.out).write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    print("targets:", design["target_selection"]["targets"])
    print("download MB:", sum(d["data_bytes"] + d["meta_bytes"] for d in design["group"]["datasets"]) / 1e6)
    return 0


def cmd_stats(args) -> int:
    proof = json.loads(Path(args.proof).read_text(encoding="utf-8"))
    for name in ("primary_test", "transfer_test"):
        diffs = proof[name]["diffs"]
        print(name, json.dumps({"wilcoxon": wilcoxon_exact(diffs), "sign": sign_test_exact(diffs),
                                "scipy": scipy_check(diffs)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("design")
    d.add_argument("--plan", required=True)
    d.add_argument("--plan-command", required=True)
    d.add_argument("--out", default="data/train-utility-design.json")
    r = sub.add_parser("run")
    r.add_argument("--design", default="data/train-utility-design.json")
    r.add_argument("--design-sha", required=True, help="commit that sealed the design")
    r.add_argument("--scratch", required=True, help="work dir for the run checkpoint (runs.jsonl)")
    r.add_argument("--deadline", default=None, help="ISO time (UTC) after which no new run starts")
    r.add_argument("--out", default="data/train-utility-proof.json")
    s = sub.add_parser("stats")
    s.add_argument("--proof", default="data/train-utility-proof.json")
    args = ap.parse_args(argv)
    return {"design": cmd_design, "run": cmd_run, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
