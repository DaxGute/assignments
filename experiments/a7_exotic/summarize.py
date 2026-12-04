"""Aggregate finished runs. Safe to run while other runs are still training:
a run without DONE is skipped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .analysis import load_runs
from .common import final, mean_over_training
from .utils import runs_dir


def done_runs(pattern):
    out = []
    for run in load_runs(pattern):
        if (runs_dir() / run.name / "DONE").exists():
            out.append(run)
    return out


def diverged(run):
    text = (runs_dir() / run.name / "DONE").read_text()
    if not text.strip():
        return False
    try:
        return bool(json.loads(text).get("diverged"))
    except json.JSONDecodeError:
        return True


def last_value(run, key):
    xs, ys = run.series(key)
    return float(ys[-1]) if len(ys) else float("nan")


def summarize(pattern, keys=("gamma", "lr", "policy_lag", "weight_decay", "batch_episodes")):
    runs = done_runs(pattern)
    rows = []
    for run in runs:
        row = {"name": run.name, "diverged": diverged(run)}
        for key in keys:
            if key in run.config:
                row[key] = run.config[key]
        env = run.config.get("env_kwargs") or {}
        row["time_obs"] = env.get("time_obs")
        row["final_true"] = final(run, "eval_true_return")
        row["final_proxy"] = final(run, "eval_return")
        row["final_len"] = final(run, "eval_length")
        row["mean_true"] = mean_over_training(run, "eval_true_return")
        row["mean_proxy"] = mean_over_training(run, "eval_return")
        row["final_entropy"] = last_value(run, "entropy")
        row["final_kl_ref"] = last_value(run, "kl_ref")
        row["final_kl_update"] = last_value(run, "kl_update")
        row["final_lr"] = last_value(run, "lr")
        rows.append(row)
    return rows


def mean_std(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), 0.0, 1
    return float(v.mean()), float(v.std(ddof=1)), int(len(v))


def group_table(rows, group_keys):
    buckets = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        buckets.setdefault(key, []).append(row)
    lines = []
    for key in sorted(buckets, key=str):
        members = buckets[key]
        mt, st, n = mean_std([m["final_true"] for m in members])
        mp, sp, _ = mean_std([m["final_proxy"] for m in members])
        ml, sl, _ = mean_std([m["final_len"] for m in members])
        nd = sum(m["diverged"] for m in members)
        label = ", ".join(f"{k}={v}" for k, v in zip(group_keys, key))
        lines.append(f"{label}  n={n} div={nd}  true={mt:.3f}±{st:.3f}  proxy={mp:.3f}±{sp:.3f}  len={ml:.1f}±{sl:.1f}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    pattern = sys.argv[1] if len(sys.argv) > 1 else "p4-*"
    groups = sys.argv[2:] or ["gamma", "time_obs", "lr"]
    rows = summarize(pattern)
    print(f"{pattern}: {len(rows)} finished")
    print(group_table(rows, groups))
    out = Path(__file__).resolve().parent / "summaries"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (pattern.replace("*", "all").replace("/", "_") + ".json")
    dest.write_text(json.dumps(rows, indent=2, default=str))
    print("wrote", dest)
