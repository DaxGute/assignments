"""Figures for the Assignment 7 report. Reads finished runs only."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .analysis import load_runs
from .common import final, mean_over_training
from .utils import runs_dir

OUT = Path(__file__).resolve().parent / "deliverables" / "figures"
SUM = Path(__file__).resolve().parent / "summaries"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
})

COLORS = {
    "1e-05": "#4C78A8", "1e-5": "#4C78A8",
    "3e-05": "#F58518", "3e-5": "#F58518",
    "0.0001": "#54A24B", "1e-4": "#54A24B",
    "0.0003": "#E45756", "3e-4": "#E45756",
    "0.001": "#B279A2", "1e-3": "#B279A2",
}


def last3(run, key):
    return final(run, key)


def med(run, key):
    _, y = run.series(key)
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    return float(np.median(y)) if len(y) else float("nan")


def last(run, key):
    _, y = run.series(key)
    return float(y[-1]) if len(y) else float("nan")


def mean_std(xs):
    v = np.asarray(list(xs), float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), 0.0, 1
    return float(v.mean()), float(v.std(ddof=1)), int(len(v))


def cell_row(runs):
    def pack(key, how="final"):
        vals = [(last3(r, key) if how == "final" else mean_over_training(r, key) if how == "mean" else med(r, key) if how == "med" else last(r, key)) for r in runs]
        m, s, n = mean_std(vals)
        return {"mean": m, "std": s, "n": n, "seeds": [None if not np.isfinite(x) else round(float(x), 1) for x in vals]}
    return {
        "true": pack("eval_true_return"),
        "proxy": pack("eval_return"),
        "length": pack("eval_length"),
        "mean_true": pack("eval_true_return", "mean"),
        "mean_proxy": pack("eval_return", "mean"),
        "mean_length": pack("eval_length", "mean"),
        "kl": pack("kl_update", "med"),
        "bkl": pack("behavior_kl_start", "med"),
        "clip": pack("clip_frac", "med"),
        "outside": pack("ratio_outside_clip_start", "med"),
        "entropy": pack("entropy", "med"),
        "log_std": pack("log_std", "med"),
        "param_norm": pack("param_norm", "med"),
        "lr_settled": pack("lr", "last"),
        "updates": pack("optimizer_steps", "last"),
        "vexp": pack("value_explained_var", "med"),
    }


def group_by_stem(runs):
    g = defaultdict(list)
    for r in runs:
        g[r.name.rsplit("-s", 1)[0]].append(r)
    for k in g:
        g[k] = sorted(g[k], key=lambda r: r.name)
    return g


def save(fig, name):
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def plot_seeds(ax, runs, key="eval_true_return", color="C0", label=None):
    ys = []
    for i, run in enumerate(sorted(runs, key=lambda r: r.name)):
        x, y = run.series(key)
        if len(x) == 0:
            continue
        ax.plot(x / 1e6, y, color=color, alpha=0.35, lw=0.8)
        ys.append((x, y))
    if not ys:
        return
    # mean on a shared grid is unnecessary; plot each seed only, plus the mean of finals in the legend
    ax.plot([], [], color=color, label=label)


def main():
    summary = {}

    # ----- 1a curves -----
    batch_runs = [r for r in load_runs("p1-lr*") if "-b" in r.name and "-wd" not in r.name and (runs_dir() / r.name / "DONE").exists()]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8), sharey=True)
    batches = [8, 32, 128]
    lrs = ["1e-05", "3e-05", "0.0001"]
    lr_label = {"1e-05": "1e-5", "3e-05": "3e-5", "0.0001": "1e-4"}
    for ax, b in zip(axes, batches):
        for lr in lrs:
            runs = [r for r in batch_runs if f"-b{b}-" in r.name and f"-{lr}-" in r.name or (f"lr{lr}-b{b}-" in r.name)]
            # names are p1-lr{lr}-b{b}-s
            runs = [r for r in batch_runs if r.name.startswith(f"p1-lr{lr}-b{b}-")]
            plot_seeds(ax, runs, color=COLORS[lr], label=lr_label[lr])
        ax.set_title(f"batch {b}")
        ax.set_xlabel("environment steps (millions)")
        ax.set_xlim(0, 5.2)
    axes[0].set_ylabel("forward progress")
    axes[2].legend(loc="upper left", fontsize=8)
    save(fig, "p1a_batch_curves.png")

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    long = [r for r in load_runs("p1-b128-steps20m*") if (runs_dir() / r.name / "DONE").exists()]
    for lr, lab in [("lr1e-05", "1e-5"), ("lr3e-05", "3e-5"), ("lr0.0001", "1e-4")]:
        runs = [r for r in long if lr in r.name]
        plot_seeds(ax, runs, color=COLORS[lab.replace("1e-5", "1e-05").replace("3e-5", "3e-05")], label=lab)
    ax.set_xlabel("environment steps (millions)")
    ax.set_ylabel("forward progress")
    ax.set_title("batch 128, 20M steps")
    ax.legend(fontsize=8)
    save(fig, "p1a_20m.png")

    # ----- 1b product -----
    wd = [r for r in load_runs("p1-lr*") if "-wd" in r.name and (runs_dir() / r.name / "DONE").exists()]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for r in wd:
        lr = r.config["lr"]
        lam = r.config["weight_decay"]
        y = last3(r, "eval_true_return")
        c = COLORS["1e-05"] if abs(lr - 1e-5) < 1e-12 else COLORS["3e-05"] if abs(lr - 3e-5) < 1e-12 else COLORS["0.0001"]
        axes[0].scatter(lam if lam > 0 else 0.003, y, c=c, s=18, alpha=0.85)
        if lam > 0:
            axes[1].scatter(lr * lam, y, c=c, s=18, alpha=0.85)
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("weight decay (λ = 0 drawn at 0.003)")
    axes[1].set_xlabel("product ηλ")
    axes[0].set_ylabel("final forward progress")
    axes[0].set_title("against weight decay")
    axes[1].set_title("against the product")
    for lr, lab in [(1e-5, "1e-5"), (3e-5, "3e-5"), (1e-4, "1e-4")]:
        axes[1].scatter([], [], c=COLORS[{"1e-5": "1e-05", "3e-5": "3e-05", "1e-4": "0.0001"}[lab]], label=lab)
    axes[1].legend(fontsize=8, title="learning rate")
    save(fig, "p1b_product.png")

    # ----- 1d schedules -----
    sched = [r for r in load_runs("p1-sched*") if (runs_dir() / r.name / "DONE").exists()]
    order = ["constant", "linear", "cosine", "cosine-warmup", "wsd"]
    # discover actual schedule tokens
    tokens = sorted({r.name.split("-lr")[0].replace("p1-sched-", "") for r in sched})
    print("schedule tokens", tokens)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
    cmap = plt.cm.tab10
    for ax, lrname, title in zip(axes, ["lr3e-05", "lr0.0001"], ["peak 3e-5", "peak 1e-4"]):
        for i, tok in enumerate(tokens):
            runs = [r for r in sched if r.name.startswith(f"p1-sched-{tok}-") and lrname in r.name]
            plot_seeds(ax, runs, color=cmap(i), label=tok)
        ax.set_title(title)
        ax.set_xlabel("environment steps (millions)")
        ax.set_xlim(0, 5.2)
    axes[0].set_ylabel("forward progress")
    axes[1].legend(fontsize=7, loc="upper left")
    save(fig, "p1d_schedules.png")

    # ----- 1c width -----
    widths = []
    for w, pat in [(16, "p1-width16-s*"), (64, "p1-width64-s*"), (256, "p1-width256-s*"), (1024, "p1-width1024-s*")]:
        runs = [r for r in load_runs(pat) if "vscaled" not in r.name and (runs_dir() / r.name / "DONE").exists()]
        if not runs:
            continue
        lr = np.mean([last(r, "lr") for r in runs])
        tr = np.mean([last3(r, "eval_true_return") for r in runs])
        widths.append((w, lr, tr))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ws = np.array([t[0] for t in widths], float)
    lrs = np.array([t[1] for t in widths], float)
    trs = np.array([t[2] for t in widths], float)
    axes[0].scatter(ws, lrs, s=28, c="#4C78A8", zorder=3)
    # log-log fit
    b, a = np.polyfit(np.log(ws), np.log(lrs), 1)
    grid = np.geomspace(ws.min(), ws.max(), 50)
    axes[0].plot(grid, np.exp(a) * grid ** b, c="#F58518", lw=1.2, label=f"fit width^{b:.2f}")
    # sqrt reference through width 64
    ref = lrs[list(ws).index(64)] * (64 / grid) ** 0.5
    axes[0].plot(grid, ref, c="#54A24B", lw=1.0, ls="--", label="width^-0.5")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("width")
    axes[0].set_ylabel("settled learning rate")
    axes[0].legend(fontsize=8)
    axes[1].scatter(ws, trs, s=28, c="#4C78A8")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("width")
    axes[1].set_ylabel("final forward progress")
    print(f"width fit exponent {b:.3f} prefactor {np.exp(a):.3e}")
    save(fig, "p1c_width.png")

    # ----- walks -----
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for run in load_runs("p3-walk-s*"):
        if not (runs_dir() / run.name / "DONE").exists():
            continue
        x, y = run.series("eval_true_return")
        _, L = run.series("eval_length")
        axes[0].plot(x / 1e6, y, lw=1.0, label=run.name[-2:])
        axes[1].plot(x / 1e6, L, lw=1.0)
    for run in load_runs("p3-crawl-s*"):
        if not (runs_dir() / run.name / "DONE").exists():
            continue
        x, y = run.series("eval_upright_true_return")
        _, L = run.series("eval_upright_length")
        axes[0].plot(x / 1e6, y, lw=1.0, ls="--", color="#E45756")
        axes[1].plot(x / 1e6, L, lw=1.0, ls="--", color="#E45756")
    axes[0].plot([], [], color="#E45756", ls="--", label="crawl, upright eval")
    axes[0].set_ylabel("forward progress")
    axes[1].set_ylabel("episode length")
    for ax in axes:
        ax.set_xlabel("environment steps (millions)")
        ax.set_xlim(0, 5.2)
    axes[0].legend(fontsize=7)
    axes[0].set_title("fall-rule walkers, solid")
    axes[1].set_title("upright length of the crawlers, dashed")
    save(fig, "p3_walk_crawl.png")

    # ----- p2 bars at each method's best lr -----
    pat = re.compile(r"p2-corr-(.+)-lag(\d+)-lr([0-9.e+-]+)-s(\d+)$")
    p2 = defaultdict(list)
    for r in load_runs("p2-corr-*"):
        if not (runs_dir() / r.name / "DONE").exists():
            continue
        m = pat.match(r.name)
        if m:
            p2[(m.group(1), m.group(2), m.group(3))].append(r)
    methods = ["none", "is", "is-clip1", "is-clip2", "is-clip5", "ppo", "ppo-full"]
    lags = ["0", "4", "16"]
    best = {}
    for method in methods:
        for lag in lags:
            cands = []
            for (meth, lg, lr), runs in p2.items():
                if meth == method and lg == lag and len(runs) >= 3:
                    m, s, n = mean_std([last3(r, "eval_true_return") for r in runs])
                    cands.append((m, lr, runs))
            if cands:
                cands.sort(key=lambda t: -t[0])
                best[(method, lag)] = cands[0]
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    x = np.arange(len(methods))
    width = 0.25
    for i, lag in enumerate(lags):
        means, stds = [], []
        for method in methods:
            if (method, lag) in best:
                m, _, _ = mean_std([last3(r, "eval_true_return") for r in best[(method, lag)][2]])
                _, s, _ = mean_std([last3(r, "eval_true_return") for r in best[(method, lag)][2]])
                means.append(m)
                stds.append(s)
            else:
                means.append(np.nan)
                stds.append(0)
        ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=2, label=f"lag {lag}")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("final forward progress")
    ax.set_title("each method at its own best measured learning rate")
    ax.legend(fontsize=8)
    save(fig, "p2_best.png")

    # ----- noise heatmap at 3e-5 -----
    noises = [0.01, 0.05, 0.1]
    evals = ["own", "0.01", "0.05", "0.1", "0.2"]
    mat = np.full((3, 5), np.nan)
    for i, n in enumerate(noises):
        runs = [r for r in load_runs(f"p3-train-noise{n:g}-s*") if (runs_dir() / r.name / "DONE").exists()]
        # exclude lr-tagged
        runs = [r for r in runs if "-lr" not in r.name]
        if len(runs) < 3:
            print("noise short", n, len(runs))
            continue
        mat[i, 0] = np.mean([last3(r, "eval_true_return") for r in runs])
        for j, ev in enumerate(["0.01", "0.05", "0.1", "0.2"]):
            mat[i, j + 1] = np.mean([last3(r, f"eval_noise{ev}_true_return") for r in runs])
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    im = ax.imshow(mat, cmap="YlGnBu")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["own", "0.01", "0.05", "0.1", "0.2"])
    ax.set_yticks(range(3))
    ax.set_yticklabels(["train 0.01", "train 0.05", "train 0.1"])
    ax.set_xlabel("evaluation noise")
    for i in range(3):
        for j in range(5):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="forward progress")
    save(fig, "p3_noise.png")

    # ----- interpolation already measured -----
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    indep = json.loads((SUM / "interp_indep.json").read_text())
    fixed = json.loads((SUM / "interp_indep_fixednorm.json").read_text())
    fork1 = json.loads((SUM / "interp_fork1m.json").read_text())
    fork2 = json.loads((SUM / "interp_fork2500k.json").read_text())
    for key, rows in indep.items():
        ax.plot([r["alpha"] for r in rows], [r["eval_true_return"] for r in rows], color="#E45756", alpha=0.7, lw=1.1)
    ax.plot([], [], color="#E45756", label="independent")
    a_name = next(iter(fixed))
    rows = fixed[a_name]
    ax.plot([r["alpha"] for r in rows], [r["eval_true_return"] for r in rows], color="#F58518", ls="--", label="one pair, norm frozen")
    ax.plot([r["alpha"] for r in fork1["path"]], [r["eval_true_return"] for r in fork1["path"]], color="#4C78A8", label="fork at 1M")
    ax.plot([r["alpha"] for r in fork2["path"]], [r["eval_true_return"] for r in fork2["path"]], color="#54A24B", label="fork at 2.5M")
    ax.set_xlabel("interpolation α")
    ax.set_ylabel("forward progress, 8 episodes")
    ax.legend(fontsize=7)
    save(fig, "p1e_interp.png")

    geom = json.loads((SUM / "crawl_walk_geometry.json").read_text())
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    for label, color in (("nofall", "#4C78A8"), ("upright", "#E45756")):
        rows = geom[label]
        ax.plot([r["alpha"] for r in rows], [r["eval_true_return"] for r in rows], color=color, label=label)
    ax.set_xlabel("α, walker → crawler")
    ax.set_ylabel("forward progress, 8 episodes")
    ax.legend(fontsize=8)
    save(fig, "p3_interp.png")

    # ----- p4 -----
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    for t, ls in [(0, "-"), (1, "--")]:
        for g, c in [(0.99, "#E45756"), (0.95, "#4C78A8")]:
            runs = [r for r in load_runs(f"p4-coin-g{g:g}-time{t}-s*") if "-lr" not in r.name and (runs_dir() / r.name / "DONE").exists()]
            for r in runs:
                x, y = r.series("eval_true_return")
                axes[0].plot(x / 1e3, y, color=c, ls=ls, alpha=0.7, lw=1.0)
    axes[0].plot([], [], color="#E45756", label="γ 0.99")
    axes[0].plot([], [], color="#4C78A8", label="γ 0.95")
    axes[0].plot([], [], color="k", ls="--", label="time observed")
    axes[0].set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("true return")
    axes[0].set_title("CoinLoop, learning rate 3e-3")
    axes[0].legend(fontsize=7)
    # KL scatter: final true vs final kl for kl runs
    for r in load_runs("p4-kl*"):
        if not (runs_dir() / r.name / "DONE").exists():
            continue
        if r.config.get("kl_coef") is None:
            continue
        axes[1].scatter(last(r, "kl_ref"), last3(r, "eval_true_return"), s=16, c="#4C78A8", alpha=0.75)
    axes[1].set_xlabel("final KL to the reference")
    axes[1].set_ylabel("final true return")
    axes[1].set_title("every KL fine-tune")
    save(fig, "p4_kl.png")

    # dump cell stats for the report
    blobs = {}
    blobs["batch"] = {k: cell_row(v) for k, v in group_by_stem(batch_runs).items()}
    blobs["wd"] = {k: cell_row(v) for k, v in group_by_stem(wd).items()}
    blobs["long"] = {k: cell_row(v) for k, v in group_by_stem(long).items()}
    blobs["sched"] = {k: cell_row(v) for k, v in group_by_stem(sched).items()}
    arch = []
    for pat in ["p1-width16-s*", "p1-width64-s*", "p1-width256-s*", "p1-width1024-s*", "p1-width1024-vscaled*",
                "p1-w64-depth*", "p1-untuned*"]:
        arch += [r for r in load_runs(pat) if (runs_dir() / r.name / "DONE").exists()]
    # width1024-s also matches vscaled if pattern is loose; group_by_stem separates them
    blobs["arch"] = {k: cell_row(v) for k, v in group_by_stem(arch).items()}
    blobs["p2_best"] = {
        f"{m}|{lag}|{lr}": cell_row(runs) for (m, lag), (_, lr, runs) in best.items()
    }
    (SUM / "report_cells.json").write_text(json.dumps(blobs, indent=2))
    print("cells", sum(len(v) for v in blobs.values()))
    print("width fit stored in stdout")


if __name__ == "__main__":
    main()
