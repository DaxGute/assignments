"""Build, record, and launch Assignment 7 runs.

Usage:
    uv run python -m experiments.a7.orchestrate dry-run
    uv run python -m experiments.a7.orchestrate launch wave1
    uv run python -m experiments.a7.orchestrate launch forks
    uv run python -m experiments.a7.orchestrate launch continuations
    uv run python -m experiments.a7.orchestrate launch kl
    uv run python -m experiments.a7.orchestrate status

Selection rule, fixed before any sweep is read: within a variant, choose the
learning rate with the highest mean final forward progress (mean of the last
three eval_true_return logs), averaged over seeds. Diverged runs stay in the
average at whatever evals they produced; a variant with no evals scores as
-inf. Ties break toward higher mean-over-training forward progress, then fewer
divergences. Surrogate loss is never a selection criterion. Proxy return is
reported alongside and is not the selector, except where a question is
explicitly about the proxy.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .common import DEFAULT, grid
from .p1_pretraining_intuitions import (
    averaging,
    depth_runs,
    lr_batch_grid,
    lr_wd_grid,
    schedules,
    untuned_size_controls,
    width_runs,
)
from .p2_off_policy import CORRECTIONS, OFF
from .p3_exploration import (
    CHECKPOINTS,
    CRAWL,
    NOISE_LEVELS,
    TRAIN_NOISE_LEVELS,
    WALK,
    local_optimum_runs,
)
from .p4_reward_hacking import COIN, GAMMAS, KL_COEFS, REFERENCE, coinloop
from .launch import launch
from .reinforce import PGConfig

ART = Path(__file__).resolve().parent
RUNS = ART.parents[2] / "results" / "a7_exotic" / "runs"
MANIFEST = ART / "run_manifest.jsonl"
LRS3 = (1e-5, 3e-5, 1e-4)
P4_LRS = (1e-3, 3e-3, 1e-2)
SEEDS = range(3)


def _dump(cfg: PGConfig) -> dict:
    raw = dataclasses.asdict(cfg)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in raw.items()}


def append_manifest(configs, wave: str):
    ART.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    with MANIFEST.open("a") as f:
        for cfg in configs:
            device = "H100" if cfg.device != "cpu" else ("cpu8" if cfg.env_workers > 1 else "cpu2")
            f.write(json.dumps(dict(
                time=now, wave=wave, name=cfg.name(), device=device,
                total_env_steps=cfg.total_env_steps, seed=cfg.seed, lr=cfg.lr,
                status="spawned", config=_dump(cfg),
            )) + "\n")


def p1_fixed_update_budget(seeds=SEEDS):
    """Batch 128 at 20M steps, so the update count matches batch 32 at 5M
    when episode lengths are comparable (steps scale with batch size)."""
    base = replace(DEFAULT, noise_scale_every=10, tags=("p1", "fixed-updates"))
    return [replace(base, run_name=f"p1-b128-steps20m-lr{lr:g}-s{s}", seed=s, lr=lr,
                    batch_episodes=128, total_env_steps=20_000_000)
            for lr in LRS3 for s in seeds]


def p1_slow_ema(seeds=SEEDS):
    """Starter EMA uses decay 0.9. These are the slow averages the pre-training
    comparison actually turns on. 0.9 remains the starter cell."""
    return [replace(DEFAULT, run_name=f"p1-ema{decay:g}-s{s}", seed=s, ema_decay=decay, tags=("p1", "ema"))
            for decay in (0.99, 0.999) for s in seeds]


def p1_wave():
    return (lr_batch_grid() + lr_wd_grid() + schedules() + p1_fixed_update_budget() + p1_slow_ema()
            + width_runs() + width_runs(widths=(1024,), scale_value=True)
            + depth_runs(depths=(2, 4, 8)) + untuned_size_controls()
            + [c for c in averaging() if c.init_from is None])


def p1_forks():
    return [c for c in averaging() if c.init_from is not None]


def p2_wave(seeds=SEEDS):
    """Every correction at every lag, each with its own three-point LR search.
    This supersedes the starter's tune-at-lag-4-then-transfer design."""
    out = []
    for name, kw in CORRECTIONS.items():
        out += grid(replace(OFF, **kw, tags=("p2", name)), f"p2-corr-{name}", seeds,
                    policy_lag=[0, 4, 16], lr=list(LRS3))
    return out


def p2_lr_extend(seeds=SEEDS):
    """One step past 1e-4. Launched only for cells whose finished three-point
    grid had its best forward progress at that edge: one-pass PPO at every
    lag, and plain IS plus IS caps 1 and 5 at lag 0. Uncorrected runs are
    excluded; they already diverge at 1e-4. Cap 2 is excluded because its
    lower learning rates are unfinished."""
    specs = (("ppo", [0, 4, 16]), ("is", [0]), ("is-clip1", [0]), ("is-clip5", [0]))
    out = []
    for name, lags in specs:
        out += grid(replace(OFF, **CORRECTIONS[name], tags=("p2", name, "lr-extend")),
                    f"p2-corr-{name}", seeds, policy_lag=lags, lr=[3e-4])
    return out


def p2_lr_extend_1e3(seeds=SEEDS):
    """One step past 3e-4 for one-pass PPO. At lags 0 and 16 that rate was
    still the best and median update KL stayed near 0.026. Lag 4 did not
    improve, and plain importance sampling at lag 0 already diverged, so
    those are not extended."""
    return grid(replace(OFF, **CORRECTIONS["ppo"], tags=("p2", "ppo", "lr-extend")),
                "p2-corr-ppo", seeds, policy_lag=[0, 16], lr=[1e-3])


def _escape_variants():
    return {
        "ent0.01": dict(entropy_coef=0.01),
        "anneal-ent0.01": dict(entropy_coef=0.01, entropy_coef_end=0.0, entropy_anneal_frac=0.3),
        "logstd0.5": dict(init_log_std=0.5),
        "b128": dict(batch_episodes=128),
        "healthy10": dict(env_kwargs=dict(terminate_when_unhealthy=False, healthy_reward=10.0)),
        "healthy20": dict(env_kwargs=dict(terminate_when_unhealthy=False, healthy_reward=20.0)),
    }


def p3_wave(seeds=SEEDS):
    """Local-optimum pair at the default learning rate, plus a three-point LR
    search for every escape variant and for the crawl baseline. The default-LR
    cells keep the starter's run names. Coverage is swept the same way.
    The starter's lone lr=1e-4 crawl is the high-LR cell of the crawl search,
    named p3-crawl-lr0.0001-s* so it is not confused with a separate intervention.
    """
    configs = list(local_optimum_runs(seeds))
    configs += [replace(CRAWL, run_name=f"p3-crawl-lr{lr:g}-s{s}", seed=s, lr=lr, tags=("p3", "tune-crawl"))
                for lr in (1e-5, 1e-4) for s in seeds]
    for key, kw in _escape_variants().items():
        for lr in LRS3:
            for s in seeds:
                name = f"p3-crawl-{key}-s{s}" if lr == 3e-5 else f"p3-crawl-{key}-lr{lr:g}-s{s}"
                configs.append(replace(CRAWL, run_name=name, seed=s, lr=lr, tags=("p3", "escape", key), **kw))
    evals = tuple((f"noise{n:g}", dict(reset_noise_scale=n)) for n in NOISE_LEVELS)
    for n in TRAIN_NOISE_LEVELS:
        for lr in LRS3:
            for s in seeds:
                name = f"p3-train-noise{n:g}-s{s}" if lr == 3e-5 else f"p3-train-noise{n:g}-lr{lr:g}-s{s}"
                configs.append(replace(
                    WALK, run_name=name, seed=s, lr=lr,
                    env_kwargs=dict(reset_noise_scale=n), extra_evals=evals,
                    tags=("p3", "coverage")))
    return configs


def p3_continuations(seeds=SEEDS):
    from .p3_exploration import continuation_runs
    return continuation_runs(seeds)


def p4_coin_and_ref(seeds=SEEDS):
    configs = list(coinloop(seeds=seeds))
    for lr in (1e-3, 1e-2):
        for g in GAMMAS:
            for t in (False, True):
                for s in seeds:
                    configs.append(replace(
                        COIN, run_name=f"p4-coin-g{g:g}-time{int(t)}-lr{lr:g}-s{s}",
                        seed=s, gamma=g, lr=lr, env_kwargs=dict(time_obs=t), tags=("p4", "coin")))
    configs.append(REFERENCE)
    return configs


def p4_kl(seeds=SEEDS):
    """Fine-tunes. Reference is not included; launch this wave after p4-ref."""
    out = []
    for c in KL_COEFS:
        for lr in P4_LRS:
            for s in seeds:
                name = f"p4-kl{c:g}-s{s}" if lr == 3e-3 else f"p4-kl{c:g}-lr{lr:g}-s{s}"
                out.append(replace(
                    COIN, run_name=name, seed=s, gamma=0.99, lr=lr,
                    init_from=REFERENCE.name(), kl_ref=REFERENCE.name(), kl_coef=c,
                    total_env_steps=200_000, eval_episodes=50, tags=("p4", "kl")))
    return out


WAVES = {
    "wave1": lambda: p1_wave() + p2_wave() + p3_wave() + p4_coin_and_ref(),
    "forks": p1_forks,
    "continuations": p3_continuations,
    "kl": p4_kl,
    "p2-extend": p2_lr_extend,
    "p2-extend-1e3": p2_lr_extend_1e3,
}


def _chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def summarize(configs):
    gpu = [c for c in configs if c.device != "cpu"]
    long = [c for c in configs if c.env_id.startswith("Humanoid") and c.total_env_steps >= 5_000_000]
    print(f"  n={len(configs)}  humanoid_ge_5M={len(long)}  gpu={len(gpu)}  "
          f"other={len(configs) - len(long)}")
    by = {}
    for c in configs:
        key = c.name().split("-s")[0]
        # group coarsely by prefix
        prefix = "-".join(c.name().split("-")[:3])
        by[prefix] = by.get(prefix, 0) + 1
    for k in sorted(by):
        print(f"    {by[k]:4d}  {k}")


def _already_spawned():
    if not MANIFEST.exists():
        return set()
    names = set()
    for line in MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("status") in {"spawned", "finished"}:
            names.add(rec["name"])
    return names


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "dry-run"
    if cmd == "dry-run":
        total = 0
        for name, fn in WAVES.items():
            cfgs = fn()
            print(name)
            summarize(cfgs)
            total += len(cfgs)
            names = [c.name() for c in cfgs]
            if len(names) != len(set(names)):
                raise SystemExit(f"duplicate names in {name}")
        print("total", total)
        return
    if cmd == "launch":
        wave = argv[2]
        cfgs = WAVES[wave]()
        spawned = _already_spawned()
        cfgs = [c for c in cfgs if c.name() not in spawned]
        print(f"launching {wave}")
        summarize(cfgs)
        if not cfgs:
            print("nothing new to spawn")
            return
        # Detach forbids cross-run dependencies. Each wave is dependency-free.
        # Record a chunk only after its spawn returns, so a retry does not
        # skip runs that never left this machine and does not double-spawn
        # runs that did.
        for i, chunk in enumerate(_chunks(cfgs, 40), 1):
            print(f"--- {wave} chunk {i} ({len(chunk)} runs) ---", flush=True)
            launch(chunk, modal=True, detach=True)
            append_manifest(chunk, wave)
        return
    if cmd == "local-p4":
        from .launch import launch as launch_runs
        # DONE files, not the Modal manifest, decide what is already finished.
        cfgs = p4_coin_and_ref() + p4_kl()
        print(f"local p4 configs {len(cfgs)}")
        launch_runs(cfgs, modal=False, workers=int(argv[2]) if len(argv) > 2 else 6)
        return
    if cmd == "status":
        runs = RUNS
        done = list(runs.glob("*/DONE")) if runs.exists() else []
        print(f"local DONE files: {len(done)}")
        return
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)
