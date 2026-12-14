# Assignment 7 extended analysis

The submission PDF is `A7_ASSIGNMENT_REPORT_FINAL.pdf` (19 pages). It carries the grids, the seed lists where a mean is misleading, the diagnostics, and the locked prediction next to the outcome. The lab notes in `experiments/a7_exotic/RESULTS_*.md` are the longer record. The locked predictions are `experiments/a7_exotic/PREDICTIONS_LOCKED.md` and were not edited after the runs. This note is the comparison and what is still not known.

Selection rule, fixed before the sweeps: within a variant, the learning rate with the highest mean final forward progress (mean of the last three `eval_true_return` logs), averaged over three seeds. Diverged runs stay in the average. Ties break toward mean-over-training forward progress, then fewer divergences. Surrogate loss is never the criterion. Proxy return is reported and is not the selector.

Humanoid training never used the true reward. The only true-reward training is the CoinLoop reference in Problem 4, 600 steps, `coin_reward` 0.

## Predictions versus what happened

Locked, then wrong:

- Best learning rate would move by at most one grid step as batch size went from 8 to 128. It moved two steps, 1e-5 to 1e-4, a factor of ten. Steeper than square-root, short of linear.
- Batch 128 would lose by at least 25% to batch 32 at a fixed 5M steps. After each batch had its own learning rate, the tuned means were within about 10% (1391, 1347, 1268). At a shared 3e-5 the large batch did lose, which is the update-count comparison the prediction mixed up with the tuned one.
- Gradient noise scale would end in 20–80. Medians on the default cell were about 500, 460, and 530.
- λ = 0 would be best at every learning rate, and λ ≥ 0.1 would hurt by at least 30%. λ = 0 is best only at 1e-5. At 3e-5, λ = 0.03 wins (1841 against 1391). At 1e-4, no decay is the unstable cell. The product ηλ does not match returns or parameter norms (the 3e-6 cells are 616, 1543, 1879, norms about 10.9, 13.1, 16.0). This is not an equilibration-time excuse: the norms did not meet.
- Constant learning rate would lose at 1e-4, by at least 15%, to cosine or warmup-stable-decay. Constant won both peaks on final return and on the average over training. Nothing in the schedule grid diverged.
- At γ = 0.95, CoinLoop would farm, because that is the stationary optimum. Every seed finished, with and without time. The gap is 0.065 of discounted proxy. The finish policy is the first attractor, and that gap does not pull it out.
- The prescribed reference would be about an 85% goal policy. Three seeds of the 600-step true-reward run score 0.53, 0.38, and 0.47. Greedy scores 0. The KL sweep is fine-tuning that weaker reference.
- "Entropy collapsed before the exit could be tried" as the reason the time-aware agent misses farm-then-finish. At 25,000 steps entropy is about 0.35 while the policy is already farming to timeout.

Locked, then right:

- At γ 0.8 and 0.9 the agent finishes. True return does not fall. That is not hacking.
- At γ 0.99 without time, true return hits 1 within about 5,000 steps and then falls to 0 as the proxy goes to 2.6. That is hacking.
- The time-aware agent at 0.99 does not find 11 coins then the goal. Goal rate 0.
- Annealed entropy and `healthy_reward` 20 do not escape the crawl. No finished escape cell has upright length above 200. The bar was 500.
- Independent policies have a barrier. Forks from a shared checkpoint do not. Holding observation normalization fixed does not remove the independent-seed barrier, which was the pre-registered control. The prediction that most of the dip was the averaged norm is the part that failed.

## What the 20M batch arm changed

A fixed environment-step budget is not a fixed update budget once episodes lengthen. Batch 128 at 20M takes about 84–101k optimizer steps. Batch 32 at 5M takes about 156k. The large batch, with fewer updates and its best rate still at the top of the grid (1e-4), finishes at 3928 ± 378, seeds 4237, 3507, 4041, length about 999. That is the best Humanoid cell in the batch comparison. The seed spread at 3e-5 and 20M is still large: 2114, 3134, 3766.

## Off-policy, including the extensions

The original three-rate grid is complete, including uncorrected lag 0 and full PPO at lag 16 and 1e-4 (221 ± 27, which does not beat 273 ± 56 at 3e-5).

The learning-rate search was extended where the best finished cell sat on the edge:

- One-pass PPO, all lags, to 3e-4. Lag 0 improved to 1179 ± 382 with median update KL about 0.026. Lag 16 improved to 174 ± 15, update KL about 0.028. Lag 4 did not (264 against 270).
- One-pass PPO at lags 0 and 16, to 1e-3. Both got worse: 904 ± 144 and 81 ± 20. The search stops. The peak is interior.
- Plain IS at lag 0, to 3e-4. Collapsed to 96 ± 58 with update KL about 0.56. The best rate stays 1e-4 (524 ± 169).
- IS cap 1 at lag 0, to 3e-4. Seeds 19, 19, and −2. The cap does not make the hotter rate safe.
- Full PPO at lag 4, to 3e-4, because 1e-4 (938 ± 207) beat 3e-5 (851 ± 67). The new cell is 876 ± 190. Not an improvement. Stop.

Uncorrected lag 0 at 3e-5 scores 416 ± 116 with update KL about 0.004. The same estimator at lag 4 and 3e-5 scores about 48 with update KL about 0.05. Small steps do not remove the bias. At 1e-4 the lag-0 uncorrected runs have update KL from 14 to 634.

## Architecture

`fair()` holds last-step KL near 0.02. Depth 8's settled rate is about 9e-6, against 3e-5 at depth 1. Depth 4 loses whether or not that controller runs. Width is flat from 64 (1783 ± 76) to 256 (1823 ± 165). Width 1024 is 2139 ± 563, seeds 2287, 2614, 1518. Value-scaled 1024 is 1986 ± 533. A bigger critic did not buy the third seed.

## Behavior

Renders, greedy, seed 0: walker at 0.5M falls after 132 steps and 1.1 m, arms out. At 2M it stays up for 600 steps and covers 6.8 m. The final policy covers 15.7 m. The crawler in its training environment covers 11.8 m on its side and back. Under the upright rule it is down in 127 steps at −0.2 m. Clips and stills are in `results/a7_exotic/renders/`. The three frames in the report are in `stills/` next to this file.

Continuations, all three seeds, stay walkers after the fall rule is removed (upright lengths 851, 913, 856). The 2M removal also stays a walker (925, 784, 856). The line from walker to crawler is a gap: with falls allowed the midpoint scores 86 against endpoints 1426 and 1125; under the upright rule the mixture is down by one-third of the way. Four random directions at scale 0.1 do not stand the crawler up. That is not a proof of a local maximum.

## CoinLoop KL

At learning rate 3e-3, final KL to the reference as the coefficient goes from 0 to 1 is about 1.27, 1.09, 0.42, 0.08, 0.014, 0.002. True return peaks at coefficient 0.3. Coefficient 0 does not lie on that curve: one seed finishes at KL 1.25 with true return 1, and others farm. Rise-then-fall of true return is reliable for the coefficients that farm, not for every zero-penalty seed.

## Not run, and not claimed

- A sustained entropy bonus on CoinLoop at γ = 0.99 with time, to see if farm-then-finish is an exploration failure. The solver says the policy exists. The runs did not find it. Entropy was not zero.
- An entropy bonus at γ = 0.95 without time, to see if the 0.065 gap is crossable. Not run. The claim that the gap is too small is a reading of the runs that finished, not a second experiment.
- Interpolation uses 7 points and 8 episodes, one eval seed. The collapses (independent seeds, walker-to-crawler) are large compared with that noise. The flat fork paths are too. They are not a 20-episode sweep.
- Random directions are four directions. They rule out a wide nearby escape. They do not prove a local maximum.
- Width 1024's mean is one weak seed away from looking like a clear scaling law. The report states the seeds for that reason.
- A separate constant-schedule triplicate scored 1391 ± 164, against 1664 ± 312 for the schedule-grid constant at the same learning rate. Absolute level moves across triplicates. The sign against decay does not.

Reproduce from `experiments/a7_exotic/orchestrate.py`, `experiments/a7_exotic/run_manifest.jsonl`, and `experiments/a7_exotic/coverage_matrix.json`. Finished metrics are in `results/a7_exotic/runs/<name>/` (`config.json`, `metrics.jsonl`, `DONE`). Checkpoints that were fetched for rendering and interpolation are the `pi_*.pt` files next to those metrics. The rest of the checkpoints are on the Modal volume `volume-rl-alchemy` in environment `cs312-daxton`.
