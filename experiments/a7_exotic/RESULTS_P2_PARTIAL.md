# Problem 2, partial

The original three-rate grid is missing only two cells: full PPO at lags 4 and 16, learning rate 1×10⁻⁴, each with two of three seeds. Everything else below has three seeds. Final forward progress is the mean of the last three evaluations.

One-pass PPO (`epochs_per_batch=1`, clip 0.2), all three learning rates finished:

| lag | 1e-5 | 3e-5 | 1e-4 |
|---:|---:|---:|---:|
| 0 | 40 ± 4 | 296 ± 22 | 842 ± 113 |
| 4 | 37 ± 8 | 193 ± 68 | 270 ± 78 |
| 16 | 31 ± 3 | 82 ± 11 | 140 ± 24 |

The 3×10⁻⁴ extension has finished for one-pass PPO:

| lag | 3e-4 | median update KL |
|---:|---:|---:|
| 0 | 1179 ± 382 | ~0.026 |
| 4 | 264 ± 51 | — |
| 16 | 174 ± 15 | ~0.028 |

At lag 0 the higher rate is better (1179 against 842) and the update KL stays in the suggested band, so a 1×10⁻³ extension is running for lags 0 and 16. Lag 4 did not improve (264 against 270), so it is not extended. Plain importance sampling at lag 0 and 3×10⁻⁴ falls to 96 ± 58 with update KL about 0.56. That search stops at 1×10⁻⁴, which remains its best rate (524 ± 169).

Full PPO (10 passes), the default agent with a stale collector:

| lag | 1e-5 | 3e-5 | 1e-4 |
|---:|---:|---:|---:|
| 0 | 950 ± 21 | 1391 ± 164 | 1186 ± 744 |
| 4 | 647 ± 53 | 851 ± 67 | 2 of 3 seeds |
| 16 | 220 ± 19 | 273 ± 56 | 2 of 3 seeds |

Lag 0 at 3×10⁻⁵ matches the default Humanoid cell from Problem 1(a), 1391 ± 164. Ten passes matter more than the clip by itself: one-pass PPO at its best lag-0 rate reaches 842, and full PPO at the same lag reaches 1391 at a lower learning rate. Lag still hurts the ten-pass agent. At 3×10⁻⁵, lag 16 scores 273 ± 56 against 1391 ± 164 at lag 0.

Uncorrected REINFORCE at lag 0 does learn when the step is small: 36 ± 4 at 1×10⁻⁵, 416 ± 116 at 3×10⁻⁵, and 16 ± 21 at 1×10⁻⁴. The middle cell has update KL about 0.004. The hot cell has update KL from 14 to 634. At lags 4 and 16 the same estimator never leaves the floor: every cell is between 18 and 55. One pass at lag 0 is close to on-policy, so the missing correction is cheap until the learning rate itself makes the step too large. Importance sampling at lag 0 does learn: 39 ± 8, 301 ± 63, 524 ± 169 across the three rates, best again at 1×10⁻⁴. At lag 4 the same estimator peaks at 120 ± 131 (learning rate 3×10⁻⁵). Clipped IS at lag 0, where the three-rate grid is complete, also peaks at 1×10⁻⁴: cap 1 gives 572 ± 323, cap 5 gives 586 ± 228. Those two lag-0 cells, plus plain IS at lag 0, are in the 3×10⁻⁴ extension. Cap 2 at lag 0 is not, because its lower learning rates are unfinished.

Diagnostics, median over training and then over the three seeds:

- Uncorrected, lag 4, learning rate 1×10⁻⁴: `kl_update` ~1800, behavior KL at the start of the update ~5900, gradient norm ~3×10⁴, about 90% of ratios already outside the clip interval. The update is a lurch, not a controlled step. At 3×10⁻⁵ the same lag is calmer (`kl_update` ~0.05) and still scores ~48, so the failure is not only the explosion.
- One-pass PPO at lag 16 and 1×10⁻⁴ keeps `kl_update` ~0.012 and gradient norm ~5. About 34% of samples arrive outside the clip interval, and behavior KL at the start of the update is ~0.025. The optimizer is inside the healthy-KL heuristic while the policy that collected the batch is already a different policy. Clipping stops the lurch. It does not make stale data on-policy.
- Full PPO at lag 0 and 3×10⁻⁵ sits in the suggested band: `kl_update` ~0.022, behavior KL at the start of the update ~0. The same agent at lag 16 and 3×10⁻⁵ has `kl_update` ~0.071 and about 64% of ratios outside the interval before the update.

Clipped importance sampling, now with three seeds at every original learning rate for caps 1 and 5, and for cap 2 at lags 4 and 16. Cap 2 at lag 0 is still missing one seed at 1×10⁻⁵.

| cap | lag | 1e-5 | 3e-5 | 1e-4 |
|---:|---:|---:|---:|---:|
| 1 | 0 | 45 ± 4 | 269 ± 97 | 572 ± 323 |
| 1 | 4 | 32 ± 6 | 145 ± 88 | 57 ± 69 |
| 1 | 16 | 30 ± 2 | 95 ± 97 | 42 ± 7 |
| 2 | 4 | 39 ± 8 | 332 ± 50 | 96 ± 67 |
| 2 | 16 | 35 ± 6 | 50 ± 46 | 57 ± 26 |
| 5 | 0 | 39 ± 8 | 291 ± 75 | 586 ± 228 |
| 5 | 4 | 41 ± 10 | 237 ± 36 | 185 ± 132 |
| 5 | 16 | 32 ± 4 | 58 ± 13 | 55 ± 27 |

At lag 0, caps 1 and 5 both peak at 1×10⁻⁴ and land near plain importance sampling (524 ± 169). The cap barely matters when the collector is the current policy. At lag 4 the best rate moves down to 3×10⁻⁵, and a cap of 1 is worse than a cap of 2 (145 ± 88 against 332 ± 50). A cap of 5 does not beat a cap of 2 (237 ± 36). The hot learning rate with a cap of 1 collapses: seeds finish at 17, 137, and 16. At lag 16 every cap stays near the floor, between about 30 and 95. Truncation does not recover a 16-batch-stale batch. Cap 2 at lag 0 and learning rate 1×10⁻⁴ is 336, 884, and 1171, so the large mean is one seed and not a result to rank on.

What this does not yet support: the missing cap-2 seed at lag 0, a tuned learning rate for full PPO at lags 4 and 16 (one seed short at 1×10⁻⁴), and the 1×10⁻³ one-pass PPO runs. Lag 0 with one pass is the closest these runs get to on-policy; the ten-pass agent reuses the batch and is off-policy after the first pass even at lag 0.
