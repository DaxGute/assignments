# Problem 1(a), partial: the 5M batch-size grid

Recorded when 27 of 27 fixed-budget runs had `DONE` files. The 20M batch-128 arm, which matches update count, had not finished. Noise-scale values below are from the finished batch-32, learning-rate 3×10⁻⁵ runs. This note does not edit the locked ledger.

Final forward progress, mean ± sample standard deviation over three seeds, mean of the last three evaluations:

| batch | 1e-5 | 3e-5 | 1e-4 |
|---:|---:|---:|---:|
| 8 | 1268 ± 214 | 655 ± 627 | 30 ± 24 |
| 32 | 995 ± 62 | 1391 ± 164 | 1186 ± 744 |
| 128 | 520 ± 19 | 1070 ± 155 | 1347 ± 37 |

No run wrote a divergence flag. The spread is still real. At batch 8 and learning rate 3×10⁻⁵ the three seeds finish at forward progress 345, 1376, and 244. At batch 32 and 1×10⁻⁴ they finish at 1784, 353, and 1422. Median `kl_update` at batch 8 and 1×10⁻⁴ is about 1.06, far above the 0.1 lurching heuristic, and the forward progress is about 30. At the tuned cells the median KL is 0.017 (batch 8, 1×10⁻⁵), 0.022 (batch 32, 3×10⁻⁵), and 0.035 (batch 128, 1×10⁻⁴).

Best learning rate by the pre-registered rule: batch 8 → 1×10⁻⁵, batch 32 → 3×10⁻⁵, batch 128 → 1×10⁻⁴. That is two grid steps, a factor of ten, across a sixteen-fold increase in batch size. The locked prediction said the best rate would move by at most one grid step. That prediction is wrong on this grid. The movement is steeper than square-root scaling (a factor of four) and short of linear scaling (a factor of sixteen).

Tuned final forward progress: batch 32 (1391) ≥ batch 128 (1347) ≥ batch 8 (1268). The three tuned means sit within about 10% of each other. The locked prediction said batch 128 would lose by at least 25% to batch 32 at a fixed 5M steps. That prediction is wrong once each batch has its own learning rate. At a shared learning rate of 3×10⁻⁵ the order is batch 32 (1391), batch 128 (1070), batch 8 (655), which is the update-count story, and it is an untuned comparison.

Gradient noise scale on the default cell stays in the hundreds of episodes. The three medians are about 500, 460, and 530. The locked interval was 20–80 at the end of training. The last logged values were about 275, 350, and 2500. A noise scale of several hundred says batch 128 is still below the critical batch size, which fits the tuned result: batch 128, given a larger learning rate, is not worse.

The 20M-step batch-128 arm is complete. Final forward progress:

| learning rate | 20M, batch 128 | optimizer steps | 5M, batch 128 | 5M, batch 32 |
|---:|---:|---:|---:|---:|
| 1×10⁻⁵ | 1658 ± 164 | ~101,000 | 520 ± 19 | 995 ± 62 |
| 3×10⁻⁵ | 3005 ± 833 | ~85,000 | 1070 ± 155 | 1391 ± 164 |
| 1×10⁻⁴ | 3928 ± 378 | ~84,000 | 1347 ± 37 | 1186 ± 744 |

The 1×10⁻⁴ seeds finish at 4237, 3507, and 4041, with episode length about 999. That is the best cell in the batch comparison, about three times the best 5M result (batch 32 at 3×10⁻⁵, 1391 ± 164), and it uses fewer optimizer steps than that 5M batch-32 run (~156,000). Episode length grew toward the cap, so a 4× environment-step budget produced only about 1.4× as many updates, not 4×. At a fixed 5M steps the tuned batches were within 10%. Given enough environment steps for the large batch to take a comparable number of updates, batch 128 pulls far ahead, and its best learning rate stays at the top of the grid. The seed spread at 3×10⁻⁵ remains large (2114, 3134, 3766).


