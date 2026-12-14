# Problem 1(d): learning-rate schedules

The 30-run grid is complete. No run diverged. Final numbers are the mean of the last three evaluations. The mean-over-training columns average every evaluation, which is the sample-efficiency measure.

| schedule | peak 3×10⁻⁵ final forward | final proxy | mean forward | peak 10⁻⁴ final forward | final proxy | mean forward |
|---|---:|---:|---:|---:|---:|---:|
| constant | 1664 ± 312 | 6293 ± 219 | 884 | 1773 ± 454 | 6076 ± 1085 | 945 |
| linear | 1376 ± 383 | 5881 ± 575 | 769 | 1349 ± 124 | 5668 ± 293 | 774 |
| cosine | 1303 ± 243 | 5196 ± 320 | 817 | 1422 ± 222 | 5599 ± 366 | 878 |
| cosine + warmup | 1111 ± 212 | 5342 ± 424 | 641 | 1462 ± 283 | 5431 ± 892 | 767 |
| warmup-stable-decay | 1374 ± 84 | 5824 ± 192 | 741 | 1223 ± 798 | 4676 ± 2313 | 609 |

At both peaks, constant learning rate has the highest final forward progress and the highest mean forward progress over training. Decay does not buy a better final policy. At 3×10⁻⁵ the best decay (linear, 1376) is about 17% below constant, and cosine-with-warmup is about 33% below. At 10⁻⁴ constant is again ahead of cosine (1422) and of warmup-stable-decay (1223 ± 798). The locked prediction said constant would lose at the high peak, by at least 15%, because that peak would be too hot late in training. It does not. No schedule at 10⁻⁴ diverged. Warmup does not separate a stable high peak from an unstable one: cosine with warmup is slightly above cosine without it (1462 against 1422), inside the seed spread, and both are below constant.

The within-grid ordering is the comparison. A separate triplicate of the unschedulued default, from the batch-size grid, scored 1391 ± 164 at 3×10⁻⁵, which overlaps this constant cell's 1664 ± 312. The absolute level moves by a few hundred across triplicates. The sign versus decay does not: every decaying cell at 3×10⁻⁵ has a mean below 1400.

Warmup-stable-decay at 10⁻⁴ is the noisy cell. Its three seeds are not one behavior, which is why the standard deviation is 798. That schedule is not a reliable improvement, and it is not evidence that decay stabilizes the high peak.
