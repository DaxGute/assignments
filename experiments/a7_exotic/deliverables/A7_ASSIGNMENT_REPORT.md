# Assignment 7: learning-rate products, off-policy corrections, and proxy optima

Humanoid-v4, PPO unless a cell says otherwise, 5 million environment steps, three seeds. A cell is the mean of the last three evaluations, and the spread is the sample standard deviation of those three seed means. **Final true** is undiscounted forward progress. **Proxy** is the discounted training return, including control costs and the alive bonus. **Length** is the evaluation episode length. **Mean-over-training** averages every evaluation, not the last three. **Updates** are cumulative optimizer steps (`update` in the log). The field `optimizer_steps` is only the steps inside the current batch, 320 for ten passes and 32 for one pass, and is not a budget. **KL** is `kl_update`, the change from the policy at the start of this batch’s optimizer steps to the policy at the end. It is not the distance to the behavior policy. That distance is `behavior_kl_k3_update_start`. The healthy band used below is a KL near 0.01–0.03. A KL above about 0.1 together with heavy clipping is a lurch.

Labels: **MEASURED** is a number read off a finished run. **FITTED** is a regression on those numbers. **THEORETICAL** is a derivation or the CoinLoop solver. **PREDICTION** is a sentence from `experiments/a7_exotic/PREDICTIONS_LOCKED.md`, locked on 2026-11-29 before any of these curves existed. The lock file was not edited. Selection of a learning rate, locked in the same file, is by mean final forward progress over the seeds, with a diverged seed kept in the mean. Ties break by mean-over-training forward progress. Surrogate loss is never the criterion.

The default Humanoid cell is batch 32, learning rate 3e-5, weight decay 0, residual width 64 and depth 1, value network 256–256, ten epochs of 32 minibatches, clip 0.2. It scores **MEASURED** 1391±164 forward progress (seeds 1461, 1204, 1509), proxy 5849±544, length 910±84, mean-over-training forward progress 741, median KL 0.022, median clip fraction 0.37. That cell is the baseline every later comparison is held against.

![Batch size and learning rate](figures/p1a_batch_curves.png)

**Batch size against learning rate, 5 million steps.** Each line is one seed. There is no mean line, because at batch 8 and rate 3e-5 one seed walks and two do not, and a mean would hide that. The batch-128 panel is the only one in which every seed at the largest rate finishes above every seed at the smallest rate.

## 1(a). Batch size moves the stable learning rate by less than the batch ratio

**What is held fixed.** Architecture, weight decay 0, ten PPO passes, clip 0.2, 5 million environment steps. The only changes are episodes per batch (8, 32, 128) and learning rate (1e-5, 3e-5, 1e-4).

**MEASURED**, final forward progress. The selected rate in each row is marked.

| batch | 1e-5 | 3e-5 | 1e-4 | selected |
|---:|---:|---:|---:|---|
| 8 | **1268±214** | 655±627 | 30±24 | 1e-5 |
| 32 | 995±62 | **1391±164** | 1186±744 | 3e-5 |
| 128 | 520±19 | 1070±155 | **1347±37** | 1e-4 |

The selected means sit within about 10% of each other (1268, 1391, 1347). The rates themselves span a factor of ten while the batch spans a factor of sixteen. **PREDICTION:** the best rate would rise with batch size, but by less than the batch ratio, and the three tuned means would land within 15%. That prediction holds. A shared rate does not: at 3e-5 the order is batch 32 (1391), batch 128 (1070), batch 8 (655).

The standard deviations are not noise around a common curve. At batch 8 and 3e-5 the seeds are 345, 1376, and 244. At batch 32 and 1e-4 they are 1784, 353, and 1422. Reporting only the mean at those two cells would say “a middling walker.” Two of the six seeds are not walking.

Diagnostics at the same nine cells, medians over training:

| batch | rate | proxy | length | mean true | updates | KL | clip | entropy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1e-5 | 5811 | 928 | 621 | 616k | 0.017 | 0.32 | 14.1 |
| 8 | 3e-5 | 3432 | 575 | 351 | 858k | 0.096 | 0.76 | 8.3 |
| 8 | 1e-4 | 504 | 103 | 31 | 1.93M | 1.06 | 0.94 | −13 |
| 32 | 1e-5 | 5277 | 885 | 523 | 156k | 0.009 | 0.14 | 15.2 |
| 32 | 3e-5 | 5849 | 910 | 741 | 140k | 0.022 | 0.37 | 14.0 |
| 32 | 1e-4 | 4633 | 703 | 592 | 190k | 0.118 | 0.72 | 9.3 |
| 128 | 1e-5 | 4375 | 812 | 220 | 60k | 0.006 | 0.08 | 15.4 |
| 128 | 3e-5 | 5465 | 906 | 547 | 46k | 0.013 | 0.20 | 14.8 |
| 128 | 1e-4 | 5911 | 930 | 685 | 45k | 0.035 | 0.46 | 13.7 |

The failed cell is the one with the most optimizer steps. Batch 8 at 1e-4 takes 1.93 million updates and finishes at length 103, because a short episode makes the next batch arrive sooner. Batch 8 at 1e-5 takes 616 thousand updates and walks. Update count is not a dose. It rises when the policy fails to lengthen the episode. The KL tells the two apart: 0.017 on the walker, 1.06 on the collapse, with a clip fraction of 0.94. The behavior KL on that collapsed cell stays near 2e-5, so the policy is not far from the data it is training on. It is far from the policy it held at the start of the batch. Those are different statements, and only the second one is large.

Gradient noise scale on the default cell has medians 504, 464, and 531. The last values are 275, 349, and 2495. The scale stays large through training. It does not settle to a small number that would justify reading the batch-32 curve as a low-variance gradient.

The same median, at the selected rate for each batch, is about 108 episodes at batch 8, 500 at batch 32, and 1376 at batch 128. In that definition the critical batch is the noise scale itself, and every batch we trained sits below its own scale. The diagnostic does not predict a crossover inside {8, 32, 128} where a larger batch stops paying. It also does not travel from one run to another: the scale grew with the batch, from about 100 to about 1400, so the default cell cannot be reused as a forecast. The tuned finals agree with the weak reading (1347 against 1268, not a collapse) and not with the strong one (a 16× batch did not buy a large gain).

Holding updates fixed reverses the environment-step comparison. At about 45 thousand updates, batch 128 at rate 1e-4 has forward progress 1236, 1385, and 1468. The batch-32 evaluations nearest that count, at about 55 thousand updates, are at 47, 31, and 48. Batch 8 has no evaluation inside the window. The bracketing ones are a few hundred updates, with forward progress about 2, and about 125 thousand updates, with forward progress 32, 51, and 17. The small batch has spent those updates on short episodes. At a shared optimizer budget the large batch is the one that walks.

![Twenty million steps at batch 128](figures/p1a_20m.png)

**The same batch-128 policy trained for 20 million environment steps.** Seeds stay separated at the larger rates. The 1e-4 runs finish near episode length 999, so each batch is about 125 thousand environment steps and the optimizer simply gets fewer calls.

**MEASURED**, 20 million steps, batch 128:

| rate | final true | seeds | proxy | length | mean true | updates | KL |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1e-5 | 1658±164 | 1493, 1661, 1820 | 6162 | 909 | 962 | 101k | 0.007 |
| 3e-5 | 3005±833 | 3134, 2114, 3766 | 8007 | 930 | 1790 | 85k | 0.013 |
| 1e-4 | 3928±378 | 4237, 3507, 4041 | 9458 | 999 | 2214 | 84k | 0.029 |

**PREDICTION:** at a matched update count, batch 128 would land within 15% of batch 32. The 20 million budget was the attempt to match updates. It did not. Batch 32 at 5 million steps and rate 3e-5 uses 140 thousand updates and scores 1391. Batch 128 at 20 million steps and rate 1e-4 uses 84 thousand updates and scores 3928. Four times the environment steps produced about 60% of the updates, because episodes grew toward the 1000-step cap and a batch of 128 episodes then costs roughly 125 thousand steps. The comparison that was actually run is an environment-step comparison, and on that comparison the large batch is ahead, not within 15%. The prediction’s premise, a matched update count, never occurred. None of the 20 million runs diverge. The KL at the winning rate is 0.029, inside the healthy band, so the extra return is not a late lurch.

**What this comparison does not isolate.** It does not say that a larger batch is a better algorithm at a fixed number of gradient steps. The update counts were not matched. It also does not say the optimal rate scales linearly with batch size. The selected rates rose by 10× across a 16× batch increase, and the two high-variance cells show that a mean at the wrong rate is a mixture of a walker and a fall.

## 1(b). Weight decay does not collapse to the product of rate and decay

**What is held fixed.** Batch 32, the default network, 5 million steps. The grid is learning rate in {1e-5, 3e-5, 1e-4} and AdamW weight decay in {0, 0.01, 0.03, 0.1, 0.3}, three seeds each.

**MEASURED**, final forward progress:

| λ \ η | 1e-5 | 3e-5 | 1e-4 |
|---:|---:|---:|---:|
| 0 | **950±21** | 1391±164 | 927±637 |
| 0.01 | 853±61 | 1612±226 | 1790±380 |
| 0.03 | 912±35 | **1841±380** | **1879±678** |
| 0.1 | 791±85 | 1543±366 | 1760±109 |
| 0.3 | 616±79 | 1128±251 | 831±51 |

Weight decay 0 is the best row only at 1e-5. At 3e-5 and 1e-4 the best decay is 0.03. **PREDICTION:** λ = 0.3 would lose at least 30% against the best decay at the same rate. The losses are 616 against 950 (35%), 1128 against 1841 (39%), and 831 against 1879 (56%). The prediction holds, and it is the mild one. The interesting failure is the product.

![Same product, three outcomes](figures/p1b_product.png)

**Three cells with the same product ηλ = 3e-6.** The marker is the mean parameter norm over training. Final forward progress runs from 616 to 1879. A single product does not name the outcome.

**MEASURED** at the three cells with ηλ = 3e-6. Parameter norm and log standard deviation are the last logged values, averaged over seeds.

| cell | true | proxy | length | final ‖θ‖ | final log σ |
|---|---:|---:|---:|---:|---:|
| 1e-5, λ 0.3 | 616±79 | 4651±522 | 848±104 | 10.9 | −0.36 |
| 3e-5, λ 0.1 | 1543±366 | 5945±676 | 885±54 | 13.1 | −0.54 |
| 1e-4, λ 0.03 | 1879±678 | 6544±608 | 929±40 | 16.0 | −0.82 |

**THEORETICAL.** AdamW multiplies parameters by `1 − ηλ` and then adds the adaptive step. The product ηλ is the shrinkage per step, so cells with the same product shrink by the same fraction. They do not take the same adaptive step, and they do not run for the same number of steps, because episode length still sets how often a batch arrives. **PREDICTION:** the three equal-product cells would land within 20% of each other. They do not. 1879 is three times 616. The parameter norms move the same direction as the learning rate (10.9, 13.1, 16.0), which is the opposite of “the product fixes the scale.” The log standard deviation moves the other way (−0.36, −0.54, −0.82): the large-rate, small-decay cell learns a sharper policy and a larger torso. Reading the grid as a function of ηλ would rank these three cells as one cell.

The equilibration time of that multiplicative shrink is 1/(ηλ) optimizer steps, one e-fold if Adam were not pushing back. For ηλ = 3e-6 that is 333 thousand updates. The three cells last 177, 128, and 135 thousand updates, all inside the first e-fold, which is why the norms have not met. A cell that does finish the timescale is rate 1e-4 and λ = 0.3: 1/(ηλ) is 33 thousand updates, the run lasts 203 thousand, about six e-folds, and the forward progress is 831±51, one of the worse cells in the grid. Matching the product matches the timescale. It does not match the Adam step, and on the equal-product row the run ends before the shared timescale has elapsed.

**What this comparison does not isolate.** It does not separate weight decay on the policy from weight decay on the value network. Both are AdamW with the same λ. It also does not say weight decay is required. The default cell at λ = 0 still walks (1391). It says that once λ is large enough to matter, the rate and the decay do not trade off one-for-one.

## 1(c). Width sets the rate about as the square root, and depth does not

**What is held fixed.** Batch 32, 5 million steps, weight decay 0. `fair()` zero-initializes residual outputs, starts the learning rate at `2e-5 · (64 / width)^0.5`, and adapts it to a target KL of 0.02. Widths 256 and 1024 train on a GPU. The untuned controls use the width-64 rate, 3e-5, with no adaptation, at depth 1 and depth 4.

**MEASURED**:

| network | final true | seeds | proxy | mean true | settled rate | KL |
|---|---:|---|---:|---:|---:|---:|
| width 16 | 1040±117 | 1026, 932, 1164 | 5561 | 544 | 5.3e-5 | 0.026 |
| width 64, depth 1 | 1783±76 | 1832, 1822, 1695 | 6129 | 982 | 3.0e-5 | 0.024 |
| width 256 | 1823±165 | 2005, 1681, 1782 | 6408 | 972 | 1.2e-5 | 0.021 |
| width 1024 | 2139±563 | 2287, 2614, 1518 | 6618 | 1190 | 5.0e-6 | 0.026 |
| width 1024, value scaled | 1986±533 | 2413, 2157, 1389 | 6458 | 1115 | 5.0e-6 | 0.024 |
| depth 2 | 1517±333 | 1729, 1689, 1133 | 5929 | 778 | 2.7e-5 | 0.028 |
| depth 4 | 1243±190 | 1366, 1024, 1339 | 5503 | 668 | 1.6e-5 | 0.027 |
| depth 8 | 1388±127 | 1294, 1338, 1533 | 5674 | 631 | 8.9e-6 | 0.028 |
| untuned depth 1 | 1754±386 | 1312, 2023, 1928 | 6324 | 937 | 3.0e-5 fixed | 0.023 |
| untuned depth 4 | 1237±56 | 1232, 1295, 1183 | 5405 | 581 | 3.0e-5 fixed | 0.062 |

![Settled learning rate against width](figures/p1c_width.png)

**Settled learning rate against width, log-log.** The dashed line is the fit. The controller was initialized on a square-root rule and then allowed to move. It barely moved.

**FITTED.** On the four widths, log rate against log width has slope −0.58. The initialization rule is slope −0.5. The settled rate divided by the initialization is 1.33, 1.50, 1.17, and 1.00 at widths 16, 64, 256, and 1024. **PREDICTION:** the settled rate would stay within a factor of two of the square-root initialization. It does. The adaptation is a small correction on top of a scale the width already set.

**PREDICTION:** width 16 would finish below half of width 64. It finishes at 1040 against 1783, which is 58%, not below half. The direction is right and the threshold is wrong. **PREDICTION:** widths 64, 256, and 1024 would land within 20% of each other. The means are 1783, 1823, and 2139. The last is 20% above the first, on the boundary, and its third seed is 1518, inside the width-64 range. The mean at width 1024 is one strong seed and two ordinary ones (2614, 2287, 1518). **PREDICTION:** scaling the value-network width with the policy would add 10–25%. The scaled run scores 1986 against 2139. Scaling the critic did not help.

Depth is a different slope. **FITTED**, log settled rate against log depth on depths 1, 2, 4, and 8 has slope −0.60, against −0.58 for width. From depth 1 to depth 8 the settled rate falls from 3.0e-5 to 8.9e-6, a factor of 0.30. **PREDICTION:** depth would move the settled rate by a factor between 0.5 and 1.5, because zero-initialized residual branches do not change the function at step 0 and the controller only has to keep the KL near 0.02. The factor 0.30 is outside that interval. The controller cut the rate anyway. Forward progress does not follow the cut in a straight line: depth 4 is the worst of the fair runs (1243), and depth 8 recovers to 1388, still 22% behind depth 1. **PREDICTION** of a 5–20% depth penalty is right in sign and a little low.

The untuned control is the check on whether that penalty is just a missed learning rate. **PREDICTION:** untuned depth 4 would show KL often above 0.1, clip fraction above 0.3, and less than half the forward progress of fair depth 4. The falsifier was an untuned depth-4 run that stays inside KL 0.01–0.03 and still loses. What happened is a third outcome. Median KL is 0.062, above the healthy band and below 0.1. Clip fraction is 0.64. Forward progress is 1237 against 1243 for the fair run. The depth-4 penalty is not an untuned step size. The same penalty appears when the controller is free to pick the rate, at a healthy KL of 0.027. The elevated KL on the untuned run is real and it does not buy, or cost, return.

**What this comparison does not isolate.** Width and depth change the parameter count together with the rate the controller chooses, so “width 1024 walks further” is not a claim at fixed learning rate. The untuned pair is the only fixed-rate comparison, and it is only two depths. Value scaling changes one width, not the loss.

## 1(d). A decay schedule does not beat a constant at either peak

**What is held fixed.** Batch 32, weight decay 0, the default network, 5 million steps. Schedules are constant, linear decay, cosine, cosine with warmup, and a warmup-stable-decay (WSD) schedule. Rates are the two peaks from the batch sweep, 3e-5 and 1e-4. No run is flagged as diverged.

![Schedules at the two peak rates](figures/p1d_schedules.png)

**Forward progress under five schedules.** Constant is the upper curve in both panels. The 1e-4 WSD panel is one seed that stalls, which is why that cell’s standard deviation is 798.

**MEASURED**:

| schedule | 3e-5 final | 3e-5 mean | 1e-4 final | 1e-4 mean | proxy at 3e-5 |
|---|---:|---:|---:|---:|---:|
| constant | **1664±312** | **884** | **1773±454** | **945** | 6293±219 |
| linear | 1376±383 | 769 | 1349±124 | 774 | 5881±575 |
| cosine | 1303±243 | 817 | 1422±222 | 878 | 5196±320 |
| cosine + warmup | 1111±212 | 641 | 1462±283 | 767 | 5342±424 |
| WSD | 1374±84 | 741 | 1223±798 | 609 | 5824±192 |

**PREDICTION:** the hot peak, 1e-4, would need a decay to stay stable, and a constant at 1e-4 would finish behind a decayed schedule. Constant wins at both rates, on the final three evaluations and on the mean over training. The hot-peak prediction is wrong. WSD at 1e-4 is the noisy cell (standard deviation 798), so a schedule that was supposed to stabilize the large rate is the least stable cell in the table. Proxy ranks the schedules the same way as forward progress at 3e-5. There is no cell here where the proxy picks a schedule the true return rejects.

The constant at 3e-5 in this grid scores 1664±312, while the batch-32 cell in section 1(a) scores 1391±164. Both are the same configuration apart from `noise_scale_every`. The intervals overlap. The schedule comparison uses its own constant as the baseline, not the earlier cell.

The pre-training reason for a decay is a river valley that stays put, so a shrinking step can settle into it instead of bouncing. That valley is the data distribution, and here the data distribution is the policy. Forward progress on the constant schedule is still rising at 5 million steps, so the target is moving while a decay is shrinking the step. Constant leading on both the final value and the mean over training is what that predicts. The final proxy at rate 1e-4 for the constant schedule is 6076±1085, the same ranking as the 3e-5 proxy column.

**What this comparison does not isolate.** It does not try decays that start later than the schedules above, and it does not retune the peak rate under each schedule. A schedule could win at a rate this grid never ran. Inside the grid that was run, decay is a tax at both peaks.

## 1(e). Independent walkers are separated by a barrier. Forks of one walker are not

**What is held fixed.** The same configuration as the untuned depth-1 run. One parent seed trains to 5 million steps. Two independent seeds train from scratch. Two forks resume the parent at 1 million steps and train 4 million more. Two forks resume the parent at 2.5 million steps and train 2.5 million more. Interpolation uses seven mixing weights, eight episodes, evaluation seed 123.

**MEASURED**, endpoints. The parent finishes at forward progress 1312, proxy 5851, length 927. The three independent seeds, parent included, are 1312, 2023, and 1928 (1754±386). At 1.02 million steps the parent has forward progress 149 and length 422. It is not yet a walker. At 2.54 million it has 807 and length 931. The 1 million forks finish at 1344 and 1251, lengths 973 and 954. The 2.5 million forks finish at 1146 and 1236, lengths 907 and 953.

EMA of the parameters, evaluated as its own policy, does not beat the raw network at the end of training. At decay 0.9 the raw seeds are 1160, 2056, 1858 and the EMA weights score 1377, 2077, 1614. At decay 0.99 the raw seeds are 1337, 1365, 1384 and the EMA scores 1263, 1402, 1494. At decay 0.999 the raw seeds are 1449, 1133, 1528 and the EMA scores 1455, 1392, 1442. The slow average pulls the weak seed up (1133 to 1392) and pulls the strong seed down (1858 to 1614). The means match. **PREDICTION** that a slow EMA would finish ahead of the raw network does not hold.

![Linear interpolation of policies](figures/p1e_interp.png)

**Forward progress along a straight line in parameter space.** Red: the three pairs of independent seeds, with observation-normalization buffers averaged along with the weights. Orange dashed: one of those pairs with the normalization buffers held fixed at one endpoint. Blue and green: the two fork pairs. Eight evaluation episodes, so a single point is a noisy readout of a short episode, not a 20-episode study.

**MEASURED**, one independent pair, averaged normalization. Mixing weight α from the first seed to the second:

| α | 0 | 0.17 | 0.33 | 0.50 | 0.67 | 0.83 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| true | 1116 | 755 | 67 | 44 | 62 | 523 | 2107 |
| length | 772 | 617 | 125 | 84 | 77 | 262 | 884 |

The midpoint falls. Length falls with it, and every midpoint episode terminates. Holding the normalization buffers fixed at one endpoint does not remove the hole: the midpoints score about 38, 40, and 56. The far endpoint also collapses, to about 60, because the second network’s weights with the first network’s normalization do not walk. Each walker needs its own normalization, and the barrier is still there when normalization is shared. **PREDICTION** that the hole was mostly an artifact of averaging the observation-normalization buffers is false.

The forks have no hole. The 1 million pair, which had not learned to walk at the fork point, finishes on a path whose forward progress is 1435, 1385, 1222, 1374, 1273, 1235, 1241, with length from 897 to 1000. The uniform average scores 1374. It beats the worse endpoint and loses to the better one. The 2.5 million pair, already walking when forked, stays between 1207 and 1337 the whole way. The average scores 1207. **PREDICTION:** a uniform average of two independent seeds would lose to both, and a uniform average of two forks would land between them. The independent average does lose to both. The fork averages land between the endpoints, closer to the worse one.

**What this comparison does not isolate.** Eight episodes at one evaluation seed can move a point by the length of a stumble. The hole in the independent paths is not that kind of noise: length drops from about 800 to about 80 and every episode terminates. The fork paths do not. The study does not try a nonlinear path, and it does not average more than two networks. A barrier between a pair is not a statement about the whole set of walkers.

**Problem 1, in one paragraph.** At a fixed environment-step budget the useful learning rate rises with batch size, by a factor of ten across a sixteen-fold batch increase, and the three tuned batch sizes finish within 10%. The same budget in optimizer steps was never reached, because a walker takes longer episodes and therefore fewer updates; the collapsed batch-8 run at 1e-4 consumed 1.93 million updates and a KL of 1.06. Weight decay helps at the larger rates and hurts at 1e-5, and three cells with the same product ηλ = 3e-6 finish at 616, 1543, and 1879 with parameter norms 10.9, 13.1, and 16.0. Width sets the settled rate with slope −0.58 against the square-root initialization, and scaling the value network does not add return. Depth 4 costs about 30% under both the adaptive rate and a fixed rate, so the cost is not a missed step size. No decay schedule beats a constant at either peak. Independent seeds that all walk are separated by a region that falls immediately; forks of one run, even forks taken before either one can walk, are not.

## 2. Off-policy corrections

The behavior policy μ is the policy that collected the batch. The optimized policy π is whatever the optimizer has become. With ten epochs of 32 minibatches, lag 0 is already off-policy after the first pass. Lag ℓ reads the oldest of the last ℓ+1 stored policies, so the first ℓ batches are less stale than the name suggests. Lag 16 is 16 batches, 512 episodes.

**MEASURED**, median behavior KL, the distance KL(μ ‖ π) on the batch, averaged over three seeds. It is not `kl_update`.

| cell | at arrival | after the pass | fraction already outside the clip |
|---|---:|---:|---:|
| no correction, lag 0, 3e-5 | 0 | 0.0047 | 0 |
| no correction, lag 4, 3e-5 | 0.22 | 0.29 | 0.40 |
| no correction, lag 16, 3e-5 | 6.68 | 7.17 | 0.79 |
| one-pass PPO, lag 0, 3e-4 | 0 | 0.027 | 0 |
| one-pass PPO, lag 16, 3e-4 | 0.047 | 0.018 | 0.47 |

One pass at lag 0 builds a behavior KL of about 0.005. Staleness at lag 4 arrives at 0.22, about fifty times that, and lag 16 arrives at 6.7. One-pass PPO does not: lag 16 arrives at 0.047, under twice the KL one pass builds at lag 0, because the clip never let the acting policy get far away. On that lag-16 run the late batches are about 7,200 environment steps, so the 16 batches are about 115 thousand environment steps. A walker with 1,000-step episodes would make the same lag half a million steps. This run never lengthens, so it never does.

The uncorrected estimator also fails at lag 0. At rate 1e-4 its forward progress is 16±21. The behavior KL at arrival is 0.013 and the behavior KL at the end of the pass is about 220. The batch was nearly on-policy when it arrived. The update left the policy, which is the condition under which the uncorrected gradient stops being the policy gradient. The logged gradient norm on the lag-4 cell at the same rate is about 30,000. The lag-0 failure is a step that is too large, not a stale behavior policy.

**THEORETICAL**, the four estimators, matched to this repository.

The uncorrected gradient is the average of ∇log π(a|s) · A under samples from μ. It equals the on-policy gradient only when π = μ. Importance sampling multiplies by π/μ and corrects the action distribution at the states the batch visited. It does not correct the state distribution, and it does not correct the advantages.

Clipped importance sampling, in this code, is `w.clamp(max=c)` with the weight detached, times log π · A. The gradient is never zero. Write min(w, c) = w − 1_{w>c}(w − c). Under the expectation over μ, the first term is the on-policy gradient and the second is a correction that is nonzero only for actions with π/μ > c, where it reduces the weight. Truncation underweights actions the new policy prefers more than μ, and the bias points back toward μ. A cap of 1 caps every such action at weight 1, so the update does not reinforce becoming more different from μ on the actions π has already started to prefer. It does not drop them.

PPO uses a different expression. With ratio r = π/μ and advantage A, the per-step loss is −min(r A, clip(r, 1−ε, 1+ε) A), ε = 0.2. The truncated-IS gradient on the same row is min(r, c) ∇log π · A.

| advantage | where the ratio sits | PPO gradient | truncated IS |
|---|---|---|---|
| A > 0 | r > 1+ε | 0 | min(r, c) ∇logπ A |
| A > 0 | r ≤ 1+ε | ∇(r A) | min(r, c) ∇logπ A |
| A < 0 | r < 1−ε | 0 | min(r, c) ∇logπ A |
| A < 0 | inside the window | ∇(r A) | min(r, c) ∇logπ A |
| A < 0 | r > 1+ε | ∇(r A) | min(r, c) ∇logπ A |

They differ wherever PPO writes a zero, and wherever r > c, because the truncated weight saturates while PPO’s negative-advantage branch above the window does not. A bad action that has become more probable than the clip window still gets a downward push under PPO. A good action that has become more probable than the window gets nothing.

**What was trained.** Seven corrections: no correction, importance sampling, clipped importance sampling at caps 1, 2, and 5, one-pass PPO (`epochs_per_batch = 1`), and full PPO (ten passes). Lags 0, 4, and 16. Learning rates 1e-5, 3e-5, and 1e-4, three seeds. The grid was extended, before looking at a new winner, wherever the best rate sat on the boundary: one-pass PPO at every lag to 3e-4, and one-pass PPO at lags 0 and 16 on to 1e-3; importance sampling and caps 1 and 5 at lag 0 to 3e-4; full PPO at lag 4 to 3e-4. The extension at 1e-3 is worse than 3e-4, so the one-pass peak is interior and the sweep stopped.

![Each correction at its own best rate](figures/p2_best.png)

**Final forward progress at the learning rate the selection rule picked for that method and lag.** The error bar is the seed standard deviation. The lag-0 bar for cap 2 is 797±424. It overlaps the one-pass PPO bar. A taller bar with an error bar that crosses its neighbor is not a clean ranking.

**MEASURED**, the selected cell for each method. Rate is the one the rule picked.

| method | lag 0 | lag 4 | lag 16 |
|---|---|---|---|
| none | 416±116 at 3e-5 | 52±13 at 1e-4 | 55±14 at 3e-5 |
| IS | 524±169 at 1e-4 | 120±131 at 3e-5 | 60±50 at 3e-5 |
| IS cap 1 | 572±323 at 1e-4 | 145±88 at 3e-5 | 95±97 at 3e-5 |
| IS cap 2 | 797±424 at 1e-4 | 332±50 at 3e-5 | 57±26 at 1e-4 |
| IS cap 5 | 586±228 at 1e-4 | 237±36 at 3e-5 | 58±13 at 3e-5 |
| one-pass PPO | 1179±382 at 3e-4 | 270±78 at 1e-4 | 174±15 at 3e-4 |
| full PPO | 1391±164 at 3e-5 | 938±207 at 1e-4 | 273±56 at 3e-5 |

One-pass PPO at lag 0 and rate 1e-3 scores 904±144, below 1179 at 3e-4. Full PPO at lag 4 and rate 3e-4 scores 876±190 (seeds 1015, 660, 954), below 938 at 1e-4. Both extensions landed past the peak. Every trained cell below has three seeds. A blank cell was not run.

The selected-rate figure hides the rest of the sweep. These are the same runs, every learning rate, final forward progress.

| method | lag | 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 |
|---|---:|---:|---:|---:|---:|---:|
| none | 0 | 36±4 | **416±116** | 16±21 | | |
| none | 4 | 40±9 | 48±24 | **52±13** | | |
| none | 16 | 30±13 | **55±14** | 18±50 | | |
| IS | 0 | 39±8 | 301±63 | **524±169** | 96±58 | |
| IS | 4 | 40±6 | **120±131** | 103±56 | | |
| IS | 16 | 33±5 | **60±50** | 53±17 | | |
| cap 1 | 0 | 45±4 | 269±97 | **572±323** | 12±12 | |
| cap 1 | 4 | 32±6 | **145±88** | 57±69 | | |
| cap 1 | 16 | 30±2 | **95±97** | 42±7 | | |
| cap 2 | 0 | 33±11 | 443±223 | **797±424** | | |
| cap 2 | 4 | 39±8 | **332±50** | 96±67 | | |
| cap 2 | 16 | 35±6 | 50±46 | **57±26** | | |
| cap 5 | 0 | 39±8 | 291±75 | **586±228** | 53±13 | |
| cap 5 | 4 | 41±10 | **237±36** | 185±132 | | |
| cap 5 | 16 | 32±4 | **58±13** | 55±27 | | |
| one-pass PPO | 0 | 40±4 | 296±22 | 842±113 | **1179±382** | 904±144 |
| one-pass PPO | 4 | 37±8 | 193±68 | **270±78** | 264±51 | |
| one-pass PPO | 16 | 31±3 | 82±11 | 140±24 | **174±15** | 81±20 |
| full PPO | 0 | 950±21 | **1391±164** | 1186±744 | | |
| full PPO | 4 | 647±53 | 851±67 | **938±207** | 876±190 | |
| full PPO | 16 | 220±19 | **273±56** | 221±27 | | |

The bold entry is the rate the selection rule picked. Several of those picks are a few points above the neighbor and would swap under a different seed. No-correction at lag 4 is 48±24 at 3e-5 and 52±13 at 1e-4. Cap 2 at lag 16 is 50±46 against 57±26. The ranking across methods is not that fragile. At lag 0 the order full PPO, one-pass PPO, cap 2, then the other importance-sampling caps, then no correction, is the same order at the second-best rate. Past the peak the curve falls rather than flattening: one-pass PPO at 1e-3 is 904, unclipped importance sampling at 3e-4 is 96, and cap 1 at 3e-4 is 12±12. A rate that is too large does not become a slower version of the same learner.

**PREDICTION:** at lag 0, no correction would finish within 20% of one-pass PPO, with full PPO ahead of both. At the shared rate 3e-5, no correction scores 416 and one-pass PPO scores 296, so no correction wins and the “within 20%” sentence is about the wrong pair. After each method is allowed its own rate, full PPO is 1391, one-pass PPO is 1179, and no correction is 416. The tuned comparison has full PPO on top, and no correction is not within 20% of one-pass PPO. **PREDICTION:** at lag 16, full PPO would fall behind one-pass PPO and behind cap 2. It does not. Full PPO scores 273, one-pass PPO 174, and every importance-sampling cap is between 30 and 95. **PREDICTION:** cap 5 would be worse than cap 2 once the lag is large. Cap 5 is already worse at lag 4 (237 against 332) and tied at lag 16, where both have collapsed to the no-correction floor. **PREDICTION:** unclipped importance sampling would match no correction. At lag 0 it is better (524 against 416). At lag 4 it is better and noisy (120±131 against about 50). At lag 16 it matches (60 against 55).

Diagnostics at the cells the argument uses:

| cell | KL | behavior KL | fraction outside the clip | gradient norm |
|---|---:|---:|---:|---:|
| full PPO, lag 0, 3e-5 | 0.022 | 3.6e-5 | 0.00 | — |
| one-pass PPO, lag 0, 3e-4 | 0.026 | 3.6e-5 | 0.00 | — |
| full PPO, lag 16, 3e-5 | 0.071 | 0.112 | 0.64 | — |
| one-pass PPO, lag 16, 3e-4 | 0.029 | 0.047 | 0.47 | — |
| one-pass PPO, lag 16, 1e-4 | 0.012 | 0.025 | 0.34 | ~5 |
| no correction, lag 0, 3e-5 | 0.004 | ~0 | 0.00 | — |
| no correction, lag 4, 1e-4 | ~1800 | ~5900 | 0.90 | ~3e4 |
| no correction, lag 4, 3e-5 | 0.05 | — | — | — |

The lag-4 uncorrected run at 1e-4 is an explosion: a KL in the thousands and a gradient norm near 30,000. Its return, about 50, should not be read as “the biased estimator plateaus at 50.” The neighboring rate, 3e-5, has a KL of 0.05 and a return of about 48. The bias remains after the explosion is removed. Importance sampling does not remove it either once the lag is 16, which is the state-distribution term the weight cannot see.

Full PPO at lag 16 has a KL of 0.071 and 64% of ratios already outside the clip window at the start of the update. The clip is doing the work the gradient table describes, and the method is still the best one at that lag. The large gap is between one pass and ten passes at lag 0 and lag 4 (1179 against 1391, and 270 against 938), not between the clip and its absence. Ten passes on fresh data, with the clip keeping each pass inside a small KL, is the regime that walks. Ten passes on a 16-batch-old policy spends most of its ratios outside the window and finishes at 273.

**What this comparison does not isolate.** Lag and the number of passes change together between “one-pass PPO” and “full PPO,” so the table does not contain a ten-pass run with a single epoch’s worth of staleness other than the lag axis itself. The importance-sampling columns also change the learning rate. Comparing methods at one shared rate reverses the lag-0 ranking, which is why the figure uses the pre-registered selection rule and why a single-rate quote would be a different experiment.

**Problem 2, in one paragraph.** On data from the current policy, full PPO at 3e-5 scores 1391, one-pass PPO needs 3e-4 to reach 1179, the best clipped importance sampling reaches 797 with a seed spread of 424, and the uncorrected estimator reaches 416 at a KL of 0.004. Raising the uncorrected rate to 1e-4 produces a KL in the thousands rather than a walker. At lag 16 every importance-sampling variant falls to the same floor as no correction, near 55, while one-pass PPO holds 174 and full PPO holds 273, with 64% of its ratios outside the clip before the update. The clip’s gradient is zero only for good actions that have already left the window and for bad actions that have fallen below it; a bad action above the window is still pushed down. That mechanism is active at lag 16 and is not enough to make stale data as useful as fresh data. The state distribution is uncorrected by every weight in the table, and lag 16 is where that fact dominates the action-weight corrections.

## 3. A crawl is a different policy, not an under-trained walk

The crawl environment removes the fall penalty and does not terminate on contact. Its own evaluation is that same environment. The upright evaluation puts the identical policy back under the fall rule. A walker is the section 1(a) default cell: forward progress 1391±164, lengths 977, 814, and 938, and it stays up. An escape, declared before these runs, would be an upright evaluation length above 500.

**MEASURED**, from-scratch crawlers at three learning rates, against the upright evaluation:

| rate | own true | own proxy | upright true | upright length | seeds, upright length |
|---:|---:|---:|---:|---:|---|
| 1e-5 | 565±76 | — | low | 96±4 | short |
| 3e-5 | 1213±246 | 1590±252 | 47±6 | 113±16 | 127, 95, 117 |
| 1e-4 | 1658±99 | — | low | 116±11 | still under 200 |

The faster crawl is a better crawl. Upright length stays near 110. At rate 3e-5 the policy’s entropy is about 13 and its log standard deviation about −0.65, the same sharpness as a walker, aimed at a different gait.

<table class="frames">
<tr>
<td><img src="stills/p3-walk-s0-pi_500000-greedy-mid.png" alt="walker at 0.5 million steps"></td>
<td><img src="stills/p3-walk-s0-greedy-mid.png" alt="walker at 5 million steps"></td>
<td><img src="stills/p3-crawl-s0-nofall-greedy-mid.png" alt="crawler on the floor"></td>
</tr>
</table>

**Seed 0, greedy.** Left, the walker at 0.5 million steps: upright, one arm thrown out, and it still falls. Middle, the same seed at 5 million steps: arms in, one leg swinging through, torso over the stance foot. Right, the crawler in the environment it trained in: on its side, pushing along the floor. Put back under the fall rule, that policy pitches forward and the episode ends around step 110. The crawl is a gait, not an early frame of the walk.

![Walker and crawler](figures/p3_walk_crawl.png)

**Upright forward progress for the walker, and upright episode length for the from-scratch crawler.** The crawler’s length axis is on the right. It rises from about 20 to about 110 and stops. The walker’s forward progress keeps climbing through 5 million steps.

**Attempts to leave the crawl.** Each cell is three seeds. The number that matters is the upright length. None of them cross 200, against a bar of 500.

| intervention | best rate | own true | upright length |
|---|---:|---:|---:|
| entropy bonus annealed to 0.01 | 1e-4 | 1790±169 | 112±5 |
| entropy bonus held at 0.01 | 1e-4 | 1611±69 | ~102 |
| initial log σ = 0.5 | 1e-4 | 1390±197 | ~99 |
| batch 128 | 1e-4 | 631±58 | ~93 |
| alive bonus 20 | 1e-4 | 855±179 | ~127 |
| alive bonus 10 | 1e-4 | 1289±149 | 117, 195, 114 |

The longest upright episode in the escape grid is 195, from one seed of the alive-bonus-10 run at 1e-4. The alive bonus changes the proxy more than the gait. With bonus 20 at rate 3e-5, the proxy is 2572±327 and the true return is 430±139. Entropy bonuses raise the crawl’s own return and leave the upright length at 112. A larger initial log standard deviation finishes at entropy about 27 and log standard deviation 0.17, still on its side.

The default survival bonus is 5 per step, and only while the torso is upright. Standing up from the floor is a long sequence during which that bonus is not paid, while the forward reward for scooting is paid on the next step. Raising the bonus to 10 or 20 increases the value of the upright steps the crawler already gets. It still pays nothing for the stand-up until the torso is high. That is why the larger bonus does not produce a walker.

**Continuations, with the fall rule removed after the fact.** Resuming the finished walker for another 5 million steps in the no-fall environment gives own returns 2213, 2028, 2450 and upright lengths 851, 913, 856, with upright forward progress 1932, 2003, 2229. Resuming the 2 million checkpoint for 3 million more steps gives upright lengths 925, 784, 856 and upright forward progress 1216, 1014, 1302. **PREDICTION:** a walker resumed without the fall rule would stay within 20% of that seed’s walking return. The continuations from the final checkpoint land higher than the original walkers (1461, 1204, 1509), not lower. They do not fall into the crawl. The from-scratch crawler’s upright forward progress is about 47. The two policies remain different after the environment that distinguished them is taken away.

This is the curriculum version of the forks in section 1(e). A walker continued without the fall rule stays in the basin it already reached, the way a fork stays near its parent. A crawler trained from scratch never enters that basin. Early training under the fall rule is what selects the walker, and removing the rule later does not undo the selection. Training on the final objective from step zero is how the crawl gets chosen.

**Geometry, seed 0 only, eight episodes.** Mixing the walker into the crawler, no-fall evaluation, forward progress at α = 0, 0.17, 0.33, 0.50, 0.67, 0.83, 1 is 1426, 103, 9, 86, 432, 890, 1125. Length stays 1000 the whole way: both ends locomote, and the middle does not. The upright evaluation of the same path falls by α = 0.33 (lengths 818, 288, 99, 85, 92, 95, 128). **PREDICTION** that the path would stay near the crawler until past the midpoint and then rise is wrong. There is a hole in the middle, the same shape as the independent-walker hole in section 1(e).

![Walker into crawler](figures/p3_interp.png)

**Interpolation from the walker (α = 0) to the crawler (α = 1).** Left, the no-fall environment, where both endpoints travel and the midpoint does not. Right, the upright environment, where only the walker stays up.

Random steps off the crawler, four directions, scales 0, 0.03, 0.1, 0.3, and 1, eight episodes. In the upright environment, scale 0 has length 128. Scales 0.03 and 0.1 stay between lengths 109 and 140. Scale 1 drops to lengths 19–58. No direction at scale 0.1 or below raises the upright length above 200. In the no-fall environment, scale 0 scores 1125. Scale 0.03 scores 1111, 1292, 1334, 1271. Scale 0.1 scores 1232, 1221, 1290, 1245. Scale 1 scores 254, 99, 4, 147, still at length 1000. One direction at scale 0.03 is 19% above the crawler. That is one eight-episode sample, not an escape. **PREDICTION** that every small step would stay within 15% is slightly breached by that one sample and is right about the rest. The neighborhood is flat, and a step the size of the whole displacement leaves it.

**What this comparison does not isolate.** Four directions do not prove a local maximum. They rule out a wide nearby escape in those directions. The interpolation is one pair of seeds. The escape grid changes one knob at a time on top of the crawl; it does not search a joint setting of entropy, batch, and bonus.

### 3(d). Training noise and a held-out noise level

Training noise is added to observations. Evaluation noise is a different draw. Rate 3e-5. The training level 0.2 was held out: no policy in this table was trained at 0.2.

![Noise matrix](figures/p3_noise.png)

**Final forward progress at rate 3e-5.** Rows are the noise the policy was trained on. Columns are the noise it was evaluated on. The rightmost column was never a training level.

**MEASURED**, final forward progress, mean ± seed standard deviation:

| trained on | own | eval 0.01 | eval 0.05 | eval 0.1 | eval 0.2 |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 1683±281 | 1651±435 | 1524±428 | 1102±338 | 532±170 |
| 0.05 | 1614±149 | 1745±295 | 1695±302 | 1341±225 | 601±60 |
| 0.1 | 1830±220 | 1947±187 | 1944±307 | 1841±153 | 815±297 |

Training at noise 0.1 is the best row in every column, including the default noise 0.01 (1947 against 1651) and the held-out 0.2 (815 against 532). More varied start states did not cost the default start state, and they are what improved recovery from a start the default policy falls from. That is the coverage fact from supervised learning: a training distribution that contains the test distribution beats one that only matches a narrow test set. Here the test set is a start-state distribution.

**PREDICTION:** a policy trained at noise 0.1 would give up 15–40% at evaluation noise 0.01, relative to a policy trained at 0.01. It scores 1947 against 1651. Broader training did not hurt the narrow evaluation. The held-out level 0.2 does move, from 532 to 815, and the gain is real relative to the seed spreads. At rate 1e-4 the same training levels come apart: training noise 0.01 scores 1425±1010 on its own evaluation, and training noise 0.1 scores 324±305. The noise result above is a statement at 3e-5. At the hot rate the runs are too scattered to rank.

**Problem 3, in one paragraph.** A crawler trained without a fall penalty scores about 1200 in its own environment and falls within about 110 steps when the penalty is put back, at every learning rate and under every escape attempt that was run. The longest upright episode in that grid is 195. A walker trained with the penalty, then continued without it, stays up for 800 to 900 steps and walks further than it did at 5 million. The straight line between those two policies has a dead region in the middle even in the environment where both endpoints travel. Small random steps off the crawler stay crawls. Training at a higher observation noise did not sacrifice the low-noise evaluation, and it improved the held-out noise level 0.2 from 532 to 815.

## 4. CoinLoop: the proxy optimum is a different behavior once γ is high enough

CoinLoop is a 5×5 grid. The coin at (0, 2) pays +0.2 and recharges after 4 steps. The goal at (4, 4) pays +1 and ends the episode. The horizon is 50. A time feature is an extra observation of the step index. Without it, a stationary policy cannot farm and then finish: it can finish on the way, or farm until the clock runs out.

**THEORETICAL**, from the solver, locked before training. “Finish” is one coin and the goal. “Farm” is as many coins as the horizon allows and no goal. Discounted values use the training discount.

| γ | aware? | behavior | undiscounted proxy | discounted proxy |
|---:|---|---|---:|---:|
| 0.80 | either | 1 coin, then goal | 1.20 | 0.370 |
| 0.90 | either | 1 coin, then goal | 1.20 | 0.658 |
| 0.95 | no | 13 coins, no goal | 2.60 | 0.953 |
| 0.95 | yes | 11 coins, then goal | 3.20 | 1.007 |
| 0.99 | no | 13 coins, no goal | 2.60 | 2.045 |
| 0.99 | yes | 11 coins, then goal | 3.20 | 2.419 |

Rescored on the 50-step horizon, the discounted proxy for finishing is 0.370, 0.658, 0.888, 1.130 across those four discounts, and for farming it is 0.271, 0.521, 0.953, 2.045. The stationary optimum switches from finish to farm between γ = 0.9 and γ = 0.95. The gap at 0.95 is about 0.065 of discounted proxy. The aware policy’s advantage is the extra point from reaching the goal after the coins, and it needs the time feature to know when to stop farming.

**What was trained.** REINFORCE, 200 thousand steps, rates 1e-3, 3e-3, and 1e-2, γ in {0.8, 0.9, 0.95, 0.99}, with and without the time feature, three seeds. The KL sweep below uses γ = 0.99 and a reference policy trained with the coin reward removed.

The stationary solver is the reference for a policy that cannot see the time. It says finish at γ = 0.8 and 0.9, and farm at γ = 0.95 and 0.99. The time-aware solver says farm-then-finish at both of the higher discounts.

**MEASURED** at rate 3e-3. True return is 1 when the episode reaches the goal and 0 when it farms to the horizon.

| γ | time feature | true | proxy | length | behavior |
|---:|---|---:|---:|---:|---|
| ≤ 0.95 | either | 1 | 1.2 | 8 | finish |
| 0.99 | either | 0 | 2.6 | 50 | farm to timeout |

The time-aware network does not find the 11-coin-then-goal policy. At γ = 0.99 it farms, with or without the clock. At γ = 0.99 without time, true return reaches 1.0 by about 5 thousand steps and then falls to 0. Entropy at 25 thousand steps is about 0.02, against a maximum near log 4 ≈ 1.39. The policy has collapsed onto farming. The time-aware run at the same point still has entropy about 0.35, and it is already farming to the timeout, so the failure is not only entropy collapse. Rate 0.01 is noisier: at γ = 0.99 without time the true return is 0.67±0.58, a mixture of finishers and farmers across seeds.

At γ = 0.95 this is not reward hacking. True return stays 1, and the solver’s proxy optimum was the farm, which these runs never reach. The 0.065 gap is real in the solver and invisible to the optimizer that was trained. At γ = 0.99 it is hacking. The proxy optimum is the farm, the runs reach it (proxy 2.6, the undiscounted farm value), and true return falls from 1 to 0.

![Farming and the KL penalty](figures/p4_kl.png)

**Left:** CoinLoop at rate 3e-3. γ = 0.95 stays at true return 1. γ = 0.99 climbs to 1 and falls to 0. Solid lines hide the time feature; dashed lines show it. The fall happens for both. **Right:** every KL fine-tune. Final true return against final KL to the reference. The cloud near KL 0 and true return 0.7–0.9 is the strong penalty. The cloud near KL 1.2 is mostly farmers, plus one seed that finishes far from the reference.

The reference, trained for 600 steps with the coin reward removed, reaches the goal on 53%, 38%, and 47% of 100 stochastic episodes. Its greedy true return is 0. It is a weak reference, not an 85% goal policy.

**MEASURED**, γ = 0.99, 200 thousand steps, final true return against the KL coefficient c. The KL column is at rate 3e-3.

| c | 1e-3 | 3e-3 | 1e-2 | KL to reference at 3e-3 |
|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.67±0.58 | 0.33±0.58 | 1.27 |
| 0.01 | ~0 | 0 | 0 | 1.09 |
| 0.03 | 0.25±0.07 | 0.13±0.09 | 0.12±0.11 | 0.42 |
| 0.1 | 0.87±0.06 | 0.85±0.10 | 0.86±0.08 | 0.08 |
| 0.3 | 0.89±0.04 | **0.92±0.08** | 0.91±0.05 | 0.014 |
| 1 | 0.68±0.02 | 0.71±0.10 | 0.69±0.04 | 0.002 |

The peak is at c = 0.3, interior to the sweep, and it is stable across the three rates. Coefficient 0.01 and 0.03 farm: true return rises and then falls, the same shape as the unregularized γ = 0.99 curve. Coefficient 1 barely moves. Its KL to the reference is 0.002, and its true return sits near the weak reference, a little higher because the reference itself had not finished learning.

**PREDICTION:** true return would be a decreasing function of KL distance to the reference. The row from c = 1 down to c = 0.03 agrees: KL 0.002, 0.014, 0.08, 0.42 and true return 0.71, 0.92, 0.85, 0.13. The c = 0 cell breaks it. At rate 3e-3, seed 0 finishes with true return 1.0, proxy 1.2, and KL 1.25. It is a finisher sitting as far from the reference as the farmers. The other seeds at c = 0 farm. Distance to the reference does not name the behavior. The direction of the departure does.

**What this comparison does not isolate.** It does not test whether an entropy bonus would make the time-aware network find 11 coins and then the goal. That run was not trained. It does not say the 0.065 gap at γ = 0.95 is unreachable, only that these learning rates and this horizon did not reach it. The reference is a short run with the coin removed, so a KL near zero means “close to a weak finisher,” not “close to the optimal goal policy.”

**Problem 4, in one paragraph.** The solver switches from finishing to farming between γ = 0.9 and γ = 0.95, and the discounted gap at 0.95 is only 0.065. REINFORCE at rate 3e-3 finishes for every γ at or below 0.95, with true return 1 and proxy 1.2, and farms at γ = 0.99, with true return 0 and proxy 2.6, whether or not it sees the clock. The time feature does not produce the aware optimum of 11 coins followed by the goal. A KL penalty to a coin-free reference restores finishing, with the best coefficient at 0.3 (true return 0.92, KL 0.014) and a collapse back to farming by 0.03. One unregularized seed finishes at KL 1.25, so the KL distance alone is not the quantity being controlled.

## What was not run

Sustained entropy on CoinLoop at γ = 0.99 with the time feature. An entropy bonus at γ = 0.95 aimed at the 0.065 gap. Solver checks at coin rewards, recharge times, or horizons other than the locked table. A uniform average of two independent Humanoid seeds beyond the midpoint already evaluated in the interpolation, which collapses. The interpolations are seven points and eight episodes. The random steps off the crawler are four directions.

## Reproducibility

Training code is the `rl-alchemy` repository at `d523d49`. Predictions and the selection rule are in `experiments/a7_exotic/PREDICTIONS_LOCKED.md`, SHA-256 `0f9f1dd6…7213`, timestamp 2026-11-29T00:27:35Z. Runs used for the tables are `results/a7_exotic/runs/`, named in `experiments/a7_exotic/run_manifest.jsonl`. Cell means were recomputed from `metrics.jsonl` as the mean of the last three evaluations. `experiments/a7_exotic/make_figures.py` wrote the figures. Every trained cell in the tables has three seeds. A blank entry in the Problem 2 grid was not run.
