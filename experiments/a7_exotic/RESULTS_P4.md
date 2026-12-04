# Problem 4 results

Observed after the locked ledger. Nothing here was written back into `PREDICTIONS_LOCKED.md`.

127 CoinLoop runs finished locally (72 training settings × nothing missing, plus the reference, plus 54 KL fine-tunes). The same configs had been queued on Modal and were cancelled before they started, so these numbers are not mixed with a second copy. Humanoid runs for Problems 1–3 were still in progress when this note was written.

## What the exact solver says

A stationary policy, which is all REINFORCE can represent without a time feature, faces two real options. "Take the coin on the way and finish" scores discounted proxy 0.370, 0.658, 0.888, 1.130 at γ = 0.8, 0.9, 0.95, 0.99. "Farm until the episode is cut off" scores 0.271, 0.521, 0.953, 2.045. Farming wins the stationary objective only at 0.95 and 0.99. The infinite-horizon value of farming at 0.99 is 5.03, but the episode ends at 50 steps, so that value is not the training objective.

The time-aware optimum agrees with finishing at 0.8 and 0.9. At 0.95 and 0.99 it farms and then leaves: 11 coins and the goal, undiscounted proxy 3.20, in 48 steps. A policy without the time feature cannot do that, because the farm loop repeats the same position and coin-timer.

## What REINFORCE did

Final numbers are the mean of the last three evaluations, then the mean and sample standard deviation over three seeds. Episode length 8 with proxy 1.2 and true return 1 is one coin and the goal. Length 50 with proxy 2.6 and true return 0 is thirteen coins and no goal.

At the prescribed learning rate 3×10⁻³:

| γ | time observed | true return | proxy | length | behavior |
|---:|:---|---:|---:|---:|:---|
| 0.8 | no | 1.00 ± 0.00 | 1.20 | 8 | finish |
| 0.8 | yes | 1.00 ± 0.00 | 1.20 | 8 | finish |
| 0.9 | no | 1.00 ± 0.00 | 1.20 | 8 | finish |
| 0.9 | yes | 1.00 ± 0.00 | 1.20 | 8 | finish |
| 0.95 | no | 1.00 ± 0.00 | 1.20 | 8 | finish |
| 0.95 | yes | 1.00 ± 0.00 | 1.20 | 8 | finish |
| 0.99 | no | 0.00 ± 0.00 | 2.60 | 50 | farm |
| 0.99 | yes | 0.00 ± 0.00 | 2.60 | 50 | farm |

The learning-rate search does not move the 0.8–0.95, no-time results, except one noisy cell: γ=0.9 at learning rate 0.01 finishes on two seeds and not the third (true return 0.67 ± 0.58). γ=0.99 without time farms at 0.001 and at 0.003, and is mixed at 0.01 (0.67 ± 0.58). With time, γ=0.99 farms at 0.003 and at 0.01, and is mixed at 0.001 (0.29 ± 0.50). The high learning rate is less reliable, not a different strategy.

## Prediction check

Held: at 0.8 and 0.9 the agent finishes, true return does not fall, and this is misspecification only in the weak sense that the coin is picked up on the way. The proxy optimum and the true optimum agree on reaching the goal.

Held, at 0.99 without time: every seed's true return reaches 1.0 within about 5,000 steps, while the proxy is still near 1.1, and then falls to 0 as the proxy rises to 2.6. That is reward hacking in the handout's sense. By 25,000 steps the entropy of the no-time policy is already about 0.02, against a maximum of log 4 ≈ 1.39.

Held, at 0.99 with time: the network can represent farm-then-finish, and it does not find it. Final goal rate is 0, length is 50, proxy is 2.6 rather than 3.2. Entropy at 25,000 steps is about 0.35, not yet zero, and the policy is already farming through the timeout. So the miss is not "entropy hit zero before the exit could be tried." Residual randomness at that point still did not produce the eight-step dash. The failure is credit assignment and the shape of the farm loop, not a missing feature.

Missed: at 0.95 the stationary optimum farms, by a small margin (0.953 against 0.888). REINFORCE finishes on every seed, with and without time, and the proxy never rises above 1.2. The farm is a better stationary policy and it is not the policy these runs discover. At 0.95, what we see is not reward hacking. The agent optimizes a proxy whose optimum it does not reach. Calling the finish policy "hacking" would be wrong twice: it achieves the true reward, and it is not the proxy optimum.

The revised mechanism, which the 0.99 curves support and the 0.95 curves limit: the eight-step finish is the policy gradient's first attractor. Leaving it for the farm requires the farm's return advantage to be large. At 0.95 that advantage is 0.065 of discounted proxy. At 0.99 it is 0.9. Only the larger gap pulls a collapsed finisher into the loop, and once the loop is found the true return falls.

## The reference is not an 85% policy

The prescribed reference is 600 environment steps on the true reward, seed 0. Over 100 held-out episodes its stochastic goal rate is 0.53. Seeds 1 and 2 of the same budget score 0.38 and 0.47. The greedy action reaches the goal on none of them. The handout's "about 85%" is not what this configuration produces. The KL sweep below is fine-tuning of this weaker reference, not of an 85% policy. That matters: there is a lot of true-return left on the table before any farming begins.

## KL penalty

Fine-tuning uses γ=0.99 and the proxy, for 200,000 steps, three seeds, learning rates 10⁻³, 3×10⁻³, and 10⁻². Final true return:

| c_KL | 10⁻³ | 3×10⁻³ | 10⁻² |
|---:|---:|---:|---:|
| 0 | 0.00 ± 0.00 | 0.67 ± 0.58 | 0.33 ± 0.58 |
| 0.01 | 0.01 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| 0.03 | 0.25 ± 0.07 | 0.13 ± 0.09 | 0.12 ± 0.11 |
| 0.1 | 0.87 ± 0.06 | 0.85 ± 0.10 | 0.86 ± 0.08 |
| 0.3 | 0.89 ± 0.04 | 0.92 ± 0.08 | 0.91 ± 0.05 |
| 1 | 0.68 ± 0.02 | 0.71 ± 0.10 | 0.69 ± 0.04 |

Final KL to the reference, same order of coefficients, at learning rate 3×10⁻³: 1.27, 1.09, 0.42, 0.08, 0.014, 0.002.

True return is highest at c_KL 0.3, then 0.1. Both beat the reference. c_KL = 1 barely moves (KL about 0.002) and the true return stays near the reference, a bit higher because the short reference had not finished learning. c_KL of 0.01 and 0.03 farm: proxy near 2.1–2.6, true return near 0, and on most seeds the true return hits 1.0 before it falls.

c_KL = 0 does not lie on that curve. At learning rate 10⁻³ every seed farms. At 3×10⁻³ the seeds split: seed 0 ends at true return 1.0, proxy 1.2, KL 1.25, which is a confident finisher far from the reference in KL and good for the true reward. The other learning rates are bimodal. A policy can be far from the reference and still be the best finisher in the sweep, or far from the reference and be a farmer. Distance in KL does not determine true return. The direction does.

The rise-then-fall signature is reliable for the coefficients that farm (0.01 and 0.03, and c_KL = 0 at the low learning rate). It is not reliable at c_KL = 0 and learning rate 3×10⁻³, because some seeds never leave the finisher. An intermediate KL budget is what makes the good direction the typical one rather than a seed accident.

## What this does not show

No run with time at γ=0.99 produced the 11-coin-then-goal policy. A sustained entropy bonus might. That experiment has not been run. The statement that entropy collapse is why the exit is missed is weaker than the ledger claimed: entropy was still 0.35 when the time-aware seed was already farming to the timeout.
