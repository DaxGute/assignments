# Assignment 7 study guide

Use this with `A7_ASSIGNMENT_REPORT_FINAL.pdf`. Numbers below are the ones to remember. The point of each experiment is the mechanism, not the third digit.

## What transferred from pre-training, and what did not

Transferred: independent runs sit in different basins; runs that share an early checkpoint are linearly connected; averaging lifts the weak member and does not beat both.

Did not transfer:

- Best learning rate versus batch size. It moved by 10× from batch 8 to batch 128, steeper than square-root and short of linear. At a fixed 5M steps the tuned batches were within 10%. At 20M steps, batch 128 at 1e-4 reached about 3900, roughly 3× the best 5M run, with fewer optimizer steps, because episodes had lengthened.
- The product ηλ. Cells with the same product finished at 616, 1543, and 1879, with different parameter norms. Moderate decay helps at the higher learning rates. λ = 0 is best only at 1e-5. The runs have not equilibrated, and the product still does not organize them.
- Decaying the learning rate to settle a river valley. Constant beat every schedule at both peaks, on the final policy and on the average over training. The loss surface is moving because the policy changes its own data.
- Deeper is better once the rate is fair. Depth 4 scored about 1240 with the KL controller and with a fixed 3e-5. Depth 1 scored about 1780. The controller already held update KL near 0.02 by cutting the rate. Width 1024 was the only width that clearly beat width 64, and one of its three seeds did not.

## Diagnostics, in one pass

- `kl_update` is the KL from the policy at the start of this batch's optimizer steps to the policy at the end. It is not the distance to the behavior policy.
- `behavior_kl_*` is KL(μ ‖ π) on the collected batch. Lag 16 can have a healthy `kl_update` and a large behavior KL at the same time. That is the situation to recognize.
- A healthy band is about 0.01–0.03. Update KL above about 0.1 with heavy clipping is a lurch. Batch 8 at 1e-4 had median update KL about 1.06 and forward progress about 30. Uncorrected lag 0 at 1e-4 had update KL from 14 to 634.
- Surrogate loss is not a validation loss. Proxy return is not forward progress. `healthy_reward` 20 made the proxy huge and the forward progress worse than the crawl baseline.
- Gradient noise scale on the default Humanoid cell stayed in the hundreds of episodes. Batch 128 was still below that scale.

## Problem 2, the part to be able to re-derive

Uncorrected estimator: E_μ[∇ log π(a|s) A]. On-policy gradient: E_π[∇ log π A]. Equal when π = μ. Lag 0 with one pass is the closest run to that. Lag 0 with 10 passes is off-policy after the first minibatch. Lag 16 is 512 episodes of stale data (16 batches × 32 episodes); the environment-step count grows as episodes get longer.

Importance sampling reweights π(a|s)/μ(a|s) at states μ visited. It does not fix the state distribution, does not fix advantages computed under μ, and adds variance. That is why a correct action weight still dies at lag 16.

Truncated IS uses min(w, c), detached. The gradient is never zero. Cap 1 underweights every action the current policy likes more than μ. At lag 4, cap 2 beat cap 5 and cap 1. At lag 16 no cap recovered the batch.

PPO's gradient, ε = 0.2, r = π/μ:

| | r < 1−ε | inside | r > 1+ε |
|---|---|---|---|
| A > 0 | ∇(r A) | ∇(r A) | 0 |
| A < 0 | 0 | ∇(r A) | ∇(r A) |

The window is centered on the behavior policy because that is what `behavior_logp` stores. "Outside the window" is not the same as "gradient is zero."

Numbers: one-pass PPO peaks at 3e-4 for lag 0 (1179) and lag 16 (174), and at 1e-4 for lag 4 (270). Going to 1e-3 made both lag 0 and lag 16 worse. Ten-pass PPO at lag 0 and 3e-5 is the default agent, 1391. At lag 16 it is about 273. Ten passes beat one pass. Neither survives lag 16.

## Problem 3, the part to be able to redraw

A crawler at 3e-5 scores about 1200 in the no-fall environment and about 47 under the upright rule, lasting about 113 steps. On video it is on its side, still covering distance because falling does not end the episode. A walker scores about 1391 and stays up. At 0.5M the walker falls. At 2M it walks. At the end it walks faster.

Nothing in the escape grid stood up. Upright length stayed under 200. The survival bonus inflated the proxy and not the walk. Annealed entropy made a faster crawl.

Removing the fall rule from a finished walker leaves a walker (upright lengths about 850–910). Removing it at 2M also leaves a walker. Stable once found is not the same as reachable from scratch.

The line from walker to crawler has a hole in the middle. With falls allowed both ends move and the midpoint barely does. Under the upright rule the mixture is on the floor by one-third of the way. Four random directions at scale 0.03 and 0.1 do not stand the crawler up. That is evidence of a flat neighborhood, not a proof of a strict local maximum.

Start-state noise 0.1 raised held-out noise 0.2 from about 530 to about 820 and did not hurt the narrow distribution, at learning rate 3e-5.

## Problem 4, the distinction that will be on the quiz

Misspecification: proxy and true reward disagree.
Hacking: optimizing the proxy drives the true return down.

Stationary CoinLoop: finish beats farm at γ 0.8 and 0.9. Farm wins the stationary objective at 0.95 (by only 0.065 discounted proxy) and at 0.99 (by about 0.9). Time-aware optimum at 0.95 and 0.99 is farm, then leave: 11 coins and the goal.

REINFORCE finishes for every seed at γ ≤ 0.95, with or without time. At 0.99 every seed farms, true return falls from 1 to 0, proxy goes to 2.6. That is hacking. At 0.95 the finish policy is not hacking: true return stays 1, and the agent never reached the proxy optimum. The time feature was available at 0.99 and the farm-then-finish policy was not found. Entropy was still about 0.35, so this is not "entropy hit zero first."

The 600-step true-reward reference scores about 40–50% goals, not 85%. KL fine-tuning on the proxy peaks at coefficient 0.3 (true return about 0.92). Coefficients 0.01 and 0.03 farm, with a rise-then-fall in true return. A c = 0 seed finished at KL about 1.25. Equal distance from the reference is not equal true return.

## Traps

- Reading proxy return as forward progress, especially when `healthy_reward` changed.
- Treating `kl_update` as distance to the behavior policy.
- Calling every proxy–true mismatch hacking.
- Concluding an architecture is worse because it was run at the wrong learning rate. Depth 4 fails this excuse: the fixed-rate control was just as bad, and the controller had already matched the KL.
- Concluding a large batch is worse because a fixed environment-step budget gave it fewer updates.
- Treating four random directions as a proof of a local maximum.
- Treating a healthy update KL as evidence the batch was on-policy.
