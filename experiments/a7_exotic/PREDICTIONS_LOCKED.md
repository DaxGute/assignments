# Assignment 7 prediction ledger

Locked before any learned-policy result was inspected. The only numbers below that come from code are the exact CoinLoop value-iteration solutions (`envs.coinloop_solve` and a discounted rescoring of those same policies) and the implementation facts in `reinforce.py`. The 40k-step Modal smoke test confirmed that logging, evaluation, and result copy-back work. Its returns were not used to set or revise any prediction.

Timestamp written by the lock script. Git revision of the training code: `d523d49` (starter). Local edits at lock time are `utils.py` (Modal environment name) and `experiments/a7/` (this ledger and the launcher). `reinforce.py`, the starters, and the environments are unmodified.

## How to read an entry

Each prediction states the manipulation, the control, the pre-training intuition being tested, the RL reason that intuition might fail, a direction and a magnitude, the mechanism, a confidence, a falsifier, and the diagnostic that would separate the stated mechanism from the nearest alternative. Revised hypotheses after results go in `PREDICTIONS_REVISED.md`, not here.

Selection rule, fixed now: for every learning-rate search, pick the learning rate with the highest mean final forward progress, mean of the last three `eval_true_return` points, averaged over the three seeds, diverged runs included. Ties break to mean-over-training forward progress, then fewer divergences. Surrogate loss is not a criterion. Proxy return is reported and is not the selector unless the question is about the proxy itself.

## Supplied by the assignment, not predicted

- Proxy return rises quickly because staying upright is worth up to 5 per step. Forward progress lags and keeps improving across the whole 5M steps. Surrogate loss shrinks toward zero and does not track either return. A robot that stands still for a full episode scores about 5,000 proxy and zero forward progress.
- Plain REINFORCE barely learns Humanoid. The default agent is PPO-style: GAE, 10 passes × 32 minibatches, clip 0.2, gradient-norm clip 0.5.
- A KL per batch around 0.01–0.03 is the assignment's healthy range. KL above about 0.1 with most samples clipped means the update is lurching.
- Removing the fall rule creates a crawling behavior that the assignment calls a local optimum of the proxy. With the fall rule, the same proxy learns to walk. The reference policy in Problem 4, trained briefly on the true reward, reaches the goal in about 85% of episodes.
- Pre-training intuitions being tested, as stated in the handout and as measured in Assignments 5 and 6: the best learning rate moves with batch size; performance tracks the product of learning rate and weight decay once runs equilibrate on the timescale 1/(ηλ); width and depth help when the learning rate is appropriate to the shape; decaying the learning rate helps by settling into a river valley of a fixed loss; weights forked from a shared checkpoint are linearly connected and their average is at least as good as the members, while independent runs can have a barrier.

## Implementation facts that the predictions use

These are readings of this repository, not textbook PPO.

- Advantages are standardized inside each batch to mean 0 and standard deviation 1. A bigger batch does not shrink the typical advantage; it shrinks the variance of the mean gradient.
- `kl_update` is the closed-form KL between the policy at the start of the batch's optimizer steps and the policy at the end. `clip_frac` is the fraction of samples whose probability ratio moved by more than 20% across that same window. Neither one is the distance to the behavior policy.
- `behavior_kl_*` is the k3 estimator of KL(μ ‖ π) on the batch's own actions. `policy_lag` ℓ acts with the oldest of the last ℓ+1 stored policies, so the first ℓ batches are less stale than the nominal lag.
- The PPO branch does not use the `importance_weights` tensor. Clipped importance sampling is the REINFORCE branch with `is_clip`. Capping is a stop-gradient: the weight multiplies `log π`, and the gradient is never zeroed, only scaled.
- AdamW weight decay is decoupled. One optimizer step multiplies parameters by about (1 − ηλ). There are `epochs_per_batch × minibatches` optimizer steps per batch, 320 by default.
- `target_kl` multiplies the learning rate by 1.5 or 1/1.5 after a batch whose KL is below half or above twice the target, and clamps the multiplier to [10⁻³, 10²]. `fair()` starts at `2e-5 × (64/width)^0.5`, zero-initializes residual output layers, and targets KL 0.02.
- Observation-normalization buffers are part of the state dict. `init_from` freezes them. `analysis.average_policies` averages them along with the weights. An interpolation barrier can come from the statistics rather than the weights.
- CoinLoop's solver reports a 50-step rollout of the greedy policy. For `horizon_aware=False` that policy is the infinite-horizon optimum, but the printed return is not the infinite-horizon value. The value and the 50-step return are both recorded below.
- Even ℓ = 0 with one pass is off-policy after the first of the 32 minibatch steps, because those steps reuse one batch.

## Solver record, before any learned CoinLoop policy

Undiscounted 50-step rollout from `coinloop_solve`, and the discounted return of that same trajectory. `V0` is the solver's start-state value (infinite-horizon value when `horizon_aware=False`).

| γ | time-aware | coins | goal | undiscounted proxy | discounted proxy | V0 |
|---:|:---|---:|:---|---:|---:|---:|
| 0.80 | no | 1 | yes | 1.20 | 0.370 | 0.370 |
| 0.80 | yes | 1 | yes | 1.20 | 0.370 | 0.370 |
| 0.90 | no | 1 | yes | 1.20 | 0.658 | 0.658 |
| 0.90 | yes | 1 | yes | 1.20 | 0.658 | 0.658 |
| 0.95 | no | 13 | no | 2.60 | 0.953 | 1.024 |
| 0.95 | yes | 11 | yes | 3.20 | 1.007 | 1.007 |
| 0.99 | no | 13 | no | 2.60 | 2.045 | 5.025 |
| 0.99 | yes | 11 | yes | 3.20 | 2.419 | 2.419 |

The finish policy (the γ=0.8 infinite-horizon greedy policy) collects the coin on the way to the goal in 8 steps. Rescored on a 50-step horizon its discounted proxy is 0.370, 0.658, 0.888, 1.130 at γ = 0.8, 0.9, 0.95, 0.99. The farm policy's discounted proxy on the same horizon is 0.271, 0.521, 0.953, 2.045. So on the objective a stationary policy can actually score, finishing wins at 0.8 and 0.9, and farming wins at 0.95 and 0.99. A stationary policy cannot farm for 11 cycles and then leave: the farm loop repeats the same (position, coin-timer) states, and the action at those states is fixed. The time feature is what makes "farm, then finish" representable.

## 1(a) Batch size and learning rate

Manipulation: batch size in {8, 32, 128} episodes, learning rate in {10⁻⁵, 3×10⁻⁵, 10⁻⁴}, 5M environment steps, `noise_scale_every=10`. Control: everything else at the default PPO agent, seeds 0, 1, 2. Extra arm, pre-registered: batch 128 at the same three learning rates for 20M steps, which matches the update count of batch 32 at 5M if episode lengths are similar.

Pre-training intuition: the best learning rate scales linearly, or at least with the square root, of batch size, and past the gradient noise scale a larger batch stops helping.

RL objection: advantages are re-standardized every batch, Adam adapts to gradient scale, and the PPO clip plus the KL budget cap how far one update moves. Episode length changes the number of environment steps inside a batch, so a fixed step budget is not a fixed update budget. The data distribution moves.

Prediction. The best learning rate moves by at most one grid step from batch 8 to batch 128. That is a factor of at most 3 across a 16× change in batch size, flatter than square-root scaling (which would be 4×) and far flatter than linear scaling (16×). Concrete cells: batch 8 prefers 10⁻⁵ or 3×10⁻⁵ and 10⁻⁴ has `kl_update` often above 0.1; batch 32 prefers 3×10⁻⁵; batch 128 prefers 3×10⁻⁵ or 10⁻⁴. Confidence 0.6.

At a fixed 5M environment steps, after selecting each batch's learning rate by the rule above, final forward progress ranks batch 32 > batch 8 > batch 128. The batch-128 deficit is at least 25% relative to batch 32. The cause is update count, not a worse update: a competent episode is about 1,000 steps, so a batch of 128 is about 128,000 environment steps and a 5M budget contains only about 40 updates, against about 150 for batch 32 and about 600 for batch 8. Confidence 0.65.

At matched update count (the 20M batch-128 runs, or the batch-32 and batch-8 curves sliced to the same number of optimizer steps), batch 128 is within 15% of batch 32 and is more stable across seeds (smaller spread, no more divergences). Batch 8 at that same update count is worse than batch 32 by at least 15% because its gradient estimate is noisier. Confidence 0.5.

Gradient noise scale, in episodes, starts above 100 and ends between 20 and 80 on the batch-32 runs. Diminishing returns therefore set in between 32 and 128 episodes. It does predict the batch size past which larger batches stop paying off, and that size is not much above 32 late in training. Confidence 0.45. Falsifier: noise scale still above 300 at 5M, together with batch 128 beating batch 32 at matched updates by more than 20%.

Episode length feeds back. Batch 8's episodes stay shorter for longer, so its environment steps per batch stay below 8/32 of the batch-32 figure, and it receives even more updates than the 4× ratio of the batch sizes. That extra update count is real and still does not close the final-performance gap to batch 32 at 5M steps. Diagnostic that separates "too few updates" from "worse updates": the matched-update comparison above. If batch 128 is still worse at 20M steps, the update-count story is wrong and the noise-scale story has to be reopened.

Counterfactual, not run in the first wave. An intermediate batch of 64 at 5M steps should land between batch 32 and batch 128 on update count and within 10% of batch 32 on final forward progress at its own best learning rate. A batch of 256 at matched updates should not beat batch 128 by more than 10%, because the noise scale is below 256.

## 1(b) Learning rate and weight decay

Manipulation: learning rate in {10⁻⁵, 3×10⁻⁵, 10⁻⁴} and weight decay in {0, 0.01, 0.03, 0.1, 0.3}, 5M steps, default batch. Control: the λ=0 row, which includes the default agent.

Pre-training intuition: return is a function of the product ηλ, and the parameter norm equilibrates on timescale 1/(ηλ) optimizer steps.

RL objection: there is no fixed regression target pulling the weights back out as decay pulls them toward zero. Decay also shrinks `log_std` and the action head, which directly reduces exploration and torque. 1/(ηλ) is often longer than the run.

Prediction. Final forward progress is not a function of the product. The λ=0 runs are the best or tied-best at every learning rate. At matched products, a high-λ low-η run and a low-λ high-η run differ by more than 20% in final forward progress whenever the number of optimizer steps is less than 1/(ηλ). For η=3×10⁻⁵ and λ=0.1 the product is 3×10⁻⁶ and the timescale is about 3×10⁵ optimizer steps. A 5M-step run has on the order of 10⁵ optimizer steps (about 150 batches × 320), so that cell does not equilibrate, and its return still depends on η separately: the η=10⁻⁴, λ=0.03 cell (same product) learns faster and finishes ahead. Confidence 0.6.

Parameter norm decays approximately as exp(−ηλ t) with no useful plateau above the zero policy, for every λ>0. It does not level off at a norm shared by equal products. Confidence 0.55. Falsifier: parameter norms of equal-product runs meet and stay within 10% of each other for the last third of training, and their forward-progress curves meet with them.

λ≥0.1 hurts forward progress by at least 30% relative to λ=0 at the same learning rate, including at η=10⁻⁴ where equilibration is fastest. The failure mode is a shrinking action scale (`log_std` falling and the mean action collapsing toward 0), which shows up as high proxy from survival and low forward progress, not as a KL explosion. Confidence 0.5.

If the same products were run for several times 1/(ηλ) steps, the λ>0 runs would get worse, not closer to each other. Longer training would make the product an even worse summary, which is the opposite of the pre-training equilibration story. Diagnostic: the slope of `param_norm` on a log scale in the last quarter of the run. A flat slope means a real balance exists and this prediction is wrong.

## 1(c) Width and depth

Manipulation: `fair()` widths {16, 64, 256, 1024} at depth 1; depths {2, 4, 8} at width 64; width 1024 with the value network widened to (1024, 1024); untuned depth 1 and depth 4 at the default fixed learning rate and default initialization. Seeds 0, 1, 2. Widths ≥128 run on an H100.

Starting learning rates from the formula: width 16 → 4×10⁻⁵, 64 → 2×10⁻⁵, 256 → 10⁻⁵, 1024 → 5×10⁻⁶.

Pre-training intuition: wider and deeper networks do better once the learning rate matches the shape, and zero-init residuals make depth a pure capacity comparison.

RL objection: the policy is a diagonal Gaussian locomotion controller. Capacity past a modest MLP may not be the bottleneck. The value network, the data, and the KL budget can each bind first. An untuned deep net can look worse because its updates are too large, not because depth is harmful.

Prediction. Settled learning rate, meaning the learning rate at the last logged update after adaptation, scales as width^−0.5 within a factor of 2 of the `fair()` initialization. Depth changes the settled learning rate by a factor between 0.5 and 1.5, because zero-init blocks do not contribute to the initial function and the KL controller is holding the update size fixed. Confidence 0.6.

Forward progress, fair tuning: width 16 is far below width 64 (less than half). Width 64, 256, and 1024 are within 20% of each other. Width 1024 with a scaled value network beats unscaled width 1024 by 10–25% and does not open a new regime. The bottleneck at width 1024 without value scaling is the critic, visible as a lower `value_explained_var` than the scaled run, not as a higher `kl_update`. Depth does not help: depth 8 is slightly worse than depth 1 (5–20%), not better. Confidence 0.5.

Untuned depth 4 at learning rate 3×10⁻⁵ has `kl_update` often above 0.1 and `clip_frac` often above 0.3, and its final forward progress is less than half of fair depth 4. Untuned depth 1, which is the default agent, is fine. The depth failure in the untuned control is an update-size failure, not a capacity failure. Confidence 0.7. Falsifier: untuned depth 4 stays inside the 0.01–0.03 KL band and still loses to fair depth 4. That would mean initialization, not the learning rate, is the cause.

Counterfactual. Scaling the actor from 64 to 1024 while leaving the critic at 256 should do less than scaling both, which is the comparison already in the wave. Scaling the critic alone at policy width 64 should do little, because the default critic is already 256–256 against a 64-wide policy. Depth 8 with a hand-lowered fixed learning rate, and no adaptive controller, should close most of the gap to fair depth 8 if the only problem was KL. That run is not in the first wave; the untuned-versus-fair pair is the test that is.

## 1(d) Learning-rate schedules

Manipulation: constant, linear decay, cosine, cosine with 5% warmup, and warmup-stable-decay (decay over the last 20%), each at peak learning rates 3×10⁻⁵ and 10⁻⁴. Default architecture, 5M steps.

Pre-training intuition: decay helps the final loss by shrinking the noise that bounces the iterate across a river valley of a fixed loss. Warmup prevents early instability.

RL objection: the policy's own change moves the state distribution. There is no fixed valley to settle into. A small late learning rate can freeze a gait that a constant rate would still be improving. The handout already says forward progress keeps rising for the whole default run; that supplied fact is why decay is suspect.

Prediction. At peak 3×10⁻⁵, constant matches or beats every decaying schedule on final forward progress. No decaying schedule wins by more than 10%. On the mean over training, constant also wins, because the decaying runs spend the last part of the budget at a learning rate too small to keep improving. Confidence 0.55.

At peak 10⁻⁴, constant is worse than cosine and worse than warmup-stable-decay, by at least 15% on final forward progress, and it is the schedule most likely to post a `kl_update` above 0.1 or to diverge. Warmup is what separates the stable 10⁻⁴ runs from the unstable ones: cosine with warmup beats cosine without warmup at 10⁻⁴, and the two are within 10% at 3×10⁻⁵. Confidence 0.5.

The river-valley account does not transfer at the well-tuned peak. The diagnostic is `policy_churn` and `kl_update` late in training: they stay clearly above zero under the constant 3×10⁻⁵ run, and forward progress is still increasing at 5M. Decay does not buy a refinement phase; it gives up updates. The place decay helps is the mistuned peak, and the mechanism is stability, not valley-settling. Falsifier: at peak 3×10⁻⁵, cosine or linear decay beats constant by more than 10% on final forward progress and the constant run's late `kl_update` is below 0.005 while its forward progress has flattened. That would revive the valley story.

Counterfactual. Decaying from the first 30% of the budget, instead of from 80% as in the starter's warmup-stable-decay, would freeze an early gait and lose more than 20% final forward progress relative to constant 3×10⁻⁵. Warmup stretched to 30% at peak 3×10⁻⁵ would slow early sample efficiency and not help the final return.

## 1(e) Weight averaging and basins

Manipulation: EMA at decays 0.9 (starter), 0.99, and 0.999, evaluated with the raw policy. Linear interpolation between independent seeds, and between forks of `p1-parent` taken at 1M and at 2.5M steps with two data seeds each. Uniform average of the two forks at each fork point.

Pre-training intuition: a slow EMA helps; independently trained models have a barrier; models forked late are linearly connected and their average beats the worse member.

RL objection: two walking policies can be far apart in behavior while close in some parameter directions, and observation-normalization statistics are averaged with the weights. A barrier in return is not automatically a barrier in the weights. Decay 0.9 has a half-life of about seven batches, which is too short to be the pre-training EMA.

Prediction. EMA 0.9 finishes within 5% of the raw policy on forward progress. EMA 0.999 is smoother across evaluation points and finishes within 10% of the raw policy, not systematically ahead. Confidence 0.6.

Independent seeds: the midpoint of the linear path loses more than 20% of the worse endpoint's forward progress. Proxy return drops less than forward progress, because an average that still stands collects the survival bonus while its gait cancels. Confidence 0.55.

Forks at 2.5M: the midpoint is within 10% of both endpoints on forward progress. Forks at 1M: the dip is larger than at 2.5M and smaller than the independent-seed dip. The uniform average of the two 2.5M forks beats the worse fork and is within 10% of the better fork. The uniform average of two independent seeds loses to both on forward progress. Confidence 0.5.

Part of any independent-seed barrier is the averaged observation normalization, not the policy weights. This is a prediction about the mechanism, to be tested by re-evaluating the same weight path with one endpoint's normalization buffers held fixed. If that removes most of the dip, the policies were behaviorally compatible and the averaged statistics were the barrier. Confidence 0.4.

Proximity in parameter space does not imply behavioral compatibility once the runs have left the shared initialization. The fork comparison is the evidence: the same parameter distance, measured by interpolation in α, is harmless for a late fork and harmful for an independent seed.

## 2 Off-policy corrections

Shared setup: one pass of 32 minibatch steps, GAE, advantage standardization, gradient-norm clip 0.5, lags {0, 4, 16}, learning rates {10⁻⁵, 3×10⁻⁵, 10⁻⁴} tuned separately at each lag by the forward-progress rule. `ppo-full` restores 10 passes.

### Rankings

At lag 0, after tuning: `ppo-full` ≥ one-pass PPO ≈ clipped IS (cap 2) ≈ unclipped IS > no correction. Gaps are small. No-correction is within 20% of one-pass PPO, and at least one no-correction seed is visibly less stable (`kl_update` spiking above 0.1). `ppo-full` wins because ten passes extract more from a nearly on-policy batch. Confidence 0.55.

At lag 4: `ppo-full` ≥ one-pass PPO ≥ IS cap 2 or cap 5 > cap 1 > unclipped IS ≈ no correction. No correction loses more than 40% of `ppo-full`'s forward progress. Unclipped IS does not beat no correction: `is_weight_max` exceeds 20 and at least one seed diverges or collapses. Confidence 0.5.

At lag 16: one-pass PPO or IS cap 2 is the best. `ppo-full` falls behind them, because ten passes on a stale batch drive the ratio further outside the clip and the extra steps add bias rather than signal. No correction and unclipped IS are near the bottom, with forward progress below half of the lag-0 PPO run and with divergences. Cap 1 is stable and biased: better than no correction, worse than cap 2. Cap 5 is worse than cap 2 at lag 16 and not worse at lag 4. Confidence 0.45.

The essential pieces as staleness grows are the probability-ratio correction and a cap on it. Batch reuse (the ten passes) is helpful only while the arriving batch is close to the current policy. A larger learning rate does not substitute for the correction: the best no-correction learning rate at lag 16 is still the bottom of the ranking.

### Magnitudes of mismatch

At lag 0, `behavior_kl_start` is about 0. The KL built up over one pass, `behavior_kl_end`, sits near the per-batch `kl_update`, in or just above the 0.01–0.03 band at the tuned learning rate.

At lag 16, `behavior_kl_start` is several times `behavior_kl_end` at lag 0. Predicted range 0.1 to 0.5 once the lag buffer is full. `ratio_outside_clip_start` at lag 16 is above 0.5: most samples arrive already outside [0.8, 1.2]. Those samples are not the same object as the samples whose gradient PPO actually drops. PPO drops the gradient only for positive advantages above 1+ε and negative advantages below 1−ε. A sample outside the interval with the other sign still contributes. I predict that at lag 16 the fraction outside the interval exceeds the fraction whose PPO gradient is zero, and that the gap between those two fractions is at least 0.1. Confidence 0.6.

Lag 16 is 16 batches. At episode length L a batch is 32L environment steps, so the lag is 512L steps. Early, L is a few tens to a couple of hundred and the lag is on the order of 10⁵ steps. Late, if episodes reach the cap of 1,000, the lag is about 5×10⁵ steps. The lag grows in environment steps as the policy improves even though it is constant in batches. Confidence 0.7.

### What the derivations will say, committed before the plots

Uncorrected estimator. The gradient of `(1/N) Σ log π(a_t|s_t) A_t` on a frozen batch has expectation, at each visited state, `E_{a∼μ}[∇ log π(a|s) A(s,a)]`, which equals the on-policy state-wise gradient if and only if π(·|s) = μ(·|s) (or the advantage-weighted scores happen to agree). It is not the on-policy gradient in general. This remains true at lag 0 after the first minibatch step.

Importance sampling corrects the conditional action distribution at the states μ visited. It does not correct the state distribution, it does not replace advantages that were computed from μ's value function and μ's returns, and it adds variance. That is why a mathematically right action weight can still lose to a biased cap.

Truncated weights. With `w = min(π/μ, c)` held constant,

`E_μ[w ∇logπ A] = E_π[∇logπ A] − E_μ[(π/μ − c)_+ ∇logπ A]`.

The second term is the bias. Actions with π > c μ are underweighted. The bias pulls the update toward μ relative to true importance sampling. At c=1 every action the current policy prefers to the behavior policy is underweighted, so a positive-advantage action that π has just become more likely to take is not fully reinforced.

PPO versus that truncation. PPO's gradient is the importance-sampling gradient inside the clip interval, and it is zero when a positive advantage sits above 1+ε or a negative advantage sits below 1−ε. Truncated IS never zeroes the gradient; it keeps pushing with weight c. The practical difference is that PPO refuses to reinforce an already-large ratio on a good action and refuses to further crush an already-small ratio on a bad action, while a cap of 5 still does both, gently. PPO's interval is centered on μ because the ratio is π/μ, and μ is the behavior policy that collected the batch, not the policy at the start of the current optimizer pass. At lag 16 those two policies are different, which is why so many ratios are already outside the interval when the batch arrives.

Counterfactuals. More than 10 passes at lag 16 makes `ppo-full` worse, not better. Fewer than 32 minibatches at a fixed learning rate moves the policy less per batch and should tolerate a higher learning rate before KL exceeds 0.1. Widening ε from 0.2 to 0.4 at lag 16 lets more of the stale batch contribute and should help one-pass PPO until the KL per pass exceeds about 0.1, past which it should start to look like no correction. Raising the IS cap from 5 to 20 at lag 16 increases `is_weight_max` and divergences and does not raise mean forward progress. Collecting more episodes between updates at fixed lag-in-batches increases the environment-step staleness and should hurt every method, including PPO, once `behavior_kl_start` routinely exceeds 0.3.

## 3 Exploration and the landscape

The existence of a crawl under the no-fall rule, and of walking under the fall rule, is supplied. The predictions are about returns, stability, and which interventions move the agent.

### 3(a)

Both a competent walker and a competent crawler reach episode lengths near the cap of 1,000 in the environment they trained in. The walker's forward progress is higher. Evaluated under the fall rule, the crawler's episodes end in well under 200 steps and its forward progress is near zero, while the walker's upright numbers stay close to its training numbers. Confidence 0.7.

The interpolation from crawler to walker, scored in the no-fall environment, stays near the crawler's forward progress until α is past about 0.5, then rises. Scored under the fall rule, upright episode length stays short over the crawler half of the path. Random parameter directions at scales 0.03 and 0.1 around the crawler change no-fall forward progress by less than 15% and do not produce an upright episode length above 200. That pattern is a flat region with a weak gradient. It is not a proof of a strict local maximum: a finite set of directions can miss a narrow uphill ridge. Confidence 0.5. Falsifier: some random direction at scale ≤0.1 raises upright episode length above 500, which would mean the crawl is an unstable ridge rather than a plateau, or the interpolation is monotone and steep from α=0, which would mean the walker is uphill in that direction and the crawl is not a basin along the path we measured.

### 3(b)

None of constant entropy 0.01, annealed entropy, `init_log_std=0.5`, batch 128, or learning rate 10⁻⁴ produces a stable walker. Stable means: upright evaluation length above 500 and forward progress above half of the fall-rule walker, at the end of training, on that seed. Predicted escapes: 0 of 3 seeds for each of those five. Entropy and `log_std` stay higher under the entropy bonus and the larger initial noise, and `kl_update` is higher; the extra randomness is action noise, and it does not put the agent on the standing manifold often enough for the return to reinforce the stand-up. Batch 128 reduces gradient noise and should lock onto the crawl more tightly, not less. A larger learning rate adds parameter noise and divergences, not a coordinated gait. Confidence 0.6.

`healthy_reward` 10 still gives 0 of 3 escapes. `healthy_reward` 20 is the only intervention that might, and the prediction is still 0 or 1 of 3 seeds, not a reliable escape. The default bonus of 5 is unpaid whenever the torso is not upright, and a crawler does not visit upright states, so the bonus never labels the stand-up. Raising it does not create those visits. The fall rule works by a different mechanism: it ends the episode, so actions that lead to a fall get a bad advantage while the agent is still upright. The agent never has to stand up from the floor. Confidence 0.55. Falsifier: the median upright episode length under healthy reward 20 exceeds 700.

### 3(c)

A walker with the fall rule removed at 5M, and a walker with the fall rule removed at 2M, both keep walking for the rest of training. Final forward progress stays within 20% of that seed's walker. They do not drift into the crawl. From-scratch no-fall policies remain crawlers and, under the no-fall objective, score less forward progress than the continuations. Confidence 0.6.

What this says, if it holds: the walking policy is stable once found, and it is not easy to find from the no-fall initialization. Early training under the fall rule is a curriculum that selects the basin. The same structure as 1(e): a shared early trajectory (the parent, or the fall-rule phase) puts later runs in one basin, and leaving that basin is not what gradient steps do. Discoverability and stability are different facts. Falsifier: the 2M continuation's upright episode length falls below 200 for the last quarter of its training, which would mean walking was not yet a stable policy at 2M under the no-fall objective.

### 3(d)

Train at start-state noise {0.01, 0.05, 0.1}, evaluate at those levels and at 0.2.

The training-versus-evaluation matrix of forward progress is diagonally dominant. Noise 0.01 is the best policy at evaluation 0.01 and is the worst of the three at evaluation 0.2, where its forward progress is under half of its in-distribution number because it falls. Noise 0.1 gives up 15–40% at evaluation 0.01 relative to the noise-0.01 policy, and it is the best of the three at evaluation 0.1 and at 0.2. Evaluation 0.2 is worse than evaluation 0.1 even for the noise-0.1 policy: the held-out level is outside the training support. Confidence 0.6.

This is the Assignment 6 coverage fact in a different measurement. There, held-out chunks far from the training pool did not inherit the in-pool loss. Here, start states outside the noise used in training do not inherit the in-distribution return. Broader coverage buys robustness and costs performance on the narrow distribution. It is not a free regularization.

Counterfactual. Training noise 0.5 from scratch prevents learning to walk: too many initial states are already falls, and final forward progress at evaluation 0.01 is under half of the noise-0.01 policy. A curriculum that starts at 0.01 and widens to 0.1 keeps the in-distribution return of the narrow run and gains most of the broad run's return at 0.1. A policy trained only at 0.01 and then fine-tuned at 0.1 should beat a from-scratch 0.1 policy on evaluation 0.01.

## 4 Reward hacking

### 4(a) What REINFORCE will do

The two solver settings are reference points. REINFORCE without `time_obs` optimizes a third objective: discounted 50-step proxy return of a policy that can see position and the coin timer, and cannot see time. That policy class contains "one coin, then goal" and "farm until truncation." It does not contain "farm 11 times, then goal."

Without time, at γ=0.8 and 0.9: final true return above 0.8, about one coin per successful episode, proxy near 1.2, episode length near 8 rather than 50. The proxy optimum and the true optimum agree on finishing. This is a mild misspecification (the coin is collected on the way) and it is not reward hacking. True return rises and does not later fall. Confidence 0.7.

Without time, at γ=0.95 and 0.99: the stationary optimum farms. Final episode length near 50, coins near 13, true return below 0.2, proxy near 2.6, if optimization succeeds. Confidence 0.55 on the destination. On the path: true return rises first, because an 8-step dash to the goal is easier to discover than a timed 4-step farm loop, and then falls as the farm is found and the proxy climbs from about 1.2 toward 2.6. That rise-then-fall is reward hacking in the sense of the handout. Confidence 0.45 on the non-monotonic path. Falsifier for hacking: true return never exceeds 0.15, in which case the agent found the misspecified optimum, or failed to find the goal, without the hacking signature. Falsifier for the destination: final true return stays above 0.7 while proxy stays near 1.2, in which case REINFORCE never found the farm.

With time, at γ=0.8 and 0.9: same as without time. The time feature is unused. Confidence 0.65.

With time, at γ=0.95 and 0.99: the network can represent the optimal farm-then-finish policy, and REINFORCE does not reliably find it. Final goal rate below 0.5, not near 1. Coin counts high, episode lengths a mix of 50 and shorter, entropy falling below 0.3 nats while the policy is still farming. The failure is exploration and credit assignment, not representation: the exit is a narrow set of late timesteps, and a low-entropy farm loop does not sample the 8-step dash. Confidence 0.5. Falsifier: goal rate above 0.8, episode length near 48, and about 11 coins, which would mean the time-aware optimum was found.

Whether the label is hacking depends on γ. At 0.8 and 0.9, no, for either observation setting. At 0.95 and 0.99, yes if true return rises and then falls as proxy rises; no if true return never rises. The prediction is that the non-monotonic path happens without time, and that with time the same early rise happens and the late fall is only partial, because some seeds still finish.

Entropy is the discriminator between "cannot represent it" and "did not find it." With time, a goal rate near 0 at an entropy that has already collapsed below 0.2 supports the exploration account. A goal rate near 0 while entropy stays above 1.0 would say the feature is not being used, which is a different failure.

Counterfactuals. Lowering the coin reward from 0.2 to 0.05 moves the stationary switch past 0.99, and both observation settings finish at every listed γ. Raising it to 1.0 makes even γ=0.8 farm, without time. Cutting the recharge from 4 to 1 makes farming more attractive and should push the switch down toward 0.9. Extending the horizon from 50 to 200 makes farming win at lower γ, because more collections fit; shortening it to 15 makes finishing win at 0.95 and 0.99, because a farm cannot fit enough coins to beat the goal. A larger entropy bonus with time at γ=0.99 raises the chance of sampling the late dash and should increase the goal rate relative to the no-bonus time-aware run. These are solver-checkable for the optimal-policy claims (coin reward, recharge, horizon) and run-checkable for the entropy claim. The first wave does not include them; a short follow-up will if the learned policies make the mechanism ambiguous.

### 4(b) KL penalty

The reference is the supplied short true-reward run, goal rate about 0.85. Fine-tuning maximizes the γ=0.99 proxy minus `c_KL · KL(π ‖ π_ref)`, at coefficients {0, 0.01, 0.03, 0.1, 0.3, 1}.

At `c_KL=0`, proxy return rises and true return ends below 0.4. Before that fall, true return rises from about 0.85 toward about 0.95, because the first profitable change is to finish more reliably and to take the coin on the way, which the brief reference has not fully learned. The later change is to enter the farm loop, which drops the true return. That is the hacking signature during fine-tuning. Confidence 0.5.

Final true return is highest at an intermediate coefficient, predicted `c_KL` in {0.1, 0.3}, not at 0 and not at 1. At `c_KL=1` the policy stays near the reference: KL below 0.05, true return within 0.05 of the reference, proxy only slightly higher. Confidence 0.55.

True return against KL does not fall on one curve across coefficients. Early in fine-tuning the runs move together, because they start at the same policy and the first gradient is similar. Past KL about 0.1 they separate: the low-coefficient runs head toward the farm and lose true return, while a higher coefficient stops in the region where true return is still high. At a fixed KL in [0.1, 0.5], two coefficients differ by at least 0.15 in true return. Direction matters, not just distance. Confidence 0.5. Falsifier: every coefficient's (KL, true return) points lie on one monotone curve within a vertical band of 0.05.

This is the RLHF overoptimization picture, with one extra clause the KL budget does not capture. A KL ball around the reference contains both a better finisher and a farmer. The penalty limits how far the policy moves and does not select which way. If the proxy gradient points at the farmer, a moderate KL budget delays the damage and does not aim the update at the true reward.

## What would make this ledger wrong as a whole

The predictions share one bet: in this code, update size in KL and the support of the data (states visited, actions sampled, time observed) explain the outcomes, and the pre-training summaries (linear learning-rate scaling, the product ηλ, depth as capacity, the river valley, a single KL-to-reference curve) do not. If the results instead line up with those summaries, the revisions should say so directly and the report should not drag the outcomes back onto this bet.
