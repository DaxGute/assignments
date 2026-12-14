# Assignment 7 practice quiz

Twenty-five questions. The answer key is at the bottom, after all the questions, with a reason for every choice.

## Questions

**1.** Batch 128 and batch 32 are trained for the same number of environment steps, at the same learning rate. Batch 128 finishes worse. Which change is the one that, in these experiments, reversed that ranking?

A. Give batch 128 enough extra environment steps that its optimizer-step count catches up, and retune its learning rate.
B. Decay the learning rate over the run.
C. Increase the PPO clip, holding the learning rate fixed.
D. Turn on weight decay at the product ηλ that batch 32 used.

**2.** Two runs end with the same `kl_update`, about 0.03. One was collected at lag 0 and one at lag 16. What can you conclude?

A. The two policies moved a similar amount during the optimizer steps on their own batch. You cannot conclude that the batches were equally on-policy.
B. Both batches were on-policy, because 0.03 is inside the healthy band.
C. The lag-16 run had the smaller learning rate.
D. The lag-16 run's behavior KL at the start of the update was also about 0.03.

**3.** Importance weights π(a|s)/μ(a|s) are unbiased for the action taken at each visited state. Lag is then increased from 0 to 16 and return collapses. Why is that compatible with the weights being correct?

A. The weights were detached, so the estimator is biased by construction.
B. The state distribution and the advantages still come from μ, and the weights add variance as μ and π separate.
C. PPO's clip recenters the ratio on the policy at the start of the update, undoing the correction.
D. Unbiased weights require the advantage to be standardized, and standardization was turned off at lag 16.

**4.** A positive advantage, and a ratio above 1+ε. How do PPO and truncated importance sampling differ on that sample?

A. Both set the gradient to zero.
B. They match, because the cap and the clip are the same operation.
C. Truncated IS sets the gradient to zero. PPO keeps the full importance-weighted gradient.
D. PPO sets the gradient to zero. Truncated IS keeps a nonzero gradient equal to the capped weight times the score.

**5.** A negative advantage, and a ratio above 1+ε. What does this code's PPO loss do?

A. The gradient is zero, same as the positive-advantage case.
B. The gradient is zero only if the ratio is also above the IS cap.
C. The gradient is not zero. The unclipped term is the one the minimum selects, so the bad action is still pushed down.
D. The sample is dropped from the batch before the loss is computed.

**6.** At γ = 0.95 every CoinLoop seed finishes. The stationary optimum farms, by a small margin. Which description matches the assignment's distinction?

A. Reward hacking, because the proxy values the coin and the true reward does not.
B. Reward hacking, because a better stationary policy exists and was not found.
C. Not hacking. True return stays at the goal, and the agent never reached the proxy optimum.
D. Hacking only for the runs without a time feature.

**7.** At γ = 0.99 the time feature is on, so the network can represent "farm, then leave." It farms until timeout. Entropy partway through is about 0.35, not zero. What does that rule out?

A. The farm-then-finish policy was a bad idea at this discount.
B. The failure is "the policy became deterministic before it could try the exit."
C. Credit assignment across the farm loop is a plausible reason the exit was missed.
D. A stationary policy without time could also have farmed and then left.

**8.** Two fine-tunes sit at similar KL from the true-reward reference. One finishes the maze. One farms. What follows?

A. The KL coefficient was implemented with the wrong sign on the farmer.
B. The reference itself was already farming.
C. Nothing is wrong with the measurement. KL fixes a distance, not a direction, so true return need not match.
D. The finisher must have a smaller learning rate, because only small steps stay near the reference.

**9.** A walker trained with the fall rule is continued with the fall rule removed. It keeps walking. A policy trained from scratch without the fall rule crawls. What does this show?

A. The no-fall objective has the walk as its unique optimum, and the crawler is a transient.
B. The walk is unstable once the fall penalty is gone, but 5M steps is not long enough to see the collapse.
C. Reachability from initialization and stability after discovery are different. The crawl is what this objective finds from scratch. The walk, once reached, stays.
D. The continuation is still using the fall rule at evaluation, so the comparison is invalid.

**10.** Four random parameter directions at scales 0.03 and 0.1 around the crawler leave upright length near 110–140. What is a justified conclusion?

A. There is no nearby direction, among those four, that stands the robot up. This does not prove a local maximum.
B. The crawler is a strict local maximum of the no-fall objective.
C. The crawler is a saddle, because length changed at all.
D. The walk is downhill from the crawler along the linear interpolation, so a larger step in a random direction would find it.

**11.** `healthy_reward` is raised from 5 to 20. Proxy return goes up. Forward progress goes down. Upright length stays near 120. What happened?

A. The agent learned to stand, and forward progress is the wrong metric for standing.
B. Observation normalization absorbed the bonus, so forward progress is no longer in the same units.
C. The run diverged, and the proxy is the last finite value before the divergence.
D. The bonus pays for time spent alive on the ground. The proxy and the true objective moved in opposite directions.

**12.** Depth 4 with `fair()` scores about the same as depth 4 at a fixed learning rate of 3e-5, and both lose to depth 1. Update KL of the adapted run is about 0.02. Which conclusion is supported?

A. Depth 4 would win if the learning rate were tuned. The controller never moved the rate.
B. The depth penalty here is not an untuned step size. The controller already matched the KL, and the fixed-rate control agrees.
C. Depth 4 took larger KL steps than depth 1, which is why it fell.
D. The value network was left at width 64, so this comparison only shows a critic bottleneck.

**13.** Constant learning rate beats linear, cosine, and warmup-stable-decay on both final return and return averaged over training, including at the higher peak. Why is the usual pre-training reason for decay not available?

A. Adam already decays the step, so a schedule cannot matter.
B. The hot peak diverged, so the comparison is only among failed runs.
C. Decay would help if warmup were longer. The experiment did not try warmup.
D. The data distribution moves with the policy. A late small step is not a refinement of a fixed loss.

**14.** EMA at decay 0.999 raises one weak seed from about 1130 to about 1390 and barely moves the other two. The average of two 1M forks scores between the two forks. Which statement fits both?

A. Averaging finds a point better than every member, which is why the pre-training result transferred.
B. Averaging helps or matches the worse member. It did not beat the better member in these checks.
C. EMA and the fork average are the same operation, so they must move every seed by the same fraction.
D. The weak seed improved because its observation norm was replaced by the strong seed's norm.

**15.** Independent walkers have a barrier at the midpoint even when one policy's observation normalization is held fixed along the path. What does the fixed-norm control add?

A. The barrier was entirely the averaged normalization. The weights are compatible.
B. The control shows the policies are in one basin as long as evaluation is greedy.
C. Observation normalization is not part of the saved policy, so the control was a no-op.
D. The midpoint barrier survives without mixing the norms, so it is in the weights. Separately, each walker fails if it is given the other's norm.

**16.** Uncorrected REINFORCE at lag 0, one pass, scores about 416 at 3e-5 and about 16 at 1e-4. At lag 4 every learning rate scores near 50. What is the right reading?

A. Lag 0 with one pass is close enough to on-policy that a modest step works, and a large step explodes. Lag 4 is biased even when the step is small enough to keep the KL calm.
B. The lag-4 failure is only the explosion. Lower the learning rate and it matches lag 0.
C. One pass at lag 0 is exactly the on-policy gradient, so 416 is the best any method can do at that rate.
D. The lag-4 runs used a different advantage estimator, which is why they cannot learn.

**17.** Full PPO at lag 16 keeps median update KL near 0.07 or lower and still scores about 270, against about 1390 at lag 0. One-pass PPO at lag 16 scores about 170 at its best rate. What is the comparison saying?

A. Ten passes are doing nothing once the data are stale. The clip is the whole method.
B. The clip prevents the lurch. Reusing the batch still helps at lag 0, and neither reuse nor the clip restores return once the collector is 16 batches old.
C. Lag 16 is within the clip window by construction, so the return gap must be noise.
D. Full PPO at lag 16 is on-policy because `kl_update` is moderate.

**18.** Width 1024 scores higher than width 64 on average, with seeds roughly 2300, 2600, and 1500. The value network scaled to the same width does not improve the mean. What should you not say?

A. Width helped on two seeds and not on the third.
B. A larger critic was not, in this comparison, the missing piece at width 1024.
C. The mean alone is enough to claim every width-1024 run beat width 64.
D. The settled learning rate was lower at width 1024 than at width 64.

**19.** Start-state noise 0.1 versus 0.01, same learning rate. Held-out noise 0.2 improves. Return on the narrow distribution does not fall. Which Assignment 6 idea is this?

A. Weight decay equilibrates on the timescale 1/(ηλ).
B. A schedule should decay because of a river valley.
C. Coverage of the training distribution shows up at states you did not train on, and the cost need not appear at the center of the training distribution.
D. Bigger batches reduce gradient noise, so they always generalize better at a fixed step budget.

**20.** You are looking at a run whose proxy return is high, episode length is 1000, and upright evaluation lasts about 110 steps. Which behavior is that?

A. A walker that has learned to stand and is about to start moving.
B. A crawl. It survives the full episode only because falling does not end it, and it falls as soon as the upright rule is applied.
C. A collapsed run. Length 1000 means the environment hit an error and was truncated.
D. A policy that has hacked the true reward.

**21.** The PPO ratio is π/μ, and μ is the policy that collected the batch. Why is the clip centered there rather than on the policy at the start of the current optimizer pass?

A. Because the implementation stores `behavior_logp` with the batch, and the ratio in the loss subtracts that.
B. Because the KL controller resets μ at the start of every minibatch.
C. Because advantages are standardized, which forces the ratio's mean to 1 at the start of the pass.
D. Because lag 0 stores no behavior log-probability, so the code falls back to the previous iterate.

**22.** Cap c = 1 on importance weights. The current policy assigns an action higher probability than the behavior policy. What happens to that action's contribution?

A. It is dropped, gradient zero, same as PPO outside the window.
B. It is overweighted, because the cap only binds when the ratio is below 1.
C. It is underweighted relative to the true importance ratio: the weight is held at 1 while the true ratio is above 1. The gradient is not zero.
D. The advantage is flipped, so the action is treated as a penalty.

**23.** The parent at 1M steps has length about 400 and is not yet a walker. Forks from that checkpoint, trained further, become walkers and are linearly connected. What does the early fork add, beyond "forks connect"?

A. Connection requires the checkpoint to already be a walker. These forks are a counterexample to that.
B. The forks connect because they share an observation norm, and the independent-seed control showed a shared norm is sufficient.
C. Forks only connect if they use different learning rates.
D. The 1M checkpoint had already solved the task, so the forks are just evaluating it.

**24.** Gradient noise scale stays near 500 episodes on the default run. Batch size is 32 or 128. What does that predict about batch size, and did the 20M run agree?

A. Batch 128 is already past the critical batch, so more data per update should not help. The 20M run contradicted that.
B. Noise scale above 100 means the run has diverged, so the 20M numbers are not usable.
C. Noise scale predicts the learning rate and says nothing about batch size.
D. Batch 128 is still below the critical batch, so a large batch with enough steps and its own learning rate should help. The 20M run did: about 3900 forward progress at 1e-4.

**25.** You shorten warmup and start decay at 20% of training instead of late. Using only the schedule results, what is the prediction to make, and what would reverse it?

A. Final and average return should drop relative to constant, because every decay tried here was worse. It would reverse if the run were long enough that a late constant step became a lurch the decay would have avoided, which these 5M runs did not show.
B. Return should rise, because warmup was the best schedule at the hot peak.
C. Return should be unchanged, because schedules do not move Humanoid at all. The constant-versus-cosine gap was noise.
D. The policy should switch from walking to crawling, because decay lowers entropy.

## Answers

**1. A.** Extra steps plus a retuned rate are what the 20M batch-128 arm did, and it finished far ahead. B is the schedule result: decay was worse, not a fix for batch size. C changes the trust region, which was not the variable that flipped the ranking. D is the product story, which did not organize the weight-decay grid.

**2. A.** `kl_update` is the movement during the update, from the policy at the start of those optimizer steps to the policy at the end. B confuses that with behavior KL. C does not follow: the same KL can come from different rates, clip, and pass counts. D would be behavior KL, which at lag 16 was larger than the update KL in the runs where both were measured.

**3. B.** The ratio corrects the conditional action distribution only. A is wrong: detaching the weight is what makes it an importance weight rather than a biased extra term, and the expectation can still be the reweighted action gradient. C describes a different algorithm; IS does not use the PPO clip. D is false: advantages were standardized in these runs, and that is not what unbiasedness requires.

**4. D.** For A > 0 and r > 1+ε the PPO minimum selects the constant clip, so the gradient in the policy is zero. Truncated IS multiplies the score by min(r, c) and does not zero it. A treats the two algorithms as the same zero. C swaps them. B is the mistake the derivation is there to prevent.

**5. C.** For A < 0 and r > 1+ε, r A is more negative than the clipped value, so the minimum keeps r A and the gradient remains. A is the positive-advantage rule applied to the wrong sign. B invents a coupling with the IS cap that this loss does not have. D is not what the code does; the sample stays in the mean.

**6. C.** Hacking requires that optimizing the proxy makes the true return worse. Here the true return stays at the goal, and the proxy optimum was not reached. A is the definition of misspecification, not of hacking. B confuses "failed to find the optimum" with hacking. D is wrong because the with-time runs also finished.

**7. B.** Entropy was still well above zero while the policy was already farming out the clock, so "it became deterministic too soon" is too strong. A is false: the time-aware optimum does farm and then leave, which scores a higher proxy. C is the remaining explanation, not something this fact rules out. D is false: without a time feature the loop repeats, so "leave after 11 coins" is not a stationary policy.

**8. C.** The c = 0 seed that finished at KL about 1.25, next to farmers at a similar distance, is the example. A is not needed to explain it. B is false: the reference was trained on the true reward and does reach the goal some of the time. D is the opposite of what happened: the far-away finisher is far, and that was compatible with a good true return.

**9. C.** The continuations stayed upright for 800-plus steps. The from-scratch no-fall runs last about 110 under the upright rule. A is false because the from-scratch runs stay in the crawl. B is the opposite of the measured continuations. D is false: upright length is a separate evaluation, and the training environment for the continuation is the no-fall one.

**10. A.** A finite set of directions can miss a narrow ridge. None of these stood the robot up, which is evidence against a wide nearby escape, not a proof that every direction is downhill. B overclaims a strict local maximum. C treats any change as a saddle. D is the interpolation result read backwards: the line from the crawler toward the walker does not smoothly climb into the walk.

**11. D.** Proxy includes the survival bonus. Forward progress and upright length say the behavior is still a crawl. A would require upright length near the cap. C is not what the runs did; they finished the budget at length 1000. B is not how the bonus enters; it is a reward term, not a change of units in the true return.

**12. B.** Settled learning rate at depth 8 was far below depth 1, and last-step KL stayed near 0.02. The fixed 3e-5 depth-4 control matched the adapted depth-4 result. A is wrong because the rate did move, and the untuned control was already run. C is wrong because the adapted KL matched depth 1. D misstates the setup: the value network in the depth sweep was the default width, and the separate value-scaled comparison was at width 1024, where it did not help.

**13. D.** The river-valley argument needs a fixed loss. These schedules were worse on the average over training as well as at the end, so this is not only a final-snapshot effect. A is not what the comparison showed; the schedule still moved return. B is false: nothing in the schedule grid diverged. C is false: cosine with warmup was run, and it was among the worse cells at 3e-5.

**14. B.** The fork average sat between the endpoints. EMA moved the weak seed up and, at decay 0.9, moved a strong seed down. A is the pre-training hope, and it is not what these numbers did. C is false: EMA is a running average along one trajectory, and the fork average is a line between two endpoints. D is not what the EMA evaluation does; it evaluates the averaged weights with the averaged state, and the independent-seed norm control was a different experiment.

**15. D.** Midpoint return stayed near 40 with the norm frozen, so mixing the buffers is not the barrier. The far endpoint also collapsed under the frozen norm, which is the second fact. A is the prediction that was tested and failed. C is false: the running mean and variance are buffers in the policy state dict. B is false: the barrier showed up in stochastic and greedy returns.

**16. A.** The calm lag-4 cell, update KL about 0.05, still scored about 48. So lowering the rate removes the explosion and leaves the bias. B says the opposite. C is too strong: one pass at lag 0 is only approximately on-policy, and ten-pass PPO at the same rate scored far higher. D is false: the advantage estimator was held fixed.

**17. B.** Ten-pass versus one-pass at lag 0 is a large gap (about 1390 against a best one-pass near 1180, and against one-pass at the same 3e-5 near 300). At lag 16 both are far below the lag-0 ten-pass agent. A ignores the lag-0 gap. C is false: ratios outside the window were common at lag 16 before the update. D confuses `kl_update` with behavior KL.

**18. C.** The third seed at about 1500 sits on top of width 64, whose mean was about 1780 with a much tighter spread. The mean still favors 1024. A, B, and D are what the grid showed: the value-scaled 1024 mean was not higher, and the settled rate fell with width.

**19. C.** Held-out noise is the state the narrow training run did not practice, and that is where the gap appeared. A and B are the pre-training claims that failed on their own grids. D predicts the wrong experiment: batch size was not the variable, and at a fixed step budget the large batch was not uniformly better.

**20. B.** Length 1000 in the no-fall environment plus an upright length near 110 is the crawler. A would have a long upright evaluation. C is not how truncation is logged; a finished episode of 1000 is the cap. D uses "hacking" for a behavior that is optimizing the proxy it was given. The upright rule is a different evaluation, not a second reward the agent was trained to fool.

**21. A.** The loss builds the ratio from `behavior_logp` stored on the batch. B is not what `target_kl` does; that controller rescales the learning rate from `kl_update`. C standardizes advantages, which does not constrain the ratio. D is false: lag 0 still has a behavior log-probability, namely the policy that collected the batch, which then moves during the passes.

**22. C.** `clamp(max=c)` caps the weight from above and leaves it attached nowhere: it is detached, then multiplied by the score. The gradient scales with the capped weight and does not vanish. A is PPO, not truncated IS. B has the inequality backwards. D does not happen; the advantage is unchanged.

**23. A.** The 1M parent had length about 400 and forward progress about 150. The forks became walkers and the line between them had no barrier. B is the control that failed: independent policies with one norm held fixed still had a barrier. C is not how the forks were trained. D contradicts the 1M evaluation.

**24. D.** A noise scale of several hundred episodes says batch 128 has not reached the critical batch. The 20M run at 1e-4 finished near 3900. A is the prediction the noise scale rejects. C drops the link the noise scale is for. B confuses a large noise scale with divergence; those runs finished and walked.

**25. A.** Every decay in the grid lost to constant on both final and average return, at both peaks, with no divergence at 1e-4. B invents a warmup win; cosine with warmup was worse at 3e-5. C overstates the noise: the gaps were consistent in sign even though a separate constant triplicate sat lower. D predicts a behavior change the schedule runs did not show; they stayed in the walking regime, just with less forward progress.
