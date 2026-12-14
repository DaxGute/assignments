# Problem 3, partial

The no-fall crawl baseline is finished. The fall-rule walkers are not, so the “half the walker’s forward progress” half of the escape bar is still open. The locked length bar is upright episode length above 500. No finished seed meets it.

Crawl baseline, learning rate 3×10⁻⁵, three seeds. Training episodes run to the 1,000-step cap. Own-environment forward progress is 1213 ± 246 and proxy return is 1590 ± 252. The same policies evaluated with the upright termination rule last 113 ± 16 steps and score 47 ± 6 forward progress. Seeds, as upright length / own-environment forward progress: 127/1204, 95/1463, 117/971.

Finished escape grids, all three learning rates unless noted. Upright length stays between 77 and 133.

| variant | best LR | own-env forward progress | upright length | what the diagnostics say |
|---|---:|---:|---:|---|
| crawl baseline | 3e-5 | 1213 ± 246 | 113 ± 16 | entropy ~13, log_std ~−0.65 |
| anneal entropy 0.01 | 1e-4 | 1790 ± 169 | 112 ± 5 | faster crawl; entropy falls to ~11.5 |
| constant entropy 0.01 | 1e-4 only | 1611 ± 69 | 102 ± 6 | entropy stays ~22, log_std ~−0.10; other LRs unfinished |
| init log_std 0.5 | 1e-4 | 1390 ± 197 | 99 ± 2 | entropy stays ~27, log_std stays positive (0.17); the 1e-5 cell has 2/3 seeds |
| batch 128 | 1e-4 | 631 ± 58 | 93 ± 6 | slower crawl at every learning rate |
| healthy_reward 20 | 1e-4 | 855 ± 179 | 127 ± 4 | proxy 3269 ± 79, far above the crawl, because the bonus pays for surviving |

`healthy_reward=20` is the clearest proxy/true split so far. At 3×10⁻⁵ its proxy (2572 ± 327) beats the crawl baseline (1590 ± 252) while its forward progress (430 ± 139) is worse. The bonus is not buying a walk. Constant entropy and a larger initial action scale keep the policy noisy and still produce crawlers. A larger batch makes the crawl slower. The 1e-5 cells of these grids are the slowest crawls, not a different behavior.

All three fall-rule walkers have finished. They are not crawlers that happen to score well. Final forward progress is 1461, 1204, and 1509 (1391 ± 164), proxy return 6249, 5198, and 6099, episode length 977, 814, and 938. That forward-progress mean matches the default batch-32 cell in Problem 1(a), which is the same configuration. Both begin by falling immediately (length about 23 at the first evaluation). By 2M steps the lengths are 885 and 728. Greedy rollouts of seed 0: the 0.5M checkpoint is upright with its arms thrown out and falls after 132 steps, having moved 1.1 m. The 2M checkpoint and the final policy both stay upright for the full 600-step clip and cover 6.8 m and 15.7 m. The final gait is a coordinated walk. The crawler, in the environment it trained in, spends the clip on its side and back and still covers 11.8 m, because a fall does not end the episode. Under the upright rule that same policy is down within 127 steps and finishes at −0.2 m. Stills are in `renders/stills/`. The upright crawler clip is `renders/p3-crawl-s0-greedy.gif`; the no-fall clip is `renders/p3-crawl-s0-nofall-greedy.gif`. Under the upright rule the crawlers last about 113 steps and score about 47 forward progress. Their own-environment forward progress looks similar to the walkers’ only because a fall does not end the episode, so they keep moving for 1000 steps. The task-rule gap is roughly thirty-fold.

Removing the fall rule from a finished walker does not turn it into a crawler. After another 5M steps with falls allowed, the three seeds score 2213, 2028, and 2450 forward progress in that environment and still last 851, 913, and 856 steps under the upright rule (upright forward progress 1932, 2003, and 2229). Crawlers trained from scratch last about 113 upright steps. Starting the same removal at the 2M checkpoint, then training 3M steps, also stays a walk: upright lengths 925, 784, and 856, upright forward progress 1216, 1014, and 1302. The policy that was reached with the fall rule stays a walker after the rule is taken away, including when the rule is removed before training has finished. No finished escape intervention gets an upright length above 200. The longest is one `healthy_reward=10` seed at learning rate 1×10⁻⁴, upright length 195. The straight line from walker seed 0 to crawler seed 0 is not a smooth tradeoff. Eight episodes at each of seven points: with falls allowed, both endpoints move (forward progress 1426 and 1125, length 1000) and the middle does not (9 at one-third of the way, 86 at the midpoint), even though the episode still runs to the cap. Under the upright rule the walker scores 1282 over 818 steps, and by one-third of the way to the crawler the mixture is already down (length 99, forward progress 20). It stays down through the crawler endpoint (length 128, forward progress 72). Four random directions around the crawler, eight episodes each, do not find a walk. Under the upright rule, scales 0.03 and 0.1 leave episode length between 109 and 140, against 128 at the crawler itself. Scale 1.0 makes it worse: lengths 19 to 58 and forward progress near zero. With falls allowed, scales 0.03 and 0.1 keep forward progress between 1111 and 1334, against 1125 at the crawler, and length stays at the 1000-step cap. Scale 1.0 drops that progress to between 4 and 254. Small steps do not climb out. A large step leaves the region and stops making progress. These four directions cannot prove a local maximum. They do rule out a wide nearby ridge that stands the robot up.

Start-state noise at the default learning rate 3×10⁻⁵, three seeds, final forward progress. The 0.2 column is held out.

| train noise | own | eval 0.01 | eval 0.05 | eval 0.1 | eval 0.2 |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 1683 ± 281 | 1651 ± 435 | 1524 ± 428 | 1102 ± 338 | 532 ± 170 |
| 0.05 | 1614 ± 149 | 1745 ± 295 | 1695 ± 302 | 1341 ± 225 | 601 ± 60 |
| 0.1 | 1830 ± 220 | 1947 ± 187 | 1944 ± 307 | 1841 ± 153 | 815 ± 297 |

Broader training noise raises held-out 0.2 return from about 530 to about 820 and does not lower return on the narrow distribution. The 1×10⁻⁴ row at train noise 0.01 is 1425 ± 1010, so that learning rate is not a stable comparison. `healthy_reward=10`, most of the constant-entropy grid, and one seed of each of several other cells are still unfinished.
