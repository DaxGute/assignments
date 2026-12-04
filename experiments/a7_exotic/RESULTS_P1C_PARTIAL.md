# Problem 1(c), partial

The fair width-64 depth sweep is complete, including the depth-1 baseline. Width 16 is still missing one seed. Widths 256 and 1024, and the value-scaled width-1024 runs, are not on the volume yet. Final forward progress:

| network | procedure | final forward progress | settled learning rate | last update KL |
|---|---|---:|---:|---:|
| width 64, depth 1 | fair, start 2e-5 | 1783 ± 76 | 3.0e-5 | 0.023 |
| width 64, depth 2 | fair, start 2e-5 | 1517 ± 333 | 2.7e-5 | 0.027 |
| width 64, depth 4 | fair, start 2e-5 | 1243 ± 190 | 1.6e-5 | 0.020 |
| width 64, depth 8 | fair, start 2e-5 | 1388 ± 127 | 8.9e-6 | 0.023 |
| depth 1, untuned | fixed 3e-5 | 1754 ± 386 | 3.0e-5 | 0.024 |
| depth 4, untuned | fixed 3e-5 | 1237 ± 56 | 3.0e-5 | 0.053 |

`fair()` holds the last-step KL near 0.02 by cutting the learning rate as depth grows. Depth 8 settles near 9×10⁻⁶, about a third of the depth-1 rate, close to a square-root reduction over an eight-fold increase in depth and not a linear one. The depth-4 penalty is not an untuned-learning-rate artifact: the fixed 3×10⁻⁵ control scores 1237 ± 56, the same as the adapted run. Depth 1 at that fixed rate scores 1754 ± 386, matching the fair depth-1 mean with a much larger seed spread. Deeper nets are not failing by taking larger KL steps. The controller already prevents that. The width sweep is now complete. `fair()` again holds the last-step KL near 0.02, and the settled learning rate falls as width grows:

| width | final forward progress | settled learning rate |
|---:|---:|---:|
| 16 | 1040 ± 117 | 5.3e-5 |
| 64 | 1783 ± 76 | 3.0e-5 |
| 256 | 1823 ± 165 | 1.2e-5 |
| 1024 | 2139 ± 563 | 5.0e-6 |
| 1024, value network scaled too | 1986 ± 533 | 5.0e-6 |

From width 64 to 1024 the learning rate drops by a factor of six while width grows by a factor of sixteen. That is a bit steeper than a square-root rule and far from linear. Width 256 does not beat width 64 (1823 ± 165 against 1783 ± 76). Width 1024 does, but the seeds are 2287, 2614, and 1518, so one run never leaves the width-64 range. Scaling the value network with the policy does not add anything: 1986 ± 533 against 2139 ± 563. The depth penalty and the width gain are different facts. Extra depth is worse at the KL the controller chose. Extra width is flat until 1024, and then only on two of three seeds.
