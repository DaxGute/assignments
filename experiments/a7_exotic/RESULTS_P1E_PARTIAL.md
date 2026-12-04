# Problem 1(e), partial

The parent and the three independent seeds are finished. The four forks are queued. Interpolation has not been run.

The parent, seed 0, finishes at forward progress 1312, proxy 5851, length 927. At 1M steps it is not yet a walker: forward progress 149, length 422. At 2.5M steps it is: forward progress 807, length 931. The forks at 1M therefore start before the gait exists. The forks at 2.5M start from a policy that already stays up.

Independent seeds, the same configuration with no averaging, finish at 1312, 2023, and 1928 (1754 ± 386). Seed 0 matches the parent, as it must.

EMA evaluated on its own weights, against the raw policy:

| decay | raw seeds | EMA seeds |
|---|---|---|
| 0.9 | 1160, 2056, 1858 | 1377, 2077, 1614 |
| 0.99 | 1337, 1365, 1384 | 1263, 1402, 1494 |
| 0.999 | 1449, 1133, 1528 | 1455, 1392, 1442 |

Averaging does not raise the mean. It moves the weak seed up and, at decay 0.9, moves a strong seed down (1858 to 1614). The slowest average lifts the 1133 seed to 1392 and leaves the other two almost unchanged.

Linear interpolation between the independent seeds, seven points, eight episodes, has a barrier on every pair. Forward progress at the endpoints is about 1116, 2107, and 2127, with episode lengths 772 to 884. At the midpoint every pair falls: forward progress 44, 29, and 58, lengths about 70 to 85, and every episode terminates. The same path with seed 0's observation-normalization buffers held fixed still falls at the midpoint (forward progress 38, 40, and 56). The averaged statistics are not the barrier. The weights themselves do not mix. Freezing the buffers does break the far endpoint: the other policy, evaluated with the first policy's normalization, scores about 60 and falls. Each walker needs its own statistics, and that is a separate fact from the interpolation barrier. These are eight-episode checks.

The two forks from the 1M checkpoint are finished. Both become walkers: final forward progress 1344 and 1251, lengths 973 and 954, after 4M further steps. The parent at that checkpoint was not yet a walker (forward progress 149, length 422). The straight line between the two forks has no barrier. Eight-episode forward progress along the path is 1435, 1385, 1222, 1374, 1273, 1235, 1241, and episode length stays between 897 and 1000. Greedy forward progress stays between 1540 and 1592 at every point. Their uniform average scores 1374, the same as the midpoint: better than the worse endpoint, not better than the better one. The same protocol put independent seeds on the floor at the midpoint. Sharing the 1M weights connects the policies. Sharing only the observation normalization, which the earlier control already tested, does not. The two forks from 2.5M are also connected. They finish at 1146 and 1236 and were already walking at the first evaluation (689 and 843). Eight-episode forward progress along the path is 1286, 1324, 1292, 1207, 1319, 1335, 1337, with length staying between 896 and 1000. The average scores 1207. Forking either before or after the gait exists produces policies that mix. Independent seeds, which never shared a checkpoint, do not.
