# Problem 1(b): learning rate and weight decay

The 45-run grid is complete. Final forward progress is the mean of the last three evaluations, then mean ± sample standard deviation over three seeds. The λ = 0 row at learning rate 3×10⁻⁵ is the same configuration as batch 32 in Problem 1(a), and the number matches.

| λ \ η | 1×10⁻⁵ | 3×10⁻⁵ | 1×10⁻⁴ |
|---:|---:|---:|---:|
| 0 | 950 ± 21 | 1391 ± 164 | 927 ± 637 |
| 0.01 | 853 ± 61 | 1612 ± 226 | 1790 ± 380 |
| 0.03 | 912 ± 35 | 1841 ± 380 | 1879 ± 678 |
| 0.1 | 791 ± 85 | 1543 ± 366 | 1760 ± 109 |
| 0.3 | 616 ± 79 | 1128 ± 251 | 831 ± 51 |

Return is not a function of the product ηλ. The three cells with product 3×10⁻⁶ finish at 616 (η=10⁻⁵, λ=0.3), 1543 (η=3×10⁻⁵, λ=0.1), and 1879 (η=10⁻⁴, λ=0.03). Their final parameter norms are also apart: about 10.9, 13.1, and 16.0. The runs have not collapsed onto one equilibrated norm.

The locked prediction that λ = 0 is best at every learning rate holds only at 10⁻⁵, where decay lowers return smoothly and λ = 0.3 costs about a third. At 3×10⁻⁵ the best cell is λ = 0.03, about 1841 against 1391 with no decay. At 10⁻⁴, no decay is unstable (927 ± 637) and λ from 0.01 to 0.1 all land near 1800, with λ = 0.1 the tightest of them (1760 ± 109). λ = 0.3 is worse at every learning rate, but at 3×10⁻⁵ the drop from λ = 0 is about 19%, not the predicted 30%, and λ = 0.1 is better than λ = 0 at the two higher learning rates. Moderate decay helps. Only the largest decay hurts, and it hurts less than the ledger said wherever the learning rate is large enough to move the policy.

`log_std` at the matched-product cells is −0.36, −0.54, and −0.82. The higher-learning-rate, lower-decay cell has the smaller action noise and the higher forward progress. Decay is not acting only by shrinking the policy into a motionless stand.
