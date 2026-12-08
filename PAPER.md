# Raising Muon's Momentum Needs Only a Small Learning-Rate Cut

## Abstract

Raising Muon's momentum calls for only a small cut in its learning rate. From momentum 0.5 to 0.95 the momentum memory 1/(1-b) grows 10x, but the best learning rate falls only 1.4x in short fresh runs; the largest drop, about 2x, is in the longest runs. For SGD, Smith et al. (2017) showed that the step that matters is lr/(1-b), which would call for a 10x cut; we found no measurement of it for Muon. We fit the best learning rate against momentum in small-scale runs and score five published rules for moving it. The fitted exponent grows with run length (warm-started runs sit below the trend), and a log-steps fit on 2-layer runs predicts held-out 3-layer runs far better than the SGD rule. Above momentum 0.95 the best learning rate stops falling, though many 3-layer cells at 0.99 sit at the grid edge. Keeping the learning rate stays close to the best; the SGD rule costs the most. Main limit: 18.5k-291k parameters, one learning rate shared by Muon and the Adam parts, no GPU check.

![](figs/fig1_main.png)

**Figure 1.** Muon's best learning rate falls far more slowly with momentum than the SGD rule lr/(1-b) predicts; the weakest case is the 3-layer, 2,048-step run, where it falls 4.7x from 0.5 to 0.975 against 20x for the SGD rule. (a) Best learning rate (parabola in log learning rate through the lowest-loss point and its two neighbours) against momentum b, in 4 settings; the dashed line is the SGD rule started from the width-32, 200-step curve at b = 0. Open circles: the lowest loss sat at the edge of the learning-rate grid, so the true best lies beyond it. (b) The exponent p in "best learning rate proportional to (1-b)^p", fitted over b = 0.5-0.95 in each setting, against training steps; the line is fitted on the 2-layer runs only, and the 3-layer runs are held out. Warm-started runs sit below the line. (c) Loss above the best when a learning rate tuned at b = 0.9 is moved to b = 0.95 by each rule, averaged over settings; the SGD rule's bar for 2-layer runs is a lower bound because its learning rate fell below the grid in 5 of 33 settings.

## 1 Introduction

Momentum averages past gradients: with momentum b = 0.9 the update remembers about 1/(1-b) = 10 recent gradients, with b = 0.99 about 100. For plain SGD with momentum this memory also multiplies the step: a steady gradient g gives an update of size lr·g/(1-b), so raising b from 0.9 to 0.99 makes each step 10x larger. The standard advice is therefore to keep lr/(1-b) fixed and cut the learning rate 10x when momentum goes from 0.9 to 0.99 (Smith et al. 2017; Fu et al. 2023).

Muon (Jordan et al. 2024) orthogonalizes its momentum buffer before each step, which replaces the buffer by a matrix whose singular values are all near 1. The size of the buffer then no longer sets the size of the step, so the 1/(1-b) factor has no direct reason to survive. If it does not, people who change Muon's momentum (for example from 0.95 to 0.9 in short runs) can keep their tuned learning rate instead of sweeping it again.

We ask how Muon's best learning rate changes with momentum, and whether lr/(1-b) stays fixed. We fit the best learning rate as proportional to (1-b)^p in each of 87 settings: the SGD rule says p = 1, a view where orthogonalization removes the coupling says p = 0. We find:

1. **The best learning rate falls far less than the SGD rule says.** Over b = 0.5-0.95, where 1/(1-b) grows 10x, the best learning rate falls a median 1.4x in fresh 2-layer runs (p = 0.14), 2.1x in fresh 3-layer runs of up to 8,192 steps (p = 0.28) and 1.15x in warm-started runs (p = 0.06) (Section 3.1).
2. **The exponent grows with run length.** A fit p = -0.30 + 0.108 ln(steps) on 2-layer runs predicts the held-out 3-layer runs with mean error 0.079, against 0.217 for a constant exponent and 0.643 for the SGD value p = 1 (Section 3.2).
3. **Above b = 0.95 the best learning rate stops falling.** In 38 new runs at b = 0.975 and 0.99 the best learning rate stays within 0.78-1.07x of its value at 0.95, where the SGD rule says 0.5x and 0.2x (Section 3.3).
4. **Keep the learning rate when moving momentum by small amounts.** Moving a learning rate tuned at b = 0.9 to b = 0.95 by keeping it costs 0.004 loss in 2-layer runs; the SGD rule costs 0.060 or more (Section 3.4).

Who it is for: anyone who changes Muon's momentum and wants to know whether the learning rate needs a new sweep.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (5 Newton-Schulz steps, update scale 0.2 times the square root of the larger matrix side) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. One learning rate drives both; the momentum b is Muon's only. The buffer is m = b·m + g; Nesterov momentum uses g + b·m as the update direction, plain momentum uses m. Schedule: 5% warmup, then cosine decay; no weight decay. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens and 64-token windows.

**Runs.** 2,879 runs enter the analysis, of which 38 are new; the rest come from an earlier small-scale study of Muon's momentum on the same model, code and data. They form 87 settings, each a learning-rate sweep (at least 3 values, steps of 2^0.5) at 3 or more momenta with everything else equal. Three families: fresh 2-layer runs (widths 16-64, batch 2-32, 15-300 steps; 42 settings), fresh 3-layer runs (width 64, batch 4-128, 64-8,192 steps; 27 settings) and warm starts (width 32, 50-400 steps, started from checkpoints of a base run trained for 300-3,600 steps; 18 settings). Models have 18.5k-291k parameters. The new runs add momentum 0.975 and 0.99 at width 32 (batch 4 with 200 steps, batch 8 with 100 steps), 9 learning rates each.

**Best learning rate and exponent.** In each sweep the best learning rate comes from a parabola in log learning rate through the lowest-loss point and its two neighbours. When the lowest loss sits at either end of the grid we mark the point as an edge and leave it out of every fit. The exponent p is the slope of log best learning rate against log(1-b), fitted on the interior points of a setting (at least 3 points).

**Scoring a rule.** Each rule takes the best learning rate tuned at b = 0.9 and moves it to a higher momentum. Its cost is the loss at the rule's learning rate (parabola in log learning rate through the 3 nearest swept points) minus the best loss of that momentum's sweep. A learning rate outside the swept range is scored at the nearest swept value and marked ≥, a lower bound. Only Nesterov settings whose best learning rate at 0.9 is interior are scored.

## 3 Results

### 3.1 The best learning rate falls far less than the SGD rule says

| Family | Settings | Median p | Middle half of p | Best lr at 0.5 / best lr at 0.95 |
|---|---|---|---|---|
| Fresh 2-layer, Nesterov | 33 | 0.14 | 0.08-0.20 | 1.42 (0.96-2.80) |
| Fresh 2-layer, plain | 7 | 0.14 | 0.13-0.28 | |
| Fresh 3-layer, Nesterov | 20 | 0.28 | 0.22-0.35 | 2.13 (1.26-4.82) |
| Fresh 3-layer, plain | 6 | 0.22 | 0.15-0.32 | |
| Warm start, Nesterov | 13 | 0.06 | 0.03-0.07 | 1.15 (1.05-1.27) |

**Table 1.** Fitted exponent p in "best learning rate proportional to (1-b)^p" for each family; the SGD rule says p = 1 and a ratio of 10 in the last column. The ratio column counts only settings with interior best values at both 0.5 and 0.95 (31, 18 and 13 settings). Weakest setting: one 3-layer run reaches a ratio of 4.82, still half of the SGD value.

No setting comes close to p = 1. The largest single ratio, 4.82 in a 3-layer run, is half of the 10x the SGD rule needs. Warm starts, which begin from a model that has already trained, show almost no coupling. Plain and Nesterov momentum give similar exponents (Figure 2).

![](figs/fig2_families.png)

**Figure 2.** The exponent p is far below the SGD value of 1 in every family; the highest family median, 0.28, is in fresh 3-layer runs. Each dot is one setting (fitted over all interior momenta); bars mark the median.

### 3.2 The exponent grows with run length

In the 2-layer runs, p over b = 0.5-0.95 has a correlation of 0.85 with ln(steps), from about 0 at 15 steps to 0.43 at 300 steps (Figure 1b). The fit p = -0.30 + 0.108 ln(steps), made on 31 settings of 2-layer runs, predicts the 18 held-out 3-layer settings (64-8,192 steps, a different depth, width and batch range) with mean error 0.079. A constant exponent equal to the 2-layer median misses by 0.217, and the SGD value p = 1 by 0.643. The fit does not cover warm starts: their exponent (median 0.059) sits below the line, with mean error 0.147, so the coupling depends on where training starts as well as on its length. Extrapolated, the fit reaches p = 1 only near 170,000 steps; whether it keeps growing at that length is not tested.

### 3.3 Above momentum 0.95 the best learning rate stops falling

The new runs at width 32 measure 0.975 and 0.99, where the SGD rule cuts the learning rate 2x and 5x from 0.95. With batch 4 and 200 steps the best learning rate is 0.0121, 0.0130 and 0.0126 at 0.95, 0.975 and 0.99; with batch 8 and 100 steps it is 0.0215, 0.0168 and 0.0167. In the 3-layer runs the median ratio of the best learning rate at 0.975 to that at 0.95 is 0.95 (20 settings, 3 at the grid edge). At 0.99 the median ratio is 0.97, but in 11 of 20 settings the best sat at the top of the learning-rate grid, so those ratios are lower bounds and the true best may even rise. Warm starts give 0.88-0.98 at 0.98 (13 settings).

### 3.4 Which rule to use

| Rule (lr tuned at 0.9, moved to b) | 2-layer, 0.95 | 3-layer, 0.95 | Warm, 0.95 | 3-layer, 0.99 |
|---|---|---|---|---|
| 1. Fixed lr/(1-b) (Smith et al. 2017) | ≥0.060 | 0.024 | 0.011 | ≥0.477 |
| 2. Square root of 1-b (Malladi et al. 2022) | 0.012 | 0.006 | 0.002 | 0.069 |
| 3. Keep the learning rate (Bernstein and Newhouse 2024) | 0.004 | 0.012 | 0.000 | ≥0.010 |
| 4. Heavy-ball stability, lr ~ 1+b (Cohen et al. 2021) | 0.005 | 0.013 | 0.000 | ≥0.010 |
| 5. YellowFin, lr ~ (1 - square root of b)^2 (Zhang and Mitliagkas 2017) | ≥0.200 | 0.158 | ≥0.034 | ≥0.761 |
| Steps rule (this paper, fit on 2-layer runs) | fit set | 0.004 | not scored | 0.028 |

**Table 2.** Mean loss above the best when a learning rate tuned at b = 0.9 is moved to a higher momentum by each rule (33, 20 and 13 settings). Lower is better; differences below about 0.002 are within the resolution of the learning-rate grid. ≥: the rule's learning rate fell outside the swept range in some settings, so the mean is a lower bound. Weakest setting: in 3-layer runs at 0.99, 11 of 20 settings have their best at the grid edge, so the keep and heavy-ball scores there are lower bounds.

Keeping the learning rate is the best published rule for short runs and warm starts. In the longer 3-layer runs the square-root rule is better at 0.95 (0.006 against 0.012), and the steps rule, which picks p from the run length, is best of all at 0.95 (0.004). At 0.99 every rule that cuts the learning rate loses to keeping it, because the best learning rate stops falling above 0.95 (Section 3.3). The rules that tie the learning rate to the SGD step, rules 1 and 5, cost the most everywhere.

## 4 Related work

**Closest.** Closest paper: Smith et al. (2017), who showed for SGD with momentum that the noise scale is lr/(B(1-b)), so the step that matters is lr/(1-b) and momentum and batch can be raised together at fixed lr/(1-b). Fu et al. (2023) compare SGD with and without momentum at the same effective rate lr/(1-b). The gap this paper takes: the same coupling measured for Muon, whose orthogonalization removes the buffer's scale.

**Other rules.** Malladi et al. (2022) derive square-root scaling from a stochastic differential equation view of adaptive methods. Bernstein and Newhouse (2024) cast Muon-like updates as steepest descent under the spectral norm, where the step size is set by the learning rate alone. Cohen et al. (2021) give the heavy-ball stability limit (2 + 2b)/lr on sharpness. Zhang and Mitliagkas (2017) tune momentum and learning rate together from curvature estimates.

**Muon.** Jordan et al. (2024) and Liu et al. (2025) fix Muon's momentum at 0.95 and tune the learning rate there. Everett and Qiu (2026) find that Muon's best momentum memory grows with run length; they tune the learning rate per setting and do not report it against momentum. Nguyen et al. (2026) relate Muon's largest stable step to the average singular value of the gradient, without a momentum sweep.

## 5 Limits and open questions

- **Small scale.** 18.5k-291k parameters, widths 16-64, 2-3 layers, up to 8,192 steps, one dataset, CPU only; no GPU check has been run.
- **Shared learning rate.** One learning rate drives both Muon and the Adam parts (embeddings, head, norms), and only Muon's momentum changes. Part of the best learning rate may be set by the Adam parts, which could hide a larger Muon exponent.
- **No Adam-only comparison.** Without a run where Adam trains every layer, we cannot say that the small exponent comes from Muon's orthogonalization rather than from any normalized update.
- **Grid edges at 0.99.** In 11 of 20 3-layer settings the best learning rate at 0.99 sits at the top of the grid; filling those cells needs runs of 30-240 s each, beyond this study's time limit. Only 2 fresh 2-layer settings have new cells at 0.975 and 0.99.
- **Long runs.** The steps rule is fitted up to 300 steps and tested up to 8,192; where p stops growing is open.

Open questions, each with a run command, ship with the code.

## References

- Bernstein, J. and Newhouse, L. Old optimizer, new norm: an anthology. arXiv:2409.20325, 2024.
- Cohen, J., Kaur, S., Li, Y., Kolter, J. Z. and Talwalkar, A. Gradient descent on neural networks typically occurs at the edge of stability. arXiv:2103.00065, 2021.
- Everett, K. and Qiu, S. Optimizer memory schedules for outscaling the overtraining axis. arXiv:2609.04577, 2026.
- Fu, J., Wang, B., Zhang, H., Zhang, Z., Chen, W. and Zheng, N. When and why momentum accelerates SGD: an empirical study. arXiv:2306.09000, 2023.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L. and Bernstein, J. Muon: an optimizer for hidden layers in neural networks. github.com/KellerJordan/Muon, 2024.
- Liu, J., Su, J., Yao, X., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Malladi, S., Lyu, K., Panigrahi, A. and Arora, S. On the SDEs and scaling rules for adaptive gradient algorithms. arXiv:2205.10287, 2022.
- Nguyen et al. Spectral flattening is all Muon needs. arXiv:2605.13079, 2026.
- Smith, S. L., Kindermans, P.-J., Ying, C. and Le, Q. V. Don't decay the learning rate, increase the batch size. arXiv:1711.00489, 2017.
- Zhang, J. and Mitliagkas, I. YellowFin and the art of momentum tuning. arXiv:1706.03471, 2017.
