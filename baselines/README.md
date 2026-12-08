# Baselines: rules that move the learning rate when momentum changes

Each rule takes the best learning rate tuned at momentum 0.9 and moves it to a higher momentum. Score: validation loss at the rule's learning rate (parabola in log learning rate through the 3 nearest swept points) minus the lowest loss of that momentum's sweep, averaged over settings. Lower is better. Fresh 2-layer runs: 33 settings, widths 16-64, 15-300 steps. Fresh 3-layer runs: 20 settings, width 64, 64-8,192 steps. Warm starts: 13 settings, width 32, 50-400 steps. All with Nesterov momentum. `python3 analysis/analyze.py` recomputes every row from `runs/reused_runs.jsonl` and `runs/new.jsonl` into `runs/summary.json`.

| # | Rule | Source | Learning rate at momentum b | 0.9 to 0.95, fresh 2-layer | 0.9 to 0.95, fresh 3-layer | 0.9 to 0.95, warm | 0.9 to 0.99, fresh 3-layer |
|---|---|---|---|---|---|---|---|
| 1 | Fixed effective step lr/(1-b) | Smith et al. 2017 (arXiv:1711.00489); Fu et al. 2023 (arXiv:2306.09000) | lr0.9 x (1-b)/0.1 | ≥0.060 (5 of 33 lower bounds) | 0.024 | 0.011 | ≥0.477 |
| 2 | Square-root (SDE) coupling | Malladi et al. 2022 (arXiv:2205.10287): learning rate scales as the square root of the change in 1-b | lr0.9 x ((1-b)/0.1)^0.5 | 0.012 | 0.006 | 0.002 | 0.069 |
| 3 | Keep the learning rate | Bernstein and Newhouse 2024 (arXiv:2409.20325): steepest descent under the spectral norm sets the step size by the learning rate alone; Liu et al. 2025 (arXiv:2502.16982) keep Muon at momentum 0.95 | lr0.9 | 0.004 | 0.012 | 0.000 | ≥0.010 (11 of 20 lower bounds) |
| 4 | Heavy-ball stability limit | Cohen et al. 2021 (arXiv:2103.00065): with momentum b the stable sharpness limit is (2 + 2b)/lr | lr0.9 x (1+b)/1.9 | 0.005 | 0.013 | 0.000 | ≥0.010 (11 of 20 lower bounds) |
| 5 | YellowFin tuner | Zhang and Mitliagkas 2017 (arXiv:1706.03471): lr = (1 - sqrt b)^2 / h_min | lr0.9 x ((1 - sqrt b)/(1 - sqrt 0.9))^2 | ≥0.200 (19 of 33 lower bounds) | 0.158 | ≥0.034 | ≥0.761 |
| | Steps rule (this pack, extra row) | runs/p_vs_steps.json, fit on fresh 2-layer runs | lr0.9 x ((1-b)/0.1)^p, p = -0.30 + 0.108 ln(steps) | fit set | 0.004 (held out) | not scored | 0.028 (held out) |

≥: the rule's learning rate lies outside the swept range, so the cost is taken at the nearest swept value and is a lower bound. Differences below about 0.002 are within the resolution of the learning-rate grid (steps of 2^0.5).
