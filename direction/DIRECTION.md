# Research direction

- Question (one sentence): How does Muon's best learning rate change with momentum, and does lr x 1/(1 - momentum) stay fixed?
- One-sentence result: Raising momentum from 0.5 to 0.95 grows the momentum memory 1/(1-b) 10x, but the best learning rate falls only 1.4x in short fresh runs (2.1x in 3-layer runs of up to 8,192 steps, 1.15x in warm starts), so the SGD rule lr/(1-b) fixed is far off.
- Findings (numbers, runs, how they were checked):
  1. Fitting lr* proportional to (1-b)^p on interior best values gives median p = 0.14 (33 fresh 2-layer settings), 0.28 (20 fresh 3-layer settings) and 0.06 (13 warm starts); the SGD rule says p = 1 (runs/summary.json).
  2. p grows with run length: p = -0.30 + 0.108 ln(steps), fit on the 2-layer runs, predicts the held-out 3-layer runs with mean error 0.079, against 0.217 for a constant and 0.643 for p = 1 (runs/p_vs_steps.json).
  3. Above b = 0.95 the best learning rate stops falling: the 38 new cells at b = 0.975 and 0.99 (width 32) keep it within 0.78-1.07x of its value at 0.95.
  4. Moving a learning rate tuned at 0.9 to 0.95: keeping it costs 0.004 loss in short runs, the square-root rule costs 0.006 in long runs, the SGD rule costs 0.024-0.060 (baselines/README.md).
- Who it is for (one sentence): anyone who changes Muon's momentum and wants to know whether the learning rate needs a new sweep.
- What is not shown yet: a GPU check, sizes above 291k parameters, other data, a run with Adam on every layer to say whether the effect comes from Muon's orthogonalization, and higher learning rates for the 3-layer runs at b = 0.99, whose best sits at the top of the grid.
