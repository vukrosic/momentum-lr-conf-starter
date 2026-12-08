# Closest published work

Verdict: PARTLY KNOWN. The SGD rule (effective step lr/(1-beta)) is published; no paper measures Muon's best learning rate against momentum.

Closest paper: Smith et al. 2017 (arXiv 1711.00489, "Don't Decay the Learning Rate, Increase the Batch Size"): for SGD with momentum the noise scale is lr/(B(1-m)), so the step that matters is lr/(1-m), and one can raise m and B together at fixed lr/(1-m). Fu et al. 2023 (arXiv 2306.09000) compare SGD and SGD with momentum at the same effective rate lr/(1-mu).

Also read: Nguyen et al. 2026 (arXiv 2605.13079): Muon's maximal stable step scales with the average singular value of the gradient; no momentum sweep. Everett and Qiu 2026 (cited in the muon-momentum starter): Muon's best memory 1/(1-beta) grows with run length; learning rate tuned per setting, not reported against beta. muon-momentum-starter (this repo): best momentum vs training phase, lr tuned per beta but not fitted against beta. Jordan et al. 2024 (Muon) and Liu et al. 2025 (arXiv 2502.16982, Muon is scalable) fix beta at 0.95.

Gap this starter takes: Muon orthogonalizes the momentum buffer, which removes the 1/(1-beta) growth in the buffer's size, so the SGD rule has no direct reason to hold. We measure the best learning rate at each beta (0-0.99) in fresh and warm-started runs and fit lr* proportional to (1-beta)^p: the SGD rule says p = 1, a pure "orthogonalization removes the coupling" view says p = 0.
