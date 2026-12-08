"""Figure 1 (best lr vs momentum, exponent vs steps, rule costs) and Figure 2 (exponent per family)."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = lambda *p: os.path.join(PACK, *p)
S = json.load(open(R("runs", "summary.json"))); settings = S["settings"]; rules = S["rules"]
PS = json.load(open(R("runs", "p_vs_steps.json")))
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1.15, 1]))
pick = [("short", dict(d=32, layers=2, batch=4, steps=200, seq=64), "#1f77b4", "fresh, width 32, 200 steps, batch 4"),
        ("short", dict(d=32, layers=2, batch=8, steps=100, seq=64), "#2ca02c", "fresh, width 32, 100 steps, batch 8"),
        ("long", dict(d=64, layers=3, batch=4, steps=2048), "#d62728", "fresh, width 64, 2,048 steps, batch 4"),
        ("warm", dict(d=32, layers=2, batch=8, steps=100, init="base_s8.pt"), "#9467bd", "warm start, width 32, 100 steps")]
for fam, want, col, lab in pick:
    s = next(s for s in settings if s["fam"] == fam and s["nesterov"] == 1 and all(s[k] == v for k, v in want.items()))
    P = s["points"]
    ax[0].plot([1 - q["m"] for q in P], [q["lr"] for q in P], "-", color=col, lw=1.2, label=lab)
    for q in P:
        ax[0].plot(1 - q["m"], q["lr"], "o", ms=4.5, color=col, mfc=("white" if q["edge"] else col))
xx = np.array([0.01, 1.0]); a0 = 0.026
ax[0].plot(xx, a0 * xx, "k--", lw=0.9, label="SGD rule: lr/(1-beta) fixed")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].invert_xaxis()
ax[0].set_xticks([1, 0.5, 0.2, 0.1, 0.05, 0.025, 0.01]); ax[0].set_xticklabels(["0", ".5", ".8", ".9", ".95", ".975", ".99"])
ax[0].minorticks_off(); ax[0].set_xlabel("momentum beta (log scale in 1 - beta)"); ax[0].set_ylabel("best learning rate")
ax[0].set_ylim(2.5e-4, 0.06); ax[0].legend(fontsize=6.2, frameon=False, loc="lower left")
ax[0].set_title("(a) best learning rate against momentum", fontsize=9, loc="left")
sh, lg, wm = np.array(PS["short"]), np.array(PS["long"]), np.array(PS["warm"])
ax[1].plot(sh[:, 0], sh[:, 1], "o", ms=3.8, color="#1f77b4", label="fresh, 2 layers, width 16-64 (fit)")
ax[1].plot(lg[:, 0], lg[:, 1], "s", ms=3.8, color="#d62728", label="fresh, 3 layers, width 64 (held out)")
ax[1].plot(wm[:, 0], wm[:, 1], "^", ms=3.8, color="#9467bd", label="warm start, width 32")
kk = np.geomspace(12, 9000, 50); ax[1].plot(kk, PS["a"] + PS["b"] * np.log(kk), "k-", lw=1, label="p = %.2f + %.2f ln(steps)" % (PS["a"], PS["b"]))
ax[1].axhline(1, color="k", ls="--", lw=0.8); ax[1].text(14, 1.0, "SGD rule, p = 1", fontsize=7, va="bottom")
ax[1].set_xscale("log"); ax[1].set_xlabel("training steps"); ax[1].set_ylabel("exponent p in lr* ~ (1 - beta)^p"); ax[1].set_ylim(-0.1, 1.12)
ax[1].legend(fontsize=6.2, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92))
ax[1].set_title("(b) the exponent grows with steps", fontsize=9, loc="left")
RN = ["keep the lr (p = 0)", "square root (p = 0.5)", "SGD rule lr/(1-beta) fixed (p = 1)"]
for j, (f, col, lab) in enumerate([("short", "#1f77b4", "fresh, 2 layers, 15-300 steps"), ("long", "#d62728", "fresh, 3 layers, 64-8,192 steps"), ("warm", "#9467bd", "warm start")]):
    vals = [next(r["mean_regret"] for r in rules if r["fam"] == f and r["target"] == 0.95 and r["rule"] == nm) for nm in RN]
    ax[2].bar(np.arange(3) + (j - 1) * 0.26, vals, 0.26, color=col, label=lab)
ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["keep lr\n(p = 0)", "square root\n(p = 0.5)", "SGD rule\n(p = 1)"], fontsize=7)
ax[2].set_ylabel("loss above the best at beta 0.95"); ax[2].legend(fontsize=6.3, frameon=False)
ax[2].set_title("(c) lr tuned at 0.9, moved to 0.95", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(R("figs", "fig1_main.png"), dpi=170)
# Figure 2: exponent per family
fig, ax = plt.subplots(figsize=(4.8, 2.8))
fams = [("short", 1, "fresh 15-300\nsteps, Nesterov"), ("short", 0, "fresh 50-300\nsteps, plain"), ("long", 1, "fresh 64-8,192\nsteps, Nesterov"), ("long", 0, "fresh 64-2,048\nsteps, plain"), ("warm", 1, "warm start\n50-400 steps")]
for i, (f, n, lab) in enumerate(fams):
    ps = [s["p"] for s in settings if s["fam"] == f and s["nesterov"] == n and s["p"] is not None]
    jit = np.linspace(-0.18, 0.18, len(ps)) if len(ps) > 1 else [0]
    ax.plot(np.array(jit) + i, ps, "o", ms=3.3, alpha=0.75, color=["#1f77b4", "#6baed6", "#d62728", "#fc9272", "#9467bd"][i])
    if ps: ax.plot([i - 0.28, i + 0.28], [np.median(ps)] * 2, "k-", lw=1.6)
ax.axhline(1, color="k", ls="--", lw=0.8); ax.axhline(0, color="k", ls=":", lw=0.8)
ax.set_xticks(range(len(fams))); ax.set_xticklabels([l for _, _, l in fams], fontsize=6.3)
ax.set_ylabel("exponent p, all interior betas"); ax.set_ylim(-0.3, 1.1); fig.tight_layout(); fig.savefig(R("figs", "fig2_families.png"), dpi=170)
print("figs written")
