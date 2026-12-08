"""Exponent p (lr* ~ (1-beta)^p over beta 0.5-0.95, interior points only) against steps.
Fit p = a + b ln(steps) on the fresh 2-layer runs, predict the fresh 3-layer width-64 runs (held out)."""
import json, os, numpy as np
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(PACK, "runs", "summary.json")))["settings"]
def p_of(s):
    P = {q["m"]: q for q in s["points"]}
    pts = [(m, q["lr"]) for m, q in P.items() if 0.5 <= m <= 0.95 and not q["edge"]]
    if len(pts) >= 4 and 0.5 in dict(pts) and 0.95 in dict(pts):
        return float(np.polyfit(np.log([1 - m for m, _ in pts]), np.log([l for _, l in pts]), 1)[0])
fams = {}
for s in S:
    if s["nesterov"] != 1: continue
    p = p_of(s)
    if p is not None: fams.setdefault(s["fam"], []).append((s["steps"], s["batch"], s["d"], p))
sh = np.array([(k, p) for k, b, d, p in fams["short"]]); lg = np.array([(k, p) for k, b, d, p in fams["long"]]); wm = np.array([(k, p) for k, b, d, p in fams["warm"]])
b, a = np.polyfit(np.log(sh[:, 0]), sh[:, 1], 1)
pred = a + b * np.log(lg[:, 0]); const = np.median(sh[:, 1])
out = dict(a=float(a), b=float(b), n_short=len(sh), n_long=len(lg), n_warm=len(wm),
           mae_long_steps_rule=float(np.mean(np.abs(pred - lg[:, 1]))), mae_long_const=float(np.mean(np.abs(const - lg[:, 1]))),
           mae_long_sgd=float(np.mean(np.abs(1 - lg[:, 1]))),
           warm_pred_mae=float(np.mean(np.abs(a + b * np.log(wm[:, 0]) - wm[:, 1]))),
           warm_median=float(np.median(wm[:, 1])), short=sh.tolist(), long=lg.tolist(), warm=wm.tolist())
json.dump(out, open(os.path.join(PACK, "runs", "p_vs_steps.json"), "w"), indent=1)
print({k: v for k, v in out.items() if not isinstance(v, list)})

# held-out rule cost: lr tuned at beta 0.9, moved to 0.95 / 0.975 / 0.99 with p from the steps rule, on the 3-layer runs
import io, contextlib, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import analyze as A
cost = {}
for tgt in (0.95, 0.975, 0.99):
    v = {"steps rule": [], "keep": [], "sqrt": [], "SGD": []}
    for s in A.settings:
        if s["fam"] != "long" or s["nesterov"] != 1: continue
        P = {q["m"]: q for q in s["points"]}
        if 0.9 not in P or P[0.9]["edge"]: continue
        cv = A.curve(s["cfg"])
        if tgt not in cv or len(cv[tgt]) < 3: continue
        best = A.best_loss(cv[tgt])
        for name, p in (("steps rule", a + b * np.log(s["steps"])), ("keep", 0.0), ("sqrt", 0.5), ("SGD", 1.0)):
            lr = P[0.9]["lr"] * ((1 - tgt) / 0.1) ** p
            l = A.loss_at(cv[tgt], lr)
            if l is None:
                xs = sorted(cv[tgt]); l = cv[tgt][xs[0] if lr < xs[0] else xs[-1]]
            v[name].append(max(0.0, l - best))
    cost[str(tgt)] = {k: (float(np.mean(x)), len(x)) for k, x in v.items()}
out["heldout_cost"] = cost
json.dump(out, open(os.path.join(PACK, "runs", "p_vs_steps.json"), "w"), indent=1)
print(cost)
