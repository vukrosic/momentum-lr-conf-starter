"""Best Muon learning rate at each momentum. Writes runs/summary.json, figs/fig1_main.png, figs/fig2_rules.png.
Inputs: runs/reused_runs.jsonl (muon-momentum starter rows, full configs) and runs/new.jsonl."""
import json, math, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lr_vs_mom import load, groups, key
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(PACK, *p)
rows = load([R("runs", "reused_runs.jsonl"), R("runs", "new.jsonl")])
G = groups(rows)

def family(c):
    if c.get("init"): return "warm"
    if str(c["layers"]) == "3": return "long"
    return "short"

def curve(c):  # (lr, loss) points per momentum, for regret lookups
    out = collections.defaultdict(dict); kc = tuple(c.items())
    for r in rows:
        cc = r["config"]
        if key(cc) == kc:
            l = r["val_loss"] if not r.get("diverged") else 99.0
            out[cc["momentum"]][cc["lr"]] = min(l, out[cc["momentum"]].get(cc["lr"], 99))
    return out

def loss_at(pts, lr):
    """loss at lr from a parabola in log2 lr through the 3 consecutive grid points centred nearest lr;
    None outside the grid."""
    xs = sorted(pts)
    if lr < xs[0] * 0.999 or lr > xs[-1] * 1.001: return None
    if len(xs) < 3: return float(np.interp(math.log2(lr), [math.log2(x) for x in xs], [pts[x] for x in xs]))
    t = math.log2(lr); lx = [math.log2(x) for x in xs]
    c = min(range(1, len(xs) - 1), key=lambda i: abs(lx[i] - t))
    co = np.polyfit(lx[c-1:c+2], [pts[xs[j]] for j in (c-1, c, c+1)], 2)
    return float(np.polyval(co, t))

def best_loss(pts):
    """lowest loss on the grid, refined by the parabola through the minimum and its neighbours."""
    xs = sorted(pts); i = min(range(len(xs)), key=lambda j: pts[xs[j]])
    if i == 0 or i == len(xs) - 1: return pts[xs[i]]
    lx = [math.log2(x) for x in xs[i-1:i+2]]; co = np.polyfit(lx, [pts[x] for x in xs[i-1:i+2]], 2)
    return float(min(pts[xs[i]], np.polyval(co, -co[1] / (2 * co[0])))) if co[0] > 0 else pts[xs[i]]

settings = []
for c, mm, n in G:
    fam = family(c)
    nest = int(c.get("nesterov", 1))
    pts = sorted((m, v[0], v[2], v[1]) for m, v in mm.items())  # m, lr*, edge, loss*
    inter = [(m, lr) for m, lr, e, _ in pts if not e and m < 0.999]
    p = None
    if len(inter) >= 3:
        x = np.log([1 - m for m, _ in inter]); y = np.log([lr for _, lr in inter])
        if np.ptp(x) > 0.5: p = float(np.polyfit(x, y, 1)[0])
    settings.append(dict(fam=fam, nesterov=nest, d=int(c["d"]), layers=int(c["layers"]), batch=int(c["batch"]), steps=int(c["steps"]),
                         seq=int(c["seq"]), init=os.path.basename(c.get("init", "") or ""), n_runs=n, p=p,
                         n_interior=len(inter), points=[dict(m=m, lr=lr, edge=e, loss=l) for m, lr, e, l in pts], cfg=c))

# rule scoring: tuned lr at momentum 0.9 (interior), predict lr at higher momentum with lr*(1-b)^p / (1-0.9)^p
RULES = [("keep the lr (p = 0)", lambda b: 1.0), ("square root (p = 0.5)", lambda b: ((1 - b) / 0.1) ** 0.5),
         ("SGD rule lr/(1-beta) fixed (p = 1)", lambda b: (1 - b) / 0.1), ("heavy-ball stability, lr ~ 1 + beta", lambda b: (1 + b) / 1.9),
         ("YellowFin tuner, lr ~ (1 - sqrt beta)^2", lambda b: ((1 - b ** 0.5) / (1 - 0.9 ** 0.5)) ** 2)]
score = collections.defaultdict(list)
for s in settings:
    if s["nesterov"] != 1: continue
    P = {q["m"]: q for q in s["points"]}
    if 0.9 not in P or P[0.9]["edge"]: continue
    cv = curve(s["cfg"])
    for tgt in (0.95, 0.975, 0.98, 0.99):
        if tgt not in cv or len(cv[tgt]) < 3: continue
        best = best_loss(cv[tgt])
        for name, pr in RULES:
            lr = P[0.9]["lr"] * pr(tgt)
            l = loss_at(cv[tgt], lr)
            if l is None:  # outside the swept grid: nearest end, lower bound
                xs = sorted(cv[tgt]); l = cv[tgt][xs[0] if lr < xs[0] else xs[-1]]; lb = True
            else: lb = False
            score[(s["fam"], tgt, name)].append((max(0.0, l - best), lb))
rules_out = []
for (fam, tgt, name), v in sorted(score.items()):
    rules_out.append(dict(fam=fam, target=tgt, rule=name, mean_regret=float(np.mean([a for a, _ in v])),
                          n=len(v), n_lower_bound=sum(b for _, b in v)))

def summ(fam, nest=1):
    ps = [s["p"] for s in settings if s["fam"] == fam and s["nesterov"] == nest and s["p"] is not None]
    return dict(n=len(ps), median=float(np.median(ps)) if ps else None, q25=float(np.percentile(ps, 25)) if ps else None,
                q75=float(np.percentile(ps, 75)) if ps else None)
out = dict(n_rows=len(rows), n_new=sum(1 for _ in open(R("runs", "new.jsonl"))), n_settings=len(settings),
           p={f"{f}_nest{n}": summ(f, n) for f in ("short", "long", "warm") for n in (1, 0)},
           settings=[{k: v for k, v in s.items() if k != "cfg"} for s in settings], rules=rules_out)
json.dump(out, open(R("runs", "summary.json"), "w"), indent=1)
for k, v in out["p"].items(): print(k, v)
for r in rules_out: print(r)

