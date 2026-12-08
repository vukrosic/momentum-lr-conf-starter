"""Best learning rate at each Muon momentum, from reused + new runs.
Groups runs by every config field except momentum/lr/seed; within a group keeps
momenta that have >=3 lrs; the best lr comes from a parabola in log2(lr) through
the 3 lrs nearest the lowest loss (edge flag when the lowest loss is at a grid end)."""
import json, sys, math, collections, glob, os
HERE = os.path.dirname(os.path.abspath(__file__)); PACK = os.path.dirname(HERE)
SKIP = {"momentum", "lr", "seed", "tag"}
def load(paths):
    rows = []
    for p in paths:
        for l in open(p):
            try: r = json.loads(l)
            except Exception: continue
            c = r.get("config")
            if not c or r.get("val_loss") is None: continue
            if c.get("mom_warmup", 0) or c.get("emb_lr") is not None or c.get("head_lr") is not None: continue
            rows.append(r)
    return rows
FIELDS = ("d", "layers", "heads", "ff_mult", "qk_norm", "seq", "batch", "steps", "nesterov", "sched", "warmup",
          "eval_tokens", "wd", "init", "skip_batches", "data")
DEF = {"init": "", "skip_batches": 0, "nesterov": 1}
def norm(k, v):
    if k == "data": return os.path.basename(str(v).rstrip("/"))
    if k == "ff_mult": return "%.4f" % float(v)
    if isinstance(v, float) and v == int(v): v = int(v)
    return str(v)
def key(c):
    return tuple((k, norm(k, c.get(k, DEF.get(k)))) for k in FIELDS)
def best_lr(pts):
    pts = sorted(pts)  # (lr, loss)
    losses = [(l if math.isfinite(l) else 99) for _, l in pts]
    i = min(range(len(pts)), key=lambda j: losses[j])
    edge = i == 0 and "low" or (i == len(pts) - 1 and "high") or ""
    if edge: return pts[i][0], losses[i], edge
    x = [math.log2(pts[j][0]) for j in (i-1, i, i+1)]; y = [losses[j] for j in (i-1, i, i+1)]
    # parabola vertex
    d = (x[0]-x[1])*(x[0]-x[2])*(x[1]-x[2])
    a = (x[2]*(y[1]-y[0]) + x[1]*(y[0]-y[2]) + x[0]*(y[2]-y[1])) / d
    b = (x[2]**2*(y[0]-y[1]) + x[1]**2*(y[2]-y[0]) + x[0]**2*(y[1]-y[2])) / d
    if a <= 0: return pts[i][0], losses[i], ""
    xv = min(max(-b/(2*a), x[0]), x[2])
    return 2**xv, a*xv*xv + b*xv + (y[0]-a*x[0]**2-b*x[0]), ""
def groups(rows):
    G = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        c = r["config"]; l = r["val_loss"] if not r.get("diverged") else float("inf")
        G[key(c)][c["momentum"]][c["lr"]] = min(l, G[key(c)][c["momentum"]].get(c["lr"], 99))
    out = []
    for k, M in G.items():
        mm = {m: best_lr(list(L.items())) for m, L in M.items() if len(L) >= 3}
        if len(mm) >= 3: out.append((dict(k), mm, sum(len(L) for L in M.values())))
    return out
if __name__ == "__main__":
    paths = sys.argv[1:] or [os.path.join(PACK, "runs", "reused_runs.jsonl")] + glob.glob(os.path.join(PACK, "runs", "new*.jsonl"))
    for c, mm, n in sorted(groups(load(paths)), key=lambda t: (t[0].get("init",""), int(t[0]["d"]), int(t[0]["layers"]), int(t[0]["batch"]), int(t[0]["steps"]))):
        tag = f"d{c['d']} L{c['layers']} s{c['seq']} b{c['batch']} K{c['steps']} n{n} {os.path.basename(c.get('init','')) or 'fresh'} nest{c.get('nesterov')}"
        print(tag, " ".join(f"{m}:{v[0]:.4g}{'*'+v[2] if v[2] else ''}({v[1]:.3f})" for m, v in sorted(mm.items())))
