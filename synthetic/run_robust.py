"""Robustness for the review risks.
A) strict tolerance: tune forecasting / reporting to <= 0.1% overdue bags.
B) calibration sensitivity: KL/PM generation x0.5 / x1.5, region 50 / 150 km, N 30 / 80.
Policy class: master schedule (sim3), structure 'sched'. Metric: km % of periodic (same instance, no freezer)."""
import sys, json, os, multiprocessing as mp
import numpy as np
sys.path.insert(0, '.')
import sim3
T = 210


def make(seed, N=50, size=100.0, pscale=1.0):
    inst = sim3.make_instance(700 + seed, N, "R", 0.0, size=size)
    small = np.array([k in ("KL", "PM") for k in inst["kinds"]])
    inst["base"] = np.where(small, np.clip(inst["base"] * pscale, 0.01, 0.99), inst["base"])
    inst["prior"] = np.where(small, np.clip(inst["prior"] * pscale, 0.01, 0.99), inst["prior"])
    return inst


def detour_rank(inst):
    D = sim3.dist_matrix(inst); N = len(inst["base"])
    tour = sim3.two_opt(D, list(range(N)))
    return np.argsort(-np.array([sim3.removal_saving(D, tour, i) for i in range(N)]))


def with_freezers(inst, idx):
    j = dict(inst); L = np.full(len(inst["base"]), 2); L[idx] = 90; j["L"] = L; return j


def job(a):
    kind, variant, seed = a
    kw = {"base": {}, "p0.5": {"pscale": 0.5}, "p1.5": {"pscale": 1.5}, "size50": {"size": 50.0},
          "size150": {"size": 150.0}, "N30": {"N": 30}, "N80": {"N": 80}}[variant]
    inst = make(seed, **kw); N = len(inst["base"]); rows = []
    base = sim3.simulate(inst, "sched", "periodic", T, seed)["km"]
    def rec(name, res, al=None):
        rows.append(dict(kind=kind, variant=variant, seed=seed, policy=name, alpha=al,
                         km_pct=res["km"] / base * 100, late=res["late"], visits=res["visits"]))
    target = 0.001 if kind == "strict" else 0.01
    for pol, r in (("dfc", 0), ("truep", 0), ("report", 0.8), ("report", 0.95)):
        al = sim3.tune(inst, "sched", pol, T, seed, r=r, target=target)
        rec(f"{pol}{r if pol == 'report' else ''}", sim3.simulate(inst, "sched", pol, T, seed, alpha=al, r=r), al)
    if kind == "sens":
        k = int(round(0.25 * N)); rank = detour_rank(inst)
        rnd = np.random.default_rng(seed + 99).choice(N, k, replace=False)
        rec("freezer25_random", sim3.simulate(with_freezers(inst, rnd), "sched", "periodic", T, seed))
        rec("freezer25_detour", sim3.simulate(with_freezers(inst, rank[:k]), "sched", "periodic", T, seed))
        low = np.argsort(inst["base"])[:k]
        rec("freezer25_lowgen", sim3.simulate(with_freezers(inst, low), "sched", "periodic", T, seed))
    return rows


if __name__ == "__main__":
    jobs = [("strict", "base", s) for s in range(6)]
    jobs += [("sens", v, s) for v in ("p0.5", "p1.5", "size50", "size150", "N30", "N80") for s in range(4)]
    with mp.Pool(2) as p, open("robust_results.jsonl", "w") as f:
        for rows in p.imap_unordered(job, jobs):
            for r in rows: f.write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}) + "\n")
            f.flush()
