"""Lever experiments: freezer coverage x targeting, reporting compliance, and their combination.
Master-schedule policy class (sim3). Metric: km as % of periodic schedule without freezers (same seed)."""
import sys, json, os, multiprocessing as mp
import numpy as np
sys.path.insert(0, '.')
import sim3

OUT = "levers_results.jsonl"
T = 210


def freezer_set(inst, cov, rule, seed):
    N = len(inst["base"]); k = int(round(cov * N))
    if k == 0:
        return np.array([], int)
    if rule == "random":
        return np.random.default_rng(seed + 99).choice(N, k, replace=False)
    D = sim3.dist_matrix(inst)
    tour = sim3.two_opt(D, list(range(N)))
    sav = np.array([sim3.removal_saving(D, tour, i) for i in range(N)])
    return np.argsort(-sav)[:k]


def job(a):
    geo, seed = a
    inst0 = sim3.make_instance(700 + seed, 50, geo, 0.0)
    rows = []
    base = sim3.simulate(inst0, "sched", "periodic", T, seed)["km"]
    def run(cov, rule, pol, r=None):
        inst = dict(inst0); L = np.full(50, 2); L[freezer_set(inst0, cov, rule, seed)] = 90; inst["L"] = L
        if pol == "periodic":
            res = sim3.simulate(inst, "sched", "periodic", T, seed); al = None
        else:
            al = sim3.tune(inst, "sched", "report", T, seed, r=r)
            res = sim3.simulate(inst, "sched", "report", T, seed, alpha=al, r=r)
        rows.append(dict(geo=geo, seed=seed, cov=cov, rule=rule, policy=pol, r=r, alpha=al,
                         km_pct=res["km"] / base * 100, late=res["late"]))
    for cov in (0.0, 0.10, 0.25, 0.50):
        for rule in (("none",) if cov == 0 else ("random", "detour")):
            run(cov, rule, "periodic")
    for cov, rule in ((0.0, "none"), (0.25, "detour")):
        for r in (0.2, 0.5, 0.8, 0.95):
            run(cov, rule, "report", r)
    return rows


if __name__ == "__main__":
    jobs = [(g, s) for g in ("R", "C") for s in range(6)]
    with mp.Pool(2) as p, open(OUT, "w") as f:
        for rows in p.imap_unordered(job, jobs):
            for r in rows: f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}) + "\n")
            f.flush()
