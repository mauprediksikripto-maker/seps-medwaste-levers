import sys, json, numpy as np, multiprocessing as mp
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "synthetic")); sys.path.insert(0, HERE)
import sim3, shiftlib
shiftlib.sim3 = sim3
T, DAYS = 210, 180
def job(a):
    geo, seed = a
    inst = sim3.make_instance(700 + seed, 50, geo, 0.0); N = 50; D = sim3.dist_matrix(inst)
    gr = shiftlib.greedy_order(D, N, 25); rows = []
    for cov in (0.1, 0.25, 0.5):
        k = int(round(cov * N)); L = np.full(N, 2); L[gr[:k]] = 29
        j = dict(inst); j["L"] = L
        res = sim3.simulate(j, "sched", "periodic", T, seed)
        rows.append(dict(geo=geo, seed=seed, cov=cov, rule="greedy", km_month=res["km"] / DAYS * 30))
    return rows
if __name__ == "__main__":
    jobs = [(g, s) for g in ("R", "C") for s in range(6)]
    with mp.Pool(2) as p, open("greedy_syn.jsonl", "w") as f:
        for rows in p.imap_unordered(job, jobs):
            for r in rows: f.write(json.dumps(r) + "\n")
