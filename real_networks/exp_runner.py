import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CONFIG = dict(T=210)
REG = sys.argv[1]; SEEDS = range(int(sys.argv[2])); STRUCTS = ["sched", "iid"]
inst_json = json.load(open(f"data/{REG}/instance_osm.json"))
import gc, shutil, multiprocessing as mp, numpy as np

import sim3
RP_KM, FREEZER_MONTH, DAYS = 9000, 81000, CONFIG["T"] - 30

def build(seed):
    g = np.random.default_rng(900 + seed); kinds = inst_json["kinds"]; N = len(kinds)
    base = np.clip(np.array([sim3.TYPES[k][0] for k in kinds]) * g.uniform(0.7, 1.3, N), 0.02, 0.99)
    return dict(xy=np.c_[inst_json["lon"], inst_json["lat"]], depot=np.array(inst_json["depot"][::-1]),
                kinds=kinds, base=base, prior=np.array([sim3.TYPES[k][0] for k in kinds]),
                sched_days=[g.choice(7, size=g.integers(1, 3), replace=False) for _ in range(N)],
                L=np.full(N, 2), D=np.array(inst_json["D_km"]))

def withL(inst, L):
    j = dict(inst); j["L"] = np.asarray(L); return j

def key(j): return f'{j["structure"]}|{j["seed"]}'

def worker(job):
    st, seed, T = job["structure"], job["seed"], CONFIG["T"]
    inst = build(seed); N = len(inst["base"]); rows = []
    def rec(name, res, nfz=0, alpha=None):
        km_m = res["km"] / DAYS * 30
        rows.append(dict(job_key=key(job), structure=st, seed=seed, scenario=name, km_month=km_m,
                         late=res["late"], freezers=nfz, alpha=alpha, cost_month=km_m * RP_KM + nfz * FREEZER_MONTH))
    rec("compliant_3day", sim3.simulate(inst, st, "periodic", T, seed))
    rec("practice_monthly", sim3.simulate(withL(inst, np.full(N, 29)), st, "periodic", T, seed))
    rec("freezers_all_monthly", sim3.simulate(withL(inst, np.full(N, 29)), st, "periodic", T, seed), N)
    D = sim3.dist_matrix(inst); tour = sim3.two_opt(D, list(range(N)))
    rank = np.argsort(-np.array([sim3.removal_saving(D, tour, i) for i in range(N)]))
    rnd = np.random.default_rng(seed + 99).permutation(N)
    for cov in (0.25, 0.5):
        k = int(round(cov * N))
        for rule, order in (("detour", rank), ("random", rnd)):
            L = np.full(N, 2); L[order[:k]] = 29
            rec(f"freezers{int(cov*100)}_{rule}", sim3.simulate(withL(inst, L), st, "periodic", T, seed), k)
    for pol, r in (("dfc", 0), ("truep", 0), ("report", 0.8), ("report", 0.95)):
        al = sim3.tune(inst, st, pol, T, seed, r=r)
        rec(pol + (str(r) if pol == "report" else ""), sim3.simulate(inst, st, pol, T, seed, alpha=al, r=r), 0, al)
    return rows


RESULTS = f"data/{REG}/results.jsonl"
done = set()
if os.path.exists(RESULTS):
    from collections import Counter
    rows = []
    for l in open(RESULTS):
        try: rows.append(json.loads(l))
        except Exception: pass
    c = Counter(r["job_key"] for r in rows); done = {k for k, v in c.items() if v >= 11}
    with open(RESULTS, "w") as f:
        for r in rows:
            if r["job_key"] in done: f.write(json.dumps(r) + "\n")
jobs = [dict(structure=s, seed=k) for s in STRUCTS for k in SEEDS if f"{s}|{k}" not in done]
print(REG, "pending", len(jobs), flush=True)
if __name__ == "__main__":
    with mp.get_context("fork").Pool(2, maxtasksperchild=4) as pool:
        for rows in pool.imap_unordered(worker, jobs):
            with open(RESULTS, "a") as f:
                for r in rows: f.write(json.dumps({k: (float(v) if hasattr(v, "item") else v) for k, v in r.items()}) + "\n")
            print(time.strftime("%H:%M"), REG, rows[0]["job_key"], flush=True)
