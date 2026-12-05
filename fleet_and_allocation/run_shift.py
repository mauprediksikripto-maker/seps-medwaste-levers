import sys, json, numpy as np, multiprocessing as mp
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "real_networks"))
import shiftlib, sim3
REGS = ["yogyakarta","bandarlampung","metro","kupang","pesawaran","lampungselatan","sleman_mix",
        "lampungtimur","sumbatimur","gunungkidul_mix","palangkaraya","kapuas"]
T = 210; DAYS = 180
def build(reg, seed):
    j = json.load(open(os.path.join(HERE, "..", "real_networks", "data", reg, "instance_osm.json"))); kinds = j["kinds"]; N = len(kinds)
    g = np.random.default_rng(900 + seed)
    return dict(xy=np.c_[j["lon"], j["lat"]], depot=np.array(j["depot"][::-1]), kinds=kinds,
        base=np.clip(np.array([sim3.TYPES[k][0] for k in kinds]) * g.uniform(.7, 1.3, N), .02, .99),
        prior=np.array([sim3.TYPES[k][0] for k in kinds]),
        sched_days=[g.choice(7, size=g.integers(1, 3), replace=False) for _ in range(N)],
        L=np.full(N, 2), D=np.array(j["D_km"]))
def job(a):
    reg, seed, mode = a
    inst = build(reg, seed); N = len(inst["kinds"]); D = sim3.dist_matrix(inst)
    if mode == "sens":
        shiftlib.SERVICE, shiftlib.SHIFT = 10/60, 10.0
    tour = sim3.two_opt(D, list(range(N)))
    det = list(np.argsort(-np.array([sim3.removal_saving(D, tour, i) for i in range(N)])))
    rnd = list(np.random.default_rng(seed + 99).permutation(N))
    gr = shiftlib.greedy_order(D, N, int(round(0.5 * N)))
    sc = {"compliant_3day": np.full(N, 2), "freezers_all_monthly": np.full(N, 29)}
    if mode != "sens":
        for cov in (0.25, 0.5):
            k = int(round(cov * N))
            for name, o in (("detour", det), ("random", rnd), ("greedy", gr)):
                L = np.full(N, 2); L[o[:k]] = 29; sc[f"freezers{int(cov*100)}_{name}"] = L
    rows = []
    for name, L in sc.items():
        j = dict(inst); j["L"] = L
        for shift in ([True, False] if mode == "base" else [True]):
            km, vmax, vmean = shiftlib.periodic_km(j, T, seed, shift=shift)
            nfz = int((L > 2).sum())
            rows.append(dict(region=reg, seed=seed, mode=mode, routing="shift" if shift else "single",
                scenario=name, km_month=km / DAYS * 30, vehicles_max=vmax, vehicles_mean=vmean, freezers=nfz,
                cost_month=km / DAYS * 30 * 9000 + nfz * 81000))
    return rows
if __name__ == "__main__":
    jobs = [(r, s, "base") for r in REGS for s in range(3)] + [(r, 0, "sens") for r in REGS]
    with mp.get_context("fork").Pool(4) as p, open("shift_results.jsonl", "w") as f:
        for rows in p.imap_unordered(job, jobs):
            for r in rows: f.write(json.dumps({k: (float(v) if hasattr(v, "item") else v) for k, v in r.items()}) + "\n")
            f.flush(); print(rows[0]["region"], rows[0]["seed"], rows[0]["mode"], flush=True)
