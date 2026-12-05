import sys, json, multiprocessing as mp
sys.path.insert(0, '.')
import sim3
def job(a):
    st, geo, seed = a
    inst = sim3.make_instance(700 + seed, 50, geo, 0.0)
    al = sim3.tune(inst, st, "truep", 210, seed)
    r = sim3.simulate(inst, st, "truep", 210, seed, alpha=al)
    return dict(job_key=f"{st}|{geo}|{seed}", structure=st, geo=geo, seed=seed, policy="truep", alpha=al, **{k: float(v) for k, v in r.items()})
if __name__ == "__main__":
    jobs = [(s, g, k) for s in ("iid", "sched", "regime") for g in ("R", "C") for k in range(12)]
    with mp.Pool(2) as p, open("truep_results.jsonl", "w") as f:
        for r in p.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
