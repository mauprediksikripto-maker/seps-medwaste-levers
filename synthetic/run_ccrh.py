import sys, json, os, multiprocessing as mp
sys.path.insert(0, '.')
import sim4
OUT = "ccrh_results.jsonl"
def key(j): return f'{j["structure"]}|{j["geo"]}|{j["seed"]}'
def work(j):
    rows = sim4.run_job(j)
    for r in rows: r["job_key"] = key(j)
    return rows
if __name__ == "__main__":
    jobs = [dict(structure=s, geo=g, seed=k, T=210, N=50) for s in ("iid", "sched", "regime") for g in ("R", "C") for k in range(8)]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try: done.add(json.loads(l)["job_key"])
            except Exception: pass
    jobs = [j for j in jobs if key(j) not in done]
    with mp.Pool(2) as p, open(OUT, "a") as f:
        for rows in p.imap_unordered(work, jobs):
            for r in rows: f.write(json.dumps(r) + "\n")
            f.flush(); os.fsync(f.fileno())
