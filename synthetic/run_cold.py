import sys, json, multiprocessing as mp
sys.path.insert(0, '.')
import sim3
def job(a):
    cold, st, seed = a
    inst = sim3.make_instance(700 + seed, 50, 'R', cold)
    out = []
    for pol, kw in (('periodic', {}), ('oracle', {})):
        r = sim3.simulate(inst, st, pol, 210, seed, **kw)
        out.append(dict(cold=cold, structure=st, seed=seed, policy=pol, **{k: float(v) for k, v in r.items()}))
    al = sim3.tune(inst, st, 'report', 210, seed, r=0.8)
    r = sim3.simulate(inst, st, 'report', 210, seed, alpha=al, r=0.8)
    out.append(dict(cold=cold, structure=st, seed=seed, policy='report0.8', **{k: float(v) for k, v in r.items()}))
    return out
if __name__ == '__main__':
    jobs = [(c, s, k) for c in (0.0, 0.25, 0.5) for s in ('sched',) for k in range(8)]
    with mp.Pool(2) as p, open('cold_results.jsonl', 'w') as f:
        for rows in p.imap_unordered(job, jobs):
            for r in rows: f.write(json.dumps(r) + '\n')
