"""Regulation-practice gap.
Current practice (field reports): pickups about monthly or quarterly, no freezers -> waste stored far
beyond the two-day limit. Compliant options: (a) 3-day cycle everywhere; (b) freezers at a share of
facilities (monthly pickups there, legal under the 90-day limit) and 3-day cycle elsewhere, chosen at
random or by route detour; (c) (b) plus 95% reporting at the facilities without freezers.
Monthly cost = travel (Rp/km) + freezer depreciation and electricity."""
import sys, json, multiprocessing as mp
import numpy as np
sys.path.insert(0, '.')
import sim3
T, DAYS = 210, 180
RP_KM, FREEZER_MONTH = 9000, 81000   # Rp per km; Rp per freezer per month (41k depreciation + ~40k power)


def rank_detour(inst):
    D = sim3.dist_matrix(inst); N = len(inst['base'])
    tour = sim3.two_opt(D, list(range(N)))
    return np.argsort(-np.array([sim3.removal_saving(D, tour, i) for i in range(N)]))


def with_L(inst, L):
    j = dict(inst); j['L'] = np.asarray(L); return j


def job(a):
    geo, seed = a
    inst = sim3.make_instance(700 + seed, 50, geo, 0.0); N = 50
    rows = []
    def rec(name, cov, rule, res, nfz):
        km_m = res['km'] / DAYS * 30
        rows.append(dict(geo=geo, seed=seed, scenario=name, cov=cov, rule=rule, km_month=km_m,
                         late=res['late'], freezers=nfz,
                         cost_month=km_m * RP_KM + nfz * FREEZER_MONTH))
    # current practice: monthly pickups everywhere (L=29 -> 30-day cycle), no freezers; late vs 2-day rule
    monthly = sim3.simulate(with_L(inst, np.full(N, 29)), 'sched', 'periodic', T, seed)
    viol = sim3.simulate(with_L(inst, np.full(N, 2)), 'sched', 'periodic', T, seed)  # compliant reference
    rec('practice_monthly', 0, 'none', monthly, 0)
    quarterly = sim3.simulate(with_L(inst, np.full(N, 89)), 'sched', 'periodic', T, seed)
    rec('practice_quarterly', 0, 'none', quarterly, 0)
    rec('compliant_3day', 0, 'none', viol, 0)
    rank = rank_detour(inst); rng = np.random.default_rng(seed + 99); rnd = rng.permutation(N)
    for cov in (0.1, 0.25, 0.5, 0.75, 1.0):
        k = int(round(cov * N))
        for rule, order in (('detour', rank), ('random', rnd)):
            L = np.full(N, 2); L[order[:k]] = 29            # freezers: monthly pickups, legal (<= 90 days)
            res = sim3.simulate(with_L(inst, L), 'sched', 'periodic', T, seed)
            rec('freezers', cov, rule, res, k)
            if rule == 'detour' and cov in (0.25, 0.5):
                al = sim3.tune(with_L(inst, L), 'sched', 'report', T, seed, r=0.95)
                res = sim3.simulate(with_L(inst, L), 'sched', 'report', T, seed, alpha=al, r=0.95)
                rec('freezers+report95', cov, rule, res, k)
    return rows


if __name__ == '__main__':
    jobs = [(g, s) for g in ('R', 'C') for s in range(6)]
    with mp.Pool(2) as p, open('gap_results.jsonl', 'w') as f:
        for rows in p.imap_unordered(job, jobs):
            for r in rows: f.write(json.dumps({k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in r.items()}) + '\n')
            f.flush()
