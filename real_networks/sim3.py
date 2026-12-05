"""Confound test: can prediction capture the value of information when generation IS predictable,
and how much does imperfect facility reporting retain?

Generation structures
  iid    : weekday pattern only (previous experiment)
  sched  : each facility has 1-2 fixed service weekdays (e.g. immunisation day) with high rate
  regime : 2-state Markov per facility (busy/quiet, persistence 0.9)
Predictor (used by all learning policies): per-facility weekday rate x recency factor (last 14
observed days), Beta-smoothed toward the facility-type prior. Bags are date-labelled, so the
full history up to the last physical visit is observed.
Policies (same master schedule + rolling-horizon planner; differ only in the skip rule)
  periodic, point, dfc (alpha tuned on a training realisation, late <= target),
  report_r (facility reports its first bag with prob r; posterior used when silent), oracle.
Deadline: Permen LHK P.56/2015 -> 2 days without cold storage.
"""
import numpy as np

TYPES = {"RI": (0.95, 2.0), "RJ": (0.85, 1.0), "KL": (0.50, 0.5), "PM": (0.15, 0.2)}
MIX = {"RI": 0.10, "RJ": 0.25, "KL": 0.30, "PM": 0.35}
WEEK = np.array([1, 1, 1, 1, 1, 0.8, 0.3])
BIG = 10 ** 6
ALPHA_GRID = (0.6, 0.45, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002)


def make_instance(seed, N=50, geo="R", cold_frac=0.0, size=100.0):
    g = np.random.default_rng(seed)
    kinds = g.choice(list(MIX), size=N, p=list(MIX.values()))
    if geo == "R":
        xy = g.uniform(0, size, (N, 2))
    else:
        centers = g.uniform(10, size - 10, (5, 2))
        xy = centers[g.integers(0, 5, N)] + g.normal(0, 6, (N, 2))
    base = np.clip(np.array([TYPES[k][0] for k in kinds]) * g.uniform(0.7, 1.3, N), 0.02, 0.99)
    sched_days = [g.choice(7, size=g.integers(1, 3), replace=False) for _ in range(N)]
    cold = g.random(N) < cold_frac
    return dict(xy=xy, depot=np.array([size / 2, size / 2]), kinds=list(kinds), base=base,
                sched_days=sched_days, L=np.where(cold, 90, 2),
                prior=np.array([TYPES[k][0] for k in kinds]))


def generate(inst, structure, T, rng, return_p=False):
    N = len(inst["base"]); wk = WEEK[np.arange(T) % 7]
    p = np.repeat(inst["base"][None], T, 0) * wk[:, None]
    if structure == "sched":
        mult = np.full((7, N), 0.35)
        for i, ds in enumerate(inst["sched_days"]):
            mult[ds, i] = 2.8
        p = p * mult[np.arange(T) % 7]
    elif structure == "regime":
        state = np.zeros((T, N), bool); state[0] = rng.random(N) < 0.5
        for t in range(1, T):
            flip = rng.random(N) < 0.1
            state[t] = np.where(flip, ~state[t - 1], state[t - 1])
        p = p * np.where(state, 1.8, 0.2)
    p = np.clip(p, 0, 0.99)
    a = rng.random((T, N)) < p
    return (a, p) if return_p else a


def dist_matrix(inst):
    if inst.get("D") is not None:                 # real road distances (km), depot first
        D = np.asarray(inst["D"], float)              # road graph has one-way links -> symmetrise
        return (D + D.T) / 2                         # (2-opt assumes symmetric costs; asymmetric D can loop)
    P = np.vstack([inst["depot"], inst["xy"]])
    return np.linalg.norm(P[:, None] - P[None], axis=2)


def _seq(tour):
    return [0] + [i + 1 for i in tour] + [0]


def tour_cost(D, tour):
    s = _seq(tour)
    return float(sum(D[s[k], s[k + 1]] for k in range(len(s) - 1)))


def best_insert(D, tour, f):
    s = _seq(tour); best, pos = BIG, 0
    for k in range(len(s) - 1):
        c = D[s[k], f + 1] + D[f + 1, s[k + 1]] - D[s[k], s[k + 1]]
        if c < best:
            best, pos = c, k
    return best, pos


def removal_saving(D, tour, f):
    k = tour.index(f); s = _seq(tour)
    return D[s[k], f + 1] + D[f + 1, s[k + 2]] - D[s[k], s[k + 2]]


def two_opt(D, tour):
    s = _seq(tour); improved = True; sweeps = 0
    while improved and sweeps < 200:                 # safety cap
        improved = False; sweeps += 1
        for a in range(1, len(s) - 2):
            for b in range(a + 1, len(s) - 1):
                if D[s[a-1], s[a]] + D[s[b], s[b+1]] > D[s[a-1], s[b]] + D[s[a], s[b+1]] + 1e-9:
                    s[a:b+1] = s[a:b+1][::-1]; improved = True
    return [x - 1 for x in s[1:-1]]


def plan_today(D, due, H, earliest):
    tours = [[] for _ in range(H)]
    for f in [i for i in np.argsort(due) if due[i] < H]:
        k = int(max(0, due[f], earliest[f] if earliest[f] <= due[f] else 0))
        k = min(k, H - 1); c, pos = best_insert(D, tours[k], f); tours[k].insert(pos, f)
    for _ in range(2):
        for k in range(H - 1, -1, -1):
            for f in list(tours[k]):
                save = removal_saving(D, tours[k], f); best = (0.0, None, None)
                lo = int(max(0, min(earliest[f], due[f]))); hi = int(min(max(due[f], 0), H - 1))
                for k2 in range(lo, hi + 1):
                    if k2 == k:
                        continue
                    c, pos = best_insert(D, tours[k2], f)
                    if c - save < best[0] - 1e-9:
                        best = (c - save, k2, pos)
                if best[1] is not None:
                    tours[k].remove(f); tours[best[1]].insert(best[2], f)
    if tours[0]:
        thr = 0.5 * float(np.mean([D[0, f + 1] for f in tours[0]]))
        for f in [i for i in np.argsort(due) if H <= due[i] < 2 * H and earliest[i] <= 0]:
            c, pos = best_insert(D, tours[0], f)
            if c < thr:
                tours[0].insert(pos, f)
    return two_opt(D, tours[0]) if tours[0] else []


def predict(arr, last_i, i, prior_i, days):
    """Per-facility weekday rate x recency factor, from history up to last physical visit."""
    a0 = 10.0
    h = arr[: last_i + 1, i] if last_i >= 0 else arr[:0, i]
    n = len(h); wd = np.arange(n) % 7
    cnt = np.bincount(wd, minlength=7).astype(float)
    hit = np.bincount(wd, weights=h.astype(float), minlength=7)
    w = (hit + a0 * prior_i * WEEK) / (cnt + a0)
    if n >= 7:
        recent = h[-14:].mean(); longrun = (h.sum() + a0 * prior_i) / (n + a0)
        rho = (recent * min(len(h[-14:]), 14) + 5 * longrun) / (min(len(h[-14:]), 14) + 5) / max(longrun, 1e-3)
    else:
        rho = 1.0
    return np.clip(w[days % 7] * rho, 1e-4, 0.999)


def simulate(inst, structure, policy, T, seed, alpha=0.1, r=0.0, H=5, burn=30):
    rng = np.random.default_rng(seed)
    N = len(inst["base"]); L = inst["L"]; D = dist_matrix(inst)
    arr, PT = generate(inst, structure, T, rng, return_p=True)
    U = rng.random((T, N))                                     # reporting draws
    nxt = np.full((T + 1, N), BIG)
    for t in range(T - 1, -1, -1):
        nxt[t] = np.where(arr[t], t, nxt[t + 1])
    last = np.full(N, -1); vlast = np.full(N, -1)
    km = 0.0; visits = 0; empty = 0; late = 0; eps = 0
    for t in range(T):
        due = vlast + 1 + L - t; due = due.astype(float); earliest = np.zeros(N)
        if policy != "periodic":
            for i in range(N):
                a = nxt[last[i] + 1, i]
                has = a <= t
                if policy == "oracle":
                    eb = not has
                else:
                    days = np.arange(last[i] + 1, t + 1)
                    if policy == "truep":                       # best possible forecaster:
                        pr = np.clip(PT[days, i], 1e-4, 0.999)  # knows true daily probabilities
                    else:
                        pr = predict(arr, last[i], i, inst["prior"][i], days)
                    q = 1 - np.prod(1 - pr)
                    if policy == "point":
                        eb = pr.sum() < 0.5
                    elif policy in ("dfc", "truep"):
                        eb = q < alpha
                    else:                                       # report_r
                        reported = has and U[a, i] < r
                        if reported:
                            eb = False
                        else:
                            post = q * (1 - r) / (q * (1 - r) + (1 - q) + 1e-12)
                            eb = post < alpha
                if eb:
                    if due[i] <= 0:
                        vlast[i] = t; due[i] = 1 + L[i]
                    earliest[i] = 1
        today = plan_today(D, due, H, earliest)
        if today and t >= burn:
            km += tour_cost(D, today); visits += len(today)
        if t >= burn:                                   # deadline check before pickups
            for i in range(N):
                a = nxt[last[i] + 1, i]
                if a < BIG and t - a == L[i] + 1:
                    late += 1
        for i in today:
            if t >= burn and not arr[last[i] + 1: t + 1, i].any():
                empty += 1
            last[i] = t; vlast[i] = t
        if t >= burn:
            eps += int(arr[t].sum())
    return dict(km=km, visits=visits, empty=empty / max(visits, 1), late=late / max(eps, 1))


def tune(inst, structure, policy, T, seed, r=0.0, target=0.01):
    """Largest alpha (cheapest) whose late share <= target on a separate training realisation."""
    for al in ALPHA_GRID:
        if simulate(inst, structure, policy, T, seed + 10_000, alpha=al, r=r)["late"] <= target:
            return al
    return 0.0


def run_job(job):
    """job = dict(structure, geo, seed, T, N). Returns list of result rows."""
    inst = make_instance(700 + job["seed"], job["N"], job["geo"], 0.0)
    rows = []
    plan = [("periodic", {}), ("point", {}), ("oracle", {})]
    al = tune(inst, job["structure"], "dfc", job["T"], job["seed"])
    plan.append(("dfc", {"alpha": al}))
    for r in (0.5, 0.8):
        alr = tune(inst, job["structure"], "report", job["T"], job["seed"], r=r)
        plan.append((f"report{r}", {"alpha": alr, "r": r}))
    for name, kw in plan:
        res = simulate(inst, job["structure"], "report" if name.startswith("report") else name,
                       job["T"], job["seed"], **kw)
        rows.append(dict(job, policy=name, alpha=kw.get("alpha"), **res))
    return rows
