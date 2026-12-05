"""Optimized policy class for every information regime: chance-constrained rolling-horizon
lookahead (CC-RH) with a linear value-function approximation of the cost of lost slack.

Information regimes (what the transporter knows about facility i since its last pickup s):
  none    : nothing -> worst case, first waste may arrive on day s+1
  learned : forecast from date-labelled history (sim3.predict)
  truep   : true daily generation probabilities (upper bound on any forecaster)
  report  : facility reports its first bag with prob r; posterior used while silent
  oracle  : actual arrival days
Chance constraint (per facility): P(oldest waste exceeds L days before the planned visit) <= alpha
=> due_i = alpha-quantile of the first-arrival day + L  (Proposition 1 in the paper draft).

Lookahead (each day t, horizon H): every facility with due < H must be placed on a day k <= due;
facilities with H <= due < 2H may be placed if worthwhile. Cost of placing i on day k =
route insertion cost + lam * cbar * (due_i - k) / (L_i + 1)   [slack lost -> earlier next visit].
Leaving an optional facility out costs cbar (its expected marginal cost on a later route).
Moves: relocate between days and drop/add optional facilities; day-0 route improved by 2-opt.
"""
import numpy as np
import sim3

BIG = sim3.BIG


def first_arrival_due(hz, start_day, t, L, alpha):
    """hz: hazards for days start_day, start_day+1, ... ; returns due (days from t)."""
    surv = np.cumprod(1 - hz); cdf = 1 - surv
    k = int(np.searchsorted(cdf, alpha, side="right"))
    if k >= len(hz):
        return 2 * len(hz)
    return start_day + k + L - t


def lookahead(D, due, H, lam, cbar, L, earliest):
    N = len(due)
    tours = [[] for _ in range(H)]
    day = np.full(N, -1)

    def pen(i, k):
        return lam * cbar * max(0.0, due[i] - k) / (L[i] + 1)

    mand = [i for i in np.argsort(due) if due[i] < H]
    opt = [i for i in np.argsort(due) if H <= due[i] < 2 * H]
    for i in mand:
        lo = int(min(max(earliest[i], 0), max(due[i], 0)))
        best = None
        for k in range(lo, int(min(max(due[i], 0), H - 1)) + 1):
            c, pos = sim3.best_insert(D, tours[k], i); c += pen(i, k)
            if best is None or c < best[0]:
                best = (c, k, pos)
        tours[best[1]].insert(best[2], i); day[i] = best[1]
    for _ in range(2):
        for i in mand + opt:
            lo = int(min(max(earliest[i], 0), max(due[i], 0))); hi = int(min(max(due[i], 0), H - 1))
            if day[i] >= 0:
                cur = sim3.removal_saving(D, tours[day[i]], i) + pen(i, day[i])
                tours[day[i]].remove(i); k0 = day[i]; day[i] = -1
            else:
                cur = cbar if i in opt else BIG; k0 = -1
            best = (cbar if i in opt else BIG, -1, None)        # option: leave out (optional only)
            for k in range(lo, hi + 1):
                c, pos = sim3.best_insert(D, tours[k], i); c += pen(i, k)
                if c < best[0] - 1e-9:
                    best = (c, k, pos)
            if best[1] >= 0:
                tours[best[1]].insert(best[2], i); day[i] = best[1]
    return sim3.two_opt(D, tours[0]) if tours[0] else []


def simulate(inst, structure, info, T, seed, alpha=0.05, lam=1.0, r=0.0, H=5, burn=30):
    rng = np.random.default_rng(seed)
    N = len(inst["base"]); L = inst["L"]; D = sim3.dist_matrix(inst)
    arr, PT = sim3.generate(inst, structure, T, rng, return_p=True)
    U = rng.random((T, N))
    nxt = np.full((T + 1, N), BIG)
    for t in range(T - 1, -1, -1):
        nxt[t] = np.where(arr[t], t, nxt[t + 1])
    last = np.full(N, -1)
    cbar = float(np.mean(D[0, 1:])) * 0.5
    km = 0.0; visits = 0; empty = 0; late = 0; eps = 0
    horizon_days = 3 * H + 10
    for t in range(T):
        due = np.empty(N); earliest = np.zeros(N)
        for i in range(N):
            s = last[i]; a = nxt[s + 1, i]
            if info == "oracle":
                due[i] = (a + L[i] - t) if a < BIG else 2 * H + 10
                earliest[i] = max(0, a - t) if a < BIG else 0
                continue
            if info == "none":
                due[i] = s + 1 + L[i] - t
                continue
            days = np.arange(s + 1, t + horizon_days)
            if info == "truep":
                p = np.clip(PT[np.minimum(days, T - 1), i], 1e-4, 0.999)
            else:
                p = sim3.predict(arr, s, i, inst["prior"][i], days)
            if info.startswith("report"):
                if a <= t and U[a, i] < r:                     # reported: exact
                    due[i] = a + L[i] - t; continue
                past = days <= t
                hz = p.copy(); hz[past] = p[past] * (1 - r) / (1 - p[past] * r)
            else:
                hz = p
            due[i] = first_arrival_due(hz, s + 1, t, L[i], alpha)
        today = lookahead(D, due, H, lam, cbar, L, earliest)
        if today:
            c = sim3.tour_cost(D, today)
            cbar = 0.95 * cbar + 0.05 * c / len(today)
            if t >= burn:
                km += c; visits += len(today)
        if t >= burn:                                   # deadline check before pickups
            for i in range(N):
                a = nxt[last[i] + 1, i]
                if a < BIG and t - a == L[i] + 1:
                    late += 1
        for i in today:
            if t >= burn and not arr[last[i] + 1: t + 1, i].any():
                empty += 1
            last[i] = t
        if t >= burn:
            eps += int(arr[t].sum())
    return dict(km=km, visits=visits, empty=empty / max(visits, 1), late=late / max(eps, 1))


ALPHAS = (0.3, 0.2, 0.12, 0.07, 0.04, 0.02, 0.01)
LAMS = (0.5, 1.0, 2.0)


def tune(inst, structure, info, T, seed, r=0.0, target=0.01):
    """alpha: largest meeting target at lam=1; then lam: cheapest meeting target. Training realisation."""
    tr = seed + 10_000
    al = 0.0
    if info not in ("none", "oracle"):
        al = ALPHAS[-1]
        for a in ALPHAS:
            if simulate(inst, structure, info, T, tr, alpha=a, lam=1.0, r=r)["late"] <= target:
                al = a; break
    best = None
    for lam in LAMS:
        res = simulate(inst, structure, info, T, tr, alpha=al, lam=lam, r=r)
        ok = res["late"] <= target
        key = (not ok, res["km"])
        if best is None or key < best[0]:
            best = (key, lam)
    return al, best[1]


def run_job(job):
    inst = sim3.make_instance(700 + job["seed"], job["N"], job["geo"], 0.0)
    rows = []
    for info, r in (("none", 0), ("learned", 0), ("truep", 0), ("report", 0.5), ("report", 0.8), ("oracle", 0)):
        al, lam = tune(inst, job["structure"], info, job["T"], job["seed"], r=r)
        res = simulate(inst, job["structure"], info, job["T"], job["seed"], alpha=al, lam=lam, r=r)
        name = f"ccrh_{info}" + (str(r) if info == "report" else "")
        rows.append(dict(job, policy=name, alpha=al, lam=lam, **{k: float(v) for k, v in res.items()}))
    return rows
