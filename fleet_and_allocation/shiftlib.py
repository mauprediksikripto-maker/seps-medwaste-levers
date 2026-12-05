import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "real_networks")); import sim3
SPEED, SERVICE, SHIFT = 40.0, 0.25, 8.0   # km/h, h per stop, h per vehicle-day
LOG = {"trips": [], "infeasible": 0}
def split_cost(D, tour):
    """Optimal split (Beasley) of a giant tour into depot-return trips of at most SHIFT hours."""
    if not tour: return 0.0
    s = [i + 1 for i in tour]; n = len(s); INF = 1e18
    V = [0.0] + [INF] * n; P = [0] * (n + 1); ntrip = [0] * (n + 1)
    for i in range(n):
        if V[i] >= INF: continue
        km = 0.0
        for j in range(i, n):
            km = D[0, s[i]] if j == i else km - D[s[j-1], 0] + D[s[j-1], s[j]]
            km_tot = km + D[s[j], 0]
            dur = km_tot / SPEED + SERVICE * (j - i + 1)
            if dur > SHIFT and j > i: break
            if V[i] + km_tot < V[j+1]:
                V[j+1] = V[i] + km_tot; P[j+1] = i; ntrip[j+1] = ntrip[i] + 1
            km = km_tot
    LOG["trips"].append(ntrip[n])
    return float(V[n])
def periodic_km(inst, T, seed, shift=True):
    LOG["trips"].clear()
    orig = sim3.tour_cost
    if shift: sim3.tour_cost = split_cost
    try: res = sim3.simulate(inst, "iid", "periodic", T, seed)
    finally: sim3.tour_cost = orig
    tr = [x for x in LOG["trips"]] if shift else []
    return res["km"], (max(tr) if tr else 0), (float(np.mean(tr)) if tr else 0)
def greedy_order(D, N, k):
    """Iterative detour: remove the facility with the largest saving from a re-optimised tour, k times."""
    rem = sim3.two_opt(D, list(range(N))); chosen = []
    for _ in range(k):
        sv = [sim3.removal_saving(D, rem, f) for f in rem]
        f = rem[int(np.argmax(sv))]; chosen.append(f); rem.remove(f); rem = sim3.two_opt(D, rem)
    return chosen
