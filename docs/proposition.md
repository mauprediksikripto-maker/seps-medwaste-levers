# Proposition 1 (safe deferral under pickup-only observation)

**Setting.** Facility i was last emptied at the end of day s. On each day d > s it generates waste with
probability p_d, independently given the information F available to the transporter (history up to s,
covariates, reports). Waste is first generated on day τ = min{d > s : X_d = 1}. Regulation requires that
waste be collected within L days, i.e. a pickup on day v is compliant iff v ≤ τ + L. Between pickups the
transporter observes no generation unless the facility reports.

**Proposition 1.** For any policy that fixes the next pickup day v using F only, and must satisfy the
per-facility chance constraint P(v > τ + L | F) ≤ α,

(a) the latest admissible pickup is v*_α = s + 1 + L + k_α, where
    k_α = max{ k ≥ 0 : 1 − Π_{d=s+1}^{s+k} (1 − p_d) ≤ α };

(b) for stationary p, k_α = ⌊ ln(1 − α) / ln(1 − p) ⌋; in particular k_α = 0 whenever p > α, so no
    forecast, however accurate, allows any deferral beyond the no-information cycle of L + 1 days;

(c) with perfect information the pickup can be deferred to τ + L, an expected (1 − p)/p days beyond the
    no-information cycle. The share of long-run visit savings that the best F-measurable forecaster
    captures is
    [1/(L+1) − 1/(L+1+k_α)] / [1/(L+1) − 1/(L + 1/p)],
    which is zero for every facility with p > α.

**Proof sketch.** P(v > τ + L | F) = P(τ < v − L | F) = 1 − Π_{d=s+1}^{v−L−1}(1 − p_d). The constraint
holds iff v − L − 1 − s ≤ k_α, which gives (a). Taking logarithms with constant p gives (b). Visits recur
every L + 1 + k_α days for the forecaster and every τ − s + L days (expected L + 1/p) under perfect
information, which gives (c). ∎

**Numerical illustration (L = 2 days, P.56/2015 without cold storage).**

| Facility type | p | E[τ − s] (days) | k_α at α = .05 / .12 / .20 | Share captured at α = .20 |
|---|---|---|---|---|
| Private practice (PM) | 0.15 | 6.7 | 0 / 0 / 1 | 38% |
| Clinic (KL) | 0.50 | 2.0 | 0 / 0 / 0 | 0% |
| Outpatient puskesmas (RJ) | 0.85 | 1.2 | 0 / 0 / 0 | 0% |
| Inpatient puskesmas (RI) | 0.95 | 1.05 | 0 / 0 / 0 | 0% |

**Implications.** (i) The ceiling on what forecasting can capture is set by the generation rate and the
risk tolerance, not by model accuracy. (ii) Serial dependence (busy/quiet regimes) can lower the
conditional p_d and allow some deferral, consistent with the larger share (22%) observed for the
true-probability forecaster in the regime scenario. (iii) A report changes the information set itself,
so its value is not bounded by (b): a reported facility gets an exact deadline, and a silent one a
reduced hazard p_d(1 − r)/(1 − p_d r).
