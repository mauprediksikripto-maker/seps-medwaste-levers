# Costs and benefits by actor (per targeted freezer / per facility, per month)

Assumptions: light-truck operating cost Rp 9,000/km; freezer Rp 3.9 million, 8-year life; 1.1 kWh/day;
tariff Rp 900–1,444.70/kWh (S-1 social to B-2/R-1). Travel figures from run_levers.py (structure "sched",
random and clustered geography, 6 seeds), 50 facilities, ~3,200–6,100 km/month under the periodic schedule.

| Actor | Item | Value |
|---|---|---|
| Facility / health office (pays for freezer) | Depreciation | ≈ Rp 41,000 |
| | Electricity (33 kWh) | ≈ Rp 30,000–48,000 |
| | **Total cost** | **≈ Rp 70,000–89,000** |
| Transporter (saves travel) | Travel saved per targeted freezer at 25% coverage (21.2% of periodic travel ÷ 12.5 freezers) | ≈ 54–103 km |
| | **Money saved** | **≈ Rp 0.49–0.93 million** |
| | Benefit / cost | ≈ 6–13 × |
| Facility (pickup frequency) | Pickups needed: every 3 days without freezer vs at least every 91 days with one | ≈ 10 → ≤ 1 per month |
| | Under per-visit pricing (e.g. Rp 500,000 per additional arrival in a published contract) the facility captures the saving; under a fixed monthly fee the transporter does | — |

Reporting (cost of the channel itself ≈ 0 when built into the transporter's app or WhatsApp; the
real cost is compliance effort):

| Compliance r | Travel saved vs periodic | Per facility per month (random geography) |
|---|---|---|
| 0.2 – 0.5 | ≈ 2.5% | ≈ 3 km ≈ Rp 27,000 |
| 0.8 | 5.9% | ≈ 7 km ≈ Rp 65,000 |
| 0.95 | 13.7% | ≈ 17 km ≈ Rp 150,000 |

Compliance break-even against forecasting: in every tested setting, reporting at r ≥ 0.2 already
saves more travel than deadline-respecting forecasting (1.5–1.7%); under a strict 0.1% tolerance
forecasting saves essentially nothing (0.03%) while 95% reporting still saves 2.0%.

Implication for policy design: because benefits accrue to the transporter while the freezer is bought
by the facility or health office, cost sharing (e.g. a transporter-financed freezer in exchange for a
lower pickup frequency, or a health-office subsidy recovered through lower collection fees) is needed
for the targeted allocation to be adopted.
