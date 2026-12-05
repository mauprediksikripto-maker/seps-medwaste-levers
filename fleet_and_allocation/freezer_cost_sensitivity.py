"""Section 6.9: universal-freezer cost as % of three-day compliance when a freezer costs 2x or 3x the base Rp 81,000/month."""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_json(os.path.join(HERE, "shift_results.jsonl"), lines=True); b = d[d["mode"] == "base"]
c = b.groupby(["region", "routing", "scenario"]).agg(cost=("cost_month", "mean"), fz=("freezers", "mean")).reset_index()
cities = ["yogyakarta", "bandarlampung", "metro", "kupang"]
for mult in (2, 3):
    for rt in ("single", "shift"):
        x = c[c.routing == rt].pivot(index="region", columns="scenario", values="cost")
        f = c[(c.routing == rt) & (c.scenario == "freezers_all_monthly")].set_index("region").fz
        rel = 100 * (x.freezers_all_monthly + (mult - 1) * f * 81000) / x.compliant_3day
        print(f"x{mult} {rt:6s} outside dense cities {rel.drop(cities).min():.0f}-{rel.drop(cities).max():.0f}%  dense cities {rel[cities].min():.0f}-{rel[cities].max():.0f}%")
