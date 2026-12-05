# Freezers, reports or forecasts? Levers for compliant medical-waste collection

Code, instances and raw results for the manuscript

> Irawan D, Sudarmaji, Samsudin I. *Freezers, reports or forecasts? Comparing levers for compliant
> medical-waste collection under storage deadlines.* Submitted to Socio-Economic Planning Sciences.

Indonesian regulation (Permen LHK P.56/2015) allows infectious healthcare waste to be stored for two
days above 0 °C or ninety days at or below 0 °C. The repository simulates collection from small
primary-care facilities whose waste is observed only at pickup, and compares three levers that
lower the cost of compliance: forecasting generation, facility reporting, and freezers.

## Repository layout

```
synthetic/        Synthetic instances calibrated to Indonesian facilities (Sections 5.1–5.3, 6.1–6.7)
  sim3.py           simulator: instances, generation structures, policy class I, forecaster,
                    reporting posterior, alpha tuning
  sim4.py           policy class II (chance-constrained rolling-horizon lookahead)
  sim3_master_schedule.py   exact simulator version used for master_schedule_results.jsonl
  run_*.py          experiment drivers (see table below)
  analyze.py        value-of-information tables, best-in-class comparison, Wilcoxon tests
  *.jsonl, *.csv    raw results behind every table and figure
real_networks/    Twelve Indonesian districts on OpenStreetMap road networks (Sections 5.4, 6.8)
  data/<district>/instance_osm.json   facilities, depot, road distance matrix (km)
  data/<district>/results.jsonl       raw results, ten seeds x two generation structures
  exp_runner.py     runs all levers for one district
  analyze12.py      Table 8, Table 9 and Fig. 7 summaries
  sim3.py           simulator version used here (symmetrised road distances, capped 2-opt)
  *.csv             summaries (regions_meta12.csv, main12_sched.csv, paired_tests_real.csv, ...)
notebooks/        Google Colab notebooks (resumable, checkpoint to Google Drive)
  lever_multiwilayah_colab.ipynb   downloads OSM data and builds the district instances
  uji_konfon_colab.ipynb           master-schedule experiment of Section 6.1-6.2
fleet_and_allocation/   Greedy freezer allocation and shift-limited fleets (Sections 6.4, 6.9; Table 10)
  shiftlib.py       optimal route-first, cluster-second split into 8-hour trips; greedy allocation
  run_shift.py      re-routes the district schedules with shift-limited vehicles
  run_greedy_syn.py greedy allocation on the synthetic instances of Table 6
docs/             proposition proof, calibration sources, cost-by-actor calculation
figures/          Figures 1-7 of the manuscript (PDF)
```

## Where each result comes from

| Manuscript item | Script | Raw results |
|---|---|---|
| Section 6.1-6.2, Fig. 4 (value of information) | `uji_konfon_colab.ipynb`, `run_truep.py`, `run_ccrh.py`, `analyze.py` | `master_schedule_results.jsonl`, `truep_results.jsonl`, `ccrh_results.jsonl`, `voi_*.csv` |
| Section 6.3-6.5, Fig. 5 (levers, targeting, combinations) | `run_levers.py`, `run_cold.py` | `levers_results.jsonl`, `cold_results.jsonl` |
| Table 5 (robustness) | `run_robust.py` | `robust_results.jsonl` |
| Table 6, Fig. 6 (regulation-practice gap) | `run_gap.py` | `gap_results.jsonl` |
| Table 7 (costs by actor) | `docs/cost_by_actor.md` | - |
| Table 8, Table 9, Fig. 7 (real road networks) | `real_networks/exp_runner.py`, `analyze12.py` | `real_networks/data/*/results.jsonl` |
| Section 6.4 and Table 6 (greedy allocation) | `fleet_and_allocation/run_greedy_syn.py` | `greedy_syn.jsonl` |
| Section 6.9, Table 10 (shift-limited fleets) | `fleet_and_allocation/run_shift.py` | `shift_results.jsonl`, `table10.md` |

## Reproduce

Python 3.10 or later.

```bash
pip install -r requirements.txt

# synthetic experiments (run inside synthetic/)
cd synthetic
python run_levers.py      # about 15 min on 2 cores
python run_robust.py      # about 30 min on 2 cores
python run_gap.py
python run_truep.py
python run_ccrh.py
python analyze.py

# real road networks (run inside real_networks/)
cd ../real_networks
python exp_runner.py kapuas 10     # one district, ten seeds; resumes if interrupted
python analyze12.py

# greedy allocation and shift-limited fleets
cd ../fleet_and_allocation
python run_greedy_syn.py
python run_shift.py      # about 10 min on 2 cores
```

Seeds are fixed (instances 700 + seed; training realisations seed + 10,000), so the scripts
reproduce the reported numbers. The master-schedule experiment (`master_schedule_results.jsonl`)
was run with `sim3_master_schedule.py`, whose tolerance grid has eight values (0.02-0.6); the
later `sim3.py` adds 0.01, 0.005 and 0.002 and the road-distance handling used for the districts.

To rebuild the district instances from OpenStreetMap, open
`notebooks/lever_multiwilayah_colab.ipynb` in Google Colab (CPU runtime). It installs OSMnx,
saves progress to Google Drive and writes a ZIP when finished.

## Model in one paragraph

Each facility generates infectious waste on day d with probability p_d (type-specific, weekly
pattern, optional fixed service days or busy-quiet regimes). Waste must be collected within L days
of generation (L = 2 without refrigeration, 90 with a freezer). The transporter observes generation
only at pickup, unless the facility reports its first bag (probability r). Policies decide each day
which facilities to visit and route one vehicle. A bag is overdue when waste older than L days is
still at a facility at the start of a day.

## Data notes

- District facility locations are proxies (OpenStreetMap-mapped sites plus sites placed at villages
  and sub-district centres); they do not reproduce the operations of any transporter.
- `sleman_mix` and `gunungkidul_mix` draw facility types from the shares in Table 3 of the
  manuscript, because OpenStreetMap returned only sub-district points there.
- No personal or patient data are included.

## Licence

- Code (`*.py`, `*.ipynb`): MIT, see `LICENSE`.
- Synthetic instances, results and documentation: CC BY 4.0.
- `real_networks/data/`: derived from OpenStreetMap, © OpenStreetMap contributors, available under
  the Open Database License (ODbL) 1.0, see `real_networks/data/LICENSE-ODbL.md`.

## Citation

See `CITATION.cff`. Please cite the article once published.
