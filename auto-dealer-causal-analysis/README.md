# Auto Dealer Experiment & Causal Analysis

**Design an A/B test and measure the true impact of a business change**: a portfolio project in experimentation and causal inference on ~610,000 rows of synthetic car-dealership data.

> A fictional Noida multi-brand car service chain (**AutoNova Service Network**, 18 dealerships) launched a change last quarter and claims it improved results. Nobody checked whether the improvement was real or just seasonal. This project checks.

## Headline results

| Question | Method | Answer (95% CI) | Decision |
|---|---|---|---|
| Does the new **Quality Gate** (technician second-check + road test) cut repeat repairs? | Randomised A/B pilot, 9,896 vehicles | **−2.49 pp** [−3.88, −1.09] on a 15.9% base (−15.6%). All guardrails pass. | **GO** (staged rollout + 10% holdout) |
| Did last quarter's **Digital Diagnostic Protocol (DDP)** really cut repeat repairs by 6.7 pp? | Difference-in-differences vs a comparable control region | **−1.59 pp** [−2.61, −0.57]. Only **~24%** of the claimed drop; the rest is seasonality. | **KEEP, restate the claim**, randomise any further rollout |

![DiD trends](reports/figures/06_did_trends.png)

## What's inside

```
├── data/
│   ├── raw/                         # generated data (gzipped CSV, ~610k rows) + data dictionary
│   └── README.md
├── src/
│   ├── generate_data.py             # reproducible synthetic data with realistic defects (fixed seed)
│   ├── cleaning.py                  # part-code remapping, odometer repair, failure-code imputation, repeat flag
│   ├── experiment_stats.py          # power, SRM, balance, Welch t, bootstrap, CUPED, Lin regression adjustment
│   └── did.py                       # TWFE DiD, wild cluster bootstrap, event study, placebo, segments
├── notebooks/
│   ├── analysis.ipynb               # ★ executed analysis notebook (all outputs & charts)
│   └── build_notebook.py            # source of the notebook (diff-friendly)
├── docs/
│   ├── 01_experiment_design.md      # ★ pre-registration: hypothesis, metrics, guardrails, power, decision rule
│   ├── 02_decision_memo.md          # ★ one-page go / no-go / extend memo
│   └── 03_threats_to_validity.md    # what could make the causal estimates wrong
├── reports/
│   ├── figures/                     # all charts (PNG)
│   ├── results.json                 # every number in the memo, machine-readable
│   └── Project_Report.docx          # full written report
├── tests/test_stats.py              # unit tests for the statistical functions
├── requirements.txt
└── run_all.sh                       # one command: data → notebook → tests
```

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh            # regenerates the data, executes the notebook, runs tests (~2 min)
```

## Data (synthetic, ~610k rows)

| Table | Rows | Notes |
|---|---|---|
| `vehicle_sales` | 72,000 | 7 brands, 27 models, Petrol / Diesel / CNG / EV |
| `service_job_cards` | 485,931 | Jan-2024 → Oct-2026, 18 dealers |
| `warranty_claims` | 41,461 | standard warranty + goodwill/campaign |
| `quality_gate_experiment` | 10,995 | A/B pilot, vehicle-level randomisation |
| `part_code_mapping`, `dealers` | ~770 | lookup tables |

**Deliberate data-quality problems, all handled and documented:**
1. **Part codes change after a supplier switch** (1-Oct-2025: `BSH-EL-0042` → `SPXEL042N`), with messy case and whitespace, and 7% of codes missing from the mapping table. Fixed with normalisation, the mapping table and a regex fallback, leaving 0 unmapped.
2. **Warranty claims missing failure codes**: 5.4% before the switch and 14.8% after, so the missingness is not random. Imputed from the part-level mode and flagged; imputed codes are never used as an outcome.
3. **Odometer readings that go backwards**: 4,611 backward steps from digit drops, transpositions and resets. 5,750 readings were flagged and re-imputed from the vehicle's own km/day rate.
4. **Duplicate job cards**: 1,936 removed.

## Methods checklist

- [x] Hypothesis, primary metric chosen from 3 candidates, with a documented rationale
- [x] Guardrail metrics with pre-registered non-inferiority margins
- [x] Power analysis (closed form + Cohen's h) and duration from measured enrolment capacity
- [x] Sample-ratio-mismatch detection, root-cause drill-down (dealer × week), remediation
- [x] Randomisation balance (standardised mean differences)
- [x] Effect estimates: Welch t-test, χ², percentile bootstrap, delta-method relative CI
- [x] Difference-in-differences: two-way FE, dealer-clustered SEs, **wild cluster bootstrap** (18 clusters)
- [x] Parallel trends: event study + joint F-test of leads, linear pre-trend, placebo launch date
- [x] Segment effects with Benjamini–Hochberg correction and an interaction test
- [x] **Stretch:** CUPED and Lin (2013) regression adjustment, with variance reduction and the shorter test duration it implies
- [x] Every estimate reported with a 95% confidence interval
- [x] Estimators validated against the simulation's known ground truth

## Key charts

| | |
|---|---|
| ![SRM](reports/figures/03_srm.png) | ![Event study](reports/figures/07_event_study.png) |
| ![QG segments](reports/figures/04_qg_segments.png) | ![CUPED](reports/figures/05_cuped.png) |

## Tech
Python 3.10+, pandas, NumPy, SciPy, statsmodels, matplotlib, Jupyter.

*All companies, dealers, customers and figures are fictional. Car brands and models are used only as realistic product labels.*
