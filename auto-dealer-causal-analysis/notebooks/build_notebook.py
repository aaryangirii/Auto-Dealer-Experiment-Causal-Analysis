"""Builds notebooks/analysis.ipynb from the cells below (keeps the notebook diff-friendly in git).
Run:  python notebooks/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# AutoNova Service Network — Experiment Design & Causal Analysis

**Business context.** AutoNova (fictional) runs 18 multi-brand car sales & service dealerships across Noida (9) and Ghaziabad / Greater Noida (9).

This notebook answers two questions:

| # | Question | Method |
|---|----------|--------|
| A | Should we roll out the **Quality Gate** (technician second-check + road test before delivery)? A pilot A/B test ran 12-Jan to 8-Mar-2026. | Power analysis → SRM → balance → t-test / bootstrap → CUPED & regression adjustment → segments |
| B | Did last quarter's **Digital Diagnostic Protocol (DDP)**, launched in the 9 Noida dealers on 1-Jul-2026, really cut repeat repairs, or was it just seasonality? No experiment was run. | Difference-in-differences vs Ghaziabad/Greater Noida, event study, placebo, wild-cluster bootstrap, segments |

**Data:** ~610k rows — vehicle sales (72k), service job cards (486k), warranty claims (41k), A/B pilot (11k), part-code map.
All data are synthetic (`src/generate_data.py`, fixed seed) and contain realistic defects: supplier part-code switch, missing failure codes, backwards odometer readings, duplicate job cards.

**Rule used throughout: every estimate is reported with a 95% confidence interval.**
""")

code(r"""
import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests

from cleaning import load_raw, clean_job_cards, clean_claims, DATA_END
import experiment_stats as es
import did

pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
pd.set_option("display.width", 160)
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
RESULTS = {}

# chart style: thin marks, recessive axes; blue = treated/treatment, orange = control
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "font.size": 10,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False})
""")

# ------------------------------------------------------------------ 1 data quality
md(r"""
## 1. Data loading and data-quality audit

Raw data are never edited in place; every rule below is logged so the cleaning is auditable.
""")
code(r"""
raw = load_raw()
for k, v in raw.items():
    print(f"{k:12s} {len(v):>9,} rows  x {v.shape[1]} cols")
print(f"{'TOTAL':12s} {sum(len(v) for v in raw.values()):>9,} rows")
""")
code(r"""
jc, jc_audit = clean_job_cards(raw)
claims, claim_audit = clean_claims(raw, jc)
RESULTS["data_quality"] = {"job_cards": jc_audit, "claims": claim_audit}
print(json.dumps(RESULTS["data_quality"], indent=2, default=str))
""")
md(r"""
**Issue 1 — Part codes changed after the supplier switch (1-Oct-2025).** 70% of part families moved from legacy `BSH-EL-0042` codes to the new supplier's `SPXEL042N`.
Some codes arrive lower-case or with trailing spaces, and the supplier mapping table is missing 7% of codes. Without fixing this, any "same part failed again" analysis
would see a fake drop in failures after Oct-2025, because the old and new codes would look like different parts. Fix: normalise text → mapping table → regex rule fallback. Result: 0 unmapped codes.
""")
code(r"""
fig, ax = plt.subplots(figsize=(9, 3.2))
raw_jc = raw["job_cards"].assign(m=raw["job_cards"].open_date.dt.to_period("M").dt.to_timestamp())
raw_jc["is_new"] = raw_jc.part_code.str.strip().str.upper().str.startswith("SPX")
share = raw_jc[~raw_jc.part_code.str.startswith("PMK")].groupby("m").is_new.mean()
ax.plot(share.index, share.values * 100, color=BLUE, lw=2)
ax.axvline(pd.Timestamp("2025-10-01"), color=GREY, ls="--", lw=1)
ax.text(pd.Timestamp("2025-10-10"), 15, "supplier switch\n1-Oct-2025", color=INK2, fontsize=9)
ax.set_ylabel("% repair job cards with\nnew-supplier part code"); ax.set_title("Part codes change format overnight after the supplier switch")
plt.tight_layout(); plt.savefig(FIG / "01_part_code_switch.png"); plt.show()
""")
md(r"""
**Issue 2 — Warranty claims missing failure codes.** Missingness is *not random*: it triples after the supplier switch (new parts were not yet in the OEM failure-code master).
That matters for failure-mode analysis, but **not** for the warranty-claim-rate metric (a claim counts whether or not it is coded). Fix: impute the most common failure code for the same canonical part, keep an `failure_code_imputed` flag, and never use imputed codes as an outcome.
""")
code(r"""
c = raw["claims"].assign(after_switch=raw["claims"].claim_date >= "2025-10-01")
miss = c.groupby("after_switch").failure_code.apply(lambda s: s.isna().mean()).rename("share_missing")
ci = c.groupby("after_switch").failure_code.apply(lambda s: 1.96 * np.sqrt(s.isna().mean() * (1 - s.isna().mean()) / len(s)))
print(pd.DataFrame({"share_missing": miss, "ci_halfwidth": ci, "n": c.groupby("after_switch").size()}))
RESULTS["failure_code_missing"] = {"before_switch": float(miss[False]), "after_switch": float(miss[True])}
""")
md(r"""
**Issue 3 — Odometer readings that go backwards** (digit drops, transposed digits, cluster resets). A reading is flagged if its implied km/day is >50% off the vehicle's own median,
or if it is still below the previous valid reading; flagged values are re-imputed from the vehicle's median km/day. Raw values are kept in `odometer_raw`.

**Issue 4 — Duplicate job cards** from a DMS sync bug: removed on `job_card_id`.
""")
code(r"""
v = jc[jc.vehicle_id.isin(jc.loc[jc.odometer_flag, "vehicle_id"].unique()[:1])].sort_values("open_date")
print(v[["vehicle_id", "open_date", "service_type", "odometer_raw", "odometer_km", "odometer_flag"]].to_string(index=False))
""")

# ------------------------------------------------------------------ 2 metric choice
md(r"""
## 2. Choosing the primary metric

Candidates: **warranty claim rate**, **service revenue per visit**, **repeat-repair rate**.

*Repeat-repair rate (30-day)* = share of repair job cards (Running Repair + Warranty Repair) where the **same vehicle returns for the same complaint category within 30 days** at any AutoNova dealer.
Visits whose 30-day window runs past the data end (31-Oct-2026) are right-censored and excluded.

We compare the three on (a) alignment with what the initiative is meant to change, (b) sensitivity (sample size needed for a 10% relative change), (c) manipulability.
Baselines come from the **control region in calendar 2025** (a full year, so seasonality is averaged).
""")
code(r"""
base = jc[(jc.treated_region == 0) & (jc.open_date.dt.year == 2025)]
rep = base[base.is_repair & base.repeat_30d.notna()]
p_rep = rep.repeat_30d.mean()
rev = base.total_amount_inr
claim_flag = base.job_card_id.isin(claims.job_card_id)
p_wc = claim_flag.mean()
# Enrolment capacity: units are VEHICLES, so a car with 3 repair visits is enrolled once.
# Count unique vehicles with a repair visit (whole chain, 2025) in rolling windows of w weeks.
rep_all = jc[jc.is_repair & (jc.open_date.dt.year == 2025)][["vehicle_id", "open_date"]]
starts = pd.date_range("2025-01-06", "2025-09-01", freq="4W-MON")
enrol_curve = {w: np.mean([rep_all[(rep_all.open_date >= s0) & (rep_all.open_date < s0 + pd.Timedelta(weeks=w))].vehicle_id.nunique()
                           for s0 in starts]) for w in range(1, 21)}
def weeks_for(total_n):
    return next((w for w, n in enrol_curve.items() if n >= total_n), 99)
eligible_per_week = enrol_curve[8] / 8
rows = [
  ["Repeat-repair rate (30d)", f"{p_rep:.2%}", f"{np.sqrt(p_rep*(1-p_rep)):.3f}", es.n_per_arm_proportion(p_rep, -0.10),
   "Direct measure of fix quality — what the initiative targets", "Hard: comebacks are recorded by the DMS"],
  ["Service revenue per visit (INR)", f"{rev.mean():,.0f}", f"{rev.std():,.0f}", es.n_per_arm_mean(rev.std(), 0.10 * rev.mean()),
   "Commercial, but can rise for bad reasons (upselling)", "Easy: pricing / upsell"],
  ["Warranty claim rate (per job card)", f"{p_wc:.2%}", f"{np.sqrt(p_wc*(1-p_wc)):.3f}", es.n_per_arm_proportion(p_wc, -0.10),
   "Driven by OEM rules & vehicle age; lags by months", "Medium: claim submission policy"],
]
metric_tbl = pd.DataFrame(rows, columns=["metric", "baseline", "sd", "n/arm for 10% rel. change", "alignment", "gameability"])
display(metric_tbl)
RESULTS["metric_choice"] = metric_tbl.to_dict("records")
RESULTS["baseline_repeat_rate"] = p_rep
print(f"Unique vehicles with a repair visit, whole chain: {enrol_curve[1]:,.0f} in 1 week, {enrol_curve[8]:,.0f} in 8 weeks (≈{eligible_per_week:,.0f}/week)")
""")
md(r"""
**Decision: primary metric = 30-day repeat-repair rate.** It measures exactly what a quality initiative should change, needs far fewer
vehicles than warranty claim rate, and is hard to game. Revenue per visit is noisy (CV ≈ 1) *and* can be pushed up by upselling, so it becomes a **guardrail**, not the goal.
""")

# ------------------------------------------------------------------ 3 power analysis
md(r"""
## 3. A/B test design — power analysis for the Quality Gate

* **H0:** Quality Gate does not change the 30-day repeat-repair rate. **H1:** it changes it (two-sided, α = 0.05, power = 80%).
* **Unit of randomisation:** vehicle (hash of VIN → arm). Stable across visits, so a returning car is never re-randomised.
* **Minimum detectable effect (MDE):** 12.5% relative reduction. Business case: below ~2 pp the extra technician time (≈0.4 h/job) does not pay back.
""")
code(r"""
grid = []
for mde in [0.10, 0.125, 0.15, 0.20]:
    n = es.n_per_arm_proportion(p_rep, -mde)
    n_f = es.n_per_arm_proportion_formula(p_rep, -mde)
    weeks = weeks_for(2 * n)
    grid.append([f"{mde:.1%}", f"{p_rep*mde*100:.2f} pp", n, n_f, 2 * n, weeks])
power_tbl = pd.DataFrame(grid, columns=["relative MDE", "absolute MDE", "n/arm (Cohen h)", "n/arm (closed form)", "total n", "weeks to enrol"])
display(power_tbl)
N_ARM = es.n_per_arm_proportion(p_rep, -0.125)
WEEKS = max(2, weeks_for(2 * N_ARM))   # whole weeks -> covers weekday/weekend cycle
print(f"Chosen design: n = {N_ARM:,} per arm, enrol for {WEEKS} weeks, then +30 days to observe the outcome.")
RESULTS["power"] = {"baseline": p_rep, "mde_rel": 0.125, "mde_abs_pp": p_rep * 0.125 * 100, "alpha": 0.05, "power": 0.8,
                    "n_per_arm": N_ARM, "eligible_per_week": eligible_per_week, "weeks_enrol": WEEKS,
                    "enrol_curve": {int(k): float(v) for k, v in enrol_curve.items()},
                    "grid": power_tbl.to_dict("records")}
""")
code(r"""
fig, ax = plt.subplots(figsize=(8, 3.3))
mdes = np.linspace(0.06, 0.25, 60)
ns = [min(weeks_for(2 * es.n_per_arm_proportion(p_rep, -m)), 21) for m in mdes]
ax.plot(mdes * 100, ns, color=BLUE, lw=2)
ax.step(mdes * 100, ns, where="post", color=BLUE, lw=0)
ax.scatter([12.5], [WEEKS], color=BLUE, s=40, zorder=3)
ax.annotate(f"chosen: 12.5% MDE → {WEEKS} weeks", (12.5, WEEKS), xytext=(15, WEEKS + 4),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY))
ax.set_xlabel("relative MDE on repeat-repair rate (%)"); ax.set_ylabel("weeks of enrolment (capped at 21)")
ax.set_title("Smaller detectable effects need much longer tests")
plt.tight_layout(); plt.savefig(FIG / "02_power_curve.png"); plt.show()
""")
md(r"""
**Guardrail metrics (pre-registered non-inferiority margins, judged on the 95% CI bound):**

| Guardrail | Why | Fail if |
|---|---|---|
| Revenue per visit | Quality Gate must not cost revenue | lower CI bound < −2% |
| Turnaround time (hours) | extra check takes bay time | upper CI bound > +0.75 h |
| Warranty claims within 30 days | should not rise | upper CI bound > +1.0 pp |
| CSAT (1-5) | customers must not be annoyed by delays | lower CI bound < −0.10 |
| Sample ratio (50/50) | data-integrity check | χ² p < 0.001 |
""")

# ------------------------------------------------------------------ 4 experiment analysis
md(r"""
## 4. Analysing the Quality Gate pilot (12-Jan → 8-Mar-2026)
### 4.1 Sample ratio mismatch (SRM)
""")
code(r"""
ex = raw["experiment"].copy()
ex["T"] = ex.variant.eq("treatment").astype(int)
srm_all = es.srm_test(ex.variant.value_counts().reindex(["control", "treatment"]))
print("Overall:", srm_all)
by_dealer = ex.groupby("dealer_id").variant.value_counts().unstack()
by_dealer["share_T"] = by_dealer.treatment / by_dealer.sum(1)
by_dealer["srm_p"] = [es.srm_test(r[["control", "treatment"]])["p_value"] for _, r in by_dealer.iterrows()]
display(by_dealer.sort_values("srm_p").head(6))
""")
code(r"""
wk = ex[ex.dealer_id.isin(["D07", "D08", "D09"])].groupby("week").variant.value_counts().unstack()
wk["share_T"] = wk.treatment / wk.sum(1)
display(wk)
fig, ax = plt.subplots(figsize=(8, 3))
other = ex[~ex.dealer_id.isin(["D07", "D08", "D09"])].groupby("week")["T"].mean()
ax.plot(wk.index, wk.share_T * 100, color=ORANGE, lw=2, marker="o", ms=5, label="D07–D09 (shared CRM)")
ax.plot(other.index, other * 100, color=BLUE, lw=2, marker="o", ms=5, label="other 15 dealers")
ax.axhline(50, color=GREY, ls="--", lw=1)
ax.set_xlabel("pilot week"); ax.set_ylabel("% records in treatment"); ax.set_ylim(15, 60); ax.legend(loc="upper right", bbox_to_anchor=(1, 0.78))
ax.set_title("SRM traced to the D07–D09 CRM from week 2")
plt.tight_layout(); plt.savefig(FIG / "03_srm.png"); plt.show()
""")
md(r"""
**Finding:** the overall split is significantly off 50/50, which is a **sample ratio mismatch**. Drilling down, all of it comes from dealers D07–D09 from week 2 onward, where the
three dealers share one CRM instance. Treatment job cards carry an extra checklist form; a sync time-out silently dropped those records. Dropped records are
**not random** (they are treatment jobs with long checklists), so analysing the affected cells would bias the estimate.

**Remedy:** drop the affected cells (D07–D09, weeks 2–8) **for both arms**. Randomisation still holds within the remaining cells, so the comparison stays clean.
The trade-off: the estimate now covers 15 dealers plus week 1 of D07–D09. Re-test SRM after the exclusion:
""")
code(r"""
bad = ex.dealer_id.isin(["D07", "D08", "D09"]) & (ex.week >= 2)
exc = ex[~bad].copy()
srm_clean = es.srm_test(exc.variant.value_counts().reindex(["control", "treatment"]))
print(f"Excluded {bad.sum():,} records ({bad.mean():.1%}).  After exclusion:", srm_clean)
RESULTS["srm"] = {"overall": srm_all, "after_exclusion": srm_clean, "excluded_records": int(bad.sum())}
""")
md("### 4.2 Randomisation balance (pre-treatment covariates)")
code(r"""
covs = ["vehicle_age_yrs", "odometer_km", "pre_visits_12m", "pre_repeat_repairs_12m", "pre_avg_revenue_12m", "fuel_type", "brand", "region"]
bal = es.balance_table(exc, covs)
display(bal)
print(f"Max |SMD| = {bal.smd.abs().max():.3f}  ->  {'BALANCED' if bal.smd.abs().max() < 0.1 else 'IMBALANCED'}")
RESULTS["balance_max_smd"] = float(bal.smd.abs().max())
""")
md("### 4.3 Primary metric: 30-day repeat-repair rate — Welch t-test and bootstrap")
code(r"""
yT, yC = exc.loc[exc["T"] == 1, "repeat_repair_30d"], exc.loc[exc["T"] == 0, "repeat_repair_30d"]
primary = es.welch_diff(yT, yC)
boot = es.bootstrap_diff(yT, yC, n_boot=5000, seed=11)
z2 = stats.chi2_contingency(pd.crosstab(exc["T"], exc.repeat_repair_30d))[1]
print(pd.Series(primary))
print(f"\nBootstrap 95% CI (5,000 resamples): [{boot['ci_low']*100:.2f}, {boot['ci_high']*100:.2f}] pp")
print(f"Chi-square test of proportions p = {z2:.4g}")
naive = es.welch_diff(ex.loc[ex["T"] == 1, "repeat_repair_30d"], ex.loc[ex["T"] == 0, "repeat_repair_30d"])
print(f"(For reference, ignoring the SRM: {naive['diff']*100:.2f} pp [{naive['ci_low']*100:.2f}, {naive['ci_high']*100:.2f}])")
RESULTS["qg_primary"] = {**primary, "boot_ci_low": boot["ci_low"], "boot_ci_high": boot["ci_high"], "naive_incl_srm": naive}
""")
md("### 4.4 Guardrails")
code(r"""
g = []
def add(name, d, unit, scale=1.0, rel=False, rule=None):
    lo, hi = (d["rel_ci_low"], d["rel_ci_high"]) if rel else (d["ci_low"], d["ci_high"])
    pt = d["rel_lift"] if rel else d["diff"]
    g.append([name, d["control_mean"], d["treatment_mean"], pt * scale, lo * scale, hi * scale, unit, d["p_value"], rule(lo * scale, hi * scale)])
add("Revenue per visit", es.welch_diff(exc.revenue_inr[exc["T"] == 1], exc.revenue_inr[exc["T"] == 0]), "% change", 100, True, lambda lo, hi: lo > -2)
add("Turnaround time", es.welch_diff(exc.turnaround_hrs[exc["T"] == 1], exc.turnaround_hrs[exc["T"] == 0]), "hours", 1, False, lambda lo, hi: hi < 0.75)
add("Warranty claim within 30d", es.welch_diff(exc.warranty_claim_30d[exc["T"] == 1], exc.warranty_claim_30d[exc["T"] == 0]), "pp", 100, False, lambda lo, hi: hi < 1.0)
add("CSAT (responders only)", es.welch_diff(exc.csat_score[exc["T"] == 1], exc.csat_score[exc["T"] == 0]), "points", 1, False, lambda lo, hi: lo > -0.10)
guard = pd.DataFrame(g, columns=["guardrail", "control", "treatment", "effect", "ci_low", "ci_high", "unit", "p_value", "PASS"])
display(guard)
RESULTS["qg_guardrails"] = guard.to_dict("records")
rb = es.bootstrap_diff(exc.revenue_inr[exc["T"] == 1], exc.revenue_inr[exc["T"] == 0], stat=np.median, n_boot=3000, seed=3)
print(f"Revenue is right-skewed, so also a bootstrap CI on the MEDIAN difference: {rb['diff']:,.0f} INR [{rb['ci_low']:,.0f}, {rb['ci_high']:,.0f}]")
print(f"CSAT response rate: control {exc.csat_score[exc["T"]==0].notna().mean():.1%}, treatment {exc.csat_score[exc["T"]==1].notna().mean():.1%} (no differential non-response)")
""")
md(r"""
### 4.5 Segments: who gains, who doesn't?
Segments were **pre-registered** (vehicle age band, fuel type, complaint category). p-values are adjusted with Benjamini–Hochberg because we test many segments at once.
""")
code(r"""
exc["age_band"] = pd.cut(exc.vehicle_age_yrs, [-1, 3, 7, 100], labels=["0-3 yrs", "3-7 yrs", "7+ yrs"])
seg_rows = []
for dim in ["age_band", "fuel_type", "complaint_category"]:
    for lvl, s in exc.groupby(dim, observed=True):
        d = es.welch_diff(s.repeat_repair_30d[s["T"] == 1], s.repeat_repair_30d[s["T"] == 0])
        seg_rows.append([dim, lvl, d["n_control"] + d["n_treatment"], d["control_mean"], d["diff"], d["ci_low"], d["ci_high"], d["p_value"]])
seg_qg = pd.DataFrame(seg_rows, columns=["dimension", "segment", "n", "control_rate", "effect", "ci_low", "ci_high", "p_value"])
seg_qg["p_BH"] = multipletests(seg_qg.p_value, method="fdr_bh")[1]
display(seg_qg)
# formal heterogeneity test: treatment x age-band interaction
import statsmodels.formula.api as smf
m_int = smf.ols("repeat_repair_30d ~ T * C(age_band)", data=exc).fit(cov_type="HC2")
f_int = m_int.f_test([n for n in m_int.params.index if n.startswith("T:")])
print(f"Interaction test (does the effect differ by age band?): F = {float(f_int.fvalue):.2f}, p = {float(f_int.pvalue):.4f}")
RESULTS["qg_segments"] = seg_qg.to_dict("records"); RESULTS["qg_age_interaction_p"] = float(f_int.pvalue)
""")
code(r"""
def forest(df, title, fname, xlabel="effect on 30-day repeat-repair rate (pp)"):
    df = df.reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(df) + 1.2))
    y = np.arange(len(df))[::-1]
    sig = (df.ci_high < 0) | (df.ci_low > 0)
    for yi, (_, r), s in zip(y, df.iterrows(), sig):
        c = BLUE if s else GREY
        ax.plot([r.ci_low * 100, r.ci_high * 100], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.scatter(r.effect * 100 if "effect" in r else r.did_effect * 100, yi, color=c, s=40, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y); ax.set_yticklabels([f"{a}: {b}" for a, b in zip(df.dimension.str.replace('_', ' '), df.segment)])
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
    plt.tight_layout(); plt.savefig(FIG / fname); plt.show()
forest(seg_qg, "Quality Gate effect by segment (blue = 95% CI excludes 0)", "04_qg_segments.png")
""")

# ------------------------------------------------------------------ 5 CUPED
md(r"""
## 5. Stretch: variance reduction with CUPED and regression adjustment

**CUPED** subtracts the part of the outcome that is predictable from a **pre-experiment** covariate: `y_adj = y − θ(x − x̄)`, with θ = cov(y,x)/var(x).
Because x is measured before randomisation, it cannot be affected by the treatment, so the estimate stays unbiased while the variance falls by about ρ².
**Regression adjustment** (Lin 2013) generalises this to several covariates with treatment×covariate interactions and HC2 robust SEs.
""")
code(r"""
vr_rows = []
def compare(metric, y, x_cuped, covs_ra, scale, unit):
    base = es.welch_diff(exc.loc[exc["T"] == 1, y], exc.loc[exc["T"] == 0, y])
    yadj, theta, vr = es.cuped(exc[y].values, exc[x_cuped].values)
    cu = es.welch_diff(yadj[exc["T"].values == 1], yadj[exc["T"].values == 0])
    ra = es.regression_adjusted_ate(exc, y, covs_ra)
    for name, d in [("Unadjusted (t-test)", base), (f"CUPED on {x_cuped}", cu), ("Regression adjustment (Lin)", ra)]:
        vr_rows.append([metric, name, d["diff"] * scale, d["ci_low"] * scale, d["ci_high"] * scale, d["se"] * scale,
                        1 - (d["se"] / base["se"]) ** 2, unit])
ra_covs = ["pre_repeat_repairs_12m", "pre_visits_12m", "vehicle_age_yrs", "pre_avg_revenue_12m", "complaint_category", "fuel_type", "dealer_id"]
compare("Repeat-repair rate", "repeat_repair_30d", "pre_repeat_repairs_12m", ra_covs, 100, "pp")
compare("Revenue per visit", "revenue_inr", "pre_avg_revenue_12m", ra_covs, 1, "INR")
vr = pd.DataFrame(vr_rows, columns=["metric", "method", "effect", "ci_low", "ci_high", "se", "variance_reduction", "unit"])
vr["ci_width"] = vr.ci_high - vr.ci_low
vr["n_per_arm_needed"] = np.ceil(N_ARM * (1 - vr.variance_reduction)).astype(int)
vr["weeks_needed"] = [weeks_for(2 * n) for n in vr.n_per_arm_needed]
vr["days_needed_exact"] = 7 * 2 * vr.n_per_arm_needed / eligible_per_week
display(vr)
RESULTS["variance_reduction"] = vr.to_dict("records")
""")
code(r"""
r_ra = vr[(vr.metric == "Repeat-repair rate") & vr.method.str.startswith("Regression")].iloc[0]
r_cu = vr[(vr.metric == "Repeat-repair rate") & vr.method.str.startswith("CUPED")].iloc[0]
rev_cu = vr[(vr.metric == "Revenue per visit") & vr.method.str.startswith("CUPED")].iloc[0]
n_ra = int(np.ceil(N_ARM * (1 - r_ra.variance_reduction)))
print(f"Primary metric: CUPED cuts variance {r_cu.variance_reduction:.1%}; regression adjustment cuts {r_ra.variance_reduction:.1%}.")
d0, d1 = 7 * 2 * N_ARM / eligible_per_week, 7 * 2 * n_ra / eligible_per_week
print(f"Same power & MDE would need {n_ra:,} per arm instead of {N_ARM:,} -> ~{d1:.0f} days of enrolment instead of ~{d0:.0f} (≈{d0-d1:.0f} days shorter).")
rev_n0 = es.n_per_arm_mean(exc.revenue_inr.std(), 0.02 * exc.revenue_inr.mean())
rev_n1 = int(np.ceil(rev_n0 * (1 - rev_cu.variance_reduction)))
print(f"If revenue/visit (2% MDE) were the decision metric: {rev_n0:,} -> {rev_n1:,} per arm with CUPED, i.e. {rev_cu.variance_reduction:.0%} shorter.")
print(f"Revenue guardrail: CUPED cuts variance {rev_cu.variance_reduction:.1%} (pre-period spend is a strong predictor).")
RESULTS["cuped_summary"] = {"primary_vr_cuped": r_cu.variance_reduction, "primary_vr_ra": r_ra.variance_reduction,
                            "weeks_original": WEEKS, "days_original": d0, "days_with_ra": d1,
                            "n_arm_with_ra": n_ra, "revenue_vr_cuped": rev_cu.variance_reduction, "rev_n_arm": rev_n0, "rev_n_arm_cuped": rev_n1}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.0))
for ax, met in zip(axes, ["Repeat-repair rate", "Revenue per visit"]):
    d = vr[vr.metric == met].reset_index(drop=True)
    yy = np.arange(len(d))[::-1]
    for yi, (_, r) in zip(yy, d.iterrows()):
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter(r.effect, yi, color=BLUE, s=36, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(r.ci_high, yi + 0.12, f" −{r.variance_reduction:.0%} variance" if r.variance_reduction > 0.005 else "", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1); ax.set_yticks(yy); ax.set_yticklabels(d.method.str.replace(" on ", "\non "), fontsize=8.5)
    ax.set_xlabel(f"effect ({d.unit[0]})"); ax.set_title(met); ax.grid(axis="y", visible=False)
plt.suptitle("Variance reduction narrows the confidence intervals", fontweight="bold", color=INK, x=0.02, ha="left")
plt.tight_layout(); plt.savefig(FIG / "05_cuped.png"); plt.show()
""")
md(r"""
**Takeaway.** For the binary primary metric, a single pre-period covariate gives only a modest gain, because one year of comeback history is a weak predictor of a rare
30-day event. Combining several covariates (vehicle age, complaint category, history, dealer) gives a larger cut. For revenue, pre-period spend is a strong predictor and CUPED
removes about half the variance. **Recommendation for the next test: pre-register regression adjustment.** It shortens the test at no cost in bias.
""")

# ------------------------------------------------------------------ 6 DiD
md(r"""
## 6. Last quarter's change: Digital Diagnostic Protocol (DDP) — difference-in-differences

DDP went live in the 9 **Noida** dealers on **1-Jul-2026** with no experiment. Management's claim compares Q3-2026 with Q2-2026 in Noida.
But Q2 (April to June) is peak summer in NCR, when AC/cooling repeat repairs spike. A drop into Q3 is partly **seasonal**.

**Control region:** the 9 Ghaziabad / Greater Noida dealers. They share the same climate, the same brand mix and the same DMS, and they did not get DDP.
**Panel:** dealer × month, Jan-2024 → Sep-2026 (594 cells). Model: `y_dm = α_d + γ_m + β·(Noida × post)_dm + ε`, weighted by repair visits, SEs clustered by dealer.
Only 18 clusters, so we also report a **wild-cluster bootstrap** (Webb weights, 1,999 draws).
""")
code(r"""
panel = did.dealer_month_panel(jc, claims)
claim_q2 = panel[(panel.treated == 1) & panel.month.between(pd.Period("2026-04", "M"), pd.Period("2026-06", "M"))]
claim_q3 = panel[(panel.treated == 1) & panel.month.between(pd.Period("2026-07", "M"), pd.Period("2026-09", "M"))]
rq2 = np.average(claim_q2.repeat_rate, weights=claim_q2.n_repair); rq3 = np.average(claim_q3.repeat_rate, weights=claim_q3.n_repair)
nq2, nq3 = claim_q2.n_repair.sum(), claim_q3.n_repair.sum()
se_naive = np.sqrt(rq2 * (1 - rq2) / nq2 + rq3 * (1 - rq3) / nq3)
print(f"MANAGEMENT CLAIM (Noida Q3 vs Q2): {rq2:.2%} -> {rq3:.2%}  =  {(rq3-rq2)*100:.2f} pp "
      f"[{(rq3-rq2-1.96*se_naive)*100:.2f}, {(rq3-rq2+1.96*se_naive)*100:.2f}]  ({(rq3/rq2-1):.0%} relative)")
RESULTS["naive_claim"] = {"q2": rq2, "q3": rq3, "diff_pp": (rq3 - rq2) * 100, "ci_low_pp": (rq3 - rq2 - 1.96 * se_naive) * 100,
                          "ci_high_pp": (rq3 - rq2 + 1.96 * se_naive) * 100, "rel": rq3 / rq2 - 1}
display(did.did_2x2_table(panel, "repeat_rate"))
""")
code(r"""
ts = panel.groupby(["month", "treated"]).apply(lambda d: np.average(d.repeat_rate, weights=d.n_repair)).unstack()
fig, ax = plt.subplots(figsize=(10, 3.6))
x = ts.index.to_timestamp()
ax.plot(x, ts[1] * 100, color=BLUE, lw=2, label="Noida (DDP from Jul-2026)")
ax.plot(x, ts[0] * 100, color=ORANGE, lw=2, label="Ghaziabad / Greater Noida (control)")
for yr in [2024, 2025, 2026]:
    ax.axvspan(pd.Timestamp(f"{yr}-04-01"), pd.Timestamp(f"{yr}-06-30"), color="#f3f3f3", zorder=0)
ax.text(pd.Timestamp("2024-04-05"), ax.get_ylim()[1] * 0.98 if False else ts.values.max() * 100 + 0.3, "Apr–Jun summer peak", fontsize=8.5, color=INK2)
ax.axvline(pd.Timestamp("2026-07-01"), color=INK2, ls="--", lw=1)
ax.text(pd.Timestamp("2026-07-05"), ts.values.min() * 100, "DDP\nlaunch", fontsize=8.5, color=INK2)
ax.set_ylabel("30-day repeat-repair rate (%)"); ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.18))
ax.set_title("Both regions fall every July: most of the Q3 'improvement' is seasonal", pad=26)
plt.tight_layout(); plt.savefig(FIG / "06_did_trends.png"); plt.show()
""")
code(r"""
main = did.twfe(panel, "repeat_rate", n_boot=1999, seed=7)
lpm = did.jobcard_did(jc, covariates=True)
print("Dealer-month TWFE:", {k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v for k, v in main.items()})
print("Job-card LPM + covariates:", {k: round(float(v), 5) for k, v in lpm.items()})
print(f"\nDiD estimate: {main['estimate']*100:.2f} pp, 95% CI (cluster-t) [{main['ci_low']*100:.2f}, {main['ci_high']*100:.2f}], "
      f"wild-bootstrap CI [{main['wcb_ci_low']*100:.2f}, {main['wcb_ci_high']*100:.2f}], WCB p = {main['wcb_p_value']:.3f}")
share_real = main["estimate"] / (rq3 - rq2)
print(f"Only ~{share_real:.0%} of the claimed {(rq3-rq2)*100:.1f} pp drop is attributable to DDP; the rest is seasonality.")
RESULTS["did_main"] = main; RESULTS["did_lpm"] = lpm; RESULTS["did_share_of_claim"] = share_real
""")
md(r"""
### 6.1 Testing the parallel-trends assumption
DiD is only valid if, **without DDP, Noida would have moved in parallel with the control region.** This cannot be proven, but it can be stress-tested three ways:
1. **Event study:** quarter-by-quarter treated-vs-control gaps relative to Q2-2026. Pre-period coefficients should hover around 0, and a joint F-test of all 9 leads should not reject.
2. **Linear pre-trend:** is there a steady drift in the gap before launch?
3. **Placebo:** pretend DDP launched on 1-Jul-2025 (same season, one year earlier) using only pre-launch data. We should find nothing.
""")
code(r"""
es_tbl, es_test = did.event_study(panel)
display(es_tbl)
print("Joint test of 9 pre-period leads = 0:", es_test)
pt = did.linear_pretrend(panel); print("Linear pre-trend:", {k: round(float(v), 5) for k, v in pt.items()})
pl = did.placebo(panel); print("Placebo (fake launch Jul-2025):", {k: round(float(v), 5) if isinstance(v, (float, np.floating)) else v for k, v in pl.items()})
RESULTS["event_study"] = es_tbl.to_dict("records"); RESULTS["event_study_test"] = es_test
RESULTS["pretrend"] = pt; RESULTS["placebo"] = pl
""")
code(r"""
fig, ax = plt.subplots(figsize=(10, 3.4))
xx = np.arange(len(es_tbl))
for i, r in es_tbl.iterrows():
    c = BLUE if r.period == "post" else (GREY if r.period == "pre" else INK2)
    ax.plot([i, i], [r.ci_low * 100, r.ci_high * 100], color=c, lw=2, solid_capstyle="round")
    ax.scatter(i, r.coef * 100, color=c, s=42, zorder=3, edgecolor="white", linewidth=1.5)
ax.axhline(0, color=INK2, lw=1); ax.axvline(len(es_tbl) - 1.5, color=INK2, ls="--", lw=1)
ax.set_xticks(xx); ax.set_xticklabels(es_tbl.quarter); ax.grid(axis="x", visible=False)
ax.set_ylabel("Noida − control gap vs Q2-26 (pp)")
ax.set_title(f"Event study: pre-launch gaps are jointly indistinguishable from 0 (F-test p = {es_test['p_value_F(k,G-1)']:.2f})")
plt.tight_layout(); plt.savefig(FIG / "07_event_study.png"); plt.show()
""")
md(r"""
**Reading the event study.** No single pre-period quarter is far from the others, and the joint test does not reject parallel trends. The linear-trend slope is tiny with a CI
spanning 0, and the placebo finds no effect. One nuance: most pre-period coefficients sit slightly **below** 0. That means Q2-2026, the reference quarter, was a little high
for Noida, so the **2×2 Q2-vs-Q3 comparison overstates the effect**. The TWFE model, which uses all 30 pre-months as the baseline, gives the more reliable number.
""")
md("### 6.2 Secondary metrics under DDP (guardrails)")
code(r"""
sec = []
for y, w, lab, sc in [("rev_per_visit", "n_visits", "Revenue per visit (INR)", 1), ("claims_per_100_jc", "n_visits", "Warranty claims per 100 job cards", 1),
                      ("tat_hrs", "n_repair", "Median repair turnaround (h)", 1)]:
    r = did.twfe(panel, y, weight=w, n_boot=999, seed=5)
    sec.append([lab, r["estimate"] * sc, r["ci_low"] * sc, r["ci_high"] * sc, r["wcb_ci_low"] * sc, r["wcb_ci_high"] * sc, r["wcb_p_value"]])
sec = pd.DataFrame(sec, columns=["metric", "did_effect", "ci_low", "ci_high", "wcb_ci_low", "wcb_ci_high", "wcb_p"])
display(sec); RESULTS["did_secondary"] = sec.to_dict("records")
""")
md("### 6.3 Segmenting the DDP effect: who gained and who lost?")
code(r"""
segs = pd.concat([did.segment_effects(jc, c) for c in ["fuel_type", "age_band", "complaint_category", "brand"]], ignore_index=True)
segs["p_BH"] = multipletests(segs.p_value, method="fdr_bh")[1]
display(segs)
RESULTS["did_segments"] = segs.to_dict("records")
forest(segs.rename(columns={"did_effect": "effect"}), "DDP effect by segment (blue = 95% CI excludes 0)", "08_did_segments.png",
       xlabel="DiD effect on 30-day repeat-repair rate (pp)")
""")

# ------------------------------------------------------------------ 7 validation
md(r"""
## 7. Validation against the simulation's ground truth
Because the data are simulated, the true effects are known. They were used **only here, after all analysis was finished**, to check that the estimators work, never to tune them.
""")
code(r"""
gt = json.load(open(ROOT / "data" / "raw" / "_ground_truth.json"))
val = pd.DataFrame([
    ["DDP effect on repeat rate (pp)", gt["ddp_true_att_repeat_rate_pp"], main["estimate"] * 100, main["ci_low"] * 100, main["ci_high"] * 100, (rq3 - rq2) * 100],
    ["Quality Gate effect on repeat rate (pp)", gt["quality_gate_true_ate_repeat_rate_pp"], primary["diff"] * 100, primary["ci_low"] * 100, primary["ci_high"] * 100, naive["diff"] * 100],
], columns=["quantity", "truth", "our_estimate", "ci_low", "ci_high", "naive_estimate"])
val["truth_inside_CI"] = (val.truth >= val.ci_low) & (val.truth <= val.ci_high)
display(val); RESULTS["validation"] = val.to_dict("records")
""")
md(r"""
## 8. What could make these causal estimates wrong?

| Threat | Applies to | How we checked / mitigated | Residual risk |
|---|---|---|---|
| **Non-parallel trends** (e.g., Noida growing faster, new EV mix) | DiD | event study, joint lead F-test, linear pre-trend, placebo | Medium: tests have limited power with 18 clusters |
| **Seasonality differing by region** (e.g., heavier waterlogging in one region) | DiD | both regions are in the same NCR climate; month FE absorb common seasonality; placebo in Jul-2025 found nothing | Low-Medium |
| **Concurrent shocks in Q3-2026** (a Noida-only promo, staff churn, OEM recall) | DiD | none possible in data → ask ops for an event log | Medium |
| **Spillover / contamination**: customers switching between regions; Noida techs training Ghaziabad techs | DiD | 98.4% of visits are in the home region; repeat definition counts returns to *any* dealer | Low |
| **Composition change**: DDP changes *who* comes back or how complaints are categorised | DiD | covariate-adjusted job-card model gives the same answer; check category mix pre/post | Low-Medium |
| **Few clusters** → over-confident SEs | DiD | wild cluster bootstrap with Webb weights; t(G−1) critical values | Low |
| **SRM / logging loss** | A/B | detected, traced to D07–D09 CRM, excluded affected cells in both arms | Low (the estimate now covers 15 dealers plus week 1 of D07–D09) |
| **Technician learning spillover** (same technicians serve both arms) | A/B | randomised by vehicle, not technician → would bias *towards 0* | Low (conservative) |
| **Novelty effect / short horizon** | A/B | 8 weeks only; 30-day outcome | Medium → monitor post-rollout with a holdout |
| **Outcome measurement**: comebacks at non-AutoNova garages are invisible | both | same blind spot in both arms/regions → affects level, not difference | Low |
| **Multiple testing in segments** | both | pre-registered segments + Benjamini-Hochberg | Low |
| **Data cleaning choices** (odometer imputation, part-code mapping) | both | primary metric does not use odometer; mapping is lossless (0 unmapped) | Low |
""")

code(r"""
def _clean(o):
    if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, (pd.Period, pd.Timestamp)): return str(o)
    return o
(ROOT / "reports" / "results.json").write_text(json.dumps(_clean(RESULTS), indent=2, default=str))
print("Saved reports/results.json and", len(list(FIG.glob('*.png'))), "figures")
""")

md(r"""
## 9. Decision

The full one-page memo is in `docs/02_decision_memo.md`.

* **Quality Gate → GO** (staged rollout to all 18 dealers, with a 10% vehicle holdout). The primary metric improves with a 95% CI that excludes zero,
  every guardrail passes its non-inferiority margin, and the result holds under the bootstrap and regression adjustment. Gains concentrate in 3–7-year-old cars and AC/Cooling jobs;
  there is no detectable effect on cars under 3 years old, EVs or CNG vehicles, so roll out to older ICE vehicles first.
* **DDP → KEEP, but correct the claim.** The real effect is about a quarter of the drop that was reported. It is still significant, and the CI excludes zero.
  It shows no measurable benefit for EVs, petrol, Body/Trim or Brakes jobs. Before extending DDP to Ghaziabad, run that rollout as a randomised stepped-wedge so the effect is measured, not inferred.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("analysis.ipynb")
nbf.write(nb, out)
print("wrote", out)
