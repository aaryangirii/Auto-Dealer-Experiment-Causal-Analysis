# Experiment Design Document: "Quality Gate" A/B Test

**Organisation:** AutoNova Service Network (fictional), 18 dealerships in Noida, Ghaziabad and Greater Noida
**Initiative under test:** Quality Gate: before a repaired vehicle is handed back, a second technician re-checks the job against a digital checklist and road-tests it.
**Status:** Pre-registered before launch. Pilot ran 12-Jan-2026 → 8-Mar-2026, and outcomes were observed until 7-Apr-2026.
**Analysis:** `notebooks/analysis.ipynb`, sections 3–5

---

## 1. Problem and hypothesis

About 1 in 6 repair jobs comes back within 30 days with the same complaint (16.9% in 2025, control region). Each comeback costs free labour, a bay slot and customer goodwill. The Quality Gate aims to catch incomplete fixes before delivery.

| | Statement |
|---|---|
| **H0** | The Quality Gate does not change the 30-day repeat-repair rate (p_T = p_C). |
| **H1** | The Quality Gate changes the 30-day repeat-repair rate (p_T ≠ p_C). Two-sided test; we expect a reduction. |
| **Mechanism** | A second pair of eyes plus a road test catches misdiagnosis and incomplete fixes, mainly on complex electrical and AC jobs and on older vehicles. |

## 2. Metrics

### Primary metric: 30-day repeat-repair rate
*Definition:* the share of repair job cards (Running Repair or Warranty Repair) where the **same vehicle** returns for the **same complaint category** within **30 days** to **any** AutoNova dealer.
*Unit of analysis:* the vehicle's first eligible repair visit during the test window.

**Why this metric, and not the other two candidates?**

| Candidate | Baseline (2025) | n / arm for a 10% relative change | Verdict |
|---|---|---|---|
| **Repeat-repair rate (30d)** | 16.9% | 7,384 | **Primary.** It measures the thing the initiative changes, it is sensitive, and it is hard to game. |
| Service revenue per visit | ₹8,630 (SD ₹8,801) | 1,634 | Guardrail. It is noisy, it can rise for the wrong reasons (upselling), and it is not the goal. |
| Warranty claim rate | 8.7% per job card | 15,719 | Guardrail. It needs twice the sample, it is driven by OEM policy and vehicle age, and it lags by months. |

### Guardrail metrics (non-inferiority; judged on the 95% CI bound)
| Guardrail | Fail condition |
|---|---|
| Revenue per visit | lower CI bound < −2% |
| Turnaround time (hours) | upper CI bound > +0.75 h |
| Warranty claim within 30 days | upper CI bound > +1.0 pp |
| CSAT (1–5, survey responders) | lower CI bound < −0.10 |
| Sample ratio (50/50) | χ² p < 0.001 → stop and investigate |

### Pre-registered segments
Vehicle age band (0–3, 3–7, 7+ yrs), fuel type, and complaint category. Segment p-values are adjusted with Benjamini–Hochberg.

## 3. Design

| Item | Choice | Reason |
|---|---|---|
| Randomisation unit | **Vehicle** (hash of VIN mod 2) | A returning car always gets the same arm, so the outcome is never contaminated. |
| Why not randomise by dealer? | Only 18 clusters, so dealer-to-dealer variation would inflate the variance (design effect) | It would need far longer and still be fragile, because inference with 9 dealers per arm is weak. |
| Allocation | 50 / 50, stratified implicitly by dealer and week | Maximum power. |
| Eligibility | First repair visit (Running or Warranty Repair) in the window; periodic service and accident repairs excluded | The initiative targets repair quality. |
| Exposure logging | DMS flag on the job card plus the checklist form ID | Needed to detect logging loss (SRM). |

## 4. Power analysis and duration

Inputs: baseline p = 16.94% (control region, 2025), α = 0.05 two-sided, power = 80%, **MDE = 12.5% relative (−2.12 pp)**.
The MDE is the business break-even point: the Quality Gate adds about 0.4 technician-hours per job, and below roughly a 2 pp reduction in comebacks the saved rework does not pay for that time.

Sample size: n = (z₁₋α/₂ + z₁₋β)² · [p₁(1−p₁) + p₂(1−p₂)] / (p₁ − p₂)² = **4,674 vehicles per arm (9,348 total)**. This was cross-checked with the Cohen's h method in statsmodels.

| Relative MDE | Absolute MDE | n / arm | Weeks to enrol |
|---|---|---|---|
| 10.0% | 1.69 pp | 7,384 | 13 |
| **12.5%** | **2.12 pp** | **4,674** | **8** |
| 15.0% | 2.54 pp | 3,209 | 5 |
| 20.0% | 3.39 pp | 1,763 | 3 |

**Duration:** enrolment capacity was measured as the number of *unique* vehicles with a repair visit in rolling windows (2025 data): about 9,900 in 8 weeks across all 18 dealers.
→ **Enrol for 8 full weeks** (this covers weekday and month-end cycles), then **wait 30 days** for the outcome window to close. Total: about 12 weeks.

**Variance reduction plan:** pre-register regression adjustment (Lin, 2013) on pre-period covariates: prior 12-month repeat repairs, visits, spend, vehicle age, category and dealer. CUPED is reported as a sensitivity check.

## 5. Analysis plan (fixed before unblinding)
1. **SRM check**: χ² goodness-of-fit against 50/50 overall, then by dealer and by week. If p < 0.001, find the cause before reading any outcome.
2. **Balance check**: standardised mean differences on pre-treatment covariates. Every |SMD| must be below 0.1.
3. **Primary estimate**: difference in proportions with a Welch t-test CI, a 5,000-resample percentile bootstrap CI and a χ² test, plus the relative lift with a delta-method CI.
4. **Guardrails**: Welch CIs judged against the non-inferiority margins above, plus a bootstrap CI on the median for revenue, which is skewed.
5. **Segments**: within-segment CIs, Benjamini–Hochberg adjustment and a treatment × age-band interaction F-test.
6. **Variance reduction**: CUPED and regression adjustment, with the variance reduction and the shorter duration it implies.

## 6. Decision rule (pre-registered)
| Outcome | Decision |
|---|---|
| Primary CI entirely below 0 **and** all guardrails pass | **GO**: staged rollout with a 10% holdout |
| Primary CI includes 0 but the point estimate is ≤ −MDE/2, and guardrails pass | **EXTEND** to the next planned sample size |
| Primary CI entirely above 0, or any guardrail fails | **NO-GO**: redesign the initiative |
| SRM that cannot be explained | **Invalid**: fix the logging and rerun |

## 7. Risks to the experiment
* **Logging loss tied to the treatment** (the extra checklist form can fail to sync) → SRM check, monitored daily.
* **Technician learning spillover**: the same technicians serve both arms, so they may carry the habit over. This biases the estimate *toward zero*, so it is conservative.
* **Novelty effect**: technicians are more careful at first. Mitigation: keep a 10% holdout after rollout and track the effect over time.
* **Comebacks at outside garages are invisible.** This affects both arms equally, so it lowers the level but not the difference.
