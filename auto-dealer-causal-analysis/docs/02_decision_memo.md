# Decision Memo: Quality Gate rollout and the DDP impact claim

**To:** COO, AutoNova Service Network · **From:** Analytics · **Date:** 8-Dec-2026 · **Full analysis:** `notebooks/analysis.ipynb`

## Recommendations
| Initiative | Decision | One-line reason |
|---|---|---|
| **Quality Gate** (second-check + road test) | **GO**: staged rollout to all 18 dealers, with a 10% vehicle holdout | Cuts 30-day comebacks by **2.5 pp (95% CI 1.1–3.9 pp)**, and all four guardrails pass |
| **Digital Diagnostic Protocol** (live in Noida since Jul-26) | **KEEP, but restate the impact.** Do not extend to Ghaziabad until it can be tested as a randomised rollout | The real effect is **−1.6 pp, not the −6.7 pp claimed**. About three-quarters of the "improvement" was seasonal. |

## 1. Quality Gate: randomised pilot (9,896 vehicles, Jan–Mar 2026)
* **Data integrity:** we found a sample ratio mismatch (47.2% treatment, p < 10⁻⁸). We traced it to a CRM sync fault at dealers D07–D09 that dropped treatment records. We excluded the affected cells in both arms, after which the split is 49.7% treatment (p = 0.49) and covariates are balanced (max |SMD| = 0.045).
* **Primary metric:** the repeat-repair rate fell from **15.9% to 13.4%**: **−2.49 pp [−3.88, −1.09]**, p = 0.0005, a relative change of −15.6% [−23.7%, −7.6%]. The bootstrap CI is [−3.92, −1.05].
* **Guardrails (all pass):** revenue/visit +1.0% [−1.4%, +3.4%]; turnaround **+0.44 h [0.30, 0.59]**, inside the 0.75 h margin; 30-day warranty claims −0.35 pp [−1.09, +0.39]; CSAT +0.07 [+0.03, +0.12].
* **Who gains:** the effect is concentrated in **3–7-year-old vehicles (−4.6 pp [−6.9, −2.4])** and **AC/Cooling jobs (−5.7 pp [−9.2, −2.2])**. We found no detectable effect on cars under 3 years old, EVs or CNG vehicles, so roll out to older ICE vehicles first.
* **Variance reduction:** regression adjustment would have cut the variance by only 3.6% for this binary metric (≈2 days shorter). CUPED cuts the variance of the revenue metric by **51%**, which would halve a revenue-led test. Future tests will pre-register both.

## 2. DDP: no experiment, so difference-in-differences against Ghaziabad / Greater Noida
* **The claim compared summer with monsoon.** Noida's repeat rate did fall from 21.8% to 15.1% (−6.7 pp) between Q2 and Q3, but the control region, which never got DDP, also fell by 4.2 pp. Repeat repairs peak every April–June.
* **Causal estimate:** **−1.59 pp [−2.61, −0.57]** (wild-cluster bootstrap [−2.59, −0.54], p = 0.005). That is about a −9.5% relative change, and about **24% of the claimed drop**. A job-card-level model with covariates gives the same answer: −1.55 pp [−2.56, −0.55].
* **Assumption checks pass:** pre-launch event-study leads are jointly zero (F = 1.28, p = 0.32); the linear pre-trend slope is 0.03 pp/month [−0.02, +0.07]; a placebo launch in Jul-25 gives +0.35 pp [−0.32, +1.02].
* **Costs and who gains:** turnaround rose by **+0.56 h [0.43, 0.68]**; revenue and warranty claims did not change measurably. The gains come from diesel vehicles, 3–7-year-old cars, and AC and electrical jobs. There is no measurable benefit for EVs, petrol cars or brake and body jobs.

## 3. What could make these estimates wrong
1. **A concurrent Noida-only event in Q3-26**, such as a promotion, staff churn or an OEM recall, would be mistaken for the DDP effect. *Action: operations to confirm the Q3 event log.*
2. **Parallel trends cannot be proven.** With 18 clusters, the pre-trend tests have limited power. The Q2-26 reference quarter was slightly high for Noida, which is why the simple 2×2 comparison (−2.5 pp) overstates the effect.
3. **Comebacks to outside garages are invisible.** This affects both arms and both regions equally, so it lowers the level but should not change the difference.
4. **The pilot ran for only 8 weeks**, so a novelty effect is possible. The 10% holdout will track whether the effect persists.

## Next steps
1. Roll out the Quality Gate in three waves (oldest-vehicle-mix dealers first). Keep a 10% VIN holdout and review the effect monthly.
2. Correct the DDP figure in the board pack: −1.6 pp, not −6.7 pp.
3. Add an EV and brakes module to DDP, then extend it to Ghaziabad as a stepped-wedge randomised rollout.
4. Fix the CRM sync at D07–D09 and add automated daily SRM alerts.
