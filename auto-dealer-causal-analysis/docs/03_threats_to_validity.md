# What Could Make the Causal Estimates Wrong?

This document prepares for the question *"Why should I believe your number?"*

## A. Difference-in-differences (DDP, Noida vs Ghaziabad / Greater Noida)

| # | Threat | Direction of bias | Evidence / mitigation | Residual risk |
|---|---|---|---|---|
| 1 | **Non-parallel trends.** Noida may have been improving faster anyway, for example because its car park is newer. | Effect looks bigger than it is | Event-study leads are jointly zero (F(9,17) = 1.28, p = 0.32). The linear pre-trend is 0.03 pp/month [−0.02, +0.07]. A placebo launch in Jul-25 gives +0.35 pp [−0.32, +1.02]. | Medium. Tests with 18 clusters have low power. |
| 2 | **Concurrent shocks in Noida during Q3-26** (a promotion, new service advisors, an OEM recall, road works) | Either way | Cannot be ruled out from the data. We have asked operations for the event log. | Medium |
| 3 | **Seasonality that differs by region** (for example, waterlogging in one area during the monsoon) | Either way | Both regions are in the same NCR climate, and month fixed effects absorb shared seasonality. Past July drops look alike in both regions. | Low-Medium |
| 4 | **Spillovers.** Customers switch region, or Noida technicians share the protocol with Ghaziabad. | Toward zero (conservative) | 98.4% of visits are in the vehicle's home region, and a comeback counts at *any* dealer. | Low |
| 5 | **Composition and measurement change.** DDP may change how complaints are categorised, which changes what counts as "same complaint". | Effect looks bigger than it is | The covariate-adjusted job-card model gives the same estimate (−1.55 pp). Next check: complaint-category mix before and after. | Low-Medium |
| 6 | **Too few clusters**, so analytic SEs are too small | CIs too narrow | We use t(G−1) critical values and a wild cluster bootstrap with Webb weights, and the CIs barely change. | Low |
| 7 | **Choice of reference period** | The 2×2 overstates the effect | Q2-26 was slightly high for Noida. The headline uses TWFE with all 30 pre-months, giving −1.59 pp rather than the 2×2's −2.50 pp. | Low |
| 8 | **Anticipation.** Noida dealers changed behaviour before July (training in June). | Underestimate | The 2026Q2 lead is the reference quarter; no dip appears in Q1-26. | Low |
| 9 | **Right-censoring of the 30-day outcome** | None | Visits after 1-Oct-2026 are excluded because their window is not complete. | None |

## B. Randomised pilot (Quality Gate)

| # | Threat | Evidence / mitigation | Residual risk |
|---|---|---|---|
| 1 | **Sample ratio mismatch.** Logging loss linked to treatment. | Detected (p = 3×10⁻⁹) and traced to the CRM at D07–D09 from week 2. Affected cells are dropped in **both** arms, after which SRM p = 0.49 and balance holds. | Low. The estimate now covers 15 dealers in full and week 1 of D07–D09. |
| 2 | **Spillover through technicians** (the same technicians serve both arms) | Would bias the estimate toward 0, so the real effect is at least as large. | Low |
| 3 | **Novelty or Hawthorne effect** | The test lasted 8 weeks. Keep a 10% holdout after rollout. | Medium |
| 4 | **Differential CSAT non-response** | Response rates are 58.7% vs 56.9%, which is similar. | Low |
| 5 | **Segment fishing** | Segments were pre-registered and p-values adjusted with Benjamini–Hochberg; we also ran an interaction F-test. | Low |
| 6 | **External validity** (pilot in Jan–Mar vs summer) | Summer has more AC jobs, where the effect is largest, so the annual effect is probably larger. | Low-Medium |

## C. Data-cleaning choices that could matter
* **Part-code mapping.** The mapping is lossless (0 unmapped codes after the regex fallback), and the primary metric uses complaint *category*, not part code.
* **Odometer imputation.** 5,750 readings were flagged. They do not enter the primary metric; they enter only the age/mileage covariates, and age comes from the sale date.
* **Failure-code imputation.** Missingness rises from 5.4% to 14.8% after the supplier switch. Imputed codes are flagged and never used as an outcome. The claim *rate* does not need failure codes.
* **De-duplication.** 1,936 duplicate job cards were removed. Without this, a duplicate row would look like a same-day comeback and inflate the repeat rate.

## D. Validation (possible only because the data are simulated)
The true effects were set in the data generator and checked **only after** the analysis was finished:

| Quantity | Truth | Estimate [95% CI] | Naive estimate |
|---|---|---|---|
| DDP effect (pp) | −1.52 | −1.59 [−2.61, −0.57] ✔ | −6.72 (pre/post) |
| Quality Gate effect (pp) | −1.57 | −2.49 [−3.88, −1.09] ✔ | −2.33 (ignoring SRM) |
