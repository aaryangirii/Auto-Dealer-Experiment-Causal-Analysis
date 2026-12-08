// Builds reports/Project_Report.docx from reports/results.json + reports/figures/*.png
// Run: node reports/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, ImageRun, PageBreak, LevelFormat, BorderStyle, Footer, PageNumber,
  TableOfContents,
} = require("docx");

const R = JSON.parse(fs.readFileSync(path.join(__dirname, "results.json"), "utf8"));
const FIG = path.join(__dirname, "figures");
const pp = (x, d = 2) => (x * 100).toFixed(d);
const f = (x, d = 2) => Number(x).toFixed(d);
const ci = (lo, hi, s = 100, d = 2) => `[${(lo * s).toFixed(d)}, ${(hi * s).toFixed(d)}]`;
const inr = (x) => "₹" + Math.round(x).toLocaleString("en-IN");

const FONT = "Calibri";
const ACCENT = "1F4E79";
const CONTENT_W = 9026; // A4 with 1" margins

// ---------- helpers
const P = (text, opts = {}) =>
  new Paragraph({ spacing: { after: 120, line: 276 }, ...opts, children: runs(text) });
function runs(text) {
  // **bold** markup
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), bold: true }) : new TextRun(t));
}
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, spacing: { after: 60, line: 264 }, children: runs(t) });
const N = (t) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, spacing: { after: 60, line: 264 }, children: runs(t) });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

function img(file, widthIn, caption) {
  const buf = fs.readFileSync(path.join(FIG, file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = widthIn * 96, hpx = Math.round(wpx * h / w);
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: wpx, height: hpx },
      altText: { title: caption, description: caption, name: file } })] })];
  if (caption) out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [new TextRun({ text: caption, italics: true, size: 18, color: "555555" })] }));
  return out;
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, isHead, shade) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: ACCENT, type: ShadingType.CLEAR, color: "auto" } : shade ? { fill: shade, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i > 0 && opts.rightAlign ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: runs(String(t)).map((r) => isHead ? new TextRun({ text: String(t).replace(/\*\*/g, ""), bold: true, color: "FFFFFF", size: 19 }) : r) })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ children: r.map((c, i) => cell(c, i, false, ri % 2 ? "F2F6FA" : null)) })),
    ],
  });
}
const gap = () => new Paragraph({ spacing: { after: 120 }, children: [] });

// ---------- numbers
const pw = R.power, qg = R.qg_primary, srm = R.srm, g = R.qg_guardrails, dm = R.did_main, nc = R.naive_claim;
const est = R.event_study_test, pt = R.pretrend, pl = R.placebo, cs = R.cuped_summary, lpm = R.did_lpm;
const dq = R.data_quality;
const seg = (arr, dim, s) => arr.find((r) => r.dimension === dim && r.segment === s);
const qs = R.qg_segments, ds = R.did_segments;
const sec = R.did_secondary;

// ---------- content
const children = [];

// Title page
children.push(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.LEFT,
    children: [new TextRun({ text: "PROJECT REPORT", bold: true, size: 22, color: "7F7F7F", characterSpacing: 40 })] }),
  new Paragraph({ spacing: { after: 240 }, children: [new TextRun({ text: "Auto Dealer Experiment & Causal Analysis", bold: true, size: 56, color: ACCENT })] }),
  new Paragraph({ spacing: { after: 600 }, children: [new TextRun({ text: "Designing an A/B test and measuring the true impact of a business change at an 18-dealership car service chain in Noida, Ghaziabad and Greater Noida", size: 28, color: "404040" })] }),
  new Paragraph({ border: { top: { style: BorderStyle.SINGLE, size: 8, color: ACCENT, space: 8 } }, spacing: { after: 120 }, children: [] }),
  P("**Domain:** Automotive retail & after-sales analytics"),
  P("**Techniques:** A/B test design, power analysis, sample-ratio-mismatch detection, bootstrap, CUPED / regression adjustment, difference-in-differences, event study, wild cluster bootstrap"),
  P("**Tools:** Python (pandas, NumPy, SciPy, statsmodels, matplotlib), Jupyter, Git"),
  P("**Data:** ~610,000 synthetic rows: vehicle sales, service job cards, warranty claims, A/B pilot"),
  P("**Deliverables:** experiment design document, executed analysis notebook, one-page decision memo, this report"),
  P("**Date:** December 2026"),
  pageBreak(),
);

// TOC
children.push(
  new Paragraph({ children: [new TextRun({ text: "Contents", bold: true, size: 32, color: ACCENT, font: FONT })], spacing: { after: 200 } }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  pageBreak(),
);

// 1 Executive summary
children.push(H1("1. Executive Summary"),
  P(`AutoNova Service Network (a fictional multi-brand car sales and service chain) operates 18 dealerships: 9 in Noida and 9 in Ghaziabad / Greater Noida. Management made two claims and asked for help with one decision. The project answers both with experimental and quasi-experimental methods, and reports a 95% confidence interval for every estimate.`),
  table(["Question", "Method", "Answer (95% CI)", "Decision"], [
    ["Should the new **Quality Gate** (second technician check + road test before delivery) be rolled out?",
      "Randomised A/B pilot, vehicle-level, 8 weeks",
      `Repeat repairs −${f(-qg.diff * 100)} pp ${ci(qg.ci_low, qg.ci_high)} on a ${pp(qg.control_mean, 1)}% base (${f(qg.rel_lift * 100, 1)}%); all guardrails pass`,
      "**GO**: staged rollout with 10% holdout"],
    ["Did last quarter's **Digital Diagnostic Protocol (DDP)** really cut repeat repairs by " + f(-nc.diff_pp, 1) + " pp?",
      "Difference-in-differences vs Ghaziabad / Greater Noida",
      `${f(dm.estimate * 100)} pp ${ci(dm.ci_low, dm.ci_high)}. Only ~${Math.round(R.did_share_of_claim * 100)}% of the claimed drop; the rest is seasonal`,
      "**KEEP, restate the claim**; randomise further rollout"],
  ], [2500, 1900, 2826, 1800]),
  gap(),
  P(`The headline lesson: the "improvement" management reported for DDP was mostly the normal drop from the April–June summer peak into the monsoon quarter. A control region that never received DDP fell by 4.2 pp over the same period. Once that seasonal fall is netted out, DDP still has a real, statistically significant effect, but it is about a quarter of the size claimed.`),
);

// 2 Business problem & data
children.push(H1("2. Business Context and Data"),
  H2("2.1 The business problem"),
  P(`A "repeat repair" (or comeback) is when a customer brings the car back within 30 days with the same complaint. It is the clearest signal of a job that was not fixed properly. Comebacks cost free labour and a bay slot, and they damage customer trust. About 1 in 6 repair jobs at AutoNova comes back (${pp(R.baseline_repeat_rate, 1)}% in 2025).`),
  P("Two initiatives target this problem:"),
  B("**Digital Diagnostic Protocol (DDP)**: a standardised, tablet-based diagnostic checklist. It went live in all 9 Noida dealers on 1 July 2026 with **no experiment**. Management reported that repeat repairs fell from 21.8% to 15.1%."),
  B("**Quality Gate**: before delivery, a second technician re-checks the repair and road-tests the car. It was piloted as a **randomised A/B test** from 12 January to 8 March 2026."),
  H2("2.2 Data"),
  P("All data are synthetic, generated by a reproducible Python script with a fixed seed. Realistic structure and realistic defects were built in so that the cleaning and causal methods face real-world problems."),
  table(["Table", "Rows", "Content"], [
    ["vehicle_sales", "72,000", "VIN, dealer, sale date, brand (7), model (27), fuel (Petrol/Diesel/CNG/EV), price"],
    ["service_job_cards", dq.job_cards.rows_raw.toLocaleString("en-IN"), "Every workshop visit Jan-2024 → Oct-2026: type, complaint, part code, odometer, amounts, timestamps"],
    ["warranty_claims", dq.claims.rows_raw.toLocaleString("en-IN"), "Claims raised to OEMs: part code, failure code, amount, status"],
    ["quality_gate_experiment", "10,995", "One row per vehicle in the A/B pilot, with pre-period history and outcomes"],
    ["part_code_mapping, dealers", "~770", "Lookup tables"],
  ], [2600, 1200, 5226]),
);

// 3 Data quality
children.push(H1("3. Data Cleaning and Quality Audit"),
  P("Every rule is coded in src/cleaning.py and returns an audit count, so each change is documented and reproducible."),
  table(["Problem", "Evidence", "Fix", "Result"], [
    ["Part codes changed after supplier switch (1-Oct-2025)", `${dq.job_cards.part_codes.new_supplier_codes.toLocaleString("en-IN")} new-format codes; ${dq.job_cards.part_codes.codes_needing_whitespace_or_case_fix.toLocaleString("en-IN")} with bad case/spaces; 7% missing from the supplier map`, "Normalise → mapping table → regex rule fallback (SPXEL042N ↔ BSH-EL-0042)", `${dq.job_cards.part_codes.mapped_via_regex_fallback.toLocaleString("en-IN")} rescued by regex; 0 unmapped`],
    ["Warranty claims missing failure codes", `${pp(R.failure_code_missing.before_switch, 1)}% missing before the switch vs ${pp(R.failure_code_missing.after_switch, 1)}% after, so not random`, "Impute the mode failure code of the same canonical part; flag; never use as outcome", `${dq.claims.imputed_from_part_mode.toLocaleString("en-IN")} imputed & flagged`],
    ["Odometer readings going backwards", `${dq.job_cards.odometer.backwards_steps_before.toLocaleString("en-IN")} backward steps (digit drops, transpositions, resets)`, "Flag if implied km/day is >50% off the vehicle median or still below the previous valid reading; re-impute", `${dq.job_cards.odometer.readings_flagged_and_imputed.toLocaleString("en-IN")} fixed; ${dq.job_cards.odometer.backwards_steps_after} residual (genuine small noise)`],
    ["Duplicate job cards (DMS sync)", `${dq.job_cards.exact_duplicates_removed.toLocaleString("en-IN")} duplicate rows`, "De-duplicate on job_card_id", "Prevents fake same-day comebacks"],
  ], [2000, 2500, 2700, 1826]),
  ...img("01_part_code_switch.png", 6.0, "Figure 1. Part codes switch format overnight. Without remapping, part-level failure trends would break at Oct-2025."),
  P("**Repeat-repair flag.** For each repair job card (Running Repair or Warranty Repair), repeat_30d = 1 if the same vehicle has another repair visit for the same complaint category within 30 days, at any AutoNova dealer. Visits whose 30-day window runs past the data end are right-censored and excluded."),
);

// 4 Experiment design
children.push(H1("4. A/B Test Design: Quality Gate"),
  P("The full pre-registration is in docs/01_experiment_design.md. This section summarises it."),
  H2("4.1 Hypothesis"),
  B("**H0:** The Quality Gate does not change the 30-day repeat-repair rate."),
  B("**H1:** The Quality Gate changes the 30-day repeat-repair rate (two-sided; a reduction is expected)."),
  B("**Mechanism:** a second check and a road test catch misdiagnoses and incomplete fixes before the customer leaves."),
  H2("4.2 Choosing the primary metric"),
  P("Three candidates were compared on 2025 control-region data:"),
  table(["Metric", "Baseline", "n/arm for 10% change", "Verdict"], R.metric_choice.map((m, i) => [
    m.metric, m.baseline, Number(m["n/arm for 10% rel. change"]).toLocaleString("en-IN"),
    ["**Primary**: directly measures fix quality; hard to game", "Guardrail: noisy and can rise through upselling", "Guardrail: needs 2× the sample; driven by OEM policy; lags by months"][i]]),
    [3000, 1300, 1800, 2926]),
  gap(),
  P("Revenue per visit needs the smallest sample, but it is the wrong objective: an initiative that upsells more would 'win' even if fix quality got worse. **Primary metric: 30-day repeat-repair rate.**"),
  H2("4.3 Guardrail metrics"),
  table(["Guardrail", "Why it matters", "Fails if (95% CI bound)"], [
    ["Revenue per visit", "Quality must not cost revenue", "lower bound < −2%"],
    ["Turnaround time", "The extra check uses bay time", "upper bound > +0.75 h"],
    ["Warranty claims within 30 days", "Must not rise", "upper bound > +1.0 pp"],
    ["CSAT (1–5)", "Customers must not be annoyed by delays", "lower bound < −0.10"],
    ["Sample ratio 50/50", "Data integrity", "χ² p < 0.001"],
  ], [2600, 3600, 2826]),
  H2("4.4 Power analysis and test duration"),
  P(`Inputs: baseline p = ${pp(pw.baseline)}%, α = 0.05 (two-sided), power = 80%, minimum detectable effect (MDE) = 12.5% relative (−${f(pw.mde_abs_pp)} pp). The MDE is set at break-even: the Quality Gate costs about 0.4 technician-hours per job, so a smaller reduction would not pay back.`),
  P(`n per arm = (z₀.₉₇₅ + z₀.₈)² · [p₁(1−p₁) + p₂(1−p₂)] / (p₁ − p₂)² = **${pw.n_per_arm.toLocaleString("en-IN")} vehicles per arm** (${(2 * pw.n_per_arm).toLocaleString("en-IN")} total). The closed-form result and the Cohen's h method in statsmodels agree.`),
  table(["Relative MDE", "Absolute MDE", "n per arm", "Total n", "Weeks to enrol"], pw.grid.map((r) => [
    r["relative MDE"], r["absolute MDE"], Number(r["n/arm (Cohen h)"]).toLocaleString("en-IN"), Number(r["total n"]).toLocaleString("en-IN"), r["weeks to enrol"]]),
    [1800, 1800, 1800, 1800, 1826], { rightAlign: true }),
  gap(),
  P(`**Duration.** The unit is the vehicle, so a car that visits three times is enrolled once. Enrolment capacity was therefore measured as the number of *unique* vehicles with a repair visit in rolling windows: about ${Math.round(pw.enrol_curve["8"]).toLocaleString("en-IN")} in 8 weeks across all 18 dealers. **Decision: enrol for ${pw.weeks_enrol} full weeks, then wait 30 days for the outcome window to close.**`),
  ...img("02_power_curve.png", 5.6, "Figure 2. Test length rises steeply as the detectable effect shrinks."),
  H2("4.5 Randomisation and decision rule"),
  B("**Unit:** vehicle (hash of VIN). A returning car keeps its arm. Dealer-level randomisation was rejected because 18 clusters would need a far longer test."),
  B("**GO** if the primary CI lies entirely below 0 and all guardrails pass. **EXTEND** if the CI includes 0 but the point estimate is at most −MDE/2. **NO-GO** if the effect is harmful or any guardrail fails. **INVALID** if there is an unexplained SRM."),
);

// 5 Experiment analysis
children.push(H1("5. Analysis of the Quality Gate Pilot"),
  H2("5.1 Sample ratio mismatch: found, traced, fixed"),
  P(`The overall split was ${srm.overall.observed[0].toLocaleString("en-IN")} control vs ${srm.overall.observed[1].toLocaleString("en-IN")} treatment (${pp(srm.overall.share_treatment, 1)}% treatment). A χ² test gives χ² = ${f(srm.overall.chi2, 1)}, p = ${srm.overall.p_value.toExponential(1)}: a clear **sample ratio mismatch**. Reading the outcomes at this point would risk a biased answer.`),
  P("Drilling down by dealer and week isolated the cause. Dealers D07, D08 and D09 share one CRM instance. From week 2, a sync time-out on the treatment arm's extra checklist form silently dropped about 70% of treatment records. The other 15 dealers were balanced throughout."),
  ...img("03_srm.png", 5.6, "Figure 3. The treatment share collapses only at D07–D09 from week 2."),
  P(`**Remedy:** drop the affected cells (D07–D09, weeks 2–8) for **both** arms (${srm.excluded_records.toLocaleString("en-IN")} records, 10%). Assignment within the remaining cells is still random. After the exclusion: ${srm.after_exclusion.observed[0].toLocaleString("en-IN")} vs ${srm.after_exclusion.observed[1].toLocaleString("en-IN")}, p = ${f(srm.after_exclusion.p_value)}, so there is no SRM.`),
  H2("5.2 Randomisation balance"),
  P(`Standardised mean differences on every pre-treatment covariate (vehicle age, odometer, prior visits, prior repeat repairs, prior spend, fuel, brand, region) are below 0.1. The largest |SMD| is ${f(R.balance_max_smd, 3)}, so the arms are balanced.`),
  H2("5.3 Primary result"),
  table(["Statistic", "Value"], [
    ["Control repeat-repair rate", `${pp(qg.control_mean)}% (n = ${qg.n_control.toLocaleString("en-IN")})`],
    ["Treatment repeat-repair rate", `${pp(qg.treatment_mean)}% (n = ${qg.n_treatment.toLocaleString("en-IN")})`],
    ["Difference (Welch t-test)", `**${pp(qg.diff)} pp, 95% CI ${ci(qg.ci_low, qg.ci_high)}**, p = ${f(qg.p_value, 4)}`],
    ["Relative change (delta method)", `${pp(qg.rel_lift, 1)}%, 95% CI ${ci(qg.rel_ci_low, qg.rel_ci_high, 100, 1)}%`],
    ["Bootstrap 95% CI (5,000 resamples)", `${ci(qg.boot_ci_low, qg.boot_ci_high)} pp`],
    ["Had the SRM been ignored", `${pp(qg.naive_incl_srm.diff)} pp ${ci(qg.naive_incl_srm.ci_low, qg.naive_incl_srm.ci_high)}`],
  ], [3800, 5226]),
  H2("5.4 Guardrails"),
  table(["Guardrail", "Effect", "95% CI", "Margin", "Result"], g.map((r, i) => [
    r.guardrail, `${r.effect > 0 ? "+" : ""}${f(r.effect)} ${r.unit}`, `[${f(r.ci_low)}, ${f(r.ci_high)}]`,
    ["> −2%", "< +0.75 h", "< +1.0 pp", "> −0.10"][i], r.PASS ? "PASS" : "FAIL"]),
    [2600, 1700, 1800, 1500, 1426]),
  gap(),
  P("Turnaround rises by about 0.44 hours, which is the cost of the extra check. It stays inside the pre-agreed margin. CSAT rises slightly, consistent with fewer comebacks."),
  H2("5.5 Segments: who gains?"),
  P(`The effect is concentrated in **3–7-year-old vehicles (${pp(seg(qs, "age_band", "3-7 yrs").effect)} pp ${ci(seg(qs, "age_band", "3-7 yrs").ci_low, seg(qs, "age_band", "3-7 yrs").ci_high)}, BH-adjusted p = ${f(seg(qs, "age_band", "3-7 yrs").p_BH, 4)})** and **AC/Cooling jobs (${pp(seg(qs, "complaint_category", "AC/Cooling").effect)} pp ${ci(seg(qs, "complaint_category", "AC/Cooling").ci_low, seg(qs, "complaint_category", "AC/Cooling").ci_high)})**. There is no detectable effect for cars under 3 years old, EVs or CNG vehicles. The treatment × age-band interaction test gives p = ${f(R.qg_age_interaction_p, 3)}. Segments were pre-registered and adjusted with Benjamini–Hochberg.`),
  ...img("04_qg_segments.png", 5.4, "Figure 4. Quality Gate effect by pre-registered segment (unadjusted 95% CIs)."),
);

// 6 CUPED
const vr = R.variance_reduction;
const vrow = (m, meth) => vr.find((r) => r.metric === m && r.method.startsWith(meth));
children.push(H1("6. Stretch Goal: CUPED and Regression Adjustment"),
  P("CUPED removes the part of the outcome that a pre-experiment covariate x already predicts: y_adj = y − θ(x − x̄), where θ = cov(y, x) / var(x). Because x is measured before randomisation, the treatment cannot affect it. The estimate stays unbiased and the variance falls by ρ². Regression adjustment (Lin, 2013) extends this to several covariates, using treatment × covariate interactions and HC2 robust standard errors."),
  table(["Metric", "Method", "Effect [95% CI]", "Variance cut"], vr.map((r) => [
    r.metric, r.method, `${f(r.effect)} ${r.unit} [${f(r.ci_low)}, ${f(r.ci_high)}]`, r.variance_reduction > 0.001 ? `${(r.variance_reduction * 100).toFixed(1)}%` : "baseline"]),
    [2100, 3000, 2600, 1326]),
  ...img("05_cuped.png", 6.2, "Figure 5. Variance reduction narrows the intervals, a lot for revenue and a little for the binary primary metric."),
  P(`**How much shorter could the test have been?** For the primary metric, regression adjustment cuts the variance by ${(cs.primary_vr_ra * 100).toFixed(1)}%. That reduces the required sample from ${pw.n_per_arm.toLocaleString("en-IN")} to ${cs.n_arm_with_ra.toLocaleString("en-IN")} per arm, or about ${Math.round(cs.days_original)} → ${Math.round(cs.days_with_ra)} days of enrolment. One year of comeback history is a weak predictor of a rare 30-day event, so the gain is small. For revenue, pre-period spend is a strong predictor: CUPED removes **${(cs.revenue_vr_cuped * 100).toFixed(0)}%** of the variance, so a revenue-led test would need ${cs.rev_n_arm_cuped.toLocaleString("en-IN")} instead of ${cs.rev_n_arm.toLocaleString("en-IN")} vehicles per arm, roughly **half the duration**.`),
  P("**Recommendation:** pre-register regression adjustment for every future test. It never hurts precision. For binary quality metrics, invest in better predictors, such as prior same-category comebacks and technician history."),
);

// 7 DiD
children.push(H1("7. Last Quarter's Change: Difference-in-Differences"),
  H2("7.1 Why the claim is unreliable"),
  P(`Management compared Noida in Q2-2026 (${pp(nc.q2, 1)}%) with Q3-2026 (${pp(nc.q3, 1)}%): a fall of ${f(-nc.diff_pp)} pp (${f(nc.rel * 100, 0)}%). But Q2 (April–June) is peak NCR summer, when AC/Cooling comebacks spike every year. Some fall into Q3 would have happened anyway.`),
  ...img("06_did_trends.png", 6.3, "Figure 6. Repeat-repair rate by region. Both regions drop every July, and Noida drops slightly more in 2026."),
  H2("7.2 Design"),
  B("**Treated:** 9 Noida dealers (DDP from 1-Jul-2026). **Control:** 9 Ghaziabad / Greater Noida dealers, with the same climate, brand mix and DMS, and no DDP."),
  B("**Panel:** dealer × month, Jan-2024 → Sep-2026 (594 observations). Pre-period 30 months; post-period 3 months."),
  B("**Model:** y_dm = α_d + γ_m + β·(Noida × post)_dm + ε, weighted by repair visits. Dealer fixed effects absorb permanent differences; month fixed effects absorb seasonality shared by both regions."),
  B("**Inference:** SEs clustered by dealer with t(17) critical values, plus a wild cluster bootstrap (Webb weights, 1,999 draws), because 18 clusters is too few for standard cluster SEs."),
  H2("7.3 Results"),
  table(["Estimator", "Effect on repeat rate", "95% CI"], [
    ["Naive pre/post (management claim)", `${f(nc.diff_pp)} pp`, `[${f(nc.ci_low_pp)}, ${f(nc.ci_high_pp)}]`],
    ["Simple 2×2 DiD (Q2 vs Q3)", "−2.50 pp", "(reference quarter is noisy; see 7.4)"],
    ["**TWFE DiD (dealer & month FE)**", `**${pp(dm.estimate)} pp**`, `**${ci(dm.ci_low, dm.ci_high)}**`],
    ["  … wild cluster bootstrap", "", `${ci(dm.wcb_ci_low, dm.wcb_ci_high)}, p = ${f(dm.wcb_p_value, 3)}`],
    ["Job-card LPM + covariates (age, category, fuel, brand)", `${pp(lpm.estimate)} pp`, ci(lpm.ci_low, lpm.ci_high)],
  ], [4200, 2200, 2626]),
  gap(),
  P(`DDP reduced the repeat-repair rate by about **1.6 pp**, roughly 9.5% relative to Noida's counterfactual. That is **about ${Math.round(R.did_share_of_claim * 100)}% of the claimed effect**. The remaining ~76% is seasonality.`),
  H2("7.4 Testing the parallel-trends assumption"),
  P("DiD is valid only if Noida would have moved in parallel with the control region without DDP. This cannot be proven, but it was tested three ways:"),
  table(["Test", "Result", "Interpretation"], [
    ["Event study: joint F-test of 9 pre-period quarter leads", `F(${est.leads_tested}, 17) = ${f(est.F)}, p = ${f(est["p_value_F(k,G-1)"])}`, "No evidence of diverging pre-trends"],
    ["Linear pre-trend in the treated-control gap", `${f(pt.slope_per_month * 100, 3)} pp/month [${f(pt.ci_low * 100, 3)}, ${f(pt.ci_high * 100, 3)}]`, "Negligible drift; CI spans 0"],
    ["Placebo: fake launch Jul-2025 (pre-data only)", `${pp(pl.estimate)} pp ${ci(pl.ci_low, pl.ci_high)}`, "No 'effect' when nothing happened"],
  ], [3400, 2900, 2726]),
  ...img("07_event_study.png", 6.3, "Figure 7. Event study (reference = Q2-2026). Pre-period gaps cluster around a constant; the drop appears only after launch."),
  P("One nuance: most pre-period coefficients sit slightly below zero, which means Q2-2026, the reference quarter, was unusually high for Noida. That is why the simple 2×2 comparison (−2.5 pp) overstates the effect. The TWFE model averages over all 30 pre-months and is more reliable."),
  H2("7.5 Secondary metrics"),
  table(["Metric", "DiD effect", "95% CI (cluster)", "Wild bootstrap CI"], sec.map((r) => [
    r.metric, f(r.did_effect), `[${f(r.ci_low)}, ${f(r.ci_high)}]`, `[${f(r.wcb_ci_low)}, ${f(r.wcb_ci_high)}]`]),
    [3400, 1600, 2000, 2026]),
  gap(),
  P("DDP adds about half an hour to repair turnaround. Revenue per visit and the warranty claim rate show no measurable change."),
  H2("7.6 Segments: who gained and who lost?"),
  P(`The gains are in **diesel vehicles (${pp(seg(ds, "fuel_type", "Diesel").did_effect)} pp ${ci(seg(ds, "fuel_type", "Diesel").ci_low, seg(ds, "fuel_type", "Diesel").ci_high)})**, **3–7-year-old cars (${pp(seg(ds, "age_band", "3-7 yrs").did_effect)} pp)**, and **AC/Cooling (${pp(seg(ds, "complaint_category", "AC/Cooling").did_effect)} pp)** and **Electrical (${pp(seg(ds, "complaint_category", "Electrical").did_effect)} pp)** jobs, which are the diagnostics-heavy work DDP was designed for. There is no measurable benefit for EVs (${pp(seg(ds, "fuel_type", "EV").did_effect)} pp ${ci(seg(ds, "fuel_type", "EV").ci_low, seg(ds, "fuel_type", "EV").ci_high)}), petrol cars, or Brakes (point estimate +${pp(seg(ds, "complaint_category", "Brakes").did_effect)} pp) and Body/Trim jobs. No segment is significantly worse off, but the Brakes estimate is worth monitoring.`),
  ...img("08_did_segments.png", 5.0, "Figure 8. DDP effect by segment (unadjusted 95% CIs; BH-adjusted p-values are in the notebook)."),
);

// 8 Validation & threats
children.push(H1("8. Validation and What Could Make the Estimates Wrong"),
  H2("8.1 Validation against known truth"),
  P("Because the data are simulated, the true effects are known. They were checked only after the analysis was complete:"),
  table(["Quantity", "Truth", "Estimate [95% CI]", "Naive", "Truth in CI?"], R.validation.map((v) => [
    v.quantity, f(v.truth), `${f(v.our_estimate)} [${f(v.ci_low)}, ${f(v.ci_high)}]`, f(v.naive_estimate), v.truth_inside_CI ? "Yes" : "No"]),
    [2900, 900, 2600, 1100, 1526]),
  gap(),
  P("The DiD recovers the true DDP effect almost exactly, while the naive pre/post comparison overstates it more than four-fold."),
  H2("8.2 Threats to validity"),
  table(["Threat", "Applies to", "Mitigation", "Residual risk"], [
    ["Non-parallel trends", "DiD", "Event study, F-test of leads, linear pre-trend, placebo", "Medium (18 clusters → low test power)"],
    ["Concurrent Noida-only shock in Q3-26 (promotion, staff churn, recall)", "DiD", "Not testable in data; ask operations for the event log", "Medium"],
    ["Region-specific seasonality", "DiD", "Same NCR climate; month FE; placebo in same season", "Low-Medium"],
    ["Spillovers between regions", "DiD", "98.4% of visits in home region; comebacks counted chain-wide", "Low (biases toward 0)"],
    ["Change in how complaints are categorised", "DiD", "Covariate-adjusted model gives the same answer", "Low-Medium"],
    ["Too few clusters", "DiD", "Wild cluster bootstrap; t(G−1)", "Low"],
    ["SRM / logging loss", "A/B", "Detected, root-caused, excluded in both arms", "Low"],
    ["Technician learning spillover", "A/B", "Biases toward 0, so the estimate is conservative", "Low"],
    ["Novelty effect, short 8-week test", "A/B", "10% holdout after rollout", "Medium"],
    ["Comebacks at outside garages unseen", "Both", "Same blind spot in both groups, so the difference is unaffected", "Low"],
    ["Segment fishing", "Both", "Pre-registered segments; Benjamini–Hochberg", "Low"],
  ], [3000, 1000, 3300, 1726]),
);

// 9 Decision memo
const memoP = (t) => new Paragraph({ spacing: { after: 80, line: 252 }, children: runs(t) });
const memoB = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 40, line: 252 }, children: runs(t) });
children.push(pageBreak(), H1("9. One-Page Decision Memo"),
  memoP("**To:** COO, AutoNova Service Network   **From:** Analytics   **Date:** 8 December 2026"),
  table(["Initiative", "Decision", "Reason"], [
    ["**Quality Gate**", "**GO**: staged rollout to 18 dealers with a 10% vehicle holdout", `Comebacks ${pp(qg.diff)} pp ${ci(qg.ci_low, qg.ci_high)}; all 4 guardrails pass`],
    ["**DDP** (Noida, since Jul-26)", "**KEEP, restate the impact**; no further rollout until it can be randomised", `True effect ${pp(dm.estimate, 1)} pp ${ci(dm.ci_low, dm.ci_high, 100, 1)}, not ${f(nc.diff_pp, 1)} pp; ~3/4 of the claim was seasonal`],
  ], [2000, 3300, 3726]),
  new Paragraph({ spacing: { before: 120, after: 40 }, children: [new TextRun({ text: "Quality Gate: randomised pilot", bold: true, color: ACCENT })] }),
  memoB(`A sample ratio mismatch (p < 10⁻⁸) was traced to a CRM fault at D07–D09 and the affected cells were excluded in both arms. After that, the split is balanced (p = ${f(srm.after_exclusion.p_value)}) and max |SMD| = ${f(R.balance_max_smd, 3)}.`),
  memoB(`Repeat repairs fell from ${pp(qg.control_mean, 1)}% to ${pp(qg.treatment_mean, 1)}%: **${pp(qg.diff)} pp ${ci(qg.ci_low, qg.ci_high)}**, ${pp(qg.rel_lift, 1)}% relative. The bootstrap CI agrees.`),
  memoB("Cost: +0.44 h turnaround [0.30, 0.59], within the margin. Revenue, warranty claims and CSAT were not harmed."),
  memoB("Biggest gains are in 3–7-year-old cars and AC/Cooling jobs. There is no effect on cars under 3 years, EVs or CNG, so roll out to older ICE vehicles first."),
  new Paragraph({ spacing: { before: 120, after: 40 }, children: [new TextRun({ text: "DDP: difference-in-differences vs Ghaziabad / Greater Noida", bold: true, color: ACCENT })] }),
  memoB(`Noida fell ${f(-nc.diff_pp, 1)} pp from Q2 to Q3, but the control region, which had no DDP, also fell by 4.2 pp: comebacks peak every summer.`),
  memoB(`Causal effect: **${pp(dm.estimate)} pp ${ci(dm.ci_low, dm.ci_high)}** (wild bootstrap p = ${f(dm.wcb_p_value, 3)}). Parallel trends hold (lead F-test p = ${f(est["p_value_F(k,G-1)"])}), and the placebo finds nothing.`),
  memoB("DDP helps diesel vehicles and electrical and AC jobs. It does not measurably help EVs or brake jobs. It adds about 0.56 h to turnaround."),
  new Paragraph({ spacing: { before: 120, after: 40 }, children: [new TextRun({ text: "What could make this wrong", bold: true, color: ACCENT })] }),
  memoB("A Noida-only event in Q3-26 would be mistaken for DDP. Operations should confirm the event log."),
  memoB("Parallel trends cannot be proven, and 18 dealers give the pre-trend tests limited power."),
  memoB("The pilot lasted only 8 weeks, so a novelty effect is possible. The holdout will track whether the effect persists."),
  new Paragraph({ spacing: { before: 120, after: 40 }, children: [new TextRun({ text: "Next steps", bold: true, color: ACCENT })] }),
  memoB("Roll out the Quality Gate in 3 waves, keep a 10% VIN holdout and review monthly."),
  memoB("Correct the DDP figure in the board pack: −1.6 pp, not −6.7 pp."),
  memoB("Add EV and brakes modules to DDP, then extend it to Ghaziabad as a randomised stepped-wedge rollout."),
  memoB("Fix the D07–D09 CRM sync and add automated daily SRM alerts."),
);

// 10 Repo
children.push(pageBreak(), H1("10. Implementation and Reproducibility"),
  P("The project is a Git repository. A single command (bash run_all.sh) regenerates the data, executes the notebook and runs the unit tests in under two minutes."),
  table(["Path", "Purpose"], [
    ["src/generate_data.py", "Reproducible synthetic data with built-in defects and known ground truth"],
    ["src/cleaning.py", "Part-code remapping, odometer repair, failure-code imputation, repeat-repair flag"],
    ["src/experiment_stats.py", "Power analysis, SRM, balance, Welch t, bootstrap, CUPED, Lin regression adjustment"],
    ["src/did.py", "TWFE DiD, wild cluster bootstrap, event study, pre-trend & placebo tests, segment effects"],
    ["notebooks/analysis.ipynb", "Executed analysis notebook with all outputs and charts"],
    ["docs/01_experiment_design.md", "Experiment design document (pre-registration)"],
    ["docs/02_decision_memo.md", "One-page decision memo"],
    ["docs/03_threats_to_validity.md", "What could make the causal estimates wrong"],
    ["reports/results.json, figures/", "Every reported number and chart, machine-generated"],
    ["tests/test_stats.py", "Unit tests: power formula, SRM, CI coverage, CUPED, DiD recovery"],
  ], [3300, 5726]),
  H2("Key learnings"),
  B("A pre/post comparison in a seasonal business can be off by a factor of four. A comparable control region is the minimum standard."),
  B("Check the sample ratio before looking at outcomes. Here a silent logging fault would have biased the result."),
  B("Choose the primary metric for alignment with the goal, not for convenience. Revenue was the easiest metric to power but the wrong objective."),
  B("Variance reduction depends on having strong pre-period predictors: it halves a revenue test but barely moves a rare binary outcome."),
);

// ---------- document
const doc = new Document({
  creator: "Analytics", title: "Auto Dealer Experiment & Causal Analysis",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true, color: ACCENT }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "2E75B6" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
                                     { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Auto Dealer Experiment & Causal Analysis  ·  Page ", size: 16, color: "808080" }),
                 new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "808080" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(path.join(__dirname, "Project_Report.docx"), buf);
  console.log("wrote reports/Project_Report.docx");
});
