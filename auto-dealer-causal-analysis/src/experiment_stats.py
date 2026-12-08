"""Statistical tools for A/B test design and analysis.

Power analysis, sample-ratio-mismatch test, covariate balance, Welch t-test / two-proportion
inference, bootstrap confidence intervals, CUPED and Lin (2013) regression adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.power import NormalIndPower, TTestIndPower
from statsmodels.stats.proportion import proportion_effectsize

Z = stats.norm.ppf


# ----------------------------------------------------------------------------- power
def n_per_arm_proportion(p_base: float, mde_rel: float, alpha=0.05, power=0.8, two_sided=True) -> int:
    """Sample size per arm to detect a relative change `mde_rel` in a proportion (Cohen's h)."""
    p_new = p_base * (1 + mde_rel)
    h = abs(proportion_effectsize(p_new, p_base))
    n = NormalIndPower().solve_power(effect_size=h, alpha=alpha, power=power,
                                     alternative="two-sided" if two_sided else "larger")
    return int(np.ceil(n))


def n_per_arm_proportion_formula(p_base, mde_rel, alpha=0.05, power=0.8) -> int:
    """Closed-form check: n = (z_{1-a/2} + z_{1-b})^2 * (p1q1 + p2q2) / d^2."""
    p2 = p_base * (1 + mde_rel)
    d = p2 - p_base
    return int(np.ceil((Z(1 - alpha / 2) + Z(power)) ** 2 * (p_base * (1 - p_base) + p2 * (1 - p2)) / d ** 2))


def n_per_arm_mean(sd: float, mde_abs: float, alpha=0.05, power=0.8) -> int:
    n = TTestIndPower().solve_power(effect_size=mde_abs / sd, alpha=alpha, power=power)
    return int(np.ceil(n))


def mde_for_n(p_base, n_per_arm, alpha=0.05, power=0.8) -> float:
    """Absolute MDE (proportion) achievable with n per arm."""
    return (Z(1 - alpha / 2) + Z(power)) * np.sqrt(2 * p_base * (1 - p_base) / n_per_arm)


def achieved_power(p_base, true_abs_diff, n_per_arm, alpha=0.05) -> float:
    se = np.sqrt(2 * p_base * (1 - p_base) / n_per_arm)
    return float(stats.norm.cdf(abs(true_abs_diff) / se - Z(1 - alpha / 2)))


# ----------------------------------------------------------------------------- SRM & balance
def srm_test(counts: dict | pd.Series, expected=(0.5, 0.5)) -> dict:
    obs = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts.values, float)
    exp = np.asarray(expected) * obs.sum()
    chi2, p = stats.chisquare(obs, exp)
    return {"observed": obs.astype(int).tolist(), "expected": exp.round(1).tolist(),
            "share_treatment": float(obs[1] / obs.sum()), "chi2": float(chi2), "p_value": float(p),
            "srm_detected (p<0.001)": bool(p < 0.001)}


def balance_table(df: pd.DataFrame, covs: list[str], treat_col="variant", treat_val="treatment") -> pd.DataFrame:
    """Standardised mean differences; |SMD| < 0.1 is the usual 'balanced' threshold.
    Categorical covariates are one-hot encoded; p-values from Welch t-test / chi-square."""
    rows = []
    t = df[treat_col].eq(treat_val)
    for c in covs:
        if not pd.api.types.is_numeric_dtype(df[c]):
            ct = pd.crosstab(df[c], t)
            p_chi = stats.chi2_contingency(ct)[1]
            for lvl in ct.index:
                x = df[c].eq(lvl).astype(float)
                a, b = x[t], x[~t]
                smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
                rows.append([f"{c} = {lvl}", b.mean(), a.mean(), smd, p_chi])
        else:
            a, b = df.loc[t, c].astype(float), df.loc[~t, c].astype(float)
            smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
            rows.append([c, b.mean(), a.mean(), smd, stats.ttest_ind(a, b, equal_var=False).pvalue])
    out = pd.DataFrame(rows, columns=["covariate", "control_mean", "treatment_mean", "smd", "p_value"])
    out["balanced (|SMD|<0.1)"] = out.smd.abs() < 0.1
    return out


# ----------------------------------------------------------------------------- effect estimation
def welch_diff(y_t: np.ndarray, y_c: np.ndarray, alpha=0.05) -> dict:
    """Difference in means with Welch-Satterthwaite CI; relative lift CI by delta method."""
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    y_t, y_c = y_t[~np.isnan(y_t)], y_c[~np.isnan(y_c)]
    mt, mc = y_t.mean(), y_c.mean()
    vt, vc = y_t.var(ddof=1) / len(y_t), y_c.var(ddof=1) / len(y_c)
    se = np.sqrt(vt + vc)
    dof = (vt + vc) ** 2 / (vt ** 2 / (len(y_t) - 1) + vc ** 2 / (len(y_c) - 1))
    tcrit = stats.t.ppf(1 - alpha / 2, dof)
    diff = mt - mc
    rel = diff / mc
    se_rel = np.sqrt(vt / mc ** 2 + vc * mt ** 2 / mc ** 4)
    return {"n_control": len(y_c), "n_treatment": len(y_t), "control_mean": mc, "treatment_mean": mt,
            "diff": diff, "se": se, "ci_low": diff - tcrit * se, "ci_high": diff + tcrit * se,
            "p_value": float(2 * stats.t.sf(abs(diff / se), dof)),
            "rel_lift": rel, "rel_ci_low": rel - Z(1 - alpha / 2) * se_rel, "rel_ci_high": rel + Z(1 - alpha / 2) * se_rel}


def bootstrap_diff(y_t, y_c, stat=np.mean, n_boot=5000, alpha=0.05, seed=0) -> dict:
    """Percentile bootstrap CI for stat(treatment) - stat(control), resampling units within arm."""
    rng = np.random.default_rng(seed)
    y_t, y_c = np.asarray(y_t, float), np.asarray(y_c, float)
    y_t, y_c = y_t[~np.isnan(y_t)], y_c[~np.isnan(y_c)]
    bt = np.array([stat(y_t[rng.integers(0, len(y_t), len(y_t))]) for _ in range(n_boot)])
    bc = np.array([stat(y_c[rng.integers(0, len(y_c), len(y_c))]) for _ in range(n_boot)])
    d = bt - bc
    point = stat(y_t) - stat(y_c)
    return {"diff": point, "ci_low": np.quantile(d, alpha / 2), "ci_high": np.quantile(d, 1 - alpha / 2),
            "boot_se": d.std(ddof=1), "p_value_two_sided": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))),
            "rel_ci_low": np.quantile(d / bc, alpha / 2), "rel_ci_high": np.quantile(d / bc, 1 - alpha / 2)}


# ----------------------------------------------------------------------------- variance reduction
def cuped(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float, float]:
    """CUPED (Deng et al., 2013): y_adj = y - theta * (x - mean(x)), theta = cov(y,x)/var(x).
    theta is estimated on the pooled sample (both arms) so it is independent of assignment.
    Returns adjusted y, theta, and variance reduction = 1 - var(y_adj)/var(y) (= rho^2)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    return y_adj, float(theta), float(1 - y_adj.var(ddof=1) / y.var(ddof=1))


def regression_adjusted_ate(df: pd.DataFrame, y: str, covs: list[str], treat="T") -> dict:
    """Lin (2013) estimator: OLS of y on T, centred covariates and T x centred covariates, HC2 SEs.
    Unbiased-in-large-samples and never less precise than the unadjusted difference."""
    X = pd.get_dummies(df[covs], drop_first=True, dtype=float)
    X = X - X.mean()
    inter = X.mul(df[treat], axis=0).add_prefix("T_x_")
    design = sm.add_constant(pd.concat([df[[treat]].astype(float), X, inter], axis=1))
    m = sm.OLS(df[y].astype(float), design).fit(cov_type="HC2")
    b, se = m.params[treat], m.bse[treat]
    return {"diff": b, "se": se, "ci_low": b - 1.96 * se, "ci_high": b + 1.96 * se, "p_value": m.pvalues[treat],
            "r2": m.rsquared}
