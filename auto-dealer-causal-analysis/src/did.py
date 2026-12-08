"""Difference-in-differences tools for the Digital Diagnostic Protocol (DDP) evaluation.

Treated: 9 Noida dealers, DDP live from 2026-07-01. Control: 9 Ghaziabad / Greater Noida dealers.
Inference is clustered at dealer level (18 clusters), so we also report a wild cluster bootstrap
(Webb 6-point weights), which is reliable with few clusters where analytic cluster SEs are too small.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

LAUNCH = pd.Period("2026-07", "M")
POST_END = pd.Period("2026-09", "M")
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])


def dealer_month_panel(jc: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """Dealer x month panel of the three candidate metrics (Jan-2024 .. Sep-2026)."""
    jc = jc[jc.month <= POST_END]
    rep = jc[jc.is_repair & jc.repeat_30d.notna()]
    p = rep.groupby(["dealer_id", "month"]).agg(repeat_rate=("repeat_30d", "mean"), n_repair=("repeat_30d", "size"))
    v = jc.groupby(["dealer_id", "month"]).agg(rev_per_visit=("total_amount_inr", "mean"), n_visits=("job_card_id", "size"),
                                               tat_hrs=("close_date", lambda s: np.nan))
    tat = ((jc.close_date - jc.open_date).dt.total_seconds() / 3600)
    v["tat_hrs"] = tat[jc.is_repair].groupby([jc.dealer_id, jc.month]).median()
    c = claims.merge(jc[["job_card_id", "dealer_id", "month"]], on="job_card_id", suffixes=("_c", ""))
    c = c.groupby(["dealer_id", "month"]).size().rename("n_claims")
    panel = p.join(v).join(c).fillna({"n_claims": 0}).reset_index()
    panel["claims_per_100_jc"] = 100 * panel.n_claims / panel.n_visits
    panel["treated"] = panel.dealer_id.isin([f"D{i:02d}" for i in range(1, 10)]).astype(int)
    panel["post"] = (panel.month >= LAUNCH).astype(int)
    panel["D"] = panel.treated * panel.post
    panel["t"] = (panel.month - pd.Period("2024-01", "M")).apply(lambda x: x.n)
    return panel


# ----------------------------------------------------------------------------- core TWFE with cluster SE + WCB
def _design(panel: pd.DataFrame, regressors: list[str]) -> np.ndarray:
    d = pd.get_dummies(panel.dealer_id, prefix="d", drop_first=True, dtype=float)
    m = pd.get_dummies(panel.month.astype(str), prefix="m", drop_first=True, dtype=float)
    return pd.concat([pd.Series(1.0, index=panel.index, name="const"), panel[regressors].astype(float), d, m], axis=1)


def _cluster_vcov(Xw, e, groups, XtX_inv):
    G = np.unique(groups)
    meat = np.zeros((Xw.shape[1], Xw.shape[1]))
    for g in G:
        s = Xw[groups == g].T @ e[groups == g]
        meat += np.outer(s, s)
    n, k = Xw.shape
    c = len(G) / (len(G) - 1) * (n - 1) / (n - k)
    return c * XtX_inv @ meat @ XtX_inv


def twfe(panel: pd.DataFrame, y: str, regressors=("D",), weight: str | None = "n_repair",
         n_boot=1999, seed=1) -> dict:
    """Weighted two-way fixed-effects DiD: y_dm = a_d + g_m + b*D_dm + e.
    Returns the coefficient on the first regressor with analytic cluster CI and wild-cluster-bootstrap-t CI."""
    regressors = list(regressors)
    X = _design(panel, regressors)
    w = np.sqrt(panel[weight].values if weight else np.ones(len(panel)))
    Xw, yw = X.values * w[:, None], panel[y].values * w
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX_inv @ Xw.T @ yw
    e = yw - Xw @ beta
    groups = panel.dealer_id.values
    V = _cluster_vcov(Xw, e, groups, XtX_inv)
    j = 1  # first regressor after the constant
    b, se = beta[j], np.sqrt(V[j, j])
    G = len(np.unique(groups))
    tcrit = stats.t.ppf(0.975, G - 1)
    # wild cluster bootstrap-t (unrestricted), Webb weights
    rng = np.random.default_rng(seed)
    gidx = pd.factorize(groups)[0]
    tstars = np.empty(n_boot)
    fitted = Xw @ beta
    for r in range(n_boot):
        v = rng.choice(WEBB, G)[gidx]
        yb = fitted + e * v
        bb = XtX_inv @ Xw.T @ yb
        eb = yb - Xw @ bb
        Vb = _cluster_vcov(Xw, eb, groups, XtX_inv)
        tstars[r] = (bb[j] - b) / np.sqrt(Vb[j, j])
    q_lo, q_hi = np.quantile(tstars, [0.025, 0.975])
    t_obs = b / se
    return {"estimate": b, "cluster_se": se, "ci_low": b - tcrit * se, "ci_high": b + tcrit * se,
            "p_value_cluster_t(G-1)": float(2 * stats.t.sf(abs(t_obs), G - 1)),
            "wcb_ci_low": b - q_hi * se, "wcb_ci_high": b - q_lo * se,
            "wcb_p_value": float((np.abs(tstars) >= abs(t_obs)).mean()), "n_obs": len(panel), "clusters": G}


def did_2x2_table(panel: pd.DataFrame, y: str, weight="n_repair", pre=("2026-04", "2026-06"), post=("2026-07", "2026-09")):
    """The classic 2x2 table: Q2-2026 vs Q3-2026, Noida vs control (weighted means)."""
    def wmean(df):
        return np.average(df[y], weights=df[weight])
    out = {}
    for name, (a, b) in {"pre (Q2-26)": pre, "post (Q3-26)": post}.items():
        sub = panel[(panel.month >= pd.Period(a, "M")) & (panel.month <= pd.Period(b, "M"))]
        out[name] = {"Noida (treated)": wmean(sub[sub.treated == 1]), "Ghaziabad-GN (control)": wmean(sub[sub.treated == 0])}
    t = pd.DataFrame(out)
    t["change"] = t["post (Q3-26)"] - t["pre (Q2-26)"]
    t.loc["difference (T-C)"] = t.loc["Noida (treated)"] - t.loc["Ghaziabad-GN (control)"]
    return t


# ----------------------------------------------------------------------------- parallel trends
def event_study(panel: pd.DataFrame, y="repeat_rate", weight="n_repair", ref="2026Q2") -> tuple[pd.DataFrame, dict]:
    """Quarter-relative event study: treated x 1[quarter=q] for every q except the reference quarter.
    Leads (pre quarters) should be ~0 if trends were parallel. Joint Wald F-test on all leads."""
    p = panel.copy()
    p["q"] = p.month.dt.asfreq("Q").astype(str)
    qs = sorted(p.q.unique())
    names = []
    for q in qs:
        if q == ref:
            continue
        n = f"Tx{q}"
        p[n] = ((p.q == q) & (p.treated == 1)).astype(float)
        names.append(n)
    X = _design(p, names)
    w = np.sqrt(p[weight].values)
    Xw, yw = X.values * w[:, None], p[y].values * w
    XtX_inv = np.linalg.pinv(Xw.T @ Xw)
    beta = XtX_inv @ Xw.T @ yw
    e = yw - Xw @ beta
    V = _cluster_vcov(Xw, e, p.dealer_id.values, XtX_inv)
    G = p.dealer_id.nunique()
    tcrit = stats.t.ppf(0.975, G - 1)
    rows = []
    for i, n in enumerate(names, start=1):
        rows.append([n[2:], beta[i], np.sqrt(V[i, i])])
    rows.append([ref, 0.0, 0.0])
    es = pd.DataFrame(rows, columns=["quarter", "coef", "se"]).sort_values("quarter").reset_index(drop=True)
    es["ci_low"], es["ci_high"] = es.coef - tcrit * es.se, es.coef + tcrit * es.se
    es["period"] = np.where(es.quarter > ref, "post", np.where(es.quarter == ref, "reference", "pre"))
    lead_idx = [i for i, n in enumerate(names, start=1) if n[2:] < ref]
    b = beta[lead_idx]
    Vl = V[np.ix_(lead_idx, lead_idx)]
    wald = float(b @ np.linalg.pinv(Vl) @ b)
    k = len(lead_idx)
    F = wald / k
    test = {"leads_tested": k, "F": F, "p_value_F(k,G-1)": float(stats.f.sf(F, k, G - 1))}
    return es, test


def linear_pretrend(panel: pd.DataFrame, y="repeat_rate", weight="n_repair") -> dict:
    """Pre-period only: does the treated-minus-control gap drift linearly over time?"""
    pre = panel[panel.post == 0].copy()
    pre["treated_x_t"] = pre.treated * pre.t
    r = twfe(pre, y, regressors=["treated_x_t"], weight=weight, n_boot=499)
    return {"slope_per_month": r["estimate"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "p_value": r["p_value_cluster_t(G-1)"], "slope_per_year": r["estimate"] * 12}


def placebo(panel: pd.DataFrame, y="repeat_rate", fake_launch="2025-07", weight="n_repair") -> dict:
    """Pretend DDP launched a year earlier, using pre-period data only. Should find ~0."""
    pre = panel[panel.post == 0].copy()
    pre["D_placebo"] = ((pre.month >= pd.Period(fake_launch, "M")) & (pre.treated == 1)).astype(int)
    return twfe(pre, y, regressors=["D_placebo"], weight=weight, n_boot=999)


# ----------------------------------------------------------------------------- unit-level DiD + segments
def jobcard_did(jc: pd.DataFrame, y="repeat_30d", covariates=True, extra_fe=()) -> dict:
    """Linear probability DiD at job-card level with dealer & month FE (+ covariates), dealer-clustered SEs."""
    d = jc[jc.is_repair & jc[y].notna() & (jc.month <= POST_END)].copy()
    d["D"] = ((d.month >= LAUNCH) & (d.treated_region == 1)).astype(float)
    parts = [d[["D"]],
             pd.get_dummies(d.dealer_id, prefix="d", drop_first=True, dtype=float),
             pd.get_dummies(d.month.astype(str), prefix="m", drop_first=True, dtype=float)]
    if covariates:
        parts += [d[["vehicle_age_yrs"]].clip(0, 15),
                  pd.get_dummies(d[["complaint_category", "fuel_type", "brand"]], drop_first=True, dtype=float)]
    X = sm.add_constant(pd.concat(parts, axis=1))
    X = X.loc[:, X.std() > 0].copy()
    X["const"] = 1.0
    m = sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.dealer_id)[0]})
    G = d.dealer_id.nunique()
    b, se = m.params["D"], m.bse["D"]
    tcrit = stats.t.ppf(0.975, G - 1)
    return {"estimate": b, "se": se, "ci_low": b - tcrit * se, "ci_high": b + tcrit * se,
            "p_value": float(2 * stats.t.sf(abs(b / se), G - 1)), "n": len(d)}


def segment_effects(jc: pd.DataFrame, seg_col: str, y="repeat_30d", min_n=3000) -> pd.DataFrame:
    rows = []
    for lvl, sub in jc[jc.is_repair].groupby(seg_col, observed=True):
        if sub[y].notna().sum() < min_n:
            continue
        r = jobcard_did(sub, y=y, covariates=False)
        base = sub[(sub.treated_region == 1) & (sub.month >= pd.Period("2026-04", "M")) & (sub.month < LAUNCH)][y].mean()
        rows.append([seg_col, str(lvl), r["n"], base, r["estimate"], r["ci_low"], r["ci_high"], r["p_value"]])
    return pd.DataFrame(rows, columns=["dimension", "segment", "n_repair_visits", "noida_Q2_rate", "did_effect",
                                       "ci_low", "ci_high", "p_value"])
