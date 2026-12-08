"""Data loading and cleaning for the AutoNova dealership data.

Every cleaning rule returns an audit dict so the notebook can document exactly
what was changed and how many rows were affected.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA_END = pd.Timestamp("2026-10-31 23:59")
REPAIR_TYPES = ["Running Repair", "Warranty Repair"]
REPEAT_WINDOW_DAYS = 30


def load_raw(raw_dir: Path = RAW) -> dict[str, pd.DataFrame]:
    return {
        "dealers": pd.read_csv(raw_dir / "dealers.csv"),
        "sales": pd.read_csv(raw_dir / "vehicle_sales.csv.gz", parse_dates=["sale_date"]),
        "job_cards": pd.read_csv(raw_dir / "service_job_cards.csv.gz", parse_dates=["open_date", "close_date"]),
        "claims": pd.read_csv(raw_dir / "warranty_claims.csv.gz", parse_dates=["claim_date"]),
        "part_map": pd.read_csv(raw_dir / "part_code_mapping.csv"),
        "experiment": pd.read_csv(raw_dir / "quality_gate_experiment.csv.gz", parse_dates=["assignment_date"]),
    }


# ----------------------------------------------------------------------------- part codes
_NEW_CODE = re.compile(r"^SPX([A-Z]{2})(\d{3})N$")


def canonical_part_code(codes: pd.Series, part_map: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Translate post-supplier-switch codes back to the legacy code so a part family
    is comparable across the 2025-10-01 switch.
    Order: normalise text -> mapping table -> regex rule (for codes missing from the table)."""
    norm = codes.astype(str).str.strip().str.upper()
    lookup = dict(zip(part_map.new_part_code.str.upper(), part_map.legacy_part_code))
    via_table = norm.map(lookup)

    def rule(c: str):
        m = _NEW_CODE.match(c)
        return f"BSH-{m.group(1)}-0{m.group(2)}" if m else np.nan

    is_new = norm.str.match(_NEW_CODE)
    via_rule = norm[is_new & via_table.isna()].map(rule)
    out = norm.copy()
    out[via_table.notna()] = via_table[via_table.notna()]
    out[via_rule.index] = via_rule
    audit = {
        "codes_needing_whitespace_or_case_fix": int((codes.astype(str) != norm).sum()),
        "new_supplier_codes": int(is_new.sum()),
        "mapped_via_table": int(via_table.notna().sum()),
        "mapped_via_regex_fallback": int(via_rule.notna().sum()),
        "unmapped_after_cleaning": int(out.str.match(_NEW_CODE).sum()),
    }
    return out, audit


# ----------------------------------------------------------------------------- odometer
def fix_odometer(jc: pd.DataFrame, sales: pd.DataFrame, tol: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Flag implausible odometer readings and re-impute them.

    A reading is implausible if its implied km/day deviates by more than `tol` (50%)
    from the vehicle's median km/day, or if it is still lower than the previous valid
    reading after that pass (a backwards step). Flagged readings are replaced with
    median-rate x days-since-sale. Raw reading is kept in `odometer_raw`.
    """
    d = jc.merge(sales[["vehicle_id", "sale_date"]], on="vehicle_id", how="left")
    d = d.sort_values(["vehicle_id", "open_date"]).copy()
    d["odometer_raw"] = d["odometer_km"]
    days = (d.open_date - d.sale_date).dt.days.clip(lower=1)
    rate = d.odometer_km / days
    med = rate.groupby(d.vehicle_id).transform("median")
    backwards_before = int((d.groupby("vehicle_id").odometer_km.diff() < -500).sum())

    bad = (rate / med - 1).abs() > tol
    bad &= days > 60  # very young cars have noisy rates; leave them
    d["odometer_flag"] = bad
    d.loc[bad, "odometer_km"] = np.nan
    # second pass: residual backwards steps vs running max of valid readings
    runmax = d.groupby("vehicle_id").odometer_km.cummax()
    prev_max = runmax.groupby(d.vehicle_id).shift()
    still_back = d.odometer_km < prev_max - 500
    d.loc[still_back, "odometer_flag"] = True
    d.loc[still_back, "odometer_km"] = np.nan
    d["odometer_km"] = d.odometer_km.fillna((med * days).round())
    backwards_after = int((d.groupby("vehicle_id").odometer_km.diff() < -500).sum())
    audit = {"backwards_steps_before": backwards_before, "readings_flagged_and_imputed": int(d.odometer_flag.sum()),
             "backwards_steps_after": backwards_after}
    return d.drop(columns=["sale_date"]), audit


# ----------------------------------------------------------------------------- job cards
def clean_job_cards(raw: dict) -> tuple[pd.DataFrame, dict]:
    jc = raw["job_cards"].copy()
    audit = {"rows_raw": len(jc)}
    jc = jc.drop_duplicates()
    jc = jc.drop_duplicates(subset="job_card_id", keep="first")
    audit["exact_duplicates_removed"] = audit["rows_raw"] - len(jc)

    jc["part_code_canonical"], audit["part_codes"] = canonical_part_code(jc.part_code, raw["part_map"])
    jc, audit["odometer"] = fix_odometer(jc, raw["sales"])

    veh = raw["sales"][["vehicle_id", "sale_date", "brand", "model", "fuel_type"]]
    jc = jc.merge(veh, on="vehicle_id", how="left")
    jc["vehicle_age_yrs"] = (jc.open_date - jc.sale_date).dt.days / 365
    jc["age_band"] = pd.cut(jc.vehicle_age_yrs, [-1, 3, 7, 100], labels=["0-3 yrs", "3-7 yrs", "7+ yrs"])
    reg = dict(zip(raw["dealers"].dealer_id, raw["dealers"].region))
    jc["region"] = jc.dealer_id.map(reg)
    jc["treated_region"] = jc.region.eq("Noida").astype(int)
    jc["month"] = jc.open_date.dt.to_period("M")
    jc["quarter"] = jc.open_date.dt.to_period("Q")
    jc["is_repair"] = jc.service_type.isin(REPAIR_TYPES)

    jc = add_repeat_flag(jc)
    audit["rows_clean"] = len(jc)
    return jc.reset_index(drop=True), audit


def add_repeat_flag(jc: pd.DataFrame, window: int = REPEAT_WINDOW_DAYS) -> pd.DataFrame:
    """repeat_30d = 1 if a repair visit is followed by another repair visit of the SAME vehicle
    for the SAME complaint category within `window` days (at any dealer in the chain).
    Visits whose follow-up window extends past the data end are right-censored -> NaN."""
    rep = jc[jc.is_repair].sort_values(["vehicle_id", "complaint_category", "open_date"])
    nxt = rep.groupby(["vehicle_id", "complaint_category"]).open_date.shift(-1)
    gap = (nxt - rep.open_date).dt.total_seconds() / 86400
    flag = (gap <= window).astype(float)
    censored = rep.open_date > DATA_END - pd.Timedelta(days=window)
    flag[censored] = np.nan
    jc["repeat_30d"] = np.nan
    jc.loc[flag.index, "repeat_30d"] = flag
    return jc


# ----------------------------------------------------------------------------- warranty
def clean_claims(raw: dict, jc_clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    wc = raw["claims"].copy()
    audit = {"rows_raw": len(wc), "missing_failure_code": int(wc.failure_code.isna().sum())}
    wc["part_code_canonical"], _ = canonical_part_code(wc.part_code, raw["part_map"])
    wc["failure_code_imputed"] = wc.failure_code.isna()
    # impute with the most common failure code for the same canonical part (learned on complete rows)
    mode = (wc.dropna(subset=["failure_code"]).groupby("part_code_canonical").failure_code
              .agg(lambda s: s.value_counts().index[0]))
    wc.loc[wc.failure_code.isna(), "failure_code"] = wc.loc[wc.failure_code.isna(), "part_code_canonical"].map(mode)
    wc["failure_code"] = wc.failure_code.fillna("UNSPECIFIED")
    audit["imputed_from_part_mode"] = int((wc.failure_code_imputed & wc.failure_code.ne("UNSPECIFIED")).sum())
    audit["left_unspecified"] = int(wc.failure_code.eq("UNSPECIFIED").sum())
    wc = wc[wc.job_card_id.isin(jc_clean.job_card_id)]
    audit["rows_clean"] = len(wc)
    return wc, audit
