"""
Synthetic data generator for the AutoNova Service Network (fictional).

AutoNova is a fictional multi-brand car sales & service chain with 18 dealerships:
  * 9 in Noida            (D01-D09)  -> received the "Digital Diagnostic Protocol" (DDP) on 2026-07-01
  * 9 in Ghaziabad / Greater Noida (D10-D18) -> comparable control region, no DDP

Outputs (written to data/raw/ as gzipped CSV):
  vehicle_sales.csv.gz            one row per vehicle sold
  service_job_cards.csv.gz        one row per workshop visit (Jan-2024 .. Oct-2026)
  warranty_claims.csv.gz          one row per warranty claim raised to the OEM
  part_code_mapping.csv           supplier-switch mapping (new code -> legacy code), deliberately incomplete
  quality_gate_experiment.csv.gz  the A/B pilot of the "Quality Gate" initiative (Jan-Mar 2026)
  _ground_truth.json              true simulated effects (used ONLY to validate estimators at the end)

Deliberate data-quality problems (handled in src/cleaning.py):
  1. Part codes change format after the supplier switch on 2025-10-01 (BSH-EL-0042 -> SPXEL042N),
     with inconsistent case / whitespace and a mapping table that misses some codes.
  2. Warranty claims with missing failure codes (worse after the supplier switch).
  3. Odometer readings that go backwards (digit drops, transpositions, cluster resets).
  4. Duplicate job-card rows from a DMS sync issue.

Run:  python src/generate_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261208
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2026-10-31")
DDP_LAUNCH = pd.Timestamp("2026-07-01")
SUPPLIER_SWITCH = pd.Timestamp("2025-10-01")
N_VEHICLES = 72_000


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------------------
# 1. Dealers
# --------------------------------------------------------------------------------------
dealer_names = [
    # Noida (treated region)
    "Noida Sector 18", "Noida Sector 62", "Noida Sector 63", "Noida Sector 135",
    "Noida Sector 50", "Noida Sector 76", "Noida Sector 104", "Noida Sector 16A",
    "Noida Sector 142",
    # Ghaziabad / Greater Noida (control region)
    "Ghaziabad Indirapuram", "Ghaziabad Vaishali", "Ghaziabad Raj Nagar Extn",
    "Ghaziabad Kaushambi", "Ghaziabad Vasundhara", "Greater Noida Knowledge Park",
    "Greater Noida Pari Chowk", "Greater Noida Alpha 1", "Ghaziabad Crossings Republik",
]
dealers = pd.DataFrame({
    "dealer_id": [f"D{i:02d}" for i in range(1, 19)],
    "dealer_name": dealer_names,
    "region": ["Noida"] * 9 + ["Ghaziabad-GreaterNoida"] * 9,
    "size_weight": rng.uniform(0.7, 1.35, 18).round(3),
    "workshop_bays": rng.integers(10, 26, 18),
})
dealers.to_csv(OUT / "dealers.csv", index=False)
dealer_eff = dict(zip(dealers.dealer_id, rng.normal(0, 0.12, 18)))
is_noida = dict(zip(dealers.dealer_id, dealers.region.eq("Noida")))

# --------------------------------------------------------------------------------------
# 2. Vehicle sales
# --------------------------------------------------------------------------------------
catalog = {
    "Maruti Suzuki": [("Swift", "Petrol", 7.2), ("Baleno", "Petrol", 7.9), ("Brezza", "Petrol", 10.5),
                      ("Ertiga", "CNG", 10.9), ("Dzire", "CNG", 7.5)],
    "Hyundai": [("Creta", "Diesel", 14.8), ("i20", "Petrol", 8.6), ("Venue", "Petrol", 10.2),
                ("Verna", "Petrol", 13.4)],
    "Tata": [("Nexon", "Petrol", 10.4), ("Punch", "Petrol", 7.4), ("Harrier", "Diesel", 19.9),
             ("Nexon EV", "EV", 15.5), ("Tiago EV", "EV", 9.9)],
    "Mahindra": [("XUV700", "Diesel", 21.5), ("Scorpio-N", "Diesel", 18.6), ("Thar", "Diesel", 15.9),
                 ("XUV400", "EV", 17.2)],
    "Kia": [("Seltos", "Petrol", 14.2), ("Sonet", "Diesel", 10.8), ("Carens", "Petrol", 13.1)],
    "Toyota": [("Innova Hycross", "Petrol", 24.9), ("Glanza", "Petrol", 8.2), ("Fortuner", "Diesel", 39.5)],
    "Honda": [("City", "Petrol", 13.6), ("Amaze", "Petrol", 8.1), ("Elevate", "Petrol", 13.9)],
}
brand_share = {"Maruti Suzuki": .30, "Hyundai": .18, "Tata": .16, "Mahindra": .12,
               "Kia": .09, "Toyota": .08, "Honda": .07}
model_rows = [(b, m, f, p) for b, ms in catalog.items() for (m, f, p) in ms]
model_df = pd.DataFrame(model_rows, columns=["brand", "model", "fuel_type", "base_price_lakh"])
model_df["w"] = model_df.brand.map(brand_share) / model_df.groupby("brand").brand.transform("count")
# EVs are newer -> appear mostly in later sale years
model_idx = rng.choice(len(model_df), N_VEHICLES, p=(model_df.w / model_df.w.sum()).values)
veh = model_df.iloc[model_idx].reset_index(drop=True).drop(columns="w")

# sale dates 2016-01 .. 2026-09, skewed to recent years
span_days = (pd.Timestamp("2026-09-30") - pd.Timestamp("2016-01-01")).days
u = rng.beta(1.6, 1.0, N_VEHICLES)
sale_date = pd.Timestamp("2016-01-01") + pd.to_timedelta((u * span_days).astype(int), unit="D")
# EVs: force sale date >= 2020
ev = veh.fuel_type.eq("EV").values
ev_span = (pd.Timestamp("2026-09-30") - pd.Timestamp("2020-06-01")).days
sale_date = np.where(ev, pd.Timestamp("2020-06-01") + pd.to_timedelta(
    (rng.beta(2.0, 1.0, N_VEHICLES) * ev_span).astype(int), unit="D"), sale_date)
veh["sale_date"] = pd.to_datetime(sale_date)
veh["vehicle_id"] = [f"VIN{n:07d}" for n in rng.permutation(np.arange(1_000_000, 1_000_000 + N_VEHICLES))]
veh["sale_id"] = [f"S{n:06d}" for n in range(1, N_VEHICLES + 1)]
veh["dealer_id"] = rng.choice(dealers.dealer_id, N_VEHICLES, p=(dealers.size_weight / dealers.size_weight.sum()).values)
veh["customer_type"] = rng.choice(["Individual", "Fleet/Corporate"], N_VEHICLES, p=[0.9, 0.1])
yrs_since_2016 = (veh.sale_date - pd.Timestamp("2016-01-01")).dt.days / 365
veh["ex_showroom_price_inr"] = (veh.base_price_lakh * 1e5 * (1.045 ** (yrs_since_2016 - 10))
                                * rng.uniform(0.9, 1.2, N_VEHICLES)).round(-2)
veh["discount_inr"] = (veh.ex_showroom_price_inr * rng.beta(2, 30, N_VEHICLES)).round(-2)
veh["financed"] = rng.random(N_VEHICLES) < 0.62
veh["sales_exec_id"] = [f"SE{n:03d}" for n in rng.integers(1, 140, N_VEHICLES)]
km_rate = np.clip(rng.normal(11_000, 3_500, N_VEHICLES), 3_000, 30_000)
km_rate = np.where(veh.customer_type.eq("Fleet/Corporate"), km_rate * 2.6, km_rate)
veh["_km_per_year"] = km_rate
veh["_frailty"] = rng.normal(0, 0.6, N_VEHICLES)  # latent "problem car" propensity

sales_out = veh[["sale_id", "vehicle_id", "dealer_id", "sale_date", "brand", "model", "fuel_type",
                 "customer_type", "ex_showroom_price_inr", "discount_inr", "financed", "sales_exec_id"]]
sales_out = sales_out.sort_values("sale_date")
sales_out.to_csv(OUT / "vehicle_sales.csv.gz", index=False, compression="gzip")
print(f"vehicle_sales: {len(sales_out):,}")

# --------------------------------------------------------------------------------------
# 3. Service job cards
# --------------------------------------------------------------------------------------
win_start = np.maximum(veh.sale_date.values, np.datetime64(START))
win_days = (np.datetime64(END) - win_start).astype("timedelta64[D]").astype(int)
win_days = np.clip(win_days, 0, None)
lam = rng.gamma(6, 2.55 / 6, N_VEHICLES) * np.where(veh.customer_type.eq("Fleet/Corporate"), 1.8, 1.0)
n_vis = rng.poisson(lam * win_days / 365)
vi = np.repeat(np.arange(N_VEHICLES), n_vis)
offs = (rng.random(len(vi)) * np.repeat(win_days, n_vis)).astype(int)
vdate = np.repeat(win_start, n_vis) + offs.astype("timedelta64[D]")

jc = pd.DataFrame({"vi": vi, "open_date": pd.to_datetime(vdate)})
jc["vehicle_id"] = veh.vehicle_id.values[vi]
jc["brand"] = veh.brand.values[vi]
jc["fuel_type"] = veh.fuel_type.values[vi]
home = veh.dealer_id.values[vi]
r = rng.random(len(jc))
same_region_other = np.array([rng.choice(dealers.dealer_id[dealers.region == dealers.region[int(h[1:]) - 1]])
                              for h in home[r > 0.85]]) if (r > 0.85).any() else []
dealer_col = home.copy()
dealer_col[r > 0.85] = same_region_other
far = r > 0.975
dealer_col[far] = rng.choice(dealers.dealer_id, far.sum())
jc["dealer_id"] = dealer_col
jc["generation"] = 0


def assign_types(df):
    age = (df.open_date - veh.sale_date.values[df.vi]).dt.days.values / 365
    in_war = age < 3
    r = rng.random(len(df))
    st = np.where(in_war,
                  np.select([r < .50, r < .78, r < .85], ["Periodic Service", "Running Repair", "Accident Repair"],
                            "Warranty Repair"),
                  np.select([r < .45, r < .90], ["Periodic Service", "Running Repair"], "Accident Repair"))
    return st


jc["service_type"] = assign_types(jc)

cats_ice = ["Engine", "AC/Cooling", "Electrical", "Brakes", "Suspension", "Transmission", "Body/Trim"]
p_ice = np.array([.15, .17, .20, .15, .13, .08, .12])
cats_ev = ["Battery/HV", "AC/Cooling", "Electrical", "Brakes", "Suspension", "Body/Trim"]
p_ev = np.array([.20, .15, .30, .13, .12, .10])


def assign_category(df):
    out = np.empty(len(df), dtype=object)
    m = df.open_date.dt.month.values
    for is_ev, cats, p in [(True, cats_ev, p_ev), (False, cats_ice, p_ice)]:
        sel = (df.fuel_type.values == "EV") == is_ev
        # summer bump for AC complaints
        pp = np.tile(p, (sel.sum(), 1))
        ac = cats.index("AC/Cooling")
        pp[:, ac] *= np.where(np.isin(m[sel], [4, 5, 6]), 1.8, 1.0)
        pp /= pp.sum(1, keepdims=True)
        cum = pp.cumsum(1)
        idx = (rng.random(sel.sum())[:, None] > cum).sum(1)
        out[sel] = np.array(cats)[np.minimum(idx, len(cats) - 1)]
    out = np.where(df.service_type.values == "Periodic Service", "Periodic Maintenance", out)
    out = np.where(df.service_type.values == "Accident Repair", "Body/Trim", out)
    return out


jc["complaint_category"] = assign_category(jc)

season = {1: 0.0, 2: 0.0, 3: 0.05, 4: 0.20, 5: 0.30, 6: 0.25, 7: 0.05, 8: 0.0, 9: -0.05, 10: -0.05, 11: -0.05, 12: 0.0}
cat_eff = {"Engine": .10, "AC/Cooling": .15, "Electrical": .25, "Brakes": -.10, "Suspension": 0.0,
           "Transmission": .20, "Body/Trim": -.30, "Battery/HV": .30, "Periodic Maintenance": 0.0}
months = pd.period_range(START, END, freq="M")
month_shock = dict(zip(months, rng.normal(0, 0.04, len(months))))
dm_shock = {(d, m): s for d in dealers.dealer_id for m, s in zip(months, rng.normal(0, 0.06, len(months)))}


def repeat_logit(df, treated_on=True):
    age = (df.open_date - veh.sale_date.values[df.vi]).dt.days.values / 365
    mon = df.open_date.dt.month.values
    per = df.open_date.dt.to_period("M")
    noida = df.dealer_id.map(is_noida).values
    post = df.open_date.values >= np.datetime64(DDP_LAUNCH)
    cat = df.complaint_category.values
    yrs = (df.open_date - START).dt.days.values / 365
    lg = (np.log(0.10 / 0.90)
          + df.dealer_id.map(dealer_eff).values
          + veh._frailty.values[df.vi]
          + 0.06 * np.clip(age, 0, 12)
          + pd.Series(cat).map(cat_eff).values
          + np.where(df.fuel_type.values == "Diesel", 0.10, 0) + np.where(df.fuel_type.values == "EV", 0.10, 0)
          + pd.Series(mon).map(season).values
          + per.map(month_shock).values
          + np.array([dm_shock[(d, p)] for d, p in zip(df.dealer_id.values, per)])
          - 0.03 * yrs
          + 0.08 * noida)
    # ---- DDP treatment effect (true, heterogeneous) ----
    tau = (-0.06
           - 0.10 * np.isin(cat, ["Electrical", "AC/Cooling", "Engine"])
           - 0.012 * np.clip(age, 0, 12))
    tau = np.where(df.fuel_type.values == "EV", +0.12, tau)   # protocol not adapted to EVs -> worse
    tau = np.where(cat == "Body/Trim", 0.0, tau)
    if treated_on:
        lg = lg + tau * (noida & post)
    return lg


repair_types = ["Running Repair", "Warranty Repair"]
frames = [jc]
cur = jc
true_att_rows = []
for gen in range(1, 4):
    rep = cur[cur.service_type.isin(repair_types)].copy()
    lg1 = repeat_logit(rep, True)
    lg0 = repeat_logit(rep, False)
    p1, p0 = expit(lg1), expit(lg0)
    if gen == 1:
        affected = rep.dealer_id.map(is_noida).values & (rep.open_date.values >= np.datetime64(DDP_LAUNCH)) \
                   & (rep.open_date.values < np.datetime64("2026-10-01"))
        true_att_rows.append(pd.DataFrame({"p1": p1[affected], "p0": p0[affected],
                                           "cat": rep.complaint_category.values[affected],
                                           "fuel": rep.fuel_type.values[affected]}))
    hit = rng.random(len(rep)) < p1 * (0.85 if gen > 1 else 1.0)
    cb = rep[hit].copy()
    cb["open_date"] = cb.open_date + pd.to_timedelta(rng.integers(2, 31, len(cb)), unit="D")
    cb = cb[cb.open_date <= END]
    move = rng.random(len(cb)) < 0.08
    cb.loc[move, "dealer_id"] = rng.choice(dealers.dealer_id, move.sum())
    cb["generation"] = gen
    frames.append(cb)
    cur = cb

jc = pd.concat(frames, ignore_index=True).sort_values(["open_date"]).reset_index(drop=True)
gt = pd.concat(true_att_rows)
true_att_pp = float((gt.p1 - gt.p0).mean() * 100)

# ---- timing, odometer ----
jc["open_date"] = jc.open_date + pd.to_timedelta(rng.integers(8 * 60, 18 * 60, len(jc)), unit="m")
tat_h = rng.gamma(3.0, 2.2, len(jc)) + np.where(jc.service_type.eq("Accident Repair"), 48, 0)
noida_post = jc.dealer_id.map(is_noida).values & (jc.open_date.values >= np.datetime64(DDP_LAUNCH))
tat_h = tat_h + np.where(noida_post & jc.service_type.isin(repair_types).values, 0.6, 0)
jc["close_date"] = jc.open_date + pd.to_timedelta((tat_h * 60).astype(int), unit="m")
days_since_sale = (jc.open_date - veh.sale_date.values[jc.vi]).dt.days.values
jc["odometer_km"] = np.maximum(50, days_since_sale / 365 * veh._km_per_year.values[jc.vi] + rng.normal(0, 30, len(jc))).round()

# ---- money ----
base_amt = jc.service_type.map({"Periodic Service": 4_300, "Running Repair": 7_600,
                                "Accident Repair": 23_000, "Warranty Repair": 900}).values
brand_mult = jc.brand.map({"Maruti Suzuki": .85, "Hyundai": .98, "Tata": .95, "Mahindra": 1.08,
                           "Kia": 1.0, "Toyota": 1.25, "Honda": 1.05}).values
infl = 1.06 ** ((jc.open_date - START).dt.days.values / 365)
age_y = days_since_sale / 365
amt = base_amt * brand_mult * infl * (1 + 0.03 * np.clip(age_y, 0, 12)) * rng.lognormal(0, 0.45, len(jc))
amt = np.where(jc.generation.values > 0, amt * 0.45, amt)  # comebacks are often goodwill / partial
amt = np.where(noida_post & jc.service_type.isin(repair_types).values, amt * 1.035, amt)  # DDP diagnostic charge
labour_share = np.clip(rng.normal(0.38, 0.08, len(jc)), 0.15, 0.7)
jc["labour_amount_inr"] = (amt * labour_share).round(0)
jc["parts_amount_inr"] = (amt * (1 - labour_share)).round(0)
jc["total_amount_inr"] = jc.labour_amount_inr + jc.parts_amount_inr

# ---- part codes & supplier switch ----
abbr = {"Engine": "EN", "AC/Cooling": "AC", "Electrical": "EL", "Brakes": "BR", "Suspension": "SU",
        "Transmission": "TR", "Body/Trim": "BT", "Battery/HV": "HV", "Periodic Maintenance": "PM"}
part_num = rng.integers(1, 40, len(jc))
jc_abbr = jc.complaint_category.map(abbr).values
legacy = np.char.add(np.char.add("BSH-", jc_abbr.astype(str)), np.char.add("-", np.char.zfill(part_num.astype(str), 4)))
legacy = np.where(jc_abbr == "PM", np.char.add("PMK-", np.char.zfill(part_num.astype(str), 3)), legacy)
switched_family = (part_num % 10) < 7  # 70% of part families moved to the new supplier
after = jc.open_date.values >= np.datetime64(SUPPLIER_SWITCH)
newcode = np.char.add(np.char.add("SPX", jc_abbr.astype(str)), np.char.add(np.char.zfill(part_num.astype(str), 3), "N"))
use_new = after & switched_family & (jc_abbr != "PM")
pc = np.where(use_new, newcode, legacy).astype(object)
messy = use_new & (rng.random(len(jc)) < 0.08)
pc[messy] = np.char.lower(pc[messy].astype(str))
trail = use_new & (rng.random(len(jc)) < 0.05)
pc[trail] = np.char.add(pc[trail].astype(str), "  ")
jc["part_code"] = pc

all_new = sorted({f"SPX{a}{n:03d}N" for a in abbr.values() if a != "PM" for n in range(1, 40) if n % 10 < 7})
mapping = pd.DataFrame({"new_part_code": all_new})
mapping["legacy_part_code"] = mapping.new_part_code.str.replace(r"SPX(\w\w)(\d{3})N", lambda m: f"BSH-{m.group(1)}-0{m.group(2)}", regex=True)
mapping["supplier"] = "Spectrax Components Pvt Ltd"
mapping["effective_from"] = SUPPLIER_SWITCH.date()
mapping = mapping.sample(frac=0.93, random_state=1).sort_values("new_part_code")  # 7% of codes missing from map
mapping.to_csv(OUT / "part_code_mapping.csv", index=False)

# ---- ids, misc ----
jc["job_card_id"] = [f"JC{n:07d}" for n in range(1, len(jc) + 1)]
jc["technician_id"] = [f"T{d[1:]}{n:02d}" for d, n in zip(jc.dealer_id, rng.integers(1, 16, len(jc)))]
jc.loc[rng.random(len(jc)) < 0.02, "technician_id"] = np.nan
jc["customer_complaint_text"] = jc.complaint_category.map({
    "Engine": "engine noise / check light", "AC/Cooling": "AC not cooling", "Electrical": "electrical fault",
    "Brakes": "brake noise", "Suspension": "suspension noise", "Transmission": "gear shift issue",
    "Body/Trim": "body / trim damage", "Battery/HV": "range drop / HV warning",
    "Periodic Maintenance": "scheduled service"})

# ---- odometer errors (backwards readings) ----
n_err = int(0.012 * len(jc))
err_idx = rng.choice(len(jc), n_err, replace=False)
etype = rng.choice(["digit_drop", "transpose", "reset"], n_err, p=[.5, .3, .2])
od = jc.odometer_km.values.copy()
for i, t in zip(err_idx, etype):
    v = int(od[i])
    if v < 1000:
        continue
    if t == "digit_drop":
        od[i] = v // 10
    elif t == "transpose":
        s = str(v)
        od[i] = int(s[1] + s[0] + s[2:]) if s[1] != "0" else v // 10
    else:
        od[i] = rng.integers(0, 900)
jc["odometer_km"] = od

warranty_mask = jc.service_type.eq("Warranty Repair").values | ((rng.random(len(jc)) < 0.012) & (age_y < 5))

cols = ["job_card_id", "vehicle_id", "dealer_id", "open_date", "close_date", "service_type", "complaint_category",
        "customer_complaint_text", "part_code", "odometer_km", "labour_amount_inr", "parts_amount_inr",
        "total_amount_inr", "technician_id"]
jc_out = jc[cols].copy()
dups = jc_out.sample(frac=0.004, random_state=7)
jc_out = pd.concat([jc_out, dups]).sort_values(["open_date", "job_card_id"])
jc_out.to_csv(OUT / "service_job_cards.csv.gz", index=False, compression="gzip")
print(f"service_job_cards: {len(jc_out):,}")

# --------------------------------------------------------------------------------------
# 4. Warranty claims
# --------------------------------------------------------------------------------------
wc = jc[warranty_mask].copy()
fail_codes = {a: [f"F{a}{k:02d}" for k in range(1, 7)] for a in abbr.values()}
wc["failure_code"] = [fail_codes[a][min(int(rng.exponential(1.5)), 5)] for a in wc.complaint_category.map(abbr)]
after_w = wc.open_date.values >= np.datetime64(SUPPLIER_SWITCH)
miss = rng.random(len(wc)) < np.where(after_w, 0.15, 0.05)
wc.loc[miss, "failure_code"] = np.nan
wc["claim_id"] = [f"WC{n:06d}" for n in range(1, len(wc) + 1)]
wc["claim_date"] = (wc.close_date + pd.to_timedelta(rng.integers(0, 6, len(wc)), unit="D")).dt.date
wc["claim_amount_inr"] = (rng.lognormal(np.log(8_500), 0.6, len(wc)) * infl[warranty_mask]).round(0)
wc["claim_status"] = rng.choice(["Approved", "Rejected", "Pending"], len(wc), p=[.82, .10, .08])
wc["claim_type"] = np.where(wc.service_type.eq("Warranty Repair"), "Standard Warranty", "Goodwill/Campaign")
wc_out = wc[["claim_id", "job_card_id", "vehicle_id", "dealer_id", "claim_date", "claim_type", "part_code",
             "failure_code", "claim_amount_inr", "claim_status"]]
wc_out.to_csv(OUT / "warranty_claims.csv.gz", index=False, compression="gzip")
print(f"warranty_claims: {len(wc_out):,}")

# --------------------------------------------------------------------------------------
# 5. Quality Gate A/B pilot (vehicle-level randomisation, 2026-01-12 .. 2026-03-08, 8 weeks)
# --------------------------------------------------------------------------------------
EXP_START = pd.Timestamp("2026-01-12")
n_exp = 11_600
ev_idx = rng.choice(np.where(veh.sale_date < EXP_START)[0], n_exp, replace=False)
ex = pd.DataFrame({"vehicle_id": veh.vehicle_id.values[ev_idx], "brand": veh.brand.values[ev_idx],
                   "fuel_type": veh.fuel_type.values[ev_idx]})
ex["dealer_id"] = veh.dealer_id.values[ev_idx]
ex["region"] = ex.dealer_id.map(dict(zip(dealers.dealer_id, dealers.region)))
ex["assignment_date"] = EXP_START + pd.to_timedelta(rng.integers(0, 56, n_exp), unit="D")
ex["week"] = ((ex.assignment_date - EXP_START).dt.days // 7 + 1).astype(int)
ex["vehicle_age_yrs"] = ((ex.assignment_date - veh.sale_date.values[ev_idx]).dt.days / 365).round(2)
ex["odometer_km"] = (ex.vehicle_age_yrs * veh._km_per_year.values[ev_idx]).round(-1)
ex["complaint_category"] = [rng.choice(cats_ev if f == "EV" else cats_ice, p=(p_ev if f == "EV" else p_ice))
                            for f in ex.fuel_type]
fr = veh._frailty.values[ev_idx]
ex["pre_visits_12m"] = rng.poisson(3.4, n_exp) + 1
p_pre = expit(np.log(.10 / .90) + 1.6 * fr + 0.05 * ex.vehicle_age_yrs.clip(0, 12))
ex["pre_repeat_repairs_12m"] = rng.binomial(ex.pre_visits_12m, p_pre)
cust_spend = rng.lognormal(np.log(7_000), 0.45, n_exp) * (1 + 0.03 * ex.vehicle_age_yrs.clip(0, 12))
ex["pre_avg_revenue_12m"] = (cust_spend * rng.lognormal(0, 0.25, n_exp)).round(0)

ex["variant"] = np.where(rng.random(n_exp) < 0.5, "treatment", "control")
T = ex.variant.eq("treatment").values
age = ex.vehicle_age_yrs.values
cat = ex.complaint_category.values
lg = (np.log(.085 / .915) + 1.6 * fr + 0.06 * np.clip(age, 0, 12)
      + pd.Series(cat).map(cat_eff).values + ex.dealer_id.map(dealer_eff).values)
tau_q = np.select([age >= 7, age >= 3], [-0.30, -0.17], -0.04)
tau_q = tau_q - 0.06 * np.isin(cat, ["Electrical", "AC/Cooling"])
tau_q = np.where(ex.fuel_type.values == "EV", 0.0, tau_q)
p0e, p1e = expit(lg), expit(lg + tau_q)
ex["repeat_repair_30d"] = (rng.random(n_exp) < np.where(T, p1e, p0e)).astype(int)
true_exp_ate_pp = float((p1e - p0e).mean() * 100)
ex["revenue_inr"] = (cust_spend * rng.lognormal(0, 0.30, n_exp) * np.where(T, 1.015, 1.0)).round(0)
ex["turnaround_hrs"] = (rng.gamma(3.2, 2.0, n_exp) + np.where(T, 0.40, 0)).round(2)
ex["warranty_claim_30d"] = (rng.random(n_exp) < np.where(T, 0.037, 0.040)).astype(int)
cs = np.clip(np.round(rng.normal(4.05 + np.where(T, 0.03, 0) - 0.6 * ex.repeat_repair_30d, 0.8)), 1, 5)
cs = np.where(rng.random(n_exp) < 0.42, np.nan, cs)
ex["csat_score"] = cs

# SRM bug: dealers D07-D09 share a CRM instance whose sync failed from week 2 onward,
# silently dropping ~70% of treatment-arm records (treatment jobs had an extra checklist form that timed out)
bug = (ex.dealer_id.isin(["D07", "D08", "D09"]) & ex.week.between(2, 8) & ex.variant.eq("treatment")).values \
      & (rng.random(n_exp) < 0.70)
ex = ex[~bug].copy()
ex.insert(0, "exp_unit_id", [f"QG{n:05d}" for n in range(1, len(ex) + 1)])
ex.to_csv(OUT / "quality_gate_experiment.csv.gz", index=False, compression="gzip")
print(f"quality_gate_experiment: {len(ex):,}  (dropped by injected SRM bug: {bug.sum()})")

total = len(sales_out) + len(jc_out) + len(wc_out) + len(ex) + len(mapping) + len(dealers)
print(f"TOTAL ROWS: {total:,}")

json.dump({
    "seed": SEED,
    "ddp_true_att_repeat_rate_pp": round(true_att_pp, 3),
    "quality_gate_true_ate_repeat_rate_pp": round(true_exp_ate_pp, 3),
    "quality_gate_true_revenue_lift_pct": 1.5,
    "quality_gate_true_tat_lift_hrs": 0.40,
    "srm_bug_records_dropped": int(bug.sum()),
    "note": "Ground truth is known only because the data is simulated. Used to validate estimators, never to tune them.",
}, open(OUT / "_ground_truth.json", "w"), indent=2)
print(open(OUT / "_ground_truth.json").read())
