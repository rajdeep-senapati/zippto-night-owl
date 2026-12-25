"""Core data loading, cleaning, unit economics, experiment, and forecast engine
for the Zippto Night Owl Streamlit dashboard.

Works out of the box locally (reads from ./data) and on Streamlit Community Cloud
(automatically downloads and caches the official dataset zip when ./data is absent).
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_DATASET_URL = (
    "https://d2ufls9ug2ki79.cloudfront.net/uploaded/"
    "1797833337810-zippto_night_owl_v1.1.zip"
)
LAUNCH_DATE_STR = "2026-09-28"
LAUNCH_TS = pd.Timestamp(LAUNCH_DATE_STR)
NIGHT_LAST_OPERATING_DATE = pd.Timestamp("2026-11-22").date()

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

HOUR_BAND_ORDER = [
    "00:00–01:00 (Night)",
    "01:00–02:00 (Night)",
    "02:00–03:00 (Night)",
    "03:00–04:00 (Night)",
    "06:00–12:00 (Morning)",
    "12:00–17:00 (Afternoon)",
    "17:00–22:00 (Evening Peak)",
    "22:00–24:00 (Late Evening)",
]

REQUIRED_FILES = [
    "orders.csv",
    "customers.csv",
    "stores.csv",
    "riders.csv",
    "experiment_assignment.csv",
    "cost_rider_by_hour.csv",
    "cost_sheet.json",
]


def resolve_data_dir(dataset_url: str = DEFAULT_DATASET_URL) -> Path:
    """Return local ./data path if present, otherwise download & extract to cache."""
    local_dir = Path(__file__).resolve().parent / "data"
    if all((local_dir / f).exists() for f in REQUIRED_FILES):
        return local_dir

    cache_dir = Path(tempfile.gettempdir()) / "zippto_night_owl_data_cache"
    if all((cache_dir / f).exists() for f in REQUIRED_FILES):
        return cache_dir

    # Check nested folder inside previously extracted cache
    for sub in cache_dir.rglob("orders.csv") if cache_dir.exists() else []:
        if all((sub.parent / f).exists() for f in REQUIRED_FILES):
            return sub.parent

    cache_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        dataset_url, headers={"User-Agent": "ZipptoNightOwlDashboard/1.0"}
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        zf.extractall(cache_dir)

    for candidate in cache_dir.rglob("orders.csv"):
        if all((candidate.parent / f).exists() for f in REQUIRED_FILES):
            return candidate.parent

    raise FileNotFoundError(
        "Dataset files could not be located after extraction. "
        "Please place the dataset in ./data or configure DATA_URL in Streamlit secrets."
    )


def _assign_hour_band(hour: pd.Series) -> pd.Series:
    conds = [
        hour == 0,
        hour == 1,
        hour == 2,
        hour == 3,
        (hour >= 6) & (hour < 12),
        (hour >= 12) & (hour < 17),
        (hour >= 17) & (hour < 22),
        hour >= 22,
    ]
    choices = HOUR_BAND_ORDER
    return pd.Series(
        np.select(conds, choices, default="04:00–06:00 (Closed)"),
        index=hour.index,
    )


def _week_label(iso_week: pd.Series) -> pd.Series:
    return "W" + iso_week.astype(int).astype(str).str.zfill(2)


def load_and_prepare(dataset_url: str = DEFAULT_DATASET_URL) -> dict[str, Any]:
    """Load raw CSV/JSON files, run full M1 cleaning pipeline, and return artifacts."""
    data_dir = resolve_data_dir(dataset_url)

    with open(data_dir / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_cfg = json.load(f)

    orders_raw = pd.read_csv(data_dir / "orders.csv", low_memory=False)
    customers = pd.read_csv(data_dir / "customers.csv")
    stores = pd.read_csv(data_dir / "stores.csv")
    riders = pd.read_csv(data_dir / "riders.csv")
    exp_assign = pd.read_csv(data_dir / "experiment_assignment.csv")
    rider_costs = pd.read_csv(data_dir / "cost_rider_by_hour.csv")

    # ── M1: Raw audit counts ─────────────────────────────────────────────────
    raw_row_count = int(len(orders_raw))
    raw_exact_dups = int(orders_raw.duplicated().sum())
    raw_key_dups = int(orders_raw.duplicated(subset=["order_id", "status"]).sum())
    raw_utc_rows = int((orders_raw["source_system"] == "legacy_pos").sum())
    raw_utc_z_rows = int(orders_raw["created_at"].str.endswith("Z", na=False).sum())
    raw_test_rows = int(orders_raw["is_test"].sum())
    raw_status_counts = orders_raw["status"].value_counts().to_dict()
    raw_city_counts = (
        orders_raw["city"]
        .value_counts()
        .rename_axis("raw_city")
        .reset_index(name="raw_rows")
    )
    raw_city_counts["canonical_city"] = (
        raw_city_counts["raw_city"].str.strip().str.lower().map(CITY_MAP)
    )
    raw_city_counts["is_variant"] = (
        raw_city_counts["raw_city"] != raw_city_counts["canonical_city"]
    )
    raw_non_canonical_cities = int(
        raw_city_counts.loc[raw_city_counts["is_variant"], "raw_rows"].sum()
    )

    # ── Parse UTC vs IST timestamps ──────────────────────────────────────────
    df = orders_raw.copy()
    is_utc = df["source_system"] == "legacy_pos"
    df["created_at_ist"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    df.loc[is_utc, "created_at_ist"] = (
        pd.to_datetime(df.loc[is_utc, "created_at"], utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    df.loc[~is_utc, "created_at_ist"] = pd.to_datetime(df.loc[~is_utc, "created_at"])

    # Measure naive vs IST midnight-window misclassification on raw rows
    naive_hour = pd.to_datetime(
        df["created_at"].str.replace("Z", "", regex=False), format="mixed"
    ).dt.hour
    ist_hour = df["created_at_ist"].dt.hour
    shifted_into_night_raw = int(((naive_hour >= 4) & (ist_hour < 4)).sum())
    shifted_out_of_night_raw = int(((naive_hour < 4) & (ist_hour >= 4)).sum())

    # Standardize city spellings
    df["city_clean"] = df["city"].str.strip().str.lower().map(CITY_MAP)
    unmapped_cities = int(df["city_clean"].isna().sum())

    # Deduplicate (keep 'app' over 'legacy_pos' when duplicated)
    before_dedup = len(df)
    df = df.sort_values(["order_id", "status", "source_system"])
    df = df.drop_duplicates(subset=["order_id", "status"], keep="first")
    duplicates_removed = int(before_dedup - len(df))

    # Drop test orders
    before_test = len(df)
    df = df[~df["is_test"]].copy()
    test_orders_removed = int(before_test - len(df))

    # Feature engineering
    df["hour_ist"] = df["created_at_ist"].dt.hour.astype(int)
    df["date_ist"] = df["created_at_ist"].dt.date
    df["iso_week"] = df["created_at_ist"].dt.isocalendar().week.astype(int)
    df["week_label"] = _week_label(df["iso_week"])
    df["is_night"] = df["hour_ist"] < 4
    df["window"] = np.where(df["is_night"], "Night (00:00–04:00)", "Day (06:00–24:00)")
    df["since_launch"] = df["created_at_ist"] >= LAUNCH_TS
    df["period"] = np.where(df["since_launch"], "Since Launch (W40–W47)", "Pre-Launch (W32–W39)")
    df["is_on_time"] = df["delivered_minutes"] <= df["promised_minutes"]
    df["hour_band"] = _assign_hour_band(df["hour_ist"])
    df["day_of_week"] = df["created_at_ist"].dt.day_name()

    # Split statuses
    delivered = df[df["status"] == "DELIVERED"].copy()
    refunded = df[df["status"] == "REFUNDED"].copy()
    cancelled = df[df["status"] == "CANCELLED"].copy()

    # Refund matching (-R suffix!)
    naive_refund_overlap = int(refunded["order_id"].isin(delivered["order_id"]).sum())
    refunded["base_order_id"] = refunded["order_id"].str.replace("-R", "", regex=False)
    refund_by_order = (
        refunded.groupby("base_order_id")["gmv"].sum().abs().rename("refund_gmv")
    )
    refund_match_all = int(refunded["base_order_id"].isin(delivered["order_id"]).sum())
    refund_match_cancelled = int(
        refunded["base_order_id"].isin(cancelled["order_id"]).sum()
    )

    # Enrich delivered orders with refunds, rider cost, experiment group, store flag
    delivered = delivered.merge(
        refund_by_order, left_on="order_id", right_index=True, how="left"
    )
    delivered["refund_gmv"] = delivered["refund_gmv"].fillna(0.0)
    delivered["net_gmv"] = delivered["gmv"] - delivered["refund_gmv"]
    delivered["is_refunded"] = delivered["refund_gmv"] > 0

    delivered = delivered.merge(
        rider_costs.rename(columns={"hour": "hour_ist"}), on="hour_ist", how="left"
    )
    delivered = delivered.merge(
        exp_assign[["customer_id", "experiment_group"]], on="customer_id", how="left"
    )
    delivered = delivered.merge(
        stores[["store_id", "night_enabled"]], on="store_id", how="left"
    )

    # Economics (per cost_sheet.json)
    gm_rate = float(cost_cfg["gross_margin_on_goods"])
    pkg_cost = float(cost_cfg["packaging_cost_per_order"])
    store_night_cost_val = float(cost_cfg["night_store_cost_per_store_per_night_inr"])

    delivered["goods_margin"] = gm_rate * (delivered["gmv"] - delivered["discount"])
    delivered["net_revenue"] = delivered["goods_margin"] + delivered["delivery_fee"]
    delivered["packaging_cost"] = pkg_cost
    delivered["cm_before_store"] = (
        delivered["net_revenue"]
        - delivered["rider_cost_per_order"]
        - delivered["packaging_cost"]
    )

    # Clean audit table (M1)
    audit_steps = pd.DataFrame(
        [
            {
                "Step": "1. Raw orders.csv",
                "Rows In": raw_row_count,
                "Issue / Action": "Loaded raw order rows across 16 weeks (W32–W48)",
                "Affected": raw_row_count,
                "Rows Out": raw_row_count,
            },
            {
                "Step": "2. UTC → IST Conversion",
                "Rows In": raw_row_count,
                "Issue / Action": (
                    f"legacy_pos stamped in UTC ('Z'); shifting +05:30 moves "
                    f"{shifted_into_night_raw:,} rows into & {shifted_out_of_night_raw:,} out of Night"
                ),
                "Affected": raw_utc_rows,
                "Rows Out": raw_row_count,
            },
            {
                "Step": "3. City Standardization",
                "Rows In": raw_row_count,
                "Issue / Action": "Mapped 9 non-canonical variants (Bombay, Bangalore, BLR, Gurgaon, Hyd, lowercase)",
                "Affected": raw_non_canonical_cities,
                "Rows Out": raw_row_count,
            },
            {
                "Step": "4. Deduplicate (order_id, status)",
                "Rows In": before_dedup,
                "Issue / Action": (
                    f"Dropped {duplicates_removed:,} dup rows ({raw_exact_dups:,} exact + "
                    f"{duplicates_removed - raw_exact_dups:,} cross-system/spelling); kept 'app'"
                ),
                "Affected": duplicates_removed,
                "Rows Out": before_dedup - duplicates_removed,
            },
            {
                "Step": "5. Remove Test Orders",
                "Rows In": before_test,
                "Issue / Action": f"Dropped is_test = True ({raw_test_rows:,} raw, {test_orders_removed:,} post-dedup)",
                "Affected": test_orders_removed,
                "Rows Out": before_test - test_orders_removed,
            },
            {
                "Step": "6. Separate Statuses",
                "Rows In": len(df),
                "Issue / Action": (
                    f"Isolated {len(delivered):,} DELIVERED; {len(refunded):,} REFUNDED "
                    f"(negative rows with -R suffix); {len(cancelled):,} CANCELLED"
                ),
                "Affected": len(refunded) + len(cancelled),
                "Rows Out": len(delivered),
            },
            {
                "Step": "7. Link Refunds (-R suffix)",
                "Rows In": len(delivered),
                "Issue / Action": (
                    f"Stripped '-R' on order_id (naive match = {naive_refund_overlap}); "
                    f"matched {refund_match_all:,} / {len(refunded):,} refund rows"
                ),
                "Affected": refund_match_all,
                "Rows Out": len(delivered),
            },
        ]
    )

    # Full date x night-enabled store grid since launch (for dynamic zero-order store-nights)
    launch_dates = pd.date_range(
        LAUNCH_DATE_STR, NIGHT_LAST_OPERATING_DATE, freq="D"
    ).date
    night_stores = stores[stores["night_enabled"]].copy()
    store_night_grid = pd.MultiIndex.from_product(
        [night_stores["store_id"].tolist(), launch_dates],
        names=["store_id", "date_ist"],
    ).to_frame(index=False)
    store_night_grid = store_night_grid.merge(
        night_stores[["store_id", "city"]], on="store_id", how="left"
    )
    store_night_grid["iso_week"] = (
        pd.to_datetime(store_night_grid["date_ist"]).dt.isocalendar().week.astype(int)
    )
    store_night_grid["week_label"] = _week_label(store_night_grid["iso_week"])

    # Join actual night order counts to store-night grid
    night_post = delivered[delivered["since_launch"] & delivered["is_night"]]
    sn_actual = (
        night_post.groupby(["store_id", "date_ist"])
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            cm_before_store=("cm_before_store", "sum"),
        )
        .reset_index()
    )
    store_night_grid = store_night_grid.merge(
        sn_actual, on=["store_id", "date_ist"], how="left"
    )
    store_night_grid[["orders", "gmv", "cm_before_store"]] = store_night_grid[
        ["orders", "gmv", "cm_before_store"]
    ].fillna(0.0)
    store_night_grid["orders"] = store_night_grid["orders"].astype(int)
    store_night_grid["fixed_cost"] = store_night_cost_val
    store_night_grid["net_cm"] = (
        store_night_grid["cm_before_store"] - store_night_grid["fixed_cost"]
    )

    delivered["store_cost"] = allocate_costs(delivered, store_night_grid)
    audit_meta = {
        "raw_row_count": raw_row_count,
        "raw_exact_dups": raw_exact_dups,
        "raw_key_dups": raw_key_dups,
        "duplicates_removed": duplicates_removed,
        "raw_utc_rows": raw_utc_rows,
        "raw_utc_z_rows": raw_utc_z_rows,
        "raw_test_rows": raw_test_rows,
        "test_orders_removed": test_orders_removed,
        "raw_non_canonical_cities": raw_non_canonical_cities,
        "unmapped_cities": unmapped_cities,
        "shifted_into_night_raw": shifted_into_night_raw,
        "shifted_out_of_night_raw": shifted_out_of_night_raw,
        "clean_delivered_all": int(len(delivered)),
        "clean_delivered_since_launch": int(delivered["since_launch"].sum()),
        "clean_refunded_all": int(len(refunded)),
        "clean_cancelled_all": int(len(cancelled)),
        "naive_refund_overlap": naive_refund_overlap,
        "refund_match_all": refund_match_all,
        "refund_match_cancelled": refund_match_cancelled,
        "refund_match_since_launch": int(
            (delivered.loc[delivered["since_launch"], "refund_gmv"] > 0).sum()
        ),
        "raw_status_counts": raw_status_counts,
        "raw_city_counts": raw_city_counts,
        "num_night_stores": int(len(night_stores)),
        "num_launch_nights": int(len(launch_dates)),
        "total_store_nights": int(len(store_night_grid)),
        "zero_order_store_nights": int((store_night_grid["orders"] == 0).sum()),
        "total_night_store_cost": float(len(store_night_grid) * store_night_cost_val),
        "data_source": str(data_dir),
        "min_date_ist": str(delivered["date_ist"].min()),
        "max_date_ist": str(delivered["date_ist"].max()),
        "max_raw_date_ist": str(df["date_ist"].max()),
        "nov23_refund_rows": int(
            (df["date_ist"] == pd.Timestamp("2026-11-23").date()).sum()
        ),
        "raw_orders_sample": orders_raw.head(20).copy(),
        "cleaned_delivered_sample": delivered.head(20).copy(),
    }

    return {
        "delivered": delivered,
        "refunded": refunded,
        "cancelled": cancelled,
        "customers": customers,
        "stores": stores,
        "riders": riders,
        "exp_assign": exp_assign,
        "rider_costs": rider_costs,
        "cost_cfg": cost_cfg,
        "audit_steps": audit_steps,
        "audit_meta": audit_meta,
        "store_night_grid": store_night_grid,
    }


def allocate_costs(delivered, grid):
    """Allocate before filtering. Pool idle store costs within city/week."""
    keys = ["store_id", "date_ist"]
    mask = delivered["since_launch"] & delivered["is_night"]
    active = grid.loc[grid.orders > 0].copy()
    active["charge"] = active.fixed_cost / active.orders
    rates = active.set_index(keys)["charge"]
    night = delivered.loc[mask]
    charges = rates.reindex(pd.MultiIndex.from_frame(night[keys]))
    if charges.isna().any():
        raise ValueError("Night orders outside the enabled store calendar")
    allocated = pd.Series(charges.to_numpy(), index=night.index)
    # If an entire week was idle, pool that cost over the city's launch period.
    idle = grid.loc[grid.orders == 0]
    for (city, week), rows in idle.groupby(["city", "week_label"]):
        local = night.city_clean.eq(city)
        target = local & night.week_label.eq(week)
        if not target.any():
            target = local
        if not target.any():
            raise ValueError(f"No orders for cost allocation in {city}")
        allocated.loc[target] += rows.fixed_cost.sum() / target.sum()
    if not np.isclose(allocated.sum(), grid.fixed_cost.sum(), rtol=0, atol=0.01):
        raise ValueError("Allocated costs do not reconcile to the store calendar")
    return allocated.reindex(delivered.index, fill_value=0.0)


def economics_table(frame, keys):
    work = frame.assign(cm=frame.cm_before_store - frame.store_cost)
    amounts = ["gmv", "discount", "delivery_fee", "net_revenue",
               "rider_cost_per_order", "packaging_cost", "store_cost", "cm"]
    groups = work.groupby(keys, observed=True)
    report = groups[amounts].mean().rename(columns={"rider_cost_per_order": "rider_cost"})
    report.insert(0, "orders", groups.size())
    return report.reset_index().round(2)


def filter_delivered(
    delivered: pd.DataFrame,
    period: str = "Since Launch (W40–W47)",
    cities: list[str] | None = None,
    hour_bands: list[str] | None = None,
    weeks: list[str] | None = None,
    exp_groups: list[str] | None = None,
) -> pd.DataFrame:
    """Apply dashboard filters consistently."""
    f = delivered
    if period == "Since Launch (W40–W47)":
        f = f[f["since_launch"]]
    elif period == "Pre-Launch (W32–W39)":
        f = f[~f["since_launch"]]
    if cities is not None:
        f = f[f["city_clean"].isin(cities)]
    if hour_bands is not None:
        f = f[f["hour_band"].isin(hour_bands)]
    if weeks is not None:
        f = f[f["week_label"].isin(weeks)]
    if exp_groups is not None:
        f = f[f["experiment_group"].isin(exp_groups)]
    return f


def compute_kpis(
    df: pd.DataFrame,
    fixed_night_cost: float,
    apply_full_night_store_cost: bool = True,
) -> dict[str, float]:
    """Compute core KPI metrics for any filtered delivered dataframe."""
    n = len(df)
    if n == 0:
        return {
            "orders": 0,
            "night_orders": 0,
            "night_share_pct": 0.0,
            "gmv": 0.0,
            "refund_gmv": 0.0,
            "net_gmv": 0.0,
            "aov": 0.0,
            "on_time_pct": 0.0,
            "refund_rate_pct": 0.0,
            "repeat_rate_pct": 0.0,
            "night_repeat_rate_pct": 0.0,
            "net_revenue": 0.0,
            "rider_cost": 0.0,
            "packaging_cost": 0.0,
            "store_cost": 0.0,
            "cm_total": 0.0,
            "cm_per_order": 0.0,
            "cm_before_store_per_order": 0.0,
        }

    night_df = df[df["is_night"]]
    n_night = len(night_df)
    gmv = float(df["gmv"].sum())
    refund_gmv = float(df["refund_gmv"].sum())
    store_cost = fixed_night_cost if (apply_full_night_store_cost and n_night > 0) else 0.0
    cm_before_store = float(df["cm_before_store"].sum())
    cm_total = cm_before_store - store_cost

    cust_orders = df.groupby("customer_id")["order_id"].count()
    repeat_rate = float(100.0 * (cust_orders >= 2).mean()) if len(cust_orders) else 0.0

    if n_night > 0:
        night_cust = night_df.groupby("customer_id")["order_id"].count()
        night_repeat_rate = float(100.0 * (night_cust >= 2).mean())
    else:
        night_repeat_rate = 0.0

    return {
        "orders": int(n),
        "night_orders": int(n_night),
        "night_share_pct": float(100.0 * n_night / n),
        "gmv": gmv,
        "refund_gmv": refund_gmv,
        "net_gmv": gmv - refund_gmv,
        "aov": float(gmv / n),
        "on_time_pct": float(100.0 * df["is_on_time"].mean()),
        "refund_rate_pct": float(100.0 * refund_gmv / gmv) if gmv > 0 else 0.0,
        "repeat_rate_pct": repeat_rate,
        "night_repeat_rate_pct": night_repeat_rate,
        "net_revenue": float(df["net_revenue"].sum()),
        "rider_cost": float(df["rider_cost_per_order"].sum()),
        "packaging_cost": float(df["packaging_cost"].sum()),
        "store_cost": store_cost,
        "cm_total": cm_total,
        "cm_per_order": float(cm_total / n),
        "cm_before_store_per_order": float(cm_before_store / n),
    }


def compute_q1_to_q12(data: dict[str, Any]) -> pd.DataFrame:
    """Compute exact answers to all 12 competition questions with SQL queries."""
    d_all = data["delivered"]
    d = d_all[d_all["since_launch"]]
    day_d = d[~d["is_night"]]
    night_d = d[d["is_night"]]
    meta = data["audit_meta"]
    cfg = data["cost_cfg"]
    stores = data["stores"]
    exp = data["exp_assign"]

    # Q2 Net GMV by city ranked
    city_gmv = d.groupby("city_clean")["net_gmv"].sum().sort_values(ascending=False)
    q2_str = " | ".join(
        [f"{i+1}. {city}: ₹{val:,.2f}" for i, (city, val) in enumerate(city_gmv.items())]
    )

    # Q3 Night share
    q3_val = 100.0 * len(night_d) / len(d)

    # Q4 AOV
    q4_night = night_d["gmv"].mean()
    q4_day = day_d["gmv"].mean()

    # Q5 On-time %
    q5_night = 100.0 * night_d["is_on_time"].mean()
    q5_day = 100.0 * day_d["is_on_time"].mean()

    # Q6 CM per order
    total_store_cost = meta["total_night_store_cost"]
    q6_day = day_d["cm_before_store"].sum() / len(day_d)
    q6_night = (night_d["cm_before_store"].sum() - total_store_cost) / len(night_d)

    # Q7 Worst city
    sc_city = (
        stores[stores["night_enabled"]].groupby("city")["store_id"].count()
        * meta["num_launch_nights"]
        * float(cfg["night_store_cost_per_store_per_night_inr"])
    )
    nc = night_d.groupby("city_clean").agg(
        orders=("order_id", "count"), cm_before=("cm_before_store", "sum")
    )
    nc["cm_per_order"] = (nc["cm_before"] - sc_city) / nc["orders"]
    nc = nc.sort_values("cm_per_order")
    worst_city = nc.index[0]
    worst_val = nc.iloc[0]["cm_per_order"]

    # Q8 Night repeat rate
    cn = night_d.groupby("customer_id")["order_id"].count()
    q8_val = 100.0 * (cn >= 2).mean()

    # Q9 Refund rate
    q9_night = 100.0 * night_d["refund_gmv"].sum() / night_d["gmv"].sum()
    q9_day = 100.0 * day_d["refund_gmv"].sum() / day_d["gmv"].sum()

    # Q12 Experiment
    ne = night_d.groupby("customer_id")["order_id"].count().rename("night_orders")
    e = exp.merge(ne, on="customer_id", how="left")
    e["night_orders"] = e["night_orders"].fillna(0)
    ctrl_mean = e.loc[e["experiment_group"] == "control", "night_orders"].mean()
    treat_mean = e.loc[e["experiment_group"] == "free_delivery", "night_orders"].mean()
    q12_lift = 100.0 * (treat_mean - ctrl_mean) / ctrl_mean

    rows = [
        (
            "Q1",
            "Delivered orders after cleaning (all 16 weeks)",
            f"{len(d_all):,}",
            """SELECT COUNT(*) AS delivered_orders
FROM delivered;""",
        ),
        (
            "Q2",
            "Net GMV (GMV − refunds) by city since launch, ranked",
            q2_str,
            """SELECT d.city_clean,
       ROUND(SUM(d.net_gmv), 2) AS net_gmv
FROM delivered_since_launch d
GROUP BY d.city_clean
ORDER BY net_gmv DESC;""",
        ),
        (
            "Q3",
            "Share of orders since launch that are night orders (%)",
            f"{q3_val:.2f}%",
            """SELECT ROUND(100.0 * AVG(CASE WHEN is_night THEN 1 ELSE 0 END), 2) AS night_share_pct
FROM delivered_since_launch;""",
        ),
        (
            "Q4",
            "Average order value (GMV) — Night vs Day since launch",
            f"Night: ₹{q4_night:.2f} | Day: ₹{q4_day:.2f}",
            """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
       ROUND(AVG(gmv), 2) AS aov_gmv
FROM delivered_since_launch
GROUP BY 1;""",
        ),
        (
            "Q5",
            "On-time % (delivered ≤ promised minutes) — Night vs Day",
            f"Night: {q5_night:.2f}% | Day: {q5_day:.2f}%",
            """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
       ROUND(100.0 * AVG(CASE WHEN delivered_minutes <= promised_minutes THEN 1 ELSE 0 END), 2) AS on_time_pct
FROM delivered_since_launch
GROUP BY 1;""",
        ),
        (
            "Q6",
            "Contribution margin per order — Night vs Day (incl. all store-nights)",
            f"Night: ₹{q6_night:.2f} | Day: ₹{q6_day:.2f}",
            """SELECT is_night,
 ROUND((SUM(cm_before_store) - CASE WHEN is_night THEN
 (SELECT SUM(fixed_cost) FROM calendar) ELSE 0 END) / COUNT(*), 2) AS cm_per_order
FROM delivered_since_launch GROUP BY is_night;""",
        ),
        (
            "Q7",
            "City with most negative contribution margin per night order",
            f"{worst_city} (₹{worst_val:.2f}/order)",
            """SELECT city_clean,
 ROUND((SUM(cm_before_store) - (SELECT SUM(fixed_cost) FROM calendar
 WHERE city = n.city_clean)) / COUNT(*), 2) AS cm_per_order
FROM delivered_since_launch_night n GROUP BY city_clean
ORDER BY cm_per_order LIMIT 1;""",
        ),
        (
            "Q8",
            "Night repeat rate (% with 2+ night orders since launch)",
            f"{q8_val:.2f}%",
            """WITH cust_night AS (
  SELECT customer_id, COUNT(*) AS n_orders
  FROM delivered_since_launch
  WHERE is_night = TRUE
  GROUP BY customer_id
)
SELECT ROUND(100.0 * AVG(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END), 2) AS night_repeat_rate_pct
FROM cust_night;""",
        ),
        (
            "Q9",
            "Refund rate (refunded GMV / GMV %) — Night vs Day",
            f"Night: {q9_night:.2f}% | Day: {q9_day:.2f}%",
            """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
       ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_pct
FROM delivered_since_launch
GROUP BY 1;""",
        ),
        (
            "Q10",
            "Duplicate order rows removed",
            f"{meta['duplicates_removed']:,} ({meta['raw_exact_dups']:,} exact + {meta['duplicates_removed'] - meta['raw_exact_dups']:,} cross-system/spelling)",
            """SELECT SUM(n - 1) AS duplicates_removed FROM (SELECT COUNT(*) n FROM orders_raw GROUP BY order_id, status);""",
        ),
        (
            "Q11",
            "Raw rows with timestamps stamped in UTC",
            f"{meta['raw_utc_rows']:,}",
            """SELECT COUNT(*) AS raw_utc_rows
FROM orders_raw
WHERE source_system = 'legacy_pos';""",
        ),
        (
            "Q12",
            "Experiment: night orders/user (Free Delivery vs Control) & % lift",
            f"Free Delivery: {treat_mean:.4f} | Control: {ctrl_mean:.4f} | Lift: +{q12_lift:.2f}%",
            """WITH user_night AS (
  SELECT e.customer_id, e.experiment_group,
         COUNT(o.order_id) AS night_orders
  FROM experiment_assignment e
  LEFT JOIN delivered_since_launch_night o ON e.customer_id = o.customer_id
  GROUP BY 1, 2
), rates AS (
 SELECT experiment_group, AVG(night_orders) AS rate FROM user_night GROUP BY 1
)
SELECT ROUND(t.rate,4) AS free_delivery, ROUND(c.rate,4) AS control,
 ROUND(100*(t.rate/c.rate-1),2) AS lift_pct FROM rates t CROSS JOIN rates c
WHERE t.experiment_group='free_delivery' AND c.experiment_group='control' ;""",
        ),
    ]
    # Include the executed Pandas statements, including shared setup, in the export.
    import inspect
    import textwrap
    source = inspect.getsource(compute_q1_to_q12).split("    rows = [")[0]
    setup, *blocks = textwrap.dedent(source[source.index("    d_all ="):]).split("# Q")
    code = {block.split()[0]: block.split("\n", 1)[1].strip() for block in blocks}
    code.update({"1": "len(d_all)", "10": 'meta["duplicates_removed"]', "11": 'meta["raw_utc_rows"]'})
    table = pd.DataFrame(rows, columns=["ID", "Question", "Answer", "SQL Query"])
    table["Pandas"] = [setup + code[q[1:]] for q in table.ID]
    return table


def compute_experiment_analysis(data: dict[str, Any]) -> dict[str, Any]:
    """Comprehensive M4 experiment diagnostics: SRM, balance, ITT, CIs, novelty, heterogeneity."""
    exp = data["exp_assign"].copy()
    customers = data["customers"].copy()
    delivered = data["delivered"]

    post = delivered[delivered["since_launch"]]
    pre = delivered[~delivered["since_launch"]]
    night_post = post[post["is_night"]]
    day_post = post[~post["is_night"]]

    # User-level outcomes
    night_agg = night_post.groupby("customer_id").agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_cm=("cm_before_store", "sum"),
        night_refund_gmv=("refund_gmv", "sum"),
    )
    day_post_agg = day_post.groupby("customer_id").agg(
        post_day_orders=("order_id", "count"),
        post_day_gmv=("gmv", "sum"),
    )
    pre_agg = pre.groupby("customer_id").agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
    )

    u = exp.merge(customers[["customer_id", "city"]], on="customer_id", how="left")
    u = u.merge(night_agg, on="customer_id", how="left")
    u = u.merge(day_post_agg, on="customer_id", how="left")
    u = u.merge(pre_agg, on="customer_id", how="left")
    fill_cols = [
        "night_orders",
        "night_gmv",
        "night_cm",
        "night_refund_gmv",
        "post_day_orders",
        "post_day_gmv",
        "pre_orders",
        "pre_gmv",
    ]
    u[fill_cols] = u[fill_cols].fillna(0.0)
    u["converted"] = (u["night_orders"] > 0).astype(int)

    # 1. Randomization / Balance Checks
    counts = u["experiment_group"].value_counts()
    n_ctrl = int(counts["control"])
    n_treat = int(counts["free_delivery"])
    srm_chi2, srm_p = stats.chisquare([n_ctrl, n_treat])

    city_ct = pd.crosstab(u["city"], u["experiment_group"])
    city_chi2, city_p, _, _ = stats.chi2_contingency(city_ct)

    c_pre = u.loc[u["experiment_group"] == "control", "pre_orders"]
    t_pre = u.loc[u["experiment_group"] == "free_delivery", "pre_orders"]
    _, pre_p = stats.ttest_ind(t_pre, c_pre, equal_var=False)

    # Compliance check
    compliance_night = (
        night_post.groupby("experiment_group")["delivery_fee"]
        .value_counts()
        .unstack(fill_value=0)
    )

    # 2. Core ITT Metrics table
    def _metric_row(label: str, col: str, is_pct: bool = False, unit: str = ""):
        c = u.loc[u["experiment_group"] == "control", col]
        t = u.loc[u["experiment_group"] == "free_delivery", col]
        cm, tm = float(c.mean()), float(t.mean())
        diff = tm - cm
        se = float(np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c)))
        ci_lo, ci_hi = diff - 1.96 * se, diff + 1.96 * se
        _, pval = stats.ttest_ind(t, c, equal_var=False)
        rel_lift = (100.0 * diff / cm) if cm != 0 else np.nan
        return {
            "Metric": label,
            "Control": cm * (100 if is_pct else 1),
            "Free Delivery": tm * (100 if is_pct else 1),
            "Abs Diff": diff * (100 if is_pct else 1),
            "CI Low": ci_lo * (100 if is_pct else 1),
            "CI High": ci_hi * (100 if is_pct else 1),
            "Rel Lift %": rel_lift,
            "p-value": float(pval),
            "Unit": unit,
        }

    # Order-level AOV (conditional on ordering)
    c_aov = night_post.loc[night_post["experiment_group"] == "control", "gmv"]
    t_aov = night_post.loc[night_post["experiment_group"] == "free_delivery", "gmv"]
    aov_diff = float(t_aov.mean() - c_aov.mean())
    # Ratio-of-totals delta method at the randomized customer level.
    def ratio_variance(group):
        totals = u.loc[u.experiment_group == group]
        rate = totals.night_gmv.sum() / totals.night_orders.sum()
        residual = totals.night_gmv - rate * totals.night_orders
        return residual.var(ddof=1) / (len(totals) * totals.night_orders.mean() ** 2)

    aov_se = np.sqrt(ratio_variance("control") + ratio_variance("free_delivery"))
    aov_p = 2 * stats.norm.sf(abs(aov_diff) / aov_se) if aov_se else float(aov_diff == 0)

    # Frequency among converters
    conv_u = u[u["converted"] == 1]
    c_freq = conv_u.loc[conv_u["experiment_group"] == "control", "night_orders"]
    t_freq = conv_u.loc[conv_u["experiment_group"] == "free_delivery", "night_orders"]
    freq_diff = float(t_freq.mean() - c_freq.mean())
    freq_se = float(
        np.sqrt(t_freq.var(ddof=1) / len(t_freq) + c_freq.var(ddof=1) / len(c_freq))
    )
    _, freq_p = stats.ttest_ind(t_freq, c_freq, equal_var=False)

    itt_table = pd.DataFrame(
        [
            _metric_row("Night Conversion (%)", "converted", is_pct=True, unit="%"),
            _metric_row("Night Orders / Assigned User", "night_orders", unit="orders"),
            {
                "Metric": "Orders / Active Night User (Frequency)",
                "Control": float(c_freq.mean()),
                "Free Delivery": float(t_freq.mean()),
                "Abs Diff": freq_diff,
                "CI Low": freq_diff - 1.96 * freq_se,
                "CI High": freq_diff + 1.96 * freq_se,
                "Rel Lift %": 100.0 * freq_diff / float(c_freq.mean()),
                "p-value": float(freq_p),
                "Unit": "orders",
            },
            {
                "Metric": "Night AOV (GMV, ₹ / order)",
                "Control": float(c_aov.mean()),
                "Free Delivery": float(t_aov.mean()),
                "Abs Diff": aov_diff,
                "CI Low": aov_diff - 1.96 * aov_se,
                "CI High": aov_diff + 1.96 * aov_se,
                "Rel Lift %": 100.0 * aov_diff / float(c_aov.mean()),
                "p-value": float(aov_p),
                "Unit": "₹",
            },
            _metric_row("Night GMV / Assigned User (₹)", "night_gmv", unit="₹"),
            _metric_row(
                "Night CM (pre-store) / Assigned User (₹)", "night_cm", unit="₹"
            ),
            _metric_row(
                "Post-Launch Day Orders / User (Halo Check)",
                "post_day_orders",
                unit="orders",
            ),
        ]
    )

    # 3. Weekly novelty check with 95% CIs
    weeks = sorted(night_post["iso_week"].unique().tolist())
    weekly_rows = []
    for w in weeks:
        nw = night_post[night_post["iso_week"] == w]
        wc = nw.groupby("customer_id")["order_id"].count()
        uc = u.loc[u["experiment_group"] == "control", "customer_id"].map(wc).fillna(0)
        ut = (
            u.loc[u["experiment_group"] == "free_delivery", "customer_id"]
            .map(wc)
            .fillna(0)
        )
        mc, mt = float(uc.mean()), float(ut.mean())
        diff = mt - mc
        se = float(np.sqrt(ut.var(ddof=1) / len(ut) + (mt / mc) ** 2 * uc.var(ddof=1) / len(uc)))
        _, pval = stats.ttest_ind(ut, uc, equal_var=False)
        lift_pct = 100.0 * diff / mc if mc > 0 else 0.0
        # Delta-method approx CI for % lift
        lift_ci_lo = 100.0 * (diff - 1.96 * se) / mc if mc > 0 else 0.0
        lift_ci_hi = 100.0 * (diff + 1.96 * se) / mc if mc > 0 else 0.0
        weekly_rows.append(
            {
                "iso_week": w,
                "week_label": f"W{int(w):02d}",
                "control_rate": mc,
                "treat_rate": mt,
                "control_orders": int(uc.sum()),
                "treat_orders": int(ut.sum()),
                "lift_pct": lift_pct,
                "lift_ci_low": lift_ci_lo,
                "lift_ci_high": lift_ci_hi,
                "p_value": float(pval),
            }
        )
    weekly_novelty = pd.DataFrame(weekly_rows)

    # 4. City heterogeneity
    city_rows = []
    for city in sorted(u["city"].dropna().unique()):
        uc_sub = u[(u["city"] == city) & (u["experiment_group"] == "control")]
        ut_sub = u[(u["city"] == city) & (u["experiment_group"] == "free_delivery")]
        mc = float(uc_sub["night_orders"].mean())
        mt = float(ut_sub["night_orders"].mean())
        diff_o = mt - mc
        se_o = float(
            np.sqrt(
                ut_sub["night_orders"].var(ddof=1) / len(ut_sub)
                + (mt / mc) ** 2 * uc_sub["night_orders"].var(ddof=1) / len(uc_sub)
            )
        )
        _, p_o = stats.ttest_ind(
            ut_sub["night_orders"], uc_sub["night_orders"], equal_var=False
        )
        cm_diff = float(ut_sub["night_cm"].mean() - uc_sub["night_cm"].mean())
        city_rows.append(
            {
                "city": city,
                "ctrl_orders_per_user": mc,
                "treat_orders_per_user": mt,
                "lift_pct": 100.0 * diff_o / mc if mc > 0 else 0.0,
                "ci_low_pct": 100.0 * (diff_o - 1.96 * se_o) / mc if mc > 0 else 0.0,
                "ci_high_pct": 100.0 * (diff_o + 1.96 * se_o) / mc if mc > 0 else 0.0,
                "p_value": float(p_o),
                "cm_diff_per_user": cm_diff,
            }
        )
    city_het = pd.DataFrame(city_rows)

    return {
        "n_ctrl": n_ctrl,
        "n_treat": n_treat,
        "srm_chi2": float(srm_chi2),
        "srm_p": float(srm_p),
        "city_ct": city_ct,
        "city_chi2": float(city_chi2),
        "city_p": float(city_p),
        "pre_ctrl_mean": float(c_pre.mean()),
        "pre_treat_mean": float(t_pre.mean()),
        "pre_p": float(pre_p),
        "compliance_night": compliance_night,
        "itt_table": itt_table,
        "weekly_novelty": weekly_novelty,
        "city_het": city_het,
        "user_df": u,
    }


def compute_bonus_halo(data: dict[str, Any]) -> dict[str, Any]:
    """Bonus 1: Do night users order more during the day too? (Observational + Causal)."""
    delivered = data["delivered"]
    customers = data["customers"]
    exp = data["exp_assign"]

    pre = delivered[~delivered["since_launch"]]
    post = delivered[delivered["since_launch"]]
    night_custs = set(post.loc[post["is_night"], "customer_id"].unique())

    u = customers[["customer_id", "city"]].copy()
    u = u.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
    u["segment"] = np.where(
        u["customer_id"].isin(night_custs), "Night Users", "Day-Only / Non-Night"
    )
    u = u.merge(
        pre.groupby("customer_id")["order_id"].count().rename("pre_day_orders"),
        on="customer_id",
        how="left",
    )
    u = u.merge(
        post.loc[~post["is_night"]]
        .groupby("customer_id")["order_id"]
        .count()
        .rename("post_day_orders"),
        on="customer_id",
        how="left",
    )
    u = u.merge(
        post.loc[post["is_night"]]
        .groupby("customer_id")["order_id"]
        .count()
        .rename("post_night_orders"),
        on="customer_id",
        how="left",
    )
    u = u.merge(
        post.loc[~post["is_night"]]
        .groupby("customer_id")["gmv"]
        .sum()
        .rename("post_day_gmv"),
        on="customer_id",
        how="left",
    )
    for col in [
        "pre_day_orders",
        "post_day_orders",
        "post_night_orders",
        "post_day_gmv",
    ]:
        u[col] = u[col].fillna(0.0)
    u["day_delta"] = u["post_day_orders"] - u["pre_day_orders"]

    seg_summary = (
        u.groupby("segment")
        .agg(
            users=("customer_id", "count"),
            pre_day_mean=("pre_day_orders", "mean"),
            post_day_mean=("post_day_orders", "mean"),
            day_delta_mean=("day_delta", "mean"),
            post_night_mean=("post_night_orders", "mean"),
            post_day_gmv_mean=("post_day_gmv", "mean"),
        )
        .reset_index()
    )

    n_pre = u.loc[u["segment"] == "Night Users", "pre_day_orders"]
    d_pre = u.loc[u["segment"] == "Day-Only / Non-Night", "pre_day_orders"]
    n_post = u.loc[u["segment"] == "Night Users", "post_day_orders"]
    d_post = u.loc[u["segment"] == "Day-Only / Non-Night", "post_day_orders"]
    n_delta = u.loc[u["segment"] == "Night Users", "day_delta"]
    d_delta = u.loc[u["segment"] == "Day-Only / Non-Night", "day_delta"]

    did_diff = float(n_delta.mean() - d_delta.mean())
    _, did_p = stats.ttest_ind(n_delta, d_delta, equal_var=False)
    _, post_p = stats.ttest_ind(n_post, d_post, equal_var=False)
    _, pre_p = stats.ttest_ind(n_pre, d_pre, equal_var=False)

    # Causal A/B check on post-launch day orders
    c_day = u.loc[u["experiment_group"] == "control", "post_day_orders"]
    t_day = u.loc[u["experiment_group"] == "free_delivery", "post_day_orders"]
    causal_diff = float(t_day.mean() - c_day.mean())
    _, causal_p = stats.ttest_ind(t_day, c_day, equal_var=False)

    return {
        "segment_summary": seg_summary,
        "pre_p": float(pre_p),
        "post_p": float(post_p),
        "did_diff": did_diff,
        "did_p": float(did_p),
        "causal_ctrl_day": float(c_day.mean()),
        "causal_treat_day": float(t_day.mean()),
        "causal_diff": causal_diff,
        "causal_p": float(causal_p),
    }


def compute_night_forecast(data: dict[str, Any], horizon_weeks: int = 4) -> dict[str, Any]:
    """Bonus 2: Transparent 4-week night demand forecast (overall & by city)
    using damped linear trend regression with approximate prediction intervals."""
    d = data["delivered"]
    night_post = d[d["since_launch"] & d["is_night"]].copy()

    def _fit_forecast(weekly_counts: pd.Series, h: int = 4) -> pd.DataFrame:
        weeks_idx = np.arange(len(weekly_counts), dtype=float)
        y = weekly_counts.values.astype(float)
        last_w = int(weekly_counts.index[-1])
        # Simple OLS trend with damping (phi=0.65) so 8-week novelty decay doesn't over-extrapolate
        slope, intercept, r_val, p_val, _ = stats.linregress(weeks_idx, y)
        y_hat_in = intercept + slope * weeks_idx
        n = len(y)
        resid_std = (
            float(np.sqrt(np.sum((y - y_hat_in) ** 2) / max(n - 2, 1)))
            if n > 2
            else float(np.std(y))
        )
        t80 = float(stats.t.ppf(0.90, df=max(n - 2, 1)))
        t95 = float(stats.t.ppf(0.975, df=max(n - 2, 1)))

        x_bar = float(np.mean(weeks_idx))
        sxx = float(np.sum((weeks_idx - x_bar) ** 2)) or 1.0

        rows = []
        for idx, (wk, val) in enumerate(weekly_counts.items()):
            rows.append(
                {
                    "iso_week": int(wk),
                    "week_label": f"W{int(wk):02d}",
                    "type": "Actual",
                    "orders": float(val),
                    "ci80_low": np.nan,
                    "ci80_high": np.nan,
                    "ci95_low": np.nan,
                    "ci95_high": np.nan,
                    "trend": float(y_hat_in[idx]),
                }
            )

        # Anchor damped forecast at last observed smoothed level (weighted avg of last 2 weeks + trend)
        anchor = float(y_hat_in[-1])
        phi = 0.65
        for step in range(1, h + 1):
            xf = weeks_idx[-1] + step
            damped_delta = slope * sum(phi**k for k in range(1, step + 1))
            pred = max(0.0, anchor + damped_delta)
            se_pred = resid_std * np.sqrt(1.0 + 1.0 / n + ((xf - x_bar) ** 2) / sxx)
            rows.append(
                {
                    "iso_week": last_w + step,
                    "week_label": f"W{last_w + step:02d}",
                    "type": "Forecast",
                    "orders": pred,
                    "ci80_low": max(0.0, pred - t80 * se_pred),
                    "ci80_high": pred + t80 * se_pred,
                    "ci95_low": max(0.0, pred - t95 * se_pred),
                    "ci95_high": pred + t95 * se_pred,
                    "trend": pred,
                }
            )
        df_out = pd.DataFrame(rows)
        df_out.attrs["slope_per_week"] = float(slope)
        df_out.attrs["r2"] = float(r_val**2)
        df_out.attrs["p_val"] = float(p_val)
        df_out.attrs["resid_std"] = resid_std
        return df_out

    overall_wc = night_post.groupby("iso_week")["order_id"].count().sort_index()
    overall_fc = _fit_forecast(overall_wc, horizon_weeks)

    city_fcs = {}
    city_summary_rows = []
    for city in sorted(night_post["city_clean"].unique()):
        cwc = (
            night_post[night_post["city_clean"] == city]
            .groupby("iso_week")["order_id"]
            .count()
            .reindex(overall_wc.index, fill_value=0)
        )
        cfc = _fit_forecast(cwc, horizon_weeks)
        city_fcs[city] = cfc
        fc_only = cfc[cfc["type"] == "Forecast"]
        city_summary_rows.append(
            {
                "City": city,
                "W40 Actual": int(cwc.iloc[0]),
                "W47 Actual": int(cwc.iloc[-1]),
                "Weekly Trend (orders/wk)": round(cfc.attrs["slope_per_week"], 1),
                "4-Wk Forecast Total": int(round(fc_only["orders"].sum())),
                "Avg Forecast / Wk": int(round(fc_only["orders"].mean())),
                "Avg Orders / Store-Night": round(fc_only["orders"].mean() / (4 * 7), 1),
            }
        )

    # Expanding-window one-step validation. Every forecast uses only prior weeks.
    errors = []
    for k in range(4, len(overall_wc)):
        history = overall_wc.iloc[:k]
        actual = overall_wc.iloc[k]
        trend = _fit_forecast(history, 1).orders.iloc[-1]
        errors.append((int(actual), int(history.iloc[-1]), trend))
    checks = pd.DataFrame(errors, columns=["Actual", "Last week", "Damped trend"])
    checks.index = [f"W{w}" for w in overall_wc.index[4:]]
    mae = checks.iloc[:, 1:].sub(checks.Actual, axis=0).abs().mean()
    model = mae.idxmin()
    if model == "Last week":
        # Random walk without drift. Approximate bands widen with horizon.
        for frame in [overall_fc, *city_fcs.values()]:
            past = frame.loc[frame.type == "Actual", "orders"]
            future = frame.type == "Forecast"
            level = past.iloc[-1]
            frame.loc[future, ["orders", "trend"]] = level
            scale = np.sqrt(np.mean(np.diff(past)**2) * np.arange(1, horizon_weeks+1))
            for pct in (80, 95):
                width = stats.t.ppf(.5 + pct/200, len(past)-1) * scale
                frame.loc[future, f"ci{pct}_low"] = np.maximum(0, level-width)
                frame.loc[future, f"ci{pct}_high"] = level+width
        for row in city_summary_rows:
            count = row["W47 Actual"]
            row["4-Wk Forecast Total"] = count * horizon_weeks
            row["Avg Forecast / Wk"] = count
            row["Avg Orders / Store-Night"] = round(count/28, 1)

    # Also compute implied steady-state vs current weekly forecast if free delivery is paused
    # (Using control-group run rate in W44-W47 scaled to all 42,000 users)
    night_ctrl = night_post[night_post["experiment_group"] == "control"]
    ctrl_recent_rate = (
        night_ctrl[night_ctrl["iso_week"] >= 44].groupby("iso_week")["order_id"].count().mean()
        / (data["exp_assign"]["experiment_group"] == "control").sum()
    )
    steady_state_no_promo_weekly = float(ctrl_recent_rate * len(data["exp_assign"]))

    return {
        "overall": overall_fc, "model": model, "checks": checks, "mae": mae,
        "by_city": city_fcs,
        "city_summary": pd.DataFrame(city_summary_rows),
        "slope_per_week": overall_fc.attrs["slope_per_week"],
        "r2": overall_fc.attrs["r2"],
        "p_val": overall_fc.attrs["p_val"],
        "resid_std": overall_fc.attrs["resid_std"],
        "steady_state_no_promo_weekly": steady_state_no_promo_weekly,
    }

def policy_contribution(users, fixed_cost):
    """Scale eight-week pre-store CM per assigned user to the full population."""
    means = users.groupby("experiment_group").night_cm.mean()
    return pd.Series({
        "Current mix": users.night_cm.sum(),
        "₹25 for all": means.control * len(users),
        "Free for all": means.free_delivery * len(users),
    }) - fixed_cost
