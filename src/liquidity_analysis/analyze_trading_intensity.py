
from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LIQUIDITY_DIR = PROJECT_ROOT / "reports" / "liquidity"

SESSION_FILE = LIQUIDITY_DIR / "daily_liquidity_sessions.csv"

CLASSIFICATION_FILE = (
    LIQUIDITY_DIR / "ordinary_share_liquidity_classification.csv"
)

STOCK_OUTPUT = (
    LIQUIDITY_DIR / "ordinary_share_trading_intensity.csv"
)

ANNUAL_OUTPUT = (
    LIQUIDITY_DIR / "ordinary_share_annual_trading_intensity.csv"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("ORDINARY SHARE TRADING INTENSITY ANALYSIS")
print("=" * 75)

sessions = pd.read_csv(SESSION_FILE)

classification = pd.read_csv(CLASSIFICATION_FILE)

required_columns = {
    "code",
    "date",
    "daily_volume",
    "estimated_traded_value",
}

missing_columns = required_columns - set(sessions.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns in daily liquidity sessions: "
        f"{sorted(missing_columns)}"
    )

sessions["date"] = pd.to_datetime(
    sessions["date"],
    errors="coerce",
)

sessions["daily_volume"] = pd.to_numeric(
    sessions["daily_volume"],
    errors="coerce",
)

sessions["estimated_traded_value"] = pd.to_numeric(
    sessions["estimated_traded_value"],
    errors="coerce",
)

if sessions["date"].isna().any():
    raise ValueError("Invalid dates detected.")

if sessions.duplicated(["code", "date"]).any():
    raise ValueError("Duplicate stock/date sessions detected.")

# Restrict the analysis to ordinary-share candidates.

ordinary_codes = classification["code"].unique()

df = sessions[
    sessions["code"].isin(ordinary_codes)
].copy()

if df.empty:
    raise ValueError("No ordinary-share sessions found.")

df["year"] = df["date"].dt.year

df["active_day"] = df["daily_volume"] > 0

df["zero_volume_day"] = df["daily_volume"] == 0

df["missing_volume_day"] = df["daily_volume"].isna()


# ============================================================
# 3. STOCK-LEVEL TRADING INTENSITY
# ============================================================

print("\nCalculating stock-level trading intensity...")

def calculate_stock_metrics(group):

    active = group[group["daily_volume"] > 0]

    known_volume = group[
        group["daily_volume"].notna()
    ]

    traded_value = group[
        group["estimated_traded_value"].notna()
    ]

    annual_activity = (
        group.groupby("year")["active_day"]
        .mean()
        * 100
    )

    return pd.Series({

        "observed_sessions": len(group),

        "active_volume_days": int(
            group["active_day"].sum()
        ),

        "zero_volume_days": int(
            group["zero_volume_day"].sum()
        ),

        "missing_volume_days": int(
            group["missing_volume_day"].sum()
        ),

        "known_volume_sessions": len(known_volume),

        "volume_coverage_pct": (
            len(known_volume) / len(group) * 100
        ),

        "trading_activity_rate_pct": (
            active.shape[0] / len(known_volume) * 100
            if len(known_volume) > 0
            else np.nan
        ),

        "total_recorded_volume": (
            known_volume["daily_volume"].sum()
        ),

        "average_daily_volume_active": (
            active["daily_volume"].mean()
            if not active.empty
            else np.nan
        ),

        "median_daily_volume_active": (
            active["daily_volume"].median()
            if not active.empty
            else np.nan
        ),

        "average_estimated_traded_value": (
            traded_value["estimated_traded_value"].mean()
            if not traded_value.empty
            else np.nan
        ),

        "median_estimated_traded_value": (
            traded_value["estimated_traded_value"].median()
            if not traded_value.empty
            else np.nan
        ),

        "total_estimated_traded_value": (
            traded_value["estimated_traded_value"].sum()
        ),

        "years_with_activity": (
            group.loc[group["active_day"], "year"].nunique()
        ),

        "years_observed": group["year"].nunique(),

        "average_annual_activity_rate_pct": (
            annual_activity.mean()
            if not annual_activity.empty
            else np.nan
        ),

        "minimum_annual_activity_rate_pct": (
            annual_activity.min()
            if not annual_activity.empty
            else np.nan
        ),

        "maximum_annual_activity_rate_pct": (
            annual_activity.max()
            if not annual_activity.empty
            else np.nan
        ),
    })


stock_metrics = (
    df.groupby("code")
    .apply(calculate_stock_metrics, include_groups=False)
    .reset_index()
)

# Add instrument names and existing classifications.

classification_columns = [
    "code",
    "name",
    "liquidity_class",
]

stock_metrics = stock_metrics.merge(
    classification[classification_columns],
    on="code",
    how="left",
    validate="one_to_one",
)

stock_metrics = stock_metrics.sort_values(
    "total_estimated_traded_value",
    ascending=False,
)


# ============================================================
# 4. ANNUAL TRADING INTENSITY
# ============================================================

print("Calculating annual trading intensity...")

annual = (
    df.groupby(["code", "year"])
    .agg(
        observed_sessions=("date", "size"),
        active_volume_days=("active_day", "sum"),
        zero_volume_days=("zero_volume_day", "sum"),
        missing_volume_days=("missing_volume_day", "sum"),
        total_recorded_volume=("daily_volume", "sum"),
        total_estimated_traded_value=(
            "estimated_traded_value",
            "sum",
        ),
        average_daily_volume=("daily_volume", "mean"),
        median_daily_volume=("daily_volume", "median"),
    )
    .reset_index()
)

annual["known_volume_sessions"] = (
    annual["active_volume_days"]
    + annual["zero_volume_days"]
)

annual["volume_coverage_pct"] = (
    annual["known_volume_sessions"]
    .div(annual["observed_sessions"])
    * 100
)

annual["trading_activity_rate_pct"] = (
    annual["active_volume_days"]
    .div(
        annual["known_volume_sessions"].where(
            annual["known_volume_sessions"] > 0
        )
    )
    * 100
)

annual = annual.merge(
    classification[classification_columns],
    on="code",
    how="left",
    validate="many_to_one",
)

annual = annual.sort_values(["code", "year"])


# ============================================================
# 5. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("TRADING INTENSITY SUMMARY")
print("=" * 75)

print(f"\nInstruments analyzed: {stock_metrics['code'].nunique()}")

print("\nTOP 15 BY TOTAL ESTIMATED TRADED VALUE:")

print(
    stock_metrics[
        [
            "code",
            "name",
            "liquidity_class",
            "total_estimated_traded_value",
            "average_estimated_traded_value",
            "median_estimated_traded_value",
        ]
    ].head(15).to_string(index=False)
)

print("\nTOP 15 BY MEDIAN DAILY VOLUME:")

print(
    stock_metrics.sort_values(
        "median_daily_volume_active",
        ascending=False,
    )[
        [
            "code",
            "name",
            "liquidity_class",
            "median_daily_volume_active",
            "average_daily_volume_active",
            "trading_activity_rate_pct",
        ]
    ].head(15).to_string(index=False)
)

print("\nTRADING INTENSITY BY EXISTING CLASSIFICATION:")

class_summary = (
    stock_metrics.groupby("liquidity_class")
    .agg(
        instruments=("code", "count"),
        median_activity_rate=(
            "trading_activity_rate_pct",
            "median",
        ),
        median_daily_volume=(
            "median_daily_volume_active",
            "median",
        ),
        median_daily_traded_value=(
            "median_estimated_traded_value",
            "median",
        ),
        median_years_with_activity=(
            "years_with_activity",
            "median",
        ),
    )
    .reset_index()
)

print(class_summary.to_string(index=False))


# ============================================================
# 6. VALIDATION AND SAVE REPORTS
# ============================================================

print("\n" + "=" * 75)
print("VALIDATION")
print("=" * 75)

print(f"Ordinary-share candidates: {len(ordinary_codes)}")
print(f"Analyzed instruments: {len(stock_metrics)}")

if len(stock_metrics) != len(ordinary_codes):
    raise ValueError(
        "Some ordinary-share candidates are missing "
        "from the trading intensity report."
    )

if stock_metrics["code"].duplicated().any():
    raise ValueError("Duplicate instruments in stock-level report.")

stock_metrics.to_csv(STOCK_OUTPUT, index=False)

annual.to_csv(ANNUAL_OUTPUT, index=False)

print("\nREPORTS SAVED:")
print(STOCK_OUTPUT)
print(ANNUAL_OUTPUT)

print("\nOriginal source data and previous classifications were not modified.")

print("=" * 75)
