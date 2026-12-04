
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_price_features.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

EXTREME_REPORT = (
    REPORT_DIR / "extreme_one_observation_returns.csv"
)

ANNUAL_REPORT = (
    REPORT_DIR / "extreme_returns_by_year.csv"
)

STOCK_REPORT = (
    REPORT_DIR / "extreme_returns_by_stock.csv"
)


# ============================================================
# 2. DEFINE DIAGNOSTIC THRESHOLDS
# ============================================================

# These thresholds identify observations for investigation.
# They are NOT automatic rules for deleting or modifying data.

THRESHOLDS = [
    0.10,
    0.20,
    0.50,
    1.00,
    5.00,
]


# ============================================================
# 3. LOAD PRICE FEATURE DATASET
# ============================================================

print("=" * 75)
print("EXTREME ONE-OBSERVATION RETURN INVESTIGATION")
print("=" * 75)

print("\nLoading price feature dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Records loaded: {len(df):,}")


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "date",
    "code",
    "name",
    "day_price",
    "price_lag_1_obs",
    "return_1_obs",
    "previous",
    "change",
    "volume",
    "day_low",
    "day_high",
    "days_since_previous_observation",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 5. STANDARDIZE DATA TYPES
# ============================================================

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df["code"] = (
    df["code"].astype("string").str.strip()
)

numeric_columns = [
    "day_price",
    "price_lag_1_obs",
    "return_1_obs",
    "previous",
    "change",
    "volume",
    "day_low",
    "day_high",
    "days_since_previous_observation",
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )


if df["date"].isna().any():
    raise ValueError("Invalid dates found.")

if df["code"].isna().any():
    raise ValueError("Missing stock codes found.")

if df.duplicated(["code", "date"]).any():
    raise ValueError("Duplicate stock/date records found.")


# ============================================================
# 6. SELECT VALID RETURNS
# ============================================================

print("\nIdentifying valid one-observation returns...")

valid_returns = df[
    df["return_1_obs"].notna()
    & np.isfinite(df["return_1_obs"])
].copy()

print(
    f"Valid one-observation returns: "
    f"{len(valid_returns):,}"
)


# ============================================================
# 7. CALCULATE EXTREME RETURN COUNTS
# ============================================================

print("\n" + "=" * 75)
print("EXTREME RETURN THRESHOLD SUMMARY")
print("=" * 75)

threshold_rows = []

for threshold in THRESHOLDS:

    positive_count = (
        valid_returns["return_1_obs"] >= threshold
    ).sum()

    negative_count = (
        valid_returns["return_1_obs"] <= -threshold
    ).sum()

    threshold_rows.append({

        "absolute_return_threshold_pct": (
            threshold * 100
        ),

        "positive_extreme_records": int(
            positive_count
        ),

        "negative_extreme_records": int(
            negative_count
        ),

        "total_extreme_records": int(
            positive_count + negative_count
        ),

    })

threshold_summary = pd.DataFrame(
    threshold_rows
)

print(
    threshold_summary.to_string(index=False)
)


# ============================================================
# 8. SELECT RECORDS WITH ABSOLUTE RETURNS >= 50%
# ============================================================

print("\nIdentifying returns of at least 50% in either direction...")

extreme = valid_returns[
    valid_returns["return_1_obs"].abs() >= 0.50
].copy()

extreme["return_pct"] = (
    extreme["return_1_obs"] * 100
)

extreme["price_change_ratio"] = (
    extreme["day_price"]
    / extreme["price_lag_1_obs"]
)

extreme["previous_price_date"] = (
    df.groupby("code")["date"]
    .shift(1)
    .reindex(extreme.index)
)

extreme["return_direction"] = np.where(
    extreme["return_1_obs"] > 0,
    "Large positive movement",
    "Large negative movement",
)


# ============================================================
# 9. CHECK CURRENT PRICE AGAINST DAY HIGH AND LOW
# ============================================================

valid_range = (
    extreme["day_low"].notna()
    & extreme["day_high"].notna()
    & extreme["day_price"].notna()
)

extreme["price_outside_recorded_range"] = False

extreme.loc[
    valid_range,
    "price_outside_recorded_range",
] = (
    (
        extreme.loc[valid_range, "day_price"]
        < extreme.loc[valid_range, "day_low"]
    )
    | (
        extreme.loc[valid_range, "day_price"]
        > extreme.loc[valid_range, "day_high"]
    )
)


# ============================================================
# 10. DISPLAY LARGEST POSITIVE RETURNS
# ============================================================

print("\n" + "=" * 75)
print("TOP 30 LARGEST POSITIVE RETURNS")
print("=" * 75)

display_columns = [
    "code",
    "name",
    "previous_price_date",
    "date",
    "days_since_previous_observation",
    "price_lag_1_obs",
    "day_price",
    "return_pct",
    "previous",
    "change",
    "volume",
    "price_outside_recorded_range",
]

top_positive = extreme.nlargest(
    30,
    "return_1_obs",
)

print(
    top_positive[display_columns]
    .to_string(index=False)
)


# ============================================================
# 11. DISPLAY LARGEST NEGATIVE RETURNS
# ============================================================

print("\n" + "=" * 75)
print("TOP 30 LARGEST NEGATIVE RETURNS")
print("=" * 75)

top_negative = extreme.nsmallest(
    30,
    "return_1_obs",
)

print(
    top_negative[display_columns]
    .to_string(index=False)
)


# ============================================================
# 12. SUMMARIZE EXTREME RETURNS BY YEAR
# ============================================================

print("\n" + "=" * 75)
print("EXTREME RETURNS BY YEAR")
print("=" * 75)

extreme["year"] = extreme["date"].dt.year

annual_summary = (
    extreme.groupby("year")
    .agg(
        extreme_records=("code", "size"),
        affected_stocks=("code", "nunique"),
        largest_positive_return_pct=("return_pct", "max"),
        largest_negative_return_pct=("return_pct", "min"),
    )
    .reset_index()
)

print(
    annual_summary.round(2).to_string(index=False)
)


# ============================================================
# 13. SUMMARIZE EXTREME RETURNS BY STOCK
# ============================================================

print("\n" + "=" * 75)
print("EXTREME RETURNS BY STOCK")
print("=" * 75)

stock_summary = (
    extreme.groupby("code")
    .agg(
        name=("name", "first"),
        extreme_records=("date", "size"),
        first_extreme_date=("date", "min"),
        last_extreme_date=("date", "max"),
        largest_positive_return_pct=("return_pct", "max"),
        largest_negative_return_pct=("return_pct", "min"),
    )
    .reset_index()
    .sort_values(
        "extreme_records",
        ascending=False,
    )
)

print(
    stock_summary.to_string(index=False)
)


# ============================================================
# 14. DISPLAY RETURN DISTRIBUTION AFTER FLAGGING
# ============================================================

print("\n" + "=" * 75)
print("RETURN DISTRIBUTION")
print("=" * 75)

print(
    valid_returns["return_1_obs"]
    .mul(100)
    .describe(
        percentiles=[
            0.01,
            0.05,
            0.50,
            0.95,
            0.99,
        ]
    )
    .to_string()
)

print(
    "\nRecords with absolute returns >= 50%: "
    f"{len(extreme):,}"
)


# ============================================================
# 15. SAVE REPORTS
# ============================================================

print("\nSaving extreme-return reports...")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

extreme.to_csv(
    EXTREME_REPORT,
    index=False,
)

annual_summary.to_csv(
    ANNUAL_REPORT,
    index=False,
)

stock_summary.to_csv(
    STOCK_REPORT,
    index=False,
)


# ============================================================
# 16. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("EXTREME RETURN INVESTIGATION COMPLETED")
print("=" * 75)

print(EXTREME_REPORT)
print(ANNUAL_REPORT)
print(STOCK_REPORT)

print("\nIMPORTANT NOTES:")

print(
    "Returns of at least 50% in either direction "
    "were flagged for investigation."
)

print(
    "No extreme returns were deleted, capped, or modified."
)

print(
    "Price movements may reflect corporate actions, "
    "source-data issues, or genuine market movements."
)

print(
    "No prediction targets have been created yet."
)

print("=" * 75)
