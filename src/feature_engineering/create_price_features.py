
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
    / "nse_feature_base.csv"
)

OUTPUT_FILE = (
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

QUALITY_REPORT = (
    REPORT_DIR / "price_feature_quality.csv"
)


# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

PRICE_LAGS = [1, 2, 3, 5, 10, 20]

MOMENTUM_PERIODS = [1, 5, 10, 20]

MOVING_AVERAGE_PERIODS = [5, 10, 20]

VOLATILITY_PERIODS = [5, 10, 20]


# ============================================================
# 3. LOAD FEATURE BASE
# ============================================================

print("=" * 75)
print("CREATING PRICE-BASED FEATURES")
print("=" * 75)

print("\nLoading prepared feature base...")

df = pd.read_csv(INPUT_FILE)

original_records = len(df)

print(f"Records loaded: {original_records:,}")


# ============================================================
# 4. VALIDATE AND STANDARDIZE DATA
# ============================================================

print("\nValidating input data...")

required_columns = [
    "date",
    "code",
    "day_price",
    "day_low",
    "day_high",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df["code"] = (
    df["code"].astype("string").str.strip()
)

for column in [
    "day_price",
    "day_low",
    "day_high",
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

if df["date"].isna().any():
    raise ValueError("Invalid dates found.")

if df["code"].isna().any():
    raise ValueError("Missing stock codes found.")

if df.duplicated(["code", "date"]).any():
    raise ValueError(
        "Repeated stock/date records found."
    )

df = df.sort_values(
    ["code", "date"]
).reset_index(drop=True)


# ============================================================
# 5. VALIDATE PRICE VALUES
# ============================================================

print("\nChecking price values...")

invalid_day_prices = (
    df["day_price"].notna()
    & (df["day_price"] <= 0)
)

if invalid_day_prices.any():

    raise ValueError(
        "Non-positive day prices found."
    )

valid_range = (
    df["day_low"].notna()
    & df["day_high"].notna()
    & (df["day_low"] > 0)
    & (df["day_high"] > 0)
)

invalid_ranges = (
    valid_range
    & (df["day_high"] < df["day_low"])
)

print(
    f"Missing day prices: {df['day_price'].isna().sum():,}"
)

print(
    f"Invalid high/low ranges: {invalid_ranges.sum():,}"
)


# ============================================================
# 6. CREATE PRICE LAG FEATURES
# ============================================================

print("\nCreating price lag features...")

# A lag represents the price from an earlier recorded
# observation belonging to the same stock.
#
# It never uses a price from another stock.

grouped_prices = df.groupby(
    "code",
    sort=False,
)["day_price"]

for lag in PRICE_LAGS:

    feature_name = f"price_lag_{lag}_obs"

    df[feature_name] = grouped_prices.shift(lag)

    print(f"Created: {feature_name}")


# ============================================================
# 7. CREATE RETURNS AND MOMENTUM FEATURES
# ============================================================

print("\nCreating return and momentum features...")

for period in MOMENTUM_PERIODS:

    previous_price = df.groupby(
        "code",
        sort=False,
    )["day_price"].shift(period)

    feature_name = f"return_{period}_obs"

    df[feature_name] = (
        df["day_price"]
        .div(previous_price)
        .sub(1)
    )

    print(f"Created: {feature_name}")


# ============================================================
# 8. CREATE MOVING AVERAGES
# ============================================================

print("\nCalculating moving averages...")

for period in MOVING_AVERAGE_PERIODS:

    feature_name = f"sma_{period}_obs"

    df[feature_name] = (
        df.groupby(
            "code",
            sort=False,
        )["day_price"]
        .transform(
            lambda prices: prices.rolling(
                window=period,
                min_periods=period,
            ).mean()
        )
    )

    print(f"Created: {feature_name}")


# ============================================================
# 9. CREATE PRICE-TO-MOVING-AVERAGE FEATURES
# ============================================================

print("\nCalculating price position relative to averages...")

for period in MOVING_AVERAGE_PERIODS:

    sma_column = f"sma_{period}_obs"

    feature_name = f"price_vs_sma_{period}_obs"

    df[feature_name] = (
        df["day_price"]
        .div(df[sma_column])
        .sub(1)
    )

    print(f"Created: {feature_name}")


# ============================================================
# 10. CREATE ROLLING VOLATILITY FEATURES
# ============================================================

print("\nCalculating rolling price volatility...")

# Volatility is the standard deviation of the one-observation
# percentage returns over the selected historical windows.
#
# At least the full number of return observations is required.

for period in VOLATILITY_PERIODS:

    feature_name = f"volatility_{period}_obs"

    df[feature_name] = (
        df.groupby(
            "code",
            sort=False,
        )["return_1_obs"]
        .transform(
            lambda returns: returns.rolling(
                window=period,
                min_periods=period,
            ).std()
        )
    )

    print(f"Created: {feature_name}")


# ============================================================
# 11. CREATE INTRADAY PRICE RANGE FEATURE
# ============================================================

print("\nCalculating intraday price range...")

# Only calculate the range where:
# - day_price is positive
# - day_low and day_high are available and positive
# - day_high is not below day_low

valid_intraday_range = (
    df["day_price"].gt(0)
    & df["day_low"].gt(0)
    & df["day_high"].gt(0)
    & (df["day_high"] >= df["day_low"])
)

df["intraday_range_pct"] = np.nan

df.loc[
    valid_intraday_range,
    "intraday_range_pct",
] = (
    (
        df.loc[valid_intraday_range, "day_high"]
        - df.loc[valid_intraday_range, "day_low"]
    )
    / df.loc[valid_intraday_range, "day_price"]
)


# ============================================================
# 12. VALIDATE CREATED FEATURES
# ============================================================

print("\n" + "=" * 75)
print("PRICE FEATURE VALIDATION")
print("=" * 75)

feature_columns = (
    [
        f"price_lag_{period}_obs"
        for period in PRICE_LAGS
    ]
    + [
        f"return_{period}_obs"
        for period in MOMENTUM_PERIODS
    ]
    + [
        f"sma_{period}_obs"
        for period in MOVING_AVERAGE_PERIODS
    ]
    + [
        f"price_vs_sma_{period}_obs"
        for period in MOVING_AVERAGE_PERIODS
    ]
    + [
        f"volatility_{period}_obs"
        for period in VOLATILITY_PERIODS
    ]
    + [
        "intraday_range_pct"
    ]
)

# Check that no infinite values were generated.

infinite_counts = {}

for column in feature_columns:

    infinite_count = np.isinf(
        df[column].to_numpy(dtype=float)
    ).sum()

    infinite_counts[column] = infinite_count

    if infinite_count > 0:

        raise ValueError(
            f"Infinite values found in {column}."
        )


# Build feature quality report.

quality_rows = []

for column in feature_columns:

    quality_rows.append({

        "feature": column,

        "total_records": len(df),

        "available_values": df[column].notna().sum(),

        "missing_values": df[column].isna().sum(),

        "missing_pct": (
            df[column].isna().sum()
            / len(df)
            * 100
        ),

        "infinite_values": infinite_counts[column],

    })


quality_report = pd.DataFrame(quality_rows)

print(
    quality_report.round(2).to_string(index=False)
)


# ============================================================
# 13. DISPLAY RETURN STATISTICS
# ============================================================

print("\n" + "=" * 75)
print("ONE-OBSERVATION RETURN STATISTICS")
print("=" * 75)

return_statistics = (
    df["return_1_obs"]
    .describe(
        percentiles=[
            0.01,
            0.05,
            0.25,
            0.50,
            0.75,
            0.95,
            0.99,
        ]
    )
)

print(return_statistics.to_string())


# ============================================================
# 14. VALIDATE STOCK AND RECORD COUNTS
# ============================================================

print("\n" + "=" * 75)
print("DATASET RECONCILIATION")
print("=" * 75)

print(f"Original feature base records: {original_records:,}")

print(f"Final price feature records: {len(df):,}")

print(f"Unique stock codes: {df['code'].nunique()}")

print(
    "Repeated stock/date combinations: "
    f"{df.duplicated(['code', 'date']).sum()}"
)

print(
    "Missing day prices: "
    f"{df['day_price'].isna().sum():,}"
)

if len(df) != original_records:

    raise ValueError(
        "Record count changed during price feature creation."
    )

if df["code"].nunique() != 107:

    raise ValueError(
        "Not all stock codes are present."
    )

if df.duplicated(["code", "date"]).any():

    raise ValueError(
        "Duplicate stock/date records found."
    )


# ============================================================
# 15. SAVE OUTPUTS
# ============================================================

print("\nSaving price feature dataset...")

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

df.to_csv(
    OUTPUT_FILE,
    index=False,
)

quality_report.to_csv(
    QUALITY_REPORT,
    index=False,
)


# ============================================================
# 16. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("PRICE FEATURE ENGINEERING COMPLETED")
print("=" * 75)

print("\nGenerated price features:")

for column in feature_columns:
    print(f"- {column}")

print("\nSaved files:")
print(OUTPUT_FILE)
print(QUALITY_REPORT)

print("\nIMPORTANT NOTES:")

print(
    "All calculations were performed separately "
    "for each stock."
)

print(
    "Observation periods refer to recorded observations, "
    "not calendar days."
)

print(
    "No missing prices or feature values were filled."
)

print(
    "The original master dataset and feature base "
    "were not modified."
)

print(
    "No future prediction targets have been created yet."
)

print("=" * 75)
