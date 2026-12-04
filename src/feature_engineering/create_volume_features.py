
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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_volume_features.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

QUALITY_REPORT = (
    REPORT_DIR / "volume_feature_quality.csv"
)


# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

VOLUME_LAGS = [1, 5, 10, 20]

ROLLING_PERIODS = [5, 10, 20]


# ============================================================
# 3. LOAD PRICE FEATURE DATASET
# ============================================================

print("=" * 75)
print("CREATING TRADING-VOLUME FEATURES")
print("=" * 75)

print("\nLoading price feature dataset...")

df = pd.read_csv(INPUT_FILE)

original_records = len(df)

print(f"Records loaded: {original_records:,}")


# ============================================================
# 4. VALIDATE AND STANDARDIZE INPUT
# ============================================================

print("\nValidating input columns...")

required_columns = [
    "date",
    "code",
    "day_price",
    "volume",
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


df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df["code"] = (
    df["code"].astype("string").str.strip()
)

df["day_price"] = pd.to_numeric(
    df["day_price"],
    errors="coerce",
)

df["volume"] = pd.to_numeric(
    df["volume"],
    errors="coerce",
)

if df["date"].isna().any():
    raise ValueError("Invalid dates found.")

if df["code"].isna().any():
    raise ValueError("Missing stock codes found.")

if df.duplicated(["code", "date"]).any():
    raise ValueError(
        "Duplicate stock/date records found."
    )

if (df["volume"].dropna() < 0).any():
    raise ValueError(
        "Negative trading-volume values found."
    )

df = df.sort_values(
    ["code", "date"]
).reset_index(drop=True)


# ============================================================
# 5. CREATE BASIC VOLUME STATUS FEATURES
# ============================================================

print("\nCreating volume availability and activity indicators...")

# 1 means volume is available.
# 0 means volume is missing.

df["volume_available_flag"] = (
    df["volume"].notna().astype("int8")
)

df["volume_missing_flag"] = (
    df["volume"].isna().astype("int8")
)

# Positive volume indicates observed trading activity.
df["positive_volume_flag"] = (
    df["volume"].gt(0).astype("int8")
)

# Zero volume is recorded separately.
# Missing volume is NOT classified as zero.

df["zero_volume_flag"] = (
    df["volume"].eq(0).astype("int8")
)


# ============================================================
# 6. CREATE LOG VOLUME
# ============================================================

print("Creating logarithmic volume feature...")

# Log1p reduces the influence of very large volume values.
# Missing values remain missing.

df["log_volume"] = np.log1p(
    df["volume"]
)


# ============================================================
# 7. CREATE VOLUME LAG FEATURES
# ============================================================

print("\nCreating historical volume lags...")

grouped_volume = df.groupby(
    "code",
    sort=False,
)["volume"]

for lag in VOLUME_LAGS:

    feature_name = f"volume_lag_{lag}_obs"

    df[feature_name] = grouped_volume.shift(lag)

    print(f"Created: {feature_name}")


# ============================================================
# 8. CREATE VOLUME CHANGE FEATURES
# ============================================================

print("\nCalculating volume changes...")

for period in [1, 5]:

    lag_column = f"volume_lag_{period}_obs"

    feature_name = f"volume_change_{period}_obs"

    # A percentage change is undefined when the earlier
    # volume is zero or missing.
    #
    # A current volume of zero after positive volume
    # correctly produces a -100% change.

    valid_previous_volume = df[lag_column].gt(0)

    df[feature_name] = (
        df["volume"]
        .div(df[lag_column])
        .sub(1)
        .where(valid_previous_volume)
    )

    print(f"Created: {feature_name}")


# ============================================================
# 9. CREATE ROLLING VOLUME AVERAGES
# ============================================================

print("\nCalculating rolling average and median volume...")

for period in ROLLING_PERIODS:

    sma_column = f"volume_sma_{period}_obs"

    median_column = f"volume_median_{period}_obs"

    df[sma_column] = (
        df.groupby(
            "code",
            sort=False,
        )["volume"]
        .transform(
            lambda values: values.rolling(
                window=period,
                min_periods=1,
            ).mean()
        )
    )

    df[median_column] = (
        df.groupby(
            "code",
            sort=False,
        )["volume"]
        .transform(
            lambda values: values.rolling(
                window=period,
                min_periods=1,
            ).median()
        )
    )

    print(f"Created: {sma_column}")
    print(f"Created: {median_column}")


# ============================================================
# 10. CREATE RELATIVE VOLUME FEATURES
# ============================================================

print("\nCalculating relative volume...")

for period in ROLLING_PERIODS:

    average_column = f"volume_sma_{period}_obs"

    feature_name = f"volume_vs_sma_{period}_obs"

    # Measures how far current volume is above or below
    # its recent average.
    #
    # The feature is undefined when the average volume is zero.

    df[feature_name] = (
        df["volume"]
        .div(df[average_column])
        .sub(1)
        .where(df[average_column].gt(0))
    )

    print(f"Created: {feature_name}")


# ============================================================
# 11. CREATE ROLLING TRADING ACTIVITY FEATURES
# ============================================================

print("\nCalculating recent trading activity rates...")

# Important:
# Positive volume = 1
# Zero volume = 0
# Missing volume = NaN
#
# Missing observations are excluded from the activity-rate
# denominator rather than being treated as zero-volume days.

activity_indicator = (
    df["volume"].gt(0).astype(float)
)

activity_indicator.loc[
    df["volume"].isna()
] = np.nan

df["_activity_indicator"] = activity_indicator


# Number of recorded observations available for each stock.

observation_number = (
    df.groupby("code", sort=False)
    .cumcount()
    + 1
)

for period in ROLLING_PERIODS:

    active_count_column = (
        f"active_volume_days_{period}_obs"
    )

    known_count_column = (
        f"known_volume_observations_{period}_obs"
    )

    coverage_column = (
        f"volume_coverage_{period}_obs"
    )

    activity_rate_column = (
        f"trading_activity_rate_{period}_obs"
    )

    active_count = (
        df.groupby(
            "code",
            sort=False,
        )["_activity_indicator"]
        .transform(
            lambda values: values.rolling(
                window=period,
                min_periods=1,
            ).sum()
        )
    )

    known_count = (
        df.groupby(
            "code",
            sort=False,
        )["_activity_indicator"]
        .transform(
            lambda values: values.rolling(
                window=period,
                min_periods=1,
            ).count()
        )
    )

    # During the first few observations, use the number
    # of observations actually available rather than
    # assuming a complete window already exists.

    available_window_size = observation_number.clip(
        upper=period
    )

    df[active_count_column] = active_count

    df[known_count_column] = known_count

    df[coverage_column] = (
        known_count / available_window_size
    )

    df[activity_rate_column] = (
        active_count
        .div(known_count)
        .where(known_count > 0)
    )

    print(f"Created: {active_count_column}")
    print(f"Created: {known_count_column}")
    print(f"Created: {coverage_column}")
    print(f"Created: {activity_rate_column}")


# Remove temporary calculation column.

df.drop(
    columns=["_activity_indicator"],
    inplace=True,
)


# ============================================================
# 12. CREATE ESTIMATED TRADED-VALUE PROXY
# ============================================================

print("\nCalculating estimated traded-value proxy...")

# This is price multiplied by recorded volume.
# It is an approximation, not verified exchange turnover.

valid_value_proxy = (
    df["day_price"].gt(0)
    & df["volume"].ge(0)
    & df["volume"].notna()
)

df["estimated_traded_value_proxy"] = np.nan

df.loc[
    valid_value_proxy,
    "estimated_traded_value_proxy",
] = (
    df.loc[valid_value_proxy, "day_price"]
    * df.loc[valid_value_proxy, "volume"]
)

df["log_estimated_traded_value_proxy"] = np.log1p(
    df["estimated_traded_value_proxy"]
)


# ============================================================
# 13. VALIDATE CREATED FEATURES
# ============================================================

print("\n" + "=" * 75)
print("VOLUME FEATURE VALIDATION")
print("=" * 75)

feature_columns = [

    "volume_available_flag",
    "volume_missing_flag",
    "positive_volume_flag",
    "zero_volume_flag",
    "log_volume",

    *[
        f"volume_lag_{period}_obs"
        for period in VOLUME_LAGS
    ],

    "volume_change_1_obs",
    "volume_change_5_obs",

    *[
        f"volume_sma_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    *[
        f"volume_median_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    *[
        f"volume_vs_sma_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    *[
        f"active_volume_days_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    *[
        f"known_volume_observations_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    *[
        f"volume_coverage_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    *[
        f"trading_activity_rate_{period}_obs"
        for period in ROLLING_PERIODS
    ],

    "estimated_traded_value_proxy",
    "log_estimated_traded_value_proxy",
]


# Check for infinite values.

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


# Create a feature-quality report.

quality_rows = []

for column in feature_columns:

    missing_count = df[column].isna().sum()

    quality_rows.append({

        "feature": column,

        "total_records": len(df),

        "available_values": df[column].notna().sum(),

        "missing_values": missing_count,

        "missing_pct": (
            missing_count / len(df) * 100
        ),

        "infinite_values": infinite_counts[column],

    })


quality_report = pd.DataFrame(
    quality_rows
)

print(
    quality_report.round(2).to_string(index=False)
)


# ============================================================
# 14. VALIDATE VOLUME STATUS COUNTS
# ============================================================

print("\n" + "=" * 75)
print("VOLUME STATUS SUMMARY")
print("=" * 75)

print(
    f"Records with known volume: "
    f"{df['volume_available_flag'].sum():,}"
)

print(
    f"Records with missing volume: "
    f"{df['volume_missing_flag'].sum():,}"
)

print(
    f"Records with positive volume: "
    f"{df['positive_volume_flag'].sum():,}"
)

print(
    f"Records with zero volume: "
    f"{df['zero_volume_flag'].sum():,}"
)

if (
    df["volume_available_flag"]
    + df["volume_missing_flag"]
).ne(1).any():

    raise ValueError(
        "Volume availability flags do not reconcile."
    )

if (
    df["positive_volume_flag"]
    + df["zero_volume_flag"]
).ne(df["volume_available_flag"]).any():

    raise ValueError(
        "Positive and zero volume flags do not reconcile."
    )


# ============================================================
# 15. VALIDATE DATASET RECONCILIATION
# ============================================================

print("\n" + "=" * 75)
print("DATASET RECONCILIATION")
print("=" * 75)

print(f"Original price feature records: {original_records:,}")

print(f"Final volume feature records: {len(df):,}")

print(f"Unique stock codes: {df['code'].nunique()}")

print(
    "Repeated stock/date combinations: "
    f"{df.duplicated(['code', 'date']).sum()}"
)

if len(df) != original_records:

    raise ValueError(
        "Record count changed during volume feature creation."
    )

if df["code"].nunique() != 107:

    raise ValueError(
        "Not all 107 stock codes remain."
    )

if df.duplicated(["code", "date"]).any():

    raise ValueError(
        "Repeated stock/date combinations found."
    )


# ============================================================
# 16. SAVE FEATURE DATASET AND QUALITY REPORT
# ============================================================

print("\nSaving volume feature dataset...")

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
# 17. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("VOLUME FEATURE ENGINEERING COMPLETED")
print("=" * 75)

print("\nGenerated volume features:")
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
    "Missing volume was never converted to zero."
)

print(
    "Zero volume and missing volume remain separate."
)

print(
    "Rolling activity rates use known-volume observations "
    "as their denominator."
)

print(
    "Estimated traded value is a price-times-volume proxy, "
    "not verified exchange turnover."
)

print(
    "No original datasets or previous feature files "
    "were modified."
)

print(
    "No future prediction targets have been created yet."
)

print("=" * 75)
