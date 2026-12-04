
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
    / "nse_volume_features.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_modeling_dataset.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

TARGET_SUMMARY_FILE = (
    REPORT_DIR / "prediction_target_summary.csv"
)

STOCK_TARGET_FILE = (
    REPORT_DIR / "prediction_targets_by_stock.csv"
)


# ============================================================
# 2. LOAD COMBINED FEATURE DATASET
# ============================================================

print("=" * 75)
print("CREATING NEXT-OBSERVATION PREDICTION TARGETS")
print("=" * 75)

print("\nLoading combined price and volume features...")

df = pd.read_csv(INPUT_FILE)

original_records = len(df)

print(f"Records loaded: {original_records:,}")


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
# ============================================================

print("\nValidating input data...")

required_columns = [
    "date",
    "code",
    "day_price",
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
# 4. STANDARDIZE DATA TYPES
# ============================================================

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

if df["date"].isna().any():
    raise ValueError("Invalid dates found.")

if df["code"].isna().any():
    raise ValueError("Missing stock codes found.")

if (
    df["day_price"].notna()
    & (df["day_price"] <= 0)
).any():

    raise ValueError(
        "Non-positive day prices found."
    )

if df.duplicated(["code", "date"]).any():

    raise ValueError(
        "Duplicate stock/date combinations found."
    )


# ============================================================
# 5. SORT OBSERVATIONS CHRONOLOGICALLY
# ============================================================

print("\nSorting observations by stock and date...")

df = df.sort_values(
    ["code", "date"]
).reset_index(drop=True)


# ============================================================
# 6. CREATE NEXT-OBSERVATION DATE
# ============================================================

print("\nCreating next-observation dates...")

grouped = df.groupby(
    "code",
    sort=False,
)

df["target_next_observation_date"] = (
    grouped["date"].shift(-1)
)

df["target_days_to_next_observation"] = (
    df["target_next_observation_date"]
    - df["date"]
).dt.days


# ============================================================
# 7. CREATE NEXT-OBSERVATION PRICE TARGET
# ============================================================

print("\nCreating next-observation price target...")

# Shift within each stock.
# Never use the next record from another stock.

df["target_next_price"] = (
    grouped["day_price"].shift(-1)
)


# ============================================================
# 8. CREATE NEXT-OBSERVATION RETURN TARGET
# ============================================================

print("\nCreating next-observation return target...")

valid_price_pairs = (
    df["day_price"].notna()
    & df["target_next_price"].notna()
    & (df["day_price"] > 0)
    & (df["target_next_price"] > 0)
)

df["target_next_return"] = np.nan

df.loc[
    valid_price_pairs,
    "target_next_return",
] = (
    df.loc[
        valid_price_pairs,
        "target_next_price",
    ]
    / df.loc[
        valid_price_pairs,
        "day_price",
    ]
    - 1
)

df["target_next_return_pct"] = (
    df["target_next_return"] * 100
)


# ============================================================
# 9. CREATE NEXT-OBSERVATION DIRECTION TARGET
# ============================================================

print("\nCreating next-observation direction target...")

# Numeric encoding:
#
#  1 = Up
#  0 = Unchanged
# -1 = Down
#
# Missing target values remain missing.

direction = pd.Series(
    pd.NA,
    index=df.index,
    dtype="Int8",
)

up = (
    valid_price_pairs
    & (
        df["target_next_price"]
        > df["day_price"]
    )
)

down = (
    valid_price_pairs
    & (
        df["target_next_price"]
        < df["day_price"]
    )
)

unchanged = (
    valid_price_pairs
    & (
        df["target_next_price"]
        == df["day_price"]
    )
)

direction.loc[up] = 1
direction.loc[unchanged] = 0
direction.loc[down] = -1

df["target_direction"] = direction


# Human-readable direction labels.

direction_labels = pd.Series(
    pd.NA,
    index=df.index,
    dtype="string",
)

direction_labels.loc[up] = "Up"
direction_labels.loc[down] = "Down"
direction_labels.loc[unchanged] = "Unchanged"

df["target_direction_label"] = direction_labels


# ============================================================
# 10. VALIDATE TARGET DATES
# ============================================================

print("\nValidating future observation dates...")

valid_next_dates = (
    df["target_next_observation_date"].notna()
)

invalid_next_dates = (
    valid_next_dates
    & (
        df["target_next_observation_date"]
        <= df["date"]
    )
)

if invalid_next_dates.any():

    raise ValueError(
        "Next-observation dates are not later "
        "than current observation dates."
    )

negative_gaps = (
    df["target_days_to_next_observation"]
    .dropna()
    < 1
)

if negative_gaps.any():

    raise ValueError(
        "Invalid next-observation time gaps found."
    )


# ============================================================
# 11. VALIDATE TARGET CALCULATIONS
# ============================================================

print("\nValidating target calculations...")

if df.loc[
    valid_price_pairs,
    "target_next_return",
].isna().any():

    raise ValueError(
        "Missing returns found for valid price pairs."
    )

if df["target_next_return"].isin(
    [np.inf, -np.inf]
).any():

    raise ValueError(
        "Infinite next-observation returns found."
    )

expected_direction = np.select(
    [
        df["target_next_price"] > df["day_price"],
        df["target_next_price"] < df["day_price"],
        df["target_next_price"] == df["day_price"],
    ],
    [
        1,
        -1,
        0,
    ],
    default=99,
)

expected_direction = pd.Series(
    expected_direction,
    index=df.index,
)

direction_mismatch = (
    valid_price_pairs
    & (
        df["target_direction"].astype("float64")
        != expected_direction
    )
)

if direction_mismatch.any():

    raise ValueError(
        "Direction targets do not match price movements."
    )


# ============================================================
# 12. CREATE OVERALL TARGET SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("OVERALL PREDICTION TARGET SUMMARY")
print("=" * 75)

direction_counts = (
    df["target_direction_label"]
    .value_counts(dropna=False)
)

target_summary = pd.DataFrame({

    "target": [
        "Next-observation price",
        "Next-observation return",
        "Next-observation direction",
    ],

    "available_records": [
        df["target_next_price"].notna().sum(),
        df["target_next_return"].notna().sum(),
        df["target_direction_label"].notna().sum(),
    ],

    "missing_records": [
        df["target_next_price"].isna().sum(),
        df["target_next_return"].isna().sum(),
        df["target_direction_label"].isna().sum(),
    ],

})

print(
    target_summary.to_string(index=False)
)

print("\nDIRECTION CLASS DISTRIBUTION:")

print(
    direction_counts.to_string()
)


# ============================================================
# 13. CREATE STOCK-LEVEL TARGET SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("PREDICTION TARGETS BY STOCK")
print("=" * 75)

stock_target_summary = (
    df.groupby("code")
    .agg(
        name=("name", "first"),
        liquidity_class=("liquidity_class", "first"),
        observations=("date", "size"),
        available_next_prices=("target_next_price", "count"),
        available_direction_targets=(
            "target_direction_label",
            "count",
        ),
        first_date=("date", "min"),
        last_date=("date", "max"),
        median_days_to_next_observation=(
            "target_days_to_next_observation",
            "median",
        ),
    )
    .reset_index()
)

direction_pivot = (
    df.groupby(
        ["code", "target_direction_label"],
        dropna=False,
    )
    .size()
    .unstack(fill_value=0)
)

for label in ["Up", "Down", "Unchanged"]:

    if label not in direction_pivot.columns:
        direction_pivot[label] = 0

direction_pivot = direction_pivot[
    ["Up", "Down", "Unchanged"]
].reset_index()

stock_target_summary = stock_target_summary.merge(
    direction_pivot,
    on="code",
    how="left",
    validate="one_to_one",
)

print(
    stock_target_summary.head(20).to_string(
        index=False
    )
)


# ============================================================
# 14. FINAL DATASET RECONCILIATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL TARGET DATASET VALIDATION")
print("=" * 75)

print(f"Original feature records: {original_records:,}")

print(f"Final modelling records: {len(df):,}")

print(f"Unique stock codes: {df['code'].nunique()}")

print(
    "Repeated stock/date combinations: "
    f"{df.duplicated(['code', 'date']).sum()}"
)

print(
    "Available next-price targets: "
    f"{df['target_next_price'].notna().sum():,}"
)

print(
    "Available direction targets: "
    f"{df['target_direction_label'].notna().sum():,}"
)

if len(df) != original_records:

    raise ValueError(
        "Record count changed during target creation."
    )

if df["code"].nunique() != 107:

    raise ValueError(
        "Not all 107 stock codes remain."
    )

if df.duplicated(["code", "date"]).any():

    raise ValueError(
        "Duplicate stock/date combinations found."
    )

if (
    df["target_direction_label"].notna().sum()
    != valid_price_pairs.sum()
):

    raise ValueError(
        "Direction target count does not match valid price pairs."
    )


# ============================================================
# 15. SAVE MODELLING DATASET AND REPORTS
# ============================================================

print("\nSaving modelling dataset and target reports...")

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

target_summary.to_csv(
    TARGET_SUMMARY_FILE,
    index=False,
)

stock_target_summary.to_csv(
    STOCK_TARGET_FILE,
    index=False,
)


# ============================================================
# 16. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("PREDICTION TARGET CREATION COMPLETED")
print("=" * 75)

print("\nSaved files:")

print(OUTPUT_FILE)
print(TARGET_SUMMARY_FILE)
print(STOCK_TARGET_FILE)

print("\nTARGET DEFINITIONS:")

print(
    "target_next_price = next recorded day_price "
    "for the same stock."
)

print(
    "target_next_return = next price / current price - 1."
)

print(
    "target_direction: 1 = Up, 0 = Unchanged, -1 = Down."
)

print("\nIMPORTANT NOTES:")

print(
    "Targets are calculated separately for each stock."
)

print(
    "The final observation for each stock has no "
    "next-observation target."
)

print(
    "Observations with missing current or next prices "
    "have no valid direction target."
)

print(
    "No records have been deleted or modified."
)

print(
    "Liquidity classification is retained as metadata. "
    "It must not be used as a predictor because it was "
    "calculated using the full historical period."
)

print(
    "Future target columns must never be included "
    "as model input features."
)

print(
    "No model training or random train/test splitting "
    "has been performed."
)

print("=" * 75)
