
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_master_standardized.csv"
)

LIQUIDITY_FILE = (
    PROJECT_ROOT
    / "reports"
    / "liquidity"
    / "ordinary_share_liquidity_classification.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

FEATURE_BASE_FILE = (
    OUTPUT_DIR / "nse_feature_base.csv"
)

EXCLUDED_DUPLICATES_FILE = (
    REPORT_DIR / "excluded_duplicate_stock_dates.csv"
)


# ============================================================
# 2. LOAD MASTER DATASET
# ============================================================

print("=" * 75)
print("PREPARING FEATURE ENGINEERING BASE DATASET")
print("=" * 75)

print("\nLoading standardized master dataset...")

df = pd.read_csv(DATA_FILE)

original_records = len(df)

print(f"Original records: {original_records:,}")


# ============================================================
# 3. VALIDATE AND STANDARDIZE DATA
# ============================================================

print("\nValidating required columns...")

required_columns = [
    "date",
    "code",
    "name",
    "day_price",
    "adjusted_price",
    "previous",
    "day_low",
    "day_high",
    "change",
    "change_pct",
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

df["name"] = (
    df["name"].astype("string").str.strip()
)

numeric_columns = [
    "day_price",
    "adjusted_price",
    "previous",
    "day_low",
    "day_high",
    "change",
    "change_pct",
    "volume",
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )


if df["date"].isna().any():
    raise ValueError("Invalid dates found.")

if df["code"].isna().any() or df["code"].eq("").any():
    raise ValueError("Missing stock codes found.")


# ============================================================
# 4. CHECK PRICE VALUES
# ============================================================

print("\nChecking day prices...")

invalid_prices = (
    df["day_price"].notna()
    & (df["day_price"] <= 0)
)

if invalid_prices.any():

    raise ValueError(
        f"Non-positive day prices found: "
        f"{invalid_prices.sum()}"
    )

print(
    f"Missing day prices: {df['day_price'].isna().sum():,}"
)

print(
    "Non-positive day prices: "
    f"{invalid_prices.sum():,}"
)


# ============================================================
# 5. IDENTIFY REPEATED STOCK/DATE RECORDS
# ============================================================

print("\nIdentifying repeated stock/date groups...")

duplicate_mask = df.duplicated(
    subset=["code", "date"],
    keep=False,
)

excluded_duplicates = df.loc[
    duplicate_mask
].copy()

# Add the size of each repeated stock/date group
# to the audit report.

excluded_duplicates["duplicate_group_size"] = (
    excluded_duplicates.groupby(
        ["code", "date"]
    )["code"].transform("size")
)

duplicate_groups = (
    excluded_duplicates[
        ["code", "date"]
    ].drop_duplicates()
)

print(
    f"Repeated stock/date groups: "
    f"{len(duplicate_groups):,}"
)

print(
    f"Records excluded from modelling base: "
    f"{len(excluded_duplicates):,}"
)


# ============================================================
# 6. CREATE UNAMBIGUOUS FEATURE BASE
# ============================================================

print("\nCreating unambiguous modelling dataset...")

# Exclude every source record belonging to a repeated
# stock/date group.
#
# We do not average or arbitrarily choose prices.
# The original master dataset remains unchanged.

feature_base = df.loc[
    ~duplicate_mask
].copy()


# ============================================================
# 7. ADD OVERALL LIQUIDITY CLASSIFICATION
# ============================================================

print("\nAdding existing liquidity classifications...")

liquidity = pd.read_csv(LIQUIDITY_FILE)

required_liquidity_columns = [
    "code",
    "liquidity_class",
]

missing_liquidity_columns = [
    column
    for column in required_liquidity_columns
    if column not in liquidity.columns
]

if missing_liquidity_columns:
    raise ValueError(
        "Missing columns in liquidity classification: "
        f"{missing_liquidity_columns}"
    )

liquidity["code"] = (
    liquidity["code"].astype("string").str.strip()
)

if liquidity["code"].duplicated().any():
    raise ValueError(
        "Duplicate codes in liquidity classification."
    )

liquidity_lookup = liquidity[
    ["code", "liquidity_class"]
].copy()

feature_base = feature_base.merge(
    liquidity_lookup,
    on="code",
    how="left",
    validate="many_to_one",
)

feature_base["liquidity_class"] = (
    feature_base["liquidity_class"]
    .fillna("Not classified")
)


# ============================================================
# 8. SORT STOCK OBSERVATIONS CHRONOLOGICALLY
# ============================================================

print("\nSorting observations by stock and date...")

feature_base = feature_base.sort_values(
    ["code", "date"]
).reset_index(drop=True)


# Create a sequential observation number for each stock.
#
# This is a record-order identifier, not a trading-day number.

feature_base["observation_number"] = (
    feature_base.groupby("code")
    .cumcount()
    + 1
)


# Calculate elapsed calendar days since the previous
# recorded observation for the same stock.
#
# This helps us later identify irregular observation gaps.

feature_base["days_since_previous_observation"] = (
    feature_base.groupby("code")["date"]
    .diff()
    .dt.days
)


# ============================================================
# 9. VALIDATE THE PREPARED DATASET
# ============================================================

print("\n" + "=" * 75)
print("FEATURE BASE VALIDATION")
print("=" * 75)

print(f"Original master records: {original_records:,}")

print(
    "Records excluded because of repeated stock/date groups: "
    f"{len(excluded_duplicates):,}"
)

print(
    f"Final feature base records: {len(feature_base):,}"
)

print(
    f"Unique stock codes: {feature_base['code'].nunique()}"
)

print(
    "Repeated stock/date combinations remaining: "
    f"{feature_base.duplicated(['code', 'date']).sum()}"
)

print(
    "Missing day prices retained: "
    f"{feature_base['day_price'].isna().sum():,}"
)

print("\nLiquidity classification counts:")

print(
    feature_base.groupby(
        ["code", "liquidity_class"]
    ).size().reset_index(name="records")
    ["liquidity_class"].value_counts()
    .to_string()
)


if feature_base.duplicated(["code", "date"]).any():
    raise ValueError(
        "Repeated stock/date combinations remain."
    )

if feature_base["code"].nunique() != 107:
    raise ValueError(
        "The feature base does not contain all 107 stock codes."
    )

if (
    len(feature_base) + len(excluded_duplicates)
    != original_records
):
    raise ValueError(
        "Record reconciliation failed."
    )


# ============================================================
# 10. SAVE DATASETS
# ============================================================

print("\nSaving prepared datasets...")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

feature_base.to_csv(
    FEATURE_BASE_FILE,
    index=False,
)

excluded_duplicates.to_csv(
    EXCLUDED_DUPLICATES_FILE,
    index=False,
)


# ============================================================
# 11. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("FEATURE BASE PREPARATION COMPLETED")
print("=" * 75)

print("\nFeature base:")
print(FEATURE_BASE_FILE)

print("\nExcluded duplicate audit:")
print(EXCLUDED_DUPLICATES_FILE)

print("\nIMPORTANT NOTES:")

print(
    "All 107 stock codes have been retained."
)

print(
    "Repeated stock/date groups were excluded only "
    "from the modelling base."
)

print(
    "Missing volume remains missing."
)

print(
    "Zero volume remains zero."
)

print(
    "Missing prices have not been filled."
)

print(
    "Existing liquidity classifications were added "
    "as metadata where available."
)

print(
    "The original standardized master dataset "
    "has not been modified."
)

print("=" * 75)
