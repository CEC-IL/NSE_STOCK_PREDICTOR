
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_master_standardized.csv"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

STOCK_REPORT = (
    REPORT_DIR / "feature_data_quality_by_stock.csv"
)

ANNUAL_REPORT = (
    REPORT_DIR / "feature_data_quality_by_year.csv"
)

DUPLICATE_REPORT = (
    REPORT_DIR / "feature_duplicate_stock_dates.csv"
)

PRICE_REPORT = (
    REPORT_DIR / "feature_price_series_comparison.csv"
)


# ============================================================
# 2. LOAD MASTER DATASET
# ============================================================

print("=" * 75)
print("FEATURE ENGINEERING - DATA READINESS INSPECTION")
print("=" * 75)

print("\nLoading master dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Original records: {len(df):,}")
print(f"Original columns: {len(df.columns)}")


# ============================================================
# 3. VALIDATE REQUIRED COLUMNS
# ============================================================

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


# ============================================================
# 4. STANDARDIZE DATA TYPES
# ============================================================

print("\nStandardizing data types...")

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df["code"] = df["code"].astype("string").str.strip()

df["name"] = df["name"].astype("string").str.strip()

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


# ============================================================
# 5. BASIC DATA QUALITY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("BASIC DATA QUALITY")
print("=" * 75)

print(f"Total records: {len(df):,}")
print(f"Unique stock codes: {df['code'].nunique()}")
print(f"Invalid dates: {df['date'].isna().sum():,}")
print(f"Missing stock codes: {df['code'].isna().sum():,}")

valid_dates = df["date"].dropna()

if not valid_dates.empty:

    print(f"Earliest date: {valid_dates.min().date()}")
    print(f"Latest date: {valid_dates.max().date()}")


# ============================================================
# 6. COLUMN MISSING-VALUE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("MISSING-VALUE SUMMARY")
print("=" * 75)

quality_rows = []

for column in numeric_columns:

    missing = df[column].isna().sum()

    zero_count = (
        df[column].eq(0).sum()
    )

    nonpositive_count = (
        df[column].le(0).sum()
        & df[column].notna()
    )

    quality_rows.append({
        "column": column,
        "total_records": len(df),
        "available_values": df[column].notna().sum(),
        "missing_values": missing,
        "missing_pct": (
            missing / len(df) * 100
        ),
        "zero_values": zero_count,
        "nonpositive_values": (
            (df[column].le(0) & df[column].notna()).sum()
        ),
    })

quality_summary = pd.DataFrame(quality_rows)

print(
    quality_summary[
        [
            "column",
            "available_values",
            "missing_values",
            "missing_pct",
            "zero_values",
            "nonpositive_values",
        ]
    ].round(2).to_string(index=False)
)


# ============================================================
# 7. IDENTIFY REPEATED STOCK/DATE RECORDS
# ============================================================

print("\n" + "=" * 75)
print("REPEATED STOCK/DATE RECORDS")
print("=" * 75)

valid_identifier = (
    df["date"].notna()
    & df["code"].notna()
    & df["code"].ne("")
)

identifier_data = df.loc[valid_identifier].copy()

duplicate_mask = identifier_data.duplicated(
    ["code", "date"],
    keep=False,
)

duplicate_records = identifier_data.loc[
    duplicate_mask
].copy()

duplicate_groups = (
    duplicate_records.groupby(
        ["code", "date"],
        as_index=False,
    )
    .size()
)

print(
    "Repeated stock/date groups: "
    f"{len(duplicate_groups):,}"
)

print(
    "Records belonging to repeated groups: "
    f"{len(duplicate_records):,}"
)

print(
    "Extra records beyond one per stock/date: "
    f"{len(duplicate_records) - len(duplicate_groups):,}"
)

if not duplicate_records.empty:

    duplicate_records = duplicate_records.sort_values(
        ["code", "date"]
    )


# ============================================================
# 8. CREATE UNAMBIGUOUS OBSERVATION DATA
# ============================================================

# Do not arbitrarily choose or average repeated records.
#
# For this diagnostic only, all records belonging to a
# repeated stock/date group are excluded.
#
# The original master dataset remains unchanged.

unique_observations = identifier_data.loc[
    ~duplicate_mask
].copy()

unique_observations = unique_observations.sort_values(
    ["code", "date"]
).reset_index(drop=True)

print("\nUnique stock/date observations:")
print(f"{len(unique_observations):,}")

print(
    "Repeated stock/date records excluded from "
    "next-observation diagnostics:"
    f" {len(duplicate_records):,}"
)


# ============================================================
# 9. STOCK-LEVEL PRICE COVERAGE
# ============================================================

print("\n" + "=" * 75)
print("PRICE DATA COVERAGE BY STOCK")
print("=" * 75)

stock_summary = (
    identifier_data.groupby("code")
    .agg(
        name=("name", "first"),
        records=("date", "size"),
        unique_dates=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        day_price_available=("day_price", "count"),
        adjusted_price_available=("adjusted_price", "count"),
        previous_price_available=("previous", "count"),
        volume_available=("volume", "count"),
    )
    .reset_index()
)

stock_summary["day_price_coverage_pct"] = (
    stock_summary["day_price_available"]
    / stock_summary["records"]
    * 100
)

stock_summary["adjusted_price_coverage_pct"] = (
    stock_summary["adjusted_price_available"]
    / stock_summary["records"]
    * 100
)

stock_summary["volume_coverage_pct"] = (
    stock_summary["volume_available"]
    / stock_summary["records"]
    * 100
)

duplicate_counts = (
    duplicate_groups.groupby("code")
    .size()
    .rename("repeated_stock_date_groups")
)

stock_summary = stock_summary.merge(
    duplicate_counts,
    on="code",
    how="left",
)

stock_summary["repeated_stock_date_groups"] = (
    stock_summary["repeated_stock_date_groups"]
    .fillna(0)
    .astype(int)
)

stock_summary = stock_summary.sort_values(
    "adjusted_price_coverage_pct"
)

print(
    stock_summary[
        [
            "code",
            "records",
            "day_price_coverage_pct",
            "adjusted_price_coverage_pct",
            "volume_coverage_pct",
            "repeated_stock_date_groups",
        ]
    ].round(2).to_string(index=False)
)


# ============================================================
# 10. ANNUAL PRICE COVERAGE
# ============================================================

print("\n" + "=" * 75)
print("ANNUAL PRICE DATA COVERAGE")
print("=" * 75)

annual_data = identifier_data.dropna(
    subset=["date"]
).copy()

annual_data["year"] = (
    annual_data["date"].dt.year
)

annual_summary = (
    annual_data.groupby("year")
    .agg(
        records=("code", "size"),
        unique_stocks=("code", "nunique"),
        day_price_available=("day_price", "count"),
        adjusted_price_available=("adjusted_price", "count"),
        volume_available=("volume", "count"),
    )
    .reset_index()
)

annual_summary["day_price_coverage_pct"] = (
    annual_summary["day_price_available"]
    / annual_summary["records"]
    * 100
)

annual_summary["adjusted_price_coverage_pct"] = (
    annual_summary["adjusted_price_available"]
    / annual_summary["records"]
    * 100
)

annual_summary["volume_coverage_pct"] = (
    annual_summary["volume_available"]
    / annual_summary["records"]
    * 100
)

print(
    annual_summary.round(2).to_string(index=False)
)


# ============================================================
# 11. NEXT-OBSERVATION TARGET READINESS
# ============================================================

print("\n" + "=" * 75)
print("NEXT-OBSERVATION PRICE TARGET READINESS")
print("=" * 75)

target_rows = []

for price_column in ["day_price", "adjusted_price"]:

    current_price = unique_observations[price_column]

    next_price = (
        unique_observations.groupby("code")[price_column]
        .shift(-1)
    )

    valid_pairs = (
        current_price.gt(0)
        & next_price.gt(0)
    )

    target_rows.append({
        "price_series": price_column,
        "unique_stock_date_records": len(unique_observations),
        "valid_next_observation_pairs": int(
            valid_pairs.sum()
        ),
        "invalid_or_missing_pairs": int(
            len(unique_observations) - valid_pairs.sum()
        ),
        "valid_pair_pct": (
            valid_pairs.sum()
            / len(unique_observations)
            * 100
            if len(unique_observations) > 0
            else 0
        ),
    })

target_summary = pd.DataFrame(target_rows)

print(
    target_summary.round(2).to_string(index=False)
)


# ============================================================
# 12. COMPARE DAY PRICE AND ADJUSTED PRICE
# ============================================================

print("\n" + "=" * 75)
print("DAY PRICE VS ADJUSTED PRICE")
print("=" * 75)

both_prices = unique_observations[
    unique_observations["day_price"].gt(0)
    & unique_observations["adjusted_price"].gt(0)
].copy()

both_prices["adjusted_to_day_price_ratio"] = (
    both_prices["adjusted_price"]
    / both_prices["day_price"]
)

price_comparison = (
    both_prices.groupby("code")
    .agg(
        overlapping_price_records=(
            "adjusted_to_day_price_ratio",
            "count",
        ),
        median_adjusted_to_day_price_ratio=(
            "adjusted_to_day_price_ratio",
            "median",
        ),
        minimum_ratio=(
            "adjusted_to_day_price_ratio",
            "min",
        ),
        maximum_ratio=(
            "adjusted_to_day_price_ratio",
            "max",
        ),
    )
    .reset_index()
)

print(
    price_comparison.head(20).round(5).to_string(index=False)
)


# ============================================================
# 13. SAVE INSPECTION REPORTS
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

stock_summary.to_csv(
    STOCK_REPORT,
    index=False,
)

annual_summary.to_csv(
    ANNUAL_REPORT,
    index=False,
)

duplicate_records.to_csv(
    DUPLICATE_REPORT,
    index=False,
)

price_comparison.to_csv(
    PRICE_REPORT,
    index=False,
)


# ============================================================
# 14. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("INSPECTION REPORTS SAVED")
print("=" * 75)

print(STOCK_REPORT)
print(ANNUAL_REPORT)
print(DUPLICATE_REPORT)
print(PRICE_REPORT)

print("\nIMPORTANT NOTES:")

print(
    "No records were deleted from the master dataset."
)

print(
    "Repeated stock/date groups were excluded only "
    "from next-observation target diagnostics."
)

print(
    "No missing prices or volumes were filled."
)

print(
    "No prediction features or target labels have "
    "been created yet."
)

print("=" * 75)
