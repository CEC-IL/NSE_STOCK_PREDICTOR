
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

REPORT_DIR = PROJECT_ROOT / "reports" / "liquidity"

RECORDS_OUTPUT = (
    REPORT_DIR / "weekend_dated_source_records.csv"
)

ANNUAL_OUTPUT = (
    REPORT_DIR / "weekend_dated_records_by_year.csv"
)

STOCK_OUTPUT = (
    REPORT_DIR / "weekend_dated_records_by_stock.csv"
)

DATE_OUTPUT = (
    REPORT_DIR / "weekend_dated_records_by_date.csv"
)


# ============================================================
# 2. LOAD MASTER DATA
# ============================================================

print("=" * 75)
print("WEEKEND-DATED SOURCE RECORD INVESTIGATION")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "date",
    "code",
    "name",
    "day_price",
    "adjusted_price",
    "volume",
]

missing_columns = [
    column for column in required_columns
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

for column in [
    "day_price",
    "adjusted_price",
    "volume",
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

df["code"] = df["code"].astype("string").str.strip()


# ============================================================
# 3. IDENTIFY WEEKEND RECORDS
# ============================================================

print("\nIdentifying Saturday and Sunday records...")

valid_dates = df["date"].notna()

# Monday = 0, ..., Friday = 4, Saturday = 5, Sunday = 6.

df["day_of_week"] = df["date"].dt.day_of_week

weekend = df.loc[
    valid_dates & (df["day_of_week"] >= 5)
].copy()

weekend["year"] = weekend["date"].dt.year

weekend["weekday_name"] = (
    weekend["date"].dt.day_name()
)

print(f"Master dataset records: {len(df):,}")
print(f"Weekend-dated source records: {len(weekend):,}")
print(f"Unique weekend dates: {weekend['date'].nunique():,}")
print(f"Affected stock codes: {weekend['code'].nunique():,}")


# ============================================================
# 4. SUMMARIZE WEEKEND RECORDS BY YEAR
# ============================================================

print("\n" + "=" * 75)
print("WEEKEND-DATED RECORDS BY YEAR")
print("=" * 75)

if weekend.empty:
    raise ValueError("No weekend records were found.")

annual = (
    weekend.groupby("year")
    .agg(
        source_records=("code", "size"),
        unique_weekend_dates=("date", "nunique"),
        affected_stocks=("code", "nunique"),
        records_with_day_price=("day_price", "count"),
        records_with_adjusted_price=("adjusted_price", "count"),
        records_with_volume=("volume", "count"),
        positive_volume_records=(
            "volume",
            lambda values: (values > 0).sum(),
        ),
        zero_volume_records=(
            "volume",
            lambda values: (values == 0).sum(),
        ),
    )
    .reset_index()
)

print(annual.to_string(index=False))


# ============================================================
# 5. SUMMARIZE WEEKEND RECORDS BY STOCK
# ============================================================

print("\n" + "=" * 75)
print("WEEKEND-DATED RECORDS BY STOCK")
print("=" * 75)

stock = (
    weekend.groupby("code")
    .agg(
        name=("name", "first"),
        source_records=("date", "size"),
        unique_weekend_dates=("date", "nunique"),
        first_weekend_date=("date", "min"),
        last_weekend_date=("date", "max"),
        records_with_day_price=("day_price", "count"),
        records_with_adjusted_price=("adjusted_price", "count"),
        records_with_volume=("volume", "count"),
        positive_volume_records=(
            "volume",
            lambda values: (values > 0).sum(),
        ),
        zero_volume_records=(
            "volume",
            lambda values: (values == 0).sum(),
        ),
    )
    .reset_index()
    .sort_values(
        "source_records",
        ascending=False,
    )
)

print(stock.to_string(index=False))


# ============================================================
# 6. SUMMARIZE WEEKEND RECORDS BY DATE
# ============================================================

print("\n" + "=" * 75)
print("WEEKEND DATES WITH THE MOST SOURCE RECORDS")
print("=" * 75)

date_summary = (
    weekend.groupby(
        ["date", "weekday_name"]
    )
    .agg(
        source_records=("code", "size"),
        affected_stocks=("code", "nunique"),
        positive_volume_records=(
            "volume",
            lambda values: (values > 0).sum(),
        ),
    )
    .reset_index()
    .sort_values(
        ["source_records", "date"],
        ascending=[False, True],
    )
)

print(date_summary.head(30).to_string(index=False))


# ============================================================
# 7. CHECK REPEATED STOCK/DATE RECORDS
# ============================================================

print("\n" + "=" * 75)
print("REPEATED STOCK/DATE GROUPS WITH WEEKEND DATES")
print("=" * 75)

weekend_duplicate_groups = (
    weekend.groupby(["code", "date"])
    .size()
    .reset_index(name="records")
)

weekend_duplicate_groups = weekend_duplicate_groups[
    weekend_duplicate_groups["records"] > 1
]

print(
    "Weekend stock/date groups with multiple source records: "
    f"{len(weekend_duplicate_groups):,}"
)

print(
    "Records in those repeated groups: "
    f"{weekend_duplicate_groups['records'].sum():,}"
)

if not weekend_duplicate_groups.empty:

    print(
        weekend_duplicate_groups.head(30).to_string(
            index=False
        )
    )


# ============================================================
# 8. SAVE AUDIT REPORTS
# ============================================================

print("\nSaving weekend-date audit reports...")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

weekend.to_csv(
    RECORDS_OUTPUT,
    index=False,
)

annual.to_csv(
    ANNUAL_OUTPUT,
    index=False,
)

stock.to_csv(
    STOCK_OUTPUT,
    index=False,
)

date_summary.to_csv(
    DATE_OUTPUT,
    index=False,
)


# ============================================================
# 9. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("AUDIT REPORTS SAVED")
print("=" * 75)

print(RECORDS_OUTPUT)
print(ANNUAL_OUTPUT)
print(STOCK_OUTPUT)
print(DATE_OUTPUT)

print("\nIMPORTANT NOTES:")

print(
    "Weekend-dated records have not been deleted, "
    "shifted, or modified."
)

print(
    "This investigation uses the original standardized "
    "master dataset."
)

print(
    "The reports are for source-data auditing only."
)

print("=" * 75)
