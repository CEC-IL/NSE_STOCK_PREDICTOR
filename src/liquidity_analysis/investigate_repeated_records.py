
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MASTER_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nse_master_standardized.csv"
)

CLASSIFICATION_FILE = (
    PROJECT_ROOT
    / "reports"
    / "liquidity"
    / "classified_instrument_universe.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "liquidity"

SUMMARY_FILE = (
    REPORT_DIR / "repeated_date_code_summary.csv"
)

DETAIL_FILE = (
    REPORT_DIR / "repeated_date_code_details.csv"
)


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(MASTER_FILE)

classification = pd.read_csv(CLASSIFICATION_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

df["volume"] = pd.to_numeric(
    df["volume"], errors="coerce"
)

# Attach preliminary instrument categories.

df = df.merge(
    classification[["code", "instrument_type"]],
    on="code",
    how="left"
)


# ============================================================
# 2. IDENTIFY REPEATED STOCK-CODE/DATE GROUPS
# ============================================================

group_summary = (
    df.groupby(["code", "date"])
    .agg(
        record_count=("code", "size"),

        distinct_volume_values=(
            "volume",
            lambda values: values.nunique(dropna=False)
        ),

        positive_volume_records=(
            "volume",
            lambda values: (values > 0).sum()
        ),

        zero_volume_records=(
            "volume",
            lambda values: (values == 0).sum()
        ),

        missing_volume_records=(
            "volume",
            lambda values: values.isna().sum()
        ),

        instrument_type=("instrument_type", "first"),
    )
    .reset_index()
)

repeated_groups = group_summary[
    group_summary["record_count"] > 1
].copy()


# ============================================================
# 3. IDENTIFY VOLUME CONSISTENCY
# ============================================================

repeated_groups["volume_status"] = (
    repeated_groups["distinct_volume_values"]
    .map(
        lambda count:
        "Same volume value"
        if count == 1
        else "Different volume values"
    )
)


# ============================================================
# 4. RETRIEVE ORIGINAL ROWS FOR INVESTIGATION
# ============================================================

repeated_details = df.merge(
    repeated_groups[
        [
            "code",
            "date",
            "record_count",
            "distinct_volume_values",
            "volume_status",
        ]
    ],
    on=["code", "date"],
    how="inner"
)

repeated_details = repeated_details.sort_values(
    ["date", "code"]
)

group_summary = repeated_groups.sort_values(
    ["date", "code"]
)


# ============================================================
# 5. SAVE REPORTS
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

group_summary.to_csv(SUMMARY_FILE, index=False)

repeated_details.to_csv(DETAIL_FILE, index=False)


# ============================================================
# 6. DISPLAY RESULTS
# ============================================================

print("=" * 75)
print("REPEATED DATE-CODE LIQUIDITY INVESTIGATION")
print("=" * 75)

print("\nTOTAL REPEATED DATE-CODE GROUPS:")
print(len(repeated_groups))

print("\nTOTAL RECORDS IN REPEATED GROUPS:")
print(repeated_groups["record_count"].sum())

print("\nVOLUME CONSISTENCY:")

print(
    repeated_groups["volume_status"]
    .value_counts()
    .to_string()
)

print("\nREPEATED GROUPS BY INSTRUMENT TYPE:")

print(
    repeated_groups["instrument_type"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nREPEATED GROUPS WITH DIFFERENT VOLUME VALUES:")

different_volume = repeated_groups[
    repeated_groups["volume_status"]
    == "Different volume values"
]

print(
    different_volume[
        [
            "date",
            "code",
            "record_count",
            "distinct_volume_values",
            "positive_volume_records",
            "zero_volume_records",
            "missing_volume_records",
            "instrument_type",
        ]
    ].to_string(index=False)
)

print("\nSAMPLE OF ALL REPEATED RECORDS:")

print(
    repeated_details[
        [
            "date",
            "code",
            "name",
            "day_price",
            "volume",
            "record_count",
            "volume_status",
        ]
    ].head(20).to_string(index=False)
)

print("\nREPORTS SAVED:")
print(SUMMARY_FILE)
print(DETAIL_FILE)

print("\nNO SOURCE RECORDS HAVE BEEN MODIFIED.")
