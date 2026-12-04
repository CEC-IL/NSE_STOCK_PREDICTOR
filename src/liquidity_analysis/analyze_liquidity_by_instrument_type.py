
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LIQUIDITY_DIR = PROJECT_ROOT / "reports" / "liquidity"

SESSION_FILE = LIQUIDITY_DIR / "daily_liquidity_sessions.csv"

CLASSIFICATION_FILE = (
    LIQUIDITY_DIR / "classified_instrument_universe.csv"
)

OUTPUT_FILE = (
    LIQUIDITY_DIR / "instrument_type_liquidity_summary.csv"
)

STOCK_OUTPUT_FILE = (
    LIQUIDITY_DIR / "instrument_type_stock_liquidity.csv"
)


# ============================================================
# 2. LOAD EXISTING REPORTS
# ============================================================

print("=" * 75)
print("LIQUIDITY ANALYSIS BY INSTRUMENT TYPE")
print("=" * 75)

sessions = pd.read_csv(SESSION_FILE)

classification = pd.read_csv(CLASSIFICATION_FILE)

required_session_columns = [
    "date",
    "code",
    "daily_volume",
    "active_volume_day",
    "zero_volume_day",
    "missing_volume_day",
    "estimated_traded_value",
]

required_classification_columns = [
    "code",
    "instrument_type",
]

for column in required_session_columns:
    if column not in sessions.columns:
        raise ValueError(
            f"Missing session column: {column}"
        )

for column in required_classification_columns:
    if column not in classification.columns:
        raise ValueError(
            f"Missing classification column: {column}"
        )


# ============================================================
# 3. VALIDATE CLASSIFICATION DATA
# ============================================================

if classification["code"].duplicated().any():
    raise ValueError(
        "Duplicate stock codes found in classification file."
    )

if sessions.duplicated(["code", "date"]).any():
    raise ValueError(
        "Duplicate stock/date sessions detected."
    )

sessions["date"] = pd.to_datetime(
    sessions["date"], errors="coerce"
)

sessions["daily_volume"] = pd.to_numeric(
    sessions["daily_volume"], errors="coerce"
)

sessions["estimated_traded_value"] = pd.to_numeric(
    sessions["estimated_traded_value"], errors="coerce"
)

if sessions["date"].isna().any():
    raise ValueError("Invalid dates found in session report.")


# ============================================================
# 4. MERGE INSTRUMENT CLASSIFICATIONS
# ============================================================

print("\nCombining liquidity sessions with instrument types...")

df = sessions.merge(
    classification[["code", "instrument_type"]],
    on="code",
    how="left",
    validate="many_to_one",
    indicator=True,
)

unmatched = df[df["_merge"] != "both"]

if not unmatched.empty:
    print("\nWARNING: Unclassified stock codes detected:")
    print(
        unmatched["code"]
        .drop_duplicates()
        .to_string(index=False)
    )

df = df.drop(columns=["_merge"])


# ============================================================
# 5. GENERATE STOCK-LEVEL METRICS
# ============================================================

print("Calculating individual instrument liquidity...")

stock_profile = (
    df.groupby(
        ["instrument_type", "code"],
        dropna=False
    )
    .agg(

        name=(
            "name",
            lambda values: (
                values.dropna().iloc[0]
                if not values.dropna().empty
                else pd.NA
            ),
        ),

        observed_sessions=("date", "size"),

        first_date=("date", "min"),

        last_date=("date", "max"),

        active_volume_days=(
            "active_volume_day", "sum"
        ),

        zero_volume_days=(
            "zero_volume_day", "sum"
        ),

        missing_volume_days=(
            "missing_volume_day", "sum"
        ),

        total_volume=(
            "daily_volume",
            lambda values: values.sum(min_count=1)
        ),

        mean_volume_active_days=(
            "daily_volume",
            lambda values: values[
                values > 0
            ].mean()
        ),

        median_volume_active_days=(
            "daily_volume",
            lambda values: values[
                values > 0
            ].median()
        ),

        estimated_traded_value=(
            "estimated_traded_value",
            lambda values: values.sum(min_count=1)
        ),

        source_records=("source_record_count", "sum"),

    )
    .reset_index()
)

known_sessions = (
    stock_profile["active_volume_days"]
    + stock_profile["zero_volume_days"]
)

stock_profile["trading_activity_rate_pct"] = (
    stock_profile["active_volume_days"]
    .div(known_sessions.where(known_sessions > 0))
    * 100
)

stock_profile["volume_data_coverage_pct"] = (
    known_sessions
    .div(stock_profile["observed_sessions"])
    * 100
)


# ============================================================
# 6. GENERATE INSTRUMENT-TYPE SUMMARY
# ============================================================

print("Generating instrument-type summaries...")

type_summary = (
    df.groupby("instrument_type", dropna=False)
    .agg(

        unique_instruments=("code", "nunique"),

        observed_sessions=("date", "size"),

        active_volume_days=(
            "active_volume_day", "sum"
        ),

        zero_volume_days=(
            "zero_volume_day", "sum"
        ),

        missing_volume_days=(
            "missing_volume_day", "sum"
        ),

        total_volume=(
            "daily_volume",
            lambda values: values.sum(min_count=1)
        ),

        estimated_traded_value=(
            "estimated_traded_value",
            lambda values: values.sum(min_count=1)
        ),

        source_records=("source_record_count", "sum"),

    )
    .reset_index()
)

type_known_sessions = (
    type_summary["active_volume_days"]
    + type_summary["zero_volume_days"]
)

type_summary["trading_activity_rate_pct"] = (
    type_summary["active_volume_days"]
    .div(
        type_known_sessions.where(
            type_known_sessions > 0
        )
    )
    * 100
)

type_summary["volume_data_coverage_pct"] = (
    type_known_sessions
    .div(type_summary["observed_sessions"])
    * 100
)


# ============================================================
# 7. ADD INSTRUMENT UNIVERSE COUNTS
# ============================================================

universe_counts = (
    classification.groupby("instrument_type")
    .agg(
        instruments_in_universe=("code", "nunique")
    )
    .reset_index()
)

type_summary = type_summary.merge(
    universe_counts,
    on="instrument_type",
    how="left",
    validate="one_to_one",
)

type_summary = type_summary.sort_values(
    "instrument_type"
)

stock_profile = stock_profile.sort_values(
    ["instrument_type", "code"]
)


# ============================================================
# 8. SAVE REPORTS
# ============================================================

LIQUIDITY_DIR.mkdir(
    parents=True,
    exist_ok=True
)

type_summary.to_csv(
    OUTPUT_FILE,
    index=False
)

stock_profile.to_csv(
    STOCK_OUTPUT_FILE,
    index=False
)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("INSTRUMENT TYPE LIQUIDITY SUMMARY")
print("=" * 75)

print(
    type_summary.to_string(index=False)
)

print("\n" + "=" * 75)
print("INSTRUMENT COUNTS")
print("=" * 75)

print(
    classification["instrument_type"]
    .value_counts()
    .to_string()
)

print("\n" + "=" * 75)
print("REPORTS SAVED")
print("=" * 75)

print(OUTPUT_FILE)
print(STOCK_OUTPUT_FILE)

print("\nNo liquidity classifications have been assigned.")

print("Original datasets and previous reports remain unchanged.")

print("=" * 75)

