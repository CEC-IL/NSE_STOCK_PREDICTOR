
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

STOCK_REPORT = REPORT_DIR / "stock_liquidity_profile.csv"
ANNUAL_REPORT = REPORT_DIR / "annual_stock_liquidity_profile.csv"
SESSION_REPORT = REPORT_DIR / "daily_liquidity_sessions.csv"


# ============================================================
# 2. LOAD AND VALIDATE MASTER DATASET
# ============================================================

print("=" * 75)
print("NSE STOCK LIQUIDITY ANALYSIS")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "date",
    "code",
    "name",
    "day_price",
    "volume",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

df["date"] = pd.to_datetime(df["date"], errors="coerce")

df["volume"] = pd.to_numeric(
    df["volume"], errors="coerce"
)

df["day_price"] = pd.to_numeric(
    df["day_price"], errors="coerce"
)

if df["date"].isna().any():
    raise ValueError("Invalid dates detected.")

if df["code"].isna().any():
    raise ValueError("Missing stock codes detected.")

if (df["volume"].dropna() < 0).any():
    raise ValueError("Negative trading volume detected.")

original_record_count = len(df)


# ============================================================
# 3. CREATE UNIQUE STOCK/DATE SESSIONS
# ============================================================

print("\nResolving repeated stock/date records...")

def resolve_session(group):

    record_count = len(group)

    # Include missing values when checking consistency.
    volume_values = group["volume"].nunique(dropna=False)

    price_values = group["day_price"].nunique(dropna=False)

    # --------------------------------------------------------
    # Resolve volume
    # --------------------------------------------------------

    if record_count == 1:

        daily_volume = group["volume"].iloc[0]

        volume_status = "Single source record"

    elif volume_values == 1 and group["volume"].notna().all():

        daily_volume = group["volume"].iloc[0]

        volume_status = "Repeated records - same volume"

    else:

        daily_volume = float("nan")

        volume_status = "Repeated records - unresolved volume"

    # --------------------------------------------------------
    # Resolve daily price
    # --------------------------------------------------------

    if record_count == 1:

        daily_price = group["day_price"].iloc[0]

    elif price_values == 1 and group["day_price"].notna().all():

        daily_price = group["day_price"].iloc[0]

    else:

        daily_price = float("nan")

    # --------------------------------------------------------
    # Calculate estimated traded value
    # --------------------------------------------------------

    if pd.notna(daily_volume) and pd.notna(daily_price):

        estimated_value = daily_volume * daily_price

    else:

        estimated_value = float("nan")

    # --------------------------------------------------------
    # Return one row for the stock/date session
    # --------------------------------------------------------

    names = group["name"].dropna()

    return pd.Series({

        "name": names.iloc[0] if not names.empty else pd.NA,

        "source_record_count": record_count,

        "volume_status": volume_status,

        "daily_volume": daily_volume,

        "daily_price": daily_price,

        "estimated_traded_value": estimated_value,

    })


sessions = (
    df.groupby(
        ["code", "date"],
        sort=False
    )
    .apply(resolve_session)
    .reset_index()
)

# Sort the resolved daily dataset.

sessions = sessions.sort_values(
    ["code", "date"]
).reset_index(drop=True)


# ============================================================
# 4. CREATE DAILY LIQUIDITY MEASUREMENTS
# ============================================================

sessions["active_volume_day"] = (
    sessions["daily_volume"] > 0
)

sessions["zero_volume_day"] = (
    sessions["daily_volume"] == 0
)

sessions["missing_volume_day"] = (
    sessions["daily_volume"].isna()
)

sessions["volume_on_active_days"] = (
    sessions["daily_volume"].where(
        sessions["active_volume_day"]
    )
)

sessions["value_on_active_days"] = (
    sessions["estimated_traded_value"].where(
        sessions["active_volume_day"]
    )
)


# ============================================================
# 5. STOCK-LEVEL LIQUIDITY PROFILE
# ============================================================

print("Generating stock-level liquidity profiles...")

stock_profile = (
    sessions.groupby("code")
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

        mean_volume_all_sessions=(
            "daily_volume", "mean"
        ),

        median_volume_all_sessions=(
            "daily_volume", "median"
        ),

        mean_volume_active_days=(
            "volume_on_active_days", "mean"
        ),

        median_volume_active_days=(
            "volume_on_active_days", "median"
        ),

        total_volume=(
            "daily_volume",
            lambda values: values.sum(min_count=1)
        ),

        estimated_traded_value=(
            "estimated_traded_value",
            lambda values: values.sum(min_count=1)
        ),

        mean_estimated_value_active_days=(
            "value_on_active_days", "mean"
        ),

        source_records=("source_record_count", "sum"),

    )
    .reset_index()
)

# Calculate activity rate using resolved daily sessions.

known_volume_sessions = (
    stock_profile["active_volume_days"]
    + stock_profile["zero_volume_days"]
)

stock_profile["trading_activity_rate_pct"] = (
    stock_profile["active_volume_days"]
    .div(
        known_volume_sessions.where(
            known_volume_sessions > 0
        )
    )
    * 100
)

# Calculate data coverage.

stock_profile["volume_data_coverage_pct"] = (
    known_volume_sessions
    .div(stock_profile["observed_sessions"])
    * 100
)

stock_profile = stock_profile.sort_values(
    by=[
        "trading_activity_rate_pct",
        "estimated_traded_value",
    ],
    ascending=[False, False],
    na_position="last"
)


# ============================================================
# 6. ANNUAL STOCK-LEVEL LIQUIDITY PROFILE
# ============================================================

print("Generating annual liquidity profiles...")

sessions["year"] = sessions["date"].dt.year

annual_profile = (
    sessions.groupby(["year", "code"])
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

        active_volume_days=(
            "active_volume_day", "sum"
        ),

        zero_volume_days=(
            "zero_volume_day", "sum"
        ),

        missing_volume_days=(
            "missing_volume_day", "sum"
        ),

        mean_volume_active_days=(
            "volume_on_active_days", "mean"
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

annual_known_sessions = (
    annual_profile["active_volume_days"]
    + annual_profile["zero_volume_days"]
)

annual_profile["trading_activity_rate_pct"] = (
    annual_profile["active_volume_days"]
    .div(
        annual_known_sessions.where(
            annual_known_sessions > 0
        )
    )
    * 100
)

annual_profile["volume_data_coverage_pct"] = (
    annual_known_sessions
    .div(annual_profile["observed_sessions"])
    * 100
)

annual_profile = annual_profile.sort_values(
    ["year", "code"]
)


# ============================================================
# 7. SAVE REPORTS
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

stock_profile.to_csv(STOCK_REPORT, index=False)

annual_profile.to_csv(ANNUAL_REPORT, index=False)

sessions.to_csv(SESSION_REPORT, index=False)


# ============================================================
# 8. DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("LIQUIDITY ANALYSIS COMPLETED")
print("=" * 75)

print(f"\nOriginal source records: {original_record_count:,}")

print(f"Unique stock/date sessions: {len(sessions):,}")

print(
    f"Records consolidated into repeated sessions: "
    f"{original_record_count - len(sessions):,}"
)

print(
    f"Sessions with positive volume: "
    f"{sessions['active_volume_day'].sum():,}"
)

print(
    f"Sessions with zero volume: "
    f"{sessions['zero_volume_day'].sum():,}"
)

print(
    f"Sessions with missing/unresolved volume: "
    f"{sessions['missing_volume_day'].sum():,}"
)

print("\nVOLUME RESOLUTION:")
print(
    sessions["volume_status"]
    .value_counts()
    .to_string()
)

print("\nTOP 10 STOCKS BY TRADING ACTIVITY RATE:")

print(
    stock_profile[
        [
            "code",
            "name",
            "observed_sessions",
            "active_volume_days",
            "zero_volume_days",
            "missing_volume_days",
            "trading_activity_rate_pct",
            "volume_data_coverage_pct",
        ]
    ].head(10).to_string(index=False)
)

print("\nREPORTS SAVED:")

print(STOCK_REPORT)
print(ANNUAL_REPORT)
print(SESSION_REPORT)

print("\n" + "=" * 75)
print("NO LIQUIDITY CLASSIFICATIONS HAVE BEEN ASSIGNED.")
print("THE ORIGINAL MASTER DATASET HAS NOT BEEN MODIFIED.")
print("=" * 75)
