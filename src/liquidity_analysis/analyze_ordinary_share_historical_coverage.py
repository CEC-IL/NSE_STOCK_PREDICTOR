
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

STOCK_OUTPUT = (
    LIQUIDITY_DIR / "ordinary_share_historical_coverage.csv"
)

ANNUAL_OUTPUT = (
    LIQUIDITY_DIR / "ordinary_share_annual_coverage.csv"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("ORDINARY SHARE HISTORICAL COVERAGE ANALYSIS")
print("=" * 75)

sessions = pd.read_csv(SESSION_FILE)

classification = pd.read_csv(CLASSIFICATION_FILE)

sessions["date"] = pd.to_datetime(
    sessions["date"], errors="coerce"
)

sessions["daily_volume"] = pd.to_numeric(
    sessions["daily_volume"], errors="coerce"
)

if sessions["date"].isna().any():
    raise ValueError("Invalid dates detected.")

if sessions.duplicated(["code", "date"]).any():
    raise ValueError("Duplicate stock/date sessions detected.")

# Identify ordinary-share candidates.

ordinary_codes = classification.loc[
    classification["instrument_type"]
    == "Ordinary share candidate - verify",
    "code"
]

df = sessions[
    sessions["code"].isin(ordinary_codes)
].copy()

if df.empty:
    raise ValueError("No ordinary-share sessions found.")

df["year"] = df["date"].dt.year

df["active_volume_day"] = df["daily_volume"] > 0

df["zero_volume_day"] = df["daily_volume"] == 0

df["missing_volume_day"] = df["daily_volume"].isna()


# ============================================================
# 3. ANNUAL COVERAGE BY STOCK
# ============================================================

print("\nCalculating annual stock coverage...")

annual = (
    df.groupby(["code", "year"])
    .agg(
        observed_sessions=("date", "size"),
        active_volume_days=("active_volume_day", "sum"),
        zero_volume_days=("zero_volume_day", "sum"),
        missing_volume_days=("missing_volume_day", "sum"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    )
    .reset_index()
)

annual["known_volume_sessions"] = (
    annual["active_volume_days"]
    + annual["zero_volume_days"]
)

annual["volume_data_coverage_pct"] = (
    annual["known_volume_sessions"]
    .div(
        annual["observed_sessions"].where(
            annual["observed_sessions"] > 0
        )
    )
    * 100
)

annual["trading_activity_rate_pct"] = (
    annual["active_volume_days"]
    .div(
        annual["known_volume_sessions"].where(
            annual["known_volume_sessions"] > 0
        )
    )
    * 100
)

annual = annual.sort_values(["code", "year"])


# ============================================================
# 4. STOCK-LEVEL HISTORICAL COVERAGE
# ============================================================

print("Calculating historical coverage by stock...")

stock_history = (
    df.groupby("code")
    .agg(
        observed_sessions=("date", "size"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        observed_years=("year", "nunique"),
    )
    .reset_index()
)

stock_history["first_year"] = (
    stock_history["first_date"].dt.year
)

stock_history["last_year"] = (
    stock_history["last_date"].dt.year
)

stock_history["calendar_year_span"] = (
    stock_history["last_year"]
    - stock_history["first_year"]
    + 1
)

stock_history["years_without_observations"] = (
    stock_history["calendar_year_span"]
    - stock_history["observed_years"]
)

# List calendar years with no observations between
# the first and last observed years.

observed_years_by_stock = (
    annual.groupby("code")["year"]
    .apply(lambda values: set(values))
    .to_dict()
)


def find_missing_years(row):

    expected = set(
        range(
            int(row["first_year"]),
            int(row["last_year"]) + 1
        )
    )

    observed = observed_years_by_stock[row["code"]]

    missing = sorted(expected - observed)

    return ", ".join(map(str, missing))


stock_history["years_without_data"] = (
    stock_history.apply(find_missing_years, axis=1)
)

# Calculate full-history coverage and activity from sessions.

stock_metrics = (
    df.groupby("code")
    .agg(
        active_volume_days=("active_volume_day", "sum"),
        zero_volume_days=("zero_volume_day", "sum"),
        missing_volume_days=("missing_volume_day", "sum"),
    )
    .reset_index()
)

stock_history = stock_history.merge(
    stock_metrics,
    on="code",
    how="left",
    validate="one_to_one",
)

stock_history["known_volume_sessions"] = (
    stock_history["active_volume_days"]
    + stock_history["zero_volume_days"]
)

stock_history["volume_data_coverage_pct"] = (
    stock_history["known_volume_sessions"]
    .div(stock_history["observed_sessions"])
    * 100
)

stock_history["trading_activity_rate_pct"] = (
    stock_history["active_volume_days"]
    .div(
        stock_history["known_volume_sessions"].where(
            stock_history["known_volume_sessions"] > 0
        )
    )
    * 100
)

stock_history = stock_history.sort_values(
    ["volume_data_coverage_pct", "observed_sessions"],
    ascending=[True, False],
)


# ============================================================
# 5. DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("HISTORICAL COVERAGE SUMMARY")
print("=" * 75)

print(f"\nOrdinary-share candidates: {df['code'].nunique()}")

print(f"Total sessions: {len(df):,}")

print(
    f"Historical period: "
    f"{df['date'].min().date()} to {df['date'].max().date()}"
)

print("\nSTOCKS WITH THE MOST YEARS WITHOUT OBSERVATIONS:")

print(
    stock_history.sort_values(
        "years_without_observations",
        ascending=False
    )[
        [
            "code",
            "observed_sessions",
            "first_year",
            "last_year",
            "observed_years",
            "calendar_year_span",
            "years_without_observations",
            "years_without_data",
        ]
    ].head(15).to_string(index=False)
)

print("\nANNUAL VOLUME COVERAGE - ALL ORDINARY SHARES:")

annual_summary = (
    annual.groupby("year")
    .agg(
        instruments=("code", "nunique"),
        observed_sessions=("observed_sessions", "sum"),
        active_volume_days=("active_volume_days", "sum"),
        zero_volume_days=("zero_volume_days", "sum"),
        missing_volume_days=("missing_volume_days", "sum"),
    )
    .reset_index()
)

annual_summary["known_volume_sessions"] = (
    annual_summary["active_volume_days"]
    + annual_summary["zero_volume_days"]
)

annual_summary["volume_data_coverage_pct"] = (
    annual_summary["known_volume_sessions"]
    .div(annual_summary["observed_sessions"])
    * 100
)

annual_summary["trading_activity_rate_pct"] = (
    annual_summary["active_volume_days"]
    .div(
        annual_summary["known_volume_sessions"].where(
            annual_summary["known_volume_sessions"] > 0
        )
    )
    * 100
)

print(
    annual_summary.to_string(index=False)
)


# ============================================================
# 6. SAVE REPORTS
# ============================================================

stock_history.to_csv(STOCK_OUTPUT, index=False)

annual.to_csv(ANNUAL_OUTPUT, index=False)

print("\nREPORTS SAVED:")
print(STOCK_OUTPUT)
print(ANNUAL_OUTPUT)

print("\nNo source data or liquidity classifications modified.")

print("=" * 75)
