
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "liquidity"
    / "instrument_type_stock_liquidity.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "liquidity"

OUTPUT_FILE = (
    REPORT_DIR / "ordinary_share_coverage_diagnostic.csv"
)


# ============================================================
# 2. LOAD STOCK-LEVEL LIQUIDITY DATA
# ============================================================

print("=" * 75)
print("ORDINARY SHARE COVERAGE DIAGNOSTIC")
print("=" * 75)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "instrument_type",
    "code",
    "name",
    "observed_sessions",
    "active_volume_days",
    "zero_volume_days",
    "missing_volume_days",
    "trading_activity_rate_pct",
    "volume_data_coverage_pct",
    "total_volume",
    "estimated_traded_value",
    "first_date",
    "last_date",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 3. FILTER ORDINARY SHARE CANDIDATES
# ============================================================

ordinary = df[
    df["instrument_type"] ==
    "Ordinary share candidate - verify"
].copy()

if ordinary.empty:
    raise ValueError(
        "No ordinary-share candidates were found."
    )

ordinary["first_date"] = pd.to_datetime(
    ordinary["first_date"], errors="coerce"
)

ordinary["last_date"] = pd.to_datetime(
    ordinary["last_date"], errors="coerce"
)

ordinary = ordinary.sort_values(
    "volume_data_coverage_pct",
    ascending=True,
    na_position="first"
)


# ============================================================
# 4. CALCULATE COVERAGE DISTRIBUTION
# ============================================================

coverage = ordinary["volume_data_coverage_pct"]

print("\nORDINARY SHARE UNIVERSE")
print("-" * 75)

print(f"Number of instruments: {len(ordinary)}")

print(
    f"Total observed sessions: "
    f"{ordinary['observed_sessions'].sum():,}"
)

print(
    f"Total active-volume sessions: "
    f"{ordinary['active_volume_days'].sum():,}"
)

print(
    f"Total zero-volume sessions: "
    f"{ordinary['zero_volume_days'].sum():,}"
)

print(
    f"Total missing-volume sessions: "
    f"{ordinary['missing_volume_days'].sum():,}"
)

print("\nVOLUME COVERAGE DISTRIBUTION")
print("-" * 75)

print(
    coverage.describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
    ).to_string()
)


# ============================================================
# 5. IDENTIFY COVERAGE EXTREMES
# ============================================================

print("\nFIVE LOWEST-COVERAGE INSTRUMENTS")
print("-" * 75)

print(
    ordinary[
        [
            "code",
            "name",
            "observed_sessions",
            "active_volume_days",
            "zero_volume_days",
            "missing_volume_days",
            "volume_data_coverage_pct",
        ]
    ].head(5).to_string(index=False)
)

print("\nFIVE HIGHEST-COVERAGE INSTRUMENTS")
print("-" * 75)

print(
    ordinary[
        [
            "code",
            "name",
            "observed_sessions",
            "active_volume_days",
            "zero_volume_days",
            "missing_volume_days",
            "volume_data_coverage_pct",
        ]
    ].tail(5).sort_values(
        "volume_data_coverage_pct",
        ascending=False
    ).to_string(index=False)
)


# ============================================================
# 6. INSPECT TRADING ACTIVITY
# ============================================================

print("\nLOWEST TRADING ACTIVITY RATES")
print("-" * 75)

print(
    ordinary.sort_values(
        "trading_activity_rate_pct",
        na_position="first"
    )[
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


# ============================================================
# 7. SAVE COMPLETE DIAGNOSTIC
# ============================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

ordinary.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nREPORT SAVED:")
print(OUTPUT_FILE)

print("\nNo liquidity thresholds or classifications assigned.")

print("=" * 75)
