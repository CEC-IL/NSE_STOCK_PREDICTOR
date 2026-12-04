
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
    LIQUIDITY_DIR / "ordinary_share_liquidity_classification.csv"
)


# ============================================================
# 2. CLASSIFICATION THRESHOLDS
# ============================================================

MIN_VOLUME_COVERAGE = 80.0
MIN_KNOWN_SESSIONS = 250

LIQUID_ACTIVITY_THRESHOLD = 70.0
MODERATE_ACTIVITY_THRESHOLD = 30.0


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 75)
print("FINAL ORDINARY SHARE LIQUIDITY CLASSIFICATION")
print("=" * 75)

sessions = pd.read_csv(SESSION_FILE)

instruments = pd.read_csv(CLASSIFICATION_FILE)

required_columns = {"code", "date", "daily_volume"}

missing_columns = required_columns - set(sessions.columns)

if missing_columns:
    raise ValueError(
        f"Missing required session columns: {missing_columns}"
    )

sessions["date"] = pd.to_datetime(
    sessions["date"], errors="coerce"
)

sessions["daily_volume"] = pd.to_numeric(
    sessions["daily_volume"], errors="coerce"
)

if sessions["date"].isna().any():
    raise ValueError("Invalid dates found in daily sessions.")

if sessions.duplicated(["code", "date"]).any():
    raise ValueError("Duplicate stock/date sessions found.")

ordinary_codes = instruments.loc[
    instruments["instrument_type"]
    == "Ordinary share candidate - verify",
    "code"
]

df = sessions[
    sessions["code"].isin(ordinary_codes)
].copy()

if df.empty:
    raise ValueError("No ordinary-share sessions found.")


# ============================================================
# 4. CALCULATE STOCK-LEVEL METRICS
# ============================================================

print("\nCalculating stock-level liquidity metrics...")

df["active_day"] = df["daily_volume"] > 0
df["zero_day"] = df["daily_volume"] == 0
df["missing_day"] = df["daily_volume"].isna()

df["year"] = df["date"].dt.year

metrics = (
    df.groupby("code")
    .agg(
        name=("name", "first") if "name" in df.columns
        else ("code", "first"),
        observed_sessions=("date", "size"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        observed_years=("year", "nunique"),
        active_volume_days=("active_day", "sum"),
        zero_volume_days=("zero_day", "sum"),
        missing_volume_days=("missing_day", "sum"),
        total_recorded_volume=("daily_volume", "sum"),
    )
    .reset_index()
)

metrics["known_volume_sessions"] = (
    metrics["active_volume_days"]
    + metrics["zero_volume_days"]
)

metrics["volume_data_coverage_pct"] = (
    metrics["known_volume_sessions"]
    / metrics["observed_sessions"]
    * 100
)

metrics["trading_activity_rate_pct"] = (
    metrics["active_volume_days"]
    / metrics["known_volume_sessions"].where(
        metrics["known_volume_sessions"] > 0
    )
    * 100
)


# ============================================================
# 5. CLASSIFY INSTRUMENTS
# ============================================================

print("Assigning liquidity classifications...")

def classify_liquidity(row):

    if (
        row["volume_data_coverage_pct"] < MIN_VOLUME_COVERAGE
        or row["known_volume_sessions"] < MIN_KNOWN_SESSIONS
    ):
        return "Insufficient Data"

    activity = row["trading_activity_rate_pct"]

    if activity >= LIQUID_ACTIVITY_THRESHOLD:
        return "Liquid"

    if activity >= MODERATE_ACTIVITY_THRESHOLD:
        return "Moderately Liquid"

    return "Illiquid"


metrics["liquidity_class"] = metrics.apply(
    classify_liquidity,
    axis=1,
)


# ============================================================
# 6. ADD CLASSIFICATION REASONS
# ============================================================

def classification_reason(row):

    reasons = []

    if row["volume_data_coverage_pct"] < MIN_VOLUME_COVERAGE:
        reasons.append(
            f"Volume coverage below {MIN_VOLUME_COVERAGE:.0f}%"
        )

    if row["known_volume_sessions"] < MIN_KNOWN_SESSIONS:
        reasons.append(
            f"Fewer than {MIN_KNOWN_SESSIONS} known-volume sessions"
        )

    if reasons:
        return "; ".join(reasons)

    return (
        f"Based on trading activity rate of "
        f"{row['trading_activity_rate_pct']:.2f}%"
    )


metrics["classification_reason"] = metrics.apply(
    classification_reason,
    axis=1,
)


# ============================================================
# 7. ORDER AND SAVE REPORT
# ============================================================

class_order = {
    "Liquid": 1,
    "Moderately Liquid": 2,
    "Illiquid": 3,
    "Insufficient Data": 4,
}

metrics["sort_order"] = metrics["liquidity_class"].map(
    class_order
)

metrics = metrics.sort_values(
    ["sort_order", "trading_activity_rate_pct"],
    ascending=[True, False],
)

metrics = metrics.drop(columns=["sort_order"])

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

metrics.to_csv(
    OUTPUT_FILE,
    index=False,
)


# ============================================================
# 8. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("LIQUIDITY CLASSIFICATION SUMMARY")
print("=" * 75)

summary = (
    metrics.groupby("liquidity_class")
    .agg(
        instruments=("code", "count"),
        average_activity_rate=("trading_activity_rate_pct", "mean"),
        average_volume_coverage=("volume_data_coverage_pct", "mean"),
    )
    .reset_index()
)

print(summary.to_string(index=False))

print("\n" + "=" * 75)
print("INSTRUMENT-LEVEL CLASSIFICATION")
print("=" * 75)

display_columns = [
    "code",
    "name",
    "observed_sessions",
    "known_volume_sessions",
    "volume_data_coverage_pct",
    "trading_activity_rate_pct",
    "liquidity_class",
    "classification_reason",
]

print(
    metrics[display_columns].to_string(
        index=False
    )
)

print("\n" + "=" * 75)
print("VALIDATION")
print("=" * 75)

print(f"Ordinary-share candidates: {len(metrics)}")

print(
    "Classified instruments: "
    f"{metrics['liquidity_class'].value_counts().sum()}"
)

print(
    "Unclassified instruments: "
    f"{metrics['liquidity_class'].isna().sum()}"
)

if len(metrics) != len(ordinary_codes):
    raise ValueError(
        "Classification count does not match ordinary-share universe."
    )

if metrics["liquidity_class"].isna().any():
    raise ValueError("Some instruments have no classification.")

print("\nREPORT SAVED:")
print(OUTPUT_FILE)

print("\nNo original data or previous reports were modified.")

print("=" * 75)
