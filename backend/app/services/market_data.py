from functools import lru_cache
from pathlib import Path

import pandas as pd


# Project root: NSE_PREDICTION
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"


MASTER_FILE = DATA_DIR / "nse_master_standardized.csv"

LIQUIDITY_FILE = (
    REPORT_DIR
    / "liquidity"
    / "ordinary_share_liquidity_classification.csv"
)

UNIVERSE_FILE = (
    REPORT_DIR
    / "liquidity"
    / "classified_instrument_universe.csv"
)


def _check_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")


@lru_cache(maxsize=1)
def get_master_data() -> pd.DataFrame:
    """Load the standardized historical NSE dataset once per process."""
    _check_file(MASTER_FILE)

    df = pd.read_csv(MASTER_FILE, parse_dates=["date"])

    required = {
        "date",
        "code",
        "name",
        "day_price",
        "previous",
        "change",
        "change_pct",
        "volume",
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"Master dataset is missing required columns: {sorted(missing)}"
        )

    df["code"] = df["code"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()

    return df.sort_values(["date", "code"]).reset_index(drop=True)
def add_calculated_change_pct(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate percentage change from day_price and previous.

    This operates on a copy and does not modify the original
    standardized historical dataset.
    """
    result = df.copy()

    day_price = pd.to_numeric(
        result["day_price"],
        errors="coerce",
    )

    previous = pd.to_numeric(
        result["previous"],
        errors="coerce",
    )

    valid = (
        day_price.notna()
        & previous.notna()
        & (previous != 0)
    )

    result["change_pct"] = (
        ((day_price - previous) / previous) * 100
    ).where(valid)

    return result

@lru_cache(maxsize=1)
def get_liquidity_data() -> pd.DataFrame:
    """Load ordinary-share liquidity classifications."""
    _check_file(LIQUIDITY_FILE)

    df = pd.read_csv(LIQUIDITY_FILE)
    df["code"] = df["code"].astype(str).str.strip()

    return df


@lru_cache(maxsize=1)
def get_instrument_universe() -> pd.DataFrame:
    """Load instrument types and broader liquidity information."""
    _check_file(UNIVERSE_FILE)

    df = pd.read_csv(UNIVERSE_FILE)
    df["code"] = df["code"].astype(str).str.strip()

    return df


def get_latest_observations() -> pd.DataFrame:
    """Return the latest available observation for each instrument."""
    df = get_master_data()

    latest = (
        df.sort_values("date")
        .groupby("code", as_index=False)
        .tail(1)
        .copy()
    )

    # Calculate percentage changes for the latest observations.
    latest = add_calculated_change_pct(latest)

    latest = latest.merge(
        get_liquidity_data()[["code", "liquidity_class"]],
        on="code",
        how="left",
    )

    latest = latest.merge(
        get_instrument_universe()[["code", "instrument_type"]],
        on="code",
        how="left",
    )

    return latest.sort_values("code").reset_index(drop=True)

def records_for_json(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame records into JSON-safe Python values."""
    records = []

    for row in df.to_dict(orient="records"):
        clean_row = {}

        for key, value in row.items():
            if pd.isna(value):
                clean_row[key] = None
            elif isinstance(value, pd.Timestamp):
                clean_row[key] = value.strftime("%Y-%m-%d")
            elif hasattr(value, "item"):
                clean_row[key] = value.item()
            else:
                clean_row[key] = value

        records.append(clean_row)

    return records