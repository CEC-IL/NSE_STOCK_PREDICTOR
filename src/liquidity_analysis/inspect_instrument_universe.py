
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "liquidity"
    / "stock_liquidity_profile.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "liquidity"
    / "instrument_universe.csv"
)

df = pd.read_csv(INPUT_FILE)

# Identify obvious instrument types.
# These are preliminary candidates, not final classifications.

def identify_instrument(row):
    code = str(row["code"]).strip().upper()
    name = str(row["name"]).strip().upper()

    if code.startswith("^"):
        return "Market index"

    if "ETF" in name:
        return "ETF"

    if "-P" in code or "PREFERENCE" in name:
        return "Preference share"

    return "Ordinary share candidate - review"


df["instrument_type_candidate"] = df.apply(
    identify_instrument,
    axis=1
)

# Save the complete inventory.
df = df.sort_values(
    ["instrument_type_candidate", "code"]
)

df.to_csv(OUTPUT_FILE, index=False)

print("=" * 75)
print("NSE INSTRUMENT UNIVERSE INVESTIGATION")
print("=" * 75)

print("\nTOTAL INSTRUMENT CODES:", len(df))

print("\nPRELIMINARY INSTRUMENT TYPE COUNTS:")
print(
    df["instrument_type_candidate"]
    .value_counts()
    .to_string()
)

print("\nINSTRUMENTS REQUIRING REVIEW:")
print(
    df[
        [
            "code",
            "name",
            "observed_records",
            "first_date",
            "last_date",
            "volume_data_coverage_pct",
            "instrument_type_candidate",
        ]
    ].to_string(index=False)
)

print("\nREPORT SAVED TO:")
print(OUTPUT_FILE)

print("\nThese are preliminary categories, not final classifications.")
