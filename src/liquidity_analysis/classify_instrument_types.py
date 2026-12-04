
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
    / "classified_instrument_universe.csv"
)

df = pd.read_csv(INPUT_FILE)


def classify_instrument(row):
    code = str(row["code"]).strip().upper()
    name = str(row["name"]).strip().upper()

    if code.startswith("^"):
        return "Market index"

    if "-R" in code:
        return "Rights issue"

    if "-P" in code or "PREFERENCE" in name:
        return "Preference share"

    if "ETF" in name:
        return "ETF"

    if "REIT" in name:
        return "REIT"

    return "Ordinary share candidate - verify"


df["instrument_type"] = df.apply(
    classify_instrument,
    axis=1
)

df = df.sort_values(
    ["instrument_type", "code"]
)

df.to_csv(OUTPUT_FILE, index=False)

print("=" * 75)
print("REFINED NSE INSTRUMENT CLASSIFICATION")
print("=" * 75)

print("\nTOTAL INSTRUMENTS:", len(df))

print("\nINSTRUMENT CATEGORY COUNTS:")

print(
    df["instrument_type"]
    .value_counts()
    .to_string()
)

print("\nORDINARY SHARE CANDIDATES:")

print(
    df.loc[
        df["instrument_type"]
        == "Ordinary share candidate - verify",
        ["code", "name", "first_date", "last_date"]
    ].to_string(index=False)
)

print("\nCLASSIFIED INSTRUMENTS:")
print(
    df[
        ["code", "name", "instrument_type"]
    ].to_string(index=False)
)

print("\nREPORT SAVED TO:")
print(OUTPUT_FILE)

print("\nNOTE: Categories are preliminary and require verification.")
