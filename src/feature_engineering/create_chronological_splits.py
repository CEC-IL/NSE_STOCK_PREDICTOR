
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
    / "nse_modeling_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_splits"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

SUMMARY_FILE = (
    REPORT_DIR / "chronological_split_summary.csv"
)

CLASS_SUMMARY_FILE = (
    REPORT_DIR / "direction_distribution_by_split.csv"
)


# ============================================================
# 2. SPLIT CONFIGURATION
# ============================================================

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# 3. LOAD MODELLING DATASET
# ============================================================

print("=" * 75)
print("CHRONOLOGICAL TRAIN, VALIDATION AND TEST SPLITTING")
print("=" * 75)

print("\nLoading modelling dataset...")

df = pd.read_csv(INPUT_FILE)

original_records = len(df)

print(f"Records loaded: {original_records:,}")


# ============================================================
# 4. VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "date",
    "code",
    "day_price",
    "target_next_observation_date",
    "target_next_price",
    "target_next_return",
    "target_direction_label",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 5. STANDARDIZE DATA TYPES
# ============================================================

print("\nStandardizing dates and target columns...")

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df["target_next_observation_date"] = pd.to_datetime(
    df["target_next_observation_date"],
    errors="coerce",
)

if df["date"].isna().any():
    raise ValueError("Invalid current observation dates.")

if df["code"].isna().any():
    raise ValueError("Missing stock codes.")

for column in [
    "day_price",
    "target_next_price",
    "target_next_return",
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce",
    )

df["target_direction_label"] = (
    df["target_direction_label"]
    .astype("string")
    .str.strip()
)


# ============================================================
# 6. VALIDATE CHRONOLOGICAL ORDER AND TARGETS
# ============================================================

print("\nValidating stock/date observations...")

if df.duplicated(["code", "date"]).any():

    raise ValueError(
        "Duplicate stock/date observations found."
    )

valid_labels = {
    "Up",
    "Down",
    "Unchanged",
}

unexpected_labels = (
    set(
        df["target_direction_label"]
        .dropna()
        .unique()
    )
    - valid_labels
)

if unexpected_labels:

    raise ValueError(
        f"Unexpected direction labels: {unexpected_labels}"
    )

invalid_next_dates = (
    df["target_next_observation_date"].notna()
    & (
        df["target_next_observation_date"]
        <= df["date"]
    )
)

if invalid_next_dates.any():

    raise ValueError(
        "Next-observation dates are not in the future."
    )


# ============================================================
# 7. SELECT VALID MODELLING OBSERVATIONS
# ============================================================

print("\nSelecting valid modelling observations...")

# Require a valid current price and all three target
# measurements needed for the initial regression and
# direction modelling experiments.
#
# This excludes the last observations of each stock,
# missing current/next price pairs, and undefined targets.

eligible_mask = (
    df["day_price"].gt(0)
    & df["target_next_price"].notna()
    & df["target_next_price"].gt(0)
    & df["target_next_return"].notna()
    & df["target_direction_label"].notna()
    & df["target_next_observation_date"].notna()
)

eligible = df.loc[
    eligible_mask
].copy()

excluded_invalid_targets = (
    len(df) - len(eligible)
)

print(
    f"Original records: {len(df):,}"
)

print(
    f"Valid modelling observations: {len(eligible):,}"
)

print(
    f"Records excluded for invalid/missing targets: "
    f"{excluded_invalid_targets:,}"
)

if eligible.empty:
    raise ValueError("No valid modelling observations found.")


# ============================================================
# 8. CREATE GLOBAL CHRONOLOGICAL CUT-OFF DATES
# ============================================================

print("\nCalculating chronological cut-off dates...")

# Use distinct dates across all stocks, not individual
# stock row positions, so the entire market panel follows
# one common chronological timeline.

unique_dates = pd.Series(
    eligible["date"].drop_duplicates().sort_values().tolist()
).reset_index(drop=True)

total_unique_dates = len(unique_dates)

if total_unique_dates < 10:

    raise ValueError(
        "Insufficient unique dates for chronological splitting."
    )

if not (
    0 < TRAIN_RATIO < 1
    and 0 < VALIDATION_RATIO < 1
    and 0 < TEST_RATIO < 1
    and abs(
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
        - 1
    ) < 1e-9
):

    raise ValueError(
        "Split ratios must be positive and sum to 1."
    )


train_cut_index = int(
    total_unique_dates * TRAIN_RATIO
)

validation_cut_index = int(
    total_unique_dates
    * (TRAIN_RATIO + VALIDATION_RATIO)
)

if (
    train_cut_index < 1
    or validation_cut_index <= train_cut_index
    or validation_cut_index >= total_unique_dates
):

    raise ValueError(
        "Invalid chronological split positions."
    )


train_end = unique_dates.iloc[
    train_cut_index - 1
]

validation_end = unique_dates.iloc[
    validation_cut_index - 1
]

test_end = unique_dates.iloc[-1]


print(
    f"Unique eligible observation dates: "
    f"{total_unique_dates:,}"
)

print(f"Training period ends: {train_end.date()}")

print(f"Validation period ends: {validation_end.date()}")

print(f"Testing period ends: {test_end.date()}")


# ============================================================
# 9. CREATE CANDIDATE CHRONOLOGICAL PARTITIONS
# ============================================================

print("\nCreating date-based partitions...")

train_candidates = eligible[
    eligible["date"] <= train_end
].copy()

validation_candidates = eligible[
    (eligible["date"] > train_end)
    & (eligible["date"] <= validation_end)
].copy()

test_candidates = eligible[
    eligible["date"] > validation_end
].copy()


# ============================================================
# 10. PURGE TARGETS THAT CROSS SPLIT BOUNDARIES
# ============================================================

print("\nChecking and removing cross-boundary target samples...")

# A training sample is retained only if its next observation
# also occurs on or before the training end date.

train = train_candidates[
    train_candidates["target_next_observation_date"]
    <= train_end
].copy()


# A validation sample is retained only if its next observation
# also occurs on or before the validation end date.

validation = validation_candidates[
    validation_candidates["target_next_observation_date"]
    <= validation_end
].copy()


# Test targets must remain within the dataset's final
# observed date.

test = test_candidates[
    test_candidates["target_next_observation_date"]
    <= test_end
].copy()


train_purged = (
    len(train_candidates) - len(train)
)

validation_purged = (
    len(validation_candidates) - len(validation)
)

test_purged = (
    len(test_candidates) - len(test)
)


# ============================================================
# 11. VALIDATE PARTITION TIMELINES
# ============================================================

print("\nValidating partition timelines...")

if train.empty or validation.empty or test.empty:

    raise ValueError(
        "At least one chronological partition is empty."
    )

if train["date"].max() > train_end:

    raise ValueError(
        "Training observations exceed training boundary."
    )

if train["target_next_observation_date"].max() > train_end:

    raise ValueError(
        "Training targets cross into validation or test."
    )

if validation["date"].min() <= train_end:

    raise ValueError(
        "Validation observations overlap the training period."
    )

if validation["date"].max() > validation_end:

    raise ValueError(
        "Validation observations exceed validation boundary."
    )

if (
    validation["target_next_observation_date"].max()
    > validation_end
):

    raise ValueError(
        "Validation targets cross into the testing period."
    )

if test["date"].min() <= validation_end:

    raise ValueError(
        "Test observations overlap earlier periods."
    )

if test["target_next_observation_date"].max() > test_end:

    raise ValueError(
        "Test targets exceed the available dataset period."
    )


# ============================================================
# 12. BUILD SPLIT SUMMARY
# ============================================================

print("\nPreparing split summary...")

split_definitions = [
    (
        "Train",
        train,
        train_candidates,
        train_purged,
    ),
    (
        "Validation",
        validation,
        validation_candidates,
        validation_purged,
    ),
    (
        "Test",
        test,
        test_candidates,
        test_purged,
    ),
]

summary_rows = []

for name, part, candidates, purged in split_definitions:

    summary_rows.append({

        "split": name,

        "candidate_records": len(candidates),

        "cross_boundary_records_removed": purged,

        "final_records": len(part),

        "unique_stocks": part["code"].nunique(),

        "first_observation_date": part["date"].min(),

        "last_observation_date": part["date"].max(),

        "first_target_date": (
            part["target_next_observation_date"].min()
        ),

        "last_target_date": (
            part["target_next_observation_date"].max()
        ),

        "mean_next_return_pct": (
            part["target_next_return"].mean() * 100
        ),

        "median_next_return_pct": (
            part["target_next_return"].median() * 100
        ),

    })

split_summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# 13. DIRECTION DISTRIBUTION BY SPLIT
# ============================================================

print("\nCalculating direction distribution by split...")

class_rows = []

for name, part, _, _ in split_definitions:

    counts = (
        part["target_direction_label"]
        .value_counts()
        .to_dict()
    )

    for label in ["Up", "Down", "Unchanged"]:

        count = counts.get(label, 0)

        class_rows.append({

            "split": name,

            "direction": label,

            "records": count,

            "percentage": (
                count / len(part) * 100
            ),

        })

class_summary = pd.DataFrame(
    class_rows
)


# ============================================================
# 14. DISPLAY SPLIT SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("CHRONOLOGICAL SPLIT SUMMARY")
print("=" * 75)

print(
    split_summary.round(4).to_string(index=False)
)

print("\n" + "=" * 75)
print("DIRECTION DISTRIBUTION BY SPLIT")
print("=" * 75)

print(
    class_summary.round(2).to_string(index=False)
)


# ============================================================
# 15. DISPLAY STOCK COVERAGE
# ============================================================

print("\n" + "=" * 75)
print("STOCK COVERAGE BY PARTITION")
print("=" * 75)

stock_coverage = pd.DataFrame({

    "split": [
        "Train",
        "Validation",
        "Test",
    ],

    "unique_stocks": [
        train["code"].nunique(),
        validation["code"].nunique(),
        test["code"].nunique(),
    ],

})

stock_coverage["missing_stock_codes"] = (
    107 - stock_coverage["unique_stocks"]
)

print(
    stock_coverage.to_string(index=False)
)


# ============================================================
# 16. SAVE PARTITIONS AND REPORTS
# ============================================================

print("\nSaving chronological partitions...")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

train.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False,
)

validation.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False,
)

test.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False,
)

split_summary.to_csv(
    SUMMARY_FILE,
    index=False,
)

class_summary.to_csv(
    CLASS_SUMMARY_FILE,
    index=False,
)


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL CHRONOLOGICAL SPLIT VALIDATION")
print("=" * 75)

print(f"Original modelling records: {original_records:,}")

print(
    f"Valid target records: {len(eligible):,}"
)

print(
    f"Training records: {len(train):,}"
)

print(
    f"Validation records: {len(validation):,}"
)

print(
    f"Testing records: {len(test):,}"
)

print(
    "Cross-boundary records removed: "
    f"{train_purged + validation_purged + test_purged:,}"
)

print(
    "Records assigned to multiple partitions: "
    f"{len(set(train.index) & set(validation.index)) + len(set(train.index) & set(test.index)) + len(set(validation.index) & set(test.index))}"
)

if (
    set(train.index) & set(validation.index)
    or set(train.index) & set(test.index)
    or set(validation.index) & set(test.index)
):

    raise ValueError(
        "Record overlap detected between partitions."
    )

if (
    len(train) + len(validation) + len(test)
    > len(eligible)
):

    raise ValueError(
        "Partition totals exceed eligible observations."
    )

if (
    len(train) + len(validation) + len(test)
    + train_purged + validation_purged + test_purged
    != len(eligible)
):

    raise ValueError(
        "Eligible record reconciliation failed."
    )


# ============================================================
# 18. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("CHRONOLOGICAL SPLITTING COMPLETED")
print("=" * 75)

print("\nSaved partitions:")

print(OUTPUT_DIR / "train.csv")
print(OUTPUT_DIR / "validation.csv")
print(OUTPUT_DIR / "test.csv")

print("\nSaved reports:")

print(SUMMARY_FILE)
print(CLASS_SUMMARY_FILE)

print("\nIMPORTANT NOTES:")

print(
    "The split is chronological, not random."
)

print(
    "All stocks use common global date boundaries."
)

print(
    "Training and validation samples whose future targets "
    "cross partition boundaries were removed."
)

print(
    "The test partition is reserved for final evaluation."
)

print(
    "This split evaluates forecasting for the historical "
    "stock universe, not generalization to unseen stocks."
)

print(
    "No model has been trained yet."
)

print("=" * 75)
