
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_splits"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_inputs"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

FEATURE_REPORT = (
    REPORT_DIR / "model_feature_quality.csv"
)

FEATURE_MANIFEST = (
    REPORT_DIR / "model_feature_manifest.csv"
)


# ============================================================
# 2. DEFINE APPROVED PREDICTOR FEATURES
# ============================================================

# These features use information available at the current
# observation. They do not contain future target information.

BASE_FEATURES = [

    # Current price and observation timing
    "day_price",
    "days_since_previous_observation",

    # Intraday price range
    "intraday_range_pct",

    # Historical price returns
    "return_1_obs",
    "return_5_obs",
    "return_10_obs",
    "return_20_obs",

    # Relative price position
    "price_vs_sma_5_obs",
    "price_vs_sma_10_obs",
    "price_vs_sma_20_obs",

    # Historical price volatility
    "volatility_5_obs",
    "volatility_10_obs",
    "volatility_20_obs",

    # Current trading volume
    "log_volume",
    "volume_missing_flag",
    "zero_volume_flag",

    # Historical volume changes
    "volume_change_1_obs",
    "volume_change_5_obs",

    # Relative historical volume
    "volume_vs_sma_5_obs",
    "volume_vs_sma_10_obs",
    "volume_vs_sma_20_obs",

    # Recent volume coverage
    "volume_coverage_5_obs",
    "volume_coverage_10_obs",
    "volume_coverage_20_obs",

    # Recent trading activity
    "trading_activity_rate_5_obs",
    "trading_activity_rate_10_obs",
    "trading_activity_rate_20_obs",

    # Estimated traded value
    "log_estimated_traded_value_proxy",
]


# Date-derived features.

CALENDAR_FEATURES = [
    "calendar_year",
    "month_sin",
    "month_cos",
]

FEATURE_COLUMNS = (
    BASE_FEATURES + CALENDAR_FEATURES
)


# ============================================================
# 3. DEFINE METADATA AND TARGET COLUMNS
# ============================================================

# Metadata is retained for reporting and analysis.
# It is NOT included in X, the model predictor matrix.

METADATA_COLUMNS = [
    "date",
    "code",
    "name",
    "liquidity_class",
]

# Target values are stored separately from predictors.
# They must never be passed as input features.

TARGET_COLUMNS = [
    "target_next_observation_date",
    "target_days_to_next_observation",
    "target_next_price",
    "target_next_return",
    "target_next_return_pct",
    "target_direction",
    "target_direction_label",
]


# ============================================================
# 4. DEFINE SPLITS
# ============================================================

SPLITS = [
    "train",
    "validation",
    "test",
]


# ============================================================
# 5. VALIDATE FEATURE DEFINITIONS
# ============================================================

print("=" * 75)
print("PREPARING MODEL INPUTS AND CHECKING DATA LEAKAGE")
print("=" * 75)

if len(FEATURE_COLUMNS) != len(set(FEATURE_COLUMNS)):

    raise ValueError(
        "Duplicate predictor feature names found."
    )

if set(FEATURE_COLUMNS) & set(TARGET_COLUMNS):

    raise ValueError(
        "A target column has accidentally been included "
        "as a predictor."
    )

if set(FEATURE_COLUMNS) & set(METADATA_COLUMNS):

    raise ValueError(
        "A metadata column has accidentally been included "
        "as a predictor."
    )

for column in FEATURE_COLUMNS:

    if column.startswith("target_"):

        raise ValueError(
            f"Future target column included as a predictor: {column}"
        )

print(
    f"\nApproved predictor features: {len(FEATURE_COLUMNS)}"
)

print(
    f"Metadata columns: {len(METADATA_COLUMNS)}"
)

print(
    f"Target columns: {len(TARGET_COLUMNS)}"
)


# ============================================================
# 6. LOAD AND VALIDATE EACH SPLIT
# ============================================================

print("\nLoading chronological partitions...")

input_datasets = {}

for split in SPLITS:

    input_file = (
        SPLIT_DIR / f"{split}.csv"
    )

    if not input_file.exists():

        raise FileNotFoundError(
            f"Missing split file: {input_file}"
        )

    data = pd.read_csv(input_file)

    print(
        f"{split.title()} records loaded: {len(data):,}"
    )

    required_columns = (
        ["date", "code", "name", "liquidity_class"]
        + BASE_FEATURES
        + TARGET_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"{split} is missing columns: {missing_columns}"
        )

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    )

    data["target_next_observation_date"] = pd.to_datetime(
        data["target_next_observation_date"],
        errors="coerce",
    )

    if data["date"].isna().any():

        raise ValueError(
            f"Invalid dates found in {split}."
        )

    if data["code"].isna().any():

        raise ValueError(
            f"Missing stock codes found in {split}."
        )

    if data.duplicated(["code", "date"]).any():

        raise ValueError(
            f"Duplicate stock/date records found in {split}."
        )

    input_datasets[split] = data


# ============================================================
# 7. VERIFY CHRONOLOGICAL SEPARATION
# ============================================================

print("\nChecking chronological boundaries...")

train = input_datasets["train"]

validation = input_datasets["validation"]

test = input_datasets["test"]

if (
    train["target_next_observation_date"].max()
    >= validation["date"].min()
):

    raise ValueError(
        "Training targets overlap the validation period."
    )

if (
    validation["target_next_observation_date"].max()
    >= test["date"].min()
):

    raise ValueError(
        "Validation targets overlap the test period."
    )

print("Training and validation boundaries: valid.")
print("Validation and testing boundaries: valid.")


# ============================================================
# 8. GENERATE CALENDAR FEATURES
# ============================================================

print("\nCreating date-derived predictor features...")

for split in SPLITS:

    data = input_datasets[split]

    month = data["date"].dt.month

    data["calendar_year"] = (
        data["date"].dt.year
    )

    data["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )


# ============================================================
# 9. VALIDATE NUMERIC FEATURES
# ============================================================

print("\nChecking predictor data types and infinite values...")

for split in SPLITS:

    data = input_datasets[split]

    for column in FEATURE_COLUMNS:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

        if np.isinf(
            data[column].to_numpy(dtype=float)
        ).any():

            raise ValueError(
                f"Infinite values found in {column} "
                f"within {split}."
            )


# ============================================================
# 10. CHECK FEATURE QUALITY ACROSS SPLITS
# ============================================================

print("\nCalculating feature quality...")

quality_rows = []

for column in FEATURE_COLUMNS:

    row = {
        "feature": column,
    }

    for split in SPLITS:

        data = input_datasets[split]

        row[f"{split}_available"] = (
            data[column].notna().sum()
        )

        row[f"{split}_missing"] = (
            data[column].isna().sum()
        )

        row[f"{split}_missing_pct"] = (
            data[column].isna().mean() * 100
        )

    row["train_unique_values"] = (
        input_datasets["train"][column].nunique(
            dropna=True
        )
    )

    row["constant_in_train"] = (
        row["train_unique_values"] <= 1
    )

    quality_rows.append(row)


quality_report = pd.DataFrame(
    quality_rows
)


# ============================================================
# 11. CHECK FEATURES WITH HIGH MISSINGNESS
# ============================================================

high_missing = quality_report[
    quality_report["train_missing_pct"] >= 50
]

if not high_missing.empty:

    print("\nFeatures with at least 50% missing training values:")

    print(
        high_missing[
            [
                "feature",
                "train_missing",
                "train_missing_pct",
            ]
        ].round(2).to_string(index=False)
    )

else:

    print(
        "\nNo predictor features have at least "
        "50% missing training values."
    )


# ============================================================
# 12. CHECK CONSTANT AND UNAVAILABLE FEATURES
# ============================================================

constant_features = quality_report[
    quality_report["constant_in_train"]
]

print("\nFeatures constant or unavailable in training:")

if constant_features.empty:

    print("None.")

else:

    print(
        constant_features[
            [
                "feature",
                "train_unique_values",
            ]
        ].to_string(index=False)
    )


# ============================================================
# 13. CREATE INPUT MATRICES AND TARGET FILES
# ============================================================

print("\nPreparing separate predictor and target datasets...")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

for split in SPLITS:

    data = input_datasets[split].copy()

    # X: numeric model predictors only.
    X = data[FEATURE_COLUMNS].copy()

    # Metadata is kept separately so it cannot
    # accidentally be used as a predictor.
    metadata = data[
        METADATA_COLUMNS
    ].copy()

    # y: future prediction targets only.
    y = data[
        TARGET_COLUMNS
    ].copy()

    if not (
        len(X) == len(metadata) == len(y)
    ):

        raise ValueError(
            f"Row alignment failed for {split}."
        )

    X.to_csv(
        OUTPUT_DIR / f"X_{split}.csv",
        index=False,
    )

    metadata.to_csv(
        OUTPUT_DIR / f"metadata_{split}.csv",
        index=False,
    )

    y.to_csv(
        OUTPUT_DIR / f"y_{split}.csv",
        index=False,
    )

    print(
        f"{split.title()}: "
        f"{len(X):,} rows, "
        f"{len(FEATURE_COLUMNS)} predictors"
    )


# ============================================================
# 14. BUILD FEATURE MANIFEST
# ============================================================

print("\nCreating feature manifest...")

feature_manifest = pd.DataFrame({

    "feature": FEATURE_COLUMNS,

    "feature_group": [

        (
            "Price"
            if feature in BASE_FEATURES[:14]
            else (
                "Volume"
                if feature in BASE_FEATURES[14:]
                else "Calendar"
            )
        )

        for feature in FEATURE_COLUMNS

    ],

    "included_as_predictor": True,

})

feature_manifest.to_csv(
    FEATURE_MANIFEST,
    index=False,
)


# ============================================================
# 15. SAVE FEATURE QUALITY REPORT
# ============================================================

quality_report.to_csv(
    FEATURE_REPORT,
    index=False,
)


# ============================================================
# 16. DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("MODEL INPUT SUMMARY")
print("=" * 75)

print(
    f"Number of predictor features: {len(FEATURE_COLUMNS)}"
)

print(
    "Metadata columns kept outside X: "
    f"{len(METADATA_COLUMNS)}"
)

print(
    "Target columns kept outside X: "
    f"{len(TARGET_COLUMNS)}"
)

for split in SPLITS:

    print(
        f"{split.title()} rows: "
        f"{len(input_datasets[split]):,}"
    )


# ============================================================
# 17. FINAL LEAKAGE VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATA LEAKAGE VALIDATION")
print("=" * 75)

for column in FEATURE_COLUMNS:

    if column.startswith("target_"):

        raise ValueError(
            f"Target leakage detected: {column}"
        )

for forbidden_column in [
    "liquidity_class",
    "target_next_price",
    "target_next_return",
    "target_next_return_pct",
    "target_direction",
    "target_direction_label",
    "target_next_observation_date",
    "target_days_to_next_observation",
    "adjusted_price",
    "change_pct",
]:

    if forbidden_column in FEATURE_COLUMNS:

        raise ValueError(
            f"Forbidden predictor detected: {forbidden_column}"
        )

print("No target columns are included in X.")

print("Liquidity classification is kept as metadata only.")

print("Stock code is kept as metadata only.")

print("Future observation dates are excluded from X.")

print("All partitions contain identical predictor columns.")


# ============================================================
# 18. FINAL OUTPUT LOCATIONS
# ============================================================

print("\n" + "=" * 75)
print("MODEL INPUT PREPARATION COMPLETED")
print("=" * 75)

print("\nModel inputs:")

for split in SPLITS:

    print(f"X_{split}.csv")
    print(f"metadata_{split}.csv")
    print(f"y_{split}.csv")

print("\nReports:")

print(FEATURE_REPORT)
print(FEATURE_MANIFEST)

print("\nIMPORTANT NOTES:")

print(
    "No missing predictor values were filled."
)

print(
    "No feature scaling was performed."
)

print(
    "No future targets were used as predictors."
)

print(
    "Liquidity class and stock identity remain "
    "separate metadata."
)

print(
    "Imputation and scaling must be fitted using "
    "training data only."
)

print(
    "The test dataset remains reserved for final evaluation."
)

print("=" * 75)
