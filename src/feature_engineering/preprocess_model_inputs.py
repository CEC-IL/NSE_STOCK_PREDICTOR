
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "model_inputs"
)

OUTPUT_DIR = INPUT_DIR / "preprocessed"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "feature_engineering"
)

FEATURE_QUALITY_FILE = (
    REPORT_DIR / "model_feature_quality.csv"
)

QUALITY_OUTPUT = (
    REPORT_DIR / "preprocessing_quality.csv"
)

MANIFEST_OUTPUT = (
    REPORT_DIR / "preprocessing_feature_manifest.csv"
)

SCALER_REPORT = (
    REPORT_DIR / "robust_scaling_parameters.csv"
)

PREPROCESSOR_FILE = (
    OUTPUT_DIR / "preprocessing_objects.joblib"
)

SPLITS = [
    "train",
    "validation",
    "test",
]


# ============================================================
# 2. LOAD APPROVED FEATURE LIST
# ============================================================

print("=" * 75)
print("MODEL INPUT PREPROCESSING")
print("=" * 75)

print("\nLoading original feature quality report...")

if not FEATURE_QUALITY_FILE.exists():

    raise FileNotFoundError(
        f"Feature quality report not found: "
        f"{FEATURE_QUALITY_FILE}"
    )

quality_reference = pd.read_csv(
    FEATURE_QUALITY_FILE
)

required_quality_columns = [
    "feature",
    "train_missing_pct",
    "validation_missing_pct",
    "test_missing_pct",
]

missing_quality_columns = [
    column
    for column in required_quality_columns
    if column not in quality_reference.columns
]

if missing_quality_columns:

    raise ValueError(
        "Feature quality report is missing columns: "
        f"{missing_quality_columns}"
    )


FEATURE_COLUMNS = (
    quality_reference["feature"]
    .astype(str)
    .tolist()
)

if not FEATURE_COLUMNS:

    raise ValueError(
        "No approved predictor features found."
    )

if len(FEATURE_COLUMNS) != len(set(FEATURE_COLUMNS)):

    raise ValueError(
        "Duplicate predictor feature names found."
    )

print(
    f"Approved input features: {len(FEATURE_COLUMNS)}"
)


# ============================================================
# 3. DEFINE BINARY FEATURES
# ============================================================

# Binary features represent categories or yes/no indicators.
#
# We will leave these unscaled.
#
# Continuous numerical features will use RobustScaler.

BINARY_FEATURES = [
    "volume_missing_flag",
    "zero_volume_flag",
]

# Only scale features that are not binary indicators.

SCALE_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column not in BINARY_FEATURES
]

unknown_binary_features = (
    set(BINARY_FEATURES)
    - set(FEATURE_COLUMNS)
)

if unknown_binary_features:

    raise ValueError(
        "Expected binary features are missing from "
        f"the approved feature list: {unknown_binary_features}"
    )


# ============================================================
# 4. DEFINE METADATA AND TARGET COLUMNS
# ============================================================

# These columns are not model predictors.
#
# Metadata is preserved separately.
# Future targets are preserved separately.

METADATA_COLUMNS = [
    "date",
    "code",
    "name",
    "liquidity_class",
]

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
# 5. CHECK FEATURE DEFINITIONS FOR DATA LEAKAGE
# ============================================================

print("\nChecking approved feature definitions...")

if set(FEATURE_COLUMNS) & set(TARGET_COLUMNS):

    raise ValueError(
        "A future target column has been included "
        "in the predictor list."
    )

if set(FEATURE_COLUMNS) & set(METADATA_COLUMNS):

    raise ValueError(
        "A metadata column has been included "
        "in the predictor list."
    )

for column in FEATURE_COLUMNS:

    if column.startswith("target_"):

        raise ValueError(
            f"Future target leakage detected: {column}"
        )

FORBIDDEN_FEATURES = [
    "liquidity_class",
    "code",
    "name",
    "target_next_price",
    "target_next_return",
    "target_next_return_pct",
    "target_direction",
    "target_direction_label",
    "target_next_observation_date",
    "target_days_to_next_observation",
    "adjusted_price",
    "change",
    "change_pct",
    "previous",
]

for column in FORBIDDEN_FEATURES:

    if column in FEATURE_COLUMNS:

        raise ValueError(
            f"Forbidden feature detected: {column}"
        )

print("Predictor definitions passed initial leakage checks.")


# ============================================================
# 6. LOAD ALL THREE PARTITIONS
# ============================================================

print("\nLoading predictor datasets...")

datasets = {}
metadata_datasets = {}
target_datasets = {}

for split in SPLITS:

    feature_file = (
        INPUT_DIR / f"X_{split}.csv"
    )

    metadata_file = (
        INPUT_DIR / f"metadata_{split}.csv"
    )

    target_file = (
        INPUT_DIR / f"y_{split}.csv"
    )

    if not feature_file.exists():

        raise FileNotFoundError(feature_file)

    if not metadata_file.exists():

        raise FileNotFoundError(metadata_file)

    if not target_file.exists():

        raise FileNotFoundError(target_file)

    X = pd.read_csv(feature_file)

    metadata = pd.read_csv(metadata_file)

    targets = pd.read_csv(target_file)


    # --------------------------------------------------------
    # 6A. CHECK PREDICTOR COLUMNS
    # --------------------------------------------------------

    if X.columns.tolist() != FEATURE_COLUMNS:

        raise ValueError(
            f"{split} predictor columns do not match "
            "the approved feature list."
        )


    # --------------------------------------------------------
    # 6B. CHECK METADATA COLUMNS
    # --------------------------------------------------------

    missing_metadata = [
        column
        for column in METADATA_COLUMNS
        if column not in metadata.columns
    ]

    if missing_metadata:

        raise ValueError(
            f"{split} metadata is missing columns: "
            f"{missing_metadata}"
        )


    # --------------------------------------------------------
    # 6C. CHECK TARGET COLUMNS
    # --------------------------------------------------------

    missing_targets = [
        column
        for column in TARGET_COLUMNS
        if column not in targets.columns
    ]

    if missing_targets:

        raise ValueError(
            f"{split} target file is missing columns: "
            f"{missing_targets}"
        )


    # --------------------------------------------------------
    # 6D. CHECK ROW COUNTS
    # --------------------------------------------------------

    if not (
        len(X) == len(metadata) == len(targets)
    ):

        raise ValueError(
            f"Row alignment error in {split}."
        )


    # --------------------------------------------------------
    # 6E. VALIDATE METADATA AND TARGET DATE ALIGNMENT
    # --------------------------------------------------------

    # IMPORTANT:
    # Stock code is stored in metadata_train.csv,
    # metadata_validation.csv and metadata_test.csv.
    #
    # The target CSV files do not contain a code column.
    # Therefore, we validate the corresponding current
    # and future dates while preserving the original row order.

    metadata_dates = pd.to_datetime(
        metadata["date"],
        errors="coerce",
    )

    target_dates = pd.to_datetime(
        targets["target_next_observation_date"],
        errors="coerce",
    )

    if metadata_dates.isna().any():

        raise ValueError(
            f"Invalid metadata dates in {split}."
        )

    if metadata["code"].isna().any():

        raise ValueError(
            f"Missing stock codes in {split} metadata."
        )

    if metadata["code"].astype(str).str.strip().eq("").any():

        raise ValueError(
            f"Empty stock codes in {split} metadata."
        )

    if target_dates.isna().any():

        raise ValueError(
            f"Missing target dates in {split}."
        )

    if len(metadata_dates) != len(target_dates):

        raise ValueError(
            f"Date alignment failed in {split}."
        )

    if (target_dates <= metadata_dates).any():

        raise ValueError(
            f"Some target dates are not later than "
            f"their current observation dates in {split}."
        )

    # Check chronological order separately for each stock.
    # The dataset is sorted by stock code first, then date,
    # so dates do not have to increase globally.

    stock_date_differences = (
        metadata_dates.groupby(
            metadata["code"],
            sort=False,
        ).diff()
    )

    if (
        stock_date_differences.dropna()
        < pd.Timedelta(0)
    ).any():

        raise ValueError(
            f"Some stock observations are not chronologically "
            f"sorted in {split}."
        )


    # --------------------------------------------------------
    # 6F. CONVERT PREDICTORS TO NUMERIC VALUES
    # --------------------------------------------------------

    for column in FEATURE_COLUMNS:

        original = X[column]

        converted = pd.to_numeric(
            original,
            errors="coerce",
        )

        invalid_text = (
            original.notna()
            & converted.isna()
        )

        if invalid_text.any():

            raise ValueError(
                f"Non-numeric values found in "
                f"{column}, split={split}."
            )

        X[column] = converted


    # --------------------------------------------------------
    # 6G. CHECK INFINITE VALUES
    # --------------------------------------------------------

    if np.isinf(
        X.to_numpy(dtype=float)
    ).any():

        raise ValueError(
            f"Infinite predictor values found in {split}."
        )


    # --------------------------------------------------------
    # 6H. STORE PARTITIONS
    # --------------------------------------------------------

    datasets[split] = X

    metadata_datasets[split] = metadata

    target_datasets[split] = targets

    print(
        f"{split.title()}: {len(X):,} records"
    )


# ============================================================
# 7. CHECK TRAINING FEATURE AVAILABILITY
# ============================================================

print("\nChecking training feature availability...")

training = datasets["train"]

all_missing_training = [
    column
    for column in FEATURE_COLUMNS
    if training[column].notna().sum() == 0
]

if all_missing_training:

    raise ValueError(
        "These features contain no available training values: "
        f"{all_missing_training}"
    )

print(
    "All predictor features have available training values."
)


# ============================================================
# 8. IDENTIFY FEATURES REQUIRING MISSINGNESS INDICATORS
# ============================================================

print("\nIdentifying features requiring missingness indicators...")

# A missingness indicator is created if a feature has
# missing values in ANY partition.
#
# This includes features that are complete in training
# but have missing values in validation or testing.
#
# This allows us to monitor changes in data availability
# in later periods.

INDICATOR_FEATURES = []

for column in FEATURE_COLUMNS:

    missing_in_any_split = any(
        datasets[split][column].isna().any()
        for split in SPLITS
    )

    if missing_in_any_split:

        INDICATOR_FEATURES.append(column)


INDICATOR_COLUMNS = [
    f"{column}__missing"
    for column in INDICATOR_FEATURES
]

OUTPUT_FEATURES = (
    FEATURE_COLUMNS
    + INDICATOR_COLUMNS
)

print(
    f"Original predictor features: {len(FEATURE_COLUMNS)}"
)

print(
    f"Missingness indicators: {len(INDICATOR_FEATURES)}"
)

print(
    f"Total processed features: {len(OUTPUT_FEATURES)}"
)


# ============================================================
# 9. FIT MEDIAN IMPUTER USING TRAINING DATA ONLY
# ============================================================

print("\nFitting median imputer on training data only...")

imputer = SimpleImputer(
    strategy="median",
)

# Only the training dataset is used to calculate
# the median replacement values.

imputer.fit(
    training[FEATURE_COLUMNS]
)

if np.isnan(imputer.statistics_).any():

    raise ValueError(
        "Undefined training medians found."
    )

print(
    "Median imputer fitted successfully."
)


# ============================================================
# 10. APPLY IMPUTATION TO ALL PARTITIONS
# ============================================================

print("\nApplying training-based median imputation...")

imputed_datasets = {}

for split in SPLITS:

    original_X = datasets[split][FEATURE_COLUMNS].copy()

    # Save missingness information BEFORE imputation.

    missing_flags = (
        original_X[INDICATOR_FEATURES]
        .isna()
        .astype("int8")
    )

    # Apply the already fitted training imputer.

    transformed_values = imputer.transform(
        original_X
    )

    transformed_df = pd.DataFrame(
        transformed_values,
        columns=FEATURE_COLUMNS,
    )

    # Add the missingness indicators.
    # The indicators are deliberately not imputed.

    for column in INDICATOR_FEATURES:

        transformed_df[
            f"{column}__missing"
        ] = missing_flags[column].to_numpy()

    if transformed_df.columns.tolist() != OUTPUT_FEATURES:

        raise ValueError(
            f"Processed feature mismatch in {split}."
        )

    if transformed_df.isna().any().any():

        raise ValueError(
            f"Missing values remain after imputation in {split}."
        )

    if np.isinf(
        transformed_df.to_numpy(dtype=float)
    ).any():

        raise ValueError(
            f"Infinite values found after imputation in {split}."
        )

    imputed_datasets[split] = transformed_df

    print(
        f"{split.title()}: "
        f"{len(transformed_df):,} rows, "
        f"{transformed_df.shape[1]} features, "
        "0 missing values"
    )


# ============================================================
# 11. FIT ROBUST SCALER USING TRAINING DATA ONLY
# ============================================================

print("\nFitting robust scaler on training data only...")

# Binary indicators are not scaled.
#
# Continuous features use the training median and
# interquartile range.

scaler = RobustScaler()

scaler.fit(
    imputed_datasets["train"][SCALE_COLUMNS]
)

if not np.isfinite(scaler.center_).all():

    raise ValueError(
        "Invalid training centres found in scaler."
    )

if not np.isfinite(scaler.scale_).all():

    raise ValueError(
        "Invalid training scaling factors found."
    )

print(
    f"Robust scaler fitted using "
    f"{len(imputed_datasets['train']):,} training rows."
)

print(
    f"Continuous features scaled: {len(SCALE_COLUMNS)}"
)

print(
    f"Binary features left unscaled: {len(BINARY_FEATURES)}"
)

print(
    f"Missingness indicators left unscaled: "
    f"{len(INDICATOR_FEATURES)}"
)


# ============================================================
# 12. APPLY ROBUST SCALING TO ALL PARTITIONS
# ============================================================

print("\nApplying training-based robust scaling...")

scaled_datasets = {}

for split in SPLITS:

    # Copy the imputed dataset first.
    # This preserves all binary and missingness indicators.

    transformed_df = (
        imputed_datasets[split].copy()
    )

    # Transform only continuous numerical features.

    scaled_values = scaler.transform(
        imputed_datasets[split][SCALE_COLUMNS]
    )

    scaled_features_df = pd.DataFrame(
        scaled_values,
        columns=SCALE_COLUMNS,
    )

    for column in SCALE_COLUMNS:

        transformed_df[column] = (
            scaled_features_df[column].to_numpy()
        )

    if transformed_df.columns.tolist() != OUTPUT_FEATURES:

        raise ValueError(
            f"Scaled feature mismatch in {split}."
        )

    if transformed_df.isna().any().any():

        raise ValueError(
            f"Missing values found after scaling in {split}."
        )

    if not np.isfinite(
        transformed_df.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"Non-finite values found after scaling in {split}."
        )

    scaled_datasets[split] = transformed_df

    print(
        f"{split.title()}: "
        f"{len(transformed_df):,} rows, "
        f"{transformed_df.shape[1]} features"
    )


# ============================================================
# 13. CREATE IMPUTATION QUALITY REPORT
# ============================================================

print("\nBuilding imputation quality report...")

imputation_rows = []

for index, feature in enumerate(FEATURE_COLUMNS):

    indicator_created = (
        feature in INDICATOR_FEATURES
    )

    imputation_rows.append({

        "feature": feature,

        "training_median": imputer.statistics_[index],

        "train_missing_before": (
            datasets["train"][feature].isna().sum()
        ),

        "train_missing_pct_before": (
            datasets["train"][feature].isna().mean() * 100
        ),

        "validation_missing_before": (
            datasets["validation"][feature].isna().sum()
        ),

        "validation_missing_pct_before": (
            datasets["validation"][feature].isna().mean() * 100
        ),

        "test_missing_before": (
            datasets["test"][feature].isna().sum()
        ),

        "test_missing_pct_before": (
            datasets["test"][feature].isna().mean() * 100
        ),

        "missingness_indicator_created": (
            indicator_created
        ),

    })


imputation_report = pd.DataFrame(
    imputation_rows
)


# ============================================================
# 14. CREATE ROBUST SCALING PARAMETERS REPORT
# ============================================================

print("Building robust scaling parameter report...")

scaling_report = pd.DataFrame({

    "feature": SCALE_COLUMNS,

    "training_center_median": scaler.center_,

    "training_interquartile_scale": scaler.scale_,

})

scaling_report["scaling_method"] = "RobustScaler"

scaling_report["fit_on"] = "Training only"


# ============================================================
# 15. CREATE FEATURE MANIFEST
# ============================================================

print("Creating processed feature manifest...")

manifest_rows = []

for feature in FEATURE_COLUMNS:

    manifest_rows.append({

        "feature": feature,

        "feature_type": "Original predictor",

        "included_in_model": True,

        "scaling_applied": (
            feature in SCALE_COLUMNS
        ),

    })


for feature in INDICATOR_FEATURES:

    manifest_rows.append({

        "feature": f"{feature}__missing",

        "feature_type": "Missingness indicator",

        "included_in_model": True,

        "scaling_applied": False,

    })


feature_manifest = pd.DataFrame(
    manifest_rows
)


# ============================================================
# 16. SAVE PROCESSED DATASETS
# ============================================================

print("\nSaving imputed and scaled datasets...")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

for split in SPLITS:

    # Tree-based model inputs:
    # median imputed, unscaled.

    imputed_datasets[split].to_csv(
        OUTPUT_DIR / f"X_{split}_tree.csv",
        index=False,
    )

    # Scale-sensitive model inputs:
    # continuous features scaled, binary indicators unscaled.

    scaled_datasets[split].to_csv(
        OUTPUT_DIR / f"X_{split}_scaled.csv",
        index=False,
    )


# ============================================================
# 17. SAVE REUSABLE PREPROCESSING OBJECTS
# ============================================================

print("\nSaving reusable preprocessing objects...")

preprocessing_objects = {

    "input_features": FEATURE_COLUMNS,

    "output_features": OUTPUT_FEATURES,

    "scale_columns": SCALE_COLUMNS,

    "binary_features": BINARY_FEATURES,

    "indicator_features": INDICATOR_FEATURES,

    "imputer": imputer,

    "scaler": scaler,

}

joblib.dump(
    preprocessing_objects,
    PREPROCESSOR_FILE,
)


# ============================================================
# 18. SAVE REPORTS
# ============================================================

print("\nSaving preprocessing reports...")

imputation_report.to_csv(
    QUALITY_OUTPUT,
    index=False,
)

scaling_report.to_csv(
    SCALER_REPORT,
    index=False,
)

feature_manifest.to_csv(
    MANIFEST_OUTPUT,
    index=False,
)


# ============================================================
# 19. FINAL PREPROCESSING VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL PREPROCESSING VALIDATION")
print("=" * 75)

for split in SPLITS:

    print(f"\n{split.upper()}")

    print(
        f"Original rows: "
        f"{len(datasets[split]):,}"
    )

    print(
        f"Imputed rows: "
        f"{len(imputed_datasets[split]):,}"
    )

    print(
        f"Scaled rows: "
        f"{len(scaled_datasets[split]):,}"
    )

    print(
        "Missing values after imputation: "
        f"{imputed_datasets[split].isna().sum().sum()}"
    )

    print(
        "Missing values after scaling: "
        f"{scaled_datasets[split].isna().sum().sum()}"
    )

    print(
        "Infinite values after scaling: "
        f"{np.isinf(scaled_datasets[split].to_numpy(dtype=float)).sum()}"
    )

    if (
        len(datasets[split])
        != len(imputed_datasets[split])
        or len(datasets[split])
        != len(scaled_datasets[split])
    ):

        raise ValueError(
            f"Row reconciliation failed in {split}."
        )

    if (
        imputed_datasets[split].columns.tolist()
        != OUTPUT_FEATURES
    ):

        raise ValueError(
            f"Imputed feature columns do not match in {split}."
        )

    if (
        scaled_datasets[split].columns.tolist()
        != OUTPUT_FEATURES
    ):

        raise ValueError(
            f"Scaled feature columns do not match in {split}."
        )


# ============================================================
# 20. VALIDATE BINARY AND MISSINGNESS INDICATORS
# ============================================================

print("\nChecking binary and missingness indicators...")

for split in SPLITS:

    data = imputed_datasets[split]

    for column in BINARY_FEATURES + INDICATOR_COLUMNS:

        unexpected_values = (
            ~data[column].isin([0, 1])
        )

        if unexpected_values.any():

            raise ValueError(
                f"Invalid binary values found in "
                f"{column}, split={split}."
            )

print("All binary and missingness indicators are valid.")


# ============================================================
# 21. FINAL LEAKAGE VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL DATA LEAKAGE VALIDATION")
print("=" * 75)

for column in OUTPUT_FEATURES:

    if column.startswith("target_"):

        raise ValueError(
            f"Future target leakage detected: {column}"
        )

if set(OUTPUT_FEATURES) & set(METADATA_COLUMNS):

    raise ValueError(
        "Metadata columns were included in model inputs."
    )

if set(OUTPUT_FEATURES) & set(TARGET_COLUMNS):

    raise ValueError(
        "Target columns were included in model inputs."
    )

print("No target columns are included in X.")

print("No metadata columns are included in X.")

print("Stock code remains separate.")

print("Liquidity classification remains separate.")

print("Future observation dates remain separate.")

print("All partitions have identical feature columns.")


# ============================================================
# 22. PREPROCESSING SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("PREPROCESSING SUMMARY")
print("=" * 75)

print(
    f"Original predictor features: "
    f"{len(FEATURE_COLUMNS)}"
)

print(
    f"Missingness indicators: "
    f"{len(INDICATOR_FEATURES)}"
)

print(
    f"Final model input features: "
    f"{len(OUTPUT_FEATURES)}"
)

print(
    f"Continuous features scaled: "
    f"{len(SCALE_COLUMNS)}"
)

print(
    f"Binary features not scaled: "
    f"{len(BINARY_FEATURES) + len(INDICATOR_FEATURES)}"
)

print(
    f"Training rows: "
    f"{len(imputed_datasets['train']):,}"
)

print(
    f"Validation rows: "
    f"{len(imputed_datasets['validation']):,}"
)

print(
    f"Testing rows: "
    f"{len(imputed_datasets['test']):,}"
)


# ============================================================
# 23. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("MODEL INPUT PREPROCESSING COMPLETED")
print("=" * 75)

print("\nGENERATED DATASETS:")

for split in SPLITS:

    print(
        OUTPUT_DIR / f"X_{split}_tree.csv"
    )

    print(
        OUTPUT_DIR / f"X_{split}_scaled.csv"
    )


print("\nSAVED PREPROCESSING OBJECTS:")

print(PREPROCESSOR_FILE)


print("\nSAVED REPORTS:")

print(QUALITY_OUTPUT)

print(SCALER_REPORT)

print(MANIFEST_OUTPUT)


print("\nIMPORTANT NOTES:")

print(
    "Median imputation was fitted using training data only."
)

print(
    "Robust scaling was fitted using training data only."
)

print(
    "Validation and test data were transformed without "
    "fitting new preprocessing parameters."
)

print(
    "Missingness indicators were created for features "
    "with missing values in any partition."
)

print(
    "Binary and missingness indicators were not scaled."
)

print(
    "Tree model inputs are imputed but unscaled."
)

print(
    "Scaled model inputs use training medians and "
    "interquartile ranges."
)

print(
    "Original predictor, target and metadata datasets "
    "were not modified."
)

print(
    "No machine-learning models have been trained yet."
)

print("=" * 75)
