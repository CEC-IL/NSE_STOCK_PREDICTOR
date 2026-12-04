
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier, DummyRegressor

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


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

PREPROCESSED_DIR = INPUT_DIR / "preprocessed"

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "baseline_models"
)

REGRESSION_REPORT = (
    REPORT_DIR / "baseline_regression_metrics.csv"
)

CLASSIFICATION_REPORT = (
    REPORT_DIR / "baseline_classification_metrics.csv"
)

CLASS_DETAIL_REPORT = (
    REPORT_DIR / "baseline_classification_report.csv"
)

CONFUSION_REPORT = (
    REPORT_DIR / "baseline_confusion_matrices.csv"
)

PREDICTIONS_REPORT = (
    REPORT_DIR / "baseline_validation_predictions.csv"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

CLASS_LABELS = [
    "Up",
    "Down",
    "Unchanged",
]


# ============================================================
# 3. LOAD DATASETS
# ============================================================

print("=" * 75)
print("BASELINE MODEL DEVELOPMENT")
print("=" * 75)

print("\nLoading preprocessed training predictors...")

X_train = pd.read_csv(
    PREPROCESSED_DIR / "X_train_tree.csv"
)

print("Loading preprocessed validation predictors...")

X_validation = pd.read_csv(
    PREPROCESSED_DIR / "X_validation_tree.csv"
)

print("Loading training targets...")

y_train = pd.read_csv(
    INPUT_DIR / "y_train.csv"
)

print("Loading validation targets...")

y_validation = pd.read_csv(
    INPUT_DIR / "y_validation.csv"
)

print("Loading validation metadata...")

metadata_validation = pd.read_csv(
    INPUT_DIR / "metadata_validation.csv"
)


# ============================================================
# 4. VALIDATE DATASETS
# ============================================================

print("\nValidating input datasets...")

if not (
    len(X_train) == len(y_train)
):

    raise ValueError(
        "Training predictor and target row counts differ."
    )

if not (
    len(X_validation)
    == len(y_validation)
    == len(metadata_validation)
):

    raise ValueError(
        "Validation predictor, target and metadata "
        "row counts differ."
    )

if X_train.columns.tolist() != X_validation.columns.tolist():

    raise ValueError(
        "Training and validation predictor columns differ."
    )

required_targets = [
    "target_next_price",
    "target_next_return",
    "target_direction_label",
]

for column in required_targets:

    if column not in y_train.columns:

        raise ValueError(
            f"Missing training target: {column}"
        )

    if column not in y_validation.columns:

        raise ValueError(
            f"Missing validation target: {column}"
        )


# Convert target columns to numeric.

for column in [
    "target_next_price",
    "target_next_return",
]:

    y_train[column] = pd.to_numeric(
        y_train[column],
        errors="coerce",
    )

    y_validation[column] = pd.to_numeric(
        y_validation[column],
        errors="coerce",
    )


train_direction = (
    y_train["target_direction_label"]
    .astype(str)
)

validation_direction = (
    y_validation["target_direction_label"]
    .astype(str)
)


# Check target completeness.

if y_train[required_targets].isna().any().any():

    raise ValueError(
        "Missing targets found in training dataset."
    )

if y_validation[required_targets].isna().any().any():

    raise ValueError(
        "Missing targets found in validation dataset."
    )

if not set(train_direction.unique()).issubset(
    CLASS_LABELS
):

    raise ValueError(
        "Unexpected direction labels in training data."
    )

if not set(validation_direction.unique()).issubset(
    CLASS_LABELS
):

    raise ValueError(
        "Unexpected direction labels in validation data."
    )


# Check predictor values.

if not np.isfinite(
    X_train.to_numpy(dtype=float)
).all():

    raise ValueError(
        "Invalid values found in training predictors."
    )

if not np.isfinite(
    X_validation.to_numpy(dtype=float)
).all():

    raise ValueError(
        "Invalid values found in validation predictors."
    )


# ============================================================
# 5. DISPLAY DATASET SIZES
# ============================================================

print("\n" + "=" * 75)
print("DATASET SIZES")
print("=" * 75)

print(f"Training records: {len(X_train):,}")

print(f"Validation records: {len(X_validation):,}")

print(f"Predictor features: {X_train.shape[1]}")

print("\nTraining direction distribution:")

print(
    train_direction.value_counts().to_string()
)

print("\nValidation direction distribution:")

print(
    validation_direction.value_counts().to_string()
)


# ============================================================
# 6. PREPARE REGRESSION TARGETS
# ============================================================

print("\nPreparing regression targets...")

train_returns = (
    y_train["target_next_return"].to_numpy(dtype=float)
)

validation_returns = (
    y_validation["target_next_return"].to_numpy(dtype=float)
)

current_prices = pd.to_numeric(
    X_validation["day_price"],
    errors="coerce",
).to_numpy(dtype=float)

actual_next_prices = (
    y_validation["target_next_price"].to_numpy(dtype=float)
)

if not np.isfinite(current_prices).all():

    raise ValueError(
        "Invalid current prices in validation predictors."
    )

if (current_prices <= 0).any():

    raise ValueError(
        "Non-positive current prices in validation predictors."
    )

if not np.isfinite(actual_next_prices).all():

    raise ValueError(
        "Invalid next prices in validation targets."
    )


# ============================================================
# 7. TRAIN ZERO-RETURN REGRESSION BASELINE
# ============================================================

print("\n" + "=" * 75)
print("REGRESSION BASELINE 1: ZERO RETURN")
print("=" * 75)

# This model predicts zero return for every observation.
#
# Consequently, predicted next price equals current price.

zero_return_model = DummyRegressor(
    strategy="constant",
    constant=0.0,
)

zero_return_model.fit(
    X_train,
    train_returns,
)

zero_return_predictions = (
    zero_return_model.predict(X_validation)
)

zero_return_price_predictions = (
    current_prices
    * (1 + zero_return_predictions)
)

print(
    "Predicted return for every validation observation: 0%"
)

print(
    "Predicted next price equals current price."
)


# ============================================================
# 8. TRAIN MEDIAN-RETURN REGRESSION BASELINE
# ============================================================

print("\n" + "=" * 75)
print("REGRESSION BASELINE 2: MEDIAN RETURN")
print("=" * 75)

median_return_model = DummyRegressor(
    strategy="median",
)

median_return_model.fit(
    X_train,
    train_returns,
)

median_return_predictions = (
    median_return_model.predict(X_validation)
)

median_return_price_predictions = (
    current_prices
    * (1 + median_return_predictions)
)

training_median_return = np.median(
    train_returns
)

print(
    "Training median next-observation return: "
    f"{training_median_return * 100:.6f}%"
)


# ============================================================
# 9. EVALUATE REGRESSION BASELINES
# ============================================================

print("\n" + "=" * 75)
print("REGRESSION BASELINE EVALUATION")
print("=" * 75)


def evaluate_regression(
    model_name,
    predicted_returns,
    predicted_prices,
):

    mae_return = mean_absolute_error(
        validation_returns,
        predicted_returns,
    )

    rmse_return = np.sqrt(
        mean_squared_error(
            validation_returns,
            predicted_returns,
        )
    )

    r2_return = r2_score(
        validation_returns,
        predicted_returns,
    )

    mae_price = mean_absolute_error(
        actual_next_prices,
        predicted_prices,
    )

    rmse_price = np.sqrt(
        mean_squared_error(
            actual_next_prices,
            predicted_prices,
        )
    )

    return {

        "model": model_name,

        "mae_return_percentage_points": (
            mae_return * 100
        ),

        "rmse_return_percentage_points": (
            rmse_return * 100
        ),

        "r2_return": r2_return,

        "mae_next_price_ksh": mae_price,

        "rmse_next_price_ksh": rmse_price,

    }


regression_results = [

    evaluate_regression(
        "Zero Return",
        zero_return_predictions,
        zero_return_price_predictions,
    ),

    evaluate_regression(
        "Training Median Return",
        median_return_predictions,
        median_return_price_predictions,
    ),

]

regression_summary = pd.DataFrame(
    regression_results
)

print(
    regression_summary.round(6).to_string(index=False)
)


# ============================================================
# 10. TRAIN MOST-FREQUENT CLASSIFICATION BASELINE
# ============================================================

print("\n" + "=" * 75)
print("CLASSIFICATION BASELINE 1: MOST FREQUENT CLASS")
print("=" * 75)

most_frequent_model = DummyClassifier(
    strategy="most_frequent",
)

most_frequent_model.fit(
    X_train,
    train_direction,
)

most_frequent_predictions = (
    most_frequent_model.predict(X_validation)
)

print(
    "Most frequent training class: "
    f"{most_frequent_model.classes_[np.argmax(most_frequent_model.class_prior_)]}"
)


# ============================================================
# 11. TRAIN UNCHANGED CLASSIFICATION BASELINE
# ============================================================

print("\n" + "=" * 75)
print("CLASSIFICATION BASELINE 2: ALWAYS UNCHANGED")
print("=" * 75)

unchanged_model = DummyClassifier(
    strategy="constant",
    constant="Unchanged",
)

unchanged_model.fit(
    X_train,
    train_direction,
)

unchanged_predictions = (
    unchanged_model.predict(X_validation)
)

print(
    "This model predicts Unchanged for every observation."
)


# ============================================================
# 12. EVALUATE CLASSIFICATION BASELINES
# ============================================================

print("\n" + "=" * 75)
print("CLASSIFICATION BASELINE EVALUATION")
print("=" * 75)


def evaluate_classification(
    model_name,
    actual,
    predicted,
):

    return {

        "model": model_name,

        "accuracy": accuracy_score(
            actual,
            predicted,
        ),

        "balanced_accuracy": balanced_accuracy_score(
            actual,
            predicted,
        ),

        "macro_precision": precision_score(
            actual,
            predicted,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "macro_recall": recall_score(
            actual,
            predicted,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0,
        ),

        "weighted_f1": f1_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0,
        ),

    }


classification_results = [

    evaluate_classification(
        "Most Frequent Class",
        validation_direction,
        most_frequent_predictions,
    ),

    evaluate_classification(
        "Always Unchanged",
        validation_direction,
        unchanged_predictions,
    ),

]

classification_summary = pd.DataFrame(
    classification_results
)

print(
    classification_summary.round(6).to_string(index=False)
)


# ============================================================
# 13. GENERATE DETAILED CLASSIFICATION REPORTS
# ============================================================

print("\n" + "=" * 75)
print("MOST FREQUENT CLASS - DETAILED REPORT")
print("=" * 75)

detailed_report = classification_report(
    validation_direction,
    most_frequent_predictions,
    labels=CLASS_LABELS,
    zero_division=0,
    output_dict=True,
)

detailed_report_df = (
    pd.DataFrame(detailed_report)
    .transpose()
    .reset_index()
    .rename(columns={"index": "class_or_metric"})
)

print(
    detailed_report_df.to_string(index=False)
)


# ============================================================
# 14. CREATE CONFUSION MATRICES
# ============================================================

confusion_rows = []

for model_name, predictions in [

    ("Most Frequent Class", most_frequent_predictions),

    ("Always Unchanged", unchanged_predictions),

]:

    matrix = confusion_matrix(
        validation_direction,
        predictions,
        labels=CLASS_LABELS,
    )

    for actual_index, actual_class in enumerate(CLASS_LABELS):

        for predicted_index, predicted_class in enumerate(CLASS_LABELS):

            confusion_rows.append({

                "model": model_name,

                "actual_class": actual_class,

                "predicted_class": predicted_class,

                "records": int(
                    matrix[actual_index, predicted_index]
                ),

            })


confusion_df = pd.DataFrame(
    confusion_rows
)


# ============================================================
# 15. CREATE VALIDATION PREDICTION AUDIT
# ============================================================

print("\nCreating validation prediction audit...")

predictions_audit = metadata_validation[
    [
        "date",
        "code",
        "name",
        "liquidity_class",
    ]
].copy()

predictions_audit["actual_next_price"] = (
    actual_next_prices
)

predictions_audit["current_price"] = (
    current_prices
)

predictions_audit["actual_next_return_pct"] = (
    validation_returns * 100
)

predictions_audit["zero_return_predicted_return_pct"] = (
    zero_return_predictions * 100
)

predictions_audit["zero_return_predicted_next_price"] = (
    zero_return_price_predictions
)

predictions_audit["median_return_predicted_return_pct"] = (
    median_return_predictions * 100
)

predictions_audit["median_return_predicted_next_price"] = (
    median_return_price_predictions
)

predictions_audit["actual_direction"] = (
    validation_direction.to_numpy()
)

predictions_audit["most_frequent_predicted_direction"] = (
    most_frequent_predictions
)

predictions_audit["unchanged_predicted_direction"] = (
    unchanged_predictions
)


# ============================================================
# 16. SAVE REPORTS
# ============================================================

print("\nSaving baseline model evaluation reports...")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

regression_summary.to_csv(
    REGRESSION_REPORT,
    index=False,
)

classification_summary.to_csv(
    CLASSIFICATION_REPORT,
    index=False,
)

detailed_report_df.to_csv(
    CLASS_DETAIL_REPORT,
    index=False,
)

confusion_df.to_csv(
    CONFUSION_REPORT,
    index=False,
)

predictions_audit.to_csv(
    PREDICTIONS_REPORT,
    index=False,
)


# ============================================================
# 17. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL BASELINE MODEL VALIDATION")
print("=" * 75)

print(
    f"Training observations: {len(X_train):,}"
)

print(
    f"Validation observations: {len(X_validation):,}"
)

print(
    f"Regression baselines evaluated: "
    f"{len(regression_summary)}"
)

print(
    f"Classification baselines evaluated: "
    f"{len(classification_summary)}"
)

print(
    f"Validation prediction records: "
    f"{len(predictions_audit):,}"
)

if len(predictions_audit) != len(X_validation):

    raise ValueError(
        "Validation prediction audit row count mismatch."
    )

if regression_summary.isna().any().any():

    raise ValueError(
        "Missing regression metrics found."
    )

if classification_summary.isna().any().any():

    raise ValueError(
        "Missing classification metrics found."
    )


# ============================================================
# 18. REPORT LOCATIONS
# ============================================================

print("\n" + "=" * 75)
print("BASELINE MODEL DEVELOPMENT COMPLETED")
print("=" * 75)

print("\nSaved reports:")

print(REGRESSION_REPORT)

print(CLASSIFICATION_REPORT)

print(CLASS_DETAIL_REPORT)

print(CONFUSION_REPORT)

print(PREDICTIONS_REPORT)

print("\nIMPORTANT NOTES:")

print(
    "Only training and validation data were used."
)

print(
    "The testing dataset was not loaded or evaluated."
)

print(
    "The regression target is next-observation return."
)

print(
    "Predicted next prices are reconstructed "
    "from current prices and predicted returns."
)

print(
    "Direction classification uses Up, Down and Unchanged."
)

print(
    "These are simple benchmark models, not final "
    "predictive models."
)

print("=" * 75)
