
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning

from sklearn.linear_model import Ridge, LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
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

PREPROCESSED_DIR = (
    INPUT_DIR / "preprocessed"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "baseline_models"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "baseline"
)

REGRESSION_RESULTS = (
    REPORT_DIR / "ridge_regression_validation.csv"
)

CLASSIFICATION_RESULTS = (
    REPORT_DIR / "logistic_classification_validation.csv"
)

CLASSIFICATION_DETAILS = (
    REPORT_DIR / "logistic_classification_details.csv"
)

CONFUSION_RESULTS = (
    REPORT_DIR / "logistic_confusion_matrices.csv"
)

REGRESSION_PREDICTIONS = (
    REPORT_DIR / "ridge_validation_predictions.csv"
)

CLASSIFICATION_PREDICTIONS = (
    REPORT_DIR / "logistic_validation_predictions.csv"
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

# Ridge regularization strengths to compare.
# Selection will be based on validation return MAE.

RIDGE_ALPHAS = [
    0.1,
    1.0,
    10.0,
    100.0,
]

# Classification labels and their reporting order.

CLASS_LABELS = [
    "Up",
    "Down",
    "Unchanged",
]

# Logistic Regression settings.

LOGISTIC_MAX_ITER = 1000


# ============================================================
# 3. LOAD DATASETS
# ============================================================

print("=" * 75)
print("INITIAL MACHINE-LEARNING MODEL TRAINING")
print("=" * 75)

print("\nLoading scaled training predictors...")

X_train = pd.read_csv(
    PREPROCESSED_DIR / "X_train_scaled.csv"
)

print("Loading scaled validation predictors...")

X_validation = pd.read_csv(
    PREPROCESSED_DIR / "X_validation_scaled.csv"
)

print("Loading unscaled validation predictors...")

# We use this file only to retrieve the current share price.
# It is not used to train the model.

X_validation_original = pd.read_csv(
    INPUT_DIR / "X_validation.csv"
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
# 4. VALIDATE INPUT DATASETS
# ============================================================

print("\nValidating input datasets...")

if X_train.columns.tolist() != X_validation.columns.tolist():

    raise ValueError(
        "Training and validation predictor columns differ."
    )

if len(X_train) != len(y_train):

    raise ValueError(
        "Training predictor and target counts differ."
    )

if not (
    len(X_validation)
    == len(X_validation_original)
    == len(y_validation)
    == len(metadata_validation)
):

    raise ValueError(
        "Validation predictor, target and metadata counts differ."
    )

required_target_columns = [
    "target_next_return",
    "target_next_price",
    "target_direction_label",
]

for column in required_target_columns:

    if column not in y_train.columns:

        raise ValueError(
            f"Missing training target: {column}"
        )

    if column not in y_validation.columns:

        raise ValueError(
            f"Missing validation target: {column}"
        )

if "day_price" not in X_validation_original.columns:

    raise ValueError(
        "Current day_price is missing from validation predictors."
    )

if "code" not in metadata_validation.columns:

    raise ValueError(
        "Stock code is missing from validation metadata."
    )

if "date" not in metadata_validation.columns:

    raise ValueError(
        "Date is missing from validation metadata."
    )


# ============================================================
# 5. STANDARDIZE TARGET DATA TYPES
# ============================================================

print("\nStandardizing target data types...")

for column in [
    "target_next_return",
    "target_next_price",
]:

    y_train[column] = pd.to_numeric(
        y_train[column],
        errors="coerce",
    )

    y_validation[column] = pd.to_numeric(
        y_validation[column],
        errors="coerce",
    )

train_returns = y_train[
    "target_next_return"
].to_numpy(dtype=float)

validation_returns = y_validation[
    "target_next_return"
].to_numpy(dtype=float)

actual_next_prices = y_validation[
    "target_next_price"
].to_numpy(dtype=float)

current_prices = pd.to_numeric(
    X_validation_original["day_price"],
    errors="coerce",
).to_numpy(dtype=float)

train_direction = (
    y_train["target_direction_label"]
    .astype("string")
)

validation_direction = (
    y_validation["target_direction_label"]
    .astype("string")
)


# Check that all regression targets are valid.

if not np.isfinite(train_returns).all():

    raise ValueError(
        "Invalid training return targets found."
    )

if not np.isfinite(validation_returns).all():

    raise ValueError(
        "Invalid validation return targets found."
    )

if not np.isfinite(actual_next_prices).all():

    raise ValueError(
        "Invalid next-price targets found."
    )

if not np.isfinite(current_prices).all():

    raise ValueError(
        "Invalid current prices found."
    )

if (current_prices <= 0).any():

    raise ValueError(
        "Non-positive current prices found."
    )

if (actual_next_prices <= 0).any():

    raise ValueError(
        "Non-positive next prices found."
    )

if train_direction.isna().any():

    raise ValueError(
        "Missing training direction labels found."
    )

if validation_direction.isna().any():

    raise ValueError(
        "Missing validation direction labels found."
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


# Check predictors for missing and infinite values.

for name, data in [
    ("Training", X_train),
    ("Validation", X_validation),
]:

    if data.isna().any().any():

        raise ValueError(
            f"Missing values found in {name.lower()} predictors."
        )

    if not np.isfinite(
        data.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"Infinite values found in {name.lower()} predictors."
        )


# ============================================================
# 6. DISPLAY DATASET SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("MODEL DATASET SUMMARY")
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
# 7. RIDGE REGRESSION - TRAIN AND COMPARE ALPHAS
# ============================================================

print("\n" + "=" * 75)
print("RIDGE REGRESSION: RETURN PREDICTION")
print("=" * 75)

ridge_results = []

ridge_models = {}

ridge_predictions = {}

ridge_price_predictions = {}

for alpha in RIDGE_ALPHAS:

    print(
        f"\nTraining Ridge Regression with alpha={alpha}..."
    )

    model = Ridge(
        alpha=alpha,
        solver="lsqr",
        tol=1e-4,
        max_iter=5000,
    )

    model.fit(
        X_train,
        train_returns,
    )

    predicted_returns = model.predict(
        X_validation
    )

    # Convert predicted returns into predicted prices.

    predicted_prices = (
        current_prices * (1 + predicted_returns)
    )

    # Return-level evaluation.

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

    # Price-level evaluation.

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

    negative_price_predictions = (
        predicted_prices < 0
    ).sum()

    ridge_results.append({

        "alpha": alpha,

        "mae_return_percentage_points": (
            mae_return * 100
        ),

        "rmse_return_percentage_points": (
            rmse_return * 100
        ),

        "r2_return": r2_return,

        "mae_next_price_ksh": mae_price,

        "rmse_next_price_ksh": rmse_price,

        "negative_price_predictions": int(
            negative_price_predictions
        ),

    })

    ridge_models[alpha] = model

    ridge_predictions[alpha] = predicted_returns

    ridge_price_predictions[alpha] = predicted_prices

    print(
        f"Validation return MAE: "
        f"{mae_return * 100:.6f} percentage points"
    )

    print(
        f"Validation return R2: {r2_return:.6f}"
    )


ridge_summary = pd.DataFrame(
    ridge_results
)


# ============================================================
# 8. SELECT BEST RIDGE MODEL
# ============================================================

print("\n" + "=" * 75)
print("RIDGE REGRESSION MODEL COMPARISON")
print("=" * 75)

print(
    ridge_summary.round(6).to_string(index=False)
)

# Select alpha using validation return MAE.

best_ridge_row = ridge_summary.loc[
    ridge_summary[
        "mae_return_percentage_points"
    ].idxmin()
]

best_alpha = float(
    best_ridge_row["alpha"]
)

best_ridge_model = ridge_models[best_alpha]

best_ridge_predictions = (
    ridge_predictions[best_alpha]
)

best_ridge_price_predictions = (
    ridge_price_predictions[best_alpha]
)

print(
    f"\nSelected Ridge alpha: {best_alpha}"
)

print(
    "Selection criterion: lowest validation "
    "next-observation return MAE."
)


# ============================================================
# 9. LOGISTIC REGRESSION - STANDARD MODEL
# ============================================================

print("\n" + "=" * 75)
print("LOGISTIC REGRESSION: DIRECTION PREDICTION")
print("=" * 75)

print("\nTraining standard Logistic Regression...")

logistic_model = LogisticRegression(
    class_weight=None,
    max_iter=LOGISTIC_MAX_ITER,
    solver="newton-cholesky",
    tol=1e-4,
    random_state=42
)

logistic_model.fit(
    X_train,
    train_direction,
)
print("Standard Logistic Regression iterations:", logistic_model.n_iter_)
logistic_predictions = (
    logistic_model.predict(X_validation)
)

logistic_probabilities = (
    logistic_model.predict_proba(X_validation)
)


# ============================================================
# 10. LOGISTIC REGRESSION - BALANCED CLASS WEIGHTS
# ============================================================

print("\nTraining class-balanced Logistic Regression...")

balanced_logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=LOGISTIC_MAX_ITER,
    solver="newton-cholesky",
    tol=1e-4,
    random_state=42,
)

balanced_logistic_model.fit(
    X_train,
    train_direction,
)
print("Balanced Logistic Regression iterations:", balanced_logistic_model.n_iter_)
balanced_predictions = (
    balanced_logistic_model.predict(X_validation)
)

balanced_probabilities = (
    balanced_logistic_model.predict_proba(X_validation)
)


# ============================================================
# 11. EVALUATE CLASSIFICATION MODELS
# ============================================================

print("\n" + "=" * 75)
print("LOGISTIC REGRESSION CLASSIFICATION RESULTS")
print("=" * 75)


def evaluate_classifier(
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
            labels=CLASS_LABELS,
            average="weighted",
            zero_division=0,
        ),

    }


classification_results = [

    evaluate_classifier(
        "Logistic Regression",
        validation_direction,
        logistic_predictions,
    ),

    evaluate_classifier(
        "Balanced Logistic Regression",
        validation_direction,
        balanced_predictions,
    ),

]

classification_summary = pd.DataFrame(
    classification_results
)

print(
    classification_summary.round(6).to_string(index=False)
)


# ============================================================
# 12. SELECT CLASSIFICATION MODEL BY MACRO F1
# ============================================================

best_classifier_index = (
    classification_summary["macro_f1"].idxmax()
)

best_classifier_name = (
    classification_summary.loc[
        best_classifier_index,
        "model",
    ]
)

if best_classifier_name == "Logistic Regression":

    best_classifier = logistic_model

    best_classifier_predictions = logistic_predictions

    best_classifier_probabilities = logistic_probabilities

else:

    best_classifier = balanced_logistic_model

    best_classifier_predictions = balanced_predictions

    best_classifier_probabilities = balanced_probabilities


print(
    f"\nSelected classification model: "
    f"{best_classifier_name}"
)

print(
    "Selection criterion: highest validation macro F1."
)


# ============================================================
# 13. GENERATE DETAILED CLASSIFICATION REPORTS
# ============================================================

print("\nGenerating detailed classification reports...")

detail_rows = []

confusion_rows = []

classifier_options = [
    (
        "Logistic Regression",
        logistic_predictions,
    ),
    (
        "Balanced Logistic Regression",
        balanced_predictions,
    ),
]

for model_name, predictions in classifier_options:

    report = classification_report(
        validation_direction,
        predictions,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    for class_name, values in report.items():

        if isinstance(values, dict):

            detail_rows.append({

                "model": model_name,

                "class_or_metric": class_name,

                "precision": values.get("precision"),

                "recall": values.get("recall"),

                "f1_score": values.get("f1-score"),

                "support": values.get("support"),

            })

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


classification_details = pd.DataFrame(
    detail_rows
)

confusion_results = pd.DataFrame(
    confusion_rows
)


# ============================================================
# 14. CREATE REGRESSION PREDICTION AUDIT
# ============================================================

print("\nCreating regression validation predictions...")

regression_predictions = metadata_validation[
    [
        "date",
        "code",
        "name",
        "liquidity_class",
    ]
].copy()

regression_predictions["current_price"] = (
    current_prices
)

regression_predictions["actual_next_price"] = (
    actual_next_prices
)

regression_predictions["actual_next_return_pct"] = (
    validation_returns * 100
)

regression_predictions["predicted_next_return_pct"] = (
    best_ridge_predictions * 100
)

regression_predictions["predicted_next_price"] = (
    best_ridge_price_predictions
)

regression_predictions["predicted_price_is_negative"] = (
    best_ridge_price_predictions < 0
)


# ============================================================
# 15. CREATE CLASSIFICATION PREDICTION AUDIT
# ============================================================

print("Creating classification validation predictions...")

classification_predictions = metadata_validation[
    [
        "date",
        "code",
        "name",
        "liquidity_class",
    ]
].copy()

classification_predictions["actual_direction"] = (
    validation_direction.to_numpy()
)

classification_predictions["logistic_predicted_direction"] = (
    logistic_predictions
)

classification_predictions[
    "balanced_logistic_predicted_direction"
] = balanced_predictions

classification_predictions["selected_predicted_direction"] = (
    best_classifier_predictions
)

# Save class probabilities from the selected classifier.

for index, class_name in enumerate(
    best_classifier.classes_
):

    classification_predictions[
        f"probability_{class_name.lower()}"
    ] = best_classifier_probabilities[:, index]


# ============================================================
# 16. SAVE REPORTS
# ============================================================

print("\nSaving model evaluation reports...")

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ridge_summary.to_csv(
    REGRESSION_RESULTS,
    index=False,
)

classification_summary.to_csv(
    CLASSIFICATION_RESULTS,
    index=False,
)

classification_details.to_csv(
    CLASSIFICATION_DETAILS,
    index=False,
)

confusion_results.to_csv(
    CONFUSION_RESULTS,
    index=False,
)

regression_predictions.to_csv(
    REGRESSION_PREDICTIONS,
    index=False,
)

classification_predictions.to_csv(
    CLASSIFICATION_PREDICTIONS,
    index=False,
)


# ============================================================
# 17. SAVE TRAINED MODELS
# ============================================================

print("\nSaving trained models...")

joblib.dump(
    best_ridge_model,
    MODEL_DIR / "ridge_next_return.joblib",
)

joblib.dump(
    logistic_model,
    MODEL_DIR / "logistic_direction.joblib",
)

joblib.dump(
    balanced_logistic_model,
    MODEL_DIR / "balanced_logistic_direction.joblib",
)


# ============================================================
# 18. FINAL MODEL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("FINAL MODEL VALIDATION")
print("=" * 75)

print(
    f"Training observations: {len(X_train):,}"
)

print(
    f"Validation observations: {len(X_validation):,}"
)

print(
    f"Regression configurations evaluated: "
    f"{len(ridge_summary)}"
)

print(
    "Classification configurations evaluated: 2"
)

print(
    f"Selected Ridge alpha: {best_alpha}"
)

print(
    f"Selected classification model: "
    f"{best_classifier_name}"
)

print(
    "Regression prediction records: "
    f"{len(regression_predictions):,}"
)

print(
    "Classification prediction records: "
    f"{len(classification_predictions):,}"
)

print(
    "Negative predicted next prices: "
    f"{regression_predictions['predicted_price_is_negative'].sum():,}"
)


if len(regression_predictions) != len(X_validation):

    raise ValueError(
        "Regression prediction row count mismatch."
    )

if len(classification_predictions) != len(X_validation):

    raise ValueError(
        "Classification prediction row count mismatch."
    )

if classification_predictions[
    "selected_predicted_direction"
].isna().any():

    raise ValueError(
        "Missing classification predictions found."
    )


# ============================================================
# 19. FINAL NOTES
# ============================================================

print("\n" + "=" * 75)
print("INITIAL MACHINE-LEARNING MODELS COMPLETED")
print("=" * 75)

print("\nSaved reports:")

print(REGRESSION_RESULTS)

print(CLASSIFICATION_RESULTS)

print(CLASSIFICATION_DETAILS)

print(CONFUSION_RESULTS)

print(REGRESSION_PREDICTIONS)

print(CLASSIFICATION_PREDICTIONS)

print("\nSaved models:")

print(MODEL_DIR / "ridge_next_return.joblib")

print(MODEL_DIR / "logistic_direction.joblib")

print(MODEL_DIR / "balanced_logistic_direction.joblib")


print("\nIMPORTANT NOTES:")

print(
    "Ridge Regression predicts next-observation returns."
)

print(
    "Logistic Regression predicts Up, Down and Unchanged."
)

print(
    "Ridge regularization was compared using validation data."
)

print(
    "Classification configurations were compared using "
    "validation macro F1."
)

print(
    "The test dataset was not loaded or evaluated."
)

print(
    "Negative predicted prices, if any, were flagged "
    "rather than silently corrected."
)

print(
    "The saved models are initial candidates, not "
    "final selected production models."
)

print("=" * 75)
