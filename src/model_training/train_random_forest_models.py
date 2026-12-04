
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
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

TREE_DIR = INPUT_DIR / "preprocessed"

REPORT_DIR = PROJECT_ROOT / "reports" / "random_forest"

MODEL_DIR = PROJECT_ROOT / "models" / "random_forest"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

RANDOM_STATE = 42

N_ESTIMATORS = 100

MAX_DEPTH = 15

MIN_SAMPLES_LEAF = 10

CLASS_LABELS = ["Down", "Unchanged", "Up"]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def calculate_rmse(actual, predicted):
    return np.sqrt(mean_squared_error(actual, predicted))


def evaluate_regression(actual, predicted, current_price):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    current_price = np.asarray(current_price, dtype=float)

    actual_next_price = current_price * (1 + actual)
    predicted_next_price = current_price * (1 + predicted)

    return {
        "mae_return_percentage_points":
            mean_absolute_error(actual, predicted) * 100,

        "rmse_return_percentage_points":
            calculate_rmse(actual, predicted) * 100,

        "r2_return":
            r2_score(actual, predicted),

        "mae_next_price_ksh":
            mean_absolute_error(
                actual_next_price,
                predicted_next_price
            ),

        "rmse_next_price_ksh":
            calculate_rmse(
                actual_next_price,
                predicted_next_price
            ),

        "negative_price_predictions":
            int((predicted_next_price < 0).sum()),
    }


def evaluate_classification(actual, predicted, model_name):

    return {
        "model": model_name,

        "accuracy":
            accuracy_score(actual, predicted),

        "balanced_accuracy":
            balanced_accuracy_score(actual, predicted),

        "macro_precision":
            precision_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            ),

        "macro_f1":
            f1_score(
                actual,
                predicted,
                average="macro",
                zero_division=0
            ),

        "weighted_f1":
            f1_score(
                actual,
                predicted,
                average="weighted",
                zero_division=0
            ),
    }


# ============================================================
# 4. LOAD DATA
# ============================================================

print("=" * 75)
print("RANDOM FOREST MODEL TRAINING")
print("=" * 75)

print("\nLoading tree-preprocessed predictors...")

X_train = pd.read_csv(
    TREE_DIR / "X_train_tree.csv"
)

X_validation = pd.read_csv(
    TREE_DIR / "X_validation_tree.csv"
)

print("Loading original validation predictors...")

X_validation_original = pd.read_csv(
    INPUT_DIR / "X_validation.csv"
)

print("Loading targets...")

y_train = pd.read_csv(
    INPUT_DIR / "y_train.csv"
)

y_validation = pd.read_csv(
    INPUT_DIR / "y_validation.csv"
)

print("Loading validation metadata...")

metadata_validation = pd.read_csv(
    INPUT_DIR / "metadata_validation.csv"
)


# ============================================================
# 5. VALIDATE DATA
# ============================================================

print("\n" + "=" * 75)
print("DATA VALIDATION")
print("=" * 75)

if len(X_train) != len(y_train):
    raise ValueError("Training predictors and targets have different lengths.")

if len(X_validation) != len(y_validation):
    raise ValueError("Validation predictors and targets have different lengths.")

if len(X_validation) != len(metadata_validation):
    raise ValueError("Validation predictors and metadata have different lengths.")

if len(X_validation) != len(X_validation_original):
    raise ValueError("Original validation predictors have different lengths.")

if list(X_train.columns) != list(X_validation.columns):
    raise ValueError("Training and validation feature columns do not match.")

if not X_train.columns.equals(X_validation.columns):
    raise ValueError("Feature order differs between training and validation.")

if not np.isfinite(X_train.to_numpy(dtype=float)).all():
    raise ValueError("Training predictors contain missing or infinite values.")

if not np.isfinite(X_validation.to_numpy(dtype=float)).all():
    raise ValueError("Validation predictors contain missing or infinite values.")

if X_train.columns.duplicated().any():
    raise ValueError("Duplicate feature columns detected.")

required_target_columns = [
    "target_next_return",
    "target_direction_label",
]

for column in required_target_columns:
    if column not in y_train.columns:
        raise ValueError(f"Missing training target: {column}")

    if column not in y_validation.columns:
        raise ValueError(f"Missing validation target: {column}")

if "day_price" not in X_validation_original.columns:
    raise ValueError("day_price is missing from original validation predictors.")

if y_train[required_target_columns].isna().any().any():
    raise ValueError("Training targets contain missing values.")

if y_validation[required_target_columns].isna().any().any():
    raise ValueError("Validation targets contain missing values.")

if X_validation_original["day_price"].isna().any():
    raise ValueError("Validation current prices contain missing values.")

if not np.isfinite(
    X_validation_original["day_price"].to_numpy(dtype=float)
).all():
    raise ValueError("Validation current prices contain infinite values.")

print("All input validation checks passed.")


# ============================================================
# 6. PREPARE TARGETS
# ============================================================

X_train = X_train.astype(float)
X_validation = X_validation.astype(float)

train_return = y_train["target_next_return"].astype(float)
validation_return = y_validation["target_next_return"].astype(float)

train_direction = (
    y_train["target_direction_label"].astype(str)
)

validation_direction = (
    y_validation["target_direction_label"].astype(str)
)

current_validation_price = (
    X_validation_original["day_price"].astype(float)
)

print("\n" + "=" * 75)
print("RANDOM FOREST DATASET SUMMARY")
print("=" * 75)

print("Training observations:", len(X_train))
print("Validation observations:", len(X_validation))
print("Predictor features:", X_train.shape[1])

print("\nTraining direction distribution:")
print(train_direction.value_counts())

print("\nValidation direction distribution:")
print(validation_direction.value_counts())


# ============================================================
# 7. RANDOM FOREST REGRESSION
# ============================================================

print("\n" + "=" * 75)
print("RANDOM FOREST REGRESSION")
print("=" * 75)

regressor = RandomForestRegressor(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    max_features=0.8,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

print("\nTraining Random Forest Regressor...")

regressor.fit(
    X_train,
    train_return
)

print("Regression training completed.")

regression_predictions = regressor.predict(
    X_validation
)

regression_metrics = evaluate_regression(
    validation_return,
    regression_predictions,
    current_validation_price
)

print("\nREGRESSION VALIDATION RESULTS")

for metric, value in regression_metrics.items():
    print(f"{metric}: {value:.6f}")

regression_results = pd.DataFrame([
    {
        "model": "Random Forest Regressor",
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        **regression_metrics
    }
])

regression_results.to_csv(
    REPORT_DIR / "random_forest_regression_validation.csv",
    index=False
)


# ============================================================
# 8. RANDOM FOREST CLASSIFICATION
# ============================================================

print("\n" + "=" * 75)
print("RANDOM FOREST CLASSIFICATION")
print("=" * 75)

classification_models = {

    "Random Forest": RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features="sqrt",
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Balanced Random Forest": RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


classification_results = []
classification_predictions = {}
classification_reports = []
confusion_matrices = {}

trained_classifiers = {}


for model_name, model in classification_models.items():

    print("\nTraining", model_name, "...")

    model.fit(
        X_train,
        train_direction
    )

    print(model_name, "training completed.")

    predictions = model.predict(
        X_validation
    )

    trained_classifiers[model_name] = model

    classification_predictions[model_name] = predictions

    metrics = evaluate_classification(
        validation_direction,
        predictions,
        model_name
    )

    classification_results.append(metrics)

    print("\nValidation results:")

    for metric, value in metrics.items():

        if metric != "model":
            print(f"{metric}: {value:.6f}")

    detailed_report = classification_report(
        validation_direction,
        predictions,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0
    )

    for class_name, class_metrics in detailed_report.items():

        if isinstance(class_metrics, dict):

            classification_reports.append({
                "model": model_name,
                "class": class_name,
                **class_metrics
            })

    matrix = confusion_matrix(
        validation_direction,
        predictions,
        labels=CLASS_LABELS
    )

    confusion_matrices[model_name] = matrix


# ============================================================
# 9. CLASSIFICATION MODEL COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("RANDOM FOREST CLASSIFICATION COMPARISON")
print("=" * 75)

classification_results_df = pd.DataFrame(
    classification_results
)

print(
    classification_results_df.to_string(index=False)
)

best_classifier_name = (
    classification_results_df
    .sort_values(
        by=["macro_f1", "balanced_accuracy"],
        ascending=False
    )
    .iloc[0]["model"]
)

best_classifier = trained_classifiers[
    best_classifier_name
]

best_predictions = classification_predictions[
    best_classifier_name
]

print("\nSelected classifier:", best_classifier_name)
print("Selection criterion: highest validation macro F1.")


# ============================================================
# 10. SAVE CLASSIFICATION REPORTS
# ============================================================

classification_results_df.to_csv(
    REPORT_DIR / "random_forest_classification_validation.csv",
    index=False
)

pd.DataFrame(classification_reports).to_csv(
    REPORT_DIR / "random_forest_classification_details.csv",
    index=False
)

confusion_rows = []

for model_name, matrix in confusion_matrices.items():

    for actual_index, actual_class in enumerate(CLASS_LABELS):

        for predicted_index, predicted_class in enumerate(CLASS_LABELS):

            confusion_rows.append({
                "model": model_name,
                "actual_class": actual_class,
                "predicted_class": predicted_class,
                "count": int(
                    matrix[actual_index, predicted_index]
                )
            })

pd.DataFrame(confusion_rows).to_csv(
    REPORT_DIR / "random_forest_confusion_matrices.csv",
    index=False
)


# ============================================================
# 11. SAVE VALIDATION PREDICTIONS
# ============================================================

regression_prediction_output = metadata_validation.copy()

regression_prediction_output["actual_next_return"] = (
    validation_return.to_numpy()
)

regression_prediction_output["predicted_next_return"] = (
    regression_predictions
)

regression_prediction_output["actual_next_price"] = (
    current_validation_price.to_numpy()
    * (1 + validation_return.to_numpy())
)

regression_prediction_output["predicted_next_price"] = (
    current_validation_price.to_numpy()
    * (1 + regression_predictions)
)

regression_prediction_output.to_csv(
    REPORT_DIR / "random_forest_regression_predictions.csv",
    index=False
)


classification_prediction_output = metadata_validation.copy()

classification_prediction_output["actual_direction"] = (
    validation_direction.to_numpy()
)

classification_prediction_output["predicted_direction"] = (
    best_predictions
)

classification_prediction_output["selected_model"] = (
    best_classifier_name
)

classification_prediction_output.to_csv(
    REPORT_DIR / "random_forest_classification_predictions.csv",
    index=False
)


# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 75)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 75)

regression_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": regressor.feature_importances_,
    "model": "Random Forest Regressor"
})

classification_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": best_classifier.feature_importances_,
    "model": best_classifier_name
})

feature_importance = pd.concat(
    [
        regression_importance,
        classification_importance
    ],
    ignore_index=True
)

feature_importance = feature_importance.sort_values(
    by=["model", "importance"],
    ascending=[True, False]
)

feature_importance.to_csv(
    REPORT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\nTop 15 regression features:")

print(
    regression_importance
    .sort_values("importance", ascending=False)
    .head(15)
    .to_string(index=False)
)

print("\nTop 15 classification features:")

print(
    classification_importance
    .sort_values("importance", ascending=False)
    .head(15)
    .to_string(index=False)
)


# ============================================================
# 13. SAVE MODELS
# ============================================================

print("\n" + "=" * 75)
print("SAVING RANDOM FOREST MODELS")
print("=" * 75)

joblib.dump(
    regressor,
    MODEL_DIR / "random_forest_next_return.joblib"
)

joblib.dump(
    trained_classifiers["Random Forest"],
    MODEL_DIR / "random_forest_direction.joblib"
)

joblib.dump(
    trained_classifiers["Balanced Random Forest"],
    MODEL_DIR / "balanced_random_forest_direction.joblib"
)

print("All Random Forest models saved successfully.")


# ============================================================
# 14. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("RANDOM FOREST TRAINING COMPLETED")
print("=" * 75)

print("Training observations:", len(X_train))
print("Validation observations:", len(X_validation))

print("Regression models trained: 1")
print("Classification models trained:", len(classification_models))

print("Selected classifier:", best_classifier_name)

print(
    "Negative predicted next prices:",
    regression_metrics["negative_price_predictions"]
)

print("\nReports saved in:")
print(REPORT_DIR)

print("\nModels saved in:")
print(MODEL_DIR)

print("\nIMPORTANT NOTES:")
print("Random Forest uses unscaled tree-preprocessed predictors.")
print("Regression predicts next-observation returns.")
print("Classification predicts Up, Down and Unchanged.")
print("Feature importance is based on impurity reduction.")
print("Validation data was used for model comparison.")
print("The test dataset was not loaded or evaluated.")

print("=" * 75)
