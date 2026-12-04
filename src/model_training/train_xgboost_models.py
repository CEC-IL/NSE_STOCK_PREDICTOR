
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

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

from sklearn.utils.class_weight import compute_sample_weight


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "model_inputs"

TREE_DIR = INPUT_DIR / "preprocessed"

REPORT_DIR = PROJECT_ROOT / "reports" / "xgboost"

MODEL_DIR = PROJECT_ROOT / "models" / "xgboost"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

RANDOM_STATE = 42

N_ESTIMATORS = 500

MAX_DEPTH = 6

LEARNING_RATE = 0.05

SUBSAMPLE = 0.8

COLSAMPLE_BYTREE = 0.8

EARLY_STOPPING_ROUNDS = 40

CLASS_LABELS = ["Down", "Unchanged", "Up"]

# XGBoost requires integer class labels:
# Down = 0
# Unchanged = 1
# Up = 2

LABEL_TO_INT = {
    "Down": 0,
    "Unchanged": 1,
    "Up": 2,
}

INT_TO_LABEL = {
    value: key
    for key, value in LABEL_TO_INT.items()
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def calculate_rmse(actual, predicted):

    return np.sqrt(
        mean_squared_error(actual, predicted)
    )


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


def decode_predictions(encoded_predictions):

    return np.array([
        INT_TO_LABEL[int(value)]
        for value in encoded_predictions
    ])


def save_feature_importance(model, feature_names, filename):

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / filename,
        index=False
    )

    return importance


# ============================================================
# 4. LOAD DATA
# ============================================================

print("=" * 75)
print("XGBOOST MODEL TRAINING")
print("=" * 75)

print("\nXGBoost version:", xgb.__version__)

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
# 5. VALIDATE INPUT DATA
# ============================================================

print("\n" + "=" * 75)
print("DATA VALIDATION")
print("=" * 75)

if len(X_train) != len(y_train):

    raise ValueError(
        "Training predictors and targets have different lengths."
    )

if len(X_validation) != len(y_validation):

    raise ValueError(
        "Validation predictors and targets have different lengths."
    )

if len(X_validation) != len(metadata_validation):

    raise ValueError(
        "Validation predictors and metadata have different lengths."
    )

if len(X_validation) != len(X_validation_original):

    raise ValueError(
        "Original validation predictors have different lengths."
    )

if list(X_train.columns) != list(X_validation.columns):

    raise ValueError(
        "Training and validation feature columns do not match."
    )

if X_train.columns.duplicated().any():

    raise ValueError(
        "Duplicate feature columns detected."
    )

if not np.isfinite(X_train.to_numpy(dtype=float)).all():

    raise ValueError(
        "Training predictors contain missing or infinite values."
    )

if not np.isfinite(X_validation.to_numpy(dtype=float)).all():

    raise ValueError(
        "Validation predictors contain missing or infinite values."
    )

required_columns = [
    "target_next_return",
    "target_direction_label",
]

for column in required_columns:

    if column not in y_train.columns:

        raise ValueError(
            f"Missing training target: {column}"
        )

    if column not in y_validation.columns:

        raise ValueError(
            f"Missing validation target: {column}"
        )

if y_train[required_columns].isna().any().any():

    raise ValueError(
        "Training targets contain missing values."
    )

if y_validation[required_columns].isna().any().any():

    raise ValueError(
        "Validation targets contain missing values."
    )

if "day_price" not in X_validation_original.columns:

    raise ValueError(
        "day_price missing from original validation predictors."
    )

if X_validation_original["day_price"].isna().any():

    raise ValueError(
        "Validation current prices contain missing values."
    )

print("All input validation checks passed.")


# ============================================================
# 6. PREPARE TARGETS
# ============================================================

X_train = X_train.astype(float)

X_validation = X_validation.astype(float)

train_return = (
    y_train["target_next_return"].astype(float)
)

validation_return = (
    y_validation["target_next_return"].astype(float)
)

train_direction = (
    y_train["target_direction_label"].astype(str)
)

validation_direction = (
    y_validation["target_direction_label"].astype(str)
)

unknown_train_labels = (
    set(train_direction.unique())
    - set(LABEL_TO_INT.keys())
)

unknown_validation_labels = (
    set(validation_direction.unique())
    - set(LABEL_TO_INT.keys())
)

if unknown_train_labels or unknown_validation_labels:

    raise ValueError(
        "Unexpected direction labels detected."
    )

train_direction_encoded = (
    train_direction.map(LABEL_TO_INT).astype(int)
)

validation_direction_encoded = (
    validation_direction.map(LABEL_TO_INT).astype(int)
)

current_validation_price = (
    X_validation_original["day_price"].astype(float)
)


# ============================================================
# 7. DATASET SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("XGBOOST DATASET SUMMARY")
print("=" * 75)

print("Training observations:", len(X_train))

print("Validation observations:", len(X_validation))

print("Predictor features:", X_train.shape[1])

print("\nTraining direction distribution:")

print(train_direction.value_counts())

print("\nValidation direction distribution:")

print(validation_direction.value_counts())


# ============================================================
# 8. XGBOOST REGRESSION
# ============================================================

print("\n" + "=" * 75)
print("XGBOOST REGRESSION")
print("=" * 75)

regressor = xgb.XGBRegressor(

    objective="reg:squarederror",

    n_estimators=N_ESTIMATORS,

    max_depth=MAX_DEPTH,

    learning_rate=LEARNING_RATE,

    subsample=SUBSAMPLE,

    colsample_bytree=COLSAMPLE_BYTREE,

    min_child_weight=10,

    reg_alpha=0.1,

    reg_lambda=5.0,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    tree_method="hist",

    eval_metric="mae",

    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
)

print("\nTraining XGBoost Regressor...")

regressor.fit(

    X_train,

    train_return,

    eval_set=[
        (X_validation, validation_return)
    ],

    verbose=False
)

print("Regression training completed.")

print(
    "Best iteration:",
    regressor.best_iteration
)

print(
    "Best validation MAE:",
    regressor.best_score
)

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
        "model": "XGBoost Regressor",

        "best_iteration": regressor.best_iteration,

        "n_estimators": N_ESTIMATORS,

        "max_depth": MAX_DEPTH,

        "learning_rate": LEARNING_RATE,

        **regression_metrics
    }

])

regression_results.to_csv(

    REPORT_DIR / "xgboost_regression_validation.csv",

    index=False
)


# ============================================================
# 9. XGBOOST CLASSIFICATION
# ============================================================

print("\n" + "=" * 75)
print("XGBOOST CLASSIFICATION")
print("=" * 75)

class_counts = (
    train_direction_encoded.value_counts()
    .sort_index()
)

total_training_rows = len(train_direction_encoded)

number_of_classes = len(LABEL_TO_INT)

class_weights = {

    class_id:
        total_training_rows
        / (number_of_classes * class_counts[class_id])

    for class_id in range(number_of_classes)

}

sample_weights = (
    train_direction_encoded
    .map(class_weights)
    .to_numpy(dtype=float)
)

print("\nCalculated class weights:")

for class_id, weight in class_weights.items():

    print(
        f"{INT_TO_LABEL[class_id]}: {weight:.6f}"
    )


classification_models = {

    "XGBoost": xgb.XGBClassifier(

        objective="multi:softprob",

        num_class=3,

        n_estimators=N_ESTIMATORS,

        max_depth=MAX_DEPTH,

        learning_rate=LEARNING_RATE,

        subsample=SUBSAMPLE,

        colsample_bytree=COLSAMPLE_BYTREE,

        min_child_weight=10,

        reg_alpha=0.1,

        reg_lambda=5.0,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        tree_method="hist",

        eval_metric="mlogloss",

        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    ),

    "Balanced XGBoost": xgb.XGBClassifier(

        objective="multi:softprob",

        num_class=3,

        n_estimators=N_ESTIMATORS,

        max_depth=MAX_DEPTH,

        learning_rate=LEARNING_RATE,

        subsample=SUBSAMPLE,

        colsample_bytree=COLSAMPLE_BYTREE,

        min_child_weight=10,

        reg_alpha=0.1,

        reg_lambda=5.0,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        tree_method="hist",

        eval_metric="mlogloss",

        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
    )
}


classification_results = []

classification_predictions = {}

classification_reports = []

confusion_matrices = {}

trained_classifiers = {}


for model_name, model in classification_models.items():

    print("\nTraining", model_name, "...")

    if model_name == "Balanced XGBoost":

        model.fit(

            X_train,

            train_direction_encoded,

            sample_weight=sample_weights,

            eval_set=[
                (
                    X_validation,
                    validation_direction_encoded
                )
            ],

            verbose=False
        )

    else:

        model.fit(

            X_train,

            train_direction_encoded,

            eval_set=[
                (
                    X_validation,
                    validation_direction_encoded
                )
            ],

            verbose=False
        )

    print(model_name, "training completed.")

    print(
        "Best iteration:",
        model.best_iteration
    )

    print(
        "Best validation log loss:",
        model.best_score
    )

    encoded_predictions = model.predict(
        X_validation
    )

    predictions = decode_predictions(
        encoded_predictions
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
# 10. CLASSIFICATION COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("XGBOOST CLASSIFICATION COMPARISON")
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
# 11. SAVE CLASSIFICATION REPORTS
# ============================================================

classification_results_df.to_csv(

    REPORT_DIR / "xgboost_classification_validation.csv",

    index=False
)

pd.DataFrame(classification_reports).to_csv(

    REPORT_DIR / "xgboost_classification_details.csv",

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

    REPORT_DIR / "xgboost_confusion_matrices.csv",

    index=False
)


# ============================================================
# 12. SAVE VALIDATION PREDICTIONS
# ============================================================

regression_prediction_output = (
    metadata_validation.copy()
)

regression_prediction_output[
    "actual_next_return"
] = validation_return.to_numpy()

regression_prediction_output[
    "predicted_next_return"
] = regression_predictions

regression_prediction_output[
    "actual_next_price"
] = (
    current_validation_price.to_numpy()
    * (1 + validation_return.to_numpy())
)

regression_prediction_output[
    "predicted_next_price"
] = (
    current_validation_price.to_numpy()
    * (1 + regression_predictions)
)

regression_prediction_output.to_csv(

    REPORT_DIR / "xgboost_regression_predictions.csv",

    index=False
)


classification_prediction_output = (
    metadata_validation.copy()
)

classification_prediction_output[
    "actual_direction"
] = validation_direction.to_numpy()

classification_prediction_output[
    "predicted_direction"
] = best_predictions

classification_prediction_output[
    "selected_model"
] = best_classifier_name

classification_prediction_output.to_csv(

    REPORT_DIR / "xgboost_classification_predictions.csv",

    index=False
)


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 75)
print("XGBOOST FEATURE IMPORTANCE")
print("=" * 75)

regression_importance = save_feature_importance(

    regressor,

    X_train.columns,

    "xgboost_regression_feature_importance.csv"
)

classification_importance = save_feature_importance(

    best_classifier,

    X_train.columns,

    "xgboost_classification_feature_importance.csv"
)

print("\nTop 15 regression features:")

print(
    regression_importance.head(15).to_string(index=False)
)

print("\nTop 15 classification features:")

print(
    classification_importance.head(15).to_string(index=False)
)


# ============================================================
# 14. SAVE MODELS
# ============================================================

print("\n" + "=" * 75)
print("SAVING XGBOOST MODELS")
print("=" * 75)

joblib.dump(

    regressor,

    MODEL_DIR / "xgboost_next_return.joblib"
)

joblib.dump(

    trained_classifiers["XGBoost"],

    MODEL_DIR / "xgboost_direction.joblib"
)

joblib.dump(

    trained_classifiers["Balanced XGBoost"],

    MODEL_DIR / "balanced_xgboost_direction.joblib"
)

print("All XGBoost models saved successfully.")


# ============================================================
# 15. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 75)
print("XGBOOST TRAINING COMPLETED")
print("=" * 75)

print("Training observations:", len(X_train))

print("Validation observations:", len(X_validation))

print("Predictor features:", X_train.shape[1])

print("Regression models trained: 1")

print("Classification models trained:", len(classification_models))

print("Selected classifier:", best_classifier_name)

print(
    "Regression best iteration:",
    regressor.best_iteration
)

print(
    "Negative predicted next prices:",
    regression_metrics["negative_price_predictions"]
)

print("\nReports saved in:")

print(REPORT_DIR)

print("\nModels saved in:")

print(MODEL_DIR)

print("\nIMPORTANT NOTES:")

print("XGBoost uses unscaled tree-preprocessed predictors.")

print("Regression predicts next-observation returns.")

print("Classification predicts Up, Down and Unchanged.")

print("Early stopping uses the validation dataset.")

print("The test dataset was not loaded or evaluated.")

print("=" * 75)
