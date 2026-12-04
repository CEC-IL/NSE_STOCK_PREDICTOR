
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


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

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "arima"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

ARIMA_ORDER = (1, 1, 1)

ARIMA_TREND = "t"

MIN_TRAIN_OBSERVATIONS = 100

MAX_ITERATIONS = 200

# Log prices must be positive and finite.
# We do not alter or delete source records.


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def calculate_rmse(actual, predicted):

    return np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )


def calculate_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    return {
        "mae_return_percentage_points":
            mean_absolute_error(
                actual,
                predicted
            ) * 100,

        "rmse_return_percentage_points":
            calculate_rmse(
                actual,
                predicted
            ) * 100,

        "r2_return":
            r2_score(
                actual,
                predicted
            ),
    }


# ============================================================
# 4. LOAD TRAINING AND VALIDATION DATA
# ============================================================

print("=" * 75)
print("ARIMA TIME-SERIES MODEL TRAINING")
print("=" * 75)

print("\nLoading training observations...")

train = pd.read_csv(
    SPLIT_DIR / "train.csv",
    parse_dates=["date"]
)

print("Loading validation observations...")

validation = pd.read_csv(
    SPLIT_DIR / "validation.csv",
    parse_dates=["date"]
)


# ============================================================
# 5. VALIDATE INPUT DATA
# ============================================================

print("\n" + "=" * 75)
print("DATA VALIDATION")
print("=" * 75)

required_columns = [
    "date",
    "code",
    "day_price",
    "target_next_return",
]

for column in required_columns:

    if column not in train.columns:

        raise ValueError(
            f"Training data missing column: {column}"
        )

    if column not in validation.columns:

        raise ValueError(
            f"Validation data missing column: {column}"
        )

if train["date"].isna().any():

    raise ValueError(
        "Training data contains invalid dates."
    )

if validation["date"].isna().any():

    raise ValueError(
        "Validation data contains invalid dates."
    )

if train.duplicated(
    subset=["code", "date"]
).any():

    raise ValueError(
        "Duplicate stock/date observations in training data."
    )

if validation.duplicated(
    subset=["code", "date"]
).any():

    raise ValueError(
        "Duplicate stock/date observations in validation data."
    )

if train["code"].isna().any():

    raise ValueError(
        "Training data contains missing stock codes."
    )

if validation["code"].isna().any():

    raise ValueError(
        "Validation data contains missing stock codes."
    )

if not train["date"].max() < validation["date"].min():

    raise ValueError(
        "Training and validation periods overlap."
    )

print("All structural validation checks passed.")

print(
    "\nTraining date range:",
    train["date"].min().date(),
    "to",
    train["date"].max().date()
)

print(
    "Validation date range:",
    validation["date"].min().date(),
    "to",
    validation["date"].max().date()
)


# ============================================================
# 6. PREPARE PRICE DATA
# ============================================================

print("\nPreparing stock price histories...")

train["day_price"] = pd.to_numeric(
    train["day_price"],
    errors="coerce"
)

validation["day_price"] = pd.to_numeric(
    validation["day_price"],
    errors="coerce"
)

train["target_next_return"] = pd.to_numeric(
    train["target_next_return"],
    errors="coerce"
)

validation["target_next_return"] = pd.to_numeric(
    validation["target_next_return"],
    errors="coerce"
)

train = train.sort_values(
    ["code", "date"]
).reset_index(drop=True)

validation = validation.sort_values(
    ["code", "date"]
).reset_index(drop=True)

print(
    "Training stock codes:",
    train["code"].nunique()
)

print(
    "Validation stock codes:",
    validation["code"].nunique()
)


# ============================================================
# 7. INITIALIZE RESULTS
# ============================================================

prediction_records = []

stock_results = []

failed_stocks = []

skipped_stocks = []

successful_stocks = 0

total_validation_predictions = 0


# ============================================================
# 8. IDENTIFY STOCKS TO MODEL
# ============================================================

print("\n" + "=" * 75)
print("IDENTIFYING ELIGIBLE STOCKS")
print("=" * 75)

validation_codes = sorted(
    validation["code"].dropna().unique()
)

eligible_codes = []

for code in validation_codes:

    stock_train = train[
        train["code"] == code
    ].copy()

    stock_train = stock_train[
        stock_train["day_price"].notna()
        & (stock_train["day_price"] > 0)
    ]

    stock_validation = validation[
        validation["code"] == code
    ].copy()

    stock_validation = stock_validation[
        stock_validation["day_price"].notna()
        & (stock_validation["day_price"] > 0)
        & stock_validation["target_next_return"].notna()
        & np.isfinite(
            stock_validation["target_next_return"]
        )
    ]

    if len(stock_train) < MIN_TRAIN_OBSERVATIONS:

        skipped_stocks.append({

            "code": code,

            "reason": "Insufficient training observations",

            "training_observations": len(stock_train),

            "validation_observations": len(stock_validation)
        })

        continue

    if len(stock_validation) == 0:

        skipped_stocks.append({

            "code": code,

            "reason": "No eligible validation observations",

            "training_observations": len(stock_train),

            "validation_observations": 0
        })

        continue

    eligible_codes.append(code)


print(
    "\nValidation stocks:",
    len(validation_codes)
)

print(
    "Eligible ARIMA stocks:",
    len(eligible_codes)
)

print(
    "Skipped stocks:",
    len(skipped_stocks)
)


# ============================================================
# 9. WALK-FORWARD ARIMA TRAINING
# ============================================================

print("\n" + "=" * 75)
print("WALK-FORWARD ARIMA MODEL TRAINING")
print("=" * 75)

for stock_number, code in enumerate(
    eligible_codes,
    start=1
):

    print(
        f"\n[{stock_number}/{len(eligible_codes)}] "
        f"Processing {code}..."
    )

    stock_train = train[
        train["code"] == code
    ].copy()

    stock_validation = validation[
        validation["code"] == code
    ].copy()

    # Keep valid, positive historical prices.
    stock_train = stock_train[
        stock_train["day_price"].notna()
        & (stock_train["day_price"] > 0)
    ].copy()

    stock_validation = stock_validation[
        stock_validation["day_price"].notna()
        & (stock_validation["day_price"] > 0)
        & stock_validation["target_next_return"].notna()
        & np.isfinite(
            stock_validation["target_next_return"]
        )
    ].copy()

    stock_train = stock_train.sort_values(
        "date"
    ).reset_index(drop=True)

    stock_validation = stock_validation.sort_values(
        "date"
    ).reset_index(drop=True)

    training_prices = stock_train[
        "day_price"
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(training_prices).all()
        or (training_prices <= 0).any()
    ):

        failed_stocks.append({

            "code": code,

            "reason": "Invalid training price values"
        })

        print("Skipped: invalid training prices.")

        continue

    log_training_prices = np.log(
        training_prices
    )

    try:

        # ----------------------------------------------------
        # Fit initial ARIMA using training prices only.
        # ----------------------------------------------------

        with warnings.catch_warnings(record=True) as caught:

            warnings.simplefilter("always")

            model = ARIMA(
                log_training_prices,
                order=ARIMA_ORDER,
                trend=ARIMA_TREND,
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fitted_model = model.fit(
                method_kwargs={
                    "maxiter": MAX_ITERATIONS
                }
            )

        warning_messages = [
            str(item.message)
            for item in caught
        ]

        convergence_status = fitted_model.mle_retvals.get(
            "converged",
            None
        )

        if convergence_status is False:

            print(
                "Warning: ARIMA optimization did not converge."
            )

        # ----------------------------------------------------
        # Walk-forward validation.
        # ----------------------------------------------------

        stock_predictions = []

        for _, row in stock_validation.iterrows():

            current_price = float(
                row["day_price"]
            )

            actual_return = float(
                row["target_next_return"]
            )

            if current_price <= 0:

                continue

            if not np.isfinite(actual_return):

                continue

            # The current validation price is known at
            # forecast time. Append it before forecasting
            # the next recorded observation.

            current_log_price = np.log(
                current_price
            )

            fitted_model = fitted_model.append(
                [current_log_price],
                refit=False
            )

            # Forecast next recorded log price.

            forecast_log_price = float(
                np.asarray(
                    fitted_model.forecast(steps=1)
                ).reshape(-1)[0]
            )

            # Convert forecast back to price.

            with np.errstate(
                over="ignore",
                invalid="ignore"
            ):

                predicted_next_price = float(
                    np.exp(forecast_log_price)
                )

            if (
                not np.isfinite(predicted_next_price)
                or predicted_next_price <= 0
            ):

                continue

            predicted_return = (
                predicted_next_price / current_price
            ) - 1

            if not np.isfinite(predicted_return):

                continue

            stock_predictions.append({

                "date": row["date"],

                "code": code,

                "current_price": current_price,

                "actual_next_return": actual_return,

                "predicted_next_return": predicted_return,

                "actual_next_price":
                    current_price * (1 + actual_return),

                "predicted_next_price":
                    predicted_next_price,

                "arima_converged": convergence_status
            })

        if len(stock_predictions) == 0:

            failed_stocks.append({

                "code": code,

                "reason": "No valid ARIMA forecasts generated"
            })

            print("Failed: no valid forecasts.")

            continue

        # ----------------------------------------------------
        # Save individual stock results.
        # ----------------------------------------------------

        stock_prediction_df = pd.DataFrame(
            stock_predictions
        )

        prediction_records.extend(
            stock_predictions
        )

        stock_metrics = calculate_metrics(

            stock_prediction_df[
                "actual_next_return"
            ],

            stock_prediction_df[
                "predicted_next_return"
            ]
        )

        stock_results.append({

            "code": code,

            "training_observations": len(stock_train),

            "validation_predictions": len(stock_prediction_df),

            "arima_converged": convergence_status,

            "warning_count": len(warning_messages),

            **stock_metrics
        })

        successful_stocks += 1

        total_validation_predictions += len(
            stock_prediction_df
        )

        print(
            "Training observations:",
            len(stock_train)
        )

        print(
            "Validation forecasts:",
            len(stock_prediction_df)
        )

        print(
            "ARIMA converged:",
            convergence_status
        )

        print(
            "Return MAE:",
            round(
                stock_metrics[
                    "mae_return_percentage_points"
                ],
                6
            )
        )

    except Exception as error:

        failed_stocks.append({

            "code": code,

            "reason": str(error)
        })

        print(
            "ARIMA failed:",
            str(error)
        )


# ============================================================
# 10. COMBINE VALIDATION PREDICTIONS
# ============================================================

print("\n" + "=" * 75)
print("COMBINING ARIMA VALIDATION PREDICTIONS")
print("=" * 75)

if len(prediction_records) == 0:

    raise RuntimeError(
        "No ARIMA predictions were generated. "
        "Review the failed-stock report."
    )

predictions_df = pd.DataFrame(
    prediction_records
)

predictions_df = predictions_df.sort_values(
    ["date", "code"]
).reset_index(drop=True)

print(
    "Total ARIMA predictions:",
    len(predictions_df)
)

print(
    "Stocks successfully modelled:",
    successful_stocks
)


# ============================================================
# 11. OVERALL REGRESSION EVALUATION
# ============================================================

print("\n" + "=" * 75)
print("ARIMA VALIDATION PERFORMANCE")
print("=" * 75)

actual_returns = predictions_df[
    "actual_next_return"
].to_numpy(dtype=float)

predicted_returns = predictions_df[
    "predicted_next_return"
].to_numpy(dtype=float)

baseline_returns = np.zeros(
    len(predictions_df),
    dtype=float
)

arima_metrics = calculate_metrics(
    actual_returns,
    predicted_returns
)

baseline_metrics = calculate_metrics(
    actual_returns,
    baseline_returns
)

comparison = pd.DataFrame([

    {
        "model": "Zero Return Baseline",

        **baseline_metrics
    },

    {
        "model": "ARIMA(1,1,1)",

        **arima_metrics
    }

])

print(
    comparison.to_string(index=False)
)

comparison.to_csv(
    REPORT_DIR / "arima_validation_comparison.csv",
    index=False
)


# ============================================================
# 12. NEXT-PRICE EVALUATION
# ============================================================

actual_prices = predictions_df[
    "actual_next_price"
].to_numpy(dtype=float)

predicted_prices = predictions_df[
    "predicted_next_price"
].to_numpy(dtype=float)

current_prices = predictions_df[
    "current_price"
].to_numpy(dtype=float)

baseline_prices = current_prices.copy()

price_metrics = {

    "model": "ARIMA(1,1,1)",

    "mae_next_price_ksh":
        mean_absolute_error(
            actual_prices,
            predicted_prices
        ),

    "rmse_next_price_ksh":
        calculate_rmse(
            actual_prices,
            predicted_prices
        ),

    "negative_price_predictions":
        int((predicted_prices < 0).sum())
}

baseline_price_metrics = {

    "model": "Zero Return Baseline",

    "mae_next_price_ksh":
        mean_absolute_error(
            actual_prices,
            baseline_prices
        ),

    "rmse_next_price_ksh":
        calculate_rmse(
            actual_prices,
            baseline_prices
        ),

    "negative_price_predictions": 0
}

price_comparison = pd.DataFrame([

    baseline_price_metrics,

    price_metrics

])

print("\nNEXT-PRICE VALIDATION COMPARISON")

print(
    price_comparison.to_string(index=False)
)

price_comparison.to_csv(
    REPORT_DIR / "arima_next_price_validation.csv",
    index=False
)


# ============================================================
# 13. SAVE PER-STOCK RESULTS
# ============================================================

stock_results_df = pd.DataFrame(
    stock_results
)

stock_results_df.to_csv(
    REPORT_DIR / "arima_results_by_stock.csv",
    index=False
)

skipped_stocks_df = pd.DataFrame(
    skipped_stocks
)

skipped_stocks_df.to_csv(
    REPORT_DIR / "arima_skipped_stocks.csv",
    index=False
)

failed_stocks_df = pd.DataFrame(
    failed_stocks
)

failed_stocks_df.to_csv(
    REPORT_DIR / "arima_failed_stocks.csv",
    index=False
)


# ============================================================
# 14. SAVE PREDICTIONS
# ============================================================

predictions_df.to_csv(
    REPORT_DIR / "arima_validation_predictions.csv",
    index=False
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("ARIMA TRAINING COMPLETED")
print("=" * 75)

print("ARIMA order:", ARIMA_ORDER)

print("ARIMA trend:", ARIMA_TREND)

print("Minimum training observations:", MIN_TRAIN_OBSERVATIONS)

print("Eligible stocks:", len(eligible_codes))

print("Successfully modelled stocks:", successful_stocks)

print("Skipped stocks:", len(skipped_stocks))

print("Failed stocks:", len(failed_stocks))

print(
    "Total validation predictions:",
    len(predictions_df)
)

print(
    "ARIMA return MAE:",
    round(
        arima_metrics[
            "mae_return_percentage_points"
        ],
        6
    )
)

print(
    "Zero-return baseline MAE:",
    round(
        baseline_metrics[
            "mae_return_percentage_points"
        ],
        6
    )
)

print("\nReports saved in:")

print(REPORT_DIR)

print("\nIMPORTANT NOTES:")

print("ARIMA is fitted separately for each stock.")

print("ARIMA uses log-transformed historical prices.")

print("Validation uses walk-forward forecasting.")

print("Actual validation prices are incorporated only after they become observable.")

print("The ARIMA and zero-return baselines use the same prediction records.")

print("Stocks with insufficient training history are skipped.")

print("The test dataset was not loaded or evaluated.")

print("=" * 75)
