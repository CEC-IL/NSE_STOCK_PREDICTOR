from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "model_inputs"
TREE_DIR = INPUT_DIR / "preprocessed"
MODEL_DIR = PROJECT_ROOT / "models" / "horizons"
REPORT_DIR = PROJECT_ROOT / "reports" / "horizons"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def load_split_with_horizon_targets(split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load preprocessed tree features, original prices, metadata, and compute forward targets strictly within split and stock."""
    X_tree = pd.read_csv(TREE_DIR / f"X_{split}_tree.csv").astype(float)
    X_orig = pd.read_csv(INPUT_DIR / f"X_{split}.csv", usecols=["day_price"])
    y_base = pd.read_csv(INPUT_DIR / f"y_{split}.csv")
    meta = pd.read_csv(INPUT_DIR / f"metadata_{split}.csv")

    if not (len(X_tree) == len(X_orig) == len(y_base) == len(meta)):
        raise ValueError(f"Row alignment mismatch in split={split}")

    frame = meta.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["day_price"] = pd.to_numeric(X_orig["day_price"], errors="coerce")
    frame["target_next_return"] = pd.to_numeric(y_base["target_next_return"], errors="coerce")
    frame["_row_idx"] = np.arange(len(frame))

    # Verify chronological order within each stock
    diffs = frame.groupby("code", sort=False)["date"].diff().dropna()
    if (diffs < pd.Timedelta(0)).any():
        raise ValueError(f"Split {split} is not sorted chronologically by stock.")

    grouped = frame.groupby("code", sort=False)

    # 5-observation forward price & return (approx 5 trading days for liquid stocks)
    price_5d = grouped["day_price"].shift(-5)
    frame["target_5d_return"] = (price_5d / frame["day_price"]) - 1.0
    frame["target_5d_direction"] = np.where(
        frame["target_5d_return"].notna(),
        (frame["target_5d_return"] > 0).astype(float),
        np.nan,
    )

    # 20-observation forward return
    price_20d = grouped["day_price"].shift(-20)
    frame["target_20d_return"] = (price_20d / frame["day_price"]) - 1.0

    # 20-observation forward realized volatility (std of next 20 1-obs returns, annualized not needed here; kept in return units)
    frame["target_20d_volatility"] = grouped["target_next_return"].transform(
        lambda s: s.shift(-1).rolling(window=20, min_periods=20).std().shift(-19)
    )

    # Clip extreme corporate-action/split outliers only on training targets to stabilize quantile/volatility training
    return X_tree, frame, meta


def main() -> None:
    print("=" * 75)
    print("MULTI-HORIZON MODEL TRAINING (5D DIRECTION, 5D/20D RANGE, 20D VOLATILITY)")
    print("=" * 75)

    X_train_all, train_targets, _ = load_split_with_horizon_targets("train")
    X_val_all, val_targets, _ = load_split_with_horizon_targets("validation")

    metrics_rows = []

    # ------------------------------------------------------------------
    # 1. 5-Day Direction Classifier (Up vs Down/Flat)
    # ------------------------------------------------------------------
    print("\nTraining 5-Day Direction XGBClassifier...")
    tr_mask_5d = train_targets["target_5d_direction"].notna() & np.isfinite(train_targets["target_5d_return"])
    va_mask_5d = val_targets["target_5d_direction"].notna() & np.isfinite(val_targets["target_5d_return"])

    X_tr_5d = X_train_all.loc[tr_mask_5d]
    y_tr_5d_cls = train_targets.loc[tr_mask_5d, "target_5d_direction"].astype(int)
    X_va_5d = X_val_all.loc[va_mask_5d]
    y_va_5d_cls = val_targets.loc[va_mask_5d, "target_5d_direction"].astype(int)

    pos_rate = float(y_tr_5d_cls.mean())
    scale_pos = (1.0 - pos_rate) / max(pos_rate, 1e-6)

    clf_5d = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=400,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=15,
        reg_alpha=0.2,
        reg_lambda=5.0,
        scale_pos_weight=scale_pos,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=35,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf_5d.fit(X_tr_5d, y_tr_5d_cls, eval_set=[(X_va_5d, y_va_5d_cls)], verbose=False)

    va_prob_5d = clf_5d.predict_proba(X_va_5d)[:, 1]
    va_pred_5d = (va_prob_5d >= 0.5).astype(int)
    always_up_acc = float(y_va_5d_cls.mean())
    always_down_acc = 1.0 - always_up_acc

    dir_metrics = {
        "model": "XGBoost 5D Direction",
        "target": "direction_5d",
        "validation_rows": int(len(y_va_5d_cls)),
        "accuracy": float(accuracy_score(y_va_5d_cls, va_pred_5d)),
        "balanced_accuracy": float(balanced_accuracy_score(y_va_5d_cls, va_pred_5d)),
        "f1": float(f1_score(y_va_5d_cls, va_pred_5d, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_va_5d_cls, va_prob_5d)),
        "baseline_majority_accuracy": max(always_up_acc, always_down_acc),
        "best_iteration": int(clf_5d.best_iteration),
    }
    metrics_rows.append(dir_metrics)
    print(f"5D Direction Val Accuracy: {dir_metrics['accuracy']:.4f} | Balanced Acc: {dir_metrics['balanced_accuracy']:.4f} | ROC AUC: {dir_metrics['roc_auc']:.4f} (Majority Baseline: {dir_metrics['baseline_majority_accuracy']:.4f})")
    joblib.dump(clf_5d, MODEL_DIR / "xgb_5d_direction.joblib")

    # ------------------------------------------------------------------
    # 2. 5-Day Return Range Quantile Regressor (Q10, Q50, Q90)
    # ------------------------------------------------------------------
    print("\nTraining 5-Day Return Quantile Regressor (Q10/Q50/Q90)...")
    # Winsorize training target to [-0.5, 0.5] to prevent extreme illiquid data errors from distorting intervals
    y_tr_5d_ret = train_targets.loc[tr_mask_5d, "target_5d_return"].clip(-0.5, 0.5)
    y_va_5d_ret = val_targets.loc[va_mask_5d, "target_5d_return"]

    q5d_model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=[0.1, 0.5, 0.9],
        n_estimators=350,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_alpha=0.2,
        reg_lambda=5.0,
        tree_method="hist",
        early_stopping_rounds=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    q5d_model.fit(X_tr_5d, y_tr_5d_ret, eval_set=[(X_va_5d, y_va_5d_ret.clip(-0.5, 0.5))], verbose=False)
    q5d_preds = q5d_model.predict(X_va_5d)
    q5d_low = np.minimum(q5d_preds[:, 0], q5d_preds[:, 1])
    q5d_high = np.maximum(q5d_preds[:, 2], q5d_preds[:, 1])
    cov_5d = float(((y_va_5d_ret >= q5d_low) & (y_va_5d_ret <= q5d_high)).mean())

    metrics_rows.append({
        "model": "XGBoost 5D Return Range (Q10-Q90)",
        "target": "return_5d_range",
        "validation_rows": int(len(y_va_5d_ret)),
        "mae_return_pp": float(mean_absolute_error(y_va_5d_ret, q5d_preds[:, 1]) * 100),
        "baseline_zero_mae_pp": float(mean_absolute_error(y_va_5d_ret, np.zeros_like(y_va_5d_ret)) * 100),
        "interval_coverage_80pct": cov_5d,
        "median_interval_width_pp": float(np.median(q5d_high - q5d_low) * 100),
        "best_iteration": int(q5d_model.best_iteration),
    })
    print(f"5D Range Coverage (target 80%): {cov_5d:.4f} | Median Width: {metrics_rows[-1]['median_interval_width_pp']:.2f} pp")
    joblib.dump(q5d_model, MODEL_DIR / "xgb_5d_return_quantiles.joblib")

    # ------------------------------------------------------------------
    # 3. 20-Day Return Range Quantile Regressor (Q10, Q50, Q90)
    # ------------------------------------------------------------------
    print("\nTraining 20-Day Return Quantile Regressor (Q10/Q50/Q90)...")
    tr_mask_20d = train_targets["target_20d_return"].notna() & np.isfinite(train_targets["target_20d_return"])
    va_mask_20d = val_targets["target_20d_return"].notna() & np.isfinite(val_targets["target_20d_return"])

    X_tr_20d = X_train_all.loc[tr_mask_20d]
    y_tr_20d_ret = train_targets.loc[tr_mask_20d, "target_20d_return"].clip(-0.75, 0.75)
    X_va_20d = X_val_all.loc[va_mask_20d]
    y_va_20d_ret = val_targets.loc[va_mask_20d, "target_20d_return"]

    q20d_model = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=[0.1, 0.5, 0.9],
        n_estimators=350,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_alpha=0.2,
        reg_lambda=5.0,
        tree_method="hist",
        early_stopping_rounds=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    q20d_model.fit(X_tr_20d, y_tr_20d_ret, eval_set=[(X_va_20d, y_va_20d_ret.clip(-0.75, 0.75))], verbose=False)
    q20d_preds = q20d_model.predict(X_va_20d)
    q20d_low = np.minimum(q20d_preds[:, 0], q20d_preds[:, 1])
    q20d_high = np.maximum(q20d_preds[:, 2], q20d_preds[:, 1])
    cov_20d = float(((y_va_20d_ret >= q20d_low) & (y_va_20d_ret <= q20d_high)).mean())

    metrics_rows.append({
        "model": "XGBoost 20D Return Range (Q10-Q90)",
        "target": "return_20d_range",
        "validation_rows": int(len(y_va_20d_ret)),
        "mae_return_pp": float(mean_absolute_error(y_va_20d_ret, q20d_preds[:, 1]) * 100),
        "baseline_zero_mae_pp": float(mean_absolute_error(y_va_20d_ret, np.zeros_like(y_va_20d_ret)) * 100),
        "interval_coverage_80pct": cov_20d,
        "median_interval_width_pp": float(np.median(q20d_high - q20d_low) * 100),
        "best_iteration": int(q20d_model.best_iteration),
    })
    print(f"20D Range Coverage (target 80%): {cov_20d:.4f} | Median Width: {metrics_rows[-1]['median_interval_width_pp']:.2f} pp")
    joblib.dump(q20d_model, MODEL_DIR / "xgb_20d_return_quantiles.joblib")

    # ------------------------------------------------------------------
    # 4. 20-Day Forward Volatility Regressor
    # ------------------------------------------------------------------
    print("\nTraining 20-Day Volatility XGBRegressor...")
    tr_mask_vol = train_targets["target_20d_volatility"].notna() & np.isfinite(train_targets["target_20d_volatility"])
    va_mask_vol = val_targets["target_20d_volatility"].notna() & np.isfinite(val_targets["target_20d_volatility"])

    X_tr_vol = X_train_all.loc[tr_mask_vol]
    y_tr_vol = train_targets.loc[tr_mask_vol, "target_20d_volatility"].clip(0.0, 0.25)
    X_va_vol = X_val_all.loc[va_mask_vol]
    y_va_vol = val_targets.loc[va_mask_vol, "target_20d_volatility"]

    vol_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=350,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_alpha=0.2,
        reg_lambda=5.0,
        tree_method="hist",
        eval_metric="mae",
        early_stopping_rounds=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    vol_model.fit(X_tr_vol, y_tr_vol, eval_set=[(X_va_vol, y_va_vol.clip(0.0, 0.25))], verbose=False)
    vol_pred = np.clip(vol_model.predict(X_va_vol), 0.0, None)
    # Persistence baseline: current 20-obs volatility
    curr_vol = X_va_vol["volatility_20_obs"].to_numpy()
    vol_mae = float(mean_absolute_error(y_va_vol, vol_pred) * 100)
    vol_rmse = float(np.sqrt(mean_squared_error(y_va_vol, vol_pred)) * 100)

    metrics_rows.append({
        "model": "XGBoost 20D Volatility",
        "target": "volatility_20d",
        "validation_rows": int(len(y_va_vol)),
        "mae_return_pp": vol_mae,
        "rmse_vol_pp": vol_rmse,
        "baseline_persistence_mae_pp": float(mean_absolute_error(y_va_vol, np.clip(curr_vol, 0.0, 0.25)) * 100),
        "best_iteration": int(vol_model.best_iteration),
    })
    print(f"20D Volatility Val MAE: {vol_mae:.4f} pp (RMSE: {vol_rmse:.4f} pp)")
    joblib.dump(vol_model, MODEL_DIR / "xgb_20d_volatility.joblib")

    pd.DataFrame(metrics_rows).to_csv(REPORT_DIR / "horizon_validation_metrics.csv", index=False)
    print("\nSaved horizon models to:", MODEL_DIR)
    print("Saved horizon report to:", REPORT_DIR / "horizon_validation_metrics.csv")


if __name__ == "__main__":
    main()
