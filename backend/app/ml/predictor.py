from functools import lru_cache
import math

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from backend.app.core.config import (
    BLUEPRINT_FOCUS_TICKERS,
    CMA_DISCLAIMER,
    MODELING_FILE,
    MODEL_DIR,
    PREPROCESSOR_FILE,
)
from backend.app.services.market_data import (
    get_instrument_universe,
    get_liquidity_data,
)


FEATURE_LABELS: dict[str, str] = {
    "day_price": "Current share price (KES)",
    "days_since_previous_observation": "Days since previous trade",
    "intraday_range_pct": "Intraday high–low spread",
    "return_1_obs": "1-day price return",
    "return_5_obs": "5-day price momentum",
    "return_10_obs": "10-day price momentum",
    "return_20_obs": "20-day price momentum",
    "price_vs_sma_5_obs": "Price vs 5-day moving average",
    "price_vs_sma_10_obs": "Price vs 10-day moving average",
    "price_vs_sma_20_obs": "Price vs 20-day moving average",
    "volatility_5_obs": "5-day return volatility",
    "volatility_10_obs": "10-day return volatility",
    "volatility_20_obs": "20-day return volatility",
    "log_volume": "Trading volume (log scale)",
    "volume_missing_flag": "Missing volume flag",
    "zero_volume_flag": "Zero-volume session flag",
    "volume_change_1_obs": "1-day volume change",
    "volume_change_5_obs": "5-day volume change",
    "volume_vs_sma_5_obs": "Volume vs 5-day average",
    "volume_vs_sma_10_obs": "Volume vs 10-day average",
    "volume_vs_sma_20_obs": "Volume vs 20-day average",
    "volume_coverage_5_obs": "5-day volume data coverage",
    "volume_coverage_10_obs": "10-day volume data coverage",
    "volume_coverage_20_obs": "20-day volume data coverage",
    "trading_activity_rate_5_obs": "5-day trading activity rate",
    "trading_activity_rate_10_obs": "10-day trading activity rate",
    "trading_activity_rate_20_obs": "20-day trading activity rate",
    "log_estimated_traded_value_proxy": "Estimated traded value (KES)",
    "calendar_year": "Calendar year regime",
    "month_sin": "Seasonal month cycle (sin)",
    "month_cos": "Seasonal month cycle (cos)",
}

INT_TO_LABEL = {0: "Down", 1: "Unchanged", 2: "Up"}


def _human_feature_label(feat: str) -> str:
    if feat.endswith("__missing"):
        base = feat[:-9]
        base_label = FEATURE_LABELS.get(base, base.replace("_", " "))
        return f"Missingness: {base_label}"
    return FEATURE_LABELS.get(feat, feat.replace("_", " "))


@lru_cache(maxsize=1)
def _load_bundle() -> dict:
    prep = joblib.load(PREPROCESSOR_FILE)
    models = {
        "ridge": joblib.load(MODEL_DIR / "baseline" / "ridge_next_return.joblib"),
        "bal_logistic": joblib.load(MODEL_DIR / "baseline" / "balanced_logistic_direction.joblib"),
        "rf_reg": joblib.load(MODEL_DIR / "random_forest" / "random_forest_next_return.joblib"),
        "bal_rf_cls": joblib.load(MODEL_DIR / "random_forest" / "balanced_random_forest_direction.joblib"),
        "xgb_reg": joblib.load(MODEL_DIR / "xgboost" / "xgboost_next_return.joblib"),
        "bal_xgb_cls": joblib.load(MODEL_DIR / "xgboost" / "balanced_xgboost_direction.joblib"),
        "xgb_5d_dir": joblib.load(MODEL_DIR / "horizons" / "xgb_5d_direction.joblib"),
        "xgb_5d_q": joblib.load(MODEL_DIR / "horizons" / "xgb_5d_return_quantiles.joblib"),
        "xgb_20d_q": joblib.load(MODEL_DIR / "horizons" / "xgb_20d_return_quantiles.joblib"),
        "xgb_20d_vol": joblib.load(MODEL_DIR / "horizons" / "xgb_20d_volatility.joblib"),
    }
    return {"prep": prep, "models": models}


@lru_cache(maxsize=1)
def get_latest_feature_rows() -> pd.DataFrame:
    """Load the latest valid feature observation for every instrument in nse_modeling_dataset.csv."""
    if not MODELING_FILE.exists():
        raise FileNotFoundError(f"Modeling dataset not found: {MODELING_FILE}")

    prep = _load_bundle()["prep"]
    base_cols = [c for c in prep["input_features"] if c not in ("calendar_year", "month_sin", "month_cos")]
    needed_cols = list(dict.fromkeys(["date", "code", "name", "liquidity_class", *base_cols]))

    df = pd.read_csv(MODELING_FILE, usecols=needed_cols)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["code"] = df["code"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()
    df = df[df["day_price"].notna() & (df["day_price"] > 0)].copy()

    latest = (
        df.sort_values(["code", "date"])
        .groupby("code", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )

    liq = get_liquidity_data()[["code", "liquidity_class", "trading_activity_rate_pct"]].rename(
        columns={"liquidity_class": "liq_report_class"}
    )
    univ = get_instrument_universe()[["code", "instrument_type"]]

    latest = latest.merge(liq, on="code", how="left")
    latest = latest.merge(univ, on="code", how="left")
    latest["liquidity_class"] = latest["liq_report_class"].fillna(latest["liquidity_class"])
    latest.drop(columns=["liq_report_class"], inplace=True)

    month = latest["date"].dt.month
    latest["calendar_year"] = latest["date"].dt.year.astype(float)
    latest["month_sin"] = np.sin(2.0 * math.pi * month / 12.0)
    latest["month_cos"] = np.cos(2.0 * math.pi * month / 12.0)

    return latest.sort_values("code").reset_index(drop=True)


def _preprocess_rows(rows_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply training-fitted median imputer, missingness flags, and RobustScaler identically to offline pipeline."""
    prep = _load_bundle()["prep"]
    input_features = prep["input_features"]
    indicator_features = prep["indicator_features"]
    output_features = prep["output_features"]
    scale_columns = prep["scale_columns"]
    imputer = prep["imputer"]
    scaler = prep["scaler"]

    orig_X = rows_df[input_features].apply(pd.to_numeric, errors="coerce")
    missing_flags = orig_X[indicator_features].isna().astype("int8")

    imputed_vals = imputer.transform(orig_X)
    X_tree = pd.DataFrame(imputed_vals, columns=input_features, index=rows_df.index)
    for col in indicator_features:
        X_tree[f"{col}__missing"] = missing_flags[col].to_numpy()
    X_tree = X_tree[output_features].astype(float)

    X_scaled = X_tree.copy()
    X_scaled[scale_columns] = scaler.transform(X_tree[scale_columns])
    return X_tree, X_scaled


def _confidence_tier(prob: float) -> str:
    if prob >= 0.62:
        return "High"
    if prob >= 0.54:
        return "Moderate"
    return "Low"


def _direction_signal(prob_up: float, prob_down: float) -> str:
    if prob_up >= 0.55:
        return "Bullish Watch"
    if prob_down >= 0.55:
        return "Bearish Caution"
    return "Neutral / Hold"


def _risk_regime(vol_20d_pct: float) -> str:
    if vol_20d_pct < 1.2:
        return "Low"
    if vol_20d_pct < 2.2:
        return "Moderate"
    if vol_20d_pct < 3.5:
        return "Elevated"
    return "High"


def _liquidity_warning(row: pd.Series) -> str | None:
    liq_class = str(row.get("liquidity_class") or "")
    inst_type = str(row.get("instrument_type") or "")
    act_rate = row.get("trading_activity_rate_20_obs")
    days_gap = row.get("days_since_previous_observation")

    if inst_type == "Market index":
        return "Market index benchmark — price forecasts reflect index momentum and volatility regimes."
    if liq_class in ("Illiquid", "Insufficient Data") or not liq_class:
        return (
            f"Thinly traded / {liq_class or 'unclassified'} counter: wide gaps or zero-volume "
            "sessions can make short-term forecasts unreliable."
        )
    if pd.notna(act_rate) and float(act_rate) < 0.7:
        return "Recent 20-session trading activity is below 70%; interpret signal with caution."
    if pd.notna(days_gap) and float(days_gap) > 5:
        return f"Last recorded observation was {int(days_gap)} days after prior trade."
    return None


def _safe_float(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


@lru_cache(maxsize=1)
def get_all_latest_predictions() -> list[dict]:
    """Generate and cache latest predictions + TreeSHAP drivers using vectorized batch inference."""
    bundle = _load_bundle()
    models = bundle["models"]
    output_features = bundle["prep"]["output_features"]

    latest = get_latest_feature_rows()
    X_tree, X_scaled = _preprocess_rows(latest)

    # Batch predictions across all instruments at once (avoids per-row RF joblib overhead)
    prob_5d_all = models["xgb_5d_dir"].predict_proba(X_tree)
    p1_xgb_all = models["bal_xgb_cls"].predict_proba(X_tree)
    p1_rf_all = models["bal_rf_cls"].predict_proba(X_tree)
    p1_log_all = models["bal_logistic"].predict_proba(X_scaled)

    ret_1d_xgb_all = models["xgb_reg"].predict(X_tree)
    ret_1d_rf_all = models["rf_reg"].predict(X_tree)
    ret_1d_ridge_all = models["ridge"].predict(X_scaled)

    q5d_all = models["xgb_5d_q"].predict(X_tree)
    q20d_all = models["xgb_20d_q"].predict(X_tree)
    vol_20d_all = models["xgb_20d_vol"].predict(X_tree)

    dm_all = xgb.DMatrix(X_tree, feature_names=output_features)
    contribs_all = models["xgb_5d_dir"].get_booster().predict(dm_all, pred_contribs=True)

    rf_classes = list(models["bal_rf_cls"].classes_)
    log_classes = list(models["bal_logistic"].classes_)
    rf_up_col = rf_classes.index("Up") if "Up" in rf_classes else None
    log_up_col = log_classes.index("Up") if "Up" in log_classes else None

    predictions = []
    for i in range(len(latest)):
        row = latest.iloc[i]
        current_price = float(row["day_price"])

        p5_down, p5_up = float(prob_5d_all[i, 0]), float(prob_5d_all[i, 1])
        pred_5d_label = "Up" if p5_up >= 0.5 else "Down"
        conf_5d = max(p5_up, p5_down)

        p1_xgb = p1_xgb_all[i]
        p1_rf = p1_rf_all[i]
        p1_log = p1_log_all[i]

        xgb_1d_idx = int(np.argmax(p1_xgb))
        rf_1d_idx = int(np.argmax(p1_rf))
        log_1d_idx = int(np.argmax(p1_log))

        q5d = q5d_all[i]
        q5_low = float(min(q5d[0], q5d[1]))
        q5_med = float(q5d[1])
        q5_high = float(max(q5d[2], q5d[1]))

        q20d = q20d_all[i]
        q20_low = float(min(q20d[0], q20d[1]))
        q20_med = float(q20d[1])
        q20_high = float(max(q20d[2], q20d[1]))

        vol_20d_pred = max(0.0, float(vol_20d_all[i])) * 100.0
        hist_vol_20d = _safe_float(row.get("volatility_20_obs"))
        hist_vol_20d_pct = round(hist_vol_20d * 100.0, 3) if hist_vol_20d is not None else None

        feat_contribs = contribs_all[i, :-1]
        order = np.argsort(np.abs(feat_contribs))[::-1]
        key_drivers = []
        for idx in order[:8]:
            val = float(feat_contribs[idx])
            if abs(val) < 1e-4:
                continue
            fname = output_features[idx]
            raw_val = _safe_float(row.get(fname)) if fname in row.index else _safe_float(X_tree.iloc[i, idx])
            key_drivers.append({
                "feature": fname,
                "label": _human_feature_label(fname),
                "value": round(raw_val, 4) if raw_val is not None else None,
                "shap_value": round(val, 4),
                "impact": "positive" if val >= 0 else "negative",
            })

        feature_snapshot = {
            "return_1_obs_pct": round(float(row["return_1_obs"]) * 100, 3) if pd.notna(row.get("return_1_obs")) else None,
            "return_5_obs_pct": round(float(row["return_5_obs"]) * 100, 3) if pd.notna(row.get("return_5_obs")) else None,
            "return_20_obs_pct": round(float(row["return_20_obs"]) * 100, 3) if pd.notna(row.get("return_20_obs")) else None,
            "price_vs_sma_20_pct": round(float(row["price_vs_sma_20_obs"]) * 100, 3) if pd.notna(row.get("price_vs_sma_20_obs")) else None,
            "volatility_5_obs_pct": round(float(row["volatility_5_obs"]) * 100, 3) if pd.notna(row.get("volatility_5_obs")) else None,
            "volatility_20_obs_pct": hist_vol_20d_pct,
            "intraday_range_pct": round(float(row["intraday_range_pct"]) * 100, 3) if pd.notna(row.get("intraday_range_pct")) else None,
            "volume_vs_sma_20_pct": round(float(row["volume_vs_sma_20_obs"]) * 100, 2) if pd.notna(row.get("volume_vs_sma_20_obs")) else None,
            "trading_activity_rate_20_pct": round(float(row["trading_activity_rate_20_obs"]) * 100, 1) if pd.notna(row.get("trading_activity_rate_20_obs")) else None,
            "days_since_previous_observation": _safe_float(row.get("days_since_previous_observation")),
        }

        predictions.append({
            "code": str(row["code"]),
            "name": str(row["name"]),
            "as_of_date": row["date"].strftime("%Y-%m-%d"),
            "current_price": round(current_price, 4),
            "liquidity_class": None if pd.isna(row.get("liquidity_class")) else str(row["liquidity_class"]),
            "instrument_type": None if pd.isna(row.get("instrument_type")) else str(row["instrument_type"]),
            "is_blueprint_focus": str(row["code"]) in BLUEPRINT_FOCUS_TICKERS,
            "liquidity_warning": _liquidity_warning(row),
            "days_since_previous_observation": _safe_float(row.get("days_since_previous_observation")),
            "trading_activity_rate_20d": _safe_float(row.get("trading_activity_rate_20_obs")),
            "direction_5d": {
                "prob_up": round(p5_up * 100.0, 2),
                "prob_down": round(p5_down * 100.0, 2),
                "prob_unchanged": None,
                "predicted_label": pred_5d_label,
                "signal": _direction_signal(p5_up, p5_down),
                "confidence_pct": round(conf_5d * 100.0, 2),
                "confidence_tier": _confidence_tier(conf_5d),
            },
            "direction_next_obs": {
                "prob_up": round(float(p1_xgb[2]) * 100.0, 2),
                "prob_down": round(float(p1_xgb[0]) * 100.0, 2),
                "prob_unchanged": round(float(p1_xgb[1]) * 100.0, 2),
                "predicted_label": INT_TO_LABEL[xgb_1d_idx],
                "signal": _direction_signal(float(p1_xgb[2]), float(p1_xgb[0])),
                "confidence_pct": round(float(p1_xgb[xgb_1d_idx]) * 100.0, 2),
                "confidence_tier": _confidence_tier(float(p1_xgb[xgb_1d_idx])),
            },
            "return_range_5d": {
                "q10_return_pct": round(q5_low * 100.0, 2),
                "median_return_pct": round(q5_med * 100.0, 2),
                "q90_return_pct": round(q5_high * 100.0, 2),
                "price_low": round(current_price * (1.0 + q5_low), 2),
                "price_mid": round(current_price * (1.0 + q5_med), 2),
                "price_high": round(current_price * (1.0 + q5_high), 2),
            },
            "return_range_20d": {
                "q10_return_pct": round(q20_low * 100.0, 2),
                "median_return_pct": round(q20_med * 100.0, 2),
                "q90_return_pct": round(q20_high * 100.0, 2),
                "price_low": round(current_price * (1.0 + q20_low), 2),
                "price_mid": round(current_price * (1.0 + q20_med), 2),
                "price_high": round(current_price * (1.0 + q20_high), 2),
            },
            "volatility_20d_forecast_pct": round(vol_20d_pred, 3),
            "historical_volatility_20d_pct": hist_vol_20d_pct,
            "risk_regime": _risk_regime(vol_20d_pred),
            "key_drivers": key_drivers,
            "model_consensus": [
                {
                    "model_name": "XGBoost 5D Direction",
                    "model_family": "xgboost",
                    "predicted_direction": pred_5d_label,
                    "prob_up": round(p5_up * 100.0, 2),
                    "predicted_return_pct": round(q5_med * 100.0, 2),
                },
                {
                    "model_name": "Balanced XGBoost (Next Obs)",
                    "model_family": "xgboost",
                    "predicted_direction": INT_TO_LABEL[xgb_1d_idx],
                    "prob_up": round(float(p1_xgb[2]) * 100.0, 2),
                    "predicted_return_pct": round(float(ret_1d_xgb_all[i]) * 100.0, 3),
                },
                {
                    "model_name": "Balanced Random Forest (Next Obs)",
                    "model_family": "random_forest",
                    "predicted_direction": str(rf_classes[rf_1d_idx]),
                    "prob_up": round(float(p1_rf[rf_up_col]) * 100.0, 2) if rf_up_col is not None else None,
                    "predicted_return_pct": round(float(ret_1d_rf_all[i]) * 100.0, 3),
                },
                {
                    "model_name": "Balanced Logistic & Ridge (Linear)",
                    "model_family": "baseline",
                    "predicted_direction": str(log_classes[log_1d_idx]),
                    "prob_up": round(float(p1_log[log_up_col]) * 100.0, 2) if log_up_col is not None else None,
                    "predicted_return_pct": round(float(ret_1d_ridge_all[i]) * 100.0, 3),
                },
            ],
            "feature_snapshot": feature_snapshot,
            "disclaimer": CMA_DISCLAIMER,
        })

    predictions.sort(
        key=lambda p: (
            0 if p["is_blueprint_focus"] else (1 if p["liquidity_class"] == "Liquid" else 2),
            -p["direction_5d"]["confidence_pct"],
            p["code"],
        )
    )
    return predictions


def get_stock_prediction(code: str) -> dict | None:
    norm = code.strip().upper()
    for pred in get_all_latest_predictions():
        if pred["code"].upper() == norm:
            return pred
    return None
