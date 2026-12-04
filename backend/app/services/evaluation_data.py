import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from backend.app.core.config import REPORT_DIR
from backend.app.services.market_data import records_for_json


def _read_csv_safe(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return records_for_json(df)


@lru_cache(maxsize=1)
def get_comprehensive_evaluation() -> dict:
    eval_dir = REPORT_DIR / "evaluation"
    honest_file = eval_dir / "honest_findings.json"
    honest = (
        json.loads(honest_file.read_text(encoding="utf-8"))
        if honest_file.exists()
        else {}
    )

    xgb_imp_reg = _read_csv_safe(
        REPORT_DIR / "xgboost" / "xgboost_regression_feature_importance.csv"
    )[:15]
    xgb_imp_cls = _read_csv_safe(
        REPORT_DIR / "xgboost" / "xgboost_classification_feature_importance.csv"
    )[:15]

    return {
        "model_comparison": _read_csv_safe(eval_dir / "model_comparison_summary.csv"),
        "walk_forward": _read_csv_safe(eval_dir / "walk_forward_results.csv"),
        "stress_periods": _read_csv_safe(eval_dir / "stress_period_results.csv"),
        "liquidity_tiers": _read_csv_safe(eval_dir / "liquidity_tier_results.csv"),
        "backtest_summary": _read_csv_safe(eval_dir / "strategy_backtest_summary.csv"),
        "backtest_curve": _read_csv_safe(eval_dir / "strategy_backtest_curve.csv"),
        "feature_importance_regression": xgb_imp_reg,
        "feature_importance_classification": xgb_imp_cls,
        "honest_findings": honest,
    }


def get_stock_backtest(code: str) -> dict:
    eval_dir = REPORT_DIR / "evaluation"
    summary_path = eval_dir / "stock_test_summary.csv"
    recent_path = eval_dir / "stock_test_recent.csv"
    norm_code = code.strip().upper()

    summary = None
    if summary_path.exists():
        df_s = pd.read_csv(summary_path)
        match = df_s[df_s["code"].astype(str).str.upper() == norm_code]
        if not match.empty:
            summary = records_for_json(match)[0]

    recent = []
    if recent_path.exists():
        df_r = pd.read_csv(recent_path)
        match_r = df_r[df_r["code"].astype(str).str.upper() == norm_code]
        if not match_r.empty:
            recent = records_for_json(match_r.sort_values("date"))

    return {
        "code": norm_code,
        "summary": summary,
        "recent_test_observations": recent,
    }


@lru_cache(maxsize=1)
def get_data_pipeline_summary() -> dict:
    cleaning_dir = REPORT_DIR / "cleaning"
    fe_dir = REPORT_DIR / "feature_engineering"
    liq_dir = REPORT_DIR / "liquidity"

    split_summary = _read_csv_safe(fe_dir / "chronological_split_summary.csv")
    feature_manifest = _read_csv_safe(fe_dir / "model_feature_manifest.csv")
    feature_quality = _read_csv_safe(fe_dir / "model_feature_quality.csv")
    integrity_summary = _read_csv_safe(cleaning_dir / "market_integrity_overall_summary.csv")
    integrity_details = _read_csv_safe(cleaning_dir / "market_integrity_investigation.csv")

    liquidity_counts = []
    liq_path = liq_dir / "ordinary_share_liquidity_classification.csv"
    if liq_path.exists():
        df_liq = pd.read_csv(liq_path)
        counts = df_liq["liquidity_class"].value_counts().reset_index()
        counts.columns = ["liquidity_class", "count"]
        liquidity_counts = records_for_json(counts)

    instrument_counts = []
    univ_path = liq_dir / "classified_instrument_universe.csv"
    if univ_path.exists():
        df_u = pd.read_csv(univ_path)
        uc = df_u["instrument_type"].value_counts().reset_index()
        uc.columns = ["instrument_type", "count"]
        instrument_counts = records_for_json(uc)

    # Merge manifest with quality stats
    quality_by_feat = {row["feature"]: row for row in feature_quality}
    dictionary = []
    for item in feature_manifest:
        feat = item["feature"]
        q = quality_by_feat.get(feat, {})
        dictionary.append({
            "feature": feat,
            "feature_group": item.get("feature_group"),
            "train_missing_pct": q.get("train_missing_pct"),
            "validation_missing_pct": q.get("validation_missing_pct"),
            "test_missing_pct": q.get("test_missing_pct"),
        })

    return {
        "pipeline_audit": {
            "raw_annual_files": 19,
            "raw_records": 301005,
            "exact_duplicates_removed": 88,
            "anomalous_2017_records_excluded": 70,
            "blank_rows_removed": 2,
            "standardized_records": 300845,
            "standardized_columns": 13,
            "date_range": "2007-01-02 to 2025-10-31",
            "market_integrity_flags_retained": 13,
        },
        "chronological_splits": split_summary,
        "liquidity_breakdown": liquidity_counts,
        "instrument_type_breakdown": instrument_counts,
        "market_integrity_summary": integrity_summary,
        "market_integrity_details": integrity_details,
        "feature_dictionary": dictionary,
        "leakage_safeguards": [
            "All rolling averages, volatility, and volume ratios use past-only observations within each stock.",
            "Chronological splits enforce strict non-overlapping target dates across Train, Validation, and Test.",
            "Median imputation and RobustScaler parameters were fitted on the Train split only.",
            "Static full-sample metadata (liquidity_class, code, name) and target_* columns are excluded from X.",
            "Unverified source change_pct column is excluded from predictors; percentage changes are derived cleanly.",
        ],
    }
