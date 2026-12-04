from fastapi import APIRouter, HTTPException, Query

from backend.app.core.config import CMA_DISCLAIMER
from backend.app.ml.predictor import (
    get_all_latest_predictions,
    get_stock_prediction,
)
from backend.app.services.evaluation_data import (
    get_comprehensive_evaluation,
    get_stock_backtest,
)

router = APIRouter(prefix="/api")


@router.get("/predictions")
def list_predictions(
    q: str | None = None,
    liquidity_class: str | None = None,
    signal: str | None = None,
    only_liquid: bool = False,
    focus_only: bool = False,
    limit: int = Query(default=100, ge=1, le=200),
):
    """Return latest multi-horizon forecasts and TreeSHAP drivers across NSE instruments."""
    try:
        items = get_all_latest_predictions()

        if focus_only:
            items = [item for item in items if item["is_blueprint_focus"]]

        if only_liquid:
            items = [item for item in items if item["liquidity_class"] == "Liquid"]

        if liquidity_class:
            target_liq = liquidity_class.strip().lower()
            items = [
                item
                for item in items
                if (item["liquidity_class"] or "").lower() == target_liq
            ]

        if signal:
            target_sig = signal.strip().lower()
            items = [
                item
                for item in items
                if item["direction_5d"]["signal"].lower() == target_sig
            ]

        if q:
            search = q.strip().lower()
            items = [
                item
                for item in items
                if search in item["code"].lower() or search in item["name"].lower()
            ]

        return {
            "total": len(items),
            "disclaimer": CMA_DISCLAIMER,
            "results": items[:limit],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/predictions/{code}")
def get_prediction_detail(code: str):
    """Return full decision-support forecast, return intervals, volatility & SHAP drivers for one instrument."""
    try:
        pred = get_stock_prediction(code)
        if not pred:
            raise HTTPException(
                status_code=404,
                detail=f"Prediction data not found for {code.upper()}",
            )
        return pred
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/predictions/{code}/backtest")
def get_prediction_backtest(code: str):
    """Return held-out Test split accuracy & actual-vs-predicted trace for one instrument."""
    try:
        return get_stock_backtest(code)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/models/evaluation")
def get_model_evaluation():
    """Return comprehensive Validation vs Test evaluation, walk-forward, stress periods & strategy backtest."""
    try:
        return get_comprehensive_evaluation()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
