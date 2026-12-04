from fastapi import APIRouter, HTTPException, Query
import pandas as pd

from backend.app.services.market_data import (
    REPORT_DIR,
    get_master_data,
    get_latest_observations,
    get_instrument_universe,
    records_for_json,
    add_calculated_change_pct,
)

router = APIRouter(prefix="/api")


@router.get("/market/overview")
def market_overview():
    """Return statistics for the latest date in the historical dataset."""
    try:
        df = get_master_data()

        latest_date = df["date"].max()
        latest_day = df[df["date"] == latest_date].copy()

        # Calculate percentage changes from historical prices.
        latest_day = add_calculated_change_pct(latest_day)

        valid_volume = latest_day["volume"].dropna()
        active = latest_day[latest_day["volume"] > 0]
        valid_changes = latest_day["change_pct"].dropna()

        return {
            "market_date": latest_date.strftime("%Y-%m-%d"),
            "instruments_observed": int(latest_day["code"].nunique()),
            "active_instruments": int(active["code"].nunique()),
            "total_recorded_volume": float(valid_volume.sum()),
            "average_change_pct": (
                float(valid_changes.mean())
                if not valid_changes.empty
                else None
            ),
            "historical_start_date": (
                df["date"].min().strftime("%Y-%m-%d")
            ),
            "historical_end_date": latest_date.strftime("%Y-%m-%d"),
            "dataset_records": int(len(df)),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    
@router.get("/market/history")
def market_history(
    limit: int = Query(default=30, ge=5, le=365),
):
    """Return daily historical market activity for charting."""
    try:
        df = add_calculated_change_pct(get_master_data())

        # Average repeated observations for each instrument and date.
        instrument_changes = (
            df.groupby(["date", "code"])["change_pct"]
            .mean()
            .reset_index()
        )

        daily_changes = (
            instrument_changes.groupby("date")["change_pct"]
            .mean()
            .reset_index(name="average_change_pct")
        )

        daily = (
            df.groupby("date")
            .agg(
                instruments_observed=("code", "nunique"),
                active_instruments=(
                    "volume",
                    lambda values: int((values > 0).sum()),
                ),
                total_recorded_volume=("volume", "sum"),
            )
            .reset_index()
        )

        daily = daily.merge(
            daily_changes,
            on="date",
            how="left",
        )

        daily = daily.sort_values("date").tail(limit)

        return {
            "count": len(daily),
            "history": records_for_json(daily),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@router.get("/stocks")
def list_stocks(
    q: str | None = None,
    liquidity_class: str | None = None,
    instrument_type: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """Search and filter instruments using their latest observations."""
    try:
        df = get_latest_observations()

        if q:
            search = q.strip().lower()

            df = df[
                df["code"].str.lower().str.contains(search, na=False)
                | df["name"].str.lower().str.contains(search, na=False)
            ]

        if liquidity_class:
            df = df[
                df["liquidity_class"].str.lower()
                == liquidity_class.strip().lower()
            ]

        if instrument_type:
            df = df[
                df["instrument_type"].str.lower()
                == instrument_type.strip().lower()
            ]

        total = len(df)
        page = df.iloc[offset:offset + limit]

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "results": records_for_json(page),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/stocks/{code}/history")
def stock_history(
    code: str,
    limit: int = Query(default=500, ge=1, le=5000),
):
    """Return historical price observations for one instrument."""
    try:
        df = get_master_data()

        history = df[
            df["code"].str.upper() == code.strip().upper()
        ].sort_values("date")

        history = add_calculated_change_pct(history)

        if history.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No historical data found for {code.upper()}",
            )

        history = history.tail(limit)

        columns = [
            "date",
            "code",
            "day_price",
            "previous",
            "change",
            "change_pct",
            "volume",
            "adjusted_price",
        ]

        available = [
            column for column in columns
            if column in history.columns
        ]

        return {
            "code": code.upper(),
            "count": len(history),
            "history": records_for_json(history[available]),
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/stocks/{code}")
def stock_details(code: str):
    """Return the latest available information for one instrument."""
    try:
        df = get_latest_observations()

        result = df[
            df["code"].str.upper() == code.strip().upper()
        ]

        if result.empty:
            raise HTTPException(
                status_code=404,
                detail=f"Instrument {code.upper()} not found",
            )

        return records_for_json(result)[0]

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/models/performance")
def model_performance():
    """Return historical model validation metrics from saved reports."""

    report_files = {
        "baseline": (
            REPORT_DIR
            / "baseline_models"
            / "baseline_regression_metrics.csv"
        ),
        "random_forest": (
            REPORT_DIR
            / "random_forest"
            / "random_forest_regression_validation.csv"
        ),
        "xgboost": (
            REPORT_DIR
            / "xgboost"
            / "xgboost_regression_validation.csv"
        ),
        "arima": (
            REPORT_DIR
            / "arima"
            / "arima_validation_comparison.csv"
        ),
    }

    results = []

    for family, path in report_files.items():
        if not path.exists():
            continue

        try:
            df = pd.read_csv(path)

            results.append({
                "model_family": family,
                "evaluation_type": "Historical validation",
                "source_file": path.name,
                "metrics": records_for_json(df),
            })

        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not read {path.name}: {exc}",
            )

    return {
        "evaluation_type": "Historical validation",
        "model_families": len(results),
        "results": results,
    }