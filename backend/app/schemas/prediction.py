from pydantic import BaseModel


class DriverAttribution(BaseModel):
    feature: str
    label: str
    value: float | None = None
    shap_value: float
    impact: str  # "positive" | "negative"


class HorizonRange(BaseModel):
    q10_return_pct: float
    median_return_pct: float
    q90_return_pct: float
    price_low: float | None = None
    price_mid: float | None = None
    price_high: float | None = None


class DirectionForecast(BaseModel):
    prob_up: float
    prob_down: float
    prob_unchanged: float | None = None
    predicted_label: str
    signal: str  # "Bullish Watch" | "Neutral / Hold" | "Bearish Caution"
    confidence_pct: float
    confidence_tier: str  # "High" | "Moderate" | "Low"


class ModelConsensusItem(BaseModel):
    model_name: str
    model_family: str
    predicted_direction: str
    prob_up: float | None = None
    predicted_return_pct: float | None = None


class StockPredictionResponse(BaseModel):
    code: str
    name: str
    as_of_date: str
    current_price: float
    liquidity_class: str | None = None
    instrument_type: str | None = None
    is_blueprint_focus: bool = False
    liquidity_warning: str | None = None
    days_since_previous_observation: float | None = None
    trading_activity_rate_20d: float | None = None
    direction_5d: DirectionForecast
    direction_next_obs: DirectionForecast
    return_range_5d: HorizonRange
    return_range_20d: HorizonRange
    volatility_20d_forecast_pct: float
    historical_volatility_20d_pct: float | None = None
    risk_regime: str  # "Low" | "Moderate" | "Elevated" | "High"
    key_drivers: list[DriverAttribution]
    model_consensus: list[ModelConsensusItem]
    feature_snapshot: dict[str, float | int | None]
    disclaimer: str


class SentimentAnalyzeRequest(BaseModel):
    text: str
    title: str | None = None
