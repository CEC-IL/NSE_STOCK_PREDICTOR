// Each data type below mirrors the Pydantic schema in backend/app/schemas/stock.py.

// One row on the home page table (GET /stocks).
export type StockSummary = {
  symbol: string;
  name: string;
  sector: string;
  latest_price: number;
  change_pct: number; 
  is_liquid: boolean;
};

// One trading day of history (GET /stocks/{symbol}/history)
export type PriceHistoryItem = {
  date: string; 
  price: number;
  daily_return: number | null;
  sma_5d: number | null;
  sma_20d: number | null;
  volatility_20d: number | null;
};

// One reason behind a forecast
export type FeatureDriver = {
  feature_name: string;
  impact: "bullish" | "bearish" | "neutral";
  description: string;
};

// The forecast for one stock (GET /predictions/{symbol}).
export type Direction = "UP" | "DOWN" | "UNCHANGED";

export type PredictionResponse = {
  symbol: string;
  target_window: string;
  prediction_direction: Direction;
  up_probability: number;
  expected_return_range: string;
  confidence_level: "Low" | "Moderate" | "High";
  top_drivers: FeatureDriver[];
  disclaimer: string;
};

// How the model is evaluated (GET /predictions/metrics/summary).
export type ModelMetrics = {
  evaluation_strategy: string;
  baselines: Record<string, string>; // a name -> value list, e.g. { always_up_accuracy: "31.0%" }
  target_accuracy_goal: string;
  status: string;
};
