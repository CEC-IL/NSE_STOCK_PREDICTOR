// ------------------------------------------------------------------
// Data types
// ------------------------------------------------------------------
// Each type below mirrors a Pydantic schema in
// backend/app/schemas/stock.py. TypeScript uses them to check that we
// only read fields the backend actually sends.
// If you rename a field in the backend, rename it here too.

// One row on the home page table (GET /stocks).
export type StockSummary = {
  symbol: string;
  name: string;
  sector: string;
  latest_price: number;
  change_pct: number; // already a percentage, e.g. 2.37 means +2.37%
  is_liquid: boolean;
};

// One trading day of history (GET /stocks/{symbol}/history).
// "number | null" means the value can be missing, e.g. a 20-day average
// does not exist for the first 19 days of a stock's history.
export type PriceHistoryItem = {
  date: string; // FastAPI sends dates as text: "2025-10-31"
  price: number;
  daily_return: number | null;
  sma_5d: number | null;
  sma_20d: number | null;
  volatility_20d: number | null;
};

// One reason behind a forecast, e.g. "5-day average is above 20-day".
export type FeatureDriver = {
  feature_name: string;
  impact: "bullish" | "bearish" | "neutral";
  description: string;
};

// The forecast for one stock (GET /predictions/{symbol}).
// The values in quotes are the only ones the backend can send, so
// TypeScript will warn us about a typo such as "Up" instead of "UP".
export type Direction = "UP" | "DOWN" | "UNCHANGED";

export type PredictionResponse = {
  symbol: string;
  target_window: string;
  prediction_direction: Direction;
  up_probability: number; // 0–100
  expected_return_range: string; // e.g. "-2.4% to +2.7%"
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
