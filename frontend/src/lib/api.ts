// ------------------------------------------------------------------
// API helpers – every request to the FastAPI backend goes through here
// ------------------------------------------------------------------
// These functions run on the Next.js server (inside Server Components),
// not in the browser. That means:
//   - the browser never talks to FastAPI directly, so CORS is not needed
//   - API_URL can stay private (no NEXT_PUBLIC_ prefix)

import type {
  StockSummary,
  PriceHistoryItem,
  PredictionResponse,
  ModelMetrics,
} from "@/lib/types";

// Read the backend address from frontend/.env.local, with a fallback
// so the app still works if that file is missing.
const API_URL = process.env.API_URL ?? "http://127.0.0.1:8000/api/v1";

// One shared helper for all GET requests.
// <T> is a "generic": the caller says what type of data to expect,
// e.g. getJSON<StockSummary[]>("/stocks").
// It returns null on 404 so pages can show a "not found" message.
async function getJSON<T>(path: string): Promise<T | null> {
  const response = await fetch(`${API_URL}${path}`);

  if (response.status === 404) {
    return null;
  }

  // fetch() does not throw on 500 errors, so we check ourselves.
  // Throwing here makes Next.js show src/app/error.tsx.
  if (!response.ok) {
    throw new Error(`Backend error ${response.status} on ${path}`);
  }

  return response.json();
}

// All liquid stocks with their latest price.
export async function getStocks() {
  return (await getJSON<StockSummary[]>("/stocks")) ?? [];
}

// One stock, or null if the symbol does not exist.
export function getStock(symbol: string) {
  return getJSON<StockSummary>(`/stocks/${symbol}`);
}

// The last `days` trading days, oldest first (ready for a chart).
export async function getHistory(symbol: string, days = 120) {
  return (
    (await getJSON<PriceHistoryItem[]>(
      `/stocks/${symbol}/history?limit=${days}`
    )) ?? []
  );
}

// The 5-day forecast for one stock.
export function getPrediction(symbol: string) {
  return getJSON<PredictionResponse>(`/predictions/${symbol}`);
}

// How the model is evaluated against simple baselines.
export function getModelMetrics() {
  return getJSON<ModelMetrics>("/predictions/metrics/summary");
}
