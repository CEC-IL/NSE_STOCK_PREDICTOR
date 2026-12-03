// Every request to the FastAPI backend goes through here
// since the browser never talks to FastAPI directly, so CORS is not needed

import type {
  StockSummary,
  PriceHistoryItem,
  PredictionResponse,
  ModelMetrics,
} from "@/lib/types";

// Read the backend address from frontend/.env.local, with a fallback
const API_URL = process.env.API_URL ?? "http://127.0.0.1:8000/api/v1";

// One shared helper for all GET requests.
async function getJSON<T>(path: string): Promise<T | null> {
  const response = await fetch(`${API_URL}${path}`);

  if (response.status === 404) {
    return null;
  }

  // Throwing here shows src/app/error.tsx.
  if (!response.ok) {
    throw new Error(`Backend error ${response.status} on ${path}`);
  }

  return response.json();
}

export async function getStocks() {
  return (await getJSON<StockSummary[]>("/stocks")) ?? [];
}

export function getStock(symbol: string) {
  return getJSON<StockSummary>(`/stocks/${symbol}`);
}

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
