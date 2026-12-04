const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export interface HealthResponse {
  status: string;
  backend: string;
  application: string;
}

export interface MarketOverview {
  market_date: string;
  instruments_observed: number;
  active_instruments: number;
  total_recorded_volume: number;
  average_change_pct: number | null;
  historical_start_date: string;
  historical_end_date: string;
  dataset_records: number;
}

export interface MarketHistoryItem {
  date: string;
  instruments_observed: number;
  active_instruments: number;
  total_recorded_volume: number;
  average_change_pct: number | null;
}

export interface Stock {
  date: string;
  code: string;
  name: string;
  day_price: number | null;
  previous: number | null;
  change: number | null;
  change_pct: number | null;
  volume: number | null;
  liquidity_class: string | null;
  instrument_type: string | null;
}

export interface StockHistoryItem {
  date: string;
  code: string;
  day_low?: number | null;
  day_high?: number | null;
  day_price: number | null;
  previous: number | null;
  change: number | null;
  change_pct: number | null;
  volume: number | null;
  adjusted_price: number | null;
}

export interface StockListResponse {
  total: number;
  limit: number;
  offset: number;
  results: Stock[];
}

export interface ModelPerformance {
  evaluation_type: string;
  model_families: number;
  results: {
    model_family: string;
    evaluation_type: string;
    source_file: string;
    metrics: Record<string, string | number | null>[];
  }[];
}

export interface DriverAttribution {
  feature: string;
  label: string;
  value: number | null;
  shap_value: number;
  impact: "positive" | "negative";
}

export interface HorizonRange {
  q10_return_pct: number;
  median_return_pct: number;
  q90_return_pct: number;
  price_low: number | null;
  price_mid: number | null;
  price_high: number | null;
}

export interface DirectionForecast {
  prob_up: number;
  prob_down: number;
  prob_unchanged: number | null;
  predicted_label: string;
  signal: string;
  confidence_pct: number;
  confidence_tier: string;
}

export interface ModelConsensusItem {
  model_name: string;
  model_family: string;
  predicted_direction: string;
  prob_up: number | null;
  predicted_return_pct: number | null;
}

export interface StockPrediction {
  code: string;
  name: string;
  as_of_date: string;
  current_price: number;
  liquidity_class: string | null;
  instrument_type: string | null;
  is_blueprint_focus: boolean;
  liquidity_warning: string | null;
  days_since_previous_observation: number | null;
  trading_activity_rate_20d: number | null;
  direction_5d: DirectionForecast;
  direction_next_obs: DirectionForecast;
  return_range_5d: HorizonRange;
  return_range_20d: HorizonRange;
  volatility_20d_forecast_pct: number;
  historical_volatility_20d_pct: number | null;
  risk_regime: string;
  key_drivers: DriverAttribution[];
  model_consensus: ModelConsensusItem[];
  feature_snapshot: Record<string, number | null>;
  disclaimer: string;
}

export interface PredictionListResponse {
  total: number;
  disclaimer: string;
  results: StockPrediction[];
}

export interface StockBacktestResponse {
  code: string;
  summary: {
    code: string;
    test_observations: number;
    test_5d_observations: number;
    dir_1d_accuracy: number | null;
    dir_1d_unchanged_baseline: number | null;
    dir_5d_accuracy: number | null;
    dir_5d_majority_baseline: number | null;
    range_5d_coverage_80pct: number | null;
  } | null;
  recent_test_observations: {
    date: string;
    code: string;
    day_price: number;
    target_direction_label: string;
    pred_1d_dir: string;
    prob_5d_up: number;
    pred_5d_dir: number;
    target_5d_direction: number | null;
    q5d_low_pct: number;
    q5d_med_pct: number;
    q5d_high_pct: number;
    actual_5d_ret_pct: number | null;
  }[];
}

export interface ModelEvaluationResponse {
  model_comparison: {
    model_family: string;
    model: string;
    split: string;
    task: string;
    n_rows: number;
    accuracy: number | null;
    balanced_accuracy: number | null;
    macro_precision: number | null;
    macro_recall: number | null;
    macro_f1: number | null;
    roc_auc: number | null;
    mae_pp: number | null;
    rmse_pp: number | null;
    r2: number | null;
    coverage_80pct: number | null;
    baseline_name: string;
    baseline_metric: number | null;
    beats_baseline: boolean;
    notes: string;
  }[];
  walk_forward: {
    test_year: number;
    train_rows: number;
    test_rows: number;
    xgb_5d_accuracy: number;
    xgb_5d_balanced_accuracy: number;
    xgb_5d_roc_auc: number;
    majority_baseline_accuracy: number;
    actual_up_rate: number;
    beats_baseline: boolean;
  }[];
  stress_periods: {
    stress_period: string;
    observations: number;
    dir_5d_accuracy: number;
    dir_5d_balanced_accuracy: number;
    dir_5d_roc_auc: number;
    dir_5d_majority_baseline: number;
    range_5d_coverage_80pct: number;
    dir_1d_accuracy: number;
    dir_1d_unchanged_baseline: number;
  }[];
  liquidity_tiers: {
    liquidity_tier: string;
    observations: number;
    unique_stocks: number;
    dir_5d_accuracy: number;
    dir_5d_balanced_accuracy: number;
    dir_5d_roc_auc: number;
    dir_5d_majority_baseline: number;
    range_5d_coverage_80pct: number;
    dir_1d_accuracy: number;
    dir_1d_unchanged_baseline: number;
  }[];
  backtest_summary: {
    strategy: string;
    total_return_pct: number;
    max_drawdown_pct: number;
    period_win_rate_pct: number;
    rebalance_periods: number;
    total_trade_legs: number;
    transaction_cost_assumption: string;
  }[];
  backtest_curve: {
    date: string;
    buy_and_hold_equity: number;
    strategy_gross_equity: number;
    strategy_net_equity: number;
    positions_held: number;
  }[];
  feature_importance_regression: { feature: string; importance: number }[];
  feature_importance_classification: { feature: string; importance: number }[];
  honest_findings: {
    evaluation_date_range?: Record<string, string>;
    where_models_beat_baselines?: string[];
    where_models_do_not_beat_baselines?: string[];
    test_row_count?: number;
    test_models_evaluated?: number;
  };
}

export interface NewsItem {
  id: string;
  year: number | null;
  source: string;
  title: string;
  url: string;
  has_extracted_text: boolean;
  excerpt: string;
  full_text: string | null;
  primary_code: string | null;
  primary_name: string | null;
  tickers: string[];
  category: string;
  sentiment: "Positive" | "Neutral" | "Negative";
  sentiment_score: number;
  confidence: number;
  matched_positive: string[];
  matched_negative: string[];
}

export interface SentimentSummaryResponse {
  total_announcements: number;
  extracted_pdf_count: number;
  sentiment_counts: Record<string, number>;
  category_counts: Record<string, number>;
  ticker_sentiment: {
    code: string;
    mentions: number;
    positive: number;
    neutral: number;
    negative: number;
    avg_score: number;
  }[];
  data_note: string;
}

export interface SentimentAnalyzeResult {
  sentiment: "Positive" | "Neutral" | "Negative";
  score: number;
  confidence: number;
  category: string;
  tickers: string[];
  matched_positive: string[];
  matched_negative: string[];
}

export interface DataSummaryResponse {
  pipeline_audit: {
    raw_annual_files: number;
    raw_records: number;
    exact_duplicates_removed: number;
    anomalous_2017_records_excluded: number;
    blank_rows_removed: number;
    standardized_records: number;
    standardized_columns: number;
    date_range: string;
    market_integrity_flags_retained: number;
  };
  chronological_splits: Record<string, string | number | null>[];
  liquidity_breakdown: { liquidity_class: string; count: number }[];
  instrument_type_breakdown: { instrument_type: string; count: number }[];
  market_integrity_summary: Record<string, string | number | null>[];
  market_integrity_details: Record<string, string | number | null>[];
  feature_dictionary: {
    feature: string;
    feature_group: string | null;
    train_missing_pct: number | null;
    validation_missing_pct: number | null;
    test_missing_pct: number | null;
  }[];
  leakage_safeguards: string[];
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    cache: "no-store",
    ...init,
  });

  if (!response.ok) {
    throw new Error(`API request failed: ${path} (${response.status})`);
  }

  return response.json();
}

export function getApiHealth() {
  return apiFetch<HealthResponse>("/api/health");
}

export function getMarketOverview() {
  return apiFetch<MarketOverview>("/api/market/overview");
}

export function getMarketHistory(limit = 30) {
  return apiFetch<{ count: number; history: MarketHistoryItem[] }>(
    `/api/market/history?limit=${limit}`
  );
}

export interface StockFilters {
  q?: string;
  liquidity_class?: string;
  instrument_type?: string;
  limit?: number;
  offset?: number;
}

export function getStocks(filters: StockFilters = {}) {
  const params = new URLSearchParams();
  if (filters.q) params.set("q", filters.q);
  if (filters.liquidity_class) {
    params.set("liquidity_class", filters.liquidity_class);
  }
  if (filters.instrument_type) {
    params.set("instrument_type", filters.instrument_type);
  }
  params.set("limit", String(filters.limit ?? 20));
  params.set("offset", String(filters.offset ?? 0));
  return apiFetch<StockListResponse>(`/api/stocks?${params.toString()}`);
}

export function getModelPerformance() {
  return apiFetch<ModelPerformance>("/api/models/performance");
}

export function getStock(code: string) {
  return apiFetch<Stock>(`/api/stocks/${encodeURIComponent(code)}`);
}

export function getStockHistory(code: string, limit = 5000) {
  return apiFetch<{
    code: string;
    count: number;
    history: StockHistoryItem[];
  }>(`/api/stocks/${encodeURIComponent(code)}/history?limit=${limit}`);
}

export interface PredictionFilters {
  q?: string;
  liquidity_class?: string;
  signal?: string;
  only_liquid?: boolean;
  focus_only?: boolean;
  limit?: number;
}

export function getPredictions(filters: PredictionFilters = {}) {
  const params = new URLSearchParams();
  if (filters.q) params.set("q", filters.q);
  if (filters.liquidity_class) {
    params.set("liquidity_class", filters.liquidity_class);
  }
  if (filters.signal) params.set("signal", filters.signal);
  if (filters.only_liquid) params.set("only_liquid", "true");
  if (filters.focus_only) params.set("focus_only", "true");
  params.set("limit", String(filters.limit ?? 100));
  return apiFetch<PredictionListResponse>(
    `/api/predictions?${params.toString()}`
  );
}

export function getStockPrediction(code: string) {
  return apiFetch<StockPrediction>(
    `/api/predictions/${encodeURIComponent(code)}`
  );
}

export function getStockBacktest(code: string) {
  return apiFetch<StockBacktestResponse>(
    `/api/predictions/${encodeURIComponent(code)}/backtest`
  );
}

export function getModelEvaluation() {
  return apiFetch<ModelEvaluationResponse>("/api/models/evaluation");
}

export function getNews(filters: {
  code?: string;
  sentiment?: string;
  category?: string;
  q?: string;
  limit?: number;
} = {}) {
  const params = new URLSearchParams();
  if (filters.code) params.set("code", filters.code);
  if (filters.sentiment) params.set("sentiment", filters.sentiment);
  if (filters.category) params.set("category", filters.category);
  if (filters.q) params.set("q", filters.q);
  params.set("limit", String(filters.limit ?? 100));
  return apiFetch<{ total: number; results: NewsItem[] }>(
    `/api/news?${params.toString()}`
  );
}

export function getSentimentSummary() {
  return apiFetch<SentimentSummaryResponse>("/api/sentiment/summary");
}

export function analyzeSentimentText(text: string, title?: string) {
  return apiFetch<SentimentAnalyzeResult>("/api/sentiment/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, title }),
  });
}

export function getDataSummary() {
  return apiFetch<DataSummaryResponse>("/api/data/summary");
}
