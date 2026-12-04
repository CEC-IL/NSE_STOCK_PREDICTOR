"use client";

import { Suspense, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowLeft,
  ArrowUpRight,
  BrainCircuit,
  ExternalLink,
  Newspaper,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { AppShell } from "@/components/AppShell";
import {
  getNews,
  getStock,
  getStockBacktest,
  getStockHistory,
  getStockPrediction,
  type NewsItem,
  type Stock,
  type StockBacktestResponse,
  type StockHistoryItem,
  type StockPrediction,
} from "@/lib/api";
import {
  formatDate,
  formatNumber,
  formatPct,
  riskBadgeClass,
  sentimentBadgeClass,
  signalBadgeClass,
} from "@/lib/format";

type Timeframe = "3M" | "6M" | "1Y" | "3Y" | "ALL";

const TIMEFRAME_LIMIT: Record<Timeframe, number> = {
  "3M": 65,
  "6M": 130,
  "1Y": 252,
  "3Y": 756,
  ALL: 5000,
};

function StockDetailContent() {
  const params = useParams<{ code: string }>();
  const code = decodeURIComponent(params.code || "");

  const [stock, setStock] = useState<Stock | null>(null);
  const [history, setHistory] = useState<StockHistoryItem[]>([]);
  const [prediction, setPrediction] = useState<StockPrediction | null>(null);
  const [backtest, setBacktest] = useState<StockBacktestResponse | null>(null);
  const [news, setNews] = useState<NewsItem[]>([]);
  const [timeframe, setTimeframe] = useState<Timeframe>("1Y");

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadData = async () => {
    if (!code) return;
    setLoading(true);
    setError("");
    try {
      const [stockRes, histRes, predRes, btRes, newsRes] = await Promise.all([
        getStock(code),
        getStockHistory(code, 5000),
        getStockPrediction(code).catch(() => null),
        getStockBacktest(code).catch(() => null),
        getNews({ code, limit: 10 }).catch(() => ({ total: 0, results: [] })),
      ]);

      setStock(stockRes);
      setHistory(histRes.history);
      setPrediction(predRes);
      setBacktest(btRes);
      setNews(newsRes.results);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load instrument profile"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!code) return;
    let cancelled = false;
    async function init() {
      try {
        const [stockRes, histRes, predRes, btRes, newsRes] = await Promise.all([
          getStock(code),
          getStockHistory(code, 5000),
          getStockPrediction(code).catch(() => null),
          getStockBacktest(code).catch(() => null),
          getNews({ code, limit: 10 }).catch(() => ({ total: 0, results: [] })),
        ]);

        if (cancelled) return;
        setStock(stockRes);
        setHistory(histRes.history);
        setPrediction(predRes);
        setBacktest(btRes);
        setNews(newsRes.results);
        setError("");
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load instrument profile"
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void init();
    return () => {
      cancelled = true;
    };
  }, [code]);

  const handleRefresh = () => {
    void loadData();
  };

  const slicedHistory = useMemo(() => {
    const limit = TIMEFRAME_LIMIT[timeframe];
    return history.slice(-limit);
  }, [history, timeframe]);

  const positive = (stock?.change_pct ?? 0) > 0;
  const negative = (stock?.change_pct ?? 0) < 0;

  return (
    <AppShell
      breadcrumb={`Workspace / Stocks / ${code.toUpperCase()}`}
      title={`${code.toUpperCase()} Intelligence Profile`}
      headerRight={
        <div className="flex items-center gap-2">
          <Link
            href="/stocks"
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 transition hover:border-emerald-400 hover:text-emerald-300"
          >
            <ArrowLeft size={14} />
            Directory
          </Link>
          <button
            onClick={handleRefresh}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 transition hover:border-emerald-400 hover:text-emerald-300 disabled:opacity-50"
          >
            <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
            Refresh
          </button>
        </div>
      }
    >
      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Header Banner */}
      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="rounded-md bg-emerald-400/15 px-2.5 py-1 text-sm font-bold text-emerald-300">
                {code.toUpperCase()}
              </span>
              {stock?.liquidity_class && (
                <span className="rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs text-slate-300">
                  {stock.liquidity_class}
                </span>
              )}
              {stock?.instrument_type && (
                <span className="rounded-md border border-slate-800 bg-[#0b1220] px-2.5 py-1 text-xs text-slate-400">
                  {stock.instrument_type}
                </span>
              )}
              {prediction?.is_blueprint_focus && (
                <span className="rounded-md border border-blue-500/30 bg-blue-500/10 px-2.5 py-1 text-xs font-medium text-blue-300">
                  Blueprint Liquid Focus
                </span>
              )}
            </div>

            <h1 className="mt-3 text-2xl font-bold sm:text-3xl">
              {stock?.name || (loading ? "Loading..." : code.toUpperCase())}
            </h1>
            <p className="mt-1 text-xs text-slate-500">
              Latest dataset observation: {formatDate(stock?.date)} ·{" "}
              {history.length.toLocaleString()} historical observations loaded
            </p>
          </div>

          <div className="flex flex-wrap items-baseline gap-6 rounded-xl border border-slate-800 bg-[#0b1220] px-5 py-4">
            <div>
              <p className="text-xs text-slate-500">Last Recorded Price</p>
              <p className="mt-1 text-3xl font-bold tabular-nums">
                KSh {formatNumber(stock?.day_price)}
              </p>
            </div>
            <div>
              <p className="text-xs text-slate-500">1-Obs Change</p>
              <p
                className={`mt-1 inline-flex items-center gap-1 text-lg font-semibold tabular-nums ${
                  positive
                    ? "text-emerald-400"
                    : negative
                      ? "text-red-400"
                      : "text-slate-400"
                }`}
              >
                {positive && <ArrowUpRight size={16} />}
                {negative && <ArrowDownRight size={16} />}
                {stock?.change_pct == null
                  ? "—"
                  : `${formatNumber(stock.change_pct)}%`}
              </p>
            </div>
            <div>
              <p className="text-xs text-slate-500">Volume</p>
              <p className="mt-1 text-lg font-semibold tabular-nums text-slate-300">
                {formatNumber(stock?.volume, 0)}
              </p>
            </div>
          </div>
        </div>

        {prediction?.liquidity_warning && (
          <div className="mt-5 flex items-start gap-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
            <AlertTriangle size={16} className="mt-0.5 shrink-0 text-amber-400" />
            <p>{prediction.liquidity_warning}</p>
          </div>
        )}
      </section>

      {/* Multi-Horizon Forecast Cards */}
      {prediction && (
        <section className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
                5-Day Direction Probability
              </p>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${signalBadgeClass(
                  prediction.direction_5d.signal
                )}`}
              >
                {prediction.direction_5d.signal}
              </span>
            </div>

            <div className="mt-4 flex items-baseline justify-between">
              <p className="text-3xl font-bold tabular-nums text-emerald-300">
                {prediction.direction_5d.prob_up.toFixed(1)}% Up
              </p>
              <p className="text-sm tabular-nums text-slate-400">
                {prediction.direction_5d.prob_down.toFixed(1)}% Down
              </p>
            </div>

            <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-red-500/30">
              <div
                className="h-full bg-emerald-400 transition-all"
                style={{ width: `${prediction.direction_5d.prob_up}%` }}
              />
            </div>

            <p className="mt-3 text-xs text-slate-500">
              Confidence: {prediction.direction_5d.confidence_tier} (
              {prediction.direction_5d.confidence_pct.toFixed(1)}%)
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
              5-Day Expected Return Range (Q10–Q90)
            </p>
            <p className="mt-4 text-2xl font-bold tabular-nums">
              {formatPct(prediction.return_range_5d.q10_return_pct, 2, true)}{" "}
              <span className="text-slate-500 font-normal">to</span>{" "}
              {formatPct(prediction.return_range_5d.q90_return_pct, 2, true)}
            </p>
            <p className="mt-2 text-xs text-slate-400 tabular-nums">
              Median: {formatPct(prediction.return_range_5d.median_return_pct, 2, true)}{" "}
              · Price band: KSh {formatNumber(prediction.return_range_5d.price_low)} –{" "}
              {formatNumber(prediction.return_range_5d.price_high)}
            </p>
            <p className="mt-3 text-[11px] text-slate-500">
              80% empirical quantile band (~83% out-of-sample test coverage)
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
              20-Day Expected Return Range
            </p>
            <p className="mt-4 text-2xl font-bold tabular-nums">
              {formatPct(prediction.return_range_20d.q10_return_pct, 2, true)}{" "}
              <span className="text-slate-500 font-normal">to</span>{" "}
              {formatPct(prediction.return_range_20d.q90_return_pct, 2, true)}
            </p>
            <p className="mt-2 text-xs text-slate-400 tabular-nums">
              Median: {formatPct(prediction.return_range_20d.median_return_pct, 2, true)}{" "}
              · Band: KSh {formatNumber(prediction.return_range_20d.price_low)} –{" "}
              {formatNumber(prediction.return_range_20d.price_high)}
            </p>
            <p className="mt-3 text-[11px] text-slate-500">
              Medium-term uncertainty envelope (~80% test coverage)
            </p>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
                20-Day Volatility Forecast
              </p>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${riskBadgeClass(
                  prediction.risk_regime
                )}`}
              >
                {prediction.risk_regime} Risk
              </span>
            </div>
            <p className="mt-4 text-3xl font-bold tabular-nums">
              {prediction.volatility_20d_forecast_pct.toFixed(2)}%
              <span className="ml-1 text-xs font-normal text-slate-500">
                / day std
              </span>
            </p>
            <p className="mt-2 text-xs text-slate-400 tabular-nums">
              Recent 20d realized vol:{" "}
              {prediction.historical_volatility_20d_pct != null
                ? `${prediction.historical_volatility_20d_pct.toFixed(2)}%`
                : "—"}
            </p>
            <p className="mt-3 text-[11px] text-slate-500">
              20d trading activity:{" "}
              {prediction.trading_activity_rate_20d != null
                ? `${(prediction.trading_activity_rate_20d * 100).toFixed(0)}%`
                : "—"}
            </p>
          </div>
        </section>
      )}

      {/* Historical Price Chart + TreeSHAP Drivers */}
      <section className="grid gap-5 xl:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6 xl:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-semibold">Historical Price Series</h3>
              <p className="mt-1 text-xs text-slate-500">
                Closing / recorded day price (KSh)
              </p>
            </div>

            <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#0b1220] p-1">
              {(["3M", "6M", "1Y", "3Y", "ALL"] as Timeframe[]).map((tf) => (
                <button
                  key={tf}
                  onClick={() => setTimeframe(tf)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                    timeframe === tf
                      ? "bg-emerald-400 text-slate-950"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {tf}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-6 h-80">
            {slicedHistory.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={slicedHistory}>
                  <defs>
                    <linearGradient
                      id="priceGrad"
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop offset="0%" stopColor="#34d399" stopOpacity={0.3} />
                      <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#253247" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="date"
                    stroke="#64748b"
                    tick={{ fontSize: 11 }}
                    minTickGap={35}
                  />
                  <YAxis
                    stroke="#64748b"
                    tick={{ fontSize: 11 }}
                    domain={["auto", "auto"]}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "#101827",
                      border: "1px solid #334155",
                      borderRadius: 8,
                    }}
                    formatter={(val) => [`KSh ${formatNumber(Number(val))}`, "Price"]}
                  />
                  <Area
                    type="monotone"
                    dataKey="day_price"
                    stroke="#34d399"
                    strokeWidth={2}
                    fill="url(#priceGrad)"
                    connectNulls
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                {loading ? "Loading price chart..." : "No price history found."}
              </div>
            )}
          </div>
        </div>

        {/* TreeSHAP Explainability Panel */}
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-2">
            <BrainCircuit size={18} className="text-emerald-300" />
            <h3 className="font-semibold">Key Forecast Drivers (TreeSHAP)</h3>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Log-odds contributions pushing the 5-day direction signal Up (+) or
            Down (-)
          </p>

          {prediction && prediction.key_drivers.length > 0 ? (
            <div className="mt-5 space-y-3">
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={prediction.key_drivers.slice(0, 6)}
                    layout="vertical"
                    margin={{ left: 10, right: 16 }}
                  >
                    <CartesianGrid stroke="#253247" strokeDasharray="3 3" />
                    <XAxis type="number" stroke="#64748b" tick={{ fontSize: 10 }} />
                    <YAxis
                      type="category"
                      dataKey="label"
                      width={135}
                      stroke="#94a3b8"
                      tick={{ fontSize: 10 }}
                    />
                    <ReferenceLine x={0} stroke="#475569" />
                    <Tooltip
                      contentStyle={{
                        background: "#101827",
                        border: "1px solid #334155",
                        borderRadius: 8,
                      }}
                    />
                    <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                      {prediction.key_drivers.slice(0, 6).map((entry, idx) => (
                        <Cell
                          key={entry.feature + idx}
                          fill={entry.shap_value >= 0 ? "#34d399" : "#f87171"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="space-y-1.5 border-t border-slate-800 pt-3">
                {prediction.key_drivers.slice(0, 4).map((d) => (
                  <div
                    key={d.feature}
                    className="flex items-center justify-between text-xs"
                  >
                    <span className="text-slate-300">{d.label}</span>
                    <span
                      className={`tabular-nums font-medium ${
                        d.shap_value >= 0 ? "text-emerald-400" : "text-red-400"
                      }`}
                    >
                      {d.shap_value >= 0 ? "+" : ""}
                      {d.shap_value.toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center text-xs text-slate-500">
              SHAP attribution unavailable for this instrument.
            </div>
          )}
        </div>
      </section>

      {/* Model Consensus & Historical Stock Backtest */}
      <section className="grid gap-5 lg:grid-cols-2">
        {prediction && (
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
            <h3 className="font-semibold">Model Consensus</h3>
            <p className="mt-1 text-xs text-slate-500">
              Agreement across XGBoost, Random Forest &amp; Linear Baselines
            </p>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="border-b border-slate-800 text-xs text-slate-500">
                  <tr>
                    <th className="py-2.5 font-medium">Model</th>
                    <th className="py-2.5 font-medium">Direction</th>
                    <th className="py-2.5 text-right font-medium">P(Up)</th>
                    <th className="py-2.5 text-right font-medium">Exp Return</th>
                  </tr>
                </thead>
                <tbody>
                  {prediction.model_consensus.map((m) => (
                    <tr
                      key={m.model_name}
                      className="border-b border-slate-800/70 last:border-0"
                    >
                      <td className="py-3 font-medium text-slate-200">
                        {m.model_name}
                      </td>
                      <td className="py-3">
                        <span
                          className={`rounded px-2 py-0.5 text-xs font-medium ${
                            m.predicted_direction === "Up"
                              ? "bg-emerald-500/15 text-emerald-300"
                              : m.predicted_direction === "Down"
                                ? "bg-red-500/15 text-red-300"
                                : "bg-slate-800 text-slate-300"
                          }`}
                        >
                          {m.predicted_direction}
                        </span>
                      </td>
                      <td className="py-3 text-right tabular-nums text-slate-300">
                        {m.prob_up != null ? `${m.prob_up.toFixed(1)}%` : "—"}
                      </td>
                      <td className="py-3 text-right tabular-nums text-slate-400">
                        {m.predicted_return_pct != null
                          ? formatPct(m.predicted_return_pct, 2, true)
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-semibold">
                Out-of-Sample Test Performance (2023–2025)
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                Honest historical accuracy &amp; 5D range coverage on unseen
                data
              </p>
            </div>
            <TrendingUp size={18} className="text-emerald-300" />
          </div>

          {backtest?.summary ? (
            <div className="mt-5 space-y-5">
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-lg border border-slate-800 bg-[#0b1220] p-3">
                  <p className="text-[11px] text-slate-500">5D Dir Accuracy</p>
                  <p className="mt-1 text-lg font-bold tabular-nums text-emerald-300">
                    {backtest.summary.dir_5d_accuracy != null
                      ? `${(backtest.summary.dir_5d_accuracy * 100).toFixed(1)}%`
                      : "—"}
                  </p>
                  <p className="text-[10px] text-slate-500">
                    vs{" "}
                    {backtest.summary.dir_5d_majority_baseline != null
                      ? `${(backtest.summary.dir_5d_majority_baseline * 100).toFixed(1)}%`
                      : "—"}{" "}
                    maj
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800 bg-[#0b1220] p-3">
                  <p className="text-[11px] text-slate-500">80% Band Coverage</p>
                  <p className="mt-1 text-lg font-bold tabular-nums text-blue-300">
                    {backtest.summary.range_5d_coverage_80pct != null
                      ? `${(backtest.summary.range_5d_coverage_80pct * 100).toFixed(1)}%`
                      : "—"}
                  </p>
                  <p className="text-[10px] text-slate-500">
                    Target ~80%
                  </p>
                </div>

                <div className="rounded-lg border border-slate-800 bg-[#0b1220] p-3">
                  <p className="text-[11px] text-slate-500">Test Sessions</p>
                  <p className="mt-1 text-lg font-bold tabular-nums">
                    {formatNumber(backtest.summary.test_observations, 0)}
                  </p>
                  <p className="text-[10px] text-slate-500">2023–2025</p>
                </div>
              </div>

              {backtest.recent_test_observations.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-800 text-slate-500">
                      <tr>
                        <th className="py-2 font-medium">Date</th>
                        <th className="py-2 font-medium">Pred 5D</th>
                        <th className="py-2 text-right font-medium">
                          Pred Band
                        </th>
                        <th className="py-2 text-right font-medium">
                          Actual 5D
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {backtest.recent_test_observations
                        .slice(-6)
                        .reverse()
                        .map((obs) => (
                          <tr
                            key={obs.date}
                            className="border-b border-slate-800/60 last:border-0"
                          >
                            <td className="py-2 text-slate-300">{obs.date}</td>
                            <td className="py-2">
                              {obs.prob_5d_up
                                ? `${(obs.prob_5d_up * 100).toFixed(0)}% Up`
                                : "—"}
                            </td>
                            <td className="py-2 text-right tabular-nums text-slate-400">
                              {obs.q5d_low_pct.toFixed(1)}% to{" "}
                              {obs.q5d_high_pct.toFixed(1)}%
                            </td>
                            <td
                              className={`py-2 text-right tabular-nums font-medium ${
                                (obs.actual_5d_ret_pct ?? 0) > 0
                                  ? "text-emerald-400"
                                  : (obs.actual_5d_ret_pct ?? 0) < 0
                                    ? "text-red-400"
                                    : "text-slate-400"
                              }`}
                            >
                              {obs.actual_5d_ret_pct != null
                                ? formatPct(obs.actual_5d_ret_pct, 2, true)
                                : "—"}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ) : (
            <div className="flex h-48 items-center justify-center text-xs text-slate-500">
              No out-of-sample test records found for this instrument.
            </div>
          )}
        </div>
      </section>

      {/* Related Corporate Announcements */}
      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Newspaper size={18} className="text-blue-300" />
            <h3 className="font-semibold">
              Corporate Announcements &amp; Sentiment
            </h3>
          </div>
          <Link
            href="/news"
            className="text-xs font-medium text-blue-300 hover:text-blue-200"
          >
            All announcements →
          </Link>
        </div>

        {news.length > 0 ? (
          <div className="mt-4 grid gap-3 md:grid-cols-2">
            {news.map((item) => (
              <div
                key={item.id}
                className="rounded-lg border border-slate-800 bg-[#0b1220] p-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                    {item.category}
                  </span>
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${sentimentBadgeClass(
                      item.sentiment
                    )}`}
                  >
                    {item.sentiment} ({item.sentiment_score >= 0 ? "+" : ""}
                    {item.sentiment_score})
                  </span>
                </div>
                <p className="mt-2.5 text-sm font-medium text-slate-200">
                  {item.title}
                </p>
                <p className="mt-1.5 text-xs text-slate-500">{item.excerpt}</p>
                {item.url && (
                  <a
                    href={item.url}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-3 inline-flex items-center gap-1 text-xs text-emerald-300 hover:text-emerald-200"
                  >
                    Official NSE filing <ExternalLink size={12} />
                  </a>
                )}
              </div>
            ))}
          </div>
        ) : (
          <p className="mt-4 text-xs text-slate-500">
            No announcements matched {code.toUpperCase()} in the current archive.
          </p>
        )}

        <div className="mt-6 flex items-start gap-2 rounded-lg border border-slate-800 bg-[#0b1220] p-3.5 text-xs text-slate-400">
          <ShieldAlert size={15} className="mt-0.5 shrink-0 text-amber-400" />
          <p>{prediction?.disclaimer}</p>
        </div>
      </section>
    </AppShell>
  );
}

export default function StockDetailPage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-[#080d18] text-sm text-slate-400">
          Loading instrument intelligence profile...
        </div>
      }
    >
      <StockDetailContent />
    </Suspense>
  );
}
