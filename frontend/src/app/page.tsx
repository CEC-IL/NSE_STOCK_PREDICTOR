"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  BrainCircuit,
  BriefcaseBusiness,
  Database,
  FileText,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { AppShell } from "@/components/AppShell";
import {
  getMarketHistory,
  getMarketOverview,
  getModelEvaluation,
  getPredictions,
  getSentimentSummary,
  getStocks,
  type MarketHistoryItem,
  type MarketOverview,
  type ModelEvaluationResponse,
  type SentimentSummaryResponse,
  type Stock,
  type StockPrediction,
} from "@/lib/api";
import {
  formatDate,
  formatNumber,
  formatPct,
  signalBadgeClass,
} from "@/lib/format";

export default function Dashboard() {
  const [overview, setOverview] = useState<MarketOverview | null>(null);
  const [history, setHistory] = useState<MarketHistoryItem[]>([]);
  const [stocks, setStocks] = useState<Stock[]>([]);
  const [predictions, setPredictions] = useState<StockPrediction[]>([]);
  const [evaluation, setEvaluation] = useState<ModelEvaluationResponse | null>(
    null
  );
  const [sentiment, setSentiment] = useState<SentimentSummaryResponse | null>(
    null
  );

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadDashboard = async () => {
    setLoading(true);
    setError("");
    try {
      const [
        market,
        marketHistory,
        stockData,
        predData,
        evalData,
        sentData,
      ] = await Promise.all([
        getMarketOverview(),
        getMarketHistory(30),
        getStocks({ limit: 8 }),
        getPredictions({ focus_only: true, limit: 6 }),
        getModelEvaluation(),
        getSentimentSummary(),
      ]);

      setOverview(market);
      setHistory(marketHistory.history);
      setStocks(stockData.results);
      setPredictions(predData.results);
      setEvaluation(evalData);
      setSentiment(sentData);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "An unexpected error occurred"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const [
          market,
          marketHistory,
          stockData,
          predData,
          evalData,
          sentData,
        ] = await Promise.all([
          getMarketOverview(),
          getMarketHistory(30),
          getStocks({ limit: 8 }),
          getPredictions({ focus_only: true, limit: 6 }),
          getModelEvaluation(),
          getSentimentSummary(),
        ]);

        if (cancelled) return;
        setOverview(market);
        setHistory(marketHistory.history);
        setStocks(stockData.results);
        setPredictions(predData.results);
        setEvaluation(evalData);
        setSentiment(sentData);
        setError("");
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : "An unexpected error occurred"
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
  }, []);

  const handleRefresh = () => {
    void loadDashboard();
  };

  const testModels =
    evaluation?.model_comparison.filter(
      (m) =>
        m.split === "Test" &&
        ["5D Direction", "1D Direction", "1D Return", "20D Volatility"].includes(
          m.task
        )
    ) ?? [];

  const summaryCards = [
    {
      title: "Listed Securities",
      value: overview ? formatNumber(overview.instruments_observed, 0) : "—",
      description: `Latest data: ${formatDate(overview?.market_date)}`,
      icon: BriefcaseBusiness,
    },
    {
      title: "Active Instruments",
      value: overview ? formatNumber(overview.active_instruments, 0) : "—",
      description: "With positive recorded volume",
      icon: TrendingUp,
    },
    {
      title: "Average Daily Change",
      value:
        overview?.average_change_pct !== null &&
        overview?.average_change_pct !== undefined
          ? `${formatNumber(overview.average_change_pct)}%`
          : "—",
      description: "Latest available market date",
      icon: Activity,
    },
    {
      title: "Historical Records",
      value: overview ? formatNumber(overview.dataset_records, 0) : "—",
      description: "Standardized records (2007–2025)",
      icon: Database,
    },
  ];

  return (
    <AppShell
      breadcrumb="Workspace / Overview"
      title="Dashboard"
      headerRight={
        <button
          onClick={handleRefresh}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-slate-700 px-3.5 py-2 text-xs text-slate-300 transition hover:border-emerald-400 hover:text-emerald-300 disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      }
    >
      <section className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
        <div>
          <p className="text-sm text-emerald-400">
            Nairobi Securities Exchange · Decision-Support System
          </p>
          <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
            Market Intelligence Dashboard
          </h1>
          <p className="mt-2 text-sm text-slate-400">
            Probabilistic multi-horizon forecasts, TreeSHAP drivers, honest
            baseline comparisons, and NSE corporate announcements.
          </p>
          <p className="mt-1.5 text-xs text-slate-500">
            Latest dataset date: {formatDate(overview?.market_date)} ·
            Forecasts express probabilities &amp; ranges, not deterministic
            target prices.
          </p>
        </div>

        <div className="flex flex-wrap gap-3">
          <Link
            href="/predictions"
            className="inline-flex items-center gap-2 rounded-lg bg-emerald-400 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-300"
          >
            <BrainCircuit size={16} />
            Open Forecast Screener
          </Link>
          <Link
            href="/stocks"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-2.5 text-sm text-slate-200 transition hover:border-emerald-400 hover:text-emerald-300"
          >
            Browse Instruments
          </Link>
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          Could not load all dashboard data: {error}
        </div>
      )}

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {summaryCards.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.title}
              className="rounded-xl border border-slate-800 bg-[#101827] p-5"
            >
              <div className="flex items-center justify-between">
                <p className="text-sm text-slate-400">{card.title}</p>
                <div className="rounded-lg bg-slate-800 p-2 text-emerald-300">
                  <Icon size={19} />
                </div>
              </div>
              <p className="mt-5 text-3xl font-bold tabular-nums">
                {loading ? "..." : card.value}
              </p>
              <p className="mt-2 text-xs text-slate-500">{card.description}</p>
            </div>
          );
        })}
      </section>

      <section className="grid gap-5 xl:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6 xl:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-semibold">Market Overview</h3>
              <p className="mt-1 text-xs text-slate-500">
                Average daily percentage change across recorded instruments
              </p>
            </div>
            <span className="rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-400">
              Historical data · Latest 30 dates
            </span>
          </div>

          <div className="mt-6 h-72">
            {history.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={history}>
                  <defs>
                    <linearGradient
                      id="marketGradient"
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop
                        offset="0%"
                        stopColor="#34d399"
                        stopOpacity={0.3}
                      />
                      <stop
                        offset="95%"
                        stopColor="#34d399"
                        stopOpacity={0}
                      />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke="#253247" strokeDasharray="3 3" />
                  <XAxis
                    dataKey="date"
                    tickFormatter={(value: string) => value.slice(5)}
                    stroke="#64748b"
                    tick={{ fontSize: 11 }}
                  />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} unit="%" />
                  <Tooltip
                    contentStyle={{
                      background: "#101827",
                      border: "1px solid #334155",
                      borderRadius: 8,
                    }}
                    labelStyle={{ color: "#e2e8f0" }}
                    formatter={(value) => [
                      `${formatNumber(Number(value))}%`,
                      "Average change",
                    ]}
                  />
                  <Area
                    type="monotone"
                    dataKey="average_change_pct"
                    stroke="#34d399"
                    strokeWidth={2}
                    fill="url(#marketGradient)"
                    connectNulls
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                {loading
                  ? "Loading market history..."
                  : "No market history available"}
              </div>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-semibold">Liquid Focus Signals (5D)</h3>
              <p className="mt-1 text-xs text-slate-500">
                Calibrated Up probability &amp; Q10–Q90 range
              </p>
            </div>
            <Link
              href="/predictions"
              className="text-xs font-medium text-emerald-300 hover:text-emerald-200"
            >
              All →
            </Link>
          </div>

          <div className="mt-5 space-y-3">
            {predictions.map((item) => (
              <Link
                key={item.code}
                href={`/stocks/${encodeURIComponent(item.code)}`}
                className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-[#0b1220] px-3.5 py-2.5 transition hover:border-emerald-500/40"
              >
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-emerald-300">
                      {item.code}
                    </span>
                    <span
                      className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${signalBadgeClass(
                        item.direction_5d.signal
                      )}`}
                    >
                      {item.direction_5d.signal}
                    </span>
                  </div>
                  <p className="mt-0.5 text-xs text-slate-500">
                    5D Range: {formatPct(item.return_range_5d.q10_return_pct, 1, true)} to{" "}
                    {formatPct(item.return_range_5d.q90_return_pct, 1, true)}
                  </p>
                </div>
                <div className="text-right tabular-nums">
                  <p className="text-sm font-semibold text-slate-100">
                    {item.direction_5d.prob_up.toFixed(1)}% Up
                  </p>
                  <p className="text-[11px] text-slate-500">
                    KSh {formatNumber(item.current_price)}
                  </p>
                </div>
              </Link>
            ))}

            {!loading && predictions.length === 0 && (
              <p className="py-8 text-center text-xs text-slate-500">
                No forecasts available.
              </p>
            )}
          </div>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-semibold">Latest Stock Observations</h3>
            <p className="mt-1 text-xs text-slate-500">
              Click any row to open its full forecast, SHAP drivers &amp; price
              history
            </p>
          </div>
          <Link
            href="/stocks"
            className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:text-emerald-200"
          >
            Full directory <ArrowRight size={14} />
          </Link>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[700px] text-left text-sm">
            <thead className="border-b border-slate-800 text-xs text-slate-500">
              <tr>
                <th className="px-3 py-3 font-medium">Instrument</th>
                <th className="px-3 py-3 font-medium">Code</th>
                <th className="px-3 py-3 text-right font-medium">
                  Price (KSh)
                </th>
                <th className="px-3 py-3 text-right font-medium">Change</th>
                <th className="px-3 py-3 text-right font-medium">Volume</th>
                <th className="px-3 py-3 font-medium">Liquidity</th>
                <th className="px-3 py-3 text-right font-medium">Profile</th>
              </tr>
            </thead>
            <tbody>
              {stocks.map((stock) => (
                <tr
                  key={stock.code}
                  className="border-b border-slate-800/70 last:border-0 transition hover:bg-slate-800/30"
                >
                  <td className="px-3 py-3.5 font-medium text-slate-200">
                    {stock.name}
                  </td>
                  <td className="px-3 py-3.5 font-semibold text-emerald-300">
                    {stock.code}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums">
                    {formatNumber(stock.day_price)}
                  </td>
                  <td
                    className={`px-3 py-3.5 text-right tabular-nums ${
                      (stock.change_pct ?? 0) > 0
                        ? "text-emerald-400"
                        : (stock.change_pct ?? 0) < 0
                          ? "text-red-400"
                          : "text-slate-400"
                    }`}
                  >
                    {stock.change_pct == null
                      ? "—"
                      : `${formatNumber(stock.change_pct)}%`}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-slate-400">
                    {formatNumber(stock.volume, 0)}
                  </td>
                  <td className="px-3 py-3.5">
                    <span className="rounded-md bg-slate-800 px-2 py-1 text-xs text-slate-300">
                      {stock.liquidity_class ??
                        stock.instrument_type ??
                        "Unclassified"}
                    </span>
                  </td>
                  <td className="px-3 py-3.5 text-right">
                    <Link
                      href={`/stocks/${encodeURIComponent(stock.code)}`}
                      className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:text-emerald-200"
                    >
                      Inspect <ArrowRight size={13} />
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-semibold">
              Held-Out Test Evaluation vs Baselines (2023–2025)
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Out-of-sample evaluation on unseen test observations (50,634 rows)
            </p>
          </div>
          <Link
            href="/models"
            className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:text-emerald-200"
          >
            Walk-forward &amp; backtest lab <ArrowRight size={14} />
          </Link>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[680px] text-left text-sm">
            <thead className="border-b border-slate-800 text-xs text-slate-500">
              <tr>
                <th className="px-3 py-3 font-medium">Model</th>
                <th className="px-3 py-3 font-medium">Task</th>
                <th className="px-3 py-3 text-right font-medium">Metric</th>
                <th className="px-3 py-3 text-right font-medium">Baseline</th>
                <th className="px-3 py-3 text-center font-medium">
                  Beats Baseline?
                </th>
              </tr>
            </thead>
            <tbody>
              {testModels.slice(0, 8).map((row, idx) => (
                <tr
                  key={`${row.model}-${row.task}-${idx}`}
                  className="border-b border-slate-800/70 last:border-0"
                >
                  <td className="px-3 py-3 font-medium text-slate-200">
                    {row.model}
                  </td>
                  <td className="px-3 py-3 text-xs text-slate-400">
                    {row.task}
                  </td>
                  <td className="px-3 py-3 text-right tabular-nums">
                    {row.accuracy !== null
                      ? `${(row.accuracy * 100).toFixed(2)}% Acc`
                      : row.mae_pp !== null
                        ? `${row.mae_pp.toFixed(3)} pp MAE`
                        : "—"}
                  </td>
                  <td className="px-3 py-3 text-right text-xs tabular-nums text-slate-400">
                    {row.baseline_metric !== null
                      ? row.accuracy !== null
                        ? `${(row.baseline_metric * 100).toFixed(2)}% (${row.baseline_name})`
                        : `${row.baseline_metric.toFixed(3)} pp (${row.baseline_name})`
                      : "—"}
                  </td>
                  <td className="px-3 py-3 text-center">
                    <span
                      className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                        row.beats_baseline
                          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                          : "border-slate-700 bg-slate-800 text-slate-400"
                      }`}
                    >
                      {row.beats_baseline ? "Yes" : "No"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-slate-800 p-2 text-emerald-300">
              <BrainCircuit size={20} />
            </div>
            <div>
              <h3 className="font-semibold">Explainable Forecasts &amp; Risk</h3>
              <p className="text-xs text-slate-500">
                5D direction, return intervals, 20D volatility &amp; TreeSHAP
              </p>
            </div>
          </div>

          <p className="mt-4 text-sm leading-6 text-slate-400">
            Explore walk-forward validation (2018–2025), 2020 COVID &amp; 2023
            currency shock performance, and simulated NSE strategy returns after
            statutory brokerage costs.
          </p>

          <Link
            href="/models"
            className="mt-5 inline-flex items-center gap-2 text-sm font-medium text-emerald-300 hover:text-emerald-200"
          >
            Open model evaluation lab <ArrowUpRight size={16} />
          </Link>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-3">
            <div className="rounded-lg bg-slate-800 p-2 text-blue-300">
              <FileText size={20} />
            </div>
            <div>
              <h3 className="font-semibold">NSE Announcements &amp; Sentiment</h3>
              <p className="text-xs text-slate-500">
                {sentiment
                  ? `${sentiment.total_announcements} corporate disclosures · ${sentiment.sentiment_counts.Positive ?? 0} positive, ${sentiment.sentiment_counts.Negative ?? 0} negative`
                  : "Corporate disclosures & text sentiment"}
              </p>
            </div>
          </div>

          <p className="mt-4 text-sm leading-6 text-slate-400">
            Review collected NSE filings (financial results, delayed filings,
            takeover exemptions, and profit warnings) or analyze custom Kenyan
            financial headlines in real time.
          </p>

          <div className="mt-5 flex flex-wrap gap-5">
            <Link
              href="/news"
              className="inline-flex items-center gap-1.5 text-sm font-medium text-blue-300 hover:text-blue-200"
            >
              Browse announcements <ArrowUpRight size={16} />
            </Link>
            <Link
              href="/sentiment"
              className="inline-flex items-center gap-1.5 text-sm font-medium text-emerald-300 hover:text-emerald-200"
            >
              Sentiment studio <ArrowUpRight size={16} />
            </Link>
          </div>
        </div>
      </section>
    </AppShell>
  );
}
