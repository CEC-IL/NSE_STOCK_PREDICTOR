"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  BrainCircuit,
  Filter,
  RefreshCw,
  Search,
} from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { getPredictions, type StockPrediction } from "@/lib/api";
import {
  formatNumber,
  formatPct,
  riskBadgeClass,
  signalBadgeClass,
} from "@/lib/format";

export default function PredictionsPage() {
  const [items, setItems] = useState<StockPrediction[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [search, setSearch] = useState("");
  const [signalFilter, setSignalFilter] = useState("");
  const [onlyLiquid, setOnlyLiquid] = useState(true);
  const [focusOnly, setFocusOnly] = useState(false);

  const loadPredictions = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await getPredictions({
        only_liquid: onlyLiquid,
        focus_only: focusOnly,
        signal: signalFilter || undefined,
        q: search.trim() || undefined,
        limit: 120,
      });
      setItems(res.results);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load predictions"
      );
    } finally {
      setLoading(false);
    }
  }, [onlyLiquid, focusOnly, signalFilter, search]);

  useEffect(() => {
    const t = setTimeout(() => {
      void loadPredictions();
    }, search ? 250 : 0);
    return () => clearTimeout(t);
  }, [loadPredictions, search]);

  const counts = useMemo(() => {
    let bullish = 0;
    let neutral = 0;
    let bearish = 0;
    for (const item of items) {
      if (item.direction_5d.signal.includes("Bullish")) bullish++;
      else if (item.direction_5d.signal.includes("Bearish")) bearish++;
      else neutral++;
    }
    return { bullish, neutral, bearish };
  }, [items]);

  return (
    <AppShell
      breadcrumb="Workspace / Predictions"
      title="Forecast Screener"
      headerRight={
        <button
          onClick={() => void loadPredictions()}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-slate-700 px-3.5 py-2 text-xs text-slate-300 transition hover:border-emerald-400 hover:text-emerald-300 disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      }
    >
      <section>
        <p className="text-sm text-emerald-400">
          Multi-Horizon XGBoost + Quantile Intervals + TreeSHAP
        </p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
          Probabilistic Watchlist &amp; Signals
        </h1>
        <p className="mt-2 text-sm text-slate-400">
          5-trading-day direction probabilities, 5D/20D return uncertainty
          ranges (Q10–Q90), 20-day volatility risk regimes, and top SHAP drivers.
        </p>
      </section>

      <section className="grid gap-4 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <p className="text-xs text-slate-400">Instruments Screened</p>
          <p className="mt-3 text-3xl font-bold tabular-nums">
            {loading ? "..." : items.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {onlyLiquid ? "Liquid tier active" : "All listed tiers"}
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <p className="text-xs text-slate-400">Bullish Watch (≥55% Up)</p>
          <p className="mt-3 text-3xl font-bold tabular-nums text-emerald-400">
            {loading ? "..." : counts.bullish}
          </p>
          <p className="mt-1 text-xs text-slate-500">5-day upward bias</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <p className="text-xs text-slate-400">Neutral / Hold</p>
          <p className="mt-3 text-3xl font-bold tabular-nums text-amber-300">
            {loading ? "..." : counts.neutral}
          </p>
          <p className="mt-1 text-xs text-slate-500">Balanced odds</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <p className="text-xs text-slate-400">Bearish Caution (≥55% Down)</p>
          <p className="mt-3 text-3xl font-bold tabular-nums text-red-400">
            {loading ? "..." : counts.bearish}
          </p>
          <p className="mt-1 text-xs text-slate-500">5-day downward pressure</p>
        </div>
      </section>

      {/* Filters */}
      <section className="rounded-xl border border-slate-800 bg-[#101827] p-5">
        <div className="flex flex-wrap items-center gap-4">
          <div className="relative min-w-[220px] flex-1">
            <Search
              size={16}
              className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500"
            />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter by ticker or company..."
              className="w-full rounded-lg border border-slate-700 bg-[#0b1220] py-2.5 pl-10 pr-3 text-sm outline-none focus:border-emerald-400"
            />
          </div>

          <div className="flex items-center gap-2">
            <Filter size={15} className="text-slate-400" />
            <select
              value={signalFilter}
              onChange={(e) => setSignalFilter(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#0b1220] px-3 py-2.5 text-sm text-slate-300 outline-none focus:border-emerald-400"
            >
              <option value="">All Signals</option>
              <option value="Bullish Watch">Bullish Watch</option>
              <option value="Neutral / Hold">Neutral / Hold</option>
              <option value="Bearish Caution">Bearish Caution</option>
            </select>
          </div>

          <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-800 bg-[#0b1220] px-3 py-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={onlyLiquid}
              onChange={(e) => setOnlyLiquid(e.target.checked)}
              className="accent-emerald-400"
            />
            Liquid Stocks Only
          </label>

          <label className="flex cursor-pointer items-center gap-2 rounded-lg border border-slate-800 bg-[#0b1220] px-3 py-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={focusOnly}
              onChange={(e) => setFocusOnly(e.target.checked)}
              className="accent-emerald-400"
            />
            Blueprint Focus (Top 15 + Indices)
          </label>
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      <section className="overflow-hidden rounded-xl border border-slate-800 bg-[#101827]">
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <div className="flex items-center gap-2">
            <BrainCircuit size={18} className="text-emerald-300" />
            <h3 className="font-semibold">Latest Multi-Horizon Forecasts</h3>
          </div>
          <span className="text-xs text-slate-500">
            As of latest available observation per ticker
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[1150px] text-left text-sm">
            <thead className="border-b border-slate-800 bg-[#0b1220] text-xs text-slate-500">
              <tr>
                <th className="px-5 py-3.5 font-medium">Stock</th>
                <th className="px-4 py-3.5 text-right font-medium">
                  Price (KSh)
                </th>
                <th className="px-4 py-3.5 font-medium">5D Direction Odds</th>
                <th className="px-4 py-3.5 font-medium">Signal</th>
                <th className="px-4 py-3.5 text-right font-medium">
                  5D Return Range
                </th>
                <th className="px-4 py-3.5 text-right font-medium">
                  20D Return Range
                </th>
                <th className="px-4 py-3.5 font-medium">20D Risk Regime</th>
                <th className="px-4 py-3.5 font-medium">Top SHAP Driver</th>
                <th className="px-5 py-3.5 text-right font-medium">Inspect</th>
              </tr>
            </thead>
            <tbody>
              {items.map((p) => {
                const topDriver = p.key_drivers[0];
                return (
                  <tr
                    key={p.code}
                    className="border-b border-slate-800/70 last:border-0 transition hover:bg-slate-800/30"
                  >
                    <td className="px-5 py-4">
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-emerald-300">
                          {p.code}
                        </span>
                        {p.liquidity_warning && (
                          <span title={p.liquidity_warning}>
                            <AlertTriangle
                              size={14}
                              className="text-amber-400"
                            />
                          </span>
                        )}
                      </div>
                      <p className="mt-0.5 max-w-[180px] truncate text-xs text-slate-400">
                        {p.name}
                      </p>
                    </td>

                    <td className="px-4 py-4 text-right tabular-nums">
                      <p>{formatNumber(p.current_price)}</p>
                      <p className="text-[11px] text-slate-500">{p.as_of_date}</p>
                    </td>

                    <td className="px-4 py-4">
                      <div className="w-36">
                        <div className="flex justify-between text-xs tabular-nums">
                          <span className="text-emerald-300">
                            {p.direction_5d.prob_up.toFixed(1)}% Up
                          </span>
                          <span className="text-slate-500">
                            {p.direction_5d.prob_down.toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-red-500/30">
                          <div
                            className="h-full bg-emerald-400"
                            style={{ width: `${p.direction_5d.prob_up}%` }}
                          />
                        </div>
                      </div>
                    </td>

                    <td className="px-4 py-4">
                      <span
                        className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-medium ${signalBadgeClass(
                          p.direction_5d.signal
                        )}`}
                      >
                        {p.direction_5d.signal}
                      </span>
                    </td>

                    <td className="px-4 py-4 text-right tabular-nums">
                      <p className="text-xs font-medium text-slate-200">
                        {formatPct(p.return_range_5d.q10_return_pct, 1, true)}{" "}
                        to{" "}
                        {formatPct(p.return_range_5d.q90_return_pct, 1, true)}
                      </p>
                      <p className="text-[11px] text-slate-500">
                        Med {formatPct(p.return_range_5d.median_return_pct, 2, true)}
                      </p>
                    </td>

                    <td className="px-4 py-4 text-right tabular-nums">
                      <p className="text-xs font-medium text-slate-200">
                        {formatPct(p.return_range_20d.q10_return_pct, 1, true)}{" "}
                        to{" "}
                        {formatPct(p.return_range_20d.q90_return_pct, 1, true)}
                      </p>
                      <p className="text-[11px] text-slate-500">
                        Med {formatPct(p.return_range_20d.median_return_pct, 2, true)}
                      </p>
                    </td>

                    <td className="px-4 py-4">
                      <span
                        className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-medium ${riskBadgeClass(
                          p.risk_regime
                        )}`}
                      >
                        {p.risk_regime} ({p.volatility_20d_forecast_pct.toFixed(2)}%)
                      </span>
                    </td>

                    <td className="px-4 py-4 text-xs">
                      {topDriver ? (
                        <div>
                          <p className="text-slate-300">{topDriver.label}</p>
                          <p
                            className={`tabular-nums ${
                              topDriver.shap_value >= 0
                                ? "text-emerald-400"
                                : "text-red-400"
                            }`}
                          >
                            SHAP {topDriver.shap_value >= 0 ? "+" : ""}
                            {topDriver.shap_value.toFixed(3)}
                          </p>
                        </div>
                      ) : (
                        "—"
                      )}
                    </td>

                    <td className="px-5 py-4 text-right">
                      <Link
                        href={`/stocks/${encodeURIComponent(p.code)}`}
                        className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:text-emerald-200"
                      >
                        Analyze <ArrowRight size={13} />
                      </Link>
                    </td>
                  </tr>
                );
              })}

              {!loading && items.length === 0 && (
                <tr>
                  <td
                    colSpan={9}
                    className="px-5 py-12 text-center text-sm text-slate-500"
                  >
                    No forecasts match your current filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </AppShell>
  );
}
