"use client";

import { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { AppShell } from "@/components/AppShell";
import {
  getModelEvaluation,
  type ModelEvaluationResponse,
} from "@/lib/api";

export default function ModelsPage() {
  const [data, setData] = useState<ModelEvaluationResponse | null>(null);
  const [split, setSplit] = useState<"Test" | "Validation">("Test");
  const [taskFilter, setTaskFilter] = useState<string>("All");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadData = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await getModelEvaluation();
      setData(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load evaluation data"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const res = await getModelEvaluation();
        if (!cancelled) {
          setData(res);
          setError("");
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load evaluation data"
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
    void loadData();
  };

  const tasks = useMemo(() => {
    const all = data?.model_comparison.map((r) => r.task) ?? [];
    return ["All", ...Array.from(new Set(all))];
  }, [data]);

  const filteredModels = useMemo(() => {
    if (!data) return [];
    return data.model_comparison.filter(
      (r) =>
        r.split === split &&
        (taskFilter === "All" || r.task === taskFilter)
    );
  }, [data, split, taskFilter]);

  const walkForwardChart = useMemo(
    () =>
      (data?.walk_forward ?? []).map((w) => ({
        year: String(w.test_year),
        "XGBoost 5D Acc (%)": Number((w.xgb_5d_accuracy * 100).toFixed(2)),
        "Majority Baseline (%)": Number(
          (w.majority_baseline_accuracy * 100).toFixed(2)
        ),
        "ROC AUC (%)": Number((w.xgb_5d_roc_auc * 100).toFixed(2)),
      })),
    [data]
  );

  return (
    <AppShell
      breadcrumb="Workspace / Model Performance"
      title="Evaluation & Backtest Lab"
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
      <section>
        <p className="text-sm text-emerald-400">
          Time-Split Evaluation · No Future Leakage
        </p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
          Model Benchmarks, Walk-Forward &amp; Strategy Backtest
        </h1>
        <p className="mt-2 text-sm text-slate-400">
          Honest out-of-sample comparison against naive baselines, expanding
          walk-forward testing (2018–2025), 2020/2023 stress periods, and
          transaction-cost-adjusted trading simulation.
        </p>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Honest Findings */}
      {data?.honest_findings && (
        <section className="grid gap-5 lg:grid-cols-2">
          <div className="rounded-xl border border-emerald-500/25 bg-emerald-500/5 p-6">
            <div className="flex items-center gap-2 text-emerald-300">
              <CheckCircle2 size={18} />
              <h3 className="font-semibold">Where Models Beat Baselines</h3>
            </div>
            <ul className="mt-3 space-y-2 text-xs leading-5 text-slate-300">
              {(data.honest_findings.where_models_beat_baselines ?? []).map(
                (item, idx) => (
                  <li key={idx}>• {item}</li>
                )
              )}
            </ul>
          </div>

          <div className="rounded-xl border border-amber-500/25 bg-amber-500/5 p-6">
            <div className="flex items-center gap-2 text-amber-300">
              <AlertCircle size={18} />
              <h3 className="font-semibold">
                Where Models Do NOT Beat Baselines
              </h3>
            </div>
            <ul className="mt-3 space-y-2 text-xs leading-5 text-slate-300">
              {(
                data.honest_findings.where_models_do_not_beat_baselines ?? []
              ).map((item, idx) => (
                <li key={idx}>• {item}</li>
              ))}
            </ul>
          </div>
        </section>
      )}

      {/* Model Comparison Table */}
      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="font-semibold">Model vs Baseline Comparison</h3>
            <p className="mt-1 text-xs text-slate-500">
              Train: 2007–2020 · Validation: 2020–2022 · Held-Out Test:
              2022–2025
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex rounded-lg border border-slate-800 bg-[#0b1220] p-1 text-xs">
              {(["Test", "Validation"] as const).map((s) => (
                <button
                  key={s}
                  onClick={() => setSplit(s)}
                  className={`rounded-md px-3 py-1.5 font-medium transition ${
                    split === s
                      ? "bg-emerald-400 text-slate-950"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {s === "Test" ? "Held-Out Test (2023–2025)" : "Validation (2020–2022)"}
                </button>
              ))}
            </div>

            <select
              value={taskFilter}
              onChange={(e) => setTaskFilter(e.target.value)}
              className="rounded-lg border border-slate-700 bg-[#0b1220] px-3 py-2 text-xs text-slate-300 outline-none focus:border-emerald-400"
            >
              {tasks.map((t) => (
                <option key={t} value={t}>
                  {t === "All" ? "All Tasks" : t}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[920px] text-left text-sm">
            <thead className="border-b border-slate-800 text-xs text-slate-500">
              <tr>
                <th className="px-3 py-3 font-medium">Model</th>
                <th className="px-3 py-3 font-medium">Task</th>
                <th className="px-3 py-3 text-right font-medium">
                  Accuracy / MAE
                </th>
                <th className="px-3 py-3 text-right font-medium">
                  Bal Acc / RMSE
                </th>
                <th className="px-3 py-3 text-right font-medium">
                  AUC / R² / Cov
                </th>
                <th className="px-3 py-3 text-right font-medium">Baseline</th>
                <th className="px-3 py-3 text-center font-medium">
                  Beats Baseline?
                </th>
              </tr>
            </thead>
            <tbody>
              {filteredModels.map((row, idx) => (
                <tr
                  key={`${row.model}-${row.task}-${idx}`}
                  className="border-b border-slate-800/70 last:border-0"
                >
                  <td className="px-3 py-3.5">
                    <p className="font-medium text-slate-200">{row.model}</p>
                    <p className="text-[11px] capitalize text-slate-500">
                      {row.model_family.replace("_", " ")}
                    </p>
                  </td>
                  <td className="px-3 py-3.5 text-xs text-slate-300">
                    {row.task}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums">
                    {row.accuracy !== null
                      ? `${(row.accuracy * 100).toFixed(2)}%`
                      : row.mae_pp !== null
                        ? `${row.mae_pp.toFixed(3)} pp`
                        : "—"}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-slate-400">
                    {row.balanced_accuracy !== null
                      ? `${(row.balanced_accuracy * 100).toFixed(2)}%`
                      : row.rmse_pp !== null
                        ? `${row.rmse_pp.toFixed(3)} pp`
                        : "—"}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-slate-300">
                    {row.roc_auc !== null
                      ? `AUC ${row.roc_auc.toFixed(3)}`
                      : row.coverage_80pct !== null
                        ? `Cov ${(row.coverage_80pct * 100).toFixed(1)}%`
                        : row.r2 !== null
                          ? `R² ${row.r2.toFixed(4)}`
                          : "—"}
                  </td>
                  <td className="px-3 py-3.5 text-right text-xs tabular-nums text-slate-400">
                    {row.baseline_metric !== null
                      ? row.accuracy !== null
                        ? `${(row.baseline_metric * 100).toFixed(2)}% (${row.baseline_name})`
                        : `${row.baseline_metric.toFixed(3)} pp (${row.baseline_name})`
                      : "—"}
                  </td>
                  <td className="px-3 py-3.5 text-center">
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

      {/* Walk-Forward & Strategy Backtest */}
      <section className="grid gap-5 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-2">
            <BarChart3 size={18} className="text-emerald-300" />
            <h3 className="font-semibold">
              Expanding Walk-Forward Validation (2018–2025)
            </h3>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            5-Day Direction XGBoost retrained prior to each calendar year vs
            naive majority baseline
          </p>

          <div className="mt-5 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={walkForwardChart}>
                <CartesianGrid stroke="#253247" strokeDasharray="3 3" />
                <XAxis dataKey="year" stroke="#64748b" tick={{ fontSize: 11 }} />
                <YAxis
                  stroke="#64748b"
                  tick={{ fontSize: 11 }}
                  domain={[40, 85]}
                  unit="%"
                />
                <Tooltip
                  contentStyle={{
                    background: "#101827",
                    border: "1px solid #334155",
                    borderRadius: 8,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="XGBoost 5D Acc (%)" fill="#34d399" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Majority Baseline (%)" fill="#64748b" radius={[4, 4, 0, 0]} />
                <Bar dataKey="ROC AUC (%)" fill="#60a5fa" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-2">
            <TrendingUp size={18} className="text-blue-300" />
            <h3 className="font-semibold">
              Simulated 5-Day Strategy Backtest (Test 2023–2025, Top 15 Liquid)
            </h3>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Comparing Buy &amp; Hold vs 5D Signal Gross vs Net after 3.5%
            round-trip NSE transaction costs
          </p>

          <div className="mt-5 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data?.backtest_curve ?? []}>
                <CartesianGrid stroke="#253247" strokeDasharray="3 3" />
                <XAxis
                  dataKey="date"
                  stroke="#64748b"
                  tick={{ fontSize: 10 }}
                  minTickGap={30}
                />
                <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    background: "#101827",
                    border: "1px solid #334155",
                    borderRadius: 8,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="strategy_gross_equity"
                  name="Signal Strategy (Gross)"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="buy_and_hold_equity"
                  name="Buy & Hold (Top 15)"
                  stroke="#60a5fa"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="strategy_net_equity"
                  name="Signal Net (After 3.5% Cost)"
                  stroke="#f87171"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Backtest Summary Table + Stress Periods & Liquidity */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <h3 className="font-semibold">Strategy Backtest Metrics (2023–2025)</h3>
          <p className="mt-1 text-xs text-slate-500">
            Demonstrates why high-turnover short-term trading fails under NSE
            fees while gross ranking adds screening value
          </p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-500">
                <tr>
                  <th className="py-2.5 font-medium">Strategy</th>
                  <th className="py-2.5 text-right font-medium">Return</th>
                  <th className="py-2.5 text-right font-medium">Max DD</th>
                  <th className="py-2.5 text-right font-medium">Win Rate</th>
                  <th className="py-2.5 text-right font-medium">Cost</th>
                </tr>
              </thead>
              <tbody>
                {(data?.backtest_summary ?? []).map((b) => (
                  <tr
                    key={b.strategy}
                    className="border-b border-slate-800/70 last:border-0"
                  >
                    <td className="py-3 font-medium text-slate-200">
                      {b.strategy}
                    </td>
                    <td
                      className={`py-3 text-right font-semibold tabular-nums ${
                        b.total_return_pct >= 0
                          ? "text-emerald-400"
                          : "text-red-400"
                      }`}
                    >
                      {b.total_return_pct >= 0 ? "+" : ""}
                      {b.total_return_pct.toFixed(1)}%
                    </td>
                    <td className="py-3 text-right tabular-nums text-red-300">
                      {b.max_drawdown_pct.toFixed(1)}%
                    </td>
                    <td className="py-3 text-right tabular-nums text-slate-300">
                      {b.period_win_rate_pct.toFixed(1)}%
                    </td>
                    <td className="py-3 text-right text-slate-400">
                      {b.transaction_cost_assumption}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <h3 className="font-semibold">
            Stress Regimes &amp; Liquidity Tier Breakdown
          </h3>
          <p className="mt-1 text-xs text-slate-500">
            Performance during 2020 COVID shock, 2023 currency pressure, and
            Liquid vs Illiquid counters
          </p>

          <div className="mt-4 space-y-4">
            <div>
              <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Stress Periods
              </p>
              <div className="space-y-2">
                {(data?.stress_periods ?? []).map((s) => (
                  <div
                    key={s.stress_period}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#0b1220] px-3.5 py-2.5 text-xs"
                  >
                    <div>
                      <p className="font-medium text-slate-200">
                        {s.stress_period}
                      </p>
                      <p className="text-slate-500">
                        {s.observations.toLocaleString()} obs · 80% Range Cov:{" "}
                        {(s.range_5d_coverage_80pct * 100).toFixed(1)}%
                      </p>
                    </div>
                    <div className="text-right tabular-nums">
                      <p className="text-emerald-300">
                        5D Acc {(s.dir_5d_accuracy * 100).toFixed(1)}% (AUC{" "}
                        {s.dir_5d_roc_auc.toFixed(3)})
                      </p>
                      <p className="text-slate-500">
                        1D Acc {(s.dir_1d_accuracy * 100).toFixed(1)}% vs{" "}
                        {(s.dir_1d_unchanged_baseline * 100).toFixed(1)}% base
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Liquidity Tiers (Test 2023–2025)
              </p>
              <div className="space-y-2">
                {(data?.liquidity_tiers ?? []).map((l) => (
                  <div
                    key={l.liquidity_tier}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#0b1220] px-3.5 py-2.5 text-xs"
                  >
                    <div>
                      <p className="font-medium text-slate-200">
                        {l.liquidity_tier} ({l.unique_stocks} stocks)
                      </p>
                      <p className="text-slate-500">
                        {l.observations.toLocaleString()} obs · 80% Range Cov:{" "}
                        {(l.range_5d_coverage_80pct * 100).toFixed(1)}%
                      </p>
                    </div>
                    <div className="text-right tabular-nums">
                      <p className="text-emerald-300">
                        5D Acc {(l.dir_5d_accuracy * 100).toFixed(1)}% vs{" "}
                        {(l.dir_5d_majority_baseline * 100).toFixed(1)}% maj
                      </p>
                      <p className="text-slate-500">
                        AUC {l.dir_5d_roc_auc.toFixed(3)} · Unchanged rate{" "}
                        {(l.dir_1d_unchanged_baseline * 100).toFixed(1)}%
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>
    </AppShell>
  );
}
