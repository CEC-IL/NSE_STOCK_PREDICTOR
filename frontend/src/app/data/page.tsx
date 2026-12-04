"use client";

import { useEffect, useState } from "react";
import { CheckCircle2, Database, RefreshCw, ShieldCheck } from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { getDataSummary, type DataSummaryResponse } from "@/lib/api";
import { formatNumber } from "@/lib/format";

export default function DataManagementPage() {
  const [data, setData] = useState<DataSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadData = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await getDataSummary();
      setData(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load pipeline summary"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const res = await getDataSummary();
        if (!cancelled) {
          setData(res);
          setError("");
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load pipeline summary"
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

  const audit = data?.pipeline_audit;

  return (
    <AppShell
      breadcrumb="Workspace / Data Management"
      title="Data Pipeline & Audit"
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
          Reproducible Cleaning, Validation &amp; Leakage-Free Feature Store
        </p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
          Historical Data Pipeline &amp; Data Dictionary
        </h1>
        <p className="mt-2 text-sm text-slate-400">
          Full audit trail from 19 raw annual NSE files (2007–2025) to
          standardized records, chronological train/validation/test splits, and
          predictor quality metrics.
        </p>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {audit && (
        <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs text-slate-400">Raw Records (19 Files)</p>
            <p className="mt-3 text-2xl font-bold tabular-nums">
              {formatNumber(audit.raw_records, 0)}
            </p>
            <p className="mt-1 text-xs text-slate-500">{audit.date_range}</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs text-slate-400">Exact Duplicates Removed</p>
            <p className="mt-3 text-2xl font-bold tabular-nums text-amber-300">
              -{audit.exact_duplicates_removed}
            </p>
            <p className="mt-1 text-xs text-slate-500">Preserved audit copy</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs text-slate-400">2017 Anomalies Excluded</p>
            <p className="mt-3 text-2xl font-bold tabular-nums text-amber-300">
              -{audit.anomalous_2017_records_excluded}
            </p>
            <p className="mt-1 text-xs text-slate-500">09-May-15 block</p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs text-slate-400">Standardized Records</p>
            <p className="mt-3 text-2xl font-bold tabular-nums text-emerald-400">
              {formatNumber(audit.standardized_records, 0)}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              {audit.standardized_columns} schema columns
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
            <p className="text-xs text-slate-400">Integrity Flags Retained</p>
            <p className="mt-3 text-2xl font-bold tabular-nums text-blue-300">
              {audit.market_integrity_flags_retained}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Source-verified anomalies
            </p>
          </div>
        </section>
      )}

      {/* Chronological Splits + Leakage Safeguards */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-2">
            <Database size={18} className="text-emerald-300" />
            <h3 className="font-semibold">Chronological Dataset Partitions</h3>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-500">
                <tr>
                  <th className="py-2.5 font-medium">Split</th>
                  <th className="py-2.5 text-right font-medium">Records</th>
                  <th className="py-2.5 text-right font-medium">Stocks</th>
                  <th className="py-2.5 text-right font-medium">Window</th>
                </tr>
              </thead>
              <tbody>
                {(data?.chronological_splits ?? []).map((s, idx) => (
                  <tr
                    key={idx}
                    className="border-b border-slate-800/70 last:border-0"
                  >
                    <td className="py-3 font-semibold text-emerald-300">
                      {String(s.split)}
                    </td>
                    <td className="py-3 text-right tabular-nums">
                      {formatNumber(Number(s.final_records), 0)}
                    </td>
                    <td className="py-3 text-right tabular-nums text-slate-400">
                      {String(s.unique_stocks)}
                    </td>
                    <td className="py-3 text-right tabular-nums text-slate-300">
                      {String(s.first_observation_date)} →{" "}
                      {String(s.last_observation_date)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-5 grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg border border-slate-800 bg-[#0b1220] p-3.5">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Ordinary Share Liquidity
              </p>
              <div className="mt-2 space-y-1 text-xs">
                {(data?.liquidity_breakdown ?? []).map((l) => (
                  <div
                    key={l.liquidity_class}
                    className="flex justify-between text-slate-300"
                  >
                    <span>{l.liquidity_class}</span>
                    <span className="tabular-nums font-medium">{l.count}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#0b1220] p-3.5">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Instrument Universe
              </p>
              <div className="mt-2 space-y-1 text-xs">
                {(data?.instrument_type_breakdown ?? []).map((i) => (
                  <div
                    key={i.instrument_type}
                    className="flex justify-between text-slate-300"
                  >
                    <span className="truncate pr-2">{i.instrument_type}</span>
                    <span className="tabular-nums font-medium">{i.count}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-2">
            <ShieldCheck size={18} className="text-emerald-300" />
            <h3 className="font-semibold">Data Leakage Safeguards</h3>
          </div>
          <ul className="mt-4 space-y-2.5 text-xs leading-5 text-slate-300">
            {(data?.leakage_safeguards ?? []).map((rule, idx) => (
              <li key={idx} className="flex items-start gap-2">
                <CheckCircle2
                  size={15}
                  className="mt-0.5 shrink-0 text-emerald-400"
                />
                <span>{rule}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* Feature Dictionary */}
      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <h3 className="font-semibold">
          Model Feature Dictionary ({data?.feature_dictionary.length ?? 0}{" "}
          Approved Predictors)
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          All predictors are derived strictly from observations available on or
          before the prediction date
        </p>

        <div className="mt-4 max-h-96 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 border-b border-slate-800 bg-[#0b1220] text-slate-500">
              <tr>
                <th className="px-3 py-2.5 font-medium">Feature Name</th>
                <th className="px-3 py-2.5 font-medium">Group</th>
                <th className="px-3 py-2.5 text-right font-medium">
                  Train Missing %
                </th>
                <th className="px-3 py-2.5 text-right font-medium">
                  Val Missing %
                </th>
                <th className="px-3 py-2.5 text-right font-medium">
                  Test Missing %
                </th>
              </tr>
            </thead>
            <tbody>
              {(data?.feature_dictionary ?? []).map((f) => (
                <tr
                  key={f.feature}
                  className="border-b border-slate-800/60 last:border-0"
                >
                  <td className="px-3 py-2.5 font-mono text-emerald-300">
                    {f.feature}
                  </td>
                  <td className="px-3 py-2.5 text-slate-300">
                    {f.feature_group}
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-slate-400">
                    {f.train_missing_pct != null
                      ? `${f.train_missing_pct.toFixed(2)}%`
                      : "—"}
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-slate-400">
                    {f.validation_missing_pct != null
                      ? `${f.validation_missing_pct.toFixed(2)}%`
                      : "—"}
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-slate-400">
                    {f.test_missing_pct != null
                      ? `${f.test_missing_pct.toFixed(2)}%`
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </AppShell>
  );
}
