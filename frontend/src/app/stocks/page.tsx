"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowDownRight,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  BriefcaseBusiness,
  Database,
  RefreshCw,
  Search,
} from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { getStocks, type Stock } from "@/lib/api";
import { formatDate, formatNumber } from "@/lib/format";

const PAGE_SIZE = 20;
const LATEST_DATA_DATE = "2025-10-31";

const liquidityOptions = [
  "Liquid",
  "Moderately Liquid",
  "Illiquid",
  "Insufficient Data",
];

const instrumentOptions = [
  "Ordinary share candidate - verify",
  "Market index",
  "Rights issue",
  "ETF",
  "Preference share",
  "REIT",
];

export default function StocksPage() {
  const [stocks, setStocks] = useState<Stock[]>([]);
  const [total, setTotal] = useState(0);

  const [search, setSearch] = useState("");
  const [liquidity, setLiquidity] = useState("");
  const [instrumentType, setInstrumentType] = useState("");

  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadStocks = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const response = await getStocks({
        q: search.trim() || undefined,
        liquidity_class: liquidity || undefined,
        instrument_type: instrumentType || undefined,
        limit: PAGE_SIZE,
        offset,
      });

      setStocks(response.results);
      setTotal(response.total);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load stock records."
      );
    } finally {
      setLoading(false);
    }
  }, [search, liquidity, instrumentType, offset]);

  useEffect(() => {
    const timeout = setTimeout(
      () => {
        void loadStocks();
      },
      search ? 350 : 0
    );

    return () => clearTimeout(timeout);
  }, [loadStocks, search]);

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;

  const resetFilters = () => {
    setSearch("");
    setLiquidity("");
    setInstrumentType("");
    setOffset(0);
  };

  return (
    <AppShell
      breadcrumb="Workspace / Market Data"
      title="Stocks Directory"
      headerRight={
        <button
          onClick={() => void loadStocks()}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-slate-700 px-3.5 py-2 text-xs text-slate-300 transition hover:border-emerald-400 hover:text-emerald-300 disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      }
    >
      <section>
        <p className="text-sm text-emerald-400">Nairobi Securities Exchange</p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
          Listed Instruments
        </h1>
        <p className="mt-2 text-sm text-slate-400">
          Search, filter and explore historical NSE instrument data, liquidity
          tiers, and multi-horizon forecasts.
        </p>
        <p className="mt-1.5 text-xs text-slate-500">
          Source dataset ends on 31 October 2025. These are historical
          observations, not live market quotes.
        </p>
      </section>

      <section className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-slate-400">Matching Instruments</p>
            <BriefcaseBusiness size={19} className="text-emerald-300" />
          </div>
          <p className="mt-4 text-3xl font-bold tabular-nums">
            {loading ? "..." : formatNumber(total, 0)}
          </p>
          <p className="mt-2 text-xs text-slate-500">Based on current filters</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-slate-400">Records Displayed</p>
            <Database size={19} className="text-blue-300" />
          </div>
          <p className="mt-4 text-3xl font-bold tabular-nums">
            {loading ? "..." : formatNumber(stocks.length, 0)}
          </p>
          <p className="mt-2 text-xs text-slate-500">Current page</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-slate-400">Dataset End Date</p>
            <Activity size={19} className="text-purple-300" />
          </div>
          <p className="mt-4 text-2xl font-bold">
            {formatDate(LATEST_DATA_DATE)}
          </p>
          <p className="mt-2 text-xs text-slate-500">
            Latest date in the master dataset
          </p>
        </div>
      </section>

      <section className="rounded-xl border border-slate-800 bg-[#101827] p-5 sm:p-6">
        <div className="flex items-center gap-2">
          <Search size={18} className="text-emerald-300" />
          <h3 className="font-semibold">Search and Filters</h3>
        </div>

        <div className="mt-5 grid gap-4 lg:grid-cols-3">
          <div>
            <label
              htmlFor="stock-search"
              className="mb-2 block text-xs font-medium text-slate-400"
            >
              Search instruments
            </label>
            <div className="relative">
              <Search
                size={16}
                className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500"
              />
              <input
                id="stock-search"
                value={search}
                onChange={(event) => {
                  setSearch(event.target.value);
                  setOffset(0);
                }}
                placeholder="Company name or ticker..."
                className="w-full rounded-lg border border-slate-700 bg-[#0b1220] py-3 pl-10 pr-3 text-sm outline-none transition placeholder:text-slate-600 focus:border-emerald-400"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="liquidity-filter"
              className="mb-2 block text-xs font-medium text-slate-400"
            >
              Liquidity classification
            </label>
            <select
              id="liquidity-filter"
              value={liquidity}
              onChange={(event) => {
                setLiquidity(event.target.value);
                setOffset(0);
              }}
              className="w-full rounded-lg border border-slate-700 bg-[#0b1220] px-3 py-3 text-sm text-slate-300 outline-none focus:border-emerald-400"
            >
              <option value="">All classifications</option>
              {liquidityOptions.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="instrument-filter"
              className="mb-2 block text-xs font-medium text-slate-400"
            >
              Instrument type
            </label>
            <select
              id="instrument-filter"
              value={instrumentType}
              onChange={(event) => {
                setInstrumentType(event.target.value);
                setOffset(0);
              }}
              className="w-full rounded-lg border border-slate-700 bg-[#0b1220] px-3 py-3 text-sm text-slate-300 outline-none focus:border-emerald-400"
            >
              <option value="">All instrument types</option>
              {instrumentOptions.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-slate-500">
            Filters are applied to the latest available observation for each
            instrument.
          </p>
          <button
            onClick={resetFilters}
            className="text-xs font-medium text-emerald-300 hover:text-emerald-200"
          >
            Clear filters
          </button>
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          Could not load instruments: {error}
        </div>
      )}

      <section className="overflow-hidden rounded-xl border border-slate-800 bg-[#101827]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 p-5 sm:p-6">
          <div>
            <h3 className="font-semibold">Instrument Register</h3>
            <p className="mt-1 text-xs text-slate-500">
              Latest recorded observation for each instrument
            </p>
          </div>
          <span className="rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-400">
            Historical records
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[1050px] text-left text-sm">
            <thead className="border-b border-slate-800 bg-[#0b1220] text-xs text-slate-500">
              <tr>
                <th className="px-5 py-4 font-medium">Instrument</th>
                <th className="px-4 py-4 font-medium">Code</th>
                <th className="px-4 py-4 text-right font-medium">Price (KSh)</th>
                <th className="px-4 py-4 text-right font-medium">Change</th>
                <th className="px-4 py-4 text-right font-medium">Volume</th>
                <th className="px-4 py-4 font-medium">Liquidity</th>
                <th className="px-4 py-4 font-medium">Last Observation</th>
                <th className="px-5 py-4 text-right font-medium">Profile</th>
              </tr>
            </thead>

            <tbody>
              {stocks.map((stock) => {
                const positive = (stock.change_pct ?? 0) > 0;
                const negative = (stock.change_pct ?? 0) < 0;

                return (
                  <tr
                    key={stock.code}
                    className="border-b border-slate-800/70 last:border-0 transition hover:bg-slate-800/30"
                  >
                    <td className="px-5 py-4 font-medium text-slate-200">
                      {stock.name || "Unnamed instrument"}
                    </td>

                    <td className="px-4 py-4 font-semibold text-emerald-300">
                      {stock.code}
                    </td>

                    <td className="px-4 py-4 text-right tabular-nums">
                      {formatNumber(stock.day_price)}
                    </td>

                    <td
                      className={`px-4 py-4 text-right tabular-nums ${
                        positive
                          ? "text-emerald-400"
                          : negative
                            ? "text-red-400"
                            : "text-slate-400"
                      }`}
                    >
                      <span className="inline-flex items-center justify-end gap-1">
                        {positive && <ArrowUpRight size={14} />}
                        {negative && <ArrowDownRight size={14} />}
                        {stock.change_pct == null
                          ? "—"
                          : `${formatNumber(stock.change_pct)}%`}
                      </span>
                    </td>

                    <td className="px-4 py-4 text-right tabular-nums text-slate-400">
                      {formatNumber(stock.volume, 0)}
                    </td>

                    <td className="px-4 py-4">
                      <span className="rounded-md bg-slate-800 px-2 py-1 text-xs text-slate-300">
                        {stock.liquidity_class ??
                          stock.instrument_type ??
                          "Unclassified"}
                      </span>
                    </td>

                    <td className="px-5 py-4">
                      <div className="flex flex-col gap-1">
                        <span className="text-sm font-medium text-white">
                          {formatDate(stock.date)}
                        </span>
                        <span className="text-xs text-slate-400">
                          {stock.date === LATEST_DATA_DATE
                            ? "Latest dataset date"
                            : "Older observation"}
                        </span>
                      </div>
                    </td>

                    <td className="px-5 py-4 text-right">
                      <Link
                        href={`/stocks/${encodeURIComponent(stock.code)}`}
                        className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:text-emerald-200"
                      >
                        View
                        <ArrowRight size={14} />
                      </Link>
                    </td>
                  </tr>
                );
              })}

              {!loading && stocks.length === 0 && (
                <tr>
                  <td
                    colSpan={8}
                    className="px-5 py-12 text-center text-sm text-slate-500"
                  >
                    No instruments match your search and filters.
                  </td>
                </tr>
              )}

              {loading && (
                <tr>
                  <td
                    colSpan={8}
                    className="px-5 py-12 text-center text-sm text-slate-500"
                  >
                    Loading instrument records...
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800 p-5">
          <p className="text-xs text-slate-500">
            Showing {total === 0 ? 0 : offset + 1}–
            {Math.min(offset + stocks.length, total)} of {total} instruments
          </p>

          <div className="flex items-center gap-3">
            <button
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              disabled={offset === 0 || loading}
              className="flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 transition hover:border-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <ArrowLeft size={14} />
              Previous
            </button>

            <span className="text-xs tabular-nums text-slate-400">
              Page {currentPage} of {totalPages}
            </span>

            <button
              onClick={() => setOffset(offset + PAGE_SIZE)}
              disabled={offset + PAGE_SIZE >= total || loading}
              className="flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-xs text-slate-300 transition hover:border-emerald-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Next
              <ArrowRight size={14} />
            </button>
          </div>
        </div>
      </section>
    </AppShell>
  );
}
