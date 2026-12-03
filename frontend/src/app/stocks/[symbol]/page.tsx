import Link from "next/link";
import { notFound } from "next/navigation";
import { getStock, getHistory, getPrediction } from "@/lib/api";
import { formatKES, formatPercent, changeColor, formatDate } from "@/lib/format";
import ForecastCard from "@/components/ForecastCard";
import DriversList from "@/components/DriversList";
import PriceChart from "@/components/PriceChart";

// The folder name [symbol] makes this a "dynamic route":
// /stocks/SCOM, /stocks/KCB, ... all use this one file.
// Next.js passes the part of the address in `params`. In this version
// of Next.js `params` is a Promise, so we `await` it.
export default async function StockPage({
  params,
}: {
  params: Promise<{ symbol: string }>;
}) {
  const { symbol } = await params;
  const code = symbol.toUpperCase();

  // Fetch the three things this page needs in parallel.
  const [stock, history, prediction] = await Promise.all([
    getStock(code),
    getHistory(code, 120),
    getPrediction(code),
  ]);

  // Unknown symbol -> show src/app/not-found.tsx
  if (!stock || !prediction) {
    notFound();
  }

  // Simple facts worked out from the history list.
  const latest = history[history.length - 1];
  const first = history[0];
  const periodChange =
    first && latest ? (latest.price / first.price - 1) * 100 : null;

  return (
    <div className="space-y-6">
      <Link href="/" className="text-sm text-slate-500 hover:text-emerald-700">
        ← All stocks
      </Link>

      {/* Page heading */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-sm text-slate-500">{stock.sector}</p>
          <h1 className="text-2xl font-bold">
            {stock.name} <span className="text-slate-400">({stock.symbol})</span>
          </h1>
        </div>
        <div className="text-right">
          <p className="text-2xl font-bold">{formatKES(stock.latest_price)}</p>
          <p className={`text-sm font-medium ${changeColor(stock.change_pct)}`}>
            {formatPercent(stock.change_pct)} on the last trading day
          </p>
        </div>
      </div>

      {/* Two columns on large screens, one column on phones */}
      <div className="grid gap-6 lg:grid-cols-2">
        <ForecastCard prediction={prediction} />

        {/* Key numbers the forecast is based on */}
        <section className="rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="mb-4 font-semibold">Recent facts</h2>
          <dl className="grid grid-cols-2 gap-4">
            <Fact label="Last trading day" value={latest ? formatDate(latest.date) : "—"} />
            <Fact
              label={`Change over ${history.length} days`}
              value={formatPercent(periodChange)}
              color={changeColor(periodChange)}
            />
            <Fact label="5-day average" value={latest?.sma_5d ? formatKES(latest.sma_5d) : "—"} />
            <Fact label="20-day average" value={latest?.sma_20d ? formatKES(latest.sma_20d) : "—"} />
            <Fact
              label="20-day volatility"
              value={latest?.volatility_20d ? `${latest.volatility_20d.toFixed(2)}%` : "—"}
            />
            <Fact label="Liquidity" value={stock.is_liquid ? "Liquid" : "Thinly traded"} />
          </dl>
        </section>
      </div>

      <PriceChart history={history} />

      <div className="grid gap-6 lg:grid-cols-2">
        <DriversList drivers={prediction.top_drivers} />

        {/* Being honest about what the forecast is (blueprint requirement) */}
        <section className="rounded-xl border border-amber-200 bg-amber-50 p-6 space-y-3 text-sm text-amber-900">
          <h2 className="font-semibold">How to read this forecast</h2>
          <p>
            This forecast currently comes from simple rules (moving averages,
            recent momentum and volatility), not a trained machine-learning
            model. Treat it as a starting point for your own judgement.
          </p>
          <p>
            Company fundamentals (EPS, dividends) and news are not collected
            yet, so they are not part of this forecast.
          </p>
          <Link href="/model" className="inline-block font-medium underline">
            See how the model is evaluated
          </Link>
        </section>
      </div>
    </div>
  );
}

// One label + value pair inside the "Recent facts" card.
function Fact({ label, value, color = "" }: { label: string; value: string; color?: string }) {
  return (
    <div className="rounded-lg bg-slate-50 p-3">
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className={`font-semibold ${color}`}>{value}</dd>
    </div>
  );
}
