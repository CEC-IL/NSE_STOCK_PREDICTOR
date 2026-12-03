import Link from "next/link";
import { getStocks, getPrediction } from "@/lib/api";
import { formatKES, formatPercent, changeColor } from "@/lib/format";
import DirectionBadge from "@/components/DirectionBadge";

// The home page: every liquid stock with its price and 5-day signal.
// It is "async" because it waits for the backend. While it waits,
// Next.js shows src/app/loading.tsx.
export default async function HomePage() {
  const stocks = await getStocks();

  // Ask for every stock's forecast AT THE SAME TIME.
  // Promise.all starts all the requests together and waits for all of
  // them, which is much faster than asking one by one in a loop.
  const predictions = await Promise.all(
    stocks.map((stock) => getPrediction(stock.symbol))
  );

  // Count the signals for the summary boxes.
  const upCount = predictions.filter((p) => p?.prediction_direction === "UP").length;
  const downCount = predictions.filter((p) => p?.prediction_direction === "DOWN").length;

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold">Liquid NSE stocks</h1>
        <p className="text-slate-600">
          Latest closing prices and 5-day signals. Select a stock to see why.
        </p>
      </div>

      {/* Summary boxes: a tinted background and border instead of shadows */}
      <div className="grid gap-4 sm:grid-cols-3">
        <SummaryBox label="Stocks covered" value={stocks.length} tone="bg-white" />
        <SummaryBox label="Signals pointing up" value={upCount} tone="bg-emerald-50" />
        <SummaryBox label="Signals pointing down" value={downCount} tone="bg-red-50" />
      </div>

      {stocks.length === 0 ? (
        <p className="text-slate-500">
          No stocks found. Load the data first: <code>python -m app.services.data_loader</code>
        </p>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-left text-slate-600">
              <tr>
                <th className="px-4 py-3 font-medium">Stock</th>
                <th className="px-4 py-3 font-medium">Sector</th>
                <th className="px-4 py-3 text-right font-medium">Price</th>
                <th className="px-4 py-3 text-right font-medium">Day change</th>
                <th className="px-4 py-3 font-medium">5-day signal</th>
                <th className="px-4 py-3 text-right font-medium">Chance up</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {/* stocks and predictions are in the same order, so the
                  index i links each stock to its forecast */}
              {stocks.map((stock, i) => {
                const prediction = predictions[i];
                return (
                  <tr key={stock.symbol} className="hover:bg-slate-50">
                    <td className="px-4 py-3">
                      <Link href={`/stocks/${stock.symbol}`} className="group">
                        <span className="font-semibold text-emerald-700 group-hover:underline">
                          {stock.symbol}
                        </span>
                        <span className="block text-xs text-slate-500">{stock.name}</span>
                      </Link>
                    </td>
                    <td className="px-4 py-3 text-slate-600">{stock.sector}</td>
                    <td className="px-4 py-3 text-right">{formatKES(stock.latest_price)}</td>
                    <td className={`px-4 py-3 text-right font-medium ${changeColor(stock.change_pct)}`}>
                      {formatPercent(stock.change_pct)}
                    </td>
                    <td className="px-4 py-3">
                      {/* "?." and "&&" only show the badge if a forecast exists */}
                      {prediction && <DirectionBadge direction={prediction.prediction_direction} />}
                    </td>
                    <td className="px-4 py-3 text-right">
                      {prediction ? `${prediction.up_probability.toFixed(0)}%` : "—"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

// A small helper component used only on this page.
function SummaryBox({ label, value, tone }: { label: string; value: number; tone: string }) {
  return (
    <div className={`rounded-xl border border-slate-200 p-4 ${tone}`}>
      <p className="text-sm text-slate-600">{label}</p>
      <p className="text-2xl font-bold">{value}</p>
    </div>
  );
}
