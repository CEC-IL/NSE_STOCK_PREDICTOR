"use client";
// Recharts draws in the browser, so this file must be a Client Component.
// The page (a Server Component) fetches the data and passes it in as props.

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
} from "recharts";
import type { PriceHistoryItem } from "@/lib/types";

export default function PriceChart({ history }: { history: PriceHistoryItem[] }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6">
      <h2 className="mb-1 font-semibold">Price history</h2>
      <p className="mb-4 text-sm text-slate-500">
        Last {history.length} trading days, with 5-day and 20-day moving averages.
      </p>

      {/* ResponsiveContainer makes the chart fill the card's width.
          The parent needs a fixed height, so we give it h-80 (320px). */}
      <div className="h-80">
        <ResponsiveContainer width="100%" height="100%">
          {/* Each object in `history` is one point; dataKey picks the field */}
          <LineChart data={history}>
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis
              dataKey="date"
              tick={{ fontSize: 12 }}
              minTickGap={40}
              // "2025-10-31" -> "10-31" to keep the axis short
              tickFormatter={(date: string) => date.slice(5)}
            />
            <YAxis
              tick={{ fontSize: 12 }}
              width={50}
              domain={["auto", "auto"]} // don't force the axis to start at 0
            />
            {/* Round tooltip values to 2 decimals, e.g. 29.49 instead of 29.490000001 */}
            <Tooltip formatter={(value) => Number(value).toFixed(2)} />
            <Legend />
            {/* dot={false} hides the circle on every point – cleaner for 100+ days */}
            <Line type="monotone" dataKey="price" name="Price (KES)" stroke="#0f172a" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="sma_5d" name="5-day average" stroke="#10b981" dot={false} />
            <Line type="monotone" dataKey="sma_20d" name="20-day average" stroke="#f59e0b" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
