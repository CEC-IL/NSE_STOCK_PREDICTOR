import type { FeatureDriver } from "@/lib/types";

// A coloured dot for each kind of impact.
const DOT = {
  bullish: "bg-emerald-500",
  bearish: "bg-red-500",
  neutral: "bg-slate-400",
};

// "Key drivers": the facts that pushed the forecast up or down.
// The blueprint asks the dashboard to show these so a person can judge
// the forecast instead of trusting a single number.
export default function DriversList({ drivers }: { drivers: FeatureDriver[] }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6">
      <h2 className="mb-4 font-semibold">Key drivers</h2>

      {/* divide-y draws a thin line between list items */}
      <ul className="divide-y divide-slate-100">
        {drivers.map((driver) => (
          <li key={driver.feature_name} className="flex gap-3 py-3">
            <span className={`mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full ${DOT[driver.impact]}`} />
            <div>
              <p className="text-sm font-medium">
                {driver.feature_name}{" "}
                <span className="text-xs font-normal text-slate-500">({driver.impact})</span>
              </p>
              <p className="text-sm text-slate-600">{driver.description}</p>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
