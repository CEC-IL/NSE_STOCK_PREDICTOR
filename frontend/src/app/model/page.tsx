import { getModelMetrics } from "@/lib/api";

// Limitations taken from the project blueprint. Keeping them in a list
// means the page can show them with one .map() instead of repeated HTML.
const LIMITATIONS = [
  "Stock prices are noisy and most short-term moves are close to random, so forecasts will often be wrong.",
  "Only the most liquid NSE stocks are covered; thinly traded counters give misleading results.",
  "Splits and bonus issues are not yet adjusted for, so some historical returns may look larger than they were.",
  "Macro data (CBK rate, T-bill yields, KES exchange rate), fundamentals and news are not yet included.",
  "Data ends on the last date in the historical dataset; there is no live daily collector yet.",
];

// Explains how forecasts are made and how they are judged.
// The blueprint says the tool must state plainly where the model
// does not beat simple baselines – this page is where that lives.
export default async function ModelPage() {
  const metrics = await getModelMetrics();

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-bold">Model &amp; limits</h1>
        <p className="text-slate-600">
          How the forecasts are produced, how they are tested, and what they cannot do.
        </p>
      </div>

      {metrics && (
        <>
          {/* Current status, e.g. "Baseline mode — awaiting trained ML model" */}
          <section className="rounded-xl border border-slate-200 border-l-4 border-l-amber-500 bg-white p-6">
            <p className="text-sm text-slate-500">Current status</p>
            <p className="text-lg font-semibold">{metrics.status}</p>
          </section>

          <div className="grid gap-6 lg:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white p-6 space-y-2">
              <h2 className="font-semibold">How it is tested</h2>
              <p className="text-sm text-slate-600">{metrics.evaluation_strategy}</p>
              <p className="text-sm text-slate-600">
                <span className="font-medium text-slate-800">Goal: </span>
                {metrics.target_accuracy_goal}
              </p>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-6">
              <h2 className="mb-3 font-semibold">Baselines to beat</h2>
              {/* Object.entries turns { a: "1", b: "2" } into [["a","1"], ["b","2"]]
                  so we can loop over the backend's baseline list */}
              <dl className="divide-y divide-slate-100">
                {Object.entries(metrics.baselines).map(([name, value]) => (
                  <div key={name} className="flex justify-between py-2 text-sm">
                    {/* "always_up_accuracy" -> "always up accuracy" */}
                    <dt className="text-slate-600">{name.replaceAll("_", " ")}</dt>
                    <dd className="font-semibold">{value}</dd>
                  </div>
                ))}
              </dl>
            </section>
          </div>
        </>
      )}

      <section className="rounded-xl border border-slate-200 bg-white p-6">
        <h2 className="mb-3 font-semibold">Known limitations</h2>
        <ul className="list-disc space-y-2 pl-5 text-sm text-slate-700">
          {LIMITATIONS.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
