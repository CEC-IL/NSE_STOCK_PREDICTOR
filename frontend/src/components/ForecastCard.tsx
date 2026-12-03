import type { PredictionResponse } from "@/lib/types";
import DirectionBadge from "@/components/DirectionBadge";
import ProbabilityBar from "@/components/ProbabilityBar";

// The coloured strip on the left edge of the card. A thick left border
// is a simple way to make a card stand out without using a shadow.
const ACCENT = {
  UP: "border-l-emerald-500",
  DOWN: "border-l-red-500",
  UNCHANGED: "border-l-slate-400",
};

// Shows the 5-day forecast: direction, probability, range, confidence.
export default function ForecastCard({ prediction }: { prediction: PredictionResponse }) {
  return (
    <section
      className={`rounded-xl border border-slate-200 border-l-4 bg-white p-6 space-y-5 ${ACCENT[prediction.prediction_direction]}`}
    >
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">Forecast · next {prediction.target_window.toLowerCase()}</h2>
        <DirectionBadge direction={prediction.prediction_direction} />
      </div>

      <ProbabilityBar upProbability={prediction.up_probability} />

      {/* A 2-column grid of small facts */}
      <dl className="grid grid-cols-2 gap-4">
        <div className="rounded-lg bg-slate-50 p-3">
          <dt className="text-xs text-slate-500">Expected return range</dt>
          <dd className="font-semibold">{prediction.expected_return_range}</dd>
        </div>
        <div className="rounded-lg bg-slate-50 p-3">
          <dt className="text-xs text-slate-500">Confidence</dt>
          <dd className="font-semibold">{prediction.confidence_level}</dd>
        </div>
      </dl>

      <p className="text-xs text-slate-500">{prediction.disclaimer}</p>
    </section>
  );
}
