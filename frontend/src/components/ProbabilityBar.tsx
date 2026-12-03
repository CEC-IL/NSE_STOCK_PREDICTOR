// A horizontal bar showing the chance of the price going UP.
// The green part is the "up" chance, the red part is the rest.
// It is built from two plain <div>s – no chart library needed.
export default function ProbabilityBar({ upProbability }: { upProbability: number }) {
  return (
    <div>
      <div className="flex h-3 overflow-hidden rounded-full bg-red-200">
        {/* style={{ width }} sets the width from the number, e.g. "62%" */}
        <div
          className="bg-emerald-500"
          style={{ width: `${upProbability}%` }}
        />
      </div>
      <div className="mt-1 flex justify-between text-xs text-slate-600">
        <span>Up {upProbability.toFixed(0)}%</span>
        <span>Down {(100 - upProbability).toFixed(0)}%</span>
      </div>
    </div>
  );
}
