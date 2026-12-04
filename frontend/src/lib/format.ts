export function formatNumber(
  value: number | null | undefined,
  maximumFractionDigits = 2
) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }

  return new Intl.NumberFormat("en-KE", {
    maximumFractionDigits,
  }).format(value);
}

export function formatPct(
  value: number | null | undefined,
  digits = 2,
  withSign = false
) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  const sign = withSign && value > 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)}%`;
}

export function formatDate(value: string | undefined | null) {
  if (!value) return "—";
  const d = new Date(`${value}T00:00:00`);
  if (Number.isNaN(d.getTime())) return value;
  return d.toLocaleDateString("en-KE", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

export function signalBadgeClass(signal: string) {
  if (signal.includes("Bullish")) {
    return "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
  }
  if (signal.includes("Bearish")) {
    return "border-red-500/30 bg-red-500/10 text-red-300";
  }
  return "border-amber-500/30 bg-amber-500/10 text-amber-300";
}

export function sentimentBadgeClass(sentiment: string) {
  if (sentiment === "Positive") {
    return "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
  }
  if (sentiment === "Negative") {
    return "border-red-500/30 bg-red-500/10 text-red-300";
  }
  return "border-slate-600 bg-slate-800 text-slate-300";
}

export function riskBadgeClass(regime: string) {
  if (regime === "Low") {
    return "border-emerald-500/30 bg-emerald-500/10 text-emerald-300";
  }
  if (regime === "Moderate") {
    return "border-blue-500/30 bg-blue-500/10 text-blue-300";
  }
  if (regime === "Elevated") {
    return "border-amber-500/30 bg-amber-500/10 text-amber-300";
  }
  return "border-red-500/30 bg-red-500/10 text-red-300";
}
