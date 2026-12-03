// ------------------------------------------------------------------
// Formatting helpers – show numbers the same way on every page
// ------------------------------------------------------------------

// 30.25 -> "Ksh 30.25" (Kenya's locale writes the shilling as "Ksh")
export function formatKES(value: number) {
  return new Intl.NumberFormat("en-KE", {
    style: "currency",
    currency: "KES",
    minimumFractionDigits: 2,
  }).format(value);
}

// 2.3688 -> "+2.37%",  -1.5 -> "-1.50%"
// The backend already sends percentages, so we do not multiply by 100.
export function formatPercent(value: number | null) {
  if (value === null) return "—";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(2)}%`;
}

// Picks a Tailwind text colour for a positive / negative number.
export function changeColor(value: number | null) {
  if (value === null || value === 0) return "text-slate-500";
  return value > 0 ? "text-emerald-700" : "text-red-700";
}

// "2025-10-31" -> "31 Oct 2025"
export function formatDate(isoDate: string) {
  return new Date(isoDate).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}
