import type { Direction } from "@/lib/types";

// Colours for each forecast direction. Using a lookup object keeps the
// JSX below short instead of writing three if-statements.
const STYLES: Record<Direction, string> = {
  UP: "bg-emerald-50 text-emerald-800 border-emerald-200",
  DOWN: "bg-red-50 text-red-800 border-red-200",
  UNCHANGED: "bg-slate-100 text-slate-700 border-slate-200",
};

const ARROWS: Record<Direction, string> = {
  UP: "▲",
  DOWN: "▼",
  UNCHANGED: "▬",
};

// A small coloured label such as "▲ UP".
// Instead of shadows we use a tinted background + a matching border.
export default function DirectionBadge({ direction }: { direction: Direction }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${STYLES[direction]}`}
    >
      {ARROWS[direction]} {direction}
    </span>
  );
}
