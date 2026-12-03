import Link from "next/link";

// Shown when a page calls notFound(), e.g. /stocks/XYZ for an unknown
// symbol, or when someone visits an address that does not exist.
export default function NotFound() {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-8 text-center space-y-3">
      <h2 className="text-xl font-semibold">Page not found</h2>
      <p className="text-slate-600">
        That stock or page does not exist in this tool.
      </p>
      <Link href="/" className="inline-block text-emerald-700 hover:underline">
        Back to all stocks
      </Link>
    </div>
  );
}
