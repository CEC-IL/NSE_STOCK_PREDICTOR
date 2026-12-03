// Next.js shows this file automatically while a page is waiting for
// data from the backend. It works for every page under src/app.
export default function Loading() {
  return (
    <div className="space-y-4">
      {/* Grey blocks with animate-pulse give a "skeleton" placeholder */}
      <div className="h-8 w-64 rounded bg-slate-200 animate-pulse" />
      <div className="h-4 w-96 rounded bg-slate-200 animate-pulse" />
      <div className="h-64 rounded-xl bg-slate-200 animate-pulse" />
    </div>
  );
}
