"use client";
// "use client" is required: error pages run in the browser so that the
// "Try again" button can respond to clicks.

// Next.js shows this when a page throws an error, for example when the
// backend is not running. The real error is printed in the terminal
// where `npm run dev` is running (browsers only get a short code for
// security reasons), so here we show a plain-English message instead.
export default function ErrorPage({
  reset,
}: {
  reset: () => void; // re-tries rendering the page
}) {
  return (
    <div className="rounded-xl border border-red-200 bg-red-50 p-6 space-y-3">
      <h2 className="font-semibold text-red-800">Could not load data</h2>
      <p className="text-sm text-red-700">
        The backend did not respond. Check that it is running in the backend
        folder with:{" "}
        <code className="rounded bg-white px-1">uvicorn app.main:app --reload</code>
      </p>
      <button
        onClick={reset}
        className="rounded-lg bg-red-700 px-4 py-2 text-sm text-white hover:bg-red-800"
      >
        Try again
      </button>
    </div>
  );
}
