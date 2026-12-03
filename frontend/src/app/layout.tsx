import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

// Text for the browser tab and search engines.
export const metadata: Metadata = {
  title: "NSE Stock Predictor",
  description: "Decision-support forecasts for liquid NSE stocks.",
};

// The root layout wraps EVERY page. `children` is whichever page
// is being shown, and it is placed inside <main> below.
export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen flex flex-col">
        <header className="border-b border-slate-200 bg-white">
          <nav className="mx-auto max-w-6xl px-6 py-4 flex items-center justify-between">
            <Link href="/" className="flex items-center gap-2 font-bold text-lg">
              NSE Stock Predictor
            </Link>

            <div className="flex items-center gap-6 text-sm">
              <Link href="/" className="text-slate-700 hover:text-emerald-700">
                Stocks
              </Link>
              <Link href="/model" className="text-slate-700 hover:text-emerald-700">
                Model &amp; limits
              </Link>
            </div>
          </nav>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-6 py-8">
          {children}
        </main>

        {/* Disclaimer on every screen */}
        <footer className="border-t border-slate-200 bg-white">
          <p className="mx-auto max-w-6xl px-6 py-4 text-xs text-slate-500">
            Forecasts are for internal research and decision support only.
            They are not investment advice, and past performance does not
            guarantee future results. Any real investment decision should
            involve a licensed adviser regulated by the Capital Markets
            Authority.
          </p>
        </footer>
      </body>
    </html>
  );
}
