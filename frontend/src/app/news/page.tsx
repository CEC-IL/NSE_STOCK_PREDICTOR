"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ExternalLink, FileText, Newspaper, RefreshCw, Search } from "lucide-react";

import { AppShell } from "@/components/AppShell";
import { getNews, type NewsItem } from "@/lib/api";
import { sentimentBadgeClass } from "@/lib/format";

export default function NewsPage() {
  const [items, setItems] = useState<NewsItem[]>([]);
  const [total, setTotal] = useState(0);
  const [search, setSearch] = useState("");
  const [sentiment, setSentiment] = useState("");
  const [category, setCategory] = useState("");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const loadNews = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await getNews({
        q: search.trim() || undefined,
        sentiment: sentiment || undefined,
        category: category || undefined,
        limit: 100,
      });
      setItems(res.results);
      setTotal(res.total);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load announcements"
      );
    } finally {
      setLoading(false);
    }
  }, [search, sentiment, category]);

  useEffect(() => {
    const t = setTimeout(() => {
      void loadNews();
    }, search ? 250 : 0);
    return () => clearTimeout(t);
  }, [loadNews, search]);

  return (
    <AppShell
      breadcrumb="Workspace / News & Announcements"
      title="Corporate Announcements"
      headerRight={
        <button
          onClick={() => void loadNews()}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-slate-700 px-3.5 py-2 text-xs text-slate-300 transition hover:border-emerald-400 hover:text-emerald-300 disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      }
    >
      <section>
        <p className="text-sm text-emerald-400">
          NSE Disclosure Archive · PDF Extraction &amp; Ticker Tagging
        </p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
          NSE News &amp; Corporate Filings
        </h1>
        <p className="mt-2 text-sm text-slate-400">
          Collected NSE corporate announcements ({total} matching records)
          mapped to listed stock tickers with automated sentiment scoring.
        </p>
      </section>

      <section className="rounded-xl border border-slate-800 bg-[#101827] p-5">
        <div className="grid gap-4 md:grid-cols-3">
          <div className="relative">
            <Search
              size={16}
              className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500"
            />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search title, company, or ticker..."
              className="w-full rounded-lg border border-slate-700 bg-[#0b1220] py-2.5 pl-10 pr-3 text-sm outline-none focus:border-emerald-400"
            />
          </div>

          <select
            value={sentiment}
            onChange={(e) => setSentiment(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#0b1220] px-3 py-2.5 text-sm text-slate-300 outline-none focus:border-emerald-400"
          >
            <option value="">All Sentiments</option>
            <option value="Positive">Positive</option>
            <option value="Neutral">Neutral</option>
            <option value="Negative">Negative</option>
          </select>

          <select
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#0b1220] px-3 py-2.5 text-sm text-slate-300 outline-none focus:border-emerald-400"
          >
            <option value="">All Categories</option>
            <option value="Financial Results">Financial Results</option>
            <option value="Delayed Filing">Delayed Filing</option>
            <option value="Profit Warning">Profit Warning</option>
            <option value="Dividend & AGM">Dividend &amp; AGM</option>
            <option value="Corporate Action">Corporate Action</option>
          </select>
        </div>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      <section className="grid gap-4 md:grid-cols-2">
        {items.map((item) => {
          const isExpanded = expandedId === item.id;
          return (
            <article
              key={item.id}
              className="flex flex-col justify-between rounded-xl border border-slate-800 bg-[#101827] p-5"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                      {item.category}
                    </span>
                    {item.year && (
                      <span className="text-[11px] text-slate-500">
                        {item.year}
                      </span>
                    )}
                    {item.has_extracted_text && (
                      <span className="inline-flex items-center gap-1 rounded bg-blue-500/10 px-2 py-0.5 text-[10px] font-medium text-blue-300">
                        <FileText size={11} /> Extracted PDF
                      </span>
                    )}
                  </div>

                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${sentimentBadgeClass(
                      item.sentiment
                    )}`}
                  >
                    {item.sentiment} ({item.sentiment_score >= 0 ? "+" : ""}
                    {item.sentiment_score})
                  </span>
                </div>

                <h3 className="mt-3 text-base font-semibold text-slate-100">
                  {item.title}
                </h3>

                <p className="mt-2 text-xs leading-5 text-slate-400">
                  {isExpanded && item.full_text ? item.full_text : item.excerpt}
                </p>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-3">
                <div className="flex flex-wrap gap-1.5">
                  {item.tickers.map((t) => (
                    <Link
                      key={t}
                      href={`/stocks/${encodeURIComponent(t)}`}
                      className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] font-semibold text-emerald-300 hover:bg-emerald-500/20"
                    >
                      {t}
                    </Link>
                  ))}
                  {item.tickers.length === 0 && (
                    <span className="text-[11px] text-slate-500">
                      Unmapped issuer
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-3">
                  {item.full_text && (
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedId(isExpanded ? null : item.id)
                      }
                      className="text-xs font-medium text-blue-300 hover:text-blue-200"
                    >
                      {isExpanded ? "Collapse text" : "Read extracted text"}
                    </button>
                  )}
                  {item.url && (
                    <a
                      href={item.url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-xs font-medium text-emerald-300 hover:text-emerald-200"
                    >
                      PDF <ExternalLink size={12} />
                    </a>
                  )}
                </div>
              </div>
            </article>
          );
        })}

        {!loading && items.length === 0 && (
          <div className="col-span-full rounded-xl border border-slate-800 bg-[#101827] p-12 text-center text-sm text-slate-500">
            <Newspaper size={28} className="mx-auto mb-2 text-slate-600" />
            No corporate announcements match your filters.
          </div>
        )}
      </section>
    </AppShell>
  );
}
