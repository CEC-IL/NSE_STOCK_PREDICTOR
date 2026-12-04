"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Activity, RefreshCw, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { AppShell } from "@/components/AppShell";
import {
  analyzeSentimentText,
  getSentimentSummary,
  type SentimentAnalyzeResult,
  type SentimentSummaryResponse,
} from "@/lib/api";
import { sentimentBadgeClass } from "@/lib/format";

const SAMPLE_PROMPTS = [
  {
    label: "Dividend & Profit Growth (SCOM)",
    title: "Safaricom PLC announces final dividend and strong profit growth",
    text: "The Board is pleased to announce record revenue and increase in profit for the financial year, recommending a final dividend.",
  },
  {
    label: "Delayed Filing & Investigation (SCAN)",
    title: "WPP Scangroup PLC — Delay in publication of audited financial statements",
    text: "The audit process has taken longer than anticipated due to an ongoing investigation, resulting in a delayed filing.",
  },
  {
    label: "Profit Warning (TPSE)",
    title: "TPS Eastern Africa PLC — Profit Warning Announcement",
    text: "The Board anticipates a decline in earnings and potential net loss due to adverse operating downturn.",
  },
];

export default function SentimentPage() {
  const [summary, setSummary] = useState<SentimentSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [titleInput, setTitleInput] = useState(SAMPLE_PROMPTS[0].title);
  const [textInput, setTextInput] = useState(SAMPLE_PROMPTS[0].text);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysis, setAnalysis] = useState<SentimentAnalyzeResult | null>(null);

  const loadSummary = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await getSentimentSummary();
      setSummary(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load sentiment summary"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let cancelled = false;
    async function init() {
      try {
        const res = await getSentimentSummary();
        if (!cancelled) {
          setSummary(res);
          setError("");
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load sentiment summary"
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void init();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleRefresh = () => {
    void loadSummary();
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!textInput.trim()) return;
    setAnalyzing(true);
    try {
      const res = await analyzeSentimentText(textInput, titleInput);
      setAnalysis(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed");
    } finally {
      setAnalyzing(false);
    }
  };

  const sentimentChartData = summary
    ? [
        {
          name: "Positive",
          count: summary.sentiment_counts.Positive ?? 0,
          fill: "#34d399",
        },
        {
          name: "Neutral",
          count: summary.sentiment_counts.Neutral ?? 0,
          fill: "#94a3b8",
        },
        {
          name: "Negative",
          count: summary.sentiment_counts.Negative ?? 0,
          fill: "#f87171",
        },
      ]
    : [];

  return (
    <AppShell
      breadcrumb="Workspace / Sentiment Analysis"
      title="Sentiment Studio"
      headerRight={
        <button
          onClick={handleRefresh}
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
          Kenyan Financial Lexicon &amp; Ticker Extraction
        </p>
        <h1 className="mt-2 text-2xl font-bold tracking-tight sm:text-3xl">
          Corporate Announcement Sentiment Analysis
        </h1>
        <p className="mt-2 text-sm text-slate-400">
          {summary?.data_note ||
            "Aggregate sentiment distribution from NSE disclosures plus interactive announcement text scoring."}
        </p>
      </section>

      {error && (
        <div className="rounded-lg border border-red-900 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Interactive Analyzer */}
      <section className="rounded-xl border border-slate-800 bg-[#101827] p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sparkles size={18} className="text-emerald-300" />
            <h3 className="font-semibold">
              Interactive Headline &amp; Filing Analyzer
            </h3>
          </div>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_PROMPTS.map((sample) => (
              <button
                key={sample.label}
                type="button"
                onClick={() => {
                  setTitleInput(sample.title);
                  setTextInput(sample.text);
                }}
                className="rounded-md border border-slate-700 bg-[#0b1220] px-2.5 py-1 text-xs text-slate-300 hover:border-emerald-400 hover:text-emerald-300"
              >
                {sample.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleAnalyze} className="mt-5 grid gap-5 lg:grid-cols-2">
          <div className="space-y-4">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-400">
                Headline / Disclosure Title
              </label>
              <input
                value={titleInput}
                onChange={(e) => setTitleInput(e.target.value)}
                placeholder="e.g. Equity Group Holdings PLC — Unaudited Results"
                className="w-full rounded-lg border border-slate-700 bg-[#0b1220] px-3.5 py-2.5 text-sm outline-none focus:border-emerald-400"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-400">
                Announcement Excerpt / Body
              </label>
              <textarea
                rows={4}
                value={textInput}
                onChange={(e) => setTextInput(e.target.value)}
                placeholder="Paste Kenyan business news or NSE corporate announcement text..."
                className="w-full rounded-lg border border-slate-700 bg-[#0b1220] px-3.5 py-2.5 text-sm outline-none focus:border-emerald-400"
              />
            </div>

            <button
              type="submit"
              disabled={analyzing}
              className="rounded-lg bg-emerald-400 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-emerald-300 disabled:opacity-50"
            >
              {analyzing ? "Scoring..." : "Analyze Sentiment & Extract Tickers"}
            </button>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#0b1220] p-5">
            <h4 className="text-sm font-semibold text-slate-200">
              Analysis Output
            </h4>
            {analysis ? (
              <div className="mt-4 space-y-4">
                <div className="flex flex-wrap items-center gap-3">
                  <span
                    className={`rounded-full border px-3 py-1 text-xs font-semibold ${sentimentBadgeClass(
                      analysis.sentiment
                    )}`}
                  >
                    {analysis.sentiment} (Score {analysis.score >= 0 ? "+" : ""}
                    {analysis.score})
                  </span>
                  <span className="rounded-md bg-slate-800 px-2.5 py-1 text-xs text-slate-300">
                    Category: {analysis.category}
                  </span>
                  <span className="text-xs text-slate-400">
                    Confidence: {(analysis.confidence * 100).toFixed(0)}%
                  </span>
                </div>

                <div>
                  <p className="text-xs text-slate-500">Matched NSE Tickers</p>
                  <div className="mt-1.5 flex flex-wrap gap-2">
                    {analysis.tickers.length > 0 ? (
                      analysis.tickers.map((t) => (
                        <Link
                          key={t}
                          href={`/stocks/${encodeURIComponent(t)}`}
                          className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/20"
                        >
                          {t} →
                        </Link>
                      ))
                    ) : (
                      <span className="text-xs text-slate-500">
                        No listed NSE ticker detected
                      </span>
                    )}
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-2 text-xs">
                  <div>
                    <p className="text-slate-500">Positive Signals</p>
                    <p className="mt-1 text-emerald-300">
                      {analysis.matched_positive.join(", ") || "None"}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Negative Signals</p>
                    <p className="mt-1 text-red-300">
                      {analysis.matched_negative.join(", ") || "None"}
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <p className="mt-8 text-center text-xs text-slate-500">
                Submit a headline or select a sample above to score sentiment
                and match NSE tickers.
              </p>
            )}
          </div>
        </form>
      </section>

      {/* Aggregate Charts & Ticker Sentiment */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <div className="flex items-center gap-2">
            <Activity size={18} className="text-emerald-300" />
            <h3 className="font-semibold">
              Archive Sentiment Distribution (
              {summary?.total_announcements ?? 0} disclosures)
            </h3>
          </div>

          <div className="mt-5 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={sentimentChartData}>
                <CartesianGrid stroke="#253247" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="#64748b" />
                <YAxis stroke="#64748b" />
                <Tooltip
                  contentStyle={{
                    background: "#101827",
                    border: "1px solid #334155",
                    borderRadius: 8,
                  }}
                />
                <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                  {sentimentChartData.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101827] p-6">
          <h3 className="font-semibold">Sentiment by Matched NSE Ticker</h3>
          <p className="mt-1 text-xs text-slate-500">
            Companies identified across collected NSE announcements
          </p>

          <div className="mt-4 max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-500">
                <tr>
                  <th className="py-2 font-medium">Ticker</th>
                  <th className="py-2 text-right font-medium">Mentions</th>
                  <th className="py-2 text-right font-medium">Pos / Neu / Neg</th>
                  <th className="py-2 text-right font-medium">Avg Score</th>
                </tr>
              </thead>
              <tbody>
                {(summary?.ticker_sentiment ?? []).map((t) => (
                  <tr
                    key={t.code}
                    className="border-b border-slate-800/70 last:border-0"
                  >
                    <td className="py-2.5 font-semibold text-emerald-300">
                      <Link href={`/stocks/${encodeURIComponent(t.code)}`}>
                        {t.code}
                      </Link>
                    </td>
                    <td className="py-2.5 text-right tabular-nums">
                      {t.mentions}
                    </td>
                    <td className="py-2.5 text-right tabular-nums text-slate-400">
                      {t.positive} / {t.neutral} / {t.negative}
                    </td>
                    <td
                      className={`py-2.5 text-right tabular-nums font-medium ${
                        t.avg_score > 0
                          ? "text-emerald-400"
                          : t.avg_score < 0
                            ? "text-red-400"
                            : "text-slate-400"
                      }`}
                    >
                      {t.avg_score >= 0 ? "+" : ""}
                      {t.avg_score.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </AppShell>
  );
}
