"use client";

import { useEffect, useState, type ReactNode } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Database,
  LayoutDashboard,
  Menu,
  Newspaper,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
  X,
} from "lucide-react";

import { getApiHealth } from "@/lib/api";

type ApiStatus = "checking" | "connected" | "disconnected";

const navigation = [
  { name: "Dashboard", href: "/", icon: LayoutDashboard },
  { name: "Stocks", href: "/stocks", icon: TrendingUp },
  { name: "Predictions", href: "/predictions", icon: BrainCircuit },
  { name: "Sentiment Analysis", href: "/sentiment", icon: Activity },
  { name: "News & Announcements", href: "/news", icon: Newspaper },
  { name: "Model Performance", href: "/models", icon: BarChart3 },
  { name: "Data Management", href: "/data", icon: Database },
];

interface AppShellProps {
  breadcrumb: string;
  title: string;
  headerRight?: ReactNode;
  children: ReactNode;
}

export function AppShell({
  breadcrumb,
  title,
  headerRight,
  children,
}: AppShellProps) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiStatus, setApiStatus] = useState<ApiStatus>("checking");
  const [apiMessage, setApiMessage] = useState("Checking backend connection");

  useEffect(() => {
    let cancelled = false;

    async function checkHealth() {
      try {
        const health = await getApiHealth();
        if (cancelled) return;
        setApiStatus("connected");
        setApiMessage(`${health.backend} is operational`);
      } catch {
        if (cancelled) return;
        setApiStatus("disconnected");
        setApiMessage("Backend offline");
      }
    }

    void checkHealth();
    return () => {
      cancelled = true;
    };
  }, []);

  const isNavActive = (href: string) => {
    if (href === "/") return pathname === "/";
    return pathname === href || pathname.startsWith(`${href}/`);
  };

  const sidebarContent = (
    <>
      <div className="flex h-20 items-center justify-between border-b border-slate-800 px-6">
        <Link href="/" className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-400 text-slate-950">
            <Activity size={23} strokeWidth={2.5} />
          </div>
          <div>
            <p className="text-sm font-bold tracking-wide text-slate-100">
              NSE ANALYTICS
            </p>
            <p className="text-xs text-slate-500">Decision Support</p>
          </div>
        </Link>

        <button
          type="button"
          onClick={() => setMobileOpen(false)}
          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white lg:hidden"
          aria-label="Close navigation"
        >
          <X size={18} />
        </button>
      </div>

      <div className="px-4 py-6">
        <p className="mb-3 px-3 text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-500">
          Workspace
        </p>

        <nav className="space-y-1">
          {navigation.map((item) => {
            const Icon = item.icon;
            const active = isNavActive(item.href);

            return (
              <Link
                key={item.name}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition ${
                  active
                    ? "bg-emerald-400/10 font-medium text-emerald-300"
                    : "text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <Icon size={18} />
                {item.name}
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="mt-auto border-t border-slate-800 p-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-emerald-300">
            <ShieldCheck size={16} />
            Research Platform
          </div>
          <p className="mt-2 text-xs leading-5 text-slate-500">
            Historical NSE data (2007–2025), multi-horizon ML forecasts,
            TreeSHAP drivers &amp; news sentiment.
          </p>
        </div>
      </div>
    </>
  );

  return (
    <main className="min-h-screen bg-[#080d18] text-slate-100">
      <div className="flex min-h-screen">
        <aside className="hidden w-64 shrink-0 border-r border-slate-800 bg-[#0b1220] lg:flex lg:flex-col">
          {sidebarContent}
        </aside>

        {mobileOpen && (
          <div className="fixed inset-0 z-50 flex lg:hidden">
            <div
              className="fixed inset-0 bg-black/70"
              onClick={() => setMobileOpen(false)}
            />
            <aside className="relative z-10 flex w-64 flex-col border-r border-slate-800 bg-[#0b1220]">
              {sidebarContent}
            </aside>
          </div>
        )}

        <section className="min-w-0 flex-1 flex flex-col">
          <header className="flex h-20 items-center justify-between border-b border-slate-800 px-5 sm:px-8">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-lg border border-slate-800 p-2 text-slate-400 hover:text-white lg:hidden"
                aria-label="Open navigation"
              >
                <Menu size={18} />
              </button>
              <div>
                <p className="text-xs text-slate-500">{breadcrumb}</p>
                <h2 className="mt-0.5 text-lg font-semibold">{title}</h2>
              </div>
            </div>

            <div className="flex items-center gap-3">
              <div className="hidden items-center gap-2 rounded-full border border-slate-800 px-3 py-1.5 sm:flex">
                <span
                  className={`h-2 w-2 rounded-full ${
                    apiStatus === "connected"
                      ? "bg-emerald-400"
                      : apiStatus === "disconnected"
                        ? "bg-red-400"
                        : "bg-amber-400"
                  }`}
                />
                <span className="text-xs text-slate-400">{apiMessage}</span>
              </div>

              {headerRight}
            </div>
          </header>

          <div className="mx-auto w-full max-w-[1600px] flex-1 space-y-8 p-5 sm:p-8">
            {children}
          </div>

          <footer className="mt-auto border-t border-slate-800 bg-[#0b1220]/60 px-5 py-5 sm:px-8">
            <div className="mx-auto flex max-w-[1600px] flex-col gap-2 text-xs text-slate-500 md:flex-row md:items-center md:justify-between">
              <div className="flex items-start gap-2">
                <ShieldAlert
                  size={15}
                  className="mt-0.5 shrink-0 text-amber-400"
                />
                <p>
                  <strong className="text-slate-300">CMA Disclaimer:</strong>{" "}
                  Forecasts are for internal research and decision support only.
                  They are not investment advice, and past performance does not
                  guarantee future results. Consult a licensed Capital Markets
                  Authority (CMA) adviser before making investment decisions.
                </p>
              </div>
              <p className="shrink-0 text-slate-600">
                NSE Prediction &amp; Sentiment Platform
              </p>
            </div>
          </footer>
        </section>
      </div>
    </main>
  );
}
