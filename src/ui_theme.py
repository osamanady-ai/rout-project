"""Premium Dark AI SaaS Design System & Reusable UI Components.

Inspired by modern commercial analytics workspaces (Linear, Stripe, Vercel):
deep obsidian navy canvas, translucent glass cards, crisp violet & electric blue accents,
clean Lucide-style inline SVG icons, consistent Plotly dark theme, and zero Markdown
indentation bugs via `render_html()`.
"""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st


PALETTE = {
    "bg": "#070B14",
    "bg_elevated": "#0B1020",
    "surface": "rgba(17, 24, 39, 0.78)",
    "surface_solid": "#111827",
    "surface_hover": "rgba(24, 33, 53, 0.92)",
    "border": "rgba(148, 163, 184, 0.14)",
    "border_accent": "rgba(124, 92, 255, 0.42)",
    "ink": "#F1F5F9",
    "ink_secondary": "#94A3B8",
    "ink_muted": "#64748B",
    "primary": "#7C5CFF",      # Royal violet
    "secondary": "#38BDF8",    # Electric sky blue
    "blue": "#3B82F6",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#F43F5E",
}

SEGMENT_ORDER: List[str] = [
    "VIP Wealth Customers",
    "Repeat Active Customers",
    "Core Everyday Customers",
    "Near-Zero Balance",
    "Low-Spend Inactive",
    "Affluent Savers",
]

SEGMENT_COLORS: Dict[str, str] = {
    "VIP Wealth Customers": "#7C5CFF",
    "Repeat Active Customers": "#38BDF8",
    "Core Everyday Customers": "#10B981",
    "Near-Zero Balance": "#F43F5E",
    "Low-Spend Inactive": "#F59E0B",
    "Affluent Savers": "#2DD4BF",
}

# Crisp inline Lucide-style SVG icons
ICONS: Dict[str, str] = {
    "users": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "revenue": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v20"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "bag": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2 3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4Z"/><path d="M3 6h18"/><path d="M16 10a4 4 0 0 1-8 0"/></svg>',
    "layers": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "spark": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/></svg>',
    "trending": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "activity": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "target": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "shield": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "database": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>',
    "search": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "chart": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>',
    "arrow_up": '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 7-7 7 7"/><path d="M12 19V5"/></svg>',
    "arrow_down": '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14"/><path d="m19 12-7 7-7-7"/></svg>',
}


def svg_icon(name: str) -> str:
    return ICONS.get(name, ICONS["spark"])


def render_html(html: str) -> None:
    """Render HTML cleanly with zero leading whitespace so CommonMark never wraps it as code."""
    cleaned = "\n".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def apply_theme(page_title: str = "SegmentAI") -> None:
    """Inject the dark AI SaaS CSS design system into the current Streamlit page."""
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600&display=swap');

        :root {
            --sa-bg: #070B14;
            --sa-sidebar: #0B1020;
            --sa-card: rgba(17, 24, 39, 0.78);
            --sa-card-hover: rgba(24, 33, 53, 0.92);
            --sa-border: rgba(148, 163, 184, 0.14);
            --sa-border-hover: rgba(124, 92, 255, 0.42);
            --sa-ink: #F1F5F9;
            --sa-ink-2: #94A3B8;
            --sa-muted: #64748B;
            --sa-violet: #7C5CFF;
            --sa-sky: #38BDF8;
            --sa-blue: #3B82F6;
            --sa-green: #10B981;
            --sa-amber: #F59E0B;
            --sa-rose: #F43F5E;
            --sa-grad: linear-gradient(135deg, #7C5CFF 0%, #3B82F6 100%);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--sa-ink);
        }

        /* Deep navy atmospheric canvas with subtle radial glow */
        .stApp {
            background:
                radial-gradient(ellipse 65% 45% at 15% -5%, rgba(124, 92, 255, 0.14), transparent 60%),
                radial-gradient(ellipse 55% 40% at 90% 5%, rgba(56, 189, 248, 0.09), transparent 55%),
                var(--sa-bg);
            color: var(--sa-ink);
        }

        header[data-testid="stHeader"] {
            background: transparent !important;
            backdrop-filter: none !important;
            border-bottom: none !important;
            height: 2.6rem !important;
            min-height: 2.6rem !important;
        }
        /* Hide empty local Deploy button & distracting running-figure widget */
        div[data-testid="stAppDeployButton"],
        div[data-testid="stStatusWidget"] {
            display: none !important;
        }
        /* Clean balanced top spacing — zero overlap with header toolbar */
        .main .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 2.75rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px !important;
        }
        /* Keep sidebar brand aligned comfortably at top */
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            height: 2.4rem !important;
            min-height: 2.4rem !important;
            padding: 0.45rem 0.75rem 0 0.75rem !important;
        }
        /* Keep sidebar brand cleanly ABOVE nav links */
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            display: flex;
            flex-direction: column;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            order: 0;
            padding: 0.6rem 0.75rem 0.1rem 0.75rem;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            order: 1;
            padding-top: 0.2rem;
            padding-bottom: 0.1rem;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
            order: 2;
            padding-top: 0.2rem;
        }
        /* Signature pill cleanly pinned at the bottom of the sidebar content */
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::after {
            content: "Eng.Osama Nady";
            order: 99;
            display: block;
            margin: 1rem 0.9rem 1.25rem 0.9rem;
            padding: 0.55rem 0.85rem;
            border-radius: 10px;
            border: 1px solid rgba(56, 189, 248, 0.45);
            background: linear-gradient(135deg, rgba(124, 92, 255, 0.22) 0%, rgba(56, 189, 248, 0.16) 100%);
            text-align: center;
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 0.94rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            color: #38BDF8 !important;
            text-shadow: 0 0 12px rgba(56, 189, 248, 0.65);
            box-shadow: 0 0 18px rgba(124, 92, 255, 0.22);
        }
        /* Make multiselect chips compact & neat */
        span[data-baseweb="tag"] {
            background: rgba(124, 92, 255, 0.22) !important;
            border: 1px solid rgba(124, 92, 255, 0.42) !important;
            border-radius: 7px !important;
            font-size: 0.78rem !important;
        }

        /* Scrollbar polish */
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: #070B14; }
        ::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 999px; }
        ::-webkit-scrollbar-thumb:hover { background: #334155; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B1020 0%, #070B14 100%);
            border-right: 1px solid var(--sa-border);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
            padding-top: 0.4rem;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
            border-radius: 10px;
            padding: 0.52rem 0.8rem;
            margin: 2px 0;
            color: #94A3B8;
            font-weight: 500;
            font-size: 0.9rem;
            border: 1px solid transparent;
            transition: all 0.18s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
            background: rgba(148, 163, 184, 0.08);
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: linear-gradient(135deg, rgba(124, 92, 255, 0.22) 0%, rgba(59, 130, 246, 0.12) 100%);
            border: 1px solid rgba(124, 92, 255, 0.38);
            color: #FFFFFF;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {
            color: #64748B;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.7rem 0.75rem 0.2rem 0.75rem;
        }

        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
            color: var(--sa-ink) !important;
            letter-spacing: -0.02em;
        }

        /* Sidebar Brand */
        .sa-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.2rem 0.35rem 1.05rem 0.35rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid var(--sa-border);
        }
        .sa-brand-logo {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: var(--sa-grad);
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 8px 20px rgba(124, 92, 255, 0.32);
            flex-shrink: 0;
        }
        .sa-brand-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            font-size: 1.02rem;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .sa-brand-sub {
            font-size: 0.73rem;
            color: #94A3B8;
            line-height: 1.2;
        }

        .sa-sidebar-status {
            margin-top: 1.1rem;
            padding: 0.9rem;
            border-radius: 12px;
            background: rgba(17, 24, 39, 0.8);
            border: 1px solid var(--sa-border);
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.55;
        }
        .sa-status-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            box-shadow: 0 0 8px #10B981;
            margin-right: 6px;
            vertical-align: middle;
        }
        .sa-sidebar-status strong { color: #F1F5F9; }

        /* Top bar inside each page */
        .sa-topbar {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.25rem;
            flex-wrap: wrap;
            padding: 0.3rem 0 1.25rem 0;
            margin-bottom: 1.35rem;
            border-bottom: 1px solid var(--sa-border);
        }
        .sa-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.85rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
            letter-spacing: -0.025em;
            margin: 0 0 0.35rem 0;
        }
        .sa-subtitle {
            font-size: 0.94rem;
            color: #94A3B8;
            margin: 0;
            max-width: 760px;
            line-height: 1.5;
        }
        .sa-topbar-meta {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .sa-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.7rem;
            border-radius: 999px;
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid var(--sa-border);
            color: #CBD5E1;
            font-size: 0.76rem;
            font-weight: 500;
            white-space: nowrap;
        }
        .sa-chip-violet {
            background: rgba(124, 92, 255, 0.14);
            border-color: rgba(124, 92, 255, 0.38);
            color: #C4B5FD;
        }

        /* KPI grid & glass cards */
        .sa-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.35rem;
        }
        /* Compact ring gauge grid that fits 5-6 rings cleanly without right-edge clipping */
        .sa-ring-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 0.8rem;
            margin-bottom: 1.35rem;
        }
        .sa-kpi {
            background: var(--sa-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--sa-border);
            border-radius: 14px;
            padding: 1.1rem 1.15rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: border-color 0.2s ease, transform 0.2s ease, background 0.2s ease;
        }
        .sa-kpi:hover {
            border-color: var(--sa-border-hover);
            background: var(--sa-card-hover);
            transform: translateY(-1px);
        }
        .sa-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.7rem;
        }
        .sa-kpi-icon {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
        }
        .sa-trend {
            display: inline-flex;
            align-items: center;
            gap: 3px;
            padding: 0.2rem 0.5rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        .sa-trend-up { background: rgba(16, 185, 129, 0.14); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.28); }
        .sa-trend-down { background: rgba(244, 63, 94, 0.14); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.28); }
        .sa-trend-neutral { background: rgba(148, 163, 184, 0.12); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.2); }
        .sa-kpi-label {
            font-size: 0.8rem;
            font-weight: 500;
            color: #94A3B8;
            margin-bottom: 0.22rem;
        }
        .sa-kpi-value {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.6rem;
            font-weight: 700;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            margin-bottom: 0.28rem;
        }
        .sa-kpi-note {
            font-size: 0.76rem;
            color: #64748B;
            line-height: 1.35;
        }

        /* Crisp borderless dark glass tables (zero horizontal clipping) */
        .sa-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 0.45rem;
            font-size: 0.86rem;
            font-variant-numeric: tabular-nums;
        }
        .sa-table th {
            text-align: left;
            font-size: 0.76rem;
            font-weight: 600;
            color: #94A3B8;
            padding: 0.58rem 0.65rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
            white-space: nowrap;
        }
        .sa-table td {
            padding: 0.68rem 0.65rem;
            color: #E2E8F0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
            vertical-align: middle;
        }
        .sa-table tr:last-child td {
            border-bottom: none;
        }
        .sa-table tr:hover td {
            background: rgba(124, 92, 255, 0.06);
        }
        .sa-table td.num, .sa-table th.num {
            text-align: right;
            white-space: nowrap;
        }
        .sa-table td.muted {
            color: #94A3B8;
            font-size: 0.8rem;
        }

        /* Consistent glass card padding & vertical stretch */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            height: 100%;
        }

        /* Glass panels */
        .sa-panel {
            background: var(--sa-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--sa-border);
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            margin-bottom: 1rem;
            height: 100%;
            display: flex;
            flex-direction: column;
            box-sizing: border-box;
        }
        .sa-panel-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.02rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 0 0 0.28rem 0;
        }
        .sa-panel-desc {
            font-size: 0.86rem;
            color: #94A3B8;
            margin: 0;
            line-height: 1.5;
        }

        /* Segment cards */
        .sa-seg-card {
            background: var(--sa-card);
            backdrop-filter: blur(12px);
            border: 1px solid var(--sa-border);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.9rem;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .sa-seg-card:hover {
            border-color: rgba(148, 163, 184, 0.3);
            transform: translateY(-1px);
        }
        .sa-seg-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin-bottom: 0.65rem;
        }
        .sa-seg-name {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            font-size: 1rem;
            color: #F8FAFC;
        }
        .sa-seg-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }
        .sa-seg-metrics {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.6rem;
            padding: 0.7rem 0;
            margin: 0.55rem 0;
            border-top: 1px solid var(--sa-border);
            border-bottom: 1px solid var(--sa-border);
        }
        .sa-metric-lbl { font-size: 0.72rem; color: #64748B; }
        .sa-metric-val {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 0.94rem;
            font-weight: 600;
            color: #F1F5F9;
            font-variant-numeric: tabular-nums;
        }
        .sa-body {
            font-size: 0.85rem;
            color: #94A3B8;
            line-height: 1.55;
            margin: 0;
        }

        /* Hero prediction/profile card */
        .sa-hero {
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.92) 0%, rgba(15, 23, 42, 0.84) 100%);
            border: 1px solid var(--sa-border);
            border-radius: 16px;
            padding: 1.45rem 1.5rem;
            margin-bottom: 1.1rem;
        }
        .sa-hero-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.7rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0.45rem 0 0.45rem 0;
        }

        /* Insight cards */
        .sa-insight {
            background: var(--sa-card);
            border: 1px solid var(--sa-border);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            height: 100%;
            margin-bottom: 0.85rem;
        }
        .sa-insight-metric {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.2rem;
            font-weight: 700;
            margin: 0.25rem 0 0.4rem 0;
            font-variant-numeric: tabular-nums;
        }

        /* Action lists */
        .sa-list {
            margin: 0.55rem 0 0 0;
            padding-left: 1.15rem;
            color: #CBD5E1;
            font-size: 0.86rem;
            line-height: 1.65;
        }
        .sa-list li { margin-bottom: 0.2rem; }

        /* Empty state */
        .sa-empty {
            text-align: center;
            padding: 2.5rem 1.5rem;
            border-radius: 14px;
            background: var(--sa-card);
            border: 1px dashed rgba(148, 163, 184, 0.28);
            color: #94A3B8;
        }
        .sa-empty-title {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.05rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 0.5rem 0 0.3rem 0;
        }

        /* Section divider heading */
        .sa-section {
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.12rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 1.25rem 0 0.7rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        /* Streamlit native widget refinements for dark SaaS feel */
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--sa-border);
            border-radius: 12px;
            overflow: hidden;
            background: var(--sa-surface-solid);
        }
        div[data-testid="stExpander"] {
            background: var(--sa-card);
            border: 1px solid var(--sa-border);
            border-radius: 12px;
        }
        div[data-testid="stForm"] {
            background: var(--sa-card);
            border: 1px solid var(--sa-border);
            border-radius: 14px;
            padding: 1.25rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 1px solid var(--sa-border);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            color: #94A3B8;
            font-weight: 500;
            padding: 0.5rem 0.9rem;
        }
        .stTabs [aria-selected="true"] {
            color: #FFFFFF !important;
            background: rgba(124, 92, 255, 0.14) !important;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            border: 1px solid var(--sa-border);
            background: rgba(17, 24, 39, 0.85);
            color: #E2E8F0;
            font-weight: 500;
            transition: all 0.18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: rgba(124, 92, 255, 0.5);
            background: rgba(30, 41, 59, 0.95);
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"] {
            background: var(--sa-grad) !important;
            border: none !important;
            color: #FFFFFF !important;
            font-weight: 600;
            box-shadow: 0 6px 20px rgba(124, 92, 255, 0.3);
        }
        .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            box-shadow: 0 8px 24px rgba(124, 92, 255, 0.42);
        }
        div[data-baseweb="select"] > div,
        div[data-testid="stTextInput"] input,
        div[data-testid="stNumberInput"] input {
            background-color: rgba(11, 16, 32, 0.9) !important;
            border-color: rgba(148, 163, 184, 0.2) !important;
            color: #F1F5F9 !important;
            border-radius: 10px !important;
        }
        div[data-testid="stMetric"] {
            background: var(--sa-card);
            border: 1px solid var(--sa-border);
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        </style>
        """
    )


def render_sidebar_brand(metadata: Dict[str, Any] | None = None) -> None:
    """Render the chosen SegmentAI Customer Cluster Orbit logo & title in the sidebar."""
    import base64
    from pathlib import Path

    logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        icon_html = (
            f'<img src="data:image/png;base64,{b64}" alt="SegmentAI" '
            'style="width:46px;height:46px;border-radius:12px;display:block;object-fit:cover;'
            'box-shadow:0 8px 22px rgba(124,92,255,0.38);flex-shrink:0;" />'
        )
    else:
        icon_html = '<div class="sa-brand-logo">S</div>'

    with st.sidebar:
        render_html(
            f"""
            <div class="sa-brand" style="padding:0.15rem 0.25rem 0.9rem 0.25rem;margin-bottom:0.25rem;">
                {icon_html}
                <div class="sa-brand-title" style="font-size:1.3rem;letter-spacing:-0.02em;">SegmentAI</div>
            </div>
            """
        )


def render_sidebar_status(metadata: Dict[str, Any] | None = None) -> None:
    """Render the live model health card in the sidebar footer."""
    if not metadata:
        return
    with st.sidebar:
        render_html(
            f"""
            <div class="sa-sidebar-status">
                <div><span class="sa-status-dot"></span><strong>Model Active</strong></div>
                <div style="margin-top:0.35rem;">
                    Algorithm: <strong>{metadata.get('model_type', 'K-Means')}</strong> (k = {metadata.get('chosen_k', '—')})<br>
                    Silhouette: <strong>{metadata.get('silhouette', '—')}</strong><br>
                    Customers: <strong>{metadata.get('total_customers', 0):,}</strong><br>
                    Snapshot: {metadata.get('snapshot_date', '—')}
                </div>
            </div>
            """
        )


def render_topbar(
    title: str,
    subtitle: str,
    badges: List[Dict[str, str]] | None = None,
) -> None:
    """Render a crisp SaaS top bar with page title, description, and context chips."""
    chips_html = ""
    if badges:
        items = []
        for b in badges:
            cls = "sa-chip sa-chip-violet" if b.get("accent") else "sa-chip"
            items.append(f'<span class="{cls}">{b["text"]}</span>')
        chips_html = f'<div class="sa-topbar-meta">{"".join(items)}</div>'
    render_html(
        f"""
        <div class="sa-topbar">
            <div>
                <h1 class="sa-title">{title}</h1>
                <p class="sa-subtitle">{subtitle}</p>
            </div>
            {chips_html}
        </div>
        """
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Backward-compatible alias forwarding to render_topbar."""
    render_topbar(title, subtitle)


def svg_sparkline(
    values: List[float],
    color: str = "#7C5CFF",
    width: int = 120,
    height: int = 34,
) -> str:
    """Generate a crisp inline SVG sparkline with soft gradient fill from real values."""
    if not values or len(values) < 2:
        return ""
    vmin, vmax = min(values), max(values)
    span = (vmax - vmin) if vmax > vmin else 1.0
    pad = 3
    usable_w = width - pad * 2
    usable_h = height - pad * 2
    step = usable_w / (len(values) - 1)
    pts = [
        (round(pad + i * step, 1), round(pad + usable_h - ((v - vmin) / span) * usable_h, 1))
        for i, v in enumerate(values)
    ]
    line_d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
    area_d = f"{line_d} L{pts[-1][0]},{height} L{pts[0][0]},{height} Z"
    grad_id = f"sg_{abs(hash((color, len(values), round(values[-1], 2)))) % 999999}"
    lx, ly = pts[-1]
    return (
        f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
        f'style="display:block;margin-top:0.45rem;">'
        f'<defs><linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{color}" stop-opacity="0.38"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="0.0"/>'
        f'</linearGradient></defs>'
        f'<path d="{area_d}" fill="url(#{grad_id})"/>'
        f'<path d="{line_d}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="{lx}" cy="{ly}" r="2.8" fill="{color}"/>'
        f'</svg>'
    )


def svg_ring_gauge(
    pct: float,
    label: str,
    value_text: str,
    color: str = "#7C5CFF",
    subtitle: str = "",
    size: int = 86,
) -> str:
    """Generate a glowing circular SVG progress ring gauge for metrics & percentiles."""
    clamped = max(0.0, min(100.0, float(pct)))
    r = 34
    circ = 2 * 3.14159265 * r
    dash = circ * (clamped / 100.0)
    sub_html = f'<div style="font-size:0.72rem;color:#64748B;margin-top:2px;">{subtitle}</div>' if subtitle else ""
    return (
        f'<div class="sa-kpi" style="text-align:center;padding:1rem 0.75rem;">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 84 84" style="margin:0 auto;display:block;">'
        f'<circle cx="42" cy="42" r="{r}" fill="none" stroke="rgba(148,163,184,0.14)" stroke-width="7"/>'
        f'<circle cx="42" cy="42" r="{r}" fill="none" stroke="{color}" stroke-width="7" '
        f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {circ:.1f}" transform="rotate(-90 42 42)" '
        f'style="filter:drop-shadow(0 0 6px {color}66);"/>'
        f'<text x="42" y="46" text-anchor="middle" fill="#F8FAFC" '
        f'style="font-family:Plus Jakarta Sans,sans-serif;font-size:13.5px;font-weight:700;">{value_text}</text>'
        f'</svg>'
        f'<div style="font-size:0.8rem;font-weight:600;color:#E2E8F0;margin-top:0.55rem;">{label}</div>'
        f'{sub_html}'
        f'</div>'
    )


def render_kpi_strip(items: List[Dict[str, Any]]) -> None:
    """Render a responsive glass KPI grid with optional SVG icons, trends & mini sparklines."""
    cards: List[str] = []
    for item in items:
        icon_name = item.get("icon", "spark")
        icon_bg = item.get("icon_bg", "linear-gradient(135deg, #7C5CFF 0%, #3B82F6 100%)")
        trend_text = item.get("trend")
        trend_dir = item.get("trend_dir", "neutral")
        trend_html = ""
        if trend_text:
            if trend_dir == "up":
                trend_html = f'<span class="sa-trend sa-trend-up">{svg_icon("arrow_up")} {trend_text}</span>'
            elif trend_dir == "down":
                trend_html = f'<span class="sa-trend sa-trend-down">{svg_icon("arrow_down")} {trend_text}</span>'
            else:
                trend_html = f'<span class="sa-trend sa-trend-neutral">{trend_text}</span>'
        note_html = f'<div class="sa-kpi-note">{item["note"]}</div>' if item.get("note") else ""
        spark_html = ""
        if item.get("sparkline"):
            spark_html = svg_sparkline(
                item["sparkline"],
                color=item.get("spark_color", "#7C5CFF"),
            )
        cards.append(
            f'<div class="sa-kpi">'
            f'<div class="sa-kpi-top">'
            f'<div class="sa-kpi-icon" style="background:{icon_bg};">{svg_icon(icon_name)}</div>'
            f'{trend_html}'
            f'</div>'
            f'<div class="sa-kpi-label">{item["label"]}</div>'
            f'<div class="sa-kpi-value">{item["value"]}</div>'
            f'{note_html}'
            f'{spark_html}'
            f'</div>'
        )
    render_html(f'<div class="sa-kpi-grid">{"".join(cards)}</div>')


def render_section(title: str, icon: str | None = None) -> None:
    """Render a clean section heading with optional inline SVG icon."""
    icon_html = f'<span style="color:#7C5CFF;display:inline-flex;">{svg_icon(icon)}</span>' if icon else ""
    render_html(f'<div class="sa-section">{icon_html}{title}</div>')


def render_empty_state(title: str, description: str) -> None:
    """Render a helpful dark-mode empty state card."""
    render_html(
        f"""
        <div class="sa-empty">
            <div style="color:#7C5CFF;">{svg_icon("search")}</div>
            <div class="sa-empty-title">{title}</div>
            <div style="font-size:0.86rem;">{description}</div>
        </div>
        """
    )


def style_plotly(
    fig: go.Figure,
    height: int = 360,
    title: str | None = None,
    legend_bottom: bool = True,
) -> go.Figure:
    """Apply a cohesive, high-contrast dark SaaS theme with zero title/legend collisions."""
    has_pie = any(t.type == "pie" for t in fig.data)
    has_legend = bool(fig.layout.showlegend is not False) and (len(fig.data) > 1 or has_pie)
    bottom_margin = 84 if (has_legend and has_pie) else (72 if (has_legend and legend_bottom) else 34)
    top_margin = 56 if title else 24

    layout_kwargs: Dict[str, Any] = {
        "template": "plotly_dark",
        "height": height,
        "paper_bgcolor": "rgba(17, 24, 39, 0.72)",
        "plot_bgcolor": "rgba(11, 16, 32, 0.0)",
        "font": dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        "margin": dict(l=22, r=22, t=top_margin, b=bottom_margin),
        "hoverlabel": dict(
            bgcolor="#0F172A",
            bordercolor="rgba(124, 92, 255, 0.5)",
            font=dict(color="#F8FAFC", family="Inter, sans-serif", size=12),
        ),
    }
    if has_legend and legend_bottom:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.10 if has_pie else -0.22,
            xanchor="center",
            x=0.5,
            title_text="",
            font=dict(size=11.5, color="#CBD5E1"),
            bgcolor="rgba(0,0,0,0)",
            itemwidth=30,
        )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            x=0.02,
            y=0.96,
            xanchor="left",
            yanchor="top",
            pad=dict(b=12),
            font=dict(family="Plus Jakarta Sans, sans-serif", size=14.5, color="#F1F5F9"),
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(148, 163, 184, 0.16)",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(148, 163, 184, 0.18)",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#94A3B8"),
    )
    return fig


def format_usd_compact(amount: float) -> str:
    """Format large USD amounts cleanly as $B, $M, $K, or $."""
    abs_val = abs(amount)
    if abs_val >= 1e9:
        return f"${amount / 1e9:,.2f}B"
    if abs_val >= 1e6:
        return f"${amount / 1e6:,.2f}M"
    if abs_val >= 1e3:
        return f"${amount / 1e3:,.1f}K"
    return f"${amount:,.2f}"


def ordered_segments(segments: List[str]) -> List[str]:
    """Return segment names sorted in canonical business-value order."""
    rank = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    return sorted(segments, key=lambda s: rank.get(s, 999))
