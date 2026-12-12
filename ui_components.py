"""Reusable UI components and deep-indigo/royal-blue Plotly visualizations for FlightInsight."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from scipy.stats import binom

# ==========================================
# IMAGE 4 INSPIRED DESIGN TOKENS
# ==========================================

COLORS = {
    "bg_main": "#080C24",
    "bg_sidebar": "#080C20",
    "bg_surface": "#141735",
    "bg_card": "#10142E",
    "bg_card_alt": "#171B38",
    "bg_elevated": "#1B2041",
    "blue_primary": "#0847F5",
    "blue_royal": "#1648FF",
    "blue_soft": "#5E87FF",
    "indigo": "#2414D9",
    "violet": "#3934E8",
    "text_primary": "#F7F8FF",
    "text_secondary": "#9397B5",
    "text_muted": "#777C9E",
    "border": "#24294A",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}

SVG_ICONS = {
    "plane": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor">'
        '<path d="M21 16v-2l-8-5V3.5c0-.83-.67-1.5-1.5-1.5S10 2.67 10 3.5V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5l8 2.5z"/>'
        "</svg>"
    ),
    "plane_right": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="#F7F8FF">'
        '<path d="M21 16v-2l-8-5V3.5c0-.83-.67-1.5-1.5-1.5S10 2.67 10 3.5V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5l8 2.5z" transform="rotate(90 12 12)"/>'
        "</svg>"
    ),
    "database": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/>'
        '<path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>'
    ),
    "clock": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
    ),
    "alert": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
    ),
    "check": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
    "shield": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>'
    ),
    "chart": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
    ),
    "radar": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><path d="M12 3v4"/></svg>'
    ),
}


def load_css(css_path: str = "styles.css") -> None:
    """Inject external CSS into the Streamlit app."""
    path = Path(css_path)
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_compact_header(
    title: str,
    subtitle: str = "",
    badge_text: str = "NYC Flights 2013 · Historical Data",
) -> None:
    """Render a compact Navio-inspired dashboard header."""
    sub_html = f'<p class="fi-topbar-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="fi-topbar">
            <div>
                <h1 class="fi-topbar-title">{title}</h1>
                {sub_html}
            </div>
            <div class="fi-topbar-pill">
                <span class="fi-topbar-dot"></span>
                <span>{badge_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: Optional[str] = None) -> None:
    """Render a compact section heading."""
    st.markdown(f'<div class="fi-section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="fi-section-sub">{subtitle}</p>', unsafe_allow_html=True)


def render_featured_dataset_card(
    total_flights: int,
    airlines_count: int,
    airports: dict,
) -> None:
    """Render the boarding-card-inspired historical NYC Flights 2013 card."""
    st.markdown(
        f"""
        <div class="fi-card" style="min-height: 256px; display:flex; flex-direction:column; justify-content:space-between;">
            <svg width="260" height="72" viewBox="0 0 260 72" style="position:absolute; bottom:-12px; left:50%; transform:translateX(-50%); opacity:0.22; pointer-events:none;">
                <ellipse cx="130" cy="88" rx="125" ry="68" fill="#1648FF"/>
                <ellipse cx="130" cy="88" rx="95" ry="50" fill="none" stroke="#5E87FF" stroke-width="1" stroke-dasharray="4 4"/>
            </svg>
            <div>
                <div class="fi-featured-top">
                    <span class="fi-card-eyebrow">HISTORICAL DATASET · 2013</span>
                    <span class="fi-card-eyebrow">NYC DEPARTURES</span>
                </div>
                <div class="fi-airports-row">
                    <div>
                        <div class="fi-airport-code">JFK</div>
                        <div class="fi-airport-sub">JFK ({airports.get('JFK', 0):,})</div>
                    </div>
                    <div class="fi-flight-track">
                        <div class="fi-track-line">
                            <div class="fi-track-solid"></div>
                            {SVG_ICONS["plane_right"]}
                            <div class="fi-track-dashed"></div>
                        </div>
                        <div class="fi-track-caption" style="white-space:nowrap;">{total_flights:,} FLIGHTS</div>
                    </div>
                    <div style="text-align:right;">
                        <div class="fi-airport-code">LGA · EWR</div>
                        <div class="fi-airport-sub">LGA {airports.get('LGA', 0):,} · EWR {airports.get('EWR', 0):,}</div>
                    </div>
                </div>
            </div>
            <div>
                <div class="fi-meta-grid">
                    <div>
                        <div class="fi-meta-label">Period</div>
                        <div class="fi-meta-val">Jan–Dec 2013</div>
                    </div>
                    <div>
                        <div class="fi-meta-label">Airlines</div>
                        <div class="fi-meta-val">{airlines_count} Carriers</div>
                    </div>
                    <div>
                        <div class="fi-meta-label">Delay Rule</div>
                        <div class="fi-meta-val">≥ 15 min</div>
                    </div>
                    <div>
                        <div class="fi-meta-label">Excluded</div>
                        <div class="fi-meta-val">9,626 rows</div>
                    </div>
                </div>
                <div class="fi-featured-footer">
                    <span class="fi-chip">NYC Flights 2013</span>
                    <span style="font-size:11.5px;color:#9397B5;">Historical Statistical Archive</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_featured_delay_card(delay_rate: float, delayed_count: int) -> None:
    """Render the Image 4 electric-blue gradient card for overall delay rate."""
    st.markdown(
        f"""
        <div class="fi-card-blue" style="min-height: 256px; display:flex; flex-direction:column; justify-content:space-between;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="fi-card-eyebrow">OVERALL DELAY RATE</span>
                <span class="fi-card-eyebrow">≥ 15 MIN</span>
            </div>
            <div style="display:flex; align-items:center; justify-content:center; padding: 10px 0;">
                <svg width="78" height="78" viewBox="0 0 80 80" fill="none">
                    <circle cx="40" cy="40" r="34" fill="#080C24" fill-opacity="0.32" stroke="#F7F8FF" stroke-opacity="0.22" stroke-width="1.5"/>
                    <circle cx="40" cy="40" r="24" stroke="#F7F8FF" stroke-opacity="0.45" stroke-width="2" stroke-dasharray="110 42" stroke-linecap="round"/>
                    <path d="M40 24v16l10 6" stroke="#F7F8FF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </div>
            <div>
                <div style="font-size: clamp(32px, 3vw, 40px); font-weight:700; line-height:1.05; font-variant-numeric:tabular-nums;">
                    {delay_rate:.2%}
                </div>
                <div style="font-size:12.5px; color:rgba(247,248,255,0.86); margin-top:4px;">
                    {delayed_count:,} delayed departure records
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dark_summary_card(
    avg_delay: float,
    median_delay: float,
    std_delay: float,
    accuracy: float,
    coverage: float,
) -> None:
    """Render the dark-indigo radial-glow card for average delay and model accuracy."""
    st.markdown(
        f"""
        <div class="fi-card-dark-glow" style="min-height: 256px; display:flex; flex-direction:column; justify-content:space-between;">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <span class="fi-card-eyebrow" style="white-space:nowrap;">DELAY &amp; MODEL</span>
                <span class="fi-card-eyebrow" style="white-space:nowrap;">OCT–DEC</span>
            </div>
            <div style="margin: 8px 0;">
                <div style="font-size:11.5px; color:#9397B5; text-transform:uppercase; letter-spacing:0.05em;">Avg. Departure Delay</div>
                <div style="font-size: clamp(28px, 2.5vw, 34px); font-weight:700; color:#F7F8FF; font-variant-numeric:tabular-nums; line-height:1.15;">
                    {avg_delay:.2f} min
                </div>
                <div style="font-size:12px; color:#777C9E; margin-top:2px;">
                    Median {median_delay:.0f} min · SD {std_delay:.2f} min
                </div>
            </div>
            <div style="padding-top:12px; border-top:1px solid #24294A; display:flex; justify-content:space-between; align-items:baseline;">
                <div>
                    <div style="font-size:11px; color:#9397B5; text-transform:uppercase; letter-spacing:0.05em;">Model Accuracy</div>
                    <div style="font-size:22px; font-weight:700; color:#5E87FF; font-variant-numeric:tabular-nums;">{accuracy:.2%}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:11px; color:#9397B5; text-transform:uppercase; letter-spacing:0.05em;">Coverage</div>
                    <div style="font-size:16px; font-weight:600; color:#F7F8FF; font-variant-numeric:tabular-nums;">{coverage:.2%}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    context: str,
    icon_key: str = "chart",
    accent: str = COLORS["blue_royal"],
) -> None:
    """Render a compact dark-indigo KPI card."""
    icon_svg = SVG_ICONS.get(icon_key, SVG_ICONS["chart"])
    st.markdown(
        f"""
        <div class="fi-kpi-card">
            <div class="fi-kpi-top">
                <span class="fi-kpi-label">{label}</span>
                <span class="fi-kpi-icon" style="background: {accent}24; color: {accent}; border: 1px solid {accent}48;">
                    {icon_svg}
                </span>
            </div>
            <div class="fi-kpi-value">{value}</div>
            <div class="fi-kpi-context">{context}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_box(text: str) -> None:
    """Render a clean analytical note callout."""
    st.markdown(f'<div class="fi-insight-box">{text}</div>', unsafe_allow_html=True)


def render_risk_banner(probability: float) -> None:
    """Render risk classification banner using the exact project thresholds."""
    if probability >= 0.60:
        cls = "fi-risk-high"
        icon = SVG_ICONS["alert"]
        title = "HIGH DELAY RISK"
        desc = "Posterior delay probability ≥ 60.0% (simplified academic risk threshold)"
    elif probability >= 0.30:
        cls = "fi-risk-moderate"
        icon = SVG_ICONS["clock"]
        title = "MODERATE DELAY RISK"
        desc = "Posterior delay probability between 30.0% and 59.9% (simplified academic risk threshold)"
    else:
        cls = "fi-risk-low"
        icon = SVG_ICONS["check"]
        title = "LOW DELAY RISK"
        desc = "Posterior delay probability < 30.0% (simplified academic risk threshold)"

    st.markdown(
        f"""
        <div class="fi-risk-banner {cls}">
            <div class="fi-risk-title">{icon} <span>{title}</span></div>
            <div class="fi-risk-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_bayes_step_card(
    step_label: str,
    title: str,
    value_str: str,
    subtitle: str,
    accent: str = COLORS["blue_royal"],
) -> None:
    """Render a step card in the Bayesian calculation breakdown."""
    st.markdown(
        f"""
        <div class="fi-bayes-step" style="border-top-color: {accent};">
            <div class="fi-bayes-step-num" style="color: {accent};">{step_label}</div>
            <div class="fi-bayes-step-label">{title}</div>
            <div class="fi-bayes-step-val">{value_str}</div>
            <div class="fi-bayes-step-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_split_legend_and_metrics(
    training_count: int,
    evaluated_count: int,
    excluded_count: int,
) -> None:
    """Render non-overlapping legend and supporting metrics below the chronological split bar."""
    st.markdown(
        f"""
        <div class="fi-split-legend">
            <div class="fi-legend-item">
                <span class="fi-legend-swatch" style="background:{COLORS['blue_primary']};"></span>
                <span><strong>Training (Jan–Sep):</strong> {training_count:,}</span>
            </div>
            <div class="fi-legend-item">
                <span class="fi-legend-swatch" style="background:{COLORS['violet']};"></span>
                <span><strong>Evaluated Test (Oct–Dec):</strong> {evaluated_count:,}</span>
            </div>
            <div class="fi-legend-item">
                <span class="fi-legend-swatch" style="background:{COLORS['warning']};"></span>
                <span><strong>Excluded Test (&lt;20 training matches):</strong> {excluded_count:,}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render the consistent academic footer."""
    st.markdown(
        """
        <div class="fi-footer">
            <span>FlightInsight · Historical Flight Delay Intelligence (NYC Flights 2013)</span>
            <span>Air University · Department of Creative Technologies · Group 06 · Probability &amp; Statistics</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# PLOTLY CHART HELPERS (INDIGO & ROYAL BLUE)
# ==========================================

def _apply_chart_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 360,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    show_legend: bool = False,
) -> go.Figure:
    """Apply consistent Image-4 dark-indigo Plotly theme with safe margins."""
    layout_kwargs: dict = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(8, 12, 36, 0.45)",
        "font": {"color": COLORS["text_primary"], "family": "Inter, sans-serif", "size": 12},
        "height": height,
        "margin": {"l": 52, "r": 20, "t": 44 if title else 18, "b": 46},
        "showlegend": show_legend,
        "hoverlabel": {
            "bgcolor": COLORS["bg_elevated"],
            "bordercolor": COLORS["blue_royal"],
            "font": {"color": COLORS["text_primary"], "size": 12},
        },
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 15, "color": COLORS["text_primary"], "family": "Inter, sans-serif"},
            "x": 0.01,
            "xanchor": "left",
        }
    fig.update_layout(**layout_kwargs)

    axis_common = {
        "tickfont": {"color": COLORS["text_secondary"], "size": 11.5},
        "gridcolor": "rgba(147, 151, 181, 0.12)",
        "linecolor": COLORS["border"],
        "zerolinecolor": "rgba(147, 151, 181, 0.18)",
        "automargin": True,
    }
    fig.update_xaxes(
        title_text=xaxis_title if xaxis_title else None,
        title_font={"color": COLORS["text_secondary"], "size": 12},
        **axis_common,
    )
    fig.update_yaxes(
        title_text=yaxis_title if yaxis_title else None,
        title_font={"color": COLORS["text_secondary"], "size": 12},
        **axis_common,
    )
    return fig


def build_flight_status_donut(on_time_count: int, delayed_count: int) -> go.Figure:
    """Donut chart for overall Not Delayed vs Delayed distribution."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Not Delayed (< 15 min)", "Delayed (≥ 15 min)"],
                values=[on_time_count, delayed_count],
                hole=0.64,
                marker={
                    "colors": [COLORS["blue_royal"], COLORS["warning"]],
                    "line": {"color": COLORS["bg_card"], "width": 2.5},
                },
                textinfo="percent",
                textfont={"size": 12.5, "color": COLORS["text_primary"]},
                hovertemplate="<b>%{label}</b><br>Flights: %{value:,}<br>Share: %{percent}<extra></extra>",
                sort=False,
            )
        ]
    )
    total = on_time_count + delayed_count
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#9397B5'>Flights</span>",
        x=0.5,
        y=0.5,
        font={"size": 16, "color": COLORS["text_primary"]},
        showarrow=False,
    )
    _apply_chart_layout(fig, "Delayed vs. Not-Delayed Flight Distribution", height=320, show_legend=True)
    fig.update_layout(
        margin={"l": 16, "r": 16, "t": 44, "b": 46},
        legend={"orientation": "h", "yanchor": "top", "y": -0.06, "xanchor": "center", "x": 0.5, "font": {"color": COLORS["text_secondary"], "size": 11.5}},
    )
    return fig


def build_delay_gauge(probability: float) -> go.Figure:
    """Semicircular probability gauge (0-100%) using existing risk thresholds."""
    pct = probability * 100.0
    if probability >= 0.60:
        bar_color = COLORS["danger"]
    elif probability >= 0.30:
        bar_color = COLORS["warning"]
    else:
        bar_color = COLORS["success"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 40, "color": COLORS["text_primary"]}},
            title={
                "text": "Estimated Departure Delay Probability",
                "font": {"size": 14.5, "color": COLORS["text_secondary"]},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": COLORS["text_muted"],
                    "tickvals": [0, 30, 60, 100],
                    "ticktext": ["0%", "30%", "60%", "100%"],
                    "tickfont": {"color": COLORS["text_secondary"], "size": 11.5},
                },
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": COLORS["bg_main"],
                "borderwidth": 1,
                "bordercolor": COLORS["border"],
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [30, 60], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [60, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": COLORS["text_primary"], "width": 3},
                    "thickness": 0.78,
                    "value": pct,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": COLORS["text_primary"]},
        height=296,
        margin={"l": 26, "r": 26, "t": 48, "b": 22},
    )
    return fig


def build_outcome_donut(delayed_prob: float, on_time_prob: float) -> go.Figure:
    """Predictor outcome donut chart (Delayed vs Not Delayed)."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Delayed", "Not Delayed"],
                values=[delayed_prob * 100.0, on_time_prob * 100.0],
                hole=0.62,
                marker={
                    "colors": [COLORS["warning"], COLORS["blue_royal"]],
                    "line": {"color": COLORS["bg_card"], "width": 2.5},
                },
                texttemplate="%{value:.2f}%",
                textfont={"size": 12.5, "color": COLORS["text_primary"]},
                hovertemplate="<b>%{label}</b><br>Probability: %{value:.2f}%<extra></extra>",
                sort=False,
            )
        ]
    )
    _apply_chart_layout(fig, "Estimated Flight Outcome Share", height=300, show_legend=True)
    fig.update_layout(
        margin={"l": 16, "r": 16, "t": 44, "b": 46},
        legend={"orientation": "h", "yanchor": "top", "y": -0.06, "xanchor": "center", "x": 0.5, "font": {"color": COLORS["text_secondary"], "size": 11.5}},
    )
    return fig


def build_prior_posterior_bar(prior: float, posterior: float) -> go.Figure:
    """Compare Prior P(D) vs Posterior P(D|E)."""
    categories = ["Before Evidence P(D)", "After Evidence P(D|E)"]
    values = [prior * 100.0, posterior * 100.0]
    post_color = COLORS["blue_royal"]
    if posterior >= 0.60:
        post_color = COLORS["danger"]
    elif posterior >= 0.30:
        post_color = COLORS["warning"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=categories,
                y=values,
                width=0.42,
                marker={"color": [COLORS["violet"], post_color], "line": {"color": COLORS["border"], "width": 1}},
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
                textfont={"color": COLORS["text_primary"], "size": 12.5},
                hovertemplate="<b>%{x}</b><br>Delay Probability: %{y:.2f}%<extra></extra>",
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Bayesian Probability Update (Prior vs. Posterior)",
        height=300,
        xaxis_title="",
        yaxis_title="Delay Probability (%)",
    )
    fig.update_yaxes(range=[0, max(max(values) * 1.24, 35)])
    return fig


def build_delay_histogram(counts: np.ndarray, bin_edges: np.ndarray) -> go.Figure:
    """Histogram of Departure Delays preserving exact 80 bins from statistical_analysis.py."""
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    widths = np.diff(bin_edges)
    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=counts,
                width=widths * 0.92,
                marker={"color": COLORS["blue_royal"], "line": {"color": COLORS["bg_main"], "width": 0.5}},
                customdata=np.column_stack([bin_edges[:-1], bin_edges[1:]]),
                hovertemplate=(
                    "<b>Delay Range:</b> %{customdata[0]:.1f} to %{customdata[1]:.1f} min<br>"
                    "<b>Flights:</b> %{y:,}<extra></extra>"
                ),
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Frequency Distribution of Departure Delays (80 Bins)",
        height=380,
        xaxis_title="Departure Delay (Minutes)",
        yaxis_title="Frequency (Number of Flights)",
    )
    return fig


def build_airline_bar(airline_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of Delay Percentage by Airline sorted ascending."""
    ordered = airline_df.sort_values("Delay Percentage", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["Delay Percentage"],
                y=ordered["Airline"],
                orientation="h",
                marker={"color": COLORS["blue_royal"], "line": {"color": COLORS["bg_main"], "width": 0.5}},
                customdata=np.column_stack([ordered["Total Flights"], ordered["Delayed Flights"]]),
                text=[f"{v:.2f}%" for v in ordered["Delay Percentage"]],
                textposition="outside",
                textfont={"color": COLORS["text_secondary"], "size": 11},
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Delay Rate: %{x:.2f}%<br>"
                    "Delayed Flights: %{customdata[1]:,}<br>"
                    "Total Flights: %{customdata[0]:,}<extra></extra>"
                ),
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Flight Delay Percentage by Airline",
        height=500,
        xaxis_title="Delay Percentage (%)",
        yaxis_title="",
    )
    fig.update_layout(margin={"l": 16, "r": 54, "t": 46, "b": 46})
    fig.update_xaxes(range=[0, ordered["Delay Percentage"].max() * 1.18])
    return fig


def build_weather_bar(weather_df: pd.DataFrame, height: int = 350) -> go.Figure:
    """Bar chart of Delay Percentage by Weather Condition."""
    color_map = {
        "Other / Fair": COLORS["blue_royal"],
        "Windy": COLORS["violet"],
        "Low Visibility": COLORS["warning"],
        "Precipitation": COLORS["danger"],
    }
    bar_colors = [color_map.get(w, COLORS["blue_royal"]) for w in weather_df["Weather"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=weather_df["Weather"],
                y=weather_df["Delay Percentage"],
                width=0.50,
                marker={"color": bar_colors, "line": {"color": COLORS["bg_main"], "width": 1}},
                customdata=np.column_stack([weather_df["Total Flights"], weather_df["Delayed Flights"]]),
                text=[f"{v:.2f}%" for v in weather_df["Delay Percentage"]],
                textposition="outside",
                textfont={"color": COLORS["text_primary"], "size": 11.5},
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Delay Rate: %{y:.2f}%<br>"
                    "Delayed Flights: %{customdata[1]:,}<br>"
                    "Total Flights: %{customdata[0]:,}<extra></extra>"
                ),
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Flight Delay Percentage by Weather Condition",
        height=height,
        xaxis_title="Weather Condition",
        yaxis_title="Delay Percentage (%)",
    )
    fig.update_yaxes(range=[0, weather_df["Delay Percentage"].max() * 1.24])
    return fig


def build_time_bar(time_df: pd.DataFrame, height: int = 350) -> go.Figure:
    """Bar chart of Delay Percentage by Departure Time in chronological order."""
    order = ["Morning", "Afternoon", "Evening", "Night"]
    ordered = time_df.set_index("Time_Category").reindex(order).reset_index()
    bar_colors = [COLORS["blue_soft"], COLORS["blue_royal"], COLORS["warning"], COLORS["violet"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["Time_Category"],
                y=ordered["Delay Percentage"],
                width=0.50,
                marker={"color": bar_colors, "line": {"color": COLORS["bg_main"], "width": 1}},
                customdata=np.column_stack([ordered["Total Flights"], ordered["Delayed Flights"]]),
                text=[f"{v:.2f}%" for v in ordered["Delay Percentage"]],
                textposition="outside",
                textfont={"color": COLORS["text_primary"], "size": 11.5},
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Delay Rate: %{y:.2f}%<br>"
                    "Delayed Flights: %{customdata[1]:,}<br>"
                    "Total Flights: %{customdata[0]:,}<extra></extra>"
                ),
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Flight Delay Percentage by Departure Time",
        height=height,
        xaxis_title="Departure Time Category",
        yaxis_title="Delay Percentage (%)",
    )
    fig.update_yaxes(range=[0, ordered["Delay Percentage"].max() * 1.24])
    return fig


def build_bernoulli_pmf_chart(p: float, q: float) -> go.Figure:
    """Bernoulli PMF bar chart for X in {0, 1}."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Not Delayed (X = 0)", "Delayed (X = 1)"],
                y=[q, p],
                width=0.42,
                marker={"color": [COLORS["blue_royal"], COLORS["warning"]], "line": {"color": COLORS["bg_main"], "width": 1}},
                text=[f"{q:.4f} ({q:.2%})", f"{p:.4f} ({p:.2%})"],
                textposition="outside",
                textfont={"color": COLORS["text_primary"], "size": 12},
                hovertemplate="<b>%{x}</b><br>Probability: %{y:.4f}<extra></extra>",
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Bernoulli Probability Mass Function",
        height=350,
        xaxis_title="Random Variable X",
        yaxis_title="Probability P(X = x)",
    )
    fig.update_yaxes(range=[0, 1.08])
    return fig


def build_binomial_pmf_chart(n: int, k: int, p: float) -> go.Figure:
    """Binomial PMF bar chart highlighting selected outcome k."""
    x = np.arange(n + 1)
    probs = binom.pmf(x, n, p)
    colors = [COLORS["warning"] if i == k else COLORS["blue_royal"] for i in x]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x,
                y=probs,
                marker={"color": colors, "line": {"color": COLORS["bg_main"], "width": 0.6}},
                hovertemplate="<b>Delayed Flights (X = %{x})</b><br>P(X = %{x}) = %{y:.6f}<extra></extra>",
            )
        ]
    )
    _apply_chart_layout(
        fig,
        f"Binomial PMF (n = {n} flights, p = {p:.4f}, highlighted k = {k})",
        height=370,
        xaxis_title="Number of Delayed Flights (k)",
        yaxis_title="Probability P(X = k)",
    )
    fig.update_yaxes(range=[0, max(probs) * 1.18])
    return fig


def build_delay_pdf_chart(densities: np.ndarray, bin_edges: np.ndarray) -> go.Figure:
    """Normalized histogram approximating the PDF of positive delay durations."""
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    widths = np.diff(bin_edges)
    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=densities,
                width=widths * 0.92,
                marker={"color": COLORS["violet"], "line": {"color": COLORS["blue_soft"], "width": 0.4}},
                customdata=np.column_stack([bin_edges[:-1], bin_edges[1:]]),
                hovertemplate=(
                    "<b>Delay Range:</b> %{customdata[0]:.1f} to %{customdata[1]:.1f} min<br>"
                    "<b>Probability Density:</b> %{y:.6f}<extra></extra>"
                ),
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Approximate PDF of Positive Flight Delays (Normalized Histogram, 80 Bins)",
        height=380,
        xaxis_title="Positive Delay Duration (Minutes)",
        yaxis_title="Probability Density",
    )
    return fig


def build_delay_cdf_chart(
    x_values: np.ndarray,
    cdf_values: np.ndarray,
    threshold_minutes: Optional[int] = None,
    threshold_prob: Optional[float] = None,
) -> go.Figure:
    """Empirical step CDF of departure delays."""
    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_values,
                y=cdf_values,
                mode="lines",
                line={"color": COLORS["blue_soft"], "width": 2.4, "shape": "hv"},
                name="Empirical CDF",
                hovertemplate="<b>Delay ≤ %{x} min</b><br>Cumulative Probability: %{y:.4f}<extra></extra>",
            )
        ]
    )
    if threshold_minutes is not None and threshold_prob is not None:
        fig.add_vline(
            x=threshold_minutes,
            line_width=1.8,
            line_dash="dash",
            line_color=COLORS["warning"],
        )
        fig.add_trace(
            go.Scatter(
                x=[threshold_minutes],
                y=[threshold_prob],
                mode="markers+text",
                marker={"size": 10, "color": COLORS["warning"], "line": {"color": COLORS["bg_main"], "width": 1.5}},
                text=[f"  ({threshold_minutes} min, {threshold_prob:.2%})"],
                textposition="bottom right",
                textfont={"color": COLORS["warning"], "size": 12},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    _apply_chart_layout(
        fig,
        "Empirical Cumulative Distribution Function (CDF) of Departure Delays",
        height=380,
        xaxis_title="Departure Delay (Minutes)",
        yaxis_title="Cumulative Probability F(x) = P(X ≤ x)",
    )
    fig.update_yaxes(range=[0, 1.04])
    return fig


def build_split_bar(training_count: int, evaluated_count: int, excluded_count: int) -> go.Figure:
    """Clean proportional horizontal stacked bar with no overlapping internal legend."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["Split"],
            x=[training_count],
            name="Training (Jan–Sep)",
            orientation="h",
            width=0.58,
            marker={"color": COLORS["blue_primary"]},
            hovertemplate="<b>Training (Jan–Sep)</b><br>Records: %{x:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Split"],
            x=[evaluated_count],
            name="Evaluated Test (Oct–Dec)",
            orientation="h",
            width=0.58,
            marker={"color": COLORS["violet"]},
            hovertemplate="<b>Evaluated Test (Oct–Dec)</b><br>Records: %{x:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Split"],
            x=[excluded_count],
            name="Excluded Test (<20 matches)",
            orientation="h",
            width=0.58,
            marker={"color": COLORS["warning"]},
            hovertemplate="<b>Excluded Test (&lt;20 matches)</b><br>Records: %{x:,}<extra></extra>",
        )
    )
    _apply_chart_layout(fig, title="", height=108, xaxis_title=None, yaxis_title=None, show_legend=False)
    fig.update_layout(
        barmode="stack",
        margin={"l": 12, "r": 12, "t": 10, "b": 28},
    )
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_xaxes(
        tickformat="~s",
        showgrid=True,
        gridcolor="rgba(147, 151, 181, 0.14)",
        zeroline=False,
    )
    return fig


def build_brier_comparison_chart(model_brier: float, baseline_brier: float) -> go.Figure:
    """Comparison bar chart of Bayesian Predictor vs Baseline Brier score."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Bayesian Predictor", "Baseline (Training Mean)"],
                y=[model_brier, baseline_brier],
                width=0.42,
                marker={"color": [COLORS["blue_royal"], COLORS["text_muted"]], "line": {"color": COLORS["bg_main"], "width": 1}},
                text=[f"{model_brier:.4f}", f"{baseline_brier:.4f}"],
                textposition="outside",
                textfont={"color": COLORS["text_primary"], "size": 12.5},
                hovertemplate="<b>%{x}</b><br>Brier Score: %{y:.4f}<extra></extra>",
            )
        ]
    )
    _apply_chart_layout(
        fig,
        "Brier Score Comparison (Lower is Better)",
        height=320,
        xaxis_title="",
        yaxis_title="Brier Score",
    )
    fig.update_yaxes(range=[0, max(model_brier, baseline_brier) * 1.25])
    return fig
