import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import binom

from bayes import (
    calculate_bayes,
    evaluate_model,
    independence_test,
    load_dataset,
    split_dataset,
)
from ui_components import (
    COLORS,
    SVG_ICONS,
    build_airline_bar,
    build_bernoulli_pmf_chart,
    build_binomial_pmf_chart,
    build_brier_comparison_chart,
    build_delay_cdf_chart,
    build_delay_gauge,
    build_delay_histogram,
    build_delay_pdf_chart,
    build_flight_status_donut,
    build_outcome_donut,
    build_prior_posterior_bar,
    build_split_bar,
    build_time_bar,
    build_weather_bar,
    load_css,
    render_bayes_step_card,
    render_compact_header,
    render_dark_summary_card,
    render_featured_dataset_card,
    render_featured_delay_card,
    render_footer,
    render_insight_box,
    render_kpi_card,
    render_risk_banner,
    render_section_header,
    render_split_legend_and_metrics,
)

# ==========================================
# PAGE CONFIGURATION & THEME
# ==========================================

st.set_page_config(
    page_title="FlightInsight — Historical Flight Delay Intelligence",
    page_icon="✈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

load_css("styles.css")


# ==========================================
# DATA & PRECOMPUTED ARTIFACT LOADING
# ==========================================

REQUIRED_FILES = [
    "data/flights_cleaned.csv",
    "data/airline_statistics.csv",
    "data/weather_statistics.csv",
    "data/time_statistics.csv",
    "data/binomial_distribution.csv",
    "graphs/flight_status.png",
    "graphs/airline_comparison.png",
    "graphs/weather_comparison.png",
    "graphs/time_comparison.png",
    "graphs/delay_histogram.png",
    "graphs/bernoulli_pmf.png",
    "graphs/binomial_pmf.png",
    "graphs/delay_pdf.png",
    "graphs/delay_cdf.png",
]

if not all(Path(f).exists() for f in REQUIRED_FILES):
    with st.spinner("Preparing historical flight data and baseline artifacts..."):
        for script in ["prepare_data.py", "statistical_analysis.py", "distributions.py"]:
            subprocess.run([sys.executable, script], check=True)


@st.cache_data
def get_data():
    df = load_dataset()
    training, testing = split_dataset(df)
    return df, training, testing


@st.cache_data
def get_summary_tables():
    airline_stats = pd.read_csv("data/airline_statistics.csv")
    weather_stats = pd.read_csv("data/weather_statistics.csv")
    time_stats = pd.read_csv("data/time_statistics.csv")
    binomial_ref = pd.read_csv("data/binomial_distribution.csv")
    return airline_stats, weather_stats, time_stats, binomial_ref


@st.cache_data
def get_cached_analytics():
    df, training, testing = get_data()
    metrics = evaluate_model(training, testing)
    chi_table, chi2, p_value, dof = independence_test(training)

    delay_vals = df["Delay_Minutes"].to_numpy()
    hist_counts, hist_edges = np.histogram(delay_vals, bins=80)

    positive_delays = df.loc[df["Delay_Minutes"] > 0, "Delay_Minutes"].to_numpy()
    pdf_densities, pdf_edges = np.histogram(positive_delays, bins=80, density=True)

    counts_by_val = df["Delay_Minutes"].value_counts().sort_index()
    cdf_x = counts_by_val.index.to_numpy()
    cdf_y = counts_by_val.cumsum().to_numpy() / len(df)

    desc_stats = {
        "total_flights": len(df),
        "delayed_flights": int(df["Delay_Status"].sum()),
        "on_time_flights": int((df["Delay_Status"] == 0).sum()),
        "delay_rate": float(df["Delay_Status"].mean()),
        "mean": float(df["Delay_Minutes"].mean()),
        "median": float(df["Delay_Minutes"].median()),
        "mode": ", ".join(str(x) for x in df["Delay_Minutes"].mode().tolist()),
        "variance": float(df["Delay_Minutes"].var()),
        "std": float(df["Delay_Minutes"].std()),
        "min": float(df["Delay_Minutes"].min()),
        "max": float(df["Delay_Minutes"].max()),
        "range": float(df["Delay_Minutes"].max() - df["Delay_Minutes"].min()),
        "positive_count": int(len(positive_delays)),
        "positive_mean": float(positive_delays.mean()),
        "airports": df["Airport"].value_counts().to_dict(),
        "airlines_count": int(df["Airline"].nunique()),
    }

    return {
        "metrics": metrics,
        "chi_table": chi_table,
        "chi2": chi2,
        "p_value": p_value,
        "dof": dof,
        "hist_counts": hist_counts,
        "hist_edges": hist_edges,
        "pdf_densities": pdf_densities,
        "pdf_edges": pdf_edges,
        "cdf_x": cdf_x,
        "cdf_y": cdf_y,
        "desc": desc_stats,
    }


df, training, testing = get_data()
airline_stats, weather_stats, time_stats, binomial_ref = get_summary_tables()
analytics = get_cached_analytics()
desc = analytics["desc"]
metrics = analytics["metrics"]


# ==========================================
# COMPACT NAVIGATION SIDEBAR
# ==========================================

NAV_ITEMS = [
    ("Overview", ":material/dashboard:"),
    ("Flight Predictor", ":material/flight_takeoff:"),
    ("Statistical Analysis", ":material/bar_chart:"),
    ("Probability Distributions", ":material/functions:"),
    ("Model Evaluation", ":material/verified:"),
    ("About Project", ":material/info:"),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"


def navigate_to(page_name: str) -> None:
    st.session_state["active_page"] = page_name


with st.sidebar:
    st.markdown(
        f"""
        <div class="fi-sb-brand">
            <div class="fi-sb-logo">{SVG_ICONS["plane"]}</div>
            <div>
                <div class="fi-sb-name">FlightInsight</div>
                <div class="fi-sb-sub">NYC Flights 2013</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for label, icon in NAV_ITEMS:
        is_active = st.session_state["active_page"] == label
        st.button(
            label,
            key=f"nav_{label}",
            icon=icon,
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=navigate_to,
            args=(label,),
        )

    st.markdown(
        f"""
        <div class="fi-sb-card">
            <div class="fi-sb-card-icon">{SVG_ICONS["database"]}</div>
            <div class="fi-sb-card-title">Historical Archive</div>
            <div class="fi-sb-card-text">
                {desc['total_flights']:,} flights across JFK, LGA &amp; EWR (2013).
            </div>
            <div class="fi-sb-card-pill">Air University · Group 06</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

page = st.session_state["active_page"]


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":
    render_compact_header(
        title="Overview",
        subtitle="FlightInsight — Historical departure delay intelligence using Bayes' Theorem.",
        badge_text="NYC Flights 2013 · Historical Data",
    )

    # Row 1: Navio-inspired 3-card asymmetric bento row
    c_feat, c_delay, c_perf = st.columns([1.75, 1.0, 1.0], gap="medium")

    with c_feat:
        render_featured_dataset_card(
            total_flights=desc["total_flights"],
            airlines_count=desc["airlines_count"],
            airports=desc["airports"],
        )

    with c_delay:
        render_featured_delay_card(
            delay_rate=desc["delay_rate"],
            delayed_count=desc["delayed_flights"],
        )

    with c_perf:
        acc_val = metrics["accuracy"] if metrics else 0.0
        cov_val = metrics["coverage"] if metrics else 0.0
        render_dark_summary_card(
            avg_delay=desc["mean"],
            median_delay=desc["median"],
            std_delay=desc["std"],
            accuracy=acc_val,
            coverage=cov_val,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # Row 2: Quick Navigation + Flight Status Donut
    c_left, c_right = st.columns([1.0, 1.45], gap="medium")

    with c_left:
        st.markdown(
            """
            <div class="fi-card" style="margin-bottom: 10px;">
                <div class="fi-card-eyebrow" style="margin-bottom: 6px;">QUICK NAVIGATION</div>
                <div style="font-size:15px; font-weight:600; color:#F7F8FF; margin-bottom:4px;">
                    Explore Analytical Modules
                </div>
                <div style="font-size:12.5px; color:#9397B5; line-height:1.5;">
                    Launch the Bayesian conditional delay predictor, inspect exploratory statistics, or review Oct–Dec validation metrics.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "Flight Predictor — Estimate Delay Probability",
            icon=":material/flight_takeoff:",
            type="primary",
            width="stretch",
        ):
            navigate_to("Flight Predictor")
            st.rerun()

        if st.button(
            "Statistical Analysis — Carrier & Weather Breakdown",
            icon=":material/bar_chart:",
            width="stretch",
        ):
            navigate_to("Statistical Analysis")
            st.rerun()

        if st.button(
            "Model Evaluation — Brier Score & Chi-Square Test",
            icon=":material/verified:",
            width="stretch",
        ):
            navigate_to("Model Evaluation")
            st.rerun()

        render_insight_box(
            f"<strong>System Scope:</strong> Trained on Jan–Sep 2013 ({metrics['training_records']:,} flights) "
            f"and evaluated on Oct–Dec 2013 ({metrics['testing_records']:,} flights). Historical observations only."
        )

    with c_right:
        donut_fig = build_flight_status_donut(
            on_time_count=desc["on_time_flights"],
            delayed_count=desc["delayed_flights"],
        )
        st.plotly_chart(donut_fig, width="stretch")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    with st.expander("Preview Cleaned Historical Dataset (First 20 Records)"):
        st.dataframe(df.head(20), width="stretch", hide_index=True)

    st.download_button(
        "Download Cleaned Dataset (CSV)",
        data=Path("data/flights_cleaned.csv").read_bytes(),
        file_name="flights_cleaned.csv",
        mime="text/csv",
        icon=":material/download:",
    )


# ==========================================
# PAGE 2: FLIGHT PREDICTOR
# ==========================================

elif page == "Flight Predictor":
    render_compact_header(
        title="Flight Delay Predictor",
        subtitle="Bayesian conditional delay probability (≥ 15 min) trained on Jan–Sep 2013 historical flights.",
        badge_text="Training Set: 245,373 Flights",
    )

    left_panel, right_panel = st.columns([1.0, 1.7], gap="large")

    with left_panel:
        st.markdown(
            """
            <div class="fi-card" style="margin-bottom: 12px;">
                <div class="fi-card-eyebrow" style="margin-bottom:4px;">EVIDENCE INPUTS</div>
                <div style="font-size:15px; font-weight:600; color:#F7F8FF;">Flight Condition Filters</div>
                <div style="font-size:12.5px; color:#9397B5; margin-top:4px;">
                    Select conditions below to compute the historical Bayesian posterior probability.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        airline_options = ["All"] + sorted(training["Airline"].unique().tolist())
        airline = st.selectbox(
            "Airline Carrier",
            airline_options,
            format_func=lambda x: "All Airlines" if x == "All" else x,
        )

        weather = st.selectbox(
            "Weather Condition (Previous Hour)",
            ["All", "Other / Fair", "Precipitation", "Windy", "Low Visibility"],
            format_func=lambda x: "All Weather Conditions" if x == "All" else x,
        )

        time_category = st.selectbox(
            "Departure Time Category",
            ["All", "Morning", "Afternoon", "Evening", "Night"],
            format_func=lambda x: "All Departure Times" if x == "All" else x,
        )

        st.button("Calculate Delay Probability", type="primary", width="stretch", icon=":material/calculate:")

        st.markdown(
            """
            <div class="fi-card" style="margin-top: 12px; font-size: 12px; color: #9397B5; line-height: 1.55;">
                <div style="font-weight:600; color:#F7F8FF; margin-bottom:4px;">Condition Definitions</div>
                <div><strong>Weather:</strong> Low Visibility (&lt;3 mi) · Precipitation (&gt;0 in) · Windy (≥20 mph) · Other / Fair</div>
                <div style="margin-top:4px;"><strong>Departure:</strong> Morning (06–11) · Afternoon (12–16) · Evening (17–20) · Night (21–05)</div>
                <div style="margin-top:4px;"><strong>Minimum Support:</strong> Requires ≥ 20 matching flights.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    result = calculate_bayes(training, airline, weather, time_category)

    with right_panel:
        if result is None:
            st.warning(
                "Insufficient historical records for this condition combination. "
                "At least 20 matching flights in the January–September training dataset are required "
                "to compute a Bayesian posterior estimate. Please broaden your selection."
            )
            st.markdown(
                f"""
                <div class="fi-card">
                    <div class="fi-card-eyebrow" style="margin-bottom:6px;">ACTIVE SELECTION</div>
                    <div style="font-size:13.5px; color:#9397B5;">
                        <strong>Airline:</strong> {'All Airlines' if airline == 'All' else airline} &nbsp;·&nbsp;
                        <strong>Weather:</strong> {'All Weather Conditions' if weather == 'All' else weather} &nbsp;·&nbsp;
                        <strong>Time:</strong> {'All Departure Times' if time_category == 'All' else time_category}
                    </div>
                    <div style="font-size:12px; color:#777C9E; margin-top:8px;">
                        No stale prediction is displayed when matching records fall below n = 20.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            probability = result["posterior"]
            st.plotly_chart(build_delay_gauge(probability), width="stretch")

            render_risk_banner(probability)

            m1, m2, m3 = st.columns(3)
            with m1:
                render_kpi_card(
                    label="Delay Probability",
                    value=f"{probability:.2%}",
                    context="Posterior P(D | E)",
                    icon_key="alert",
                    accent=COLORS["danger"] if probability >= 0.60 else (COLORS["warning"] if probability >= 0.30 else COLORS["success"]),
                )
            with m2:
                render_kpi_card(
                    label="Not-Delayed Probability",
                    value=f"{result['on_time']:.2%}",
                    context="Complement 1 − P(D | E)",
                    icon_key="check",
                    accent=COLORS["blue_royal"],
                )
            with m3:
                render_kpi_card(
                    label="Matching Flights",
                    value=f"{result['matching_flights']:,}",
                    context=f"{result['matching_delayed']:,} delayed in cohort",
                    icon_key="database",
                    accent=COLORS["violet"],
                )

    if result is not None:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.plotly_chart(build_outcome_donut(probability, result["on_time"]), width="stretch")
        with c_right:
            st.plotly_chart(build_prior_posterior_bar(result["prior"], probability), width="stretch")

        render_section_header(
            "Bayesian Calculation Breakdown",
            "Sequential update from prior delay rate P(D) to posterior delay probability P(D | E).",
        )

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_bayes_step_card(
                "Step 1 · Prior",
                "P(D) Baseline Delay Rate",
                f"{result['prior']:.4f}",
                f"{result['delayed_flights']:,} / {result['total_flights']:,} flights ({result['prior']:.2%})",
                accent=COLORS["violet"],
            )
        with s2:
            render_bayes_step_card(
                "Step 2 · Likelihood",
                "P(E | D) Evidence Given Delay",
                f"{result['likelihood']:.4f}",
                f"{result['matching_delayed']:,} / {result['delayed_flights']:,} delayed flights",
                accent=COLORS["blue_royal"],
            )
        with s3:
            render_bayes_step_card(
                "Step 3 · Evidence",
                "P(E) Condition Frequency",
                f"{result['evidence']:.4f}",
                f"{result['matching_flights']:,} / {result['total_flights']:,} flights",
                accent=COLORS["blue_soft"],
            )
        with s4:
            render_bayes_step_card(
                "Step 4 · Posterior",
                "P(D | E) Conditional Delay",
                f"{probability:.4f}",
                f"Estimated delay risk: {probability:.2%}",
                accent=COLORS["danger"] if probability >= 0.60 else (COLORS["warning"] if probability >= 0.30 else COLORS["success"]),
            )

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        with st.expander("Mathematical Formula & Step-by-Step Substitution", expanded=True):
            f_col, t_col = st.columns([1.25, 1.0])
            with f_col:
                st.latex(r"P(D \mid E) = \frac{P(E \mid D) \cdot P(D)}{P(E)}")
                st.latex(
                    r"P(D \mid E) = \frac{"
                    + f"{result['likelihood']:.6f}"
                    + r" \times "
                    + f"{result['prior']:.6f}"
                    + r"}{"
                    + f"{result['evidence']:.6f}"
                    + r"} \approx "
                    + f"{probability:.4f}"
                    + r"\text{ ("
                    + f"{probability:.2%}"
                    + r")}"
                )
            with t_col:
                calc_table = pd.DataFrame(
                    {
                        "Quantity": [
                            "Total training flights (n)",
                            "Total delayed flights (d)",
                            "Matching flights (e)",
                            "Matching delayed flights (de)",
                        ],
                        "Count": [
                            f"{result['total_flights']:,}",
                            f"{result['delayed_flights']:,}",
                            f"{result['matching_flights']:,}",
                            f"{result['matching_delayed']:,}",
                        ],
                    }
                )
                st.dataframe(calc_table, hide_index=True, width="stretch")

        render_insight_box(
            "<strong>Historical Scope Notice:</strong> Derived from NYC Flights 2013 Jan–Sep training records; "
            "not a live operational forecast. Risk categories are simplified academic thresholds."
        )


# ==========================================
# PAGE 3: STATISTICAL ANALYSIS
# ==========================================

elif page == "Statistical Analysis":
    render_compact_header(
        title="Statistical Analysis",
        subtitle="Descriptive statistics, carrier/weather/time comparisons, and random sampling (327,150 flights).",
        badge_text="Complete Cleaned Dataset",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Descriptive Statistics",
            "Airline Analysis",
            "Weather & Departure Time",
            "Sampling Analysis",
        ]
    )

    # --- TAB 1: DESCRIPTIVE STATISTICS ---
    with tab1:
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            render_kpi_card("Sample Mean", f"{desc['mean']:.2f} min", "Arithmetic mean departure delay", "chart", COLORS["blue_royal"])
        with r1c2:
            render_kpi_card("Median", f"{desc['median']:.2f} min", "50th percentile (negative = early)", "clock", COLORS["violet"])
        with r1c3:
            render_kpi_card("Mode", f"{desc['mode']} min", "Most frequent departure delay", "plane", COLORS["blue_soft"])

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1:
            render_kpi_card("Sample Variance", f"{desc['variance']:.2f}", "Dispersion in squared minutes", "database", COLORS["warning"])
        with r2c2:
            render_kpi_card("Standard Deviation", f"{desc['std']:.2f} min", "Spread around mean delay", "alert", COLORS["warning"])
        with r2c3:
            render_kpi_card(
                "Range (Min to Max)",
                f"{desc['range']:.0f} min",
                f"Min {desc['min']:.0f} min · Max {desc['max']:.0f} min",
                "radar",
                COLORS["blue_royal"],
            )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        with st.expander("Statistical Formulas — Mean, Sample Variance & Standard Deviation"):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.latex(r"\bar{x} = \frac{\sum_{i=1}^{n} x_i}{n}")
            with fc2:
                st.latex(r"s^2 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})^2}{n - 1}")
            with fc3:
                st.latex(r"s = \sqrt{s^2}")

        render_section_header(
            "Frequency Distribution of Delay Status",
            "Binary classification where a flight is marked Delayed if departure delay ≥ 15 minutes.",
        )

        frequency = df["Delay_Status"].value_counts().reindex([0, 1], fill_value=0)
        freq_table = pd.DataFrame(
            {
                "Status": ["Not Delayed (< 15 min)", "Delayed (≥ 15 min)"],
                "Frequency (Flights)": [f"{int(frequency.iloc[0]):,}", f"{int(frequency.iloc[1]):,}"],
                "Relative Frequency (%)": [
                    f"{frequency.iloc[0] / len(df) * 100:.2f}%",
                    f"{frequency.iloc[1] / len(df) * 100:.2f}%",
                ],
            }
        )
        st.dataframe(freq_table, hide_index=True, width="stretch")

        st.plotly_chart(build_delay_histogram(analytics["hist_counts"], analytics["hist_edges"]), width="stretch")

        render_insight_box(
            f"Departure delays are right-skewed: the median flight departed <strong>{abs(desc['median']):.0f} minutes early</strong> "
            f"(mode: {desc['mode']} min), while extreme delays up to <strong>{desc['max']:.0f} minutes</strong> raise the "
            f"mean to <strong>{desc['mean']:.2f} minutes</strong> (SD: <strong>{desc['std']:.2f} minutes</strong>)."
        )

    # --- TAB 2: AIRLINE ANALYSIS ---
    with tab2:
        st.plotly_chart(build_airline_bar(airline_stats), width="stretch")

        formatted_airlines = airline_stats.sort_values("Delay Percentage", ascending=False).copy()
        formatted_airlines["Total Flights"] = formatted_airlines["Total Flights"].map(lambda x: f"{int(x):,}")
        formatted_airlines["Delayed Flights"] = formatted_airlines["Delayed Flights"].map(lambda x: f"{int(x):,}")
        formatted_airlines["Delay Probability"] = formatted_airlines["Delay Probability"].map(lambda x: f"{x:.4f}")
        formatted_airlines["Delay Percentage"] = formatted_airlines["Delay Percentage"].map(lambda x: f"{x:.2f}%")
        st.dataframe(formatted_airlines, hide_index=True, width="stretch")

        render_insight_box(
            "ExpressJet Airlines Inc. recorded the highest delay rate (<strong>31.13%</strong> across 51,149 flights), "
            "while Hawaiian Airlines Inc. recorded the lowest (<strong>7.04%</strong> across 341 flights). "
            "SkyWest Airlines Inc. has only 29 cleaned flights in the 2013 NYC dataset."
        )

    # --- TAB 3: WEATHER & DEPARTURE TIME ---
    with tab3:
        w_col, t_col = st.columns(2, gap="large")
        with w_col:
            st.plotly_chart(build_weather_bar(weather_stats), width="stretch")
            w_display = weather_stats.copy()
            w_display["Total Flights"] = w_display["Total Flights"].map(lambda x: f"{int(x):,}")
            w_display["Delayed Flights"] = w_display["Delayed Flights"].map(lambda x: f"{int(x):,}")
            w_display["Delay Probability"] = w_display["Delay Probability"].map(lambda x: f"{x:.4f}")
            w_display["Delay Percentage"] = w_display["Delay Percentage"].map(lambda x: f"{x:.2f}%")
            st.dataframe(w_display, hide_index=True, width="stretch")

        with t_col:
            st.plotly_chart(build_time_bar(time_stats), width="stretch")
            order = ["Morning", "Afternoon", "Evening", "Night"]
            t_display = time_stats.set_index("Time_Category").reindex(order).reset_index()
            t_display["Total Flights"] = t_display["Total Flights"].map(lambda x: f"{int(x):,}")
            t_display["Delayed Flights"] = t_display["Delayed Flights"].map(lambda x: f"{int(x):,}")
            t_display["Delay Probability"] = t_display["Delay Probability"].map(lambda x: f"{x:.4f}")
            t_display["Delay Percentage"] = t_display["Delay Percentage"].map(lambda x: f"{x:.2f}%")
            st.dataframe(t_display, hide_index=True, width="stretch")

        render_insight_box(
            "<strong>Weather &amp; Schedule Patterns:</strong> Precipitation (<strong>40.83%</strong>) and Low Visibility "
            "(<strong>36.93%</strong>) nearly double the delay rate of Other / Fair conditions (<strong>20.37%</strong>). "
            "Evening (<strong>33.60%</strong>) and Night (<strong>32.42%</strong>) departures show substantially higher delay rates than Morning (<strong>11.38%</strong>)."
        )

    # --- TAB 4: SAMPLING ANALYSIS ---
    with tab4:
        render_section_header(
            "Simple Random Sampling Analysis",
            "Reproducible random sampling (random_state = 42) comparing sample mean departure delay against the population mean.",
        )

        sample_size = st.slider(
            "Select Sample Size",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100,
        )

        sample = df.sample(n=min(sample_size, len(df)), random_state=42)
        pop_mean = df["Delay_Minutes"].mean()
        samp_mean = sample["Delay_Minutes"].mean()

        s1, s2, s3 = st.columns(3)
        with s1:
            render_kpi_card("Population Mean", f"{pop_mean:.2f} min", f"N = {len(df):,} cleaned flights", "database", COLORS["violet"])
        with s2:
            render_kpi_card(
                "Sample Mean",
                f"{samp_mean:.2f} min",
                f"Difference: {samp_mean - pop_mean:+.2f} min",
                "chart",
                COLORS["blue_royal"],
            )
        with s3:
            render_kpi_card("Sample Size", f"{len(sample):,}", "Fixed seed: random_state = 42", "check", COLORS["blue_soft"])

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.dataframe(sample.head(10), hide_index=True, width="stretch")


# ==========================================
# PAGE 4: PROBABILITY DISTRIBUTIONS
# ==========================================

elif page == "Probability Distributions":
    render_compact_header(
        title="Probability Distributions",
        subtitle="Bernoulli PMF, Binomial PMF, normalized histogram PDF approximation, and empirical CDF.",
        badge_text="Academic Probability Models",
    )

    p = desc["delay_rate"]
    q = 1.0 - p

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Bernoulli PMF",
            "Binomial PMF",
            "PDF Approximation",
            "Empirical CDF",
        ]
    )

    # --- TAB 1: BERNOULLI ---
    with tab1:
        left, right = st.columns([1.0, 1.35], gap="large")
        with left:
            st.markdown(
                """
                <div class="fi-card" style="margin-bottom:10px;">
                    <div class="fi-card-eyebrow" style="margin-bottom:4px;">BINARY RANDOM VARIABLE</div>
                    <div style="font-size:15px; font-weight:600; color:#F7F8FF;">Bernoulli Distribution</div>
                    <div style="font-size:13px; color:#9397B5; margin-top:4px; line-height:1.55;">
                        Let <strong>X ∈ {0, 1}</strong> indicate whether a single flight is delayed (X = 1 for delay ≥ 15 min, X = 0 otherwise).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"P(X = 1) = p, \qquad P(X = 0) = 1 - p")
            st.latex(r"E[X] = p, \qquad \mathrm{Var}(X) = p(1 - p)")

            b1, b2 = st.columns(2)
            with b1:
                render_kpi_card("P(X = 1) Delayed", f"{p:.2%}", f"p = {p:.4f}", "alert", COLORS["warning"])
            with b2:
                render_kpi_card("P(X = 0) Not Delayed", f"{q:.2%}", f"1 − p = {q:.4f}", "check", COLORS["blue_royal"])

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

            b3, b4 = st.columns(2)
            with b3:
                render_kpi_card("Expected Value E[X]", f"{p:.4f}", "Mean of Bernoulli indicator", "chart", COLORS["violet"])
            with b4:
                render_kpi_card("Variance Var(X)", f"{p * q:.4f}", "p(1 − p)", "database", COLORS["blue_soft"])

        with right:
            st.plotly_chart(build_bernoulli_pmf_chart(p, q), width="stretch")

    # --- TAB 2: BINOMIAL ---
    with tab2:
        c_left, c_right = st.columns([1.0, 1.45], gap="large")
        with c_left:
            st.markdown(
                """
                <div class="fi-card" style="margin-bottom:10px;">
                    <div class="fi-card-eyebrow" style="margin-bottom:4px;">DISCRETE COUNT MODEL</div>
                    <div style="font-size:15px; font-weight:600; color:#F7F8FF;">Interactive Binomial Calculator</div>
                    <div style="font-size:13px; color:#9397B5; margin-top:4px; line-height:1.55;">
                        Models delayed flight counts <strong>X</strong> across <strong>n</strong> independent flights with constant probability <strong>p</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.latex(r"P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}")

            n_trials = st.slider("Number of Flights (n)", 1, 50, 10)
            k_delays = st.slider("Number of Delayed Flights (k)", 0, n_trials, min(3, n_trials))

            exact_prob = binom.pmf(k_delays, n_trials, p)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Exact P(X = k)", f"{exact_prob:.2%}", f"P(X={k_delays})={exact_prob:.4f}", "chart", COLORS["warning"])
            with k2:
                render_kpi_card("Expected E[X]", f"{n_trials * p:.2f}", "n · p flights", "plane", COLORS["blue_royal"])
            with k3:
                render_kpi_card("Variance", f"{n_trials * p * q:.4f}", "n · p · (1 − p)", "database", COLORS["violet"])

        with c_right:
            st.plotly_chart(build_binomial_pmf_chart(n_trials, k_delays, p), width="stretch")
            render_insight_box(
                "<strong>Model Assumption:</strong> Assumes independent flight trials with constant delay probability p = 0.2219."
            )

        with st.expander("Reference Binomial Distribution Table (n = 10 flights)"):
            st.dataframe(binomial_ref, hide_index=True, width="stretch")

    # --- TAB 3: PDF APPROXIMATION ---
    with tab3:
        m1, m2 = st.columns(2)
        with m1:
            render_kpi_card("Positive Delay Records", f"{desc['positive_count']:,}", "Subset with Delay_Minutes > 0", "database", COLORS["violet"])
        with m2:
            render_kpi_card("Mean Positive Delay", f"{desc['positive_mean']:.2f} min", "Mean given Delay_Minutes > 0", "clock", COLORS["blue_royal"])

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.plotly_chart(build_delay_pdf_chart(analytics["pdf_densities"], analytics["pdf_edges"]), width="stretch")

        render_insight_box(
            "<strong>Empirical Density Qualification:</strong> Observed departure delays are recorded in discrete integer minutes. "
            "This 80-bin normalized histogram (<code>density=True</code>) approximates the probability density of positive delay durations "
            "rather than representing an exact continuous theoretical PDF."
        )

    # --- TAB 4: EMPIRICAL CDF ---
    with tab4:
        st.latex(r"F(x) = P(X \leq x)")

        ctrl_col, metric_col = st.columns([1.4, 1.0], gap="large")
        with ctrl_col:
            minutes = st.slider("Departure Delay Threshold (Minutes)", 0, 180, 30)
            cum_prob = float((df["Delay_Minutes"] <= minutes).mean())
        with metric_col:
            render_kpi_card(
                f"P(Delay ≤ {minutes} min)",
                f"{cum_prob:.2%}",
                f"Empirical probability = {cum_prob:.4f}",
                "check",
                COLORS["blue_royal"],
            )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.plotly_chart(
            build_delay_cdf_chart(analytics["cdf_x"], analytics["cdf_y"], threshold_minutes=minutes, threshold_prob=cum_prob),
            width="stretch",
        )

        ref_cols = st.columns(5)
        for col, ref_m in zip(ref_cols, [0, 15, 30, 60, 120]):
            ref_p = float((df["Delay_Minutes"] <= ref_m).mean())
            with col:
                render_kpi_card(f"≤ {ref_m} min", f"{ref_p:.2%}", f"F({ref_m}) = {ref_p:.4f}", "clock", COLORS["violet"])


# ==========================================
# PAGE 5: MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":
    render_compact_header(
        title="Model Evaluation",
        subtitle="Chronological Jan–Sep training vs. Oct–Dec test validation, Brier score calibration, and chi-square test.",
        badge_text="Out-of-Time Validation · Oct – Dec 2013",
    )

    if metrics is not None:
        improvement = ((metrics["baseline_brier"] - metrics["brier_score"]) / metrics["baseline_brier"]) * 100.0
        excluded_records = metrics["testing_records"] - metrics["evaluated_records"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Classification Accuracy", f"{metrics['accuracy']:.2%}", "Threshold P(D|E) ≥ 0.50 on test set", "shield", COLORS["success"])
        with m2:
            render_kpi_card("Prediction Coverage", f"{metrics['coverage']:.2%}", f"{metrics['evaluated_records']:,} / {metrics['testing_records']:,} test flights", "check", COLORS["blue_royal"])
        with m3:
            render_kpi_card("Bayesian Brier Score", f"{metrics['brier_score']:.4f}", "Lower score = better calibration", "chart", COLORS["blue_soft"])
        with m4:
            render_kpi_card("Baseline Brier Score", f"{metrics['baseline_brier']:.4f}", f"{improvement:.2f}% relative Brier improvement", "database", COLORS["violet"])

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        left_eval, right_eval = st.columns(2, gap="large")
        with left_eval:
            render_section_header(
                "Chronological Split & Test Evaluation Coverage",
                "Proportional Jan–Sep training vs. Oct–Dec testing partition (with exact non-overlapping counts below).",
            )
            st.plotly_chart(
                build_split_bar(metrics["training_records"], metrics["evaluated_records"], excluded_records),
                width="stretch",
            )
            render_split_legend_and_metrics(
                metrics["training_records"],
                metrics["evaluated_records"],
                excluded_records,
            )

            s_c1, s_c2, s_c3 = st.columns(3)
            with s_c1:
                render_kpi_card("Training Records", f"{metrics['training_records']:,}", "Jan–Sep 2013", "database", COLORS["blue_primary"])
            with s_c2:
                render_kpi_card("Evaluated Test", f"{metrics['evaluated_records']:,}", "Oct–Dec (≥ 20 matches)", "check", COLORS["violet"])
            with s_c3:
                render_kpi_card("Excluded Test", f"{excluded_records:,}", "< 20 training matches", "alert", COLORS["warning"])

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            split_table = pd.DataFrame(
                {
                    "Partition": [
                        "Training (January – September 2013)",
                        "Testing (October – December 2013)",
                        "Evaluated Test Records (≥ 20 training matches)",
                        "Excluded Test Records (< 20 training matches)",
                    ],
                    "Records": [
                        f"{metrics['training_records']:,}",
                        f"{metrics['testing_records']:,}",
                        f"{metrics['evaluated_records']:,}",
                        f"{excluded_records:,}",
                    ],
                }
            )
            st.dataframe(split_table, hide_index=True, width="stretch")

        with right_eval:
            render_section_header("Brier Score Calibration Comparison", "Mean squared probability error against constant training-mean baseline.")
            st.latex(r"BS = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)^2")
            st.plotly_chart(
                build_brier_comparison_chart(metrics["brier_score"], metrics["baseline_brier"]),
                width="stretch",
            )
            render_insight_box(
                f"The Bayesian predictor achieves a Brier score of <strong>{metrics['brier_score']:.4f}</strong> vs. "
                f"<strong>{metrics['baseline_brier']:.4f}</strong> for the constant baseline "
                f"(a <strong>{improvement:.2f}%</strong> relative reduction in probability error). "
                "Accuracy alone does not establish probabilistic model quality under imbalanced outcomes."
            )
    else:
        st.warning("No test records could be evaluated.")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    render_section_header(
        "Chi-Square Test of Independence (Weather vs. Flight Delay)",
        "Evaluating whether weather condition and departure delay status are statistically independent on the training set.",
    )

    st.markdown(
        """
        <div class="fi-card" style="margin-bottom: 12px;">
            <div><strong>Null Hypothesis (H₀):</strong> Weather condition and flight delay status are independent.</div>
            <div style="margin-top:6px;"><strong>Alternative Hypothesis (H₁):</strong> Weather condition and flight delay status are associated.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chi_table = analytics["chi_table"]
    chi2 = analytics["chi2"]
    p_value = analytics["p_value"]
    dof = analytics["dof"]

    c_left, c_right = st.columns([1.1, 1.0], gap="large")
    with c_left:
        chi_display = chi_table.copy()
        chi_display.columns = ["Not Delayed (0)", "Delayed (1)"]
        chi_display.index.name = "Weather Condition"
        st.dataframe(chi_display, width="stretch")

    with c_right:
        p1, p2, p3 = st.columns(3)
        with p1:
            render_kpi_card("Chi-Square (χ²)", f"{chi2:,.4f}", "Test statistic", "chart", COLORS["blue_royal"])
        with p2:
            p_display = "< 0.001" if p_value < 0.001 else f"{p_value:.4f}"
            p_ctx = "Underflow to 0.0 (p ≪ 0.001)" if p_value == 0.0 else "Exact p-value"
            render_kpi_card("P-Value", p_display, p_ctx, "check" if p_value >= 0.05 else "alert", COLORS["success"])
        with p3:
            render_kpi_card("Degrees of Freedom", f"{dof}", "(4 − 1) × (2 − 1)", "database", COLORS["violet"])

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        if p_value < 0.05:
            st.success(
                "Reject H₀ (α = 0.05): There is strong statistical evidence of an association between "
                "weather conditions and flight departure delays."
            )
        else:
            st.info("Fail to reject H₀: Insufficient statistical evidence of an association.")

    render_insight_box(
        "<strong>Statistical Interpretation Caveat:</strong> This chi-square test is exploratory. "
        "Multiple flights departing in the same hour share weather observations and may be correlated. "
        "Association does not establish causation."
    )


# ==========================================
# PAGE 6: ABOUT PROJECT
# ==========================================

elif page == "About Project":
    render_compact_header(
        title="About Project",
        subtitle="Flight Delay Probability Predictor Using Bayes' Theorem — academic documentation and team attribution.",
        badge_text="Air University · Group 06",
    )

    col_intro, col_meta = st.columns([1.45, 1.0], gap="large")

    with col_intro:
        st.markdown(
            """
            <div class="fi-card" style="height:100%;">
                <div class="fi-card-eyebrow" style="margin-bottom:6px;">PROJECT OVERVIEW</div>
                <div style="font-size:16px; font-weight:600; color:#F7F8FF; margin-bottom:8px;">
                    Problem Statement &amp; Objectives
                </div>
                <p style="color:#9397B5; font-size:13.5px; line-height:1.65; margin:0 0 12px 0;">
                    FlightInsight quantifies departure delay risk under observable pre-flight conditions—carrier identity,
                    prior-hour airport weather, and scheduled departure time—by applying Bayes' Theorem to historical
                    NYC Flights 2013 records rather than relying solely on unconditional delay averages.
                </p>
                <ul style="color:#9397B5; font-size:13.5px; line-height:1.7; margin:0; padding-left:18px;">
                    <li>Clean and merge historical NYC 2013 flight records with hourly airport weather observations.</li>
                    <li>Analyze departure delay distributions via descriptive statistics and reproducible sampling.</li>
                    <li>Model binary and count delay outcomes using Bernoulli, Binomial, PDF approximation, and empirical CDF.</li>
                    <li>Validate the Bayesian conditional predictor chronologically on unseen Q4 records.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_meta:
        st.markdown(
            """
            <div class="fi-card" style="height:100%;">
                <div class="fi-card-eyebrow" style="margin-bottom:6px;">ACADEMIC ATTRIBUTION</div>
                <div style="font-size:13.5px; color:#9397B5; line-height:1.85;">
                    <div><strong style="color:#F7F8FF;">University:</strong> Air University</div>
                    <div><strong style="color:#F7F8FF;">Department:</strong> Department of Creative Technologies</div>
                    <div><strong style="color:#F7F8FF;">Subject:</strong> Probability and Statistics</div>
                    <div><strong style="color:#F7F8FF;">Submitted to:</strong> Ma'am Mehwish Aziz</div>
                    <div><strong style="color:#F7F8FF;">Group:</strong> Group 06</div>
                </div>
                <div style="margin-top:14px; padding-top:12px; border-top:1px solid #24294A;">
                    <div class="fi-card-eyebrow" style="margin-bottom:6px;">PROJECT LINKS</div>
                    <div style="font-size:13px; line-height:1.85;">
                        <div><a href="https://flightinsight-group06.streamlit.app/" target="_blank" style="color:#5E87FF;text-decoration:none;">Live Application (Streamlit Cloud)</a></div>
                        <div><a href="https://github.com/fatimabukhari498-collab/flightinsight" target="_blank" style="color:#5E87FF;text-decoration:none;">Original GitHub Repository</a></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header("Group 06 Members")
    group_df = pd.DataFrame(
        {
            "Name": ["Fatima Bukhari", "Urwa Asif", "Isbah Zainab", "Maira"],
            "Registration Number": ["2503633", "2503575", "2503619", "2504510"],
        }
    )
    st.dataframe(group_df, hide_index=True, width="stretch")

    m_col, l_col = st.columns(2, gap="large")
    with m_col:
        st.markdown(
            """
            <div class="fi-card" style="height:100%;">
                <div class="fi-card-eyebrow" style="margin-bottom:6px;">WORKFLOW</div>
                <div style="font-size:15px; font-weight:600; color:#F7F8FF; margin-bottom:8px;">Methodology Pipeline</div>
                <ol style="color:#9397B5; font-size:13.5px; line-height:1.75; margin:0; padding-left:18px;">
                    <li>Load historical flight, weather, and airline tables from <code>nycflights13</code>.</li>
                    <li>Merge flights with previous-hour weather observations by origin airport and UTC timestamp.</li>
                    <li>Remove missing or invalid weather/departure records (336,776 → 327,150).</li>
                    <li>Classify weather conditions and departure time windows, and label delays ≥ 15 minutes.</li>
                    <li>Calculate descriptive statistics, comparative rates, and reproducible random samples.</li>
                    <li>Apply Bayes' Theorem on January–September training records (n ≥ 20 minimum support).</li>
                    <li>Analyze Bernoulli, Binomial, normalized PDF histogram, and empirical CDF distributions.</li>
                    <li>Evaluate predictions on unseen October–December records via accuracy, coverage, Brier score, and χ² test.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with l_col:
        st.markdown(
            """
            <div class="fi-card" style="height:100%;">
                <div class="fi-card-eyebrow" style="margin-bottom:6px;">SCOPE &amp; STACK</div>
                <div style="font-size:15px; font-weight:600; color:#F7F8FF; margin-bottom:8px;">Project Limitations</div>
                <ul style="color:#9397B5; font-size:13.5px; line-height:1.75; margin:0; padding-left:18px;">
                    <li>Historical data is limited to NYC departures (JFK, LGA, EWR) in 2013.</li>
                    <li>Cancelled flights and incomplete weather/departure records (9,626 rows) are excluded.</li>
                    <li>Weather conditions are simplified into four mutually exclusive categories.</li>
                    <li>Rare condition combinations (&lt; 20 training flights) cannot produce predictions.</li>
                    <li>This application provides historical probability estimates, not real-time forecasts.</li>
                </ul>
                <div style="font-size:15px; font-weight:600; color:#F7F8FF; margin:16px 0 6px 0;">Technology Stack</div>
                <p style="color:#9397B5; font-size:13.5px; margin:0;">
                    Python 3.12 · Streamlit · Pandas · NumPy · SciPy · Plotly · Matplotlib · nycflights13
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header("References")
    st.markdown(
        """
        - [NYC Flights 2013 Dataset](https://github.com/tidyverse/nycflights13)
        - [Python Documentation](https://docs.python.org/3/)
        - [Pandas Documentation](https://pandas.pydata.org/docs/)
        - [NumPy Documentation](https://numpy.org/doc/)
        - [Matplotlib Documentation](https://matplotlib.org/stable/)
        - [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
        - [Streamlit Documentation](https://docs.streamlit.io/)
        """
    )

render_footer()
