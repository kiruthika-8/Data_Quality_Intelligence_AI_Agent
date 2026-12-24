import json
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from agents.crew_agents import analyze_quality
from core.data_processor import load_data, profile_data
from core.expectations import validate_data
from core.schemas import DatasetInfo, QualityResult
from core.scoring import calculate_score, get_category


st.set_page_config(
    page_title="DQS-AI | Data Quality Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Layout refinement */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }

        /* Brand Header Banner */
        .hero-banner {
            padding: 1.5rem 1.75rem;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: linear-gradient(
                135deg,
                rgba(37, 99, 235, 0.14) 0%,
                rgba(15, 23, 42, 0.04) 100%
            );
            margin-bottom: 1.5rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.96rem;
            opacity: 0.8;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }

        /* Metric & Summary Cards */
        .kpi-card {
            padding: 1.15rem 1.25rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(148, 163, 184, 0.06);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.72;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.7rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.82rem;
            opacity: 0.75;
            margin-top: 0.35rem;
        }

        /* Status Pills */
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pill-excellent {
            background: rgba(16, 185, 129, 0.16);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .pill-good {
            background: rgba(59, 130, 246, 0.16);
            color: #3B82F6;
            border: 1px solid rgba(59, 130, 246, 0.35);
        }
        .pill-fair {
            background: rgba(245, 158, 11, 0.16);
            color: #F59E0B;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }
        .pill-critical {
            background: rgba(239, 68, 68, 0.16);
            color: #EF4444;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }

        /* Score Hero Card */
        .score-card {
            padding: 1.5rem;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.22);
            background: rgba(148, 163, 184, 0.05);
            margin-bottom: 1rem;
        }
        .score-number {
            font-size: 3rem;
            font-weight: 800;
            line-height: 1;
            margin: 0.4rem 0;
        }

        /* Dimension Card */
        .dim-card {
            padding: 0.9rem 1rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.18);
            background: rgba(148, 163, 184, 0.04);
            margin-bottom: 0.65rem;
        }
        .dim-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.45rem;
            font-weight: 600;
            font-size: 0.92rem;
        }
        .dim-bar-track {
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.2);
            overflow: hidden;
        }
        .dim-bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Step / Onboarding Cards */
        .step-card {
            padding: 1.25rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(148, 163, 184, 0.05);
            height: 100%;
        }
        .step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 50%;
            background: rgba(59, 130, 246, 0.18);
            color: #3B82F6;
            font-weight: 700;
            font-size: 0.85rem;
            margin-bottom: 0.6rem;
        }

        /* AI Insights Panel */
        .ai-panel {
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            border: 1px solid rgba(59, 130, 246, 0.3);
            background: rgba(59, 130, 246, 0.06);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_score_style(score: float) -> tuple[str, str, str]:
    """Return (status_label, hex_color, css_pill_class) for a 0-100 score."""
    if score >= 90:
        return "Excellent", "#10B981", "pill-excellent"
    if score >= 75:
        return "Good", "#3B82F6", "pill-good"
    if score >= 60:
        return "Needs Attention", "#F59E0B", "pill-fair"
    return "Critical", "#EF4444", "pill-critical"


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_dimension_chart(scores: dict) -> alt.LayerChart:
    chart_df = pd.DataFrame(
        [
            {
                "Dimension": dim.replace("_", " ").title(),
                "Score": round(float(val), 1),
                "ScoreLabel": f"{float(val):.1f}%",
                "Status": get_score_style(float(val))[0],
            }
            for dim, val in scores.items()
        ]
    )

    color_scale = alt.Scale(
        domain=["Excellent", "Good", "Needs Attention", "Critical"],
        range=["#10B981", "#3B82F6", "#F59E0B", "#EF4444"],
    )

    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=6, size=26)
        .encode(
            x=alt.X(
                "Score:Q",
                scale=alt.Scale(domain=[0, 112]),
                axis=alt.Axis(title="Quality Score (%)", values=[0, 25, 50, 75, 100]),
            ),
            y=alt.Y(
                "Dimension:N",
                sort="-x",
                axis=alt.Axis(title=None, labelFontSize=13, labelPadding=8),
            ),
            color=alt.Color("Status:N", scale=color_scale, legend=None),
            tooltip=[
                alt.Tooltip("Dimension:N", title="Dimension"),
                alt.Tooltip("Score:Q", title="Score (%)", format=".1f"),
                alt.Tooltip("Status:N", title="Status"),
            ],
        )
    )

    labels = bars.mark_text(align="left", dx=8, fontSize=12, fontWeight="bold").encode(
        text="ScoreLabel:N"
    )

    return (bars + labels).properties(height=310).configure_view(strokeWidth=0)


def build_markdown_report(
    dataset_name: str,
    profile: dict,
    results: dict,
    insights: str | None = None,
) -> str:
    score = float(results["overall_score"])
    category = get_category(score)
    rows = profile.get("rows", 0)
    cols = profile.get("columns", 0)
    dupes = profile.get("duplicate_rows", 0)
    dupe_pct = (dupes / rows * 100) if rows else 0.0

    lines = [
        f"# DQS-AI Data Quality Report — {dataset_name}",
        f"_Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
        "## Executive Summary",
        f"- **Overall Data Quality Score:** {score:.1f} / 100 ({category})",
        f"- **Total Records:** {rows:,}",
        f"- **Total Columns:** {cols:,}",
        f"- **Duplicate Rows:** {dupes:,} ({dupe_pct:.2f}%)",
        "",
        "## Seven-Dimension Breakdown",
        "| Dimension | Score | Status |",
        "| :--- | :---: | :--- |",
    ]

    for dim, val in results["dimension_scores"].items():
        status, _, _ = get_score_style(float(val))
        lines.append(f"| {dim.replace('_', ' ').title()} | {float(val):.1f}% | {status} |")

    if insights:
        lines.extend(["", "## Agentic AI Recommendations", str(insights)])

    return "\n".join(lines)


def reset_analysis_state() -> None:
    for key in ["results", "insights", "df", "profile", "dataset_info", "file_sig"]:
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
inject_custom_css()

with st.sidebar:
    st.markdown("## 🛡️ DQS-AI")
    st.caption("Payment Data Quality Platform")
    st.markdown("---")

    page = st.radio(
        "Workspace",
        ["Dashboard", "About & Methodology"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    if "dataset_info" in st.session_state and "profile" in st.session_state:
        info = st.session_state["dataset_info"]
        prof = st.session_state["profile"]
        st.markdown("##### Active Dataset")
        st.caption(f"**File:** `{info.dataset_name}`")
        st.caption(f"**Rows:** {prof['rows']:,}  |  **Cols:** {prof['columns']}")

        if "results" in st.session_state:
            s = float(st.session_state["results"]["overall_score"])
            _, _, pill = get_score_style(s)
            st.markdown(
                f'<span class="status-pill {pill}">Score: {s:.1f}/100 ({get_category(s)})</span>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        if st.button("Clear Session", use_container_width=True):
            reset_analysis_state()
            st.rerun()

    st.markdown("---")
    st.markdown("##### Score Thresholds")
    st.markdown(
        """
        <div style="font-size: 0.82rem; line-height: 1.9;">
            <span class="status-pill pill-excellent">90–100</span> Excellent<br>
            <span class="status-pill pill-good">75–89</span> Good<br>
            <span class="status-pill pill-fair">60–74</span> Needs Attention<br>
            <span class="status-pill pill-critical">&lt; 60</span> Critical Risk
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page: About & Methodology
# ---------------------------------------------------------------------------
if page == "About & Methodology":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🛡️ About DQS-AI</div>
            <p class="hero-subtitle">
                Enterprise-grade payment data validation combining deterministic rules with agentic AI remediation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("How DQS-AI Evaluates Your Data")
    st.write(
        "DQS-AI profiles payment datasets at scale using **Polars**, runs rule-based checks via "
        "**Great Expectations**, enforces structured reporting with **Pydantic**, and generates "
        "prioritized remediation guidance using **CrewAI**."
    )

    st.markdown("")
    st.subheader("The Seven Quality Dimensions")

    dimensions_guide = [
        ("Completeness", "Detects missing, null, or blank values across mandatory transaction fields."),
        ("Uniqueness", "Identifies duplicate transaction records and redundant keys."),
        ("Accuracy", "Verifies transaction values conform to expected business and numeric bounds."),
        ("Consistency", "Checks cross-field alignment and uniform formatting across records."),
        ("Validity", "Ensures values adhere to accepted formats, categories, and schemas."),
        ("Timeliness", "Evaluates whether transaction timestamps fall within expected windows."),
        ("Integrity", "Validates relational consistency between entities such as customer and merchant IDs."),
    ]

    cols = st.columns(2)
    for idx, (title, desc) in enumerate(dimensions_guide):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="kpi-card" style="margin-bottom: 0.75rem;">
                    <div style="font-weight: 700; font-size: 0.98rem; margin-bottom: 0.25rem;">{title}</div>
                    <div style="font-size: 0.86rem; opacity: 0.8;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page: Main Dashboard
# ---------------------------------------------------------------------------
else:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🛡️ DQS-AI Payment Data Quality Studio</div>
            <p class="hero-subtitle">
                Upload a payment CSV to audit data health across seven dimensions and generate AI-driven remediation plans.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Upload Bar
    with st.container(border=True):
        up_col, action_col = st.columns([3, 1], vertical_alignment="bottom")
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload Payment Dataset (CSV)",
                type=["csv"],
                help="Drag and drop a payment CSV file to begin profiling and quality scoring.",
            )
        with action_col:
            run_clicked = st.button(
                "▶ Run Quality Analysis",
                type="primary",
                use_container_width=True,
                disabled=uploaded_file is None,
            )

    # Empty State Onboarding
    if uploaded_file is None:
        st.markdown("")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">1</div>
                    <div style="font-weight: 700; margin-bottom: 0.3rem;">Upload Dataset</div>
                    <div style="font-size: 0.88rem; opacity: 0.78;">
                        Drop any payment CSV above for instant high-speed profiling with Polars.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">2</div>
                    <div style="font-weight: 700; margin-bottom: 0.3rem;">Run 7-Dimension Audit</div>
                    <div style="font-size: 0.88rem; opacity: 0.78;">
                        Automatically score completeness, uniqueness, accuracy, validity, and more.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">3</div>
                    <div style="font-weight: 700; margin-bottom: 0.3rem;">Review AI Action Plan</div>
                    <div style="font-size: 0.88rem; opacity: 0.78;">
                        Generate tailored CrewAI recommendations and export an executive report.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    else:
        try:
            # Reload and reset stale results ONLY when a new file is uploaded
            file_sig = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("file_sig") != file_sig:
                with st.spinner("Profiling dataset..."):
                    df = load_data(uploaded_file)
                    profile = profile_data(df)
                    dataset_info = DatasetInfo(
                        dataset_name=uploaded_file.name,
                        total_rows=df.height,
                        columns=df.columns,
                    )
                    st.session_state["file_sig"] = file_sig
                    st.session_state["df"] = df
                    st.session_state["profile"] = profile
                    st.session_state["dataset_info"] = dataset_info
                    st.session_state.pop("results", None)
                    st.session_state.pop("insights", None)

            df = st.session_state["df"]
            profile = st.session_state["profile"]

            # Execute validation if button pressed
            if run_clicked:
                with st.spinner("Running Great Expectations validation suite..."):
                    validation_results = validate_data(df)
                    overall_score, dimension_scores = calculate_score(validation_results)
                    result_model = QualityResult(
                        dataset_name=uploaded_file.name,
                        overall_score=overall_score,
                        dimension_scores=dimension_scores,
                        recommendations=[],
                    )
                    st.session_state["results"] = result_model.model_dump()
                    st.session_state.pop("insights", None)

            # KPI Summary Strip
            total_rows = profile.get("rows", 0)
            total_cols = profile.get("columns", 0)
            duplicate_rows = profile.get("duplicate_rows", 0)
            dup_rate = (duplicate_rows / total_rows * 100) if total_rows else 0.0
            has_results = "results" in st.session_state

            st.markdown("")
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Total Records", f"{total_rows:,}", uploaded_file.name)
            with k2:
                render_kpi_card("Total Columns", f"{total_cols:,}", "Detected schema fields")
            with k3:
                dup_label = "No duplicates detected" if duplicate_rows == 0 else f"{dup_rate:.2f}% of dataset"
                render_kpi_card("Duplicate Rows", f"{duplicate_rows:,}", dup_label)
            with k4:
                if has_results:
                    sc = float(st.session_state["results"]["overall_score"])
                    render_kpi_card("Overall DQS", f"{sc:.1f} / 100", f"Category: {get_category(sc)}")
                else:
                    render_kpi_card("Audit Status", "Ready", "Click Run Quality Analysis")

            st.markdown("")

            # Tabbed Main Workspace
            tab_score, tab_ai, tab_preview = st.tabs(
                [
                    "📊 Quality Scorecard",
                    "🤖 AI Recommendations",
                    "🔍 Dataset Preview & Schema",
                ]
            )

            # ---------------------------------------------------------------
            # TAB 1: Quality Scorecard
            # ---------------------------------------------------------------
            with tab_score:
                if not has_results:
                    st.info(
                        "Your dataset is profiled and ready. Click **▶ Run Quality Analysis** above to calculate your seven-dimension Data Quality Score."
                    )
                else:
                    results = st.session_state["results"]
                    scores = results["dimension_scores"]
                    score = float(results["overall_score"])
                    category = get_category(score)
                    status_label, status_color, pill_class = get_score_style(score)

                    # Top Summary Row: Score Hero + Key Takeaways
                    left_col, right_col = st.columns([1.15, 1.85], gap="large")

                    with left_col:
                        st.markdown(
                            f"""
                            <div class="score-card">
                                <div class="kpi-label">Overall Data Quality Score</div>
                                <div class="score-number" style="color: {status_color};">
                                    {score:.1f}<span style="font-size: 1.3rem; opacity: 0.6;">/100</span>
                                </div>
                                <span class="status-pill {pill_class}">{category} · {status_label}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.progress(min(max(score / 100.0, 0.0), 1.0))

                        # Executive Highlights
                        if scores:
                            sorted_dims = sorted(scores.items(), key=lambda x: float(x[1]))
                            weakest_dim, weakest_val = sorted_dims[0]
                            strongest_dim, strongest_val = sorted_dims[-1]
                            passing_count = sum(1 for v in scores.values() if float(v) >= 80)

                            st.markdown("")
                            st.markdown(
                                f"""
                                <div class="kpi-card">
                                    <div class="kpi-label">Executive Highlights</div>
                                    <div style="font-size: 0.9rem; line-height: 1.8;">
                                        <strong>Passing Dimensions (≥80%):</strong> {passing_count} of {len(scores)}<br>
                                        <strong>Strongest Area:</strong> {strongest_dim.replace('_', ' ').title()} ({float(strongest_val):.1f}%)<br>
                                        <strong>Priority Focus:</strong> {weakest_dim.replace('_', ' ').title()} ({float(weakest_val):.1f}%)
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    with right_col:
                        st.subheader("Seven-Dimension Performance")
                        if scores:
                            st.altair_chart(build_dimension_chart(scores), use_container_width=True)

                    st.markdown("---")
                    st.subheader("Dimension Breakdown")

                    dim_cols = st.columns(2)
                    for idx, (dim_name, dim_val) in enumerate(
                        sorted(scores.items(), key=lambda x: float(x[1]))
                    ):
                        val_f = float(dim_val)
                        d_label, d_color, d_pill = get_score_style(val_f)
                        bar_width = min(max(val_f, 0.0), 100.0)
                        with dim_cols[idx % 2]:
                            st.markdown(
                                f"""
                                <div class="dim-card">
                                    <div class="dim-header">
                                        <span>{dim_name.replace('_', ' ').title()}</span>
                                        <span>
                                            <span style="margin-right: 0.5rem;">{val_f:.1f}%</span>
                                            <span class="status-pill {d_pill}">{d_label}</span>
                                        </span>
                                    </div>
                                    <div class="dim-bar-track">
                                        <div class="dim-bar-fill" style="width: {bar_width}%; background: {d_color};"></div>
                                    </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    # Export Strip
                    st.markdown("---")
                    exp1, exp2, _ = st.columns([1.2, 1.2, 2.6])
                    md_report = build_markdown_report(
                        uploaded_file.name,
                        profile,
                        results,
                        st.session_state.get("insights"),
                    )
                    with exp1:
                        st.download_button(
                            "⬇ Download Report (.md)",
                            data=md_report,
                            file_name=f"dqs_report_{uploaded_file.name.rsplit('.', 1)[0]}.md",
                            mime="text/markdown",
                            use_container_width=True,
                        )
                    with exp2:
                        st.download_button(
                            "⬇ Download Results (.json)",
                            data=json.dumps(results, indent=2),
                            file_name=f"dqs_results_{uploaded_file.name.rsplit('.', 1)[0]}.json",
                            mime="application/json",
                            use_container_width=True,
                        )

            # ---------------------------------------------------------------
            # TAB 2: Agentic AI Recommendations
            # ---------------------------------------------------------------
            with tab_ai:
                if not has_results:
                    st.info("Run the Data Quality Analysis first to unlock AI-powered remediation insights.")
                else:
                    results = st.session_state["results"]
                    scores = results["dimension_scores"]
                    score = float(results["overall_score"])

                    header_col, btn_col = st.columns([3, 1.1], vertical_alignment="center")
                    with header_col:
                        st.subheader("Agentic AI Remediation Plan")
                        st.caption(
                            "CrewAI agents analyze your lowest-scoring dimensions and recommend targeted fixes."
                        )
                    with btn_col:
                        ask_ai = st.button(
                            "✨ Generate AI Insights",
                            type="primary",
                            use_container_width=True,
                        )

                    if ask_ai:
                        with st.spinner("AI agents are diagnosing quality gaps and drafting recommendations..."):
                            insights = analyze_quality(scores, score)
                            st.session_state["insights"] = str(insights)

                    if "insights" in st.session_state:
                        st.markdown(
                            '<div class="ai-panel">',
                            unsafe_allow_html=True,
                        )
                        st.markdown(st.session_state["insights"])
                        st.markdown("</div>", unsafe_allow_html=True)

                        st.markdown("")
                        st.download_button(
                            "⬇ Download Full Executive Report (with AI Insights)",
                            data=build_markdown_report(
                                uploaded_file.name,
                                profile,
                                results,
                                st.session_state["insights"],
                            ),
                            file_name=f"dqs_full_report_{uploaded_file.name.rsplit('.', 1)[0]}.md",
                            mime="text/markdown",
                        )
                    else:
                        st.markdown(
                            """
                            <div class="kpi-card" style="margin-top: 0.75rem;">
                                <div style="font-weight: 600; margin-bottom: 0.3rem;">Ready to Analyze</div>
                                <div style="font-size: 0.88rem; opacity: 0.8;">
                                    Click <strong>✨ Generate AI Insights</strong> to receive root-cause diagnostics,
                                    prioritized remediation steps, and data governance recommendations tailored to this score.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            # ---------------------------------------------------------------
            # TAB 3: Dataset Preview & Schema
            # ---------------------------------------------------------------
            with tab_preview:
                prev_col, ctrl_col = st.columns([3, 1], vertical_alignment="center")
                with prev_col:
                    st.subheader("Sample Records")
                with ctrl_col:
                    preview_rows = st.selectbox(
                        "Rows to preview",
                        options=[10, 25, 50, 100],
                        index=0,
                    )

                st.dataframe(
                    df.head(preview_rows).to_pandas(),
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("View Column Schema", expanded=False):
                    schema_df = pd.DataFrame(
                        [
                            {"Column Name": col, "Detected Type": str(dtype)}
                            for col, dtype in df.schema.items()
                        ]
                    )
                    st.dataframe(schema_df, use_container_width=True, hide_index=True)

        except Exception as error:
            st.error(f"Unable to process dataset: {error}")