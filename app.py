import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_util import (
    MONTHS,
    build_calendar_matrix,
    build_timeframe_frame,
    generate_synthetic_student_data,
    get_cohort_averages,
    get_initials,
    get_status_label,
    get_top_students,
    load_student_data,
)
from ml_model import (
    load_or_train_models,
    predict_student,
    score_cohort,
    train_models,
)

st.set_page_config(
    page_title="EduPulse AI | Student Analytics Suite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "events" not in st.session_state:
    st.session_state.events = [
        {"day": "03", "month": "Jan", "title": "ML Capstone Review", "tag": "Demo Day", "meta": "240/300"},
        {"day": "14", "month": "Jan", "title": "1:1 Mentor Sync", "tag": "Coaching", "meta": "94% booked"},
        {"day": "22", "month": "Jan", "title": "AI Hackathon Finals", "tag": "Cohort", "meta": "24 teams"},
    ]

if "timeframe" not in st.session_state:
    st.session_state.timeframe = "Monthly"

# Midnight Obsidian + Electric Cyan / Emerald / Amber theme
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at 10% 6%, #0F223A 0%, #090D16 52%, #060910 100%);
            color: #F1F5F9;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1424 0%, #080C16 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.16);
        }
        .obs-card {
            background: linear-gradient(155deg, rgba(17, 25, 44, 0.88), rgba(11, 16, 30, 0.94));
            border: 1px solid rgba(56, 189, 248, 0.16);
            border-radius: 18px;
            padding: 18px 20px;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.42);
            margin-bottom: 14px;
            transition: border-color 0.2s ease;
        }
        .obs-card:hover { border-color: rgba(56, 189, 248, 0.42); }
        .card-title { font-size: 17px; font-weight: 700; color: #F8FAFC; margin-bottom: 4px; }
        .muted { color: #94A3B8; font-size: 12.5px; }
        .brand-badge {
            display: inline-block; padding: 3px 10px; border-radius: 999px;
            background: rgba(56, 189, 248, 0.14); color: #38BDF8;
            font-size: 11px; font-weight: 700; letter-spacing: 0.4px;
        }
        .avatar-lg {
            width: 60px; height: 60px; border-radius: 50%;
            background: linear-gradient(135deg, #06B6D4, #10B981);
            display: flex; align-items: center; justify-content: center;
            font-weight: 800; font-size: 20px; color: #061018;
            margin: 0 auto 8px auto;
            box-shadow: 0 0 18px rgba(6, 182, 212, 0.35);
        }
        .avatar-sm {
            width: 38px; height: 38px; border-radius: 50%;
            background: linear-gradient(135deg, #0EA5E9, #22D3EE);
            display: inline-flex; align-items: center; justify-content: center;
            font-weight: 800; font-size: 13px; color: #061018;
            margin-bottom: 6px;
        }
        .dot {
            display: inline-block; width: 9px; height: 9px;
            border-radius: 50%; margin-right: 6px;
        }
        .pill {
            display: inline-block; padding: 4px 12px; border-radius: 999px;
            font-size: 12px; font-weight: 800; color: #061018;
        }
        .metric-xl { font-size: 30px; font-weight: 800; color: #F8FAFC; line-height: 1.15; }
        .stat-box {
            background: rgba(6, 10, 19, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 12px; padding: 10px 12px;
        }
        .cal-grid {
            display: grid; grid-template-columns: repeat(7, 1fr);
            gap: 5px; text-align: center; font-size: 12px; margin-top: 8px;
        }
        .cal-hdr { color: #64748B; font-weight: 700; padding-bottom: 4px; }
        .cal-day { padding: 6px 0; border-radius: 8px; color: #CBD5E1; }
        .cal-active {
            background: linear-gradient(135deg, #06B6D4, #10B981);
            color: #061018; font-weight: 800;
        }
        .event-row {
            display: flex; align-items: center; gap: 12px;
            background: rgba(8, 13, 24, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.12);
            border-radius: 12px; padding: 10px 12px; margin-bottom: 10px;
        }
        .event-date {
            min-width: 48px; text-align: center; border-radius: 10px;
            background: rgba(6, 182, 212, 0.18); color: #38BDF8;
            padding: 6px 8px; font-weight: 800; line-height: 1.1;
        }
        .tag-chip {
            font-size: 11px; padding: 2px 8px; border-radius: 999px;
            background: rgba(16, 185, 129, 0.16); color: #34D399; font-weight: 600;
        }
        .hero-banner {
            background: linear-gradient(120deg, rgba(6, 182, 212, 0.16), rgba(16, 185, 129, 0.10), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 18px; padding: 16px 22px; margin-bottom: 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_donut(value: float, color: str) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Pie(
                values=[value, max(0.0, 100.0 - value)],
                hole=0.76,
                marker=dict(colors=[color, "rgba(148,163,184,0.12)"]),
                textinfo="none",
                sort=False,
                hoverinfo="skip",
            )
        ]
    )
    fig.update_layout(
        height=126,
        margin=dict(t=2, b=2, l=2, r=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        annotations=[
            dict(
                text=f"<b>{int(round(value))}%</b>",
                x=0.5, y=0.5, font_size=20, font_color="#F8FAFC", showarrow=False,
            )
        ],
    )
    return fig


def make_progress_chart(frame: pd.DataFrame, forecast_val: float | None = None) -> go.Figure:
    fig = go.Figure()
    series = [
        ("Present Class", "present_class", "#10B981", "rgba(16, 185, 129, 0.14)"),
        ("Home Work", "home_work", "#38BDF8", "rgba(56, 189, 248, 0.11)"),
        ("Project Submit", "project_submit", "#F59E0B", "rgba(245, 158, 11, 0.10)"),
    ]
    for label, col, color, fill in series:
        fig.add_trace(
            go.Scatter(
                x=frame["label"],
                y=frame[col],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=3.2, shape="spline"),
                fill="tozeroy",
                fillcolor=fill,
                marker=dict(size=7, color="#0B101E", line=dict(width=2.2, color=color)),
            )
        )
    if forecast_val is not None and len(frame) > 1:
        fig.add_trace(
            go.Scatter(
                x=[frame["label"].iloc[-1], "Forecast"],
                y=[frame["overall_score"].iloc[-1], forecast_val],
                mode="lines+markers",
                name="ML Forecast",
                line=dict(color="#F43F5E", width=3, dash="dash"),
                marker=dict(size=10, color="#F43F5E"),
            )
        )
    fig.update_layout(
        height=315,
        margin=dict(t=18, b=10, l=8, r=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1"),
        yaxis=dict(range=[0, 106], gridcolor="rgba(148,163,184,0.12)", zeroline=False),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_sparkline(values: list[float], color: str = "#10B981") -> go.Figure:
    fig = go.Figure(
        data=[
            go.Scatter(
                y=values,
                mode="lines",
                line=dict(color=color, width=2.4, shape="spline"),
                hoverinfo="skip",
            )
        ]
    )
    fig.update_layout(
        height=44,
        margin=dict(t=4, b=4, l=2, r=2),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def make_radar(latest: dict, cohort_avg: dict) -> go.Figure:
    cats = ["Attendance", "Homework", "Projects", "Quiz Avg", "LMS Activity"]
    stu_vals = [
        latest["present_class"],
        latest["home_work"],
        latest["project_submit"],
        latest["quiz_avg"],
        min(100, latest["lms_logins_month"] * 3.0),
    ]
    avg_vals = [
        cohort_avg["present_class"],
        cohort_avg["home_work"],
        cohort_avg["project_submit"],
        cohort_avg["quiz_avg"],
        cohort_avg["lms_scaled"],
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=stu_vals, theta=cats, fill="toself", name="Student", line=dict(color="#38BDF8"), fillcolor="rgba(56,189,248,0.22)"))
    fig.add_trace(go.Scatterpolar(r=avg_vals, theta=cats, fill="toself", name="Cohort Avg", line=dict(color="#10B981"), fillcolor="rgba(16,185,129,0.14)"))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.16)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.16)"),
        ),
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
    )
    return fig


# Load data & models (self-healing)
df = load_student_data()
bundle = load_or_train_models(df)
cohort_df = score_cohort(df, bundle)
cohort_avg = get_cohort_averages(df)

# Sidebar
with st.sidebar:
    st.markdown(
        """
        <div class="obs-card" style="text-align:center;">
            <span class="brand-badge">EDUPULSE AI</span>
            <div class="avatar-lg" style="margin-top:10px;">SA</div>
            <div style="font-weight:800;font-size:16px;">Sakil Ahamed</div>
            <div class="muted">Batch 2302 · Student Portal</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    search_q = st.text_input("Search student / ID", placeholder="e.g. STU005 or Maya")
    batch_filter = st.selectbox("Filter Batch", ["All Batches"] + sorted(df["batch"].unique().tolist()))

    filtered_students = df[["student_id", "student_name", "batch", "track"]].drop_duplicates()
    if batch_filter != "All Batches":
        filtered_students = filtered_students[filtered_students["batch"] == batch_filter]
    if search_q.strip():
        q = search_q.strip().lower()
        filtered_students = filtered_students[
            filtered_students["student_name"].str.lower().str.contains(q)
            | filtered_students["student_id"].str.lower().str.contains(q)
        ]
    if filtered_students.empty:
        filtered_students = df[["student_id", "student_name", "batch", "track"]].drop_duplicates()

    labels = [
        f"{r.student_name} · {r.student_id}" for r in filtered_students.sort_values("student_id").itertuples()
    ]
    chosen = st.selectbox("Active Student", labels)
    selected_id = chosen.split("·")[-1].strip()

    nav = st.radio(
        "Workspace",
        ["Executive Overview", "At-Risk Triage", "Student Deep Dive", "What-If Simulator", "Model Lab"],
    )

    st.markdown("---")
    m = bundle["metrics"]
    st.caption(f"AUC: {m['roc_auc']} | F1: {m['f1']} | MAE: {m['mae']} pts")
    if st.button("🔄 Regenerate Data & Retrain", use_container_width=True):
        df = generate_synthetic_student_data()
        bundle = train_models(df)
        st.rerun()

student_df = df[df["student_id"] == selected_id].sort_values("month_num")
latest = student_df.iloc[-1].to_dict()
prediction = predict_student(bundle, latest)

# Hero Banner
st.markdown(
    f"""
    <div class="hero-banner">
        <span class="brand-badge">ML-POWERED ANALYTICS</span>
        <div style="font-size:26px;font-weight:800;margin-top:4px;">{latest['student_name']} — {latest['track']}</div>
        <div class="muted">{latest['student_id']} · {latest['batch']} · Live Ensemble Forecast (RandomForest + ExtraTrees + HistGBM)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Overall Score", f"{latest['overall_score']}%")
k2.metric("ML Next-Month Forecast", f"{prediction['predicted_next_score']}%", delta=f"{prediction['predicted_next_score'] - latest['overall_score']:+.1f}%")
k3.metric("High-Risk in Cohort", int((cohort_df["risk_tier"] == "High Risk").sum()))
k4.metric("Model Confidence", f"{int(prediction['model_confidence'])}%")

if nav == "Executive Overview":
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.22])
    cards = [
        (c1, "Present Class", latest["present_class"], "Live attendance & participation."),
        (c2, "Home Work", latest["home_work"], "Weekly assignments & drills."),
        (c3, "Project Submit", latest["project_submit"], "Capstone & lab deliverables."),
    ]
    for col, title, val, desc in cards:
        label, color = get_status_label(val)
        with col:
            st.markdown(
                f"""
                <div class="obs-card">
                    <div class="card-title">{title}</div>
                    <div class="muted">{desc}</div>
                    <div style="margin-top:8px;">
                        <span class="dot" style="background:{color};"></span>
                        <span style="font-size:13px;font-weight:700;">{label}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(make_donut(val, color), use_container_width=True, config={"displayModeBar": False})

    with c4:
        st.markdown(
            f"""
            <div class="obs-card">
                <div style="display:flex;align-items:center;gap:12px;">
                    <div class="avatar-sm">HM</div>
                    <div>
                        <div style="font-weight:800;font-size:16px;">Hasan Mahmud</div>
                        <div class="muted">Lead ML Mentor · 10+ yrs</div>
                    </div>
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px;">
                    <div class="stat-box">
                        <div class="muted">Delay Avg</div>
                        <div style="font-weight:800;font-size:15px;">{latest['submission_delay_days']} days</div>
                    </div>
                    <div class="stat-box">
                        <div class="muted">LMS Logins</div>
                        <div style="font-weight:800;font-size:15px;">{int(latest['lms_logins_month'])} / mo</div>
                    </div>
                </div>
                <div style="margin-top:12px;">
                    <span class="pill" style="background:{prediction['risk_color']};">
                        {prediction['risk_label']} · {prediction['risk_probability']}%
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    m1, m2 = st.columns([2.15, 1])
    with m1:
        st.markdown('<div class="obs-card">', unsafe_allow_html=True)
        t1, t2 = st.columns([2, 1.35])
        with t1:
            st.markdown('<div class="card-title">Student Progress & ML Forecast</div>', unsafe_allow_html=True)
        with t2:
            tf = st.segmented_control(
                "Timeframe",
                ["Weekly", "Monthly", "Yearly"],
                default=st.session_state.timeframe,
                label_visibility="collapsed",
            )
            if tf:
                st.session_state.timeframe = tf

        frame = build_timeframe_frame(student_df, st.session_state.timeframe)
        f_val = prediction["predicted_next_score"] if st.session_state.timeframe == "Monthly" else None
        st.plotly_chart(make_progress_chart(frame, f_val), use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div class='muted'><b>Recommended Mentor Actions</b></div>", unsafe_allow_html=True)
        for tip in prediction["recommendations"]:
            st.markdown(f"<div class='muted'>• {tip}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with m2:
        month_idx = st.selectbox("Calendar Month", list(range(1, 13)), index=11, format_func=lambda x: MONTHS[x - 1])
        weeks = build_calendar_matrix(2026, month_idx)
        hdrs = "".join(f"<div class='cal-hdr'>{d}</div>" for d in ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"])
        cells = []
        for wk in weeks:
            for day in wk:
                if day == 0:
                    cells.append("<div class='cal-day'></div>")
                elif day in (3, 14, 22, 25):
                    cells.append(f"<div class='cal-day cal-active'>{day}</div>")
                else:
                    cells.append(f"<div class='cal-day'>{day}</div>")
        st.markdown(
            f"""
            <div class="obs-card">
                <div class="card-title">Calendar · {MONTHS[month_idx - 1]} 2026</div>
                <div class="cal-grid">{hdrs}{''.join(cells)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="obs-card"><div class="card-title">Upcoming Events</div>', unsafe_allow_html=True)
        for ev in st.session_state.events:
            st.markdown(
                f"""
                <div class="event-row">
                    <div class="event-date">{ev['day']}<br><span style="font-size:10px;color:#BAE6FD;">{ev['month']}</span></div>
                    <div style="flex:1;">
                        <div style="font-weight:700;font-size:13.5px;">{ev['title']}</div>
                        <span class="tag-chip">{ev['tag']}</span>
                        <span class="muted" style="margin-left:6px;">{ev['meta']}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with st.expander("+ Add Event"):
            ev_t = st.text_input("Event Title", key="ev_t")
            ev_d = st.text_input("Day", value="28", key="ev_d")
            ev_m = st.text_input("Month", value="Jan", key="ev_m")
            if st.button("Save Event") and ev_t:
                st.session_state.events.append({"day": ev_d, "month": ev_m, "title": ev_t, "tag": "Custom", "meta": "Scheduled"})
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="obs-card"><div class="card-title">Top Students Leaderboard</div></div>', unsafe_allow_html=True)
    top_df = get_top_students(df, top_n=5)
    t_cols = st.columns(5)
    for col, row in zip(t_cols, top_df.itertuples()):
        with col:
            st.markdown(
                f"""
                <div class="obs-card" style="text-align:center;">
                    <div class="avatar-sm">{get_initials(row.student_name)}</div>
                    <div style="font-weight:700;font-size:14px;">{row.student_name}</div>
                    <div class="muted">{row.track}</div>
                    <div class="metric-xl" style="color:#10B981;margin-top:6px;">{row.avg_score}%</div>
                    <div style="color:#F59E0B;font-size:13px;">{"★" * row.stars}{"☆" * (5 - row.stars)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.plotly_chart(make_sparkline(row.trajectory), use_container_width=True, config={"displayModeBar": False})

elif nav == "At-Risk Triage":
    st.markdown('<div class="obs-card"><div class="card-title">Cohort Risk Triage & Intervention Queue</div><div class="muted">All students scored by latest month ML risk probability.</div></div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    with f1:
        tiers = st.multiselect("Risk Tier", ["High Risk", "Medium Risk", "Low Risk"], default=["High Risk", "Medium Risk"])
    with f2:
        tracks = st.multiselect("Track", sorted(cohort_df["track"].unique().tolist()), default=sorted(cohort_df["track"].unique().tolist()))

    view = cohort_df[cohort_df["risk_tier"].isin(tiers) & cohort_df["track"].isin(tracks)]
    cols = ["student_id", "student_name", "batch", "track", "present_class", "home_work", "project_submit", "quiz_avg", "risk_pct", "risk_tier", "forecast_score"]
    st.dataframe(view[cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Download Filtered Risk Report (CSV)",
        view[cols].to_csv(index=False).encode("utf-8"),
        file_name="edupulse_risk_report.csv",
        mime="text/csv",
    )

elif nav == "Student Deep Dive":
    d1, d2 = st.columns([1.2, 1])
    with d1:
        st.markdown('<div class="obs-card"><div class="card-title">Student vs. Cohort Benchmark (Radar)</div></div>', unsafe_allow_html=True)
        st.plotly_chart(make_radar(latest, cohort_avg), use_container_width=True)
    with d2:
        st.markdown('<div class="obs-card"><div class="card-title">Actionable Intervention Plan</div>', unsafe_allow_html=True)
        for tip in prediction["recommendations"]:
            st.success(tip)
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('<div class="obs-card"><div class="card-title">12-Month Performance Ledger</div></div>', unsafe_allow_html=True)
    st.dataframe(student_df[["month", "present_class", "home_work", "project_submit", "quiz_avg", "study_hours_wk", "submission_delay_days", "overall_score"]], use_container_width=True, hide_index=True)

elif nav == "What-If Simulator":
    st.markdown('<div class="obs-card"><div class="card-title">Interactive What-If ML Simulator</div><div class="muted">Adjust engagement levers to test how interventions shift risk and forecast score.</div></div>', unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    with s1:
        present = st.slider("Present Class (%)", 0, 100, int(latest["present_class"]))
        homework = st.slider("Home Work (%)", 0, 100, int(latest["home_work"]))
        project = st.slider("Project Submit (%)", 0, 100, int(latest["project_submit"]))
        quiz = st.slider("Quiz Average (%)", 0, 100, int(latest["quiz_avg"]))
    with s2:
        hours = st.slider("Study Hours / Week", 0.0, 30.0, float(latest["study_hours_wk"]), 0.5)
        delay = st.slider("Submission Delay (days)", 0.0, 12.0, float(latest["submission_delay_days"]), 0.5)
        logins = st.slider("LMS Logins / Month", 1, 35, int(latest["lms_logins_month"]))
        prev_score = st.slider("Previous Overall Score", 0, 100, int(latest["prev_overall_score"]))

    sim_row = {
        "present_class": present, "home_work": homework, "project_submit": project,
        "quiz_avg": quiz, "study_hours_wk": hours, "submission_delay_days": delay,
        "lms_logins_month": logins, "prev_overall_score": prev_score,
    }
    sim_pred = predict_student(bundle, sim_row)
    delta = round(sim_pred["predicted_next_score"] - prediction["predicted_next_score"], 1)

    r1, r2 = st.columns(2)
    with r1:
        st.markdown(f"<div class='obs-card'><div class='muted'>Current Forecast</div><div class='metric-xl'>{prediction['predicted_next_score']}%</div><span class='pill' style='background:{prediction['risk_color']};'>{prediction['risk_label']} · {prediction['risk_probability']}%</span></div>", unsafe_allow_html=True)
    with r2:
        st.markdown(f"<div class='obs-card'><div class='muted'>Simulated Forecast ({delta:+.1f}%)</div><div class='metric-xl'>{sim_pred['predicted_next_score']}%</div><span class='pill' style='background:{sim_pred['risk_color']};'>{sim_pred['risk_label']} · {sim_pred['risk_probability']}%</span></div>", unsafe_allow_html=True)

else:
    st.markdown('<div class="obs-card"><div class="card-title">Model Lab — Evaluation & Diagnostics</div></div>', unsafe_allow_html=True)
    m = bundle["metrics"]
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("ROC-AUC", m["roc_auc"])
    e2.metric("F1 Score", m["f1"])
    e3.metric("Accuracy", m["accuracy"])
    e4.metric("Score MAE", f"{m['mae']} pts")
    e5.metric("Score R²", m["r2"])

    g1, g2 = st.columns(2)
    with g1:
        roc_fig = go.Figure()
        roc_fig.add_trace(go.Scatter(x=m["roc_fpr"], y=m["roc_tpr"], mode="lines", name=f"Ensemble (AUC={m['roc_auc']})", line=dict(color="#38BDF8", width=3)))
        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#64748B", dash="dash")))
        roc_fig.update_layout(title="Validation ROC Curve", height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0"))
        st.plotly_chart(roc_fig, use_container_width=True)

    with g2:
        cm = m["confusion_matrix"]
        cm_fig = go.Figure(data=go.Heatmap(z=cm, x=["Pred Low", "Pred High"], y=["Actual Low", "Actual High"], colorscale="Teal", text=cm, texttemplate="%{text}"))
        cm_fig.update_layout(title="Confusion Matrix", height=320, paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0"))
        st.plotly_chart(cm_fig, use_container_width=True)

    imp_df = pd.DataFrame(list(m["feature_importances"].items()), columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)
    imp_fig = go.Figure(go.Bar(x=imp_df["Importance"], y=imp_df["Feature"], orientation="h", marker=dict(color="#10B981")))
    imp_fig.update_layout(title="Feature Importances (At-Risk Classifier)", height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0"))
    st.plotly_chart(imp_fig, use_container_width=True)