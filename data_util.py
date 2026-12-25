import calendar
import os
import numpy as np
import pandas as pd

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

DEFAULT_DATA_PATH = "student_data.csv"

REQUIRED_COLS = {
    "student_id", "student_name", "batch", "track", "month_num", "month",
    "present_class", "home_work", "project_submit", "quiz_avg",
    "study_hours_wk", "submission_delay_days", "lms_logins_month",
    "prev_overall_score", "overall_score", "next_month_score",
    "at_risk_next_month",
}


def generate_synthetic_student_data(
    n_students: int = 150,
    seed: int = 42,
    save_path: str = DEFAULT_DATA_PATH,
) -> pd.DataFrame:
    """Generate 12 months of realistic student engagement and outcome records."""
    rng = np.random.default_rng(seed)

    first_names = [
        "Sakil", "Aarav", "Maya", "Rohan", "Ananya", "Noah", "Priya", "Liam",
        "Zara", "Kabir", "Elena", "Vikram", "Sofia", "Arjun", "Nina", "Omar",
        "Diya", "Riya", "Dev", "Ishaan", "Meera", "Karan", "Tara", "Aditya",
        "Sneha", "Nikhil", "Chloe", "Ethan", "Aisha", "Vihaan",
    ]
    last_names = [
        "Ahamed", "Sharma", "Patel", "Verma", "Khan", "Das", "Gupta", "Mehta",
        "Singh", "Roy", "Nair", "Iyer", "Sen", "Kapoor", "Joshi", "Malhotra",
        "Banerjee", "Reddy", "Bose", "Kulkarni",
    ]
    tracks = ["AI & ML", "Full-Stack", "Cloud & DevOps", "Data Analytics"]
    batches = ["Batch 2302", "Batch 2401", "Batch 2402", "Batch 2501"]

    rows = []
    for i in range(1, n_students + 1):
        student_id = f"STU{i:03d}"
        name = f"{rng.choice(first_names)} {rng.choice(last_names)}"
        batch = rng.choice(batches)
        track = rng.choice(tracks)
        base_ability = rng.uniform(42, 95)
        trend = rng.uniform(-1.4, 1.7)

        prev_score = base_ability
        for m_idx, month in enumerate(MONTHS, start=1):
            seasonal = 4.2 * np.sin((m_idx / 12.0) * 2 * np.pi)
            attendance = float(np.clip(base_ability + trend * m_idx + seasonal + rng.normal(0, 5.2), 22, 100))
            homework = float(np.clip(base_ability - 3.2 + trend * m_idx - 0.5 * seasonal + rng.normal(0, 6.8), 18, 100))
            project = float(np.clip(base_ability - 7.0 + trend * m_idx + 0.8 * seasonal + rng.normal(0, 8.0), 15, 100))

            delay_days = float(np.clip((100 - project) / 13.0 + rng.normal(0, 0.7), 0, 12))
            lms_logins = int(np.clip(attendance / 4.1 + rng.normal(0, 2.2), 1, 35))
            quiz_avg = float(np.clip(0.45 * homework + 0.35 * attendance + 0.20 * project + rng.normal(0, 3.8), 20, 100))
            study_hours_wk = float(np.clip(lms_logins * 0.5 + rng.normal(0, 1.1), 1.0, 30.0))

            overall = 0.35 * attendance + 0.35 * homework + 0.30 * project
            next_score = float(np.clip(0.76 * overall + 0.24 * quiz_avg + trend * 1.3 + rng.normal(0, 3.6), 20, 100))
            at_risk_next = int(next_score < 63 or (attendance < 58 and project < 60) or delay_days > 6.5)

            rows.append({
                "student_id": student_id,
                "student_name": name,
                "batch": batch,
                "track": track,
                "month_num": m_idx,
                "month": month,
                "present_class": round(attendance, 1),
                "home_work": round(homework, 1),
                "project_submit": round(project, 1),
                "quiz_avg": round(quiz_avg, 1),
                "study_hours_wk": round(study_hours_wk, 1),
                "submission_delay_days": round(delay_days, 2),
                "lms_logins_month": lms_logins,
                "prev_overall_score": round(float(prev_score), 1),
                "overall_score": round(float(overall), 1),
                "next_month_score": round(next_score, 1),
                "at_risk_next_month": at_risk_next,
            })
            prev_score = overall

    df = pd.DataFrame(rows)
    if save_path:
        df.to_csv(save_path, index=False)
    return df


def load_student_data(path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load existing dataset or self-heal by regenerating if missing/outdated."""
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            if REQUIRED_COLS.issubset(df.columns):
                return df
        except Exception:
            pass
    return generate_synthetic_student_data(save_path=path)


def get_status_label(score: float) -> tuple[str, str]:
    """Return status label and Obsidian-theme accent color."""
    if score >= 78:
        return "On Track", "#10B981"  # Emerald
    if score >= 65:
        return "Needs Focus", "#F59E0B"  # Amber
    return "Critical", "#F43F5E"  # Rose


def get_initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "ST"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def get_top_students(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Rank top students and include their monthly trajectory for sparklines."""
    summary = (
        df.groupby(["student_id", "student_name", "batch", "track"], as_index=False)
        .agg(avg_score=("overall_score", "mean"))
        .sort_values("avg_score", ascending=False)
        .head(top_n)
    )
    trajectories = [
        df[df["student_id"] == sid].sort_values("month_num")["overall_score"].tolist()
        for sid in summary["student_id"]
    ]
    summary["trajectory"] = trajectories
    summary["avg_score"] = summary["avg_score"].round(0).astype(int)
    summary["stars"] = summary["avg_score"].apply(
        lambda s: 5 if s >= 88 else (4 if s >= 76 else 3)
    )
    return summary


def get_cohort_averages(df: pd.DataFrame) -> dict:
    """Return latest-month cohort averages for radar benchmarking."""
    latest = df.sort_values("month_num").groupby("student_id", as_index=False).last()
    return {
        "present_class": round(float(latest["present_class"].mean()), 1),
        "home_work": round(float(latest["home_work"].mean()), 1),
        "project_submit": round(float(latest["project_submit"].mean()), 1),
        "quiz_avg": round(float(latest["quiz_avg"].mean()), 1),
        "lms_scaled": round(float(np.clip(latest["lms_logins_month"].mean() * 3.0, 0, 100)), 1),
    }


def build_calendar_matrix(year: int = 2026, month: int = 12) -> list[list[int]]:
    """Return a Monday-first calendar matrix."""
    return calendar.Calendar(firstweekday=0).monthdayscalendar(year, month)


def build_timeframe_frame(student_df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Transform monthly student records into Weekly, Monthly, or Yearly points."""
    df_sorted = student_df.sort_values("month_num").copy()
    if timeframe == "Monthly":
        df_sorted["label"] = df_sorted["month"]
        return df_sorted

    if timeframe == "Yearly":
        return pd.DataFrame([{
            "label": "2026 Avg",
            "present_class": round(df_sorted["present_class"].mean(), 1),
            "home_work": round(df_sorted["home_work"].mean(), 1),
            "project_submit": round(df_sorted["project_submit"].mean(), 1),
            "overall_score": round(df_sorted["overall_score"].mean(), 1),
        }])

    # Weekly expansion from the last 2 months
    tail = df_sorted.tail(2).reset_index(drop=True)
    weeks = []
    for w in range(1, 9):
        src = tail.iloc[0 if w <= 4 else 1]
        jitter = np.sin(w * 1.15) * 3.0
        weeks.append({
            "label": f"W{w}",
            "present_class": round(float(np.clip(src["present_class"] + jitter, 0, 100)), 1),
            "home_work": round(float(np.clip(src["home_work"] - jitter * 0.65, 0, 100)), 1),
            "project_submit": round(float(np.clip(src["project_submit"] + jitter * 0.85, 0, 100)), 1),
            "overall_score": round(float(np.clip(src["overall_score"] + jitter * 0.4, 0, 100)), 1),
        })
    return pd.DataFrame(weeks)