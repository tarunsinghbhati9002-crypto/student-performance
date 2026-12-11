import html
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_preprocessing import (
    CATEGORIES,
    FEATURES,
    add_student_record,
    load_or_create_data,
    next_student_id,
    validate_dataframe,
)
from src.evaluate import read_metrics
from src.monitoring import drift_summary, load_prediction_log, log_prediction
from src.predict import load_model_bundle, predict_with_probabilities
from src.train import train_and_register

st.set_page_config(
    page_title="Student Performance MLOps",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORY_COLORS = {
    "Excellent": "#10B981",
    "Good": "#2563EB",
    "Average": "#F59E0B",
    "At Risk": "#EF4444",
}

CATEGORY_BADGE_STYLES = {
    "Excellent": ("#ECFDF5", "#065F46", "#10B981"),
    "Good": ("#EFF6FF", "#1E40AF", "#2563EB"),
    "Average": ("#FFFBEB", "#92400E", "#F59E0B"),
    "At Risk": ("#FEF2F2", "#991B1B", "#EF4444"),
}

st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] {
    background-color: #F4F7FB;
    color: #0F172A;
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
    border-right: 1px solid #334155;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #E2E8F0;
}

[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
    gap: 0.35rem;
}

[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 10px;
    padding: 0.45rem 0.75rem;
    transition: all 0.15s ease;
}

[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
    background: rgba(59, 130, 246, 0.16);
    border-color: rgba(96, 165, 250, 0.45);
}

[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:has(input:checked) {
    background: rgba(37, 99, 235, 0.28);
    border-color: #60A5FA;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(37, 99, 235, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.35);
    color: #DBEAFE;
}

[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: #DBEAFE;
    font-size: 0.85rem;
}

/* KPI Metric cards */
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #2563EB;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}

div[data-testid="stMetricLabel"] p {
    color: #475569;
    font-weight: 600;
    font-size: 0.85rem;
}

div[data-testid="stMetricValue"] {
    color: #0F172A;
    font-weight: 700;
}

/* Hero header & content cards */
.hero-banner {
    background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
    border: 1px solid #DBEAFE;
    border-left: 5px solid #2563EB;
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
}

.hero-title {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.25;
}

.hero-subtitle {
    margin: 0.35rem 0 0 0;
    font-size: 0.96rem;
    color: #475569;
}

.hero-badge {
    display: inline-block;
    margin-top: 0.55rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: #DBEAFE;
    color: #1E40AF;
    font-size: 0.78rem;
    font-weight: 600;
}

.result-card {
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}

.sidebar-status-pill {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.38);
    color: #A7F3D0;
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
    font-size: 0.82rem;
    margin: 0.5rem 0 0.75rem 0;
}
</style>
""",
    unsafe_allow_html=True,
)


def _style_fig(fig, height=360):
    """Apply cohesive light styling across all Plotly figures."""
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#0F172A", "family": "sans-serif", "size": 13},
        title_font={"color": "#0F172A", "size": 15},
        margin={"l": 20, "r": 20, "t": 44, "b": 24},
        height=height,
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


def render_header(title, subtitle, badge=None):
    """Render a consistent styled page header banner."""
    badge_html = f'<span class="hero-badge">{html.escape(badge)}</span>' if badge else ""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_model_name(name):
    return name.replace("_", " ").title() if name else "Unknown"


def _student_input_fields(default_id, key_prefix):
    """Render shared student ID and academic feature inputs inside a Streamlit form."""
    a, b = st.columns(2)
    with a:
        student_id = st.text_input(
            "Student ID",
            value=default_id,
            key=f"{key_prefix}_id",
            help="Unique identifier for the student record.",
        )
        attendance = st.slider("Attendance (%)", 0, 100, 80, key=f"{key_prefix}_att")
        previous_marks = st.slider("Previous semester marks", 0, 100, 70, key=f"{key_prefix}_prev")
        assignment_score = st.slider("Assignment score", 0, 100, 75, key=f"{key_prefix}_assign")
    with b:
        internal_marks = st.slider("Internal assessment marks", 0, 100, 72, key=f"{key_prefix}_int")
        study_hours = st.slider("Study hours per day", 0.0, 16.0, 3.0, 0.5, key=f"{key_prefix}_hours")
        backlogs = st.number_input("Number of backlogs", 0, 20, 0, key=f"{key_prefix}_backlogs")
    values = {
        "attendance": float(attendance),
        "previous_marks": float(previous_marks),
        "assignment_score": float(assignment_score),
        "internal_marks": float(internal_marks),
        "study_hours": float(study_hours),
        "backlogs": int(backlogs),
    }
    return student_id, values


@st.cache_data
def get_data():
    return load_or_create_data()


def ensure_model():
    model_exists = Path("models/student_model.joblib").exists()
    metrics_exists = Path("reports/model_metrics.json").exists()
    if not model_exists or not metrics_exists:
        with st.spinner("First-time setup: training demonstration models..."):
            train_and_register(compare_current=False)


ensure_model()
df = get_data()
bundle = load_model_bundle()

with st.sidebar:
    st.markdown("## 🎓 Student MLOps")
    st.caption("Performance Prediction & Monitoring")
    if bundle:
        st.markdown(
            f'<div class="sidebar-status-pill">'
            f'<strong>Active Model:</strong> {html.escape(format_model_name(bundle.get("model_name")))}<br>'
            f'<strong>Version:</strong> v{int(bundle.get("version", 1))} &bull; '
            f'F1: {bundle.get("metrics", {}).get("f1_weighted", 0) * 100:.1f}%'
            f"</div>",
            unsafe_allow_html=True,
        )
    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Performance Prediction",
            "Student Records",
            "Model Performance",
            "MLOps Monitoring",
            "Model Retraining",
        ],
    )
    st.markdown("---")
    st.info("Demo dataset is synthetic. Do not use predictions for high-stakes academic decisions.")
    st.caption("Academic MLOps Demonstration")

if page == "Home Dashboard":
    render_header(
        "🎓 Student Performance Dashboard",
        "Explore academic distributions, attendance patterns, and early-risk indicators across the cohort.",
        badge=f"Dataset: {len(df):,} student records",
    )
    total = len(df)
    avg_att = df["attendance"].mean()
    avg_marks = df[["previous_marks", "assignment_score", "internal_marks"]].mean().mean()
    risk = int((df["performance"] == "At Risk").sum())
    risk_pct = (risk / total * 100) if total else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students in dataset", f"{total:,}")
    c2.metric("Average attendance", f"{avg_att:.1f}%")
    c3.metric("Average academic score", f"{avg_marks:.1f}/100")
    c4.metric("At-risk records", f"{risk:,}", delta=f"{risk_pct:.1f}% of cohort", delta_color="inverse")

    left, right = st.columns(2)
    with left:
        st.subheader("Performance distribution")
        counts = (
            df["performance"]
            .value_counts()
            .reindex(CATEGORIES, fill_value=0)
            .rename_axis("Category")
            .reset_index(name="Students")
        )
        fig_pie = px.pie(
            counts,
            names="Category",
            values="Students",
            hole=0.52,
            color="Category",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"Category": CATEGORIES},
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(_style_fig(fig_pie, height=370), width="stretch")

    with right:
        st.subheader("Attendance vs previous marks")
        hover_cols = ["student_id", "study_hours", "backlogs"] if "student_id" in df.columns else ["study_hours", "backlogs"]
        fig_scatter = px.scatter(
            df,
            x="attendance",
            y="previous_marks",
            color="performance",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"performance": CATEGORIES},
            hover_data=hover_cols,
            opacity=0.82,
        )
        fig_scatter.update_layout(xaxis_title="Attendance (%)", yaxis_title="Previous Marks")
        st.plotly_chart(_style_fig(fig_scatter, height=370), width="stretch")

    st.subheader("Average academic indicators by performance tier")
    tier_means = (
        df.groupby("performance")[["attendance", "previous_marks", "assignment_score", "internal_marks"]]
        .mean()
        .reindex(CATEGORIES)
        .dropna(how="all")
        .reset_index()
        .melt(id_vars="performance", var_name="Metric", value_name="Average Score")
    )
    tier_means["Metric"] = tier_means["Metric"].str.replace("_", " ").str.title()
    fig_tier = px.bar(
        tier_means,
        x="Metric",
        y="Average Score",
        color="performance",
        barmode="group",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"performance": CATEGORIES},
    )
    st.plotly_chart(_style_fig(fig_tier, height=340), width="stretch")
    st.caption("Dataset generated for demonstration; values are synthetic.")

elif page == "Performance Prediction":
    render_header(
        "🔮 Student Performance Prediction",
        "Enter student academic metrics to predict performance category, view class probabilities, and log inference.",
        badge=f"Model: {format_model_name(bundle.get('model_name'))} (v{bundle.get('version', 1)})" if bundle else None,
    )
    with st.form("prediction_form"):
        student_id, values = _student_input_fields(next_student_id(df), "pred")
        save_to_dataset = st.checkbox(
            "Also save this student to the cohort dataset (using the predicted performance category)",
            value=False,
        )
        submitted = st.form_submit_button("Predict performance", type="primary", width="stretch")

    if submitted:
        if not student_id.strip():
            st.error("Please enter a Student ID.")
        else:
            attendance = values["attendance"]
            study_hours = values["study_hours"]
            backlogs = values["backlogs"]
            try:
                prediction, confidence, probabilities, used_bundle = predict_with_probabilities(values)
                log_prediction(student_id.strip(), values, prediction, confidence, used_bundle["version"])

                if save_to_dataset:
                    try:
                        add_student_record(student_id.strip(), values, prediction)
                        st.cache_data.clear()
                        st.success(f"Student '{student_id.strip()}' was also added to data/student_data.csv as '{prediction}'.")
                    except ValueError as save_err:
                        st.warning(f"Prediction logged, but student was not added to dataset: {save_err}")

                bg, fg, border = CATEGORY_BADGE_STYLES.get(prediction, ("#EFF6FF", "#1E40AF", "#2563EB"))
                conf_text = f"{confidence * 100:.1f}%" if confidence is not None else "N/A"
                st.markdown(
                    f"""
                    <div class="result-card" style="background:{bg}; border:1px solid {border}; border-left:6px solid {border};">
                        <div style="font-size:0.85rem; color:{fg}; font-weight:600; text-transform:uppercase; letter-spacing:0.04em;">
                            Prediction Logged for {html.escape(student_id.strip())}
                        </div>
                        <div style="font-size:1.75rem; font-weight:700; color:{fg}; margin-top:0.2rem;">
                            {html.escape(prediction)}
                        </div>
                        <div style="font-size:0.92rem; color:{fg}; margin-top:0.25rem;">
                            Confidence: <strong>{conf_text}</strong> &bull;
                            Model: <strong>{html.escape(format_model_name(used_bundle['model_name']))}</strong> (v{used_bundle['version']})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                left_res, right_res = st.columns([3, 2])
                with left_res:
                    if probabilities:
                        prob_df = pd.DataFrame({
                            "Category": list(probabilities.keys()),
                            "Probability (%)": [round(v * 100, 1) for v in probabilities.values()],
                        })
                        fig_prob = px.bar(
                            prob_df,
                            x="Probability (%)",
                            y="Category",
                            orientation="h",
                            color="Category",
                            color_discrete_map=CATEGORY_COLORS,
                            text="Probability (%)",
                            title="Category Probability Breakdown",
                        )
                        fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                        fig_prob.update_layout(showlegend=False, xaxis_range=[0, 110], yaxis={"categoryorder": "array", "categoryarray": list(reversed(CATEGORIES))})
                        st.plotly_chart(_style_fig(fig_prob, height=280), width="stretch")

                with right_res:
                    st.subheader("Key input highlights")
                    notes = []
                    if attendance < 70:
                        notes.append("Attendance is below 70%, which increases academic risk.")
                    else:
                        notes.append("Attendance meets the 70%+ benchmark.")
                    if backlogs > 0:
                        notes.append(f"{backlogs} active backlog(s) negatively impact the composite score.")
                    else:
                        notes.append("Zero active backlogs.")
                    if study_hours < 2.0:
                        notes.append("Study hours are under 2 hrs/day.")
                    else:
                        notes.append(f"Consistent daily study schedule ({study_hours:.1f} hrs/day).")
                    for note in notes:
                        st.write(f"- {note}")
                    st.info("Educational demonstration prediction only — not for real academic evaluation.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

elif page == "Student Records":
    render_header(
        "📋 Student Records & Prediction History",
        "Add new student records, inspect the cohort training dataset, and export live prediction logs.",
    )
    with st.expander("➕ Add Student to Dataset & Predict", expanded=True):
        with st.form("add_student_form"):
            new_id, new_values = _student_input_fields(next_student_id(df), "add")
            opt_a, opt_b = st.columns([2, 2])
            with opt_a:
                label_choice = st.selectbox(
                    "Performance label",
                    ["Auto-predict with active model", *CATEGORIES],
                    help="Auto-predict uses the active model to assign the label and logs the prediction.",
                )
            with opt_b:
                st.write("")
                retrain_after = st.checkbox("Retrain model after adding student", value=False)
            add_submitted = st.form_submit_button("Add student to dataset", type="primary", width="stretch")

        if add_submitted:
            try:
                conf_msg = ""
                if label_choice == "Auto-predict with active model":
                    chosen_label, confidence, _, used_bundle = predict_with_probabilities(new_values)
                    log_prediction(new_id.strip(), new_values, chosen_label, confidence, used_bundle["version"])
                    if confidence is not None:
                        conf_msg = f" (predicted with {confidence * 100:.1f}% confidence)"
                else:
                    chosen_label = label_choice

                df = add_student_record(new_id, new_values, chosen_label)
                st.cache_data.clear()
                st.success(f"Added student '{new_id.strip()}' with category '{chosen_label}'{conf_msg}.")

                if retrain_after:
                    with st.spinner("Retraining candidate models..."):
                        retrain_res = train_and_register(compare_current=True)
                    if retrain_res["promoted"]:
                        st.success(
                            f"Model retrained and promoted: {format_model_name(retrain_res['selected_model'])} "
                            f"(v{retrain_res['version']})."
                        )
                    else:
                        st.info("Retraining completed; active model was retained based on weighted F1.")
            except Exception as e:
                st.error(f"Could not add student: {e}")

    st.subheader("Training dataset")
    f_col1, f_col2 = st.columns([2, 2])
    with f_col1:
        selected_cats = st.multiselect("Filter by performance category", CATEGORIES, default=CATEGORIES)
    with f_col2:
        search_id = st.text_input("Search by Student ID", placeholder="e.g. STU-0012") if "student_id" in df.columns else ""

    filtered_df = df[df["performance"].isin(selected_cats)] if selected_cats else df.iloc[0:0]
    if search_id.strip() and "student_id" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["student_id"].astype(str).str.contains(search_id.strip(), case=False, na=False)]

    st.caption(f"Showing {len(filtered_df):,} of {len(df):,} student records")
    st.dataframe(filtered_df, width="stretch", hide_index=True)

    st.subheader("Prediction history")
    log = load_prediction_log()
    if log.empty:
        st.info("No live predictions have been recorded yet. Submit a prediction on the Performance Prediction page.")
    else:
        st.caption(f"{len(log):,} prediction event(s) logged")
        st.dataframe(log.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
        st.download_button(
            "Download prediction history CSV",
            log.to_csv(index=False),
            "prediction_history.csv",
            "text/csv",
        )

elif page == "Model Performance":
    render_header(
        "📈 Model Performance & Experiment Results",
        "Evaluate the active model on the held-out test split and compare candidate algorithms.",
    )
    metrics = read_metrics()
    if not metrics or not bundle:
        st.warning("No model metrics available. Open Model Retraining and train a model.")
    else:
        st.caption(
            f"Active model: **{format_model_name(bundle['model_name'])}** | "
            f"Version: **v{bundle['version']}** | "
            f"Dataset rows: **{metrics.get('dataset_rows', len(df))}** | "
            f"Test split: **{metrics.get('test_rows', 'N/A')}** rows"
        )
        m = bundle["metrics"]
        cols = st.columns(4)
        for col, key, label in zip(
            cols,
            ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
            ["Accuracy", "Precision (weighted)", "Recall (weighted)", "F1 score (weighted)"],
        ):
            col.metric(label, f"{m.get(key, 0) * 100:.1f}%")

        if metrics.get("promoted") is False:
            st.info(
                f"Latest candidate ({format_model_name(metrics.get('selected_model'))}) was not promoted because its "
                f"weighted F1 ({metrics['metrics']['f1_weighted'] * 100:.1f}%) was lower than the active model."
            )

        st.subheader("Candidate model comparison")
        comp = pd.DataFrame(metrics.get("comparison", {})).T.reset_index(names="Model")
        if not comp.empty:
            comp["Model"] = comp["Model"].apply(format_model_name)
            display_comp = comp.copy()
            for metric_col in ["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]:
                if metric_col in display_comp.columns:
                    display_comp[metric_col] = (display_comp[metric_col] * 100).round(2).astype(str) + "%"
            display_comp = display_comp.rename(
                columns={
                    "accuracy": "Accuracy",
                    "precision_weighted": "Precision (Weighted)",
                    "recall_weighted": "Recall (Weighted)",
                    "f1_weighted": "F1 Score (Weighted)",
                }
            )
            st.dataframe(display_comp, width="stretch", hide_index=True)

            melted = comp.melt(id_vars="Model", var_name="Metric", value_name="Score")
            melted["Score (%)"] = melted["Score"] * 100
            melted["Metric"] = melted["Metric"].replace(
                {
                    "accuracy": "Accuracy",
                    "precision_weighted": "Precision",
                    "recall_weighted": "Recall",
                    "f1_weighted": "F1 Score",
                }
            )
            fig_comp = px.bar(
                melted,
                x="Metric",
                y="Score (%)",
                color="Model",
                barmode="group",
                color_discrete_sequence=["#2563EB", "#10B981"],
                title="Candidate Evaluation Metrics (%)",
            )
            fig_comp.update_layout(yaxis_range=[0, 100])
            st.plotly_chart(_style_fig(fig_comp, height=340), width="stretch")

        cls_report = m.get("classification_report", {})
        per_class = []
        for cat in CATEGORIES:
            if cat in cls_report:
                row = cls_report[cat]
                per_class.append({
                    "Category": cat,
                    "Precision (%)": round(row["precision"] * 100, 1),
                    "Recall (%)": round(row["recall"] * 100, 1),
                    "F1-Score (%)": round(row["f1-score"] * 100, 1),
                    "Support": int(row["support"]),
                })
        if per_class:
            st.subheader("Active model per-class metrics")
            st.dataframe(pd.DataFrame(per_class), width="stretch", hide_index=True)

        st.caption("Metrics are measured on a held-out 20% test split.")

elif page == "MLOps Monitoring":
    render_header(
        "🛰️ MLOps Monitoring & Drift Overview",
        "Track live inference volume, prediction class balance, and feature mean shifts relative to the training baseline.",
    )
    log = load_prediction_log()
    if bundle:
        c1, c2, c3 = st.columns(3)
        c1.metric("Active model version", f"v{bundle['version']}")
        c2.metric("Model algorithm", format_model_name(bundle["model_name"]))
        c3.metric("Logged predictions", f"{len(log):,}")
    else:
        st.warning("Train a model first.")

    if not log.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Prediction category distribution")
            pred_counts = (
                log["prediction"]
                .value_counts()
                .reindex(CATEGORIES, fill_value=0)
                .rename_axis("Category")
                .reset_index(name="Count")
            )
            fig_hist = px.bar(
                pred_counts,
                x="Category",
                y="Count",
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
            )
            fig_hist.update_layout(showlegend=False)
            st.plotly_chart(_style_fig(fig_hist, height=310), width="stretch")

        with col_b:
            st.subheader("Confidence score distribution")
            if "confidence" in log.columns and log["confidence"].notna().any():
                fig_conf = px.histogram(
                    log.dropna(subset=["confidence"]),
                    x="confidence",
                    nbins=12,
                    color_discrete_sequence=["#2563EB"],
                )
                fig_conf.update_layout(xaxis_title="Confidence", yaxis_title="Predictions")
                st.plotly_chart(_style_fig(fig_conf, height=310), width="stretch")
            else:
                st.info("No confidence values recorded.")

        st.subheader("Input data shift monitor")
        recent = log.tail(min(50, len(log)))
        drift = drift_summary(df, recent)
        if not drift.empty:
            if (drift["relative_change_pct"] >= 20).any():
                st.warning("At least one feature mean shifted by 20% or more versus the reference dataset. Review incoming data.")
            else:
                st.success("All monitored feature means are within 20% of the reference dataset baseline.")

            d_left, d_right = st.columns([1, 1])
            with d_left:
                st.dataframe(drift, width="stretch", hide_index=True)
            with d_right:
                fig_shift = px.bar(
                    drift,
                    x="feature",
                    y="relative_change_pct",
                    color="relative_change_pct",
                    color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
                    title="Relative Mean Shift (%)",
                )
                fig_shift.add_hline(y=20, line_dash="dash", line_color="#EF4444", annotation_text="20% threshold")
                fig_shift.update_layout(coloraxis_showscale=False, xaxis_title="Feature", yaxis_title="Shift (%)")
                st.plotly_chart(_style_fig(fig_shift, height=300), width="stretch")
        st.caption("Mean-shift monitoring is a simple demonstration indicator, not a statistical drift guarantee.")

        st.subheader("Recent prediction events")
        st.dataframe(log.sort_values("timestamp", ascending=False).head(20), width="stretch", hide_index=True)
    else:
        st.info("Make predictions on the Performance Prediction page to populate live monitoring charts.")

    st.subheader("MLflow experiment tracking")
    st.write("Inspect logged runs, parameters, and artifacts locally with:")
    st.code("mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1 --port 5000", language="bash")

elif page == "Model Retraining":
    render_header(
        "🔁 Model Retraining & Guarded Promotion",
        "Train candidate models on the latest dataset and promote only when weighted F1 matches or exceeds the active model.",
    )
    st.warning("For this demo, retraining uses the current CSV dataset and a deterministic 80/20 hold-out split.")

    uploaded = st.file_uploader("Optionally upload an updated student_data.csv", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            validated_df = validate_dataframe(raw_df, require_min_rows=True)
            st.success(f"Validated uploaded dataset: {len(validated_df):,} rows across {validated_df['performance'].nunique()} categories.")
            st.dataframe(validated_df.head(5), width="stretch", hide_index=True)
            if st.button("Save uploaded dataset and retrain", type="primary", width="stretch"):
                with st.spinner("Saving dataset and training candidate models..."):
                    validated_df.to_csv("data/student_data.csv", index=False)
                    st.cache_data.clear()
                    result = train_and_register(compare_current=True)
                if result["promoted"]:
                    st.success(f"Dataset saved & new model promoted: {format_model_name(result['selected_model'])} (v{result['version']}).")
                else:
                    st.warning("Dataset saved, but candidate did not outperform the active model. Existing model was retained.")
                prev_f1 = result.get("previous_f1_weighted")
                delta_str = f"{(result['metrics']['f1_weighted'] - prev_f1) * 100:+.2f}%" if prev_f1 is not None else None
                st.metric("Candidate weighted F1", f"{result['metrics']['f1_weighted'] * 100:.1f}%", delta=delta_str)
                st.dataframe(pd.DataFrame(result["comparison"]).T.reset_index(names="Model"), width="stretch", hide_index=True)
        except Exception as e:
            st.error(f"Could not process uploaded dataset: {e}")

    st.markdown("---")
    if st.button("Retrain using current dataset", type="primary", width="stretch"):
        try:
            with st.spinner("Training and evaluating candidate models..."):
                result = train_and_register(compare_current=True)
            if result["promoted"]:
                st.success(f"New model promoted: {format_model_name(result['selected_model'])} (v{result['version']}).")
            else:
                st.warning("Candidate did not outperform the active model. Existing model was retained.")
            prev_f1 = result.get("previous_f1_weighted")
            delta_str = f"{(result['metrics']['f1_weighted'] - prev_f1) * 100:+.2f}%" if prev_f1 is not None else None
            st.metric("Candidate weighted F1", f"{result['metrics']['f1_weighted'] * 100:.1f}%", delta=delta_str)
            comp_df = pd.DataFrame(result["comparison"]).T.reset_index(names="Model")
            comp_df["Model"] = comp_df["Model"].apply(format_model_name)
            st.dataframe(comp_df, width="stretch", hide_index=True)
        except Exception as e:
            st.error(f"Retraining failed: {e}")
