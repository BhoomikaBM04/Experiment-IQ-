from improvments import render_improvements
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import math
from scipy.stats import norm
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# EXPERIMENTIQ - PROFESSIONAL A/B TESTING PLATFORM
# =====================================================

st.set_page_config(
    page_title="ExperimentIQ | Analytics",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB = "experiments.db"

# ---------------- PROFESSIONAL DESIGN ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1020;
    color: #e5e7eb;
}

[data-testid="stHeader"] {
    background: rgba(11,16,32,0.9);
}

[data-testid="stSidebar"] {
    background: #10182b;
    border-right: 1px solid #263653;
}

[data-testid="stSidebar"] h1 {
    color: #a78bfa;
    font-weight: 800;
}

[data-testid="stSidebar"] p {
    color: #aab7cc;
}

h1 {
    color: #ffffff !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

p, label {
    color: #cbd5e1;
}

.hero {
    background: linear-gradient(120deg,#182747,#30205b);
    border: 1px solid #51418a;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #c4b5fd;
    font-size: 15px;
}

.kpi {
    background: linear-gradient(145deg,#17243c,#111b30);
    border: 1px solid #2d4265;
    padding: 20px;
    border-radius: 16px;
    min-height: 115px;
}

.kpi-label {
    color: #a5b4fc;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.panel {
    background: #131e33;
    border: 1px solid #2d4265;
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 15px;
}

.panel-title {
    color: #a78bfa;
    font-weight: 700;
    font-size: 17px;
}

.stButton > button {
    background: linear-gradient(90deg,#6366f1,#8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 20px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg,#4f46e5,#7c3aed);
    color: white;
    border: none;
}

[data-testid="stMetric"] {
    background: #17243c;
    border: 1px solid #304361;
    border-radius: 14px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #a5b4fc !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

div[data-testid="stForm"] {
    background: #131e33;
    border: 1px solid #304361;
    padding: 22px;
    border-radius: 16px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #304361;
    border-radius: 12px;
}

[data-testid="stPlotlyChart"] {
    background: #131e33;
    border: 1px solid #304361;
    border-radius: 14px;
    padding: 10px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: #304361;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DATABASE ----------------

def init_db():
    with sqlite3.connect(DB) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            variant_a TEXT,
            variant_b TEXT,
            visitors_a INTEGER,
            conversions_a INTEGER,
            visitors_b INTEGER,
            conversions_b INTEGER,
            rate_a REAL,
            rate_b REAL,
            p_value REAL,
            recommendation TEXT,
            created_at TEXT
        )
        """)

def save_experiment(data):
    with sqlite3.connect(DB) as conn:
        conn.execute("""
        INSERT INTO experiments (
            name, variant_a, variant_b,
            visitors_a, conversions_a,
            visitors_b, conversions_b,
            rate_a, rate_b, p_value,
            recommendation, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, data)

def get_history():
    with sqlite3.connect(DB) as conn:
        return pd.read_sql_query(
            "SELECT * FROM experiments ORDER BY id DESC",
            conn
        )

init_db()


# ---------------- STATISTICAL ENGINE ----------------

def analyze(va, ca, vb, cb):

    if va <= 0 or vb <= 0:
        raise ValueError("Visitors must be greater than zero.")

    if ca < 0 or cb < 0 or ca > va or cb > vb:
        raise ValueError("Conversions must be between zero and visitors.")

    ra = ca / va
    rb = cb / vb

    pooled = (ca + cb) / (va + vb)

    se = math.sqrt(
        pooled * (1 - pooled) * (1 / va + 1 / vb)
    )

    if se == 0:
        p = 1.0
    else:
        z = (rb - ra) / se
        p = 2 * norm.sf(abs(z))

    difference = rb - ra

    se_diff = math.sqrt(
        ra * (1 - ra) / va +
        rb * (1 - rb) / vb
    )

    margin = 1.96 * se_diff

    lower = difference - margin
    upper = difference + margin

    return ra, rb, p, lower, upper


# ---------------- SAMPLE SIZE ----------------

def calculate_sample_size(baseline, improvement, confidence, power):

    p1 = baseline
    p2 = baseline + improvement

    if p1 <= 0 or p1 >= 1 or p2 <= p1 or p2 >= 1:
        return None

    alpha = 1 - confidence

    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)

    pooled = (p1 + p2) / 2

    numerator = (
        z_alpha * math.sqrt(2 * pooled * (1 - pooled))
        + z_power * math.sqrt(
            p1 * (1 - p1) + p2 * (1 - p2)
        )
    ) ** 2

    return math.ceil(numerator / (p2 - p1) ** 2)


# ---------------- REUSABLE UI ----------------

def kpi(label, value, description=""):
    st.markdown(f"""
    <div class="kpi">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div style="color:#94a3b8;font-size:12px;margin-top:5px">
            {description}
        </div>
    </div>
    """, unsafe_allow_html=True)


def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)
    st.divider()


# ---------------- SESSION STATE ----------------

defaults = {
    "experiment_name": "",
    "a_name": "Version A",
    "b_name": "Version B",
    "goal": "Purchase",
    "data": None,
    "saved": False
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🧪 ExperimentIQ")
    st.caption("INTELLIGENT EXPERIMENT ANALYTICS")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "Create Experiment",
            "Experiment Analysis",
            "Sample Size Predictor",
            "Experiment History",
            "Advanced Analysis"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### EXPERIMENT STATUS")

    if st.session_state.experiment_name:
        st.success("Experiment created")
        st.caption(st.session_state.experiment_name)
    else:
        st.info("No active experiment")

    st.divider()
    st.caption("Test smarter. Trust your decisions.")
    st.caption("ExperimentIQ | 2026")


# =====================================================
# DASHBOARD
# =====================================================

if page == "Dashboard":

    history = get_history()

    total = len(history)

    a_wins = (
        sum(history["recommendation"] == "Version A Wins")
        if total else 0
    )

    b_wins = (
        sum(history["recommendation"] == "Version B Wins")
        if total else 0
    )

    pending = total - a_wins - b_wins

    st.markdown("""
    <div class="hero">
        <h1>Welcome to ExperimentIQ 👋</h1>
        <p>
        Your intelligent experimentation workspace.
        Analyze performance, discover insights and make
        data-driven decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi("TOTAL EXPERIMENTS", total, "All saved experiments")

    with c2:
        kpi("VERSION A WINS", a_wins, "Significant results")

    with c3:
        kpi("VERSION B WINS", b_wins, "Significant results")

    with c4:
        kpi("NEED MORE DATA", pending, "Inconclusive results")

    st.write("")
    st.subheader("Your Experiment Workflow")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">🚀 Create an experiment</div>
            <p>Define two versions and select your business goal.</p>
            <p style="color:#a78bfa">01 / EXPERIMENT SETUP</p>
        </div>
        <div class="panel">
            <div class="panel-title">📊 Analyze performance</div>
            <p>Compare conversion rates and statistical results.</p>
            <p style="color:#a78bfa">02 / DATA ANALYSIS</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">🧠 Discover insights</div>
            <p>Identify data-quality problems and experiment risks.</p>
            <p style="color:#a78bfa">03 / SMART INSIGHTS</p>
        </div>
        <div class="panel">
            <div class="panel-title">🏆 Make decisions</div>
            <p>Get an automatic recommendation based on your results.</p>
            <p style="color:#a78bfa">04 / FINAL DECISION</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Recent Experiments")

    if total:
        st.dataframe(
            history.head(5)[[
                "name", "variant_a", "variant_b",
                "rate_a", "rate_b", "recommendation"
            ]],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No experiments saved yet. Create your first experiment.")


# =====================================================
# CREATE EXPERIMENT
# =====================================================

elif page == "Create Experiment":

    header(
        "Create New Experiment",
        "Configure the two variants you want to compare."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    with st.form("create_form"):

        name = st.text_input(
            "Experiment Name",
            value="Shopping Button Test"
        )

        c1, c2 = st.columns(2)

        with c1:
            a_name = st.text_input(
                "Version A",
                value="Add to Cart"
            )

        with c2:
            b_name = st.text_input(
                "Version B",
                value="Buy Now"
            )

        goal = st.selectbox(
            "Primary Experiment Goal",
            ["Purchase", "Signup", "Click", "Registration", "Other"]
        )

        st.divider()

        submitted = st.form_submit_button(
            "Create Experiment →",
            use_container_width=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:

        if not name.strip() or not a_name.strip() or not b_name.strip():
            st.error("Please enter all experiment names.")
        elif a_name.strip().lower() == b_name.strip().lower():
            st.error("Version A and Version B must have different names.")
        else:
            st.session_state.experiment_name = name.strip()
            st.session_state.a_name = a_name.strip()
            st.session_state.b_name = b_name.strip()
            st.session_state.goal = goal
            st.session_state.data = None
            st.session_state.saved = False

            st.success("Your experiment was created successfully!")

            st.info(
                f"Experiment: {name} | "
                f"Goal: {goal} | "
                f"Versions: {a_name} vs {b_name}"
            )

            st.write("Now open **Experiment Analysis** from the sidebar.")


# =====================================================
# EXPERIMENT ANALYSIS
# =====================================================

elif page == "Experiment Analysis":

    header(
        "Experiment Analysis",
        "Generate, import and analyze your A/B testing results."
    )

    if not st.session_state.experiment_name:

        st.warning("Please create an experiment first.")
        st.stop()

    name = st.session_state.experiment_name
    an = st.session_state.a_name
    bn = st.session_state.b_name

    st.markdown(f"""
    <div class="panel">
        <div class="panel-title">ACTIVE EXPERIMENT</div>
        <h3>{name}</h3>
        <p>{an} &nbsp; VS &nbsp; {bn}</p>
        <p>Primary Goal: {st.session_state.goal}</p>
    </div>
    """, unsafe_allow_html=True)

    mode = st.radio(
        "SELECT DATA SOURCE",
        [
            "Automatic Simulation",
            "Manual Data Entry",
            "CSV Upload"
        ],
        horizontal=True
    )

    # -------- SIMULATION --------

    if mode == "Automatic Simulation":

        st.subheader("Simulation Configuration")

        c1, c2 = st.columns(2)

        with c1:
            va = st.number_input(
                f"{an} Visitors",
                100, 1000000, 1000, step=100
            )

            expected_a = st.number_input(
                f"{an} Expected Conversion (%)",
                0.1, 99.9, 10.0
            )

        with c2:
            vb = st.number_input(
                f"{bn} Visitors",
                100, 1000000, 1000, step=100
            )

            expected_b = st.number_input(
                f"{bn} Expected Conversion (%)",
                0.1, 99.9, 12.0
            )

        if st.button("⚡ Generate Experiment Data"):

            ca = int(np.random.binomial(
                int(va), expected_a / 100
            ))

            cb = int(np.random.binomial(
                int(vb), expected_b / 100
            ))

            st.session_state.data = {
                "va": int(va), "ca": ca,
                "vb": int(vb), "cb": cb,
                "source": "Simulation"
            }

            st.session_state.saved = False

            st.success("Simulated experiment data generated!")

    # -------- MANUAL ENTRY --------

    elif mode == "Manual Data Entry":

        st.subheader("Enter Observed Experiment Results")

        c1, c2 = st.columns(2)

        with c1:
            va = st.number_input(
                f"{an} Total Visitors",
                1, 10000000, 1000
            )

            ca = st.number_input(
                f"{an} Total Conversions",
                0, 10000000, 100
            )

        with c2:
            vb = st.number_input(
                f"{bn} Total Visitors",
                1, 10000000, 1000
            )

            cb = st.number_input(
                f"{bn} Total Conversions",
                0, 10000000, 120
            )

        if st.button("Use Manual Results"):

            if ca > va or cb > vb:
                st.error("Conversions cannot exceed visitors.")
            else:
                st.session_state.data = {
                    "va": int(va), "ca": int(ca),
                    "vb": int(vb), "cb": int(cb),
                    "source": "Manual"
                }

                st.session_state.saved = False
                st.success("Manual data accepted!")

    # -------- CSV UPLOAD --------

    else:

        st.subheader("Upload Experiment Dataset")

        st.info(
            "CSV format: variant, visitors, conversions. "
            "Include exactly one row for A and one for B."
        )

        sample = pd.DataFrame({
            "variant": ["A", "B"],
            "visitors": [1000, 1000],
            "conversions": [100, 120]
        })

        st.download_button(
            "Download Sample CSV Format",
            sample.to_csv(index=False),
            "sample_experiment.csv",
            "text/csv"
        )

        uploaded = st.file_uploader(
            "Upload your CSV file",
            type=["csv"]
        )

        if uploaded:

            try:
                df = pd.read_csv(uploaded)
                df.columns = df.columns.str.strip().str.lower()

                required = {"variant", "visitors", "conversions"}

                if not required.issubset(df.columns):
                    st.error(
                        "CSV must contain variant, visitors and conversions."
                    )
                else:
                    df["variant"] = (
                        df["variant"].astype(str).str.strip().str.upper()
                    )

                    a = df[df["variant"] == "A"]
                    b = df[df["variant"] == "B"]

                    if len(a) != 1 or len(b) != 1:
                        st.error(
                            "CSV must have exactly one row for A and one for B."
                        )
                    else:
                        va = pd.to_numeric(a.iloc[0]["visitors"], errors="raise")
                        ca = pd.to_numeric(a.iloc[0]["conversions"], errors="raise")
                        vb = pd.to_numeric(b.iloc[0]["visitors"], errors="raise")
                        cb = pd.to_numeric(b.iloc[0]["conversions"], errors="raise")

                        if any(
                            not np.isfinite(x) or float(x) != int(x)
                            for x in [va, ca, vb, cb]
                        ):
                            st.error("Visitor and conversion counts must be whole numbers.")
                        elif min(va, vb) <= 0 or min(ca, cb) < 0 or ca > va or cb > vb:
                            st.error("Your CSV contains invalid counts.")
                        elif st.button("Import CSV Results"):
                            st.session_state.data = {
                                "va": int(va), "ca": int(ca),
                                "vb": int(vb), "cb": int(cb),
                                "source": "CSV"
                            }
                            st.session_state.saved = False
                            st.success("CSV results imported!")

            except Exception as e:
                st.error(f"CSV error: {e}")

    # -------- RESULTS --------

    if st.session_state.data:

        d = st.session_state.data

        va, ca = d["va"], d["ca"]
        vb, cb = d["vb"], d["cb"]

        ra, rb, p, low, high = analyze(va, ca, vb, cb)

        difference = (rb - ra) * 100

        st.divider()

        st.subheader("📊 Experiment Performance")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(an, f"{ra * 100:.2f}%", f"{ca} / {va} conversions")

        with c2:
            st.metric(bn, f"{rb * 100:.2f}%", f"{cb} / {vb} conversions")

        with c3:
            st.metric(
                "Conversion Difference",
                f"{abs(difference):.2f} pp",
                f"{bn} compared with {an}"
            )

        # Chart

        chart_data = pd.DataFrame({
            "Variant": [an, bn],
            "Conversion Rate": [ra * 100, rb * 100]
        })

        fig = px.bar(
            chart_data,
            x="Variant",
            y="Conversion Rate",
            color="Variant",
            text_auto=".2f",
            title="Conversion Rate Comparison",
            color_discrete_sequence=["#818cf8", "#a78bfa"]
        )

        fig.update_layout(
            paper_bgcolor="#131e33",
            plot_bgcolor="#131e33",
            font_color="white",
            showlegend=False,
            yaxis_title="Conversion Rate (%)",
            xaxis_title=""
        )

        st.plotly_chart(fig, use_container_width=True)

        # Statistical results

        st.subheader("🧠 Statistical Significance")

        s1, s2, s3 = st.columns(3)

        s1.metric("P-value", f"{p:.5f}")
        s2.metric("Confidence Level", "95%")
        s3.metric(
            "Statistical Result",
            "Significant" if p < 0.05 else "Not Significant"
        )

        st.write(
            f"**95% Confidence Interval for B − A:** "
            f"{low * 100:.2f}% to {high * 100:.2f}%"
        )

        st.caption(
            "The p-value uses a two-sided two-proportion z-test. "
            "The confidence interval uses the normal approximation."
        )

        # Bias checks

        st.subheader("🛡️ Data Quality & Bias Detection")

        imbalance = abs(va - vb) / max(va, vb)

        q1, q2 = st.columns(2)

        with q1:
            if imbalance > 0.10:
                st.warning(
                    "Visitor counts differ by more than 10%. "
                    "Check against your planned allocation."
                )
            else:
                st.success("Visitor counts are reasonably balanced.")

        with q2:
            if min(va, vb) < 100:
                st.warning("Small sample size. Interpret results cautiously.")
            else:
                st.success("Both variants have at least 100 visitors.")

        st.caption(
            "Aggregate counts cannot detect duplicate users or missing "
            "individual records. Use user-level data checks for those issues."
        )

        # Reliability score

        score = 100
        reasons = []

        if min(va, vb) < 100:
            score -= 20
            reasons.append("Small sample size")

        if imbalance > 0.10:
            score -= 20
            reasons.append("Traffic imbalance needs review")

        if p >= 0.05:
            reasons.append("No statistically significant winner")

        st.subheader("Reliability Diagnostic")

        st.progress(score / 100)

        st.metric("Diagnostic Score", f"{score}/100")

        if reasons:
            for reason in reasons:
                st.write("•", reason)
        else:
            st.success("No basic diagnostic warnings detected.")

        st.caption(
            "This transparent score is a simple diagnostic, "
            "not a probability that the experiment is correct."
        )

        # Sample size and early stopping

        st.subheader("⏱️ Experiment Progress")

        baseline = st.number_input(
            "Planning baseline conversion rate (%)",
            0.1, 99.0, 10.0,
            key="planning_baseline"
        )

        improvement = st.number_input(
            "Minimum improvement (percentage points)",
            0.1, 50.0, 2.0,
            key="planning_improvement"
        )

        required = calculate_sample_size(
            baseline / 100,
            improvement / 100,
            0.95,
            0.80
        )

        if required:
            st.write(f"Planned sample size: **{required:,} per variant**")

            if va < required or vb < required:
                st.warning(
                    "The planned sample size has not yet been reached. "
                    "Avoid declaring a winner from repeated interim checks."
                )
            else:
                st.success("The planned sample size has been reached.")
        # Business impact

        st.subheader("💰 Business Impact Calculator")

        c1, c2 = st.columns(2)

        with c1:
            revenue = st.number_input(
                "Revenue per conversion (₹)",
                0.0, 10000000.0, 200.0
            )

        with c2:
            monthly_visitors = st.number_input(
                "Expected monthly visitors per version",
                0, 10000000, 10000
            )

        extra_conversions = monthly_visitors * (rb - ra)
        extra_revenue = extra_conversions * revenue

        b1, b2 = st.columns(2)

        b1.metric(
            "Estimated Additional Conversions",
            f"{extra_conversions:,.1f}"
        )

        b2.metric(
            "Estimated Revenue Difference",
            f"₹{extra_revenue:,.2f}"
        )

        st.caption(
            "This is a projection based on observed rates, not guaranteed "
            "additional revenue. Negative values mean B is estimated to "
            "generate less than A."
        )

        # Final recommendation

        st.divider()
        st.subheader("🏆 Intelligent Final Recommendation")

        if p >= 0.05:
            recommendation = "Collect More Data"

            st.warning(
                "COLLECT MORE DATA\n\n"
                "The observed difference is not statistically significant. "
                "There is not enough evidence to select a winner."
            )

        elif rb > ra:
            recommendation = "Version B Wins"

            st.success(
                f"VERSION B ({bn}) PERFORMS BETTER\n\n"
                f"B has a conversion rate of {rb * 100:.2f}% "
                f"compared with A at {ra * 100:.2f}%."
            )

        elif ra > rb:
            recommendation = "Version A Wins"

            st.success(
                f"VERSION A ({an}) PERFORMS BETTER\n\n"
                f"A has a conversion rate of {ra * 100:.2f}% "
                f"compared with B at {rb * 100:.2f}%."
            )

        else:
            recommendation = "Collect More Data"
            st.warning("No clear winner was detected.")

        if d["source"] == "Simulation":
            st.info(
                "SIMULATED DATA: These are hypothetical results generated "
                "for demonstration, not actual customer purchases."
            )
        # Save

        if st.button("💾 Save Experiment Results"):

            if not st.session_state.saved:

                save_experiment((
                    name, an, bn,
                    va, ca, vb, cb,
                    ra, rb, p,
                    recommendation,
                    datetime.now().strftime("%Y-%m-%d %H:%M")
                ))

                st.session_state.saved = True
                st.success("Experiment results saved successfully!")

            else:
                st.info("These results have already been saved.")


# =====================================================
# SAMPLE SIZE PREDICTOR
# =====================================================

elif page == "Sample Size Predictor":

    header(
        "Smart Sample Size Predictor",
        "Plan your experiment before collecting data."
    )

    st.markdown("""
    <div class="panel">
        <div class="panel-title">SAMPLE SIZE CONFIGURATION</div>
        <p>Estimate how many visitors are needed for each version.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        baseline = st.number_input(
            "Baseline conversion rate (%)",
            0.1, 99.0, 10.0
        )

        improvement = st.number_input(
            "Minimum improvement (percentage points)",
            0.1, 50.0, 2.0
        )

    with c2:
        confidence = st.selectbox(
            "Confidence Level",
            [90, 95, 99],
            index=1
        )

        power = st.selectbox(
            "Statistical Power",
            [70, 80, 90],
            index=1
        )

    if st.button("Calculate Required Sample Size"):

        result = calculate_sample_size(
            baseline / 100,
            improvement / 100,
            confidence / 100,
            power / 100
        )

        if result:

            a, b = st.columns(2)

            with a:
                kpi(
                    "REQUIRED VISITORS PER VERSION",
                    f"{result:,}"
                )

            with b:
                kpi(
                    "TOTAL REQUIRED VISITORS",
                    f"{result * 2:,}"
                )

            st.success("Sample size calculation completed.")

            st.caption(
                "Approximate planning estimate for a two-sided "
                "comparison of two independent conversion rates."
            )

        else:
            st.error(
                "Invalid inputs. Target conversion rate must be "
                "greater than baseline and below 100%."
            )


# =====================================================
# EXPERIMENT HISTORY
# =====================================================

elif page == "Experiment History":

    header(
        "Experiment History",
        "Review and export your previously saved experiments."
    )

    history = get_history()

    if history.empty:

        st.info("No saved experiments found.")

    else:

        c1, c2 = st.columns(2)

        c1.metric("Total Saved Experiments", len(history))

        c2.metric(
            "Latest Experiment",
            str(history.iloc[0]["name"])[:25]
        )

        st.subheader("Saved Experiment Records")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        csv = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Experiment History",
            csv,
            "ExperimentIQ_History.csv",
            "text/csv"
        )

        st.subheader("Previous Experiment Outcomes")

        fig = px.pie(
            history,
            names="recommendation",
            title="Experiment Recommendation Distribution",
            color_discrete_sequence=[
                "#818cf8", "#a78bfa", "#22c55e"
            ]
        )

        fig.update_layout(
            paper_bgcolor="#131e33",
            font_color="white"
        )

        st.plotly_chart(fig, use_container_width=True)

elif page == "Advanced Analysis":
        render_improvements()
# ---------------- FOOTER ----------------

st.markdown("""
<div style="
text-align:center;
padding:25px;
color:#64748b;
border-top:1px solid #263653;
margin-top:35px;
font-size:12px;">
EXPERIMENTIQ © 2026 | INTELLIGENT A/B TESTING PLATFORM
<br>
Test Smarter • Analyze Better • Decide Confidently
</div>
""", unsafe_allow_html=True)
