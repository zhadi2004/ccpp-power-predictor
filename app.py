"""
CCPP Net Power Output Predictor - Stage 3 (ChE442 Machine Learning for Chemical Engineering)
Layout requested by the supervisor: 1) The Problem  ->  2) Our Solution  ->  3) Analysis
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

BASE = Path(__file__).parent
FEATURES = ["AT", "V", "AP", "RH"]
NAMES = {"AT": "Ambient Temperature", "V": "Exhaust Vacuum", "AP": "Ambient Pressure", "RH": "Relative Humidity"}
UNITS = {"AT": "°C", "V": "cm Hg", "AP": "mbar", "RH": "%"}
ICONS = {"AT": "🌡️", "V": "🌀", "AP": "🧭", "RH": "💧"}
# Expected direction of the effect of each variable on PE from thermodynamics (RH is ambiguous)
EXPECTED_SIGN = {"AT": -1, "V": -1, "AP": +1}

# colour palette used everywhere (cards + charts)
INDIGO, AMBER, RED, GREEN, GREY = "#4F46E5", "#F59E0B", "#EF4444", "#10B981", "#94A3B8"

st.set_page_config(page_title="CCPP Power Output Predictor", page_icon="⚡", layout="wide")

# ----------------------------------------------------------------------------- styling
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 55%, #0EA5E9 100%);
       border-radius: 20px; padding: 2rem 2.2rem; color: white; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0 0 .3rem 0; font-size: 2.1rem; line-height: 1.2;}
.hero p {color: #E0E7FF; margin: 0; font-size: 1.05rem;}
.hero .who {margin-top: .9rem; font-size: .82rem; color: #C7D2FE;}
.card {background: white; border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.1rem 1.2rem;
       box-shadow: 0 1px 3px rgba(15,23,42,.06); height: 100%;}
.card h4 {margin: 0 0 .35rem 0; color: #312E81;}
.card p {margin: 0; color: #475569; font-size: .95rem;}
.step {display:inline-flex; align-items:center; justify-content:center; width: 30px; height: 30px;
       border-radius: 50%; background: #4F46E5; color: white; font-weight: 700; margin-bottom: .5rem;}
.bignum {font-size: 3.2rem; font-weight: 800; color: #4F46E5; line-height: 1;}
.bigunit {font-size: 1.2rem; color: #64748B; font-weight: 600;}
.pill {display:inline-block; padding: .2rem .75rem; border-radius: 999px; font-size: .85rem; font-weight: 600;}
.plain {background: #EEF2FF; border-left: 5px solid #4F46E5; border-radius: 10px;
        padding: .8rem 1rem; color: #1E293B; margin: .6rem 0 1rem 0;}
.plain b.t {color: #4F46E5;}
.var {background: white; border: 1px solid #E2E8F0; border-radius: 14px; padding: .7rem .9rem; margin-bottom: .55rem;}
.var .n {font-weight: 700; color: #312E81;}
.var .d {color: #64748B; font-size: .88rem;}
div[data-testid="stMetric"] {background: white; border: 1px solid #E2E8F0; border-radius: 14px; padding: .8rem 1rem;}
/* big tabs */
div[data-baseweb="tab-list"] {gap: 1.2rem; border-bottom: 2px solid #E2E8F0;}
button[data-baseweb="tab"] {height: auto; padding: .9rem 1.4rem;}
/* Larger tab labels: target Streamlit/BaseWeb tab buttons and their text */
div[data-testid="stTabs"] button[role="tab"],
div[data-testid="stTabs"] button[role="tab"] *,
div[data-baseweb="tab-list"] button[role="tab"],
div[data-baseweb="tab-list"] button[role="tab"] * {
    font-size: 24px !important;
    font-weight: 700 !important;
    line-height: 1.35 !important;
}
button[data-baseweb="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] p {color: #4F46E5 !important;}
div[data-baseweb="tab-highlight"] {background-color: #4F46E5 !important; height: 4px !important;}

/* Force a light look even if the viewer's browser / Streamlit is in dark mode */
.stApp {background: #F8FAFC; color: #1E293B;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {color: #1E293B;}
.stApp [data-testid="stCaptionContainer"] {color: #64748B;}
.hero h1, .hero p {color: white !important;}
.hero .who {color: #C7D2FE !important;}
.card h4 {color: #312E81 !important;} .card p {color: #475569 !important;}
.var .n {color: #312E81 !important;} .var .d {color: #64748B !important;}
.plain, .plain * {color: #1E293B;} .plain b.t {color: #4F46E5 !important;}
div[data-testid="stMetric"] * {color: #1E293B !important;}
div[data-testid="stMetricLabel"] * {color: #64748B !important;}
div[data-testid="stMetricValue"] * {color: #4F46E5 !important;}
div[data-testid="stMetricDelta"] * {color: inherit !important;}
button[data-baseweb="tab"] {color: #334155 !important;}
[data-testid="stHeader"] {background: #F8FAFC;}

/* custom components with fixed colours (independent of Streamlit's theme) */
.kpi {background: white; border: 1px solid #E2E8F0; border-radius: 14px; padding: .8rem 1rem; margin-bottom: .5rem;}
.kpi .l {color: #64748B !important; font-size: .85rem;}
.kpi .v {color: #4F46E5 !important; font-size: 1.9rem; font-weight: 600; line-height: 1.25;}
.kpi .s {font-size: .82rem; font-weight: 600; margin-top: .1rem;}
.kpi .s.good {color: #047857 !important;} .kpi .s.bad {color: #B91C1C !important;} .kpi .s.neu {color: #64748B !important;}
.callout {border-radius: 12px; padding: .85rem 1.05rem; margin-bottom: .6rem; border-left: 5px solid;}
.callout, .callout * {color: #1E293B !important;}
.callout.info {background: #E0F2FE; border-color: #0EA5E9;}
.callout.success {background: #D1FAE5; border-color: #10B981;}
.callout.warning {background: #FEF3C7; border-color: #F59E0B;}
.callout ul {margin: .3rem 0 0 1.1rem; padding: 0;}
.callout .big {font-size: 1.4rem; font-weight: 700;}
.tblwrap {overflow-x: auto; margin-bottom: .6rem;}
.tblwrap table {border-collapse: collapse; width: 100%; background: white; font-size: .88rem;}
.tblwrap th {background: #EEF2FF; color: #312E81 !important; text-align: left; padding: .45rem .7rem;}
.tblwrap td {color: #1E293B !important; padding: .4rem .7rem; border-top: 1px solid #E2E8F0;}
/* buttons */
.stButton > button {background: white !important; border: 1.5px solid #A5B4FC !important; border-radius: 12px;}
.stButton > button:hover {background: #EEF2FF !important; border-color: #4F46E5 !important;}
.stButton > button, .stButton > button * {color: #312E81 !important; font-weight: 600;}
/* expanders, slider end labels */
[data-testid="stExpander"] {background: white; border: 1px solid #E2E8F0 !important; border-radius: 12px;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {color: #312E81 !important;}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {color: #64748B !important;}
</style>
""",
    unsafe_allow_html=True,
)


def kpi(label, value, note=None, good=None):
    cls = {True: "good", False: "bad", None: "neu"}[good]
    n = f'<div class="s {cls}">{note}</div>' if note else ""
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>{n}</div>',
                unsafe_allow_html=True)


def callout(html, kind="info"):
    st.markdown(f'<div class="callout {kind}">{html}</div>', unsafe_allow_html=True)


def table(df):
    st.markdown(f'<div class="tblwrap">{df.to_html(border=0)}</div>', unsafe_allow_html=True)


def card(title, body, step=None):
    badge = f'<div class="step">{step}</div>' if step else ""
    st.markdown(f'<div class="card">{badge}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def plain(text):
    """A highlighted 'in plain words' box that explains a result simply."""
    st.markdown(f'<div class="plain"><b class="t">In plain words:</b> {text}</div>', unsafe_allow_html=True)


def style_ax(ax, title=None, xlabel=None, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBD5E1")
    ax.tick_params(colors="#475569", labelsize=9)
    ax.grid(alpha=0.25, lw=0.6)
    if title: ax.set_title(title, fontsize=11, fontweight="bold", color="#312E81", loc="left")
    if xlabel: ax.set_xlabel(xlabel, fontsize=9.5, color="#334155")
    if ylabel: ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_model():
    return joblib.load(BASE / "ccpp_rf_pipeline.pkl")


@st.cache_data
def load_json(name):
    with open(BASE / name) as f:
        return json.load(f)


@st.cache_data
def load_results():
    return pd.read_csv(BASE / "test_results.csv")


try:
    model = load_model()
    ranges = load_json("feature_ranges.json")
    info = load_json("app_info.json")
    results = load_results()
except Exception as e:  # missing or incompatible files
    st.error("Could not load the model files. Make sure ccpp_rf_pipeline.pkl, feature_ranges.json, "
             "test_results.csv and app_info.json are in the same folder as app.py, and that "
             "requirements.txt pins the same scikit-learn version used for training.")
    st.exception(e)
    st.stop()

metrics = pd.DataFrame(info["metrics"]).set_index("Model")
BASE_NAME, DEF_NAME, OPT_NAME = metrics.index[0], metrics.index[1], metrics.index[2]
opt_rmse = metrics.loc[OPT_NAME, "Test RMSE (MW)"]
base_rmse = metrics.loc[BASE_NAME, "Test RMSE (MW)"]
opt_r2 = metrics.loc[OPT_NAME, "Test R2"]
opt_mae = metrics.loc[OPT_NAME, "Test MAE (MW)"]
opt_mape = metrics.loc[OPT_NAME, "Test MAPE (%)"]
mean_pe = results["actual"].mean()
pe_min, pe_max = results["actual"].min(), results["actual"].max()
q_low, q_high = results["actual"].quantile([0.33, 0.66])


def predict(values: dict) -> float:
    return float(model.predict(pd.DataFrame([values])[FEATURES])[0])


# ----------------------------------------------------------------------------- header
st.markdown(
    f"""
<div class="hero">
  <h1>⚡ How much power will the plant deliver?</h1>
  <p>A machine learning model that predicts the net electrical output of a Combined Cycle Power Plant
     from just four weather and condenser readings.</p>
  <div class="who">ChE442 Machine Learning for Chemical Engineering &nbsp;|&nbsp; Hamza Saif (2023-CH-247) &amp;
  Syed Hadi Ali Zaidi (2023-CH-257) &nbsp;|&nbsp; Supervisor: Dr. Zohaib Atiq Khan &nbsp;|&nbsp; UET Lahore</div>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    kpi("Model accuracy (R²)", f"{opt_r2:.3f}", "1.0 = perfect prediction")
with k2:
    kpi("Typical error (RMSE)", f"{opt_rmse:.2f} MW", "on unseen data")
with k3:
    kpi("Error vs plant output", f"{100 * opt_rmse / mean_pe:.1f} %")
with k4:
    kpi("Hours of data used", f"{info['data']['n_total']:,}")

st.write("")
tab1, tab2, tab3 = st.tabs(["1️⃣  The Problem", "2️⃣  Our Solution", "3️⃣  The Analysis"])

# Apply tab-label font sizing after Streamlit has created the tabs.
st.markdown(
    """
    <style>
    /* Target the actual text inside Streamlit's tab buttons */
    [data-testid="stTabs"] [role="tab"] p,
    [data-testid="stTabs"] [role="tab"] span,
    [data-testid="stTabs"] [role="tab"] div,
    [data-testid="stTabs"] button[data-baseweb="tab"] p,
    [data-testid="stTabs"] button[data-baseweb="tab"] span {
        font-size: 22px !important;
        font-weight: 700 !important;
        line-height: 1.4 !important;
    }

    /* Keep the tab buttons tall enough for the larger labels */
    [data-testid="stTabs"] [role="tab"] {
        min-height: 56px !important;
        padding: 10px 18px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================= 1. PROBLEM
with tab1:
    st.header("The Problem")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("🏭 The system: a Combined Cycle Power Plant")
        st.write("A CCPP gets more electricity from the same fuel by combining two power cycles:")
        a, b, c = st.columns(3)
        with a:
            card("Gas turbine", "Air is compressed, burned with fuel and expanded through a turbine (Brayton cycle).", "1")
        with b:
            card("Heat recovery (HRSG)", "Hot exhaust gas makes steam instead of being wasted.", "2")
        with c:
            card("Steam turbine", "Steam drives a second turbine; a condenser under vacuum closes the loop (Rankine cycle).", "3")
        st.write("")
        plain("we treat the whole plant as one black box. We feed in the weather and condenser conditions, "
              "and we get out the net electrical power sent to the grid.")

        st.subheader("❓ What is the problem?")
        st.write(
            "The plant's output changes with the weather and the condenser vacuum. Hot air is less dense, so the "
            "compressor takes in less air mass and the gas turbine makes less power. A poorer condenser vacuum raises "
            "the steam turbine back-pressure and reduces the steam cycle output. Operators and planners need a "
            "**fast, reliable estimate of output for any set of operating conditions.**"
        )
        st.subheader("🤖 Why machine learning instead of a mechanistic model?")
        st.write(
            "A first-principles model needs plant-specific data: turbine performance maps, compressor curves, "
            "HRSG heat-transfer parameters and detailed thermodynamic properties. Machine learning learns the "
            "relationship directly from measured plant data, handles non-linear interactions between the variables, "
            "and predicts instantly once trained. It is used as a **complementary tool** and is checked against "
            "thermodynamics in the analysis section."
        )
    with right:
        st.subheader("🧩 ML task")
        callout('<b>Supervised regression</b><div class="big">PE = f(AT, V, AP, RH)</div>', "info")
        st.markdown("**Inputs and output**")
        for f in FEATURES:
            st.markdown(f'<div class="var"><span class="n">{ICONS[f]} {f}</span> &nbsp;·&nbsp; {NAMES[f]}'
                        f'<div class="d">Unit: {UNITS[f]}</div></div>', unsafe_allow_html=True)
        st.markdown('<div class="var" style="border-color:#4F46E5"><span class="n">⚡ PE (target)</span> &nbsp;·&nbsp; '
                    'Net electrical power<div class="d">Unit: MW</div></div>', unsafe_allow_html=True)
        st.subheader("📊 Dataset")
        st.write(f"UCI *Combined Cycle Power Plant*: 9,568 hourly averages, 2006-2011, full-load operation. "
                 f"After cleaning, **{info['data']['n_total']:,}** rows were used "
                 f"({info['data']['duplicates_removed']} duplicates and {info['data']['outliers_removed']} extreme "
                 f"outliers removed).")

# ============================================================================= 2. SOLUTION
with tab2:
    st.header("Our Solution")
    st.subheader("How the model was built")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        card("Clean the data", "Duplicates removed, physical validity check, outliers (|z| > 3) removed.", "1")
    with p2:
        card("Split & scale", f"{info['data']['n_train']:,} training / {info['data']['n_test']:,} test rows. "
                              "Scaler fitted on training data only.", "2")
    with p3:
        card("Baseline vs optimized", "Baseline: Multiple Linear Regression. Optimized: Random Forest tuned with "
                                      "RandomizedSearchCV (5-fold CV).", "3")
    with p4:
        card("Evaluate", f"Held-out test set. Optimized RMSE = <b>{opt_rmse:.2f} MW</b> vs baseline "
                         f"<b>{base_rmse:.2f} MW</b>.", "4")

    st.write("")
    st.subheader("🎛️ Try the model yourself")
    st.caption("Sliders are limited to the range of the training data, because the model cannot be trusted outside "
               "the conditions it has seen.")

    # presets: set slider values through session_state
    PRESETS = {
        "❄️ Cool day": {"AT": 8.0, "V": 40.0, "AP": 1020.0, "RH": 80.0},
        "🌤️ Average day": {f: float(round(ranges[f]["mean"], 2)) for f in FEATURES},
        "🔥 Hot day": {"AT": 33.0, "V": 75.0, "AP": 1005.0, "RH": 50.0},
    }
    for f in FEATURES:
        st.session_state.setdefault(f, float(round(ranges[f]["mean"], 2)))

    def apply_preset(name):
        for f, v in PRESETS[name].items():
            lo, hi = float(round(ranges[f]["min"], 2)), float(round(ranges[f]["max"], 2))
            st.session_state[f] = float(min(max(v, lo), hi))

    pc = st.columns(3)
    for col, name in zip(pc, PRESETS):
        col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    in_col, out_col = st.columns([3, 2], gap="large")
    with in_col:
        values = {}
        for f in FEATURES:
            r = ranges[f]
            values[f] = st.slider(
                f"{ICONS[f]} {NAMES[f]} ({f}) [{UNITS[f]}]",
                min_value=float(round(r["min"], 2)), max_value=float(round(r["max"], 2)),
                step=0.01, key=f,
            )

    pred_opt = predict(values)
    if pred_opt < q_low:
        level, bg, fg = "Low output", "#FEE2E2", "#B91C1C"
    elif pred_opt > q_high:
        level, bg, fg = "High output", "#D1FAE5", "#047857"
    else:
        level, bg, fg = "Typical output", "#FEF3C7", "#B45309"

    with out_col:
        with st.container(border=True):
            st.markdown("**Predicted net power output**")
            st.markdown(f'<span class="bignum">{pred_opt:.1f}</span> <span class="bigunit">MW</span> &nbsp; '
                        f'<span class="pill" style="background:{bg};color:{fg}">{level}</span>',
                        unsafe_allow_html=True)
            st.write("")
            diff = pred_opt - mean_pe
            st.write(f"That is **{abs(diff):.1f} MW {'above' if diff >= 0 else 'below'}** the average plant output "
                     f"({mean_pe:.1f} MW).")
            st.progress(float(np.clip((pred_opt - pe_min) / (pe_max - pe_min), 0, 1)),
                        text=f"Position within the observed range ({pe_min:.0f} to {pe_max:.0f} MW)")
            st.caption(f"Typical model error: ±{opt_rmse:.2f} MW, so the expected range is about "
                       f"{pred_opt - opt_rmse:.1f} to {pred_opt + opt_rmse:.1f} MW.")

    callout("👉 Next, open the <b>3️⃣ The Analysis</b> tab to see how good the model is and why it behaves this way. "
            "The sensitivity plots there use the slider values you set here.", "info")

# ============================================================================= 3. ANALYSIS
with tab3:
    st.header("The Analysis")

    # ---- 3.1 performance
    st.subheader("3.1 Baseline vs optimized model (held-out test set)")
    m1, m2, m3, m4 = st.columns(4)
    bm = metrics.loc[BASE_NAME]
    with m1:
        kpi("Test R²", f"{opt_r2:.3f}", f"{opt_r2 - bm['Test R2']:+.3f} vs baseline", good=True)
    with m2:
        kpi("Test RMSE", f"{opt_rmse:.2f} MW", f"{opt_rmse - base_rmse:+.2f} MW vs baseline", good=opt_rmse < base_rmse)
    with m3:
        kpi("Test MAE", f"{opt_mae:.2f} MW", f"{opt_mae - bm['Test MAE (MW)']:+.2f} MW vs baseline",
            good=opt_mae < bm['Test MAE (MW)'])
    with m4:
        kpi("Test MAPE", f"{opt_mape:.2f} %", f"{opt_mape - bm['Test MAPE (%)']:+.2f} % vs baseline",
            good=opt_mape < bm['Test MAPE (%)'])

    cA, cB = st.columns([2, 3], gap="large")
    with cA:
        fig = Figure(figsize=(5.2, 3.6))
        ax = fig.subplots()
        short = ["Linear\n(baseline)", "Random Forest\n(default)", "Random Forest\n(tuned)"]
        bars = ax.bar(short, metrics["Test RMSE (MW)"], color=[GREY, "#A5B4FC", INDIGO], width=0.6)
        for b_, v in zip(bars, metrics["Test RMSE (MW)"]):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=9.5, fontweight="bold")
        style_ax(ax, "Test error (lower is better)", None, "RMSE (MW)")
        ax.set_ylim(0, metrics["Test RMSE (MW)"].max() * 1.18)
        fig.tight_layout()
        st.pyplot(fig)
    with cB:
        imp_rmse = 100 * (base_rmse - opt_rmse) / base_rmse
        tr, te = metrics.loc[OPT_NAME, "Train RMSE (MW)"], opt_rmse
        if opt_rmse < base_rmse:
            verdict = (f"The optimized Random Forest reduces the test RMSE by **{imp_rmse:.1f} %** compared with the "
                       f"linear baseline ({base_rmse:.2f} → {opt_rmse:.2f} MW). This shows that the relationship "
                       f"between operating conditions and power contains **non-linear and interaction effects** that a "
                       f"straight-line model cannot capture.")
        else:
            verdict = (f"On this data the optimized Random Forest ({opt_rmse:.2f} MW) does not beat the linear baseline "
                       f"({base_rmse:.2f} MW), which means the relationship is close to linear over the operating range.")
        st.markdown(
            f"**What the numbers mean physically.** R² = {opt_r2:.3f} means the model explains {100 * opt_r2:.1f} % of "
            f"the variation in plant output. The RMSE of {opt_rmse:.2f} MW is about {100 * opt_rmse / mean_pe:.2f} % of "
            f"the average output ({mean_pe:.1f} MW): the typical prediction error is small compared with the plant's "
            f"capacity.\n\n{verdict}\n\n"
            f"**Over-fitting check:** training RMSE = {tr:.2f} MW vs test RMSE = {te:.2f} MW"
            + (" (a small gap, so the model generalizes well)." if te - tr < 0.25 * te else
               " (a noticeable gap: the model fits the training data better than new data).")
        )
    with st.expander("See the full metrics table"):
        table(metrics.round(4))
    with st.expander("Best hyperparameters found by tuning"):
        table(pd.DataFrame({"Value": info["best_params"]}).astype(str))

    st.divider()

    # ---- 3.2 parity + residuals
    st.subheader("3.2 Predicted vs actual, and the errors")
    fig = Figure(figsize=(12, 4.6))
    axes = fig.subplots(1, 2)
    lims = [pe_min - 2, pe_max + 2]
    for ax, col, title, colr in zip(axes, ["pred_lr", "pred_rf_tuned"],
                                    ["Baseline: Linear Regression", "Optimized: Random Forest"], [GREY, INDIGO]):
        ax.scatter(results["actual"], results[col], s=7, alpha=0.35, color=colr)
        ax.plot(lims, lims, "--", lw=1.4, color=RED, label="perfect prediction")
        ax.set_xlim(lims); ax.set_ylim(lims)
        style_ax(ax, title, "Actual PE (MW)", "Predicted PE (MW)")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    st.pyplot(fig)
    plain("each dot is one hour from the test set. The closer the dots hug the red dashed line, the better the "
          "prediction. The Random Forest cloud is visibly tighter than the linear one.")

    resid = results["actual"] - results["pred_rf_tuned"]
    fig = Figure(figsize=(12, 4.2))
    a1, a2 = fig.subplots(1, 2)
    a1.scatter(results["pred_rf_tuned"], resid, s=7, alpha=0.35, color=INDIGO)
    a1.axhline(0, color=RED, ls="--", lw=1.3)
    style_ax(a1, "Errors vs predicted power", "Predicted PE (MW)", "Residual (MW)")
    a2.hist(resid, bins=40, color=INDIGO, edgecolor="white", alpha=0.85)
    style_ax(a2, "How big are the errors?", "Residual (MW)", "Count")
    fig.tight_layout()
    st.pyplot(fig)
    r1, r2 = st.columns(2)
    with r1:
        kpi("Average error (bias)", f"{resid.mean():.3f} MW", "close to zero = no systematic over/under-prediction")
    with r2:
        kpi("Spread of errors (std)", f"{resid.std():.2f} MW")
    st.write("A mean near zero and a flat, patternless band mean the errors are random measurement-level noise, not a "
             "missing physical effect. Wider scatter at the extremes would indicate less reliable predictions at "
             "unusual hot or cold conditions, where there is less data.")

    st.divider()

    # ---- 3.3 feature importance
    st.subheader("3.3 Which operating conditions matter most?")
    perm = pd.Series(info["perm_importance"]).reindex(FEATURES).sort_values()
    corr = info["correlation_with_PE"]
    fc1, fc2 = st.columns([3, 2], gap="large")
    with fc1:
        fig = Figure(figsize=(6.5, 3.6))
        ax = fig.subplots()
        cols = [INDIGO if k == perm.idxmax() else "#A5B4FC" for k in perm.index]
        ax.barh([f"{k}  ({NAMES[k]})" for k in perm.index], perm.values,
                color=cols, height=0.6)
        style_ax(ax, "Permutation importance", "Drop in R² when the variable is shuffled")
        fig.tight_layout()
        st.pyplot(fig)
    with fc2:
        rank = perm.sort_values(ascending=False)
        st.markdown("**Ranking (most to least influential)**")
        st.markdown(" › ".join(f"`{k}`" for k in rank.index))
        st.markdown("**Correlation with PE**")
        cc = st.columns(4)
        for c_, k in zip(cc, FEATURES):
            with c_:
                kpi(k, f"{corr[k]:+.2f}")
    plain("shuffling a variable and watching how much the model breaks tells us how much it relies on it. "
          "Ambient temperature is by far the most important input.")
    st.markdown(
        "- **AT** is expected to dominate: ambient temperature sets the density of the air entering the compressor, "
        "and so the air mass flow and the gas turbine output (the gas turbine produces most of the plant's power).\n"
        "- **V** acts through the steam cycle: a higher exhaust vacuum value means a worse condenser vacuum, a higher "
        "turbine back-pressure and a smaller enthalpy drop for the steam turbine. AT and V are strongly correlated "
        f"(cooling conditions follow the weather; VIF: AT = {info['vif']['AT']:.1f}, V = {info['vif']['V']:.1f}), so "
        "their importance partly overlaps.\n"
        "- **AP** has a smaller effect: higher pressure means denser inlet air.\n"
        "- **RH** is the weakest: moist air is slightly less dense, and RH is also correlated with temperature, so its "
        "correlation with PE should not be read as a direct cause."
    )

    st.divider()

    # ---- 3.4 sensitivity
    st.subheader("3.4 Sensitivity: how does power change with each variable?")
    st.caption("One variable is varied across its full range while the other three stay at the values set on the "
               "**Our Solution** tab. The red dot is your current input.")
    fig = Figure(figsize=(11, 6))
    axs = fig.subplots(2, 2).ravel()
    deltas = {}
    for ax, f in zip(axs, FEATURES):
        grid = np.linspace(ranges[f]["min"], ranges[f]["max"], 60)
        frame = pd.DataFrame({k: [values[k]] * len(grid) for k in FEATURES})
        frame[f] = grid
        ys = model.predict(frame[FEATURES])
        deltas[f] = float(ys[-1] - ys[0])
        ax.plot(grid, ys, lw=2.4, color=INDIGO)
        ax.fill_between(grid, ys, ys.min() - 2, color=INDIGO, alpha=0.07)
        ax.scatter([values[f]], [pred_opt], color=RED, zorder=5, s=55, edgecolor="white")
        style_ax(ax, f"Power vs {NAMES[f]}", f"{f} ({UNITS[f]})", "Predicted PE (MW)")
    fig.tight_layout()
    st.pyplot(fig)

    sc = st.columns(4)
    for c_, f in zip(sc, FEATURES):
        d = deltas[f]
        with c_:
            kpi(f"{ICONS[f]} {f}: {ranges[f]['min']:.0f} → {ranges[f]['max']:.0f} {UNITS[f]}",
                f"{d:+.1f} MW", "power rises ▲" if d > 0 else "power falls ▼")
            if f in EXPECTED_SIGN:
                if np.sign(d) == EXPECTED_SIGN[f]:
                    callout("Matches thermodynamics ✅", "success")
                else:
                    callout("Differs from thermodynamics at these settings ⚠️", "warning")
            else:
                callout("Minor effect, hard to interpret alone", "info")
    plain("a trustworthy data-driven model should reproduce known physics. Power should fall as ambient "
          "temperature rises (less dense air) and as the exhaust vacuum value rises (higher back-pressure), and "
          "rise slightly with ambient pressure (denser air). Humidity has only a minor effect.")

    st.divider()

    # ---- 3.5 conclusion
    st.subheader("3.5 Conclusions and limitations")
    cl, cr = st.columns(2, gap="large")
    with cl:
        callout("<b>What we found</b><ul>"
                f"<li>The tuned Random Forest predicts net power with R² = {opt_r2:.3f} and RMSE = {opt_rmse:.2f} MW on unseen data.</li>"
                "<li>Ambient temperature and exhaust vacuum are the main operating levers. They act through air density "
                "in the gas turbine and back-pressure in the steam turbine.</li></ul>", "success")
    with cr:
        callout("<b>Limitations</b><ul>"
                "<li>Valid only inside the range of the training data (full-load operation, 2006-2011).</li>"
                "<li>It cannot extrapolate and does not model fuel changes or part-load operation.</li>"
                "<li>It describes correlations in plant data. It does not replace a thermodynamic cycle simulation.</li></ul>",
                "warning")
    st.caption("Model: scikit-learn Random Forest pipeline | Data: UCI Combined Cycle Power Plant dataset")
