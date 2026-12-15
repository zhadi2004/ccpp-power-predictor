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
# Expected direction of the effect of each variable on PE from thermodynamics (RH is ambiguous)
EXPECTED_SIGN = {"AT": -1, "V": -1, "AP": +1}

st.set_page_config(page_title="CCPP Power Output Predictor", page_icon="⚡", layout="wide")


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
mean_pe = results["actual"].mean()


def predict(values: dict) -> float:
    return float(model.predict(pd.DataFrame([values])[FEATURES])[0])


# ----------------------------------------------------------------------------- header
st.title("⚡ Combined Cycle Power Plant: Net Power Output Predictor")
st.caption("ChE442 Machine Learning for Chemical Engineering  |  Hamza Saif (2023-CH-247) & "
           "Syed Hadi Ali Zaidi (2023-CH-257)  |  Supervisor: Dr. Zohaib Atiq Khan  |  UET Lahore")

c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("### 1️⃣ The Problem")
        st.write("How much electricity will a combined cycle plant deliver when the weather and condenser "
                 "conditions change?")
        st.markdown("[Go to The Problem ↓](#problem)")
with c2:
    with st.container(border=True):
        st.markdown("### 2️⃣ Our Solution")
        st.write(f"A tuned Random Forest model predicts net power (MW) from 4 operating conditions. "
                 f"Try it live below.")
        st.markdown("[Go to Our Solution ↓](#solution)")
with c3:
    with st.container(border=True):
        st.markdown("### 3️⃣ The Analysis")
        st.write(f"Test R² = **{opt_r2:.3f}**, RMSE = **{opt_rmse:.2f} MW**. "
                 f"Plots and chemical engineering interpretation.")
        st.markdown("[Go to The Analysis ↓](#analysis)")

st.divider()

# ============================================================================= 1. PROBLEM
st.header("1️⃣ The Problem", anchor="problem")

left, right = st.columns([3, 2])
with left:
    st.subheader("The system: a Combined Cycle Power Plant (CCPP)")
    st.write(
        "A CCPP combines two thermodynamic cycles to get more electricity from the same fuel:\n\n"
        "- **Gas turbine (Brayton cycle):** air is compressed, burned with fuel and expanded through a turbine.\n"
        "- **Heat Recovery Steam Generator (HRSG):** the hot exhaust gas makes steam instead of being wasted.\n"
        "- **Steam turbine (Rankine cycle):** the steam drives a second turbine; a condenser (kept under vacuum) "
        "closes the loop.\n\n"
        "**System boundary:** the model treats the whole plant as one block. Inputs are the ambient and "
        "condenser conditions; the output is the net electrical power delivered to the grid."
    )
    st.subheader("The problem")
    st.write(
        "The plant's net power output changes with the weather and the condenser vacuum. Hot air is less dense, so "
        "the compressor takes in less air mass and the gas turbine produces less power. A poorer condenser vacuum "
        "raises the steam turbine back-pressure and reduces the steam cycle output. Operators and planners need a "
        "**fast, reliable estimate of output for any set of operating conditions.**"
    )
    st.subheader("Why machine learning instead of a mechanistic model?")
    st.write(
        "A first-principles model needs plant-specific data: turbine performance maps, compressor curves, "
        "HRSG heat-transfer parameters and detailed thermodynamic properties. Machine learning learns the "
        "relationship directly from measured plant data, handles non-linear interactions between the variables, "
        "and predicts instantly once trained. It is used as a **complementary tool** and is checked against "
        "thermodynamics in the analysis section."
    )
with right:
    st.subheader("ML task formulation")
    st.info("**Supervised regression**\n\n**PE = f(AT, V, AP, RH)**")
    st.table(pd.DataFrame({
        "Variable": ["AT", "V", "AP", "RH", "PE (target)"],
        "Description": ["Ambient temperature", "Exhaust vacuum", "Ambient pressure",
                        "Relative humidity", "Net electrical power"],
        "Unit": ["°C", "cm Hg", "mbar", "%", "MW"],
    }).set_index("Variable"))
    st.subheader("Dataset")
    st.write(f"UCI *Combined Cycle Power Plant*: 9,568 hourly averages, 2006-2011, full-load operation. "
             f"After cleaning, **{info['data']['n_total']:,}** rows were used "
             f"({info['data']['duplicates_removed']} duplicates and {info['data']['outliers_removed']} extreme "
             f"outliers removed).")

st.divider()

# ============================================================================= 2. SOLUTION
st.header("2️⃣ Our Solution", anchor="solution")

st.subheader("How the model was built")
p1, p2, p3, p4 = st.columns(4)
p1.markdown("**① Clean the data**\n\nDuplicates removed, physical validity check, outliers (|z| > 3) removed.")
p2.markdown(f"**② Split & scale**\n\n{info['data']['n_train']:,} training / {info['data']['n_test']:,} test rows; "
            "StandardScaler fitted on training data only.")
p3.markdown("**③ Baseline vs optimized**\n\nBaseline: Multiple Linear Regression. Optimized: Random Forest tuned "
            "with RandomizedSearchCV (5-fold CV).")
p4.markdown(f"**④ Evaluate**\n\nHeld-out test set: R², RMSE, MAE, MAPE. Optimized RMSE = "
            f"**{opt_rmse:.2f} MW** vs baseline **{base_rmse:.2f} MW**.")

st.subheader("🎛️ Try the model: enter the operating conditions")
st.caption("Sliders are limited to the range of the training data, because the model cannot be trusted outside "
           "the conditions it has seen.")

in_col, out_col = st.columns([3, 2])
with in_col:
    values = {}
    for f in FEATURES:
        r = ranges[f]
        values[f] = st.slider(
            f"{NAMES[f]} ({f}) [{UNITS[f]}]",
            min_value=float(round(r["min"], 2)), max_value=float(round(r["max"], 2)),
            value=float(round(r["mean"], 2)), step=0.01,
        )

pred_opt = predict(values)
with out_col:
    with st.container(border=True):
        st.markdown("#### Predicted net power output")
        st.metric("Optimized model (Random Forest)", f"{pred_opt:.2f} MW",
                  delta=f"{pred_opt - mean_pe:+.2f} MW vs average plant output ({mean_pe:.1f} MW)")
        st.write(f"Typical model error: ±{opt_rmse:.2f} MW, so the expected range is about "
                 f"**{pred_opt - opt_rmse:.1f} to {pred_opt + opt_rmse:.1f} MW**.")
        st.progress(float(np.clip((pred_opt - results['actual'].min()) /
                                  (results['actual'].max() - results['actual'].min()), 0, 1)),
                    text="Position within the observed output range")

st.divider()

# ============================================================================= 3. ANALYSIS
st.header("3️⃣ The Analysis", anchor="analysis")

# ---- 3.1 performance table
st.subheader("3.1 Baseline vs optimized model (held-out test set)")
show = metrics.copy()
st.dataframe(show.style.format("{:.4f}"), use_container_width=True)

imp_rmse = 100 * (base_rmse - opt_rmse) / base_rmse
if opt_rmse < base_rmse:
    verdict = (f"The optimized Random Forest reduces the test RMSE by **{imp_rmse:.1f} %** compared with the linear "
               f"baseline ({base_rmse:.2f} → {opt_rmse:.2f} MW). This shows that the relationship between operating "
               f"conditions and power contains **non-linear and interaction effects** that a straight-line model "
               f"cannot capture.")
else:
    verdict = (f"On this data the optimized Random Forest ({opt_rmse:.2f} MW) does not beat the linear baseline "
               f"({base_rmse:.2f} MW), which means the relationship is close to linear over the operating range.")
tr, te = metrics.loc[OPT_NAME, "Train RMSE (MW)"], opt_rmse
st.write(
    f"**What the numbers mean physically.** R² = {opt_r2:.3f} means the model explains {100*opt_r2:.1f} % of the "
    f"variation in plant output. The RMSE of {opt_rmse:.2f} MW is about {100*opt_rmse/mean_pe:.2f} % of the average "
    f"output ({mean_pe:.1f} MW): the typical prediction error is small compared with the plant's capacity.\n\n"
    f"{verdict}\n\n"
    f"**Over-fitting check:** training RMSE = {tr:.2f} MW vs test RMSE = {te:.2f} MW"
    + (" (a small gap, so the model generalizes well)." if te - tr < 0.25 * te else
       " (a noticeable gap: the model fits the training data better than new data).")
)

with st.expander("Best hyperparameters found by tuning"):
    st.json(info["best_params"])

# ---- 3.2 parity + residuals
st.subheader("3.2 Parity and residual plots")
fig = Figure(figsize=(12, 4.8))
axes = fig.subplots(1, 2)
lims = [results["actual"].min() - 2, results["actual"].max() + 2]
for ax, col, title in zip(axes, ["pred_lr", "pred_rf_tuned"], ["Baseline: Linear Regression", "Optimized: Random Forest"]):
    ax.scatter(results["actual"], results[col], s=6, alpha=0.35)
    ax.plot(lims, lims, "r--", lw=1.2)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual PE (MW)"); ax.set_ylabel("Predicted PE (MW)"); ax.set_title(title)
fig.tight_layout()
st.pyplot(fig)
st.write("**How to read it:** each dot is one hour from the test set. Points on the red dashed line are perfect "
         "predictions; the tighter the cloud around it, the better the model. Systematic curvature away from the "
         "line would mean the model is missing some of the plant physics.")

resid = results["actual"] - results["pred_rf_tuned"]
fig = Figure(figsize=(12, 4.2))
a1, a2 = fig.subplots(1, 2)
a1.scatter(results["pred_rf_tuned"], resid, s=6, alpha=0.35)
a1.axhline(0, color="r", ls="--")
a1.set_xlabel("Predicted PE (MW)"); a1.set_ylabel("Residual (MW)"); a1.set_title("Residuals vs predicted")
a2.hist(resid, bins=40, edgecolor="black", alpha=0.75)
a2.set_xlabel("Residual (MW)"); a2.set_ylabel("Count"); a2.set_title("Residual distribution")
fig.tight_layout()
st.pyplot(fig)
st.write(f"Residual mean = **{resid.mean():.3f} MW**, standard deviation = **{resid.std():.2f} MW**. A mean near "
         f"zero means there is no systematic over- or under-prediction. A flat, patternless band means the errors "
         f"are random measurement-level noise, not a missing physical effect. Wider scatter at the extremes of the "
         f"output range would indicate less reliable predictions at unusual hot or cold conditions, where there is "
         f"less data.")

# ---- 3.3 feature importance
st.subheader("3.3 Which operating conditions matter most?")
perm = pd.Series(info["perm_importance"]).reindex(FEATURES).sort_values()
fig = Figure(figsize=(7, 3.4))
ax = fig.subplots()
ax.barh([f"{k} ({NAMES[k]})" for k in perm.index], perm.values, color="slateblue", alpha=0.85)
ax.set_xlabel("Drop in R² when the variable is shuffled (permutation importance)")
fig.tight_layout()
st.pyplot(fig)
rank = perm.sort_values(ascending=False)
corr = info["correlation_with_PE"]
st.write(
    f"Ranking (most to least influential): **{' > '.join(rank.index)}**. "
    f"Correlation of each variable with PE: "
    + ", ".join(f"{k} = {corr[k]:+.2f}" for k in FEATURES) + ".\n\n"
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

# ---- 3.4 sensitivity
st.subheader("3.4 Sensitivity analysis: how does power change with each variable?")
st.caption("One variable is varied across its full range while the other three stay at the values set in the "
           "sliders above. Change the sliders to see how the curves move.")
fig = Figure(figsize=(16, 3.8))
axs = fig.subplots(1, 4)
deltas = {}
for ax, f in zip(axs, FEATURES):
    grid = np.linspace(ranges[f]["min"], ranges[f]["max"], 60)
    frame = pd.DataFrame({k: [values[k]] * len(grid) for k in FEATURES})
    frame[f] = grid
    ys = model.predict(frame[FEATURES])
    deltas[f] = float(ys[-1] - ys[0])
    ax.plot(grid, ys, lw=2)
    ax.scatter([values[f]], [pred_opt], color="red", zorder=5, label="current input")
    ax.set_xlabel(f"{f} ({UNITS[f]})"); ax.set_ylabel("Predicted PE (MW)"); ax.set_title(f"PE vs {f}")
    ax.legend(fontsize=8)
fig.tight_layout()
st.pyplot(fig)

lines = []
for f in FEATURES:
    d = deltas[f]
    direction = "increases" if d > 0 else "decreases"
    msg = (f"- **{f}**: moving from {ranges[f]['min']:.1f} to {ranges[f]['max']:.1f} {UNITS[f]} "
           f"{direction} predicted power by **{abs(d):.1f} MW** (at the current slider settings).")
    if f in EXPECTED_SIGN:
        ok = np.sign(d) == EXPECTED_SIGN[f]
        msg += " ✅ Matches the thermodynamic expectation." if ok else \
               " ⚠️ Differs from the thermodynamic expectation at these settings; interpret with care."
    lines.append(msg)
st.markdown("\n".join(lines))
st.write(
    "**Physical sanity check:** a trustworthy data-driven model should reproduce known thermodynamic trends. "
    "Power should fall as ambient temperature rises (lower air density, lower compressor mass flow) and as the "
    "exhaust vacuum value rises (higher steam turbine back-pressure), and should rise slightly with ambient "
    "pressure (denser air). Humidity has only a minor effect."
)

# ---- 3.5 conclusion
st.subheader("3.5 Conclusions and limitations")
st.write(
    f"- The tuned Random Forest predicts net power with R² = {opt_r2:.3f} and RMSE = {opt_rmse:.2f} MW on unseen data.\n"
    "- Ambient temperature and exhaust vacuum are the main operating levers; they act through air density in the "
    "gas turbine and back-pressure in the steam turbine.\n"
    "- **Limitations:** the model is valid only inside the range of the training data (full-load operation, "
    "2006-2011). It cannot extrapolate, it does not model fuel changes or part-load operation, and it describes "
    "correlations in plant data rather than replacing a thermodynamic cycle simulation."
)
st.caption("Model: scikit-learn Random Forest pipeline | Data: UCI Combined Cycle Power Plant dataset")
