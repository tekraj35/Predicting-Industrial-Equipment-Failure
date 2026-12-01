import io

import matplotlib

matplotlib.use("Agg")  # no GUI backend: Streamlit draws charts off the main thread (TkAgg fails there on Windows)
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from pdm.core import RANGES, FailureModel, from_csv, rule_check

st.set_page_config(page_title="Equipment failure risk", page_icon=":material/precision_manufacturing:", layout="wide")


@st.cache_resource
def load_model():
    return FailureModel()


model = load_model()

RISK_TEXT = {
    "high": ("error", ":material/report:", "Failure likely. Confirm with an inspection before the next run."),
    "medium": ("warning", ":material/warning:", "Raised risk. Keep the machine under observation."),
    "low": ("success", ":material/check_circle:", "No failure expected for this reading."),
}


def shap_chart(factors):
    """Horizontal bar chart of the SHAP factors (red raises risk, blue lowers it)."""
    f = pd.DataFrame(factors).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.5 * len(f) + 0.8))
    colours = ["#C0392B" if v > 0 else "#2E86C1" for v in f["shap"]]
    ax.barh([f"{l} = {v:,g}" for l, v in zip(f["label"], f["value"])], f["shap"], color=colours)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("SHAP value (change in failure probability)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


st.title(":material/precision_manufacturing: Equipment failure risk")
st.caption(f"{model.name} model trained on AI4I 2020, decision threshold {model.threshold:.2f}. "
           "Each prediction comes with the SHAP factors that pushed the risk up or down.")

tab_single, tab_batch = st.tabs([
    ":material/tune: Single machine",
    ":material/table_view: Batch file",
])

# ---------- one reading entered by hand ----------
with tab_single:
    with st.form("reading"):
        c1, c2, c3 = st.columns(3)
        m_type = c1.selectbox("Product type", ["L", "M", "H"], help="L = low, M = medium, H = high quality variant")
        air = c2.number_input("Air temperature [K]", *RANGES["air_temp"], value=298.1, step=0.1)
        proc = c3.number_input("Process temperature [K]", *RANGES["process_temp"], value=308.6, step=0.1)
        rpm = c1.number_input("Rotational speed [rpm]", *RANGES["rpm"], value=1551.0, step=10.0)
        torque = c2.number_input("Torque [Nm]", *RANGES["torque"], value=42.8, step=0.5)
        wear = c3.number_input("Tool wear [min]", *RANGES["tool_wear"], value=0.0, step=1.0)
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/play_arrow:")

    reading = dict(type=m_type, air_temp=air, process_temp=proc, rpm=rpm, torque=torque, tool_wear=wear)
    if submitted or "last" in st.session_state:
        if submitted:
            st.session_state["last"] = reading
        reading = st.session_state["last"]
        row = model.predict(reading).iloc[0]
        factors = model.explain(reading, top=5)

        k1, k2, k3 = st.columns(3)
        k1.metric("Failure probability", f"{row['probability']:.1%}", border=True)
        k2.metric("Risk level", row["risk"].capitalize(), border=True)
        k3.metric("Alarm", "Yes" if row["failure"] else "No", border=True)
        kind, icon, text = RISK_TEXT[row["risk"]]
        getattr(st, kind)(text, icon=icon)

        left, right = st.columns(2)
        with left:
            st.subheader("Why the model gave this risk")
            fig = shap_chart(factors)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("SHAP shows what the model relies on, not a proven physical cause. On held-out data the top "
                       "factors matched the documented drivers for 99.5% of failures. The output is decision support "
                       "for the maintenance team, not an instruction.")
        with right:
            st.subheader("Documented failure rules")
            rules = rule_check(reading)
            if rules:
                st.table(pd.DataFrame(rules, columns=["Mode", "Mechanism", "Condition met"]).set_index("Mode"))
            else:
                st.info("The reading does not meet any of the documented failure rules.", icon=":material/rule:")
            st.caption("Rules from the AI4I 2020 documentation. Random failures (RNF) cannot be predicted.")

# ---------- csv upload ----------
with tab_batch:
    st.write("Upload a CSV file with the AI4I column names or the short names "
             "(type, air_temp, process_temp, rpm, torque, tool_wear).")
    up = st.file_uploader("Machine readings", type="csv")
    if up is not None:
        try:
            raw = from_csv(pd.read_csv(up))
            res = model.predict(raw)
        except ValueError as err:
            st.error(f"The file could not be scored: {err}", icon=":material/error:")
        else:
            if "Product ID" in raw.columns:
                res.insert(0, "Product ID", raw["Product ID"].values)
            b1, b2, b3 = st.columns(3)
            b1.metric("Readings", len(res), border=True)
            b2.metric("Alarms", int(res["failure"].sum()), border=True)
            b3.metric("Medium risk", int((res["risk"] == "medium").sum()), border=True)
            st.dataframe(
                res.sort_values("probability", ascending=False),
                hide_index=True,
                column_config={"probability": st.column_config.ProgressColumn("Probability", min_value=0, max_value=1, format="percent")},
            )
            buf = io.StringIO()
            res.to_csv(buf, index=False)
            st.download_button("Download results", buf.getvalue(), "predictions.csv", "text/csv", icon=":material/download:")
