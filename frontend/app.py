import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from backend.inference import predict_rul_simple
from backend.config import CRITICAL_RUL, WARNING_RUL

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    layout="wide"
)

st.title("🛠️ Predictive Maintenance Dashboard")
st.write("SVR-based Remaining Useful Life (RUL) Prediction")

# ---------------------------
# Sidebar Inputs
# ---------------------------
st.sidebar.header("Machine Parameters")

engine_age = st.sidebar.number_input(
    "Engine Age (cycles)  [0 – 300]",
    value=50,
    step=1
)

temperature = st.sidebar.number_input(
    "Operating Temperature (°C)  [400 – 800]",
    value=600,
    step=10
)

vibration = st.sidebar.number_input(
    "Vibration Level  [0 – 50]",
    value=10.0,
    step=0.5
)

load = st.sidebar.number_input(
    "Operational Load  [0.0 – 1.0]",
    value=0.3,
    step=0.05
)

if engine_age > 300 or temperature > 800 or vibration > 50 or load > 1.0:
    st.error("Input values exceed safe operating range.")
    st.stop()

# ---------------------------
# Prediction
# ---------------------------

if st.sidebar.button("Predict RUL"):
    rul = predict_rul_simple(
        engine_age,
        temperature,
        vibration,
        load
    )

    st.subheader("🔮 Predicted Remaining Useful Life")
    st.metric(label="RUL (Cycles)", value=f"{rul:.2f}")

    # ---------------------------
    # Maintenance Alerts
    # ---------------------------
    if rul <= CRITICAL_RUL:
        st.error("🚨 CRITICAL: Immediate maintenance required!")
    elif rul <= WARNING_RUL:
        st.warning("⚠️ WARNING: Maintenance required soon.")
    else:
        st.success("✅ Machine is operating normally.")

    # ---------------------------
    # Cycle vs RUL Graph
    # ---------------------------
    st.subheader("📈 Cycle vs RUL Trend")

    # Simulated cycle history for visualization
    cycles = np.arange(engine_age, engine_age + 60)
    degradation_rate = 1 + (temperature - 600) / 400 + vibration / 30 + load
    rul_curve = np.maximum(
        rul - degradation_rate * (cycles - engine_age),
        0
    )
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(cycles, rul_curve, linewidth=2)
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Remaining Useful Life")
    ax.set_title("Predicted RUL Degradation Curve")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

# ---------------------------
# Footer
# ---------------------------
st.markdown("---")
st.caption("Powered by SVR | NASA CMAPSS Dataset")