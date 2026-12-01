"""Interactive Streamlit Green Conveying Energy & Carbon Savings Calculator."""

import numpy as np
import pandas as pd
import streamlit as st

from src.conveying_physics import ConveyingLineConfig, simulate_conveying_point, simulate_plant_timeline
from src.energy_models import GreenEnergyOptimizer

st.set_page_config(page_title="Green Conveying Energy & CO2 AI", page_icon="🌿", layout="wide")
st.title("🌿 Pneumatic Conveying Energy & CO₂ Optimization Monitor")
st.caption("Dipl.-Ing. (TU) Özgür Kılıç | Digital Twin Power Baseline + ESG / EU Green Deal Savings Calculator")


@st.cache_resource
def load_optimizer():
    cfg = ConveyingLineConfig()
    df = simulate_plant_timeline(cfg, total_hours=120, seed=42)
    opt = GreenEnergyOptimizer(cfg, random_state=42).fit_healthy_baseline(df)
    return cfg, opt


config, optimizer = load_optimizer()

with st.sidebar:
    st.header("Plant & Fault Controls")
    mass_flow = st.slider("Bulk Material Mass Flow (t/h)", 6.0, 18.0, 12.0, 0.5)
    leak_pct = st.slider("Seal / Pipe Air Leakage (%)", 0.0, 35.0, 18.0, 1.0)
    foul_pct = st.slider("Filter Fouling / Blockage (%)", 0.0, 40.0, 0.0, 1.0)
    st.divider()
    eur_kwh = st.number_input("Electricity Price (EUR/kWh)", 0.10, 0.50, 0.22, 0.01)
    co2_kwh = st.number_input("Grid Carbon Factor (kg CO₂/kWh)", 0.10, 0.80, 0.38, 0.01)

custom_cfg = ConveyingLineConfig(
    electricity_price_eur_per_kwh=float(eur_kwh),
    grid_emission_kg_co2_per_kwh=float(co2_kwh),
)
optimizer.config = custom_cfg

pt = simulate_conveying_point(custom_cfg, mass_flow, leak_pct, foul_pct, rng=np.random.default_rng(10))
res = optimizer.evaluate(pd.DataFrame([pt])).iloc[0]
esg = optimizer.annualized_savings_impact(float(res["excess_waste_kw"]))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Measured vs. Expected Power", f"{pt['power_kw']:.1f} kW", delta=f"+{res['excess_waste_kw']:.1f} kW waste", delta_color="inverse")
c2.metric("AI Fault Diagnosis", res["diagnosis"])
c3.metric("Annual Cost Savings", f"€{esg['annual_cost_saved_eur']:,.0f} / yr")
c4.metric("Annual CO₂ Reduction", f"{esg['annual_co2_saved_tons']:.1f} t CO₂ / yr")

st.bar_chart(
    pd.DataFrame(
        {
            "Power (kW)": [float(res["expected_power_kw"]), float(pt["power_kw"])],
        },
        index=["Healthy Digital Twin Baseline", "Current Operating Point"],
    )
)
