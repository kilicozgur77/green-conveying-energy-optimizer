"""AI baseline power digital twin, anomaly detector, and ESG ROI calculator."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler

from src.conveying_physics import ConveyingLineConfig

DIGITAL_TWIN_FEATURES = ["mass_flow_tph"]
ANOMALY_FEATURES = ["mass_flow_tph", "airflow_m3h", "dp_mbar", "power_kw", "sec_kwh_per_ton"]


class GreenEnergyOptimizer:
    """Learns healthy blower power baseline and diagnoses excess kW & CO2 waste."""

    def __init__(self, config: ConveyingLineConfig, random_state: int = 42) -> None:
        self.config = config
        self.random_state = random_state
        self.power_twin = GradientBoostingRegressor(
            n_estimators=45, max_depth=2, learning_rate=0.06, random_state=random_state
        )
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(n_estimators=150, contamination=0.01, random_state=random_state)
        self.residual_threshold_kw_: float = 0.0

    def fit_healthy_baseline(self, healthy_df: pd.DataFrame) -> "GreenEnergyOptimizer":
        """Train power digital twin and Isolation Forest exclusively on healthy hours."""
        self.power_twin.fit(healthy_df[DIGITAL_TWIN_FEATURES], healthy_df["power_kw"])
        pred_kw = self.power_twin.predict(healthy_df[DIGITAL_TWIN_FEATURES])
        residuals = healthy_df["power_kw"].to_numpy() - pred_kw
        self.residual_threshold_kw_ = float(np.mean(residuals) + 3.2 * (np.std(residuals) + 1e-6))

        x_scaled = self.scaler.fit_transform(healthy_df[ANOMALY_FEATURES])
        self.iforest.fit(x_scaled)
        return self

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict expected power, compute excess kW waste, and diagnose fault mode."""
        expected_kw = self.power_twin.predict(df[DIGITAL_TWIN_FEATURES])
        excess_kw = np.maximum(0.0, df["power_kw"].to_numpy() - expected_kw)

        x_scaled = self.scaler.transform(df[ANOMALY_FEATURES])
        if_flag = self.iforest.predict(x_scaled) == -1
        res_flag = (df["power_kw"].to_numpy() - expected_kw) > self.residual_threshold_kw_
        alarm = (if_flag | res_flag).astype(int)

        diagnoses = []
        for idx, flag in enumerate(alarm):
            if flag == 0:
                diagnoses.append("Optimal Operation")
            elif df["airflow_m3h"].iloc[idx] > self.config.nominal_airflow_m3h * 1.04:
                diagnoses.append("Seal / Pipe Leakage")
            else:
                diagnoses.append("Filter / Line Blockage")

        return pd.DataFrame(
            {
                "expected_power_kw": expected_kw,
                "excess_waste_kw": excess_kw,
                "ai_alarm": alarm,
                "diagnosis": diagnoses,
            }
        )

    def annualized_savings_impact(self, avg_waste_kw: float) -> dict[str, float]:
        """Convert recoverable excess kW into annual MWh, EUR, and metric tons of CO2."""
        kwh_yr = max(0.0, avg_waste_kw) * self.config.operating_hours_per_year
        mwh_yr = kwh_yr / 1000.0
        eur_yr = kwh_yr * self.config.electricity_price_eur_per_kwh
        co2_tons_yr = (kwh_yr * self.config.grid_emission_kg_co2_per_kwh) / 1000.0
        return {
            "avg_recoverable_kw": round(float(avg_waste_kw), 2),
            "annual_energy_saved_mwh": round(float(mwh_yr), 2),
            "annual_cost_saved_eur": round(float(eur_yr), 0),
            "annual_co2_saved_tons": round(float(co2_tons_yr), 2),
        }
