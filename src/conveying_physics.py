"""Pneumatic conveying thermodynamics, blower power, and ESG telemetry simulator."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ConveyingLineConfig:
    """Design and ESG parameters of an industrial pneumatic conveying line."""

    nominal_airflow_m3h: float = 1800.0
    nominal_dp_mbar: float = 450.0
    blower_efficiency: float = 0.72
    motor_drive_efficiency: float = 0.93
    electricity_price_eur_per_kwh: float = 0.22
    grid_emission_kg_co2_per_kwh: float = 0.38
    operating_hours_per_year: int = 6000

    def expected_power_kw(self, airflow_m3h: float, dp_mbar: float, mass_flow_tph: float) -> float:
        """Compute physical blower electrical power (kW) from airflow, delta-P, and solids load."""
        q_m3s = airflow_m3h / 3600.0
        dp_pa = dp_mbar * 100.0
        aero_kw = (q_m3s * dp_pa) / 1000.0
        solids_drag_kw = 0.42 * mass_flow_tph
        eta_total = self.blower_efficiency * self.motor_drive_efficiency
        return (aero_kw / eta_total) + solids_drag_kw + 2.8


def simulate_conveying_point(
    config: ConveyingLineConfig,
    mass_flow_tph: float = 12.0,
    leakage_pct: float = 0.0,
    filter_fouling_pct: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, float | int]:
    """Simulate a single operating telemetry snapshot with optional leakage or filter blockage."""
    if rng is None:
        rng = np.random.default_rng(42)

    leak = float(np.clip(leakage_pct, 0.0, 50.0)) / 100.0
    foul = float(np.clip(filter_fouling_pct, 0.0, 60.0)) / 100.0

    # Leakage lowers line backpressure while forcing VFD blower to push extra wasted air
    # Filter fouling raises differential pressure while choking net conveying airflow
    dp_mbar = config.nominal_dp_mbar * (0.72 + 0.024 * mass_flow_tph) * (1.0 - 0.35 * leak) * (1.0 + 0.62 * foul)
    dp_mbar += float(rng.normal(0.0, 6.0))

    airflow_m3h = config.nominal_airflow_m3h * (1.0 + 0.48 * leak - 0.32 * foul)
    airflow_m3h += float(rng.normal(0.0, 18.0))

    baseline_dp = config.nominal_dp_mbar * (0.72 + 0.024 * mass_flow_tph)
    baseline_kw = config.expected_power_kw(config.nominal_airflow_m3h, baseline_dp, mass_flow_tph)

    actual_kw = config.expected_power_kw(airflow_m3h, dp_mbar, mass_flow_tph)
    # Inefficient turbulent losses from seal blow-by & fouled filter resistance
    actual_kw += 16.5 * (leak ** 1.15) + 14.0 * (foul ** 1.2) + float(rng.normal(0.0, 0.45))

    motor_temp_c = 54.0 + 0.45 * actual_kw + float(rng.normal(0.0, 0.6))
    sec_kwh_per_ton = actual_kw / max(mass_flow_tph, 0.5)
    is_anomaly = 1 if (leak > 0.05 or foul > 0.05) else 0

    return {
        "mass_flow_tph": float(mass_flow_tph),
        "airflow_m3h": float(airflow_m3h),
        "dp_mbar": float(dp_mbar),
        "motor_temp_c": float(motor_temp_c),
        "power_kw": float(actual_kw),
        "baseline_kw": float(baseline_kw),
        "sec_kwh_per_ton": float(sec_kwh_per_ton),
        "leakage_pct": float(leak * 100.0),
        "fouling_pct": float(foul * 100.0),
        "is_anomaly": is_anomaly,
    }


def simulate_plant_timeline(
    config: ConveyingLineConfig,
    total_hours: int = 360,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate a 360-hour conveying campaign: Healthy -> Seal Leakage -> Filter Clogging."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []

    for hour in range(total_hours):
        mass_flow = float(12.0 + 2.2 * np.sin(2.0 * np.pi * hour / 48.0) + rng.normal(0.0, 0.35))
        if hour < 140:
            leak_pct, foul_pct, regime = 0.0, 0.0, "Healthy Baseline"
        elif hour < 250:
            prog = (hour - 140) / 110.0
            leak_pct = 8.0 + 22.0 * prog
            foul_pct = 0.0
            regime = "Seal Air Leakage"
        else:
            prog = (hour - 250) / 110.0
            leak_pct = 4.0
            foul_pct = 10.0 + 28.0 * prog
            regime = "Filter Fouling"

        pt = simulate_conveying_point(
            config=config,
            mass_flow_tph=mass_flow,
            leakage_pct=leak_pct,
            filter_fouling_pct=foul_pct,
            rng=rng,
        )
        pt["hour"] = hour
        pt["regime"] = regime
        rows.append(pt)

    return pd.DataFrame(rows)
