"""Unit tests for pneumatic conveying physics, baseline digital twin, and ESG impact."""

from src.conveying_physics import ConveyingLineConfig, simulate_conveying_point, simulate_plant_timeline
from src.energy_models import GreenEnergyOptimizer


def test_leakage_and_fouling_increase_specific_energy() -> None:
    cfg = ConveyingLineConfig()
    healthy = simulate_conveying_point(cfg, mass_flow_tph=12.0, leakage_pct=0.0, filter_fouling_pct=0.0)
    leaky = simulate_conveying_point(cfg, mass_flow_tph=12.0, leakage_pct=25.0, filter_fouling_pct=0.0)
    clogged = simulate_conveying_point(cfg, mass_flow_tph=12.0, leakage_pct=0.0, filter_fouling_pct=30.0)

    assert leaky["airflow_m3h"] > healthy["airflow_m3h"]
    assert leaky["sec_kwh_per_ton"] > healthy["sec_kwh_per_ton"]
    assert clogged["dp_mbar"] > healthy["dp_mbar"]
    assert clogged["sec_kwh_per_ton"] > healthy["sec_kwh_per_ton"]


def test_optimizer_detects_faults_and_quantifies_co2_savings() -> None:
    cfg = ConveyingLineConfig()
    df = simulate_plant_timeline(cfg, total_hours=300, seed=7)
    opt = GreenEnergyOptimizer(cfg, random_state=7).fit_healthy_baseline(df.iloc[:100])
    res = opt.evaluate(df)

    unseen_healthy = res.iloc[100:140]
    fault_zone = res.iloc[160:]

    assert unseen_healthy["ai_alarm"].mean() <= 0.10
    assert fault_zone["ai_alarm"].mean() >= 0.90

    impact = opt.annualized_savings_impact(float(fault_zone["excess_waste_kw"].mean()))
    assert impact["annual_energy_saved_mwh"] > 10.0
    assert impact["annual_cost_saved_eur"] > 2000.0
    assert impact["annual_co2_saved_tons"] > 3.0
