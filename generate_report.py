"""Train energy digital twin, evaluate ESG savings, and export diagnostic charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score

from src.conveying_physics import ConveyingLineConfig, simulate_plant_timeline
from src.energy_models import GreenEnergyOptimizer

ASSETS_DIR = Path(__file__).parent / "assets"


def _plot_power_and_waste(df, eval_df, out_path: Path) -> None:
    """Plot actual vs. AI-expected baseline power and excess kW waste over 360 hours."""
    hours = df["hour"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 6.6), sharex=True, dpi=160)

    ax1.plot(hours, df["power_kw"], color="#dc2626", linewidth=1.4, label="Measured Blower Power (kW)")
    ax1.plot(hours, eval_df["expected_power_kw"], color="#16a34a", linestyle="--", linewidth=1.8, label="AI Healthy Digital Twin Baseline (kW)")
    ax1.fill_between(
        hours,
        eval_df["expected_power_kw"],
        df["power_kw"],
        where=df["power_kw"] > eval_df["expected_power_kw"],
        color="#fca5a5",
        alpha=0.45,
        label="Recoverable Energy Waste Zone",
    )
    ax1.axvline(140, color="#ea580c", linestyle=":", linewidth=1.4, label="Seal Leakage Onset (h=140)")
    ax1.axvline(250, color="#7c3aed", linestyle="-.", linewidth=1.4, label="Filter Fouling Onset (h=250)")
    ax1.set_ylabel("Electrical Power (kW)")
    ax1.set_title("Pneumatic Conveying Energy Digital Twin: Measured vs. Healthy Expected Power", fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.4)
    ax1.grid(alpha=0.25)

    ax2.plot(hours, eval_df["excess_waste_kw"], color="#b91c1c", linewidth=1.5, label="Excess Power Draw ΔP (kW)")
    ax2.axhline(0.0, color="#0f172a", linewidth=0.9)
    ax2.axvline(140, color="#ea580c", linestyle=":", linewidth=1.4)
    ax2.axvline(250, color="#7c3aed", linestyle="-.", linewidth=1.4)
    ax2.fill_between(hours, 0.0, eval_df["excess_waste_kw"], color="#fed7aa", alpha=0.6)
    ax2.set_xlabel("Operating Time (Hours)")
    ax2.set_ylabel("Excess Power Waste (kW)")
    ax2.set_title("Real-Time Energy Loss Attribution (Leakage vs. Filter Blockage)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_sec_and_esg(df, savings: dict[str, float], out_path: Path) -> None:
    """Plot Specific Energy Consumption (kWh/t) by regime and annual EUR/CO2 savings."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=160)

    regimes = ["Healthy Baseline", "Seal Air Leakage", "Filter Fouling"]
    sec_means = [float(df.loc[df["regime"] == r, "sec_kwh_per_ton"].mean()) for r in regimes]
    colors = ["#16a34a", "#ea580c", "#7c3aed"]
    bars1 = ax1.bar(regimes, sec_means, color=colors, width=0.52, edgecolor="#0f172a")
    ax1.set_title("Specific Energy Consumption (kWh / ton Material)", fontweight="bold")
    ax1.set_ylabel("kWh / ton")
    ax1.set_ylim(0, max(sec_means) * 1.24)
    ax1.grid(axis="y", alpha=0.25)
    for b, v in zip(bars1, sec_means):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f} kWh/t", ha="center", fontweight="bold", fontsize=9)

    esg_labels = [
        f"Energy Saved\n({savings['annual_energy_saved_mwh']:.1f} MWh/yr)",
        f"Cost Saved\n(€{savings['annual_cost_saved_eur']:,.0f}/yr)",
        f"CO₂ Reduction\n({savings['annual_co2_saved_tons']:.1f} t/yr)",
    ]
    # Normalize bar heights for side-by-side multi-unit executive KPI visual
    vals_display = [
        savings["annual_energy_saved_mwh"],
        savings["annual_cost_saved_eur"] / 1000.0,
        savings["annual_co2_saved_tons"],
    ]
    raw_texts = [
        f"{savings['annual_energy_saved_mwh']:.1f} MWh",
        f"€{savings['annual_cost_saved_eur']:,.0f}",
        f"{savings['annual_co2_saved_tons']:.1f} t CO₂",
    ]
    bars2 = ax2.bar(
        ["Annual Energy\nSavings", "Annual Cost\nSavings (k€)", "Annual CO₂\nAvoided"],
        vals_display,
        color=["#0284c7", "#16a34a", "#15803d"],
        width=0.5,
        edgecolor="#0f172a",
    )
    ax2.set_title("Annualized ESG & Financial Impact (6,000 h/yr Operation)", fontweight="bold")
    ax2.set_ylabel("MWh / kEUR / Tons CO₂")
    ax2.set_ylim(0, max(vals_display) * 1.25)
    ax2.grid(axis="y", alpha=0.25)
    for b, txt, v in zip(bars2, raw_texts, vals_display):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + max(vals_display) * 0.03, txt, ha="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    config = ConveyingLineConfig()
    df = simulate_plant_timeline(config, total_hours=360, seed=42)

    train_end = 100
    optimizer = GreenEnergyOptimizer(config, random_state=42).fit_healthy_baseline(df.iloc[:train_end])
    eval_df = optimizer.evaluate(df)

    test_df = df.iloc[train_end:]
    test_eval = eval_df.iloc[train_end:]
    precision = float(precision_score(test_df["is_anomaly"], test_eval["ai_alarm"]))
    recall = float(recall_score(test_df["is_anomaly"], test_eval["ai_alarm"]))
    unseen_healthy_fpr = float(test_eval.loc[test_df["is_anomaly"] == 0, "ai_alarm"].mean())

    avg_waste_during_fault = float(eval_df.loc[df["is_anomaly"] == 1, "excess_waste_kw"].mean())
    savings = optimizer.annualized_savings_impact(avg_waste_during_fault)

    _plot_power_and_waste(df, eval_df, ASSETS_DIR / "01_energy_residual_and_leakage.png")
    _plot_sec_and_esg(df, savings, ASSETS_DIR / "02_sec_and_co2_savings.png")

    metrics = {
        "total_hours": int(len(df)),
        "healthy_baseline_train_hours": train_end,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "unseen_healthy_false_positive_rate": round(unseen_healthy_fpr, 4),
        "healthy_sec_kwh_per_ton": round(float(df.loc[df["regime"] == "Healthy Baseline", "sec_kwh_per_ton"].mean()), 2),
        "faulty_sec_kwh_per_ton": round(float(df.loc[df["is_anomaly"] == 1, "sec_kwh_per_ton"].mean()), 2),
        **savings,
    }
    (ASSETS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
