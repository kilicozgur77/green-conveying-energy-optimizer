# Green Pneumatic Conveying Energy & CO₂ Optimizer

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Digital%20Twin-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![ESG & Green Deal](https://img.shields.io/badge/ESG-EU%20Green%20Deal%20%26%20SDGs-15803d?style=flat-square)](#visual-diagnostics--verified-results)
[![Streamlit](https://img.shields.io/badge/Streamlit-ROI%20Calculator-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-2%2F2%20Passing-16a34a?style=flat-square&logo=pytest&logoColor=white)](#quickstart--verification)

> **Author:** [Dipl.-Ing. (TU) Özgür Kılıç](https://github.com/kilicozgur77) — Senior Mechanical Engineer | Head of Design & Project Management  
> **Credentials & Domain Applied:** 7+ Years Head of Design in Pneumatic Conveying (PFE Eschweiler) · KI-Campus & Stifterverband (*KI und Ziele für nachhaltige Entwicklung — SDGs & Klimaschutz*) · TU Dresden (*Industrial AI & MLOps*)

---

## Engineering Motivation & ESG Business Value

Pneumatic bulk-material conveying blowers and industrial drive trains operate **6,000+ hours/year**. Undetected **rotary seal air leakages** and **progressive filter fouling** force variable-frequency drives (VFDs) to draw excess electrical power while transporting less material per kWh—silently inflating both operating costs and Scope 2 carbon emissions.

This project pairs **aerodynamic conveying physics** with a **Machine Learning Power Digital Twin** to:
1. Calibrate expected blower kW solely from healthy operating cycles (`GradientBoostingRegressor` + `IsolationForest`),
2. Distinguish **Seal / Pipe Leakage** (high airflow, reduced $\Delta p$) from **Filter / Line Blockage** (high $\Delta p$, choked airflow) in real time,
3. Translate recoverable excess kW directly into **Annual Energy (MWh)**, **Cost Savings (€)**, and **Avoided $CO_2$ Emissions (metric tons/yr)** for CSRD / EU Green Deal reporting.

---

## System Architecture

```mermaid
flowchart LR
    A["Conveying Telemetry<br/>(Mass Flow t/h, Airflow m3/h, Δp, kW)"] --> B["Healthy Digital Twin<br/>(GradientBoosting Baseline Power)"]
    A --> C["Multivariate Anomaly Detector<br/>(Isolation Forest)"]
    B --> D["Excess Power ΔP (kW)<br/>& Specific Energy (kWh/t)"]
    C --> E["Root-Cause Classifier<br/>(Leakage vs. Filter Fouling)"]
    D --> F["Annualized ESG ROI<br/>(MWh, EUR & Tons CO2 Saved)"]
    E --> F
```

| Module | Responsibility |
| :--- | :--- |
| [`src/conveying_physics.py`](src/conveying_physics.py) | Thermodynamic blower power equation, Specific Energy Consumption (`kWh/ton`), and 360-hour plant campaign simulator (Healthy $\rightarrow$ Leakage $\rightarrow$ Filter Fouling) |
| [`src/energy_models.py`](src/energy_models.py) | `GreenEnergyOptimizer`: healthy baseline regression twin, residual + `IsolationForest` anomaly fusion, root-cause diagnostics, and annualized EUR/$CO_2$ savings calculator |
| [`generate_report.py`](generate_report.py) | Reproducible evaluation on unseen operating segments, `assets/metrics.json` export, and executive ESG plots |
| [`app.py`](app.py) | Interactive Streamlit ESG ROI calculator for live throughput, leakage, fouling, electricity tariff, and grid carbon factor tuning |
| [`tests/test_optimizer.py`](tests/test_optimizer.py) | Automated tests verifying conveying physics (`SEC`, $\Delta p$, airflow signatures), low false positives, and positive annual €/$CO_2$ recovery |

---

## Visual Diagnostics & Verified Results

### 1. Power Digital Twin & Excess Energy Waste Attribution
Trained strictly on healthy hours `0–99`, the AI baseline tracks variable bulk-material mass flow cleanly (`2.5%` unseen healthy false-positive rate) and isolates excess kW waste immediately upon seal leakage (`h = 140`) and filter fouling (`h = 250`):

![Energy Residual and Leakage](assets/01_energy_residual_and_leakage.png)

### 2. Specific Energy Consumption & Annualized ESG Impact
Recovering an average of **`4.03 kW`** across a single 6,000 h/yr conveying line yields **`24.15 MWh/yr`**, **`€5,314/yr`**, and **`9.18 tons CO₂/yr`** in direct savings (`0.22 EUR/kWh`, German grid factor `0.38 kg CO₂/kWh`):

![SEC and CO2 Savings](assets/02_sec_and_co2_savings.png)

### Quantitative Evaluation (`assets/metrics.json`, Unseen Test Segment `h = 100–359`)

| Metric | Observed Result |
| :--- | :---: |
| **Anomaly Detection Precision** | **99.47%** |
| **Anomaly Detection Recall** | **85.45%** |
| **Unseen Healthy False Positive Rate (`h = 100–139`)** | **2.50%** |
| **Healthy Specific Energy Consumption (`SEC`)** | `3.52 kWh / ton` |
| **Faulty Specific Energy Consumption (`SEC`)** | `3.83 kWh / ton` |
| **Annualized Energy / Cost / CO₂ Savings (1 Line)** | **`24.15 MWh` · `€5,314` · `9.18 t CO₂`** |

---

## Quickstart & Verification

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run automated unit tests (2/2 tests)
pytest -v

# 3. Reproduce metrics and ESG charts
python generate_report.py

# 4. Launch interactive Streamlit ESG ROI Calculator
streamlit run app.py
```
