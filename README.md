# Formula 1 Race Performance & Tyre Degradation Analysis

[![F1 Engineering CI](https://github.com/ramswaruprajput02/f1-race-performance-engineering/actions/workflows/tests.yml/badge.svg)](https://github.com/ramswaruprajput02/f1-race-performance-engineering/actions/workflows/tests.yml)
![Release](https://img.shields.io/badge/release-v1.0.0-E10600)
![Python](https://img.shields.io/badge/python-3.11%2B%20(CI%203.12%2F3.13)-3776AB)
![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green)
![Data Attribution: OpenF1 CC BY--NC--SA 4.0](https://img.shields.io/badge/Data%20Attribution-OpenF1%20CC%20BY--NC--SA%204.0-orange)

An end-to-end Python, SQLite, and Streamlit **motorsport performance engineering platform** analyzing **real historical Formula 1 race sessions** across lap-time pace, fuel-corrected tyre degradation, 4 Hz car telemetry kinematics, pit-stop execution, and deterministic 1-stop vs. 2-stop race strategy.

![Lap-Time Analysis Dashboard Preview](docs/screenshots/02_lap_time_analysis.png)
*Live Streamlit dashboard comparing Max Verstappen (`VER`) and Charles Leclerc (`LEC`) across clean representative laps at the 2024 Bahrain Grand Prix.*

---

## Key Engineering Findings (Verified Case Studies)

### 2024 Bahrain Grand Prix — Race (`VER` vs. `LEC`)
- **Clean Race Pace Advantage:** Across `52 / 57` representative clean laps each, **VER averaged `95.654 s`** vs. **LEC `96.368 s`** (`+0.714 s/lap` VER advantage; fastest lap `92.608 s` L39 `SOFT` vs. `94.090 s` L36 `HARD`).
- **Sector Breakdown (`LEC − VER`):** Technical cornering in **Sector 2 drove `+0.404 s/lap`** of the mean gap (`S2 best delta: +0.734 s`), compared with `S1 +0.199 s/lap` and `S3 +0.111 s/lap`.
- **Fuel-Load Normalization (`0.055 s/lap`):** Removing ~`3.1 s` of fuel burn across 57 laps revealed true underlying degradation—LEC's Stint 2 `HARD` slope shifted from flat raw pace (`+0.0065 s/lap`, $R^2=0.034$) to **`+0.0615 s/lap`** ($R^2=0.762$).
- **Fixed-Effects Compound Degradation (Full Field):** Demeaning within stints (`N - K - 1` df) yields **`+0.1211 s/lap` on SOFT** (`293` clean laps, $R^2=0.5413$) vs. **`+0.0940 s/lap` on HARD** (`730` clean laps, $R^2=0.6473$); `MEDIUM` was unused.
- **4 Hz Telemetry Trade-Off:** Over `52` clean telemetry laps, LEC reached higher peak speed (`325.0` vs. `324.0 km/h`, mean straight `308.77` vs. `301.17 km/h`), whereas VER sustained higher mean lap speed (`201.74` vs. `200.41 km/h`), higher corner apex speed (`113.85` vs. `111.81 km/h`), and lower braking share (`19.63%` vs. `21.32%`).
- **Pit Strategy & Simulation:** Actual net pit losses measured `49.70 s` (`VER`, 2-stop `SOFT → HARD → SOFT`, L17/L37, `5505.22 s`) vs. `48.62 s` (`LEC`, 2-stop `SOFT → HARD → HARD`, L11/L34, `5544.82 s`). Calibrated deterministic simulation reproduces `VER`'s actual time within `5.11 s` (`5500.10 s`) and confirms **optimal 2-stop (`5492.84 s` at L20, L37) beats optimal 1-stop (`5503.24 s` at L29) by `10.40 s`**.

### Cross-Circuit & Edge-Case Sessions Validated Locally
- **2025 Saudi Arabian GP — Race (`Jeddah`):** Lower abrasive fixed-effects degradation (**`+0.0465 s/lap` MEDIUM**, **`+0.0232 s/lap` HARD**) than Sakhir; full-distance 3-tier fallback cleanly simulates Lap-1/Lap-2 retirements (`GAS`, `TSU`) without crash-lap bias.
- **2025 Saudi Arabian GP — Practice 1 (`Jeddah`):** Detects and maps `713` FIA `104` unavailable throttle readings to `SQL NULL` (`0` invalid samples left in DB, raw CSV preserved separately) and attributes Lap-1 pit-out events without Lap-2 shift.

---

## Core Engineering Methods & Equations

- **Fuel-Load Normalization:** $t_{\text{fc}}(L) = t_{\text{raw}}(L) - k_{\text{fuel}} \cdot (N_{\text{total}} - L)$ ($k_{\text{fuel}} = 0.055\text{ s/lap}$).
- **Within-Stint Fixed-Effects OLS:** $x_{\text{within}} = \text{tyre\_life}_{i,s} - \overline{\text{tyre\_life}}_s$, $y_{\text{within}} = t_{\text{fc},i,s} - \overline{t_{\text{fc}}}_s$ with $\text{df} = N - K - 1$ to eliminate inter-team car speed and Safety Car restart offset bias.
- **4 Hz Longitudinal Kinematics:** Uniform `4 Hz` resampling of velocity (`m/s`), Savitzky-Golay smoothing to suppress $\pm 1\text{ km/h}$ quantization spikes, $a_x = dv/dt$ differentiation, and a bounded `1.8 s` post-apex corner-exit window truncated before subsequent braking.
- **Full Mathematical Derivations & Database Schema:** See **[docs/ENGINEERING_METHODOLOGY.md](docs/ENGINEERING_METHODOLOGY.md)** and **[reports/F1_Technical_Report.pdf](reports/F1_Technical_Report.pdf)** (7-page, 17-section PDF).

---

## Quick Start (Windows PowerShell)

```powershell
# 1. Clone and activate a virtual environment (Python 3.11+ supported)
git clone https://github.com/ramswaruprajput02/f1-race-performance-engineering.git
cd f1-race-performance-engineering
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Download, store in SQLite, and validate the 2024 Bahrain GP Race
python -m src.validate_data --season 2024 --gp Bahrain --session R --drivers VER LEC

# 3. Launch the 7-page interactive Streamlit dashboard
python -m streamlit run dashboard/app.py
```

<details>
<summary>Additional CLI commands (Saudi 2025 ingestion, module CLIs, & PDF report regeneration)</summary>

```powershell
# Import additional sessions (2025 Saudi Arabian GP Race & Practice 1)
python -m src.fetch_data --season 2025 --gp "Saudi Arabian" --session R --drivers VER LEC
python -m src.fetch_data --season 2025 --gp "Saudi Arabian" --session FP1 --drivers VER LEC

# Run individual engineering CLI modules
python -m src.analysis --race-id 1 --drivers VER LEC
python -m src.telemetry --race-id 1 --driver-a VER --driver-b LEC
python -m src.strategy --race-id 1 --drivers VER LEC

# Regenerate the 17-section Technical PDF Report & figures
python -m src.report_generator --race-id 1 --driver-a VER --driver-b LEC
```

</details>

---

## System Architecture

![System Architecture](docs/architecture.png)

Raw source exports (`data/raw/`), local SQLite storage (`database/f1_race_data.db`), and API caches (`data/cache/`) are excluded from Git via [.gitignore](.gitignore) and recreated cleanly at runtime without modifying unmodified raw exports or fabricating missing values (`SQL NULL` preserved strictly).

| Module / Component | Engineering Responsibility |
| :--- | :--- |
| [src/fetch_data.py](src/fetch_data.py) | FastF1 session ingestion + resilient cached OpenF1 fallback, distance integration, throttle `104 -> NULL` sanitization |
| [src/database.py](src/database.py) | 7-table SQLite schema (`PRAGMA foreign_keys = ON`, 8 indexes, duplicate protection, incremental telemetry append) |
| [src/validate_data.py](src/validate_data.py) | 8-point integrity gate separating `PASS_COMPLETE`, `PASS_WITH_MISSING_VALUES`, and `FAIL` |
| [src/analysis.py](src/analysis.py) | Clean-lap filter (`>1.07x` median), sector comparisons, fuel normalization, stint OLS & fixed-effects compound OLS |
| [src/telemetry.py](src/telemetry.py) | 4 Hz resampling, Savitzky-Golay `dv/dt`, bounded `1.8 s` corner detection, multi-lap telemetry profiling |
| [src/strategy.py](src/strategy.py) | Stint reconstruction, net pit loss, DNF fallback baselines, Practice guard, 1-stop vs. 2-stop simulator |
| [dashboard/app.py](dashboard/app.py) | 7-page dark pit-wall Streamlit + Plotly app (`Race Overview` → `Engineering Report`) |
| [src/report_generator.py](src/report_generator.py) | High-DPI Matplotlib publication charts + 17-section ReportLab PDF compiler |

---

## Dashboard Gallery & Engineering Plots

<details>
<summary>View remaining 6 live Streamlit pages and generated engineering report figures</summary>

| Race Overview | Tyre Degradation | Telemetry & Kinematics |
| :---: | :---: | :---: |
| ![Race Overview](docs/screenshots/01_race_overview.png) | ![Tyre Degradation](docs/screenshots/03_tyre_degradation.png) | ![Telemetry](docs/screenshots/04_telemetry_analysis.png) |

| Pit-Stop Strategy | Strategy Simulator | Engineering Report Page |
| :---: | :---: | :---: |
| ![Pit-Stop Strategy](docs/screenshots/05_pit_stop_strategy.png) | ![Strategy Simulator](docs/screenshots/06_strategy_simulator.png) | ![Engineering Report](docs/screenshots/07_engineering_report.png) |

| Lap-Time Progression & Gap | Fixed-Effects Compound Curves | Fastest-Lap 6-Channel Telemetry | 1-Stop vs. 2-Stop Sweep |
| :---: | :---: | :---: | :---: |
| ![Lap Progression](reports/figures/fig1_lap_time_progression.png) | ![FE Compound Deg](reports/figures/fig3_tyre_degradation.png) | ![Telemetry Trace](reports/figures/fig4_telemetry_trace.png) | ![Strategy Sweep](reports/figures/fig6_strategy_simulation.png) |

</details>

---

## Automated Testing & CI Verification

```powershell
# Full local verification (requires locally ingested SQLite DB & raw data)
python -m pytest tests/ -v --cov=src --cov-report=term-missing

# CI / clean-checkout unit, schema, mock, kinematic, and empty-UI subset
python -m pytest tests/ -v -m "not local_data" --cov=src --cov-report=term-missing
```

- **Local Verification:** **`61 passed, 0 failed`** (`85%` statement coverage across `src/`).
- **GitHub Actions CI ([.github/workflows/tests.yml](.github/workflows/tests.yml)):** **`38` CI tests passing** across all 4 matrix jobs (**`ubuntu-latest`** & **`windows-latest`**, Python **`3.12`** & **`3.13`**).

---

## Key Engineering Limitations

- **Statistical Decay $\neq$ Physical Tread Wear:** Fuel-corrected slopes cannot isolate physical rubber wear from surface graining, thermal blistering, track cooling (`-4.6 °C` at Bahrain), or tyre management.
- **Heuristic Parameters:** Constant fuel sensitivity (`0.055 s/lap`) and bounded `1.8 s` post-apex corner-exit windows are circuit-agnostic approximations.
- **Public Telemetry Scope:** Public feeds omit steering angle, hydraulic brake pressure (bar), slip ratio, tyre temperature, road slope, and wind; telemetry differences quantify car-driver behavior rather than proving mechanical causes.

---

## Technology Stack & References

- **Stack:** Python `3.11+`, FastF1 (`>=3.4.0`), OpenF1 API, Pandas, NumPy, SciPy, SQLite / SQLAlchemy (`>=2.0`), Streamlit, Plotly, Matplotlib, Seaborn, ReportLab, Pytest (`pytest-cov`).
- **References:** [FastF1 Documentation](https://docs.fastf1.dev/) · [OpenF1 API](https://openf1.org/) · Milliken & Milliken (*Race Car Vehicle Dynamics*, SAE) · Pacejka (*Tire and Vehicle Dynamics*) · Savitzky & Golay (*Analytical Chemistry*, 1964).

---

## License, Data Attribution & Acknowledgments

- **Source Code License:** Original code (`src/`, `dashboard/`, `tests/`, `notebooks/`, documentation) is licensed under the **[MIT License](LICENSE)** (Copyright © 2026 Ramswarup Rajput).
- **Third-Party Data & Attribution:** Historical timing and telemetry are accessed at runtime via **FastF1** (`MIT`) and **OpenF1** (**`CC BY-NC-SA 4.0`**, non-commercial, attribution, share-alike). See **[docs/DATA_SOURCES_AND_LICENSING.md](docs/DATA_SOURCES_AND_LICENSING.md)** for full licensing boundaries, non-commercial scope of derived charts/PDFs, and **Formula One Licensing B.V.** / FIA non-affiliation disclaimers.
- **AI-Assisted Development Acknowledgment:** **Google Antigravity** was used extensively for implementation, debugging, automated test authoring, and documentation assistance. AI-assisted development does **not** constitute independent motorsport engineering validation; all calculations, regressions, and data invariants are verified deterministically via the open-source codebase and test suite.
