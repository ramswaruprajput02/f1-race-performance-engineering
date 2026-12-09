# Formula 1 Race Performance & Tyre Degradation Analysis

**Version:** `1.0.0` | **Repository:** `f1-race-performance-engineering` | **Author:** Ramswarup Rajput  
**Engineering Audit Score:** `91 / 100` (local verified build) | **License:** [MIT License](LICENSE)

An independent Mechanical Engineering & Motorsport Data Engineering platform built in Python to ingest, validate, store, analyze, and simulate **real historical Formula 1 race sessions** using FastF1, OpenF1, SQLite, Pandas, NumPy, SciPy, Plotly, Matplotlib/Seaborn, ReportLab, and Streamlit.

> **Repository Topics:** `formula1` `f1` `motorsport-engineering` `mechanical-engineering` `python` `fastf1` `data-analysis` `vehicle-dynamics` `tyre-degradation` `telemetry` `streamlit` `motorsport-data`

---

## Table of Contents

1. [Project Title & Introduction](#1-project-title--introduction)
2. [Project Overview](#2-project-overview)
3. [Objectives](#3-objectives)
4. [Key Features](#4-key-features)
5. [Engineering Modules](#5-engineering-modules)
6. [Technology Stack](#6-technology-stack)
7. [System Architecture](#7-system-architecture)
8. [Project Directory Structure](#8-project-directory-structure)
9. [Data Sources & Attribution](#9-data-sources--attribution)
10. [Database Architecture](#10-database-architecture)
11. [Engineering Methodology](#11-engineering-methodology)
12. [Tyre Degradation Equations & Assumptions](#12-tyre-degradation-equations--assumptions)
13. [Telemetry Analysis Methodology](#13-telemetry-analysis-methodology)
14. [Race Strategy Simulator](#14-race-strategy-simulator)
15. [Dashboard Screenshots](#15-dashboard-screenshots)
16. [Installation Instructions](#16-installation-instructions)
17. [Execution Instructions](#17-execution-instructions)
18. [Testing Instructions](#18-testing-instructions)
19. [Technical Report](#19-technical-report)
20. [Known Limitations](#20-known-limitations)
21. [Future Improvements](#21-future-improvements)
22. [References](#22-references)
23. [License & Non-Affiliation Notice](#23-license--non-affiliation-notice)

---

## 1. Project Title & Introduction

**Formula 1 Race Performance & Tyre Degradation Analysis** is a reproducible motorsport engineering portfolio application created for Mechanical Engineering, vehicle performance, and motorsport data analysis roles. Rather than relying on static charts or synthetic demo datasets, the platform builds an end-to-end SQLite engineering pipeline over real FIA/F1 timing, stint, pit-stop, weather, and high-frequency car telemetry feeds.

---

## 2. Project Overview

Raw Formula 1 lap times conflate multiple coupled physical effects—fuel-mass burn (~100–110 kg across a Grand Prix distance), viscoelastic tyre degradation, track surface temperature evolution, Safety Car interruptions, traffic, and pit-lane losses. This platform separates those physical effects cleanly using structured ingestion, integrity validation, fixed-effects statistical regression, distance-aligned kinematics, an interactive 7-page pit-wall dashboard, and an automated 17-section PDF technical report.

**Verified Case Studies (tested locally):**
- **Primary Case Study:** **2024 Bahrain Grand Prix — Race (`Sakhir`)** comparing **Max Verstappen (`VER`)** vs. **Charles Leclerc (`LEC`)**.
- **Cross-Circuit & Edge-Case Validation:** **2025 Saudi Arabian Grand Prix — Race (`Jeddah`)** (smooth high-speed street circuit + Lap-1/Lap-2 DNF drivers `GAS` and `TSU`) and **2025 Saudi Arabian Grand Prix — Practice 1 (`Jeddah`)** (FIA throttle sentinel `104 -> NULL` handling and Lap-1 pit-out attribution).

---

## 3. Objectives

1. Construct a normalized SQLite engineering database (`database/f1_race_data.db`) enforcing primary keys, foreign keys, indexes, strict `SQL NULL` preservation, and duplicate-import logging.
2. Automate historical race collection via FastF1 with a cached OpenF1 fallback while storing unmodified raw source exports separately under `data/raw/`.
3. Validate completeness, missing values, lap numbering, compound coverage, and telemetry physical bounds without fabricating missing data.
4. Quantify driver pace, sector deltas, fuel-corrected stint degradation, and within-stint fixed-effects compound degradation rates.
5. Analyze 4 Hz car telemetry kinematics (`speed`, `throttle`, `brake`, `RPM`, `gear`, Savitzky-Golay `dv/dt`, and bounded corner entry/apex/exit speeds).
6. Build a deterministic 1-stop vs. 2-stop race strategy simulator clearly separated from historical race results, alongside an interactive 7-page Streamlit dashboard and automated PDF report.

---

## 4. Key Features

### Case Study Highlight: 2024 Bahrain GP Race (`VER` vs. `LEC`)

| Engineering Metric | Max Verstappen (`VER`) | Charles Leclerc (`LEC`) | Verified Analytical Finding |
| :--- | :---: | :---: | :--- |
| **Representative Clean Laps** | `52 / 57` | `52 / 57` | Excludes Lap 1 standing start, pit in/out laps, and `>1.07x` median outliers |
| **Clean Mean Lap Time** | **`95.654 s`** | `96.368 s` | `VER` maintained a **`0.714 s/lap`** clean-pace advantage |
| **Fastest Race Lap** | **`92.608 s`** (`L39`, `SOFT`) | `94.090 s` (`L36`, `HARD`) | `VER` matched his theoretical best (`92.608 s`) |
| **Sector 2 Mean Delta (`LEC − VER`)** | Baseline | **`+0.404 s/lap`** | Technical corner sector drove 57% of the per-lap pace gap (`S1 +0.199 s`, `S3 +0.111 s`) |
| **Max Speed Trap / Mean Apex Speed** | `324.0` / **`113.85 km/h`** | **`325.0`** / `111.81 km/h` | `LEC` reached higher peak trap speed; `VER` carried higher apex speed |
| **Pit-Stop Strategy Executed** | 2-Stop (`SOFT -> HARD -> SOFT`) | 2-Stop (`SOFT -> HARD -> HARD`) | Net pit losses: `49.70 s` (`VER`), `48.62 s` (`LEC`); race times `5505.22 s` vs. `5544.82 s` |
| **Full-Field FE Compound Deg.** | `SOFT`: **`+0.1211 s/lap`** | `HARD`: **`+0.0940 s/lap`** | `MEDIUM` unused (`NOT_USED_IN_SESSION`); `293` SOFT & `730` HARD clean laps |

### Generated Report Figures (`reports/figures/`)

| Lap-Time Progression & Cumulative Gap | Fuel-Corrected Tyre Degradation (FE Aligned) |
| :---: | :---: |
| ![Lap-Time Progression](reports/figures/fig1_lap_time_progression.png) | ![Tyre Degradation](reports/figures/fig3_tyre_degradation.png) |

| Fastest-Lap 6-Channel Telemetry Trace | Deterministic 1-Stop vs. 2-Stop Strategy Sweep |
| :---: | :---: |
| ![Telemetry Trace](reports/figures/fig4_telemetry_trace.png) | ![Strategy Simulation](reports/figures/fig6_strategy_simulation.png) |

---

## 5. Engineering Modules

| Module | Role | Key Functions & Responsibilities |
| :--- | :--- | :--- |
| [src/fetch_data.py](src/fetch_data.py) | Automated Ingestion | Loads FastF1 sessions (or falls back to OpenF1 HTTP cache), integrates trapezoidal lap distance, sanitizes FIA throttle sentinels (`>100 -> NaN`), attributes Lap-1 pit-out events, and writes immutable raw CSV/JSON exports. |
| [src/database.py](src/database.py) | SQLite Persistence | Auto-creates 7 normalized tables + 8 indexes (`PRAGMA foreign_keys = ON`), prevents duplicate race imports (`if_exists='skip'`), appends incremental driver telemetry (`TELEMETRY_APPENDED`), and enforces `SQL NULL` fidelity. |
| [src/validate_data.py](src/validate_data.py) | Data Quality Gate | Runs 8 integrity checks: missing lap times, duplicate keys, missing driver IDs, compound coverage, lap numbering gaps, telemetry bounds + `104` sentinel detection, table counts, and raw-vs-SQLite consistency. |
| [src/analysis.py](src/analysis.py) | Modules A & B | Filters clean representative laps, computes driver pace & sector deltas, applies fuel-load mass normalization, fits stint OLS regressions, and computes within-stint fixed-effects pooled compound slopes. |
| [src/telemetry.py](src/telemetry.py) | Modules D & E | Resamples car telemetry onto a uniform 4 Hz grid, smooths speed with Savitzky-Golay (`dv/dt`), computes bounded `1.8 s` corner entry/apex/exit speeds, excludes unavailable throttle from percentages, and builds multi-lap profiles. |
| [src/strategy.py](src/strategy.py) | Module C & Simulator | Reconstructs stint timelines & net pit-lane losses, extracts empirical race degradation baselines with 3-tier DNF pace fallbacks and Practice session guards, and runs deterministic 1-stop vs. 2-stop window sweeps. |
| [src/report_generator.py](src/report_generator.py) | Technical Reporting | Renders 6 high-DPI Matplotlib engineering figures and compiles the 17-section ReportLab PDF (`reports/F1_Technical_Report.pdf`) directly from live SQLite calculations. |

---

## 6. Technology Stack

- **Language:** Python `3.11+` (verified locally on Python `3.14.7`; CI tested on Python `3.12` and `3.13`)
- **Motorsport Data APIs:** `fastf1>=3.4.0`, public OpenF1 API (`requests`)
- **Numerical & Statistical Engineering:** `pandas>=2.2.0`, `numpy>=1.26.0`, `scipy>=1.13.0`
- **Database Layer:** Python `sqlite3`, `SQLAlchemy>=2.0.0`
- **Interactive Dashboard & Plots:** `streamlit>=1.38.0`, `plotly>=5.22.0`, `matplotlib>=3.9.0`, `seaborn>=0.13.0`
- **Report & Notebook Publishing:** `reportlab>=4.2.0`, `nbformat>=5.10.0`
- **Automated Testing & CI:** `pytest>=8.0.0`, `pytest-cov>=5.0.0`, GitHub Actions (`ubuntu-latest` & `windows-latest`)

---

## 7. System Architecture

![System Architecture](docs/architecture.png)

The pipeline strictly separates **unmodified source extraction** (`data/raw/`), **validation & NULL sanitization** (`validate_data.py`), **normalized relational storage** (`database/f1_race_data.db`), and **downstream analysis/visualization/reporting**. No missing sensor or lap timing value is fabricated into zero at any stage.

---

## 8. Project Directory Structure

```text
f1/
├── .github/workflows/
│   └── tests.yml                     # Automated Windows & Ubuntu CI pytest suite
├── .streamlit/
│   └── config.toml                   # Dark motorsport UI theme configuration
├── dashboard/
│   ├── app.py                        # Streamlit multipage entrypoint & pit-wall sidebar
│   ├── utils.py                      # Shared color palettes, cached DB queries, styling
│   └── pages/                        # 7 interactive analysis pages
│       ├── race_overview.py
│       ├── lap_time_analysis.py
│       ├── tyre_degradation.py
│       ├── telemetry_page.py
│       ├── pit_stop_strategy.py
│       ├── strategy_simulator.py
│       └── engineering_report.py
├── database/
│   └── .gitkeep                      # Local f1_race_data.db created here (gitignored)
├── data/
│   ├── raw/.gitkeep                  # Unmodified source exports stored here (gitignored)
│   └── processed/.gitkeep            # JSON/CSV analytical summaries (gitignored)
├── docs/
│   ├── architecture.png              # 9-stage system architecture diagram
│   └── screenshots/                  # 7 genuine captured dashboard screenshots
├── notebooks/
│   └── F1_Analysis.ipynb             # Interactive walkthrough notebook
├── reports/
│   ├── figures/                      # Tracked high-DPI PNG charts (fig1..fig6)
│   └── F1_Technical_Report.pdf       # Auto-generated 17-section technical PDF
├── src/
│   ├── __init__.py
│   ├── fetch_data.py
│   ├── database.py
│   ├── validate_data.py
│   ├── analysis.py
│   ├── telemetry.py
│   ├── strategy.py
│   └── report_generator.py
├── tests/                            # Stage 1–10 + Phase 2–4 regression tests
├── LICENSE                           # MIT License + Third-Party Data Attribution
├── pytest.ini                        # Registers local_data vs. CI unit markers
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 9. Data Sources & Attribution

- **Primary API — FastF1:** [docs.fastf1.dev](https://docs.fastf1.dev/) (MIT License). Note: Formula 1's static timing CDN returns `HTTP 401` unless `F1_USERNAME` / `F1_PASSWORD` are supplied and cached locally.
- **Resilient Historical Fallback — OpenF1:** [openf1.org](https://openf1.org/) (**CC BY-NC-SA 4.0 — Non-Commercial Use Only**). When FastF1 timing/telemetry feeds are unavailable without authentication, `src/fetch_data.py` automatically resolves the official FIA/F1 historical timing and 4 Hz telemetry via OpenF1 (`data_source = 'OpenF1 (FastF1 fallback)'`) and caches HTTP responses locally.
- **Database Reproducibility:** `database/f1_race_data.db`, `data/raw/*`, and `data/cache/` are intentionally excluded via [.gitignore](.gitignore) so private caches and large binaries are never pushed. Running the documented commands in Section 17 cleanly re-creates the full local SQLite database and raw CSVs from historical APIs.

---

## 10. Database Architecture

`src/database.py` initializes seven normalized SQLite tables with enforced foreign keys (`PRAGMA foreign_keys = ON`) and eight query indexes:

| Table | Primary Key | Key Columns & Integrity Rules |
| :--- | :--- | :--- |
| `RACES` | `race_id` | `season`, `grand_prix`, `circuit`, `session_type`, `session_date`, `data_source` (`UNIQUE` race constraint prevents duplicate session imports) |
| `DRIVERS` | `driver_id` | `driver_number`, `driver_code`, `driver_name`, `team_name` |
| `LAPS` | `(race_id, driver_id, lap_number)` | `lap_time`, `sector_1..3_time`, `compound`, `tyre_life`, `stint`, `pit_in_time`, `pit_out_time`, `is_accurate` (`NULL` preserved for missing sectors/pit events) |
| `TELEMETRY` | `telemetry_id` | `(race_id, driver_id, lap_number)`, `timestamp`, `distance`, `speed`, `throttle`, `brake`, `rpm`, `gear` (`throttle` sentinel `104` stored as `SQL NULL`) |
| `WEATHER` | `weather_id` | `race_id`, `timestamp`, `air_temperature`, `track_temperature`, `humidity`, `rainfall`, `wind_speed` |
| `PIT_STOPS` | `(race_id, driver_id, lap_number)` | `pit_in_time`, `pit_out_time`, `pit_duration` |
| `DATA_IMPORT_LOG` | `log_id` | `race_id` (`ON DELETE SET NULL`), `import_date`, `source`, `records_imported`, `import_status`, `error_message` |

---

## 11. Engineering Methodology

1. **Clean Representative Lap Filtering (`prepare_analysis_laps`):** Excludes Lap 1 standing starts, pit in-laps (`pit_in_time IS NOT NULL`), pit out-laps (`pit_out_time IS NOT NULL`), inaccurate FIA flags (`is_accurate == 0`), and slow traffic/Safety-Car/VSC laps exceeding $1.07 \times \text{driver median}$.
2. **Sector & Consistency Metrics:** Computes mean, median, fastest lap, theoretical best lap ($\min S_1 + \min S_2 + \min S_3$), standard deviation, IQR, and coefficient of variation across clean laps.
3. **Audit-Trail Validation (`validate_race_data`):** Explicitly distinguishes `PASS_COMPLETE` (Bahrain 2024 Race: `1,129` laps, `0` missing lap times) from `PASS_WITH_MISSING_VALUES` (e.g., Saudi 2025 Race DNF laps or Practice 1 Lap-1 out-laps and `713` unavailable `104 -> NULL` throttle samples).

---

## 12. Tyre Degradation Equations & Assumptions

### Fuel-Load Mass Correction
Formula 1 cars start with ~100–110 kg of fuel and burn roughly ~1.8 kg/lap. Burning mass reduces lap time by an assumed sensitivity $k_{\text{fuel}} \approx 0.055\text{ s/lap}$ (`0.030–0.032 s/kg`). Every lap $L$ of an $N_{\text{total}}$-lap race is mapped to an end-of-race low-fuel mass baseline:

$$t_{\text{fc}}(L) = t_{\text{raw}}(L) - k_{\text{fuel}} \cdot (N_{\text{total}} - L)$$

### Stint & Within-Stint Fixed-Effects OLS Regression
- **Per-Stint Degradation:** Ordinary least squares (`scipy.stats.linregress`) of $t_{\text{fc}}$ against `tyre_life` within each driver stint.
- **Pooled Compound Degradation (Fixed-Effects Demeaning):** Naive pooling mixes fast front-runners on older tyres with slower midfielders on fresh tyres, biasing slopes downward. We demean both predictor and response inside each stint $s \in \{1 \dots K\}$:

$$x_{\text{within}, i} = \text{tyre\_life}_{i,s} - \overline{\text{tyre\_life}}_s, \qquad y_{\text{within}, i} = t_{\text{fc}, i, s} - \overline{t_{\text{fc}}}_s$$

The pooled fixed-effects slope $\hat{\beta}_{\text{FE}}$ is estimated over $(x_{\text{within}}, y_{\text{within}})$ with $t$-test residual degrees of freedom $\text{df} = N - K - 1$:

| Session & Compound | Clean Laps / Stints | Naive Pooled Slope (`R²`) | Fixed-Effects OLS Slope (`R²`, p-value) |
| :--- | :---: | :---: | :---: |
| 2024 Bahrain **SOFT** | `293` / `26` stints | `+0.1059 s/lap` (`0.3852`) | **`+0.1211 s/lap`** (`0.5413`, $p < 10^{-6}$) |
| 2024 Bahrain **HARD** | `730` / `37` stints | `+0.0942 s/lap` (`0.5126`) | **`+0.0940 s/lap`** (`0.6473`, $p < 10^{-6}$) |
| 2025 Saudi **MEDIUM** | `239` / `20` stints | `+0.0209 s/lap` (`0.0180`) | **`+0.0465 s/lap`** (`0.1393`, $p < 10^{-6}$) |
| 2025 Saudi **HARD** | `568` / `19` stints | `+0.0059 s/lap` (`0.0044`) | **`+0.0232 s/lap`** (`0.1008`, $p < 10^{-6}$) |

> **Important Physical Distinction:** Lap-time deterioration is **not** identical to physical tread rubber wear. Surface graining, thermal blistering, carcass overheating, track cooling (-4.6 °C at Bahrain), and strategic tyre management all affect statistical pace slopes without controlled sensor wear measurements.

---

## 13. Telemetry Analysis Methodology

1. **Throttle Sentinel Sanitization:** FIA/OpenF1 unavailable throttle codes (`> 100`, specifically `104`, or `< 0`) are converted to `NaN` (`SQL NULL`) before storage and excluded from `full_throttle_pct` and `coasting_pct` denominators so unavailable telemetry is never confused with `0%` coasting or `100%` full throttle.
2. **4 Hz Resampling & Longitudinal Kinematics:** Discrete vehicle speed $v$ (km/h, ~3.7–4.2 Hz) is converted to $\text{m/s}$, resampled onto a uniform $4\text{ Hz}$ ($\Delta t = 0.25\text{ s}$) grid, smoothed with a Savitzky-Golay filter (preventing $\pm 1\text{ km/h}$ quantization spikes of $\approx 1.16\text{ m/s}^2$), and differentiated to obtain longitudinal acceleration $a_x = dv/dt$ and $g = a_x / 9.80665$. Distance integration uses the trapezoidal rule.
3. **Bounded Corner Detection:** Local speed minima (minimum prominence `20 km/h`) identify corner apexes; entry speed uses pre-apex deceleration onset, while exit speed scans a bounded `1.8 s` post-apex traction window truncated early if subsequent braking (`brake > 0` after `t_apex + 0.5 s`) or the next apex (`t_next_apex - 0.8 s`) occurs first.

---

## 14. Race Strategy Simulator

The deterministic simulator models total race time across stints $s$ and laps $L$ explicitly separated from `HISTORICAL ACTUAL` timings:

$$T_{\text{sim}} = \sum_{L=1}^{N_{\text{total}}} \Big[ t_{\text{base,0}} + \Delta_{\text{compound}}(c_L) + \beta_{\text{deg}}(c_L) \cdot (\text{age}_L - 1) + k_{\text{fuel}} \cdot (N_{\text{total}} - L) + \mathbb{I}_{L=1}\cdot \Delta_{\text{start}} \Big] + \sum_{p=1}^{N_{\text{stops}}} \Delta t_{\text{pit,net}}$$

- **Empirical Calibration & Fallback Rules:** Race sessions default compound degradation slopes to the session's within-stint fixed-effects slopes (with provenance tags); non-Race sessions (Practice/Qualifying) emit a clear UI warning and lock to reference defaults.
- **DNF & Short-Session Resilience:** Early retirees (e.g., `GAS` Lap 1 & `TSU` Lap 2 at 2025 Saudi Arabia) simulate the full session race distance using clean teammate/field fallback pace rather than DNF crash laps.
- **2024 Bahrain Verification (`VER`):** Using empirical FE degradation (`0.1211 s/lap` SOFT, `0.0940 s/lap` HARD), `92.643 s` base pace, and `24.85 s` net pit loss, simulating `VER`'s actual plan (`SOFT -> HARD -> SOFT`, laps `17, 37`) gives `5500.10 s` (within `5.11 s` of `5505.22 s` actual), while optimal 2-stop (`5492.84 s` at `L20, L37`) beats optimal 1-stop (`5503.24 s` at `L29`) by **`10.40 s`**.

---

## 15. Dashboard Screenshots

All seven screenshots below were captured live from `python -m streamlit run dashboard/app.py` running against real 2024 Bahrain GP SQLite data:

| 1. Race Overview | 2. Lap-Time Analysis |
| :---: | :---: |
| ![Race Overview](docs/screenshots/01_race_overview.png) | ![Lap-Time Analysis](docs/screenshots/02_lap_time_analysis.png) |

| 3. Tyre Degradation | 4. Vehicle Telemetry & Kinematics |
| :---: | :---: |
| ![Tyre Degradation](docs/screenshots/03_tyre_degradation.png) | ![Telemetry Analysis](docs/screenshots/04_telemetry_analysis.png) |

| 5. Pit-Stop Strategy | 6. Race Strategy Simulator |
| :---: | :---: |
| ![Pit-Stop Strategy](docs/screenshots/05_pit_stop_strategy.png) | ![Strategy Simulator](docs/screenshots/06_strategy_simulator.png) |

| 7. Engineering Summary Report |
| :---: |
| ![Engineering Report](docs/screenshots/07_engineering_report.png) |

---

## 16. Installation Instructions

### Prerequisites
- **Python:** `3.11+` recommended (verified locally on **Python 3.14.7**; tested in GitHub Actions on **Python 3.12** and **3.13**).
- **OS:** Windows 10/11 (PowerShell) or Linux/macOS.

### Windows Setup (PowerShell)

```powershell
git clone https://github.com/<your-username>/f1-race-performance-engineering.git
cd f1-race-performance-engineering

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(In Command Prompt `cmd.exe`, use `.venv\Scripts\activate.bat`; on Linux/macOS, use `source .venv/bin/activate`.)*

---

## 17. Execution Instructions

### 1. Re-Create the Database & Download Real Historical F1 Data

Since `database/f1_race_data.db` and `data/raw/*` are gitignored, populate your local database on first run (requires internet access for initial API download, cached afterwards under `data/cache/`):

```powershell
# Fetch, insert into SQLite, save raw CSVs, and validate 2024 Bahrain GP Race
python -m src.validate_data --season 2024 --gp Bahrain --session R --drivers VER LEC
```

Optionally import additional sessions (e.g., 2025 Saudi Arabian GP Race and Practice 1):

```powershell
python -m src.fetch_data --season 2025 --gp "Saudi Arabian" --session R --drivers VER LEC
python -m src.fetch_data --season 2025 --gp "Saudi Arabian" --session FP1 --drivers VER LEC
```

### 2. Run Individual Analysis CLI Modules

```powershell
python -m src.analysis --race-id 1 --drivers VER LEC
python -m src.telemetry --race-id 1 --driver-a VER --driver-b LEC
python -m src.strategy --race-id 1 --drivers VER LEC
```

### 3. Launch the Interactive Streamlit Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

### 4. Regenerate the 17-Section Technical PDF Report

```powershell
python -m src.report_generator --race-id 1 --driver-a VER --driver-b LEC
```

---

## 18. Testing Instructions

### Full Local Test Suite (Including Local DB & Raw-Data Regression Tests)

```powershell
python -m pytest tests/ -v --cov=src --cov-report=term-missing
```

### CI / Clean-Checkout Unit & Mock Test Suite (No Local Database Required)

Tests marked `@pytest.mark.local_data` validate locally ingested sessions (`database/f1_race_data.db` and `data/raw/`). On a fresh clone or GitHub Actions (`ubuntu-latest` / `windows-latest` via [.github/workflows/tests.yml](.github/workflows/tests.yml)), run the synthetic, schema, FastF1-mock, kinematic, strategy-equation, and empty-dashboard suite cleanly with:

```powershell
python -m pytest tests/ -v -m "not local_data" --cov=src --cov-report=term-missing
```

**Latest Verified Local Run (after final edits):**
- Full suite (`tests/`): **`61 passed, 0 failed`** in automated pytest execution (**`85%` coverage** across `src/`).
- CI-safe subset (`-m "not local_data"`): **`38 passed, 23 deselected`**.

---

## 19. Technical Report

The complete 7-page, 17-section engineering PDF report—compiled directly from live SQLite analytics and including 6 publication figures—is included in the repository:

- **[reports/F1_Technical_Report.pdf](reports/F1_Technical_Report.pdf)**

Sections include Abstract, Performance Engineering Background, Data Sources, Database Schema, Methodology, Data Cleaning & Validation, Lap-Time Analysis, Tyre Degradation Analysis, Pit-Stop Strategy, Telemetry Analysis, Results & Graphs, Engineering Interpretation, 11 Physical/Data Limitations, Conclusion, and References.

---

## 20. Known Limitations

1. **Observational vs. Causal Tyre Wear:** Within-stint fixed-effects slopes quantify pace change vs. tyre age statistically, not physical tread thickness or rubber compound chemistry.
2. **Constant Fuel-Mass Sensitivity:** Assumes fixed $k_{\text{fuel}} = 0.055\text{ s/lap}$ across fuel burn rather than instantaneous fuel-flow telemetry.
3. **Public Telemetry Channel Scope:** OpenF1/FastF1 public feeds omit steering angle, hydraulic brake pressure (bar), tyre surface temperatures, slip ratio, road slope, and wind vectors; braking uses the binary switch (`0/1`) plus Savitzky-Golay `dv/dt`.
4. **Telemetry Sampling Quantization:** Raw speed signals (~3.7–4.2 Hz, integer km/h) induce derivative noise prior to uniform 4 Hz smoothing.
5. **Corner-Exit Heuristic:** Bounded `1.8 s` post-apex windows (truncated before next braking/apex) remain an engineering heuristic across varied corner geometries.
6. **Live CDN Fallback Dependency:** Unauthenticated FastF1 CDN calls return HTTP 401/404; automatic OpenF1 fallback preserves historical reproducibility.

---

## 21. Future Improvements

- Non-linear quadratic/thermal tyre degradation models with stint track-temperature covariates.
- Quasi-steady-state GGV longitudinal/lateral grip envelope and full lap-time simulation.
- Multi-season aerodynamic/power-unit drag polar estimation across straight-line coasting and DRS zones.
- Automated Docker packaging and multi-driver database ingestion presets.

---

## 22. References

1. **FastF1 Documentation** — Official Python API for Formula 1 Telemetry & Timing Data ([docs.fastf1.dev](https://docs.fastf1.dev/))
2. **OpenF1 API** — Historical Formula 1 Timing, Stint, Pit, Weather, and Telemetry Archive ([openf1.org](https://openf1.org/))
3. Milliken, W. F., & Milliken, D. L. (1995). *Race Car Vehicle Dynamics*. SAE International.
4. Pacejka, H. B. (2012). *Tire and Vehicle Dynamics* (3rd ed.). Butterworth-Heinemann.
5. Savitzky, A., & Golay, M. J. E. (1964). *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*. Analytical Chemistry, 36(8), 1627–1639.

---

## 23. License & Non-Affiliation Notice

- **Source Code (`src/`, `dashboard/`, `tests/`, `notebooks/`):** Licensed under the **[MIT License](LICENSE)** (Copyright © 2026 Ramswarup Rajput).
- **Third-Party Data & Derived Outputs (`docs/`, `reports/`):** Historical timing and telemetry are retrieved at runtime via **FastF1** (`MIT`) and **OpenF1** (**`CC BY-NC-SA 4.0`**, non-commercial, attribution, share-alike). Derived charts, screenshots, and PDF outputs included in this repository are strictly for **non-commercial academic and engineering portfolio evaluation**.
- **Trademark & Non-Affiliation Disclaimer:** This is an **independent academic engineering project**. It is unofficial and is not affiliated with, endorsed by, sponsored by, or connected to Formula One companies, Formula One World Championship Limited, the Fédération Internationale de l'Automobile (FIA), or any Formula 1 constructor or driver. `F1`, `FORMULA ONE`, `FORMULA 1`, `FIA FORMULA ONE WORLD CHAMPIONSHIP`, `GRAND PRIX`, and related marks are trademarks of **Formula One Licensing B.V.**
- **AI-Assisted Development Acknowledgment:** **Google Antigravity** was used extensively for implementation, debugging, automated test authoring, and documentation assistance during the construction of this repository. AI assistance does **not** replace or represent independent motorsport engineering validation; all equations, regressions, and data checks are verified deterministically via the open-source codebase and test suite.
