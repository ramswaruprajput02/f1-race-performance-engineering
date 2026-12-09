# Formula 1 Race Performance Engineering & Tyre Degradation Analysis

A reproducible motorsport data engineering, vehicle telemetry, and race strategy analysis platform built on **real historical Formula 1 race data** (FastF1 primary source + OpenF1 historical fallback), SQLite, Pandas, NumPy, SciPy, Plotly, Matplotlib/Seaborn, ReportLab, and Streamlit.

**Initial Case Study:** **2024 Bahrain Grand Prix (Race Session — Sakhir)** comparing **Max Verstappen (`VER`)** and **Charles Leclerc (`LEC`)**, with built-in support for importing additional seasons, Grands Prix, and drivers.

---

## Key Engineering Results (2024 Bahrain GP — `VER` vs. `LEC`)

| Metric | Max Verstappen (`VER`) | Charles Leclerc (`LEC`) | Engineering Insight |
| :--- | :---: | :---: | :--- |
| **Clean Laps Analyzed** | `52 / 57` | `52 / 57` | Excludes Lap 1 start, pit in/out laps, and outliers |
| **Clean Mean Lap Time** | **`95.654 s`** | `96.368 s` | `VER` averaged **`0.714 s/lap` faster** |
| **Fastest Race Lap** | **`92.608 s`** (L39, `SOFT`) | `94.090 s` (L36, `HARD`) | `VER` matched his theoretical best (`92.608 s`) |
| **Sector 2 Mean Delta** | Baseline | **`+0.404 s/lap`** | Decisive gap in technical corners (Turns 4–13) |
| **Max Speed Trap / Mean Apex** | `324.0` / **`113.85 km/h`** | **`325.0`** / `111.81 km/h` | `LEC` faster on straights; `VER` faster in corners |
| **Pit-Stop Strategy** | 2-Stop (`SOFT → HARD → SOFT`) | 2-Stop (`SOFT → HARD → HARD`) | Net pit losses: `49.70 s` (`VER`), `48.62 s` (`LEC`) |
| **Full-Field Pooled Deg (FE, Fuel-Corr.)** | `SOFT`: **`+0.1211 s/lap`** | `HARD`: **`+0.0940 s/lap`** | `MEDIUM` unused (`NOT_USED_IN_SESSION`) |

### Engineering Visualizations

| Lap-Time Progression & Gap | Fuel-Corrected Tyre Degradation |
| :---: | :---: |
| ![Lap-Time Progression](reports/figures/fig1_lap_time_progression.png) | ![Tyre Degradation](reports/figures/fig3_tyre_degradation.png) |

| Fastest-Lap Telemetry Trace | 1-Stop vs. 2-Stop Strategy Simulation |
| :---: | :---: |
| ![Telemetry Trace](reports/figures/fig4_telemetry_trace.png) | ![Strategy Simulation](reports/figures/fig6_strategy_simulation.png) |

---

## Project Architecture

```text
f1/
├── .streamlit/
│   └── config.toml                 # Dark motorsport dashboard theme
├── database/
│   └── f1_race_data.db             # Local SQLite database (auto-created, gitignored)
├── data/
│   ├── cache/                      # FastF1 & OpenF1 HTTP cache (gitignored)
│   ├── raw/                        # Unmodified extracted raw exports (gitignored)
│   └── processed/                  # Validated summaries & analysis tables (gitignored)
├── src/
│   ├── fetch_data.py               # Automated FastF1 + OpenF1 resilient ingestion
│   ├── database.py                 # 7-table SQLite schema, FK constraints, & dedup logs
│   ├── validate_data.py            # 8-point integrity & source-consistency validator
│   ├── analysis.py                 # Module A (Pace/Sectors) & Module B (Tyre Deg.)
│   ├── telemetry.py                # Module D & E (4 Hz kinematics, corners, accel/decel)
│   ├── strategy.py                 # Module C (Pit-stops) & Stage 8 Strategy Simulator
│   └── report_generator.py         # Matplotlib figures + 17-section ReportLab PDF
├── dashboard/
│   ├── app.py                      # Streamlit entry point & global pit-wall sidebar
│   ├── utils.py                    # Shared Plotly dark styling & cached DB queries
│   └── pages/                      # 7 interactive pages (Overview → Engineering Report)
├── notebooks/
│   └── F1_Analysis.ipynb           # Reproducible Jupyter walkthrough
├── reports/
│   ├── figures/                    # High-DPI engineering figures
│   └── F1_Technical_Report.pdf     # Auto-generated 17-section technical report
├── tests/                          # Stage 1–10 automated pytest verification suite
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Database Schema (`database/f1_race_data.db`)

Seven normalized SQLite tables with `PRAGMA foreign_keys = ON`, composite primary keys, 8 query indexes, strict SQL `NULL` preservation, and duplicate-import protection:
1. `RACES` (`race_id` PK, `season`, `grand_prix`, `circuit`, `session_type`, `session_date`, `data_source`)
2. `DRIVERS` (`driver_id` PK, `driver_number`, `driver_code`, `driver_name`, `team_name`)
3. `LAPS` (`(race_id, driver_id, lap_number)` PK, `lap_time`, `sector_1..3_time`, `compound`, `tyre_life`, `stint`, `pit_in_time`, `pit_out_time`, `is_accurate`)
4. `TELEMETRY` (`telemetry_id` PK, `race_id`, `driver_id`, `lap_number`, `timestamp`, `distance`, `speed`, `throttle`, `brake`, `rpm`, `gear`)
5. `WEATHER` (`weather_id` PK, `race_id`, `timestamp`, `air_temperature`, `track_temperature`, `humidity`, `rainfall`, `wind_speed`)
6. `PIT_STOPS` (`(race_id, driver_id, lap_number)` PK, `pit_in_time`, `pit_out_time`, `pit_duration`)
7. `DATA_IMPORT_LOG` (`log_id` PK, `race_id`, `import_date`, `source`, `records_imported`, `import_status`, `error_message`)

---

## Core Engineering Methodology

- **Fuel-Load Mass Correction:** Cars start with ~100–110 kg of fuel and burn ~1.8 kg/lap (~`0.055 s/lap` pace improvement). Raw lap times are normalized to end-of-race low fuel via $t_{\text{fc}}(L) = t_{\text{raw}}(L) - k_{\text{fuel}} \cdot (N_{\text{total}} - L)$. Without this correction, Leclerc's Stint 2 `HARD` slope appeared nearly flat (`+0.0065 s/lap`, $R^2=0.034$), whereas fuel-corrected regression revealed **`+0.0615 s/lap`** ($R^2=0.762$).
- **Within-Stint Fixed-Effects Compound Regression:** Pooled `SOFT` vs. `HARD` regressions demean both tyre age and fuel-corrected lap time within each stint ($x_{\text{within}}, y_{\text{within}}$) so car speed, starting tyre age, and Safety-Car restarts do not bias compound degradation slopes.
- **4 Hz Telemetry Kinematics:** Speed ($\text{km/h}$) is converted to $\text{m/s}$, resampled onto a uniform $4\text{ Hz}$ ($\Delta t = 0.25\text{ s}$) grid, smoothed with a Savitzky-Golay filter, and differentiated ($a_x = dv/dt$) to suppress $\pm 1\text{ km/h}$ quantization noise.
- **Deterministic Strategy Simulator:** Compares 1-stop vs. 2-stop pit windows (`SIMULATED PREDICTION`) explicitly against `HISTORICAL ACTUAL` race results.

---

## Reproducible Installation & Execution (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Fetch, store, and validate the 2024 Bahrain GP Race:**
   ```powershell
   python -m src.validate_data --season 2024 --gp Bahrain --session R --drivers VER LEC
   ```
3. **Run individual engineering analysis modules:**
   ```powershell
   python -m src.analysis --race-id 1 --drivers VER LEC
   python -m src.telemetry --race-id 1 --driver-a VER --driver-b LEC
   python -m src.strategy --race-id 1 --drivers VER LEC
   ```
4. **Launch the interactive 7-page Streamlit dashboard:**
   ```powershell
   python -m streamlit run dashboard/app.py
   ```
5. **Regenerate the 17-section Technical PDF Report & figures:**
   ```powershell
   python -m src.report_generator --race-id 1 --driver-a VER --driver-b LEC
   ```
6. **Run the complete automated test suite:**
   ```powershell
   python -m pytest tests/ -v --cov=src --cov-report=term-missing
   ```

---

## Data Sources & Citations

- **FastF1:** [docs.fastf1.dev](https://docs.fastf1.dev/) — Primary Python API for FIA/F1 timing and telemetry. *(Note: Since October 2026, `livetiming.formula1.com` requires `F1_USERNAME` / `F1_PASSWORD` credentials; when unconfigured and uncached, `src/fetch_data.py` automatically falls back to the public OpenF1 archive.)*
- **OpenF1:** [openf1.org](https://openf1.org/) — Public historical FIA/F1 timing, stints, pit stops, weather, and car telemetry API.
- **Engineering References:** Milliken & Milliken (*Race Car Vehicle Dynamics*, SAE), Pacejka (*Tire and Vehicle Dynamics*), Savitzky & Golay (*Analytical Chemistry*, 1964).
