# Engineering Methodology, Database Schema & Limitations

This reference supplements [README.md](../README.md) with exact mathematical formulations, relational database rules, validation criteria, and engineering assumptions implemented in `src/`.

---

## 1. SQLite Database Schema (`src/database.py`)

`database/f1_race_data.db` is created automatically via `init_db()` with `PRAGMA foreign_keys = ON`, strict `SQL NULL` preservation (never converting missing timing or sensor fields to `0`), 8 query indexes, and duplicate-import checks:

| Table | Primary Key | Tracked Fields & Integrity Guarantees |
| :--- | :--- | :--- |
| `RACES` | `race_id` | `season`, `grand_prix`, `circuit`, `session_type`, `session_date`, `data_source` (`UNIQUE(season, grand_prix, session_type)` blocks duplicate race inserts) |
| `DRIVERS` | `driver_id` | `driver_number`, `driver_code`, `driver_name`, `team_name` |
| `LAPS` | `(race_id, driver_id, lap_number)` | `lap_time`, `sector_1_time`, `sector_2_time`, `sector_3_time`, `compound`, `tyre_life`, `stint`, `pit_in_time`, `pit_out_time`, `is_accurate` |
| `TELEMETRY` | `telemetry_id` | `(race_id, driver_id, lap_number)`, `timestamp`, `distance`, `speed`, `throttle` (`104` sentinel sanitized to `NULL`), `brake`, `rpm`, `gear` |
| `WEATHER` | `weather_id` | `race_id`, `timestamp`, `air_temperature`, `track_temperature`, `humidity`, `rainfall`, `wind_speed` |
| `PIT_STOPS` | `(race_id, driver_id, lap_number)` | `pit_in_time`, `pit_out_time`, `pit_duration` (Practice 1 Lap-1 pit-out mapped cleanly when `pit_duration` is `NULL`) |
| `DATA_IMPORT_LOG` | `log_id` | `race_id` (`ON DELETE SET NULL`), `import_date`, `source`, `records_imported`, `import_status`, `error_message` |

---

## 2. Data Quality & Validation Gate (`src/validate_data.py`)

Every imported session passes 8 validation checks comparing SQLite against immutable exports in `data/raw/`:
1. Missing lap times count & examples.
2. Duplicate `(race_id, driver_id, lap_number)` keys.
3. Missing driver metadata across `DRIVERS`, `LAPS`, and `TELEMETRY`.
4. Tyre compound coverage & unknown compounds.
5. Non-positive lap numbers & per-driver lap sequence gaps.
6. Telemetry physical bounds (`0 <= speed <= 400`, `0 <= throttle <= 100`, `brake in {0, 1}`, `0 <= gear <= 8`, `0 <= rpm <= 16000`, `distance >= 0`), `sentinel_throttle_104_count`, and per-column `NULL` counts.
7. Table record counts.
8. Source-vs-DB count & minimum/mean lap time consistency (`0.0000 s` tolerance).

**Completeness Classification Rule:** Only sessions with `0` structural errors **and** `0` missing fields receive `PASS_COMPLETE` (e.g., 2024 Bahrain GP Race). Sessions with real DNFs (`GAS`, `TSU` in 2025 Saudi Race) or Practice 1 out-laps / `713` unavailable `104 -> NULL` throttle readings receive `PASS_WITH_MISSING_VALUES` (`dataset_fully_complete = False`). Incomplete/truncated telemetry tables trigger `FAIL`.

---

## 3. Lap-Time & Tyre Degradation Formulations (`src/analysis.py`)

### Representative Clean-Lap Filtering (`prepare_analysis_laps`)
A lap is marked `is_clean_pace = True` only when all conditions hold:
- Non-null `lap_time` and `lap_number > 1` (excludes Lap 1 standing start).
- `pit_in_time IS NULL` and `pit_out_time IS NULL`.
- `is_accurate` is true/unflagged.
- `lap_time <= 1.07 * driver_median_lap_time` (removes Safety Car, VSC, and heavy traffic laps).

### Fuel-Load Mass Normalization
Cars burn ~1.7–1.9 kg/lap (~100–110 kg start mass). Using configured sensitivity $k_{\text{fuel}} = 0.055\text{ s/lap}$ (`0.030–0.032 s/kg`), each lap $L$ of an $N_{\text{total}}$-lap session is mapped to end-of-race low fuel:

$$t_{\text{fc}}(L) = t_{\text{raw}}(L) - k_{\text{fuel}} \cdot (N_{\text{total}} - L)$$

### Stint OLS & Pooled Fixed-Effects Regression
- **Per-Stint OLS:** `scipy.stats.linregress(tyre_life, t_fc)` within each `(driver_code, stint)` having sufficient clean laps.
- **Within-Stint Fixed-Effects Pooled OLS (`compute_compound_degradation`):** Removes team car-speed differences, used starting tyre age, and SC restart baseline shifts by demeaning within each stint $s \in \{1 \dots K\}$:

$$x_{\text{within}, i} = \text{tyre\_life}_{i,s} - \overline{\text{tyre\_life}}_s, \qquad y_{\text{within}, i} = t_{\text{fc}, i, s} - \overline{t_{\text{fc}}}_s$$

$$\hat{\beta}_{\text{FE}} = \frac{\sum x_{\text{within}, i} y_{\text{within}, i}}{\sum x_{\text{within}, i}^2}, \qquad \text{df}_{\text{resid}} = N - K - 1$$

### Verified Compound Results (Old Naive OLS vs. Fixed-Effects OLS)

| Session & Compound | Clean Laps / Stints | Naive Pooled (`R²`) | Fixed-Effects OLS (`R²`, p-value) |
| :--- | :---: | :---: | :---: |
| 2024 Bahrain **SOFT** | `293 / 26` | `+0.1059 s/lap` (`0.3852`) | **`+0.1211 s/lap`** (`0.5413`, $p < 10^{-6}$) |
| 2024 Bahrain **HARD** | `730 / 37` | `+0.0942 s/lap` (`0.5126`) | **`+0.0940 s/lap`** (`0.6473`, $p < 10^{-6}$) |
| 2025 Saudi **MEDIUM** | `239 / 20` | `+0.0209 s/lap` (`0.0180`) | **`+0.0465 s/lap`** (`0.1393`, $p < 10^{-6}$) |
| 2025 Saudi **HARD** | `568 / 19` | `+0.0059 s/lap` (`0.0044`) | **`+0.0232 s/lap`** (`0.1008`, $p < 10^{-6}$) |

---

## 4. Telemetry Kinematics & Corner Events (`src/telemetry.py`)

- **Throttle Sentinel Exclusion:** Samples outside `[0, 100]` (notably FIA unavailable sentinel `104`) are converted to `NULL` during ingestion and omitted from `full_throttle_pct` and `coasting_pct` denominators (`unavailable_throttle_samples` logged explicitly).
- **Trapezoidal Distance Integration:** $s_k = \sum_{j=1}^k \frac{v_{j-1} + v_j}{2} \Delta t_j$ with $v$ in $\text{m/s}$. Because public ~4 Hz integer `km/h` speed traces follow the racing line rather than official track centerline, integrated Bahrain Lap 39 distance measures `5,318.91 m` vs. `5,412 m` FIA centerline.
- **Longitudinal Acceleration ($a_x$):** Resampled onto a uniform `4 Hz` ($\Delta t = 0.25\text{ s}$) grid, smoothed with Savitzky-Golay (`window=7, polyorder=2`) to prevent `1 km/h` quantization steps (`~1.16 m/s²` spikes), and differentiated via $dv/dt$ ($g = a_x / 9.80665$).
- **Bounded Corner Exit Heuristic:** Apexes are local speed minima (`min_prominence = 20 km/h`). Corner exit speed is evaluated over a `1.8 s` post-apex window truncated before any subsequent braking event (`brake > 0` after `t_apex + 0.5 s`) or the next apex (`t_next_apex - 0.8 s`).

---

## 5. Pit-Stop Loss & Deterministic Strategy Simulator (`src/strategy.py`)

- **Approximate Net Pit-Stop Loss:** $\Delta t_{\text{pit,net}} \approx (t_{\text{in-lap}} - \bar{t}_{\text{pre,3}}) + (t_{\text{out-lap}} - \bar{t}_{\text{post,3}})$ where $\bar{t}_{\text{pre,3}}$ and $\bar{t}_{\text{post,3}}$ are median clean paces immediately surrounding the stop.
- **Deterministic Race Simulator:** Sums base pace, compound offsets, linear tyre-age degradation, linear fuel burn, Lap-1 standing start penalty, and net pit losses cleanly labelled `SIMULATED PREDICTION` vs. `HISTORICAL ACTUAL`.
- **Resilience Rules:** Uses full session distance + 3-tier teammate/field clean-lap fallback for Lap-1/2 DNFs (`GAS`, `TSU`), adapts pit-window sweeps for short sessions (`< 18` laps), and locks non-Race sessions (e.g., Practice 1) to reference defaults with UI warnings.

---

## 6. Complete Engineering & Data Limitations

1. **Lap-Time Decay $\neq$ Physical Tread Wear:** Statistical pace slopes reflect combined rubber wear, surface graining, thermal overheating, track cooling (`-4.6 °C` at Bahrain), and driver management.
2. **Observational vs. Causal Inference:** Fixed-effects OLS captures pace association with tyre age, not randomized causal tyre wear.
3. **Constant Fuel-Burn Sensitivity:** Fixed `k_fuel = 0.055 s/lap` ignores instantaneous fuel-flow telemetry and aerodynamic weight-transfer nuances.
4. **Public Telemetry Channel Omissions:** Steering angle, brake pressure (bar), slip ratio, tyre surface temperature, road slope/banking, and headwind vectors are absent; braking relies on binary `0/1` switch and Savitzky-Golay `dv/dt`.
5. **No Mechanical Defect Attribution:** Telemetry differences (earlier braking, lower apex speed, higher gear shifts) describe car-driver behavior and do **not** prove setup or hardware defects without team sensor logs.
6. **Fixed `1.8 s` Corner Exit Window:** Bounded heuristic across varied circuit layouts rather than universal corner-exit geometry.
7. **Live CDN Authentication Fallback:** FastF1 direct CDN feeds return `HTTP 401` without F1TV credentials; automated OpenF1 fallback preserves historical reproducibility (`data_source = 'OpenF1 (FastF1 fallback)'`).
