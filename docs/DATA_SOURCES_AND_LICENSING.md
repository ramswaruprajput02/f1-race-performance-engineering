# Data Sources, Third-Party Licensing & Attribution

This document separates licensing for **original source code** created in this project from **third-party APIs, underlying Formula 1 intellectual property, and historical data-derived outputs**.

---

## 1. Original Project Source Code (`MIT License`)

All original Python source modules (`src/`), Streamlit dashboard pages (`dashboard/`), automated tests (`tests/`), empty notebook structure (`notebooks/F1_Analysis.ipynb`), CI configuration (`.github/workflows/tests.yml`), and original documentation written by the author are licensed under the **[MIT License](../LICENSE)** (Copyright © 2026 Ramswarup Rajput).

The MIT License applies **only** to original software and documentation authored for this repository. It does **not** grant rights over third-party Formula 1 timing data, telemetry, or trademarks.

---

## 2. Third-Party Data Sources & Legal Terms

| Component / Source | Applicable License / Terms | Key Redistribution & Usage Conditions |
| :--- | :--- | :--- |
| **FastF1** ([docs.fastf1.dev](https://docs.fastf1.dev/)) | **MIT License** | Unofficial community Python API for accessing Formula 1 timing/telemetry feeds. Does not grant Formula 1/FIA commercial data redistribution rights. Requires valid `F1_USERNAME` / `F1_PASSWORD` credentials or local cache for live timing CDN access where gated (`HTTP 401`). |
| **OpenF1** ([openf1.org](https://openf1.org/)) | **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike 4.0 International) | Unofficial open-source historical F1 API restricted to **Non-Commercial** educational, personal, and research use. Adapted derivatives must carry attribution and ShareAlike (`CC BY-NC-SA 4.0`). Under **CC BY-NC-SA 4.0 Section 2(b)**, OpenF1's license cannot clear underlying third-party IP or trademark rights it does not own. |
| **Formula 1 Official Timing & Marks** ([formula1.com](https://www.formula1.com/en/toolbar/legal-notices)) | **Formula One Licensing B.V. / FOWC Proprietary Rights** | Under `formula1.com` Legal Notices, official timing data, sector metrics, telemetry traces, and `F1` / `FORMULA ONE` / `FORMULA 1` / `FIA FORMULA ONE WORLD CHAMPIONSHIP` / `GRAND PRIX` marks are proprietary IP protected by copyright, database rights, and trademarks; public access is limited to personal, non-commercial viewing without unauthorized dataset redistribution. |
| **Python Ecosystem Packages** (`requirements.txt`) | Permissive / OSI-Approved (`BSD`, `MIT`, `PSF`, `Apache-2.0`) | Installed dynamically via `pip install -r requirements.txt`; `reportlab` (BSD), `pandas`/`numpy`/`scipy`/`matplotlib` (BSD), `streamlit`/`plotly` (Apache-2.0/MIT), `SQLAlchemy` (MIT). |

---

## 3. Repository Asset Classification

| Asset Group | Included in Git? | Governing License / Terms | Notes |
| :--- | :---: | :--- | :--- |
| `src/`, `dashboard/`, `tests/`, `.github/`, `notebooks/F1_Analysis.ipynb`, `docs/architecture.png`, `docs/demo/*.png`, Markdown docs | **Yes** | **MIT License** | 100% original project code, architecture, docs, and clearly labelled **synthetic demonstration** screenshots (`2099 Synthetic Demonstration GP`, zero F1 data). `F1_Analysis.ipynb` verified empty of output cells. |
| `database/*.db`, `data/raw/*`, `data/processed/*`, `data/cache/*` | **No** (`.gitignore`) | Excluded from Git | Raw historical F1 timing/telemetry datasets and caches stay local only and are fetched at runtime by each user. |
| `docs/screenshots/*.png`, `reports/figures/*.png`, `reports/F1_Technical_Report.pdf` | **No** (`.gitignore` & excluded from public history) | Preserved locally only | Excluded cleanly to avoid redistributing third-party historical F1/OpenF1 data-derived visuals and PDFs publicly. Users can generate their own charts and PDFs locally via `python -m src.report_generator` after fetching data. |

---

## 4. Non-Affiliation & Academic Disclaimer

This project is an **independent Mechanical Engineering academic and portfolio work**. It is **unofficial** and is not affiliated with, endorsed by, sponsored by, or connected to **Formula One World Championship Limited (FOWC)**, **Formula One Digital Media Limited**, **Formula One Licensing B.V.**, the **Fédération Internationale de l'Automobile (FIA)**, or any Formula 1 constructor or driver. All driver codes (`VER`, `LEC`, `GAS`, `TSU`, etc.), circuit names, and historical metrics are cited strictly for factual academic engineering analysis.
