# Zippto Night Owl — Executive Analytics Dashboard

**India AI Open · Round 2 · Data Analyst (Build)**

An executive, responsive Bento-style Streamlit dashboard evaluating Zippto's midnight-to-4:00 AM IST delivery launch (28 Sep – 22 Nov 2026) across **4 cities**, **16 night-enabled stores**, and **42,000 experiment users** (340,249 raw order rows → 316,981 cleaned delivered orders; 173,726 since launch).

## Headline Decision
**End free delivery on all night orders (no minimum order)** and focus full midnight-to-4 AM hours on **Bengaluru** (−₹1.77/order) and **Mumbai** (−₹9.41/order). Trim low-volume 03:00–04:00 AM hours (3.3 orders/store-hr) and test an INR 499–599 minimum order value in **Gurugram** (−₹50.65/order) and **Hyderabad** (−₹52.14/order).

## Dashboard Pages
| Page | Rubric Area | Implemented Features |
| --- | --- | --- |
| **Overview** | **M5** | Mint Net GMV hero card, Day vs Night margin cards, weekly night orders bar chart, city revenue split donut, stacked pastel city margin deck, and key signals panel — all powered by the global **Filters** popover (Period, City, Hour Band, Week, Experiment Group) |
| **Economics** | **M2** | 4 KPI cards, Night & Day margin bridge waterfalls, hourly demand vs pre-store margin curve, and actual vs break-even orders per store-night chart |
| **Experiment** | **M4** | SRM, lift & margin-loss KPI cards, weekly novelty decay chart (W40–W47, ± 95% CI), cumulative lift by city (± 95% CI), and ITT scorecard table |
| **Data & Qs** | **M3**, **M1**, **Bonus** | Three sub-views: **12 Questions (M3)** card grid, **Data Quality (M1)** KPI strip + audit table + city spellings chart, and **Forecast & Halo (+30)** 4-week night demand forecast (W48–W51, 80%/95% PI + no-promo floor), day-order halo check bar chart & city summary table |
| **Ask the Data** | **Bonus Chat** | Framed chat window with circular thinking indicator and live token-by-token streaming powered by `st.secrets["GROQ_API_KEY"]` (`qwen/qwen3.8-27b`), with automatic grounded local fallback if unavailable |
| **Memo** | **M6**, **M7** | Side-by-side 1-page CFO decision memo (decision, 3 pieces of evidence, key risks) and AI judgment log (where AI helped, verification checks, mistakes caught) |

## Run Locally
Create `.streamlit/secrets.toml` (gitignored):
```toml
GROQ_API_KEY = "gsk_your_groq_key"
```
Then launch:
```powershell
.venv\Scripts\activate
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push to a public GitHub repo (`data/` and `.streamlit/secrets.toml` stay gitignored).
2. Connect on [share.streamlit.io](https://share.streamlit.io) with main file `app.py`.
3. Add `GROQ_API_KEY = "gsk_your_groq_key"` in **App Settings → Secrets**.
4. The dataset zip auto-downloads and caches on first boot.
