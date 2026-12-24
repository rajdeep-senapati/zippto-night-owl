# Zippto Night Owl — Executive Analytics Dashboard

**India AI Open · Round 2 · Data Analyst (Build)**

An executive, responsive Bento-style Streamlit dashboard evaluating Zippto's midnight-to-4:00 AM IST delivery launch (28 Sep – 22 Nov 2026) across **4 cities**, **16 night-enabled stores**, and **42,000 experiment users**.

## Headline Decision
**Stop free delivery on all night orders (no minimum order)** and focus full midnight-to-4 AM hours on **Bengaluru** (−₹1.77/order) and **Mumbai** (−₹9.41/order). Optimize store hours (e.g., trim 03:00–04:00 AM, only 3.3 ord/store-hr) and test an INR 499–599 minimum order value in **Gurugram** (−₹50.65/order) and **Hyderabad** (−₹52.14/order).

## Dashboard Pages
| Page | Rubric Area | Highlights |
| --- | --- | --- |
| **Overview** | **M5** (12 pts) | Mint hero KPI card, Night vs Day margin cards, rounded violet weekly bar, city revenue donut, stacked pastel city deck, compact store/city/hour drill-down |
| **Economics** | **M2** (18 pts) | Margin bridge waterfalls, hourly demand vs margin curve, city break-even, interactive turnaround simulator, store-night heatmap & refund sensitivity |
| **Experiment** | **M4** (20 pts) | Randomization checks (SRM, city, pre-launch, 100% fee compliance), W40–W47 novelty decay, city lift, ITT scorecard & uncertainty caveats |
| **Data & Qs** | **M3** (20 pts), **M1** (12 pts), **Bonus** (+30) | Official Q1–Q12 table + SQL + CSV export, cleaning audit table, city variants, causal halo check & 4-week night demand forecast |
| **Ask the Data** | **Bonus Chat** | Clean framed chat window powered silently by `st.secrets["GROQ_API_KEY"]` (`qwen/qwen3.8-27b`) |
| **Memo** | **M6** (10 pts), **M7** (8 pts) | Scannable 1-page CFO decision memo (+ PDF download) & honest AI judgment log |

## Run Locally
Create `.streamlit/secrets.toml` (already gitignored):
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
