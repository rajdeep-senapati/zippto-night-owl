# Zippto Night Owl — Executive Analytics Dashboard

**India AI Open · Round 2 · Data Analyst (Build)**

An executive Streamlit dashboard evaluating Zippto's midnight-to-4:00 AM IST delivery launch (28 Sep – 22 Nov 2026) across **4 cities**, **16 night-enabled stores**, and **42,000 experiment users** (340,249 raw order rows → 316,981 cleaned delivered orders; 173,726 since launch).

[Live dashboard](https://zippto-night-owl-live.streamlit.app/) · [CFO memo](report/Zippto%20Night%20Owl%20-%20CFO%20Memo.pdf)

## Recommendation
Restore the full ₹25 night delivery fee in stages with a randomized holdout. Free delivery increased night orders per assigned user by 14.85% but reduced contribution before fixed costs by ₹12.48 per user. Final-week lift was −0.03% (95% CI −7.50% to +7.44%). Keep full hours in Bengaluru and Mumbai during the test. In Gurugram and Hyderabad, review late-hour costs and shorten hours only if savings exceed lost contribution.

### Minimum order decision

In Gurugram and Hyderabad, a ₹199 minimum affects 4.11% and 4.70% of paid night orders respectively. The simulation suggests only 0.24–0.48% more pre-store contribution. At ₹499, 64.44% and 61.64% are affected and about 49% of affected orders must top up to preserve contribution. Prioritize fee restoration. Only consider ₹199 as a separate test. The notebook models affected orders either topping up exactly to the minimum or dropping out, with fixed store costs unchanged. These are scenarios, not observed customer responses. Compare ₹199 against no minimum at the same fee and monitor contribution per scheduled store-night and retention.

Free delivery increased short-interval repeats, but the potential splitting proxy was inconclusive (p = 0.3023). The share below ₹299 was 21.35% paid and 21.21% free. These patterns do not establish misuse.

## Reading the dashboard

[Analysis notebook](notebooks/analysis.ipynb) · Run from the project root or notebooks directory with the project environment selected.

The Economics chart compares the observed ₹6.32 lakh loss with modeled losses of ₹3.68 lakh at ₹25 and ₹8.92 lakh with free delivery. Each estimate scales the corresponding randomized arm to 42,000 users over eight weeks with unchanged overhead.

Four rolling one-week tests gave mean absolute errors of 55 orders for last week and 88 for damped trend. The selected baseline projects 3,538 night orders per week, or 14,152 across W48–W51. Four checks give limited evidence about longer horizons.

Overview filters apply to the selected orders and the city → store → order drill-down. Economics covers the full launch window. Experiment uses everyone assigned, including customers with no orders. The twelve answers have fixed scopes from the brief. Ask the Data opens with the launch population.

Contribution equals 22% of (GMV − discount) plus delivery fee, less rider cost, ₹7 packaging and allocated store cost. Refunds reduce net GMV and enter the refund rate. Each enabled store incurs ₹2,300 per night. Split it over that store’s night orders before filtering. Pool idle costs within city and week, then city if necessary. Allocated costs are not necessarily avoidable.

The experiment uses Welch tests for per-user outcomes. AOV uses a ratio of totals with customer-level delta-method uncertainty. Weekly and city lift intervals account for variation in both arms. Active-buyer frequency and daytime behavior by night usage are descriptive. Weekly comparisons do not prove novelty caused the decline.

## AI judgment
AI assisted with cleaning, charts and statistical code. A direct refund join missed every refund. Removing the trailing -R matched all 10,005. The regression checks compare the Pandas answers against previously verified results; they do not independently validate cleaning.

## Dashboard Pages
| Page | Rubric Area | Implemented Features |
| --- | --- | --- |
| **Overview** | **M5** | Mint Net GMV hero card, Day vs Night margin cards, weekly night orders bar chart, city revenue split donut, stacked pastel city margin deck, and key signals panel — all powered by the global **Filters** popover (Period, City, Hour Band, Week, Experiment Group) |
| **Economics** | **M2** | 4 KPI cards, Night & Day margin bridge waterfalls, hourly demand vs pre-store margin curve, and actual vs break-even orders per store-night chart |
| **Experiment** | **M4** | SRM, lift & margin-loss KPI cards, weekly novelty decay chart (W40–W47, ± 95% CI), cumulative lift by city (± 95% CI), and ITT scorecard table |
| **Data & Qs** | **M3**, **M1**, **Bonus** | Three sub-views: **12 Questions (M3)** card grid, **Data Quality (M1)** KPI strip + audit table + city spellings chart, and **Forecast & Halo (+30)** 4-week night demand forecast (W48–W51, 80%/95% PI + paid scenario), day-order halo check bar chart & city summary table |
| **Ask the Data** | **Bonus Chat** | Framed chat window with circular thinking indicator and live token-by-token streaming powered by `st.secrets["GROQ_API_KEY"]` (`qwen/qwen3.8-27b`), with a notice and a local answer based on the dataset when Groq is unavailable or rate-limited |
| **Memo** | **M6**, **M7** | Side-by-side 1-page CFO decision memo (decision, 3 pieces of evidence, key risks) and AI judgment log (where AI helped, verification checks, mistakes caught) |

## Run Locally
For optional online chat, create `.streamlit/secrets.toml` (gitignored):
```toml
GROQ_API_KEY = "gsk_your_groq_key"
```
From the project root with Python 3.11 or 3.12, run the following commands. The first run downloads the dataset unless the extracted files are in `data/`.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python verify_answers.py
python test_dashboard.py
python -m streamlit run app.py
```

Running `verify_answers.py` checks all twelve Pandas results against v1.1 regression values. Answers and Pandas calculations are available in the notebook and dashboard.

The dashboard smoke test runs directly with Python. To run the same test with pytest instead, use these optional commands.

```powershell
python -m pip install pytest
python -m pytest test_dashboard.py -v
```

## Deploy to Streamlit Community Cloud
1. Push to a public GitHub repo (`data/` and `.streamlit/secrets.toml` stay gitignored).
2. Connect on [share.streamlit.io](https://share.streamlit.io) with main file `app.py`.
3. For optional online chat, add `GROQ_API_KEY = "gsk_your_groq_key"` in **App Settings → Secrets**.
4. The dataset zip auto-downloads and caches on first boot.
