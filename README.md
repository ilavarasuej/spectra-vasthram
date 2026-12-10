# Project SPECTRA · Vasthram EDA

**The full spectrum of customer intelligence with Agentic AI.** *Every customer has a colour. We see them all.*

Capstone project (SMP IIM Indore, Batch 06, Group 1). This repository holds the **synthetic dataset**, the **exploratory data analysis (EDA)** and an **interactive dashboard** for Vasthram, a hypothetical South Indian fashion and lifestyle retailer with **30 stores and an online channel** (app, website, WhatsApp), about **4 lakh customers** in Tamil Nadu, Karnataka, Telangana, Andhra Pradesh and Kerala, and **₹153 crore** of yearly revenue.

![Dashboard](docs/images/dashboard.png)

## What's inside

| Path | What it is |
|---|---|
| `data/` | 7 CSV files: 40,000 customers, 30 stores, 276 products, 128k orders, 235k order lines, monthly stock by store and category, festival calendar |
| `notebooks/01_spectra_eda.ipynb` | The EDA: sales, location, customers, buying behaviour by age group, behaviour patterns (RFM, cohorts), festivals and baskets, inventory, key insights |
| `dashboard/index.html` | Interactive dashboard with filters for period, state, age group and channel |
| `src/spectra/` | Python package: `generate.py` (dataset), `dashboard.py` (dashboard), `load.py`, `config.py` |
| `tests/` | Data integrity checks (keys, scope, revenue calibration) |

The data is a **40,000-customer sample** covering **October 2023 to November 2026**. Multiply rupee totals and counts by **10** for the full business; averages, shares and rates are unaffected.

## Quick start

```bash
git clone <your-repo-url> && cd spectra-vasthram-eda
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

make test        # data checks
make data        # regenerate data/ (seeded: identical every run)
make eda         # re-run the notebook (also rebuilds the dashboard)
make dashboard   # rebuild dashboard/index.html only
```

Without `make`: set `PYTHONPATH=src` and run `python -m spectra.generate`, `python -m spectra.dashboard` (add `--offline` for a version that works without internet), `python -m pytest`.

**View the dashboard:** open `dashboard/index.html` in a browser. To host it, enable **GitHub Pages** (Settings → Pages → deploy from branch `main`, folder `/` ) and open `https://<user>.github.io/<repo>/dashboard/`.

## Key insights

| # | Insight | What SPECTRA does about it |
|---|---|---|
| 1 | Revenue **₹152.5 crore, +14%** a year; online share up from **43% to 48%** | Plan for omnichannel; personalise online journeys first |
| 2 | **Tamil Nadu + Karnataka = 56%** of revenue; **78% of Tier 3 orders are online** | Use Tier 3 online demand to decide where to grow |
| 3 | Standard stores earn **~30% more per sq ft** than flagships | Store format and space decisions backed by data |
| 4 | Each state peaks at **its own festival** (Onam, Dasara, Pongal/Sankranti, Diwali) | State-specific campaign and stock calendars |
| 5 | **35-44** bring **33%** of revenue; **18-24** are 17% of customers but **9%** of revenue | Age-aware segments, offers and creative |
| 6 | AOV rises from **₹1,900 (18-24)** to **₹5,600 (55+)**; young buy on the app, 55+ in store and on WhatsApp | Right channel per segment |
| 7 | **69%** of customers prefer a regional language | Content in Tamil, Telugu, Kannada, Malayalam and English |
| 8 | **Top 20%** of buyers bring **57%** of revenue; store + online buyers are worth **~2.8x** | Protect high-value and omnichannel customers first |
| 9 | Only **44%** of registered customers bought in the last 12 months; **1 in 4** never bought | Win-back and activation journeys |
| 10 | Festival baskets are **bigger** (2.1 items vs 1.7) and ethnic-led, with clear product pairs | Festival bundles |
| 11 | Stock planned on **last year's calendar** runs out when festivals move month (Oct 2025, Nov 2026) and leaves excess after | Forecast demand by product, state and festival date |

| Sales trend | Category mix and channel by age | Stock-outs follow festival shifts |
|---|---|---|
| ![](docs/images/sales_trend.png) | ![](docs/images/age_behaviour.png) | ![](docs/images/inventory.png) |

## Data dictionary

| File | Rows | Columns |
|---|---|---|
| `customers.csv` | 40,000 | customer_id, first_name, last_name, gender, age, age_group (18-24 … 55+), state, city, city_tier (1-3), pin_code, preferred_language, home_store_id (blank = no store in the city), signup_date, orders_before_oct2023, acquisition_channel, loyalty_member, consent_whatsapp / sms / email / push |
| `stores.csv` | 30 | store_id, store_name, city, state, city_tier, store_format (Flagship / Standard / Express), size_sqft, opened_date, monthly_rent_inr |
| `products.csv` | 276 | product_id, product_name, category (12), gender_target, regional_state, mrp_inr, cost_inr, return_rate_online |
| `orders.csv` | 128,432 | order_id, customer_id, order_date, order_hour, channel (Store / Online), sub_channel (Store / App / Website / WhatsApp), store_id, state, city, payment_mode, n_items, gross_value_inr, discount_inr, net_value_inr, order_status (Completed / Returned / Cancelled), festival_window |
| `order_items.csv` | 235,119 | order_id, product_id, category, quantity, mrp_inr, discount_pct, line_net_inr, line_cost_inr |
| `inventory_monthly.csv` | 12,504 | month, store_id, category, planned_stock_units (same month last year × 1.2), reorder_point_units, demand_units, short_units, stockout_days, excess_units |
| `festival_calendar.csv` | 61 | festival, date, state, multiplier |

Revenue figures use **Completed** orders; "last 12 months" means December 2025 to November 2026.

## How the data is generated

`src/spectra/generate.py` simulates each customer month by month: purchase rates and drop-out by age group and city tier, state festival calendars (Pongal, Sankranti, Ugadi, Tamil New Year, Vishu, Onam, Dasara, Diwali, Christmas), end-of-season sales, a rising online share, age-based category and channel preferences, regional products, discounts, returns, store openings, and a stock plan that copies last year's calendar. It is seeded (`--seed`, default 2026) and calibrated so the last 12 months scale to about ₹153 crore.

*All data is synthetic and was created for teaching. Vasthram is not a real company.*
