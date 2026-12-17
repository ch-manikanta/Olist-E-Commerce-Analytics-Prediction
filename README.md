# Olist E-Commerce Analytics & Prediction

A portfolio-grade, single-file Streamlit application for the Olist Brazilian
E-Commerce dataset: data validation, cleaning (with a full audit log),
analytical tables, statistical testing, customer segmentation, a late-delivery
prediction model with explainability, and a business-insights dashboard.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit (Python-only, no HTML/JS/React) |
| Backend / data processing | Pandas, NumPy |
| Statistics | SciPy (Mann-Whitney U, Kruskal-Wallis, Spearman) |
| Machine learning | scikit-learn (Logistic Regression, Gradient Boosting) |
| Explainability | SHAP |
| Charts | Plotly |
| Language | Python 3.10+ |

Everything — data loading, cleaning, feature engineering, statistics, model
training, and the dashboard UI — lives in **one file: `app.py`**, organized
into clearly commented sections and cached with `st.cache_data` /
`st.cache_resource` so the heavy work (cleaning ~850k rows, training two
models, computing SHAP values) only runs once per session, not on every
click/filter change.

## Dataset

**Olist Brazilian E-Commerce Public Dataset** (Kaggle):
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

~100k orders placed on the Olist marketplace between 2016 and 2018, across
9 relational CSV files (orders, order items, payments, reviews, customers,
sellers, products, category translations, geolocation).

## Project structure

```
.
├── app.py                     # the entire application (single file)
├── requirements.txt
├── README.md
├── data/
│   └── raw/                   # place the 9 Kaggle CSVs here (see below)
└── processed/                 # auto-generated on first run — see "Outputs"
```

## Setup & installation

1. **Get the data.** Download the dataset from the Kaggle link above and
   unzip it. You should have 9 CSV files.
2. **Place the files** in `data/raw/` next to `app.py`, using their
   **original Kaggle filenames**:

   ```
   data/raw/olist_orders_dataset.csv
   data/raw/olist_order_items_dataset.csv
   data/raw/olist_order_payments_dataset.csv
   data/raw/olist_order_reviews_dataset.csv
   data/raw/olist_customers_dataset.csv
   data/raw/olist_sellers_dataset.csv
   data/raw/olist_products_dataset.csv
   data/raw/product_category_name_translation.csv
   data/raw/olist_geolocation_dataset.csv
   ```

   If a file is missing, the app will tell you exactly which one on
   startup instead of crashing.

3. **Install dependencies** (a virtual environment is recommended):

   ```bash
   python3 -m venv venv
   source venv/bin/activate          # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## How to run

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

**First run will take roughly 1–2 minutes** — it validates and cleans all
9 raw tables, builds the analytical tables, runs the statistical tests,
and trains + explains (SHAP) two prediction models. Everything is cached
after that, so switching pages and filters afterward is instant. Reloading
the app in a new session re-uses Streamlit's cache as long as the process
stays warm; a fresh `streamlit run` / restarted server re-runs the pipeline
once (still ~1–2 minutes) and then caches again.

## What's inside the app

**Global sidebar filters** — date range, customer state, product category,
order status — with a visible "active filters" summary line and a one-click
**Reset** button. Filters apply consistently across the order-level and
item-level views.

**Ten dashboard pages:**

1. **Executive Overview** — KPI cards (orders, customers, sellers, revenue,
   AOV, on-time delivery %, avg review score, repeat customer %) + a
   revenue/orders trend chart.
2. **Revenue / Customers / Sellers / Products** — tabbed breakdowns by
   state, customer order-count distribution, top sellers colored by late
   rate, and top categories by revenue.
3. **Delivery & Operations** — delivery time and late-rate by state, plus
   the delivery-time distribution.
4. **Customer Experience** — review score vs. delivery performance.
5. **Geography** — ranked state/city bar charts (deliberately simple, not
   a GPS map).
6. **Customer Segmentation (RFM)** — adapted for this dataset's very low
   (~3%) repeat-purchase rate: Frequency is treated as a binary
   repeat-vs-one-time flag rather than a misleading 5-bin quintile.
7. **Prediction, Model Performance & Explainability** — late-delivery
   classifier (Logistic Regression vs. Gradient Boosting), a threshold
   slider to explore the precision/recall trade-off live, ROC/PR curves,
   SHAP-based and coefficient-based explainability, and a **what-if
   simulator** clearly labeled "model-based scenario, not causal proof."
8. **Business Insights** — 7 data-backed findings, each with evidence,
   business meaning, and a suggested next step, computed live from the
   current dataset (not hardcoded text).
9. **Data Explorer** — search, filter, sort, pick columns, and download
   the order-level table as CSV.
   (**9b. Chart Explorer** — pick any two columns and the app recommends
   a chart type, blocking combinations that wouldn't render meaningfully,
   e.g. a high-cardinality categorical column.)
10. **Methodology & Limitations** — write-up of every modeling and
    cleaning choice, the full cleaning log (downloadable), and raw-vs-
    cleaned row counts.

Every major chart is followed by a short **Observation / Interpretation /
Business relevance / Suggested action** note.

## Data cleaning approach

Raw files are **never modified**. Every non-trivial cleaning decision —
missing timestamps, orphan-key checks, a data-entry artifact in
`payment_installments`, duplicated `review_id`s, an incomplete category
translation table, geolocation deduplication, etc. — is logged with the
affected row count and the business reasoning behind the treatment. The
full log is visible and downloadable from the Methodology page.

Item-level and payment-level rows are aggregated to **one row per order
before any join**, so revenue is never double-counted; `customer_id`
(an order-scoped surrogate) and `customer_unique_id` (the real person)
are kept distinct throughout.

## Statistics

Mann-Whitney U and Kruskal-Wallis tests (non-parametric, appropriate for
the non-normal review-score distribution) assess the relationship between
delivery lateness and review score. Both p-value **and** an effect size
(rank-biserial correlation / eta-squared) are reported, so statistical
significance is never presented as if it were the same thing as practical
importance.

## Prediction model

- **Target:** late delivery (`delivered_customer_date > estimated_delivery_date`),
  evaluated only on orders that were actually delivered.
- **Features:** only information available at order-purchase time (item
  count, price, freight, estimated delivery window, payment-approval lag,
  installments, purchase day/hour/month, customer state) — nothing derived
  from the delivery outcome itself.
- **Split:** time-based (train on the earliest 80% of orders by purchase
  date, test on the most recent 20%) — no random shuffling, to mirror real
  deployment and avoid look-ahead leakage.
- **Models compared:** Logistic Regression vs. Gradient Boosting, reported
  with precision, recall, F1, ROC-AUC, PR-AUC, and a confusion matrix.
  PR-AUC is emphasized over ROC-AUC because the late-delivery class is a
  minority (~8%) of delivered orders.
- **Explainability:** SHAP values for the Gradient Boosting model,
  standardized coefficients for Logistic Regression. All results are
  described as statistical associations, never as causal claims.

## Outputs (`processed/`)

On first successful run, the app writes the following to `processed/` so
they can be reused by other tools (e.g. a separately generated report),
without needing to re-run the pipeline:

- `cleaning_log.csv`, `raw_vs_clean_counts.csv`
- `order_level_table.csv`, `customer_level_table.csv`,
  `seller_level_table.csv`, `product_level_table.csv`
- `customer_rfm.csv` (segment assignments)
- `kpi_summary.json`
- `business_insights.json`
- `model_metrics.json`

Delete `processed/.saved_marker` if you want the app to overwrite these
files on the next run (e.g. after the raw data changes).

## Known limitations

- Repeat-purchase rate is low (~3%), which constrains classic RFM/
  retention analysis — flagged explicitly on the Segmentation page rather
  than papered over.
- Free-text review comments are majority-missing and are not used for any
  NLP/sentiment modeling.
- Geolocation is aggregated to zip-code-prefix (not exact address); the
  Geography page uses simple ranked bar charts, not a GPS-precision map.
- The late-delivery model's positive class is rare (~8% of delivered
  orders), which caps precision and recall simultaneously at the default
  0.5 threshold — use the in-app threshold slider to match your own
  false-positive/false-negative cost trade-off.
- All findings describe the 2016–2018 Olist marketplace and may not
  generalize to other periods or platforms.
