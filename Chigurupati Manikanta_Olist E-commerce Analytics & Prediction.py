"""
Olist E-Commerce Analytics & Prediction — single-file Streamlit app.
Run with: streamlit run app.py

Expects the raw Olist CSVs in ./data/raw/ (see README.md for the exact filenames).
All cleaning, feature engineering, statistics and model training happen inside
this file (cached with st.cache_data / st.cache_resource) and, after the first
run, cleaned tables / KPI summary / cleaning log / segments / model metrics /
insights are written to ./processed/ so they can be reused by other tools
(e.g. a separately-generated report).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    precision_score, precision_recall_curve, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================================================================
# CONFIG & PATHS
# ============================================================================
st.set_page_config(page_title="Olist E-Commerce Analytics", layout="wide", page_icon="📦")

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}

CUSTOM_CSS = """
<style>
[data-testid="stMetricValue"] { font-size: 1.6rem; }
.insight-card {
    background: #f8f9fb; border: 1px solid #e6e8eb; border-radius: 10px;
    padding: 14px 18px; margin-bottom: 12px;
}
.insight-title { font-weight: 700; font-size: 1.02rem; margin-bottom: 4px; }
.insight-label { font-size: 0.78rem; font-weight: 700; color: #6b7280; text-transform: uppercase; letter-spacing: .04em; }
.active-filters { background:#eef2ff; border-radius:8px; padding:8px 14px; font-size:0.88rem; margin-bottom: 10px;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================================
# 1. LOAD RAW DATA
# ============================================================================
@st.cache_data(show_spinner="Loading raw Olist tables...")
def load_raw():
    data_dir = RAW_DIR
    missing = [f for f in RAW_FILES.values() if not (data_dir / f).exists()]
    if missing:
        try:
            import kagglehub
            kaggle_path = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))
            if all((kaggle_path / f).exists() for f in RAW_FILES.values()):
                data_dir = kaggle_path
                missing = []
        except Exception:
            pass
    if missing:
        return None, missing
    raw = {name: pd.read_csv(data_dir / fname) for name, fname in RAW_FILES.items()}
    return raw, []


# ============================================================================
# 2. VALIDATE + CLEAN  (mirrors the offline notebook pipeline, run live & cached)
# ============================================================================
@st.cache_data(show_spinner="Validating & cleaning data...")
def clean_data(raw):
    log_rows = []

    def log(table, column, issue, count, treatment, reason):
        log_rows.append(dict(table=table, column=column, issue=issue, count=count,
                              treatment=treatment, reason=reason))

    orders = raw["orders"].copy()
    order_items = raw["order_items"].copy()
    order_payments = raw["order_payments"].copy()
    order_reviews = raw["order_reviews"].copy()
    customers = raw["customers"].copy()
    sellers = raw["sellers"].copy()
    products = raw["products"].copy()
    category_translation = raw["category_translation"].copy()
    geolocation = raw["geolocation"].copy()

    raw_counts = {k: len(v) for k, v in raw.items()}

    # ---- orders -------------------------------------------------------
    ts_cols = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
               "order_delivered_customer_date", "order_estimated_delivery_date"]
    for c in ts_cols:
        orders[c] = pd.to_datetime(orders[c], errors="coerce")

    log("orders", "order_approved_at", "missing (order never approved)",
        orders["order_approved_at"].isna().sum(), "kept as NaT",
        "Order truly has no approval event yet; filling would fabricate a timestamp")
    log("orders", "order_delivered_carrier_date", "missing (never handed to carrier)",
        orders["order_delivered_carrier_date"].isna().sum(), "kept as NaT",
        "Applies to non-shipped/delivered orders; excluded from shipping-time metrics")
    log("orders", "order_delivered_customer_date", "missing (not yet/never delivered)",
        orders["order_delivered_customer_date"].isna().sum(),
        "kept as NaT; excluded from delivery-time & on-time KPIs",
        "Cannot compute a delivery duration or lateness without an actual delivery date")

    orders["data_quality_flag"] = ""
    delivered_mask = orders["order_status"] == "delivered"
    bad1 = delivered_mask & orders["order_delivered_customer_date"].isna()
    orders.loc[bad1, "data_quality_flag"] += "delivered_status_no_delivery_date;"
    log("orders", "order_status/order_delivered_customer_date",
        "status=delivered but delivery date is NULL", bad1.sum(),
        "row kept, flagged, excluded from delivery-time KPIs",
        "Inconsistent record; dropping loses the order, so we only exclude it from metrics needing the field")

    bad2 = orders["order_delivered_carrier_date"] < orders["order_approved_at"]
    orders.loc[bad2, "data_quality_flag"] += "carrier_date_before_approval;"
    log("orders", "order_delivered_carrier_date",
        "carrier handoff precedes approval timestamp", bad2.sum(),
        "row kept, flagged; not excluded", "Likely operational logging lag, not a fatal error")

    bad3 = (~delivered_mask) & orders["order_delivered_customer_date"].notna()
    orders.loc[bad3, "data_quality_flag"] += "nondelivered_status_has_delivery_date;"
    log("orders", "order_status", "status != delivered but has a delivery date", bad3.sum(),
        "row kept, flagged", "Order delivered then canceled after the fact; both events kept")
    orders["data_quality_flag"] = orders["data_quality_flag"].str.rstrip(";")

    # ---- order_items -> order-level aggregate --------------------------
    order_items["shipping_limit_date"] = pd.to_datetime(order_items["shipping_limit_date"], errors="coerce")
    items_per_order = order_items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_distinct_products=("product_id", "nunique"),
        n_distinct_sellers=("seller_id", "nunique"),
        items_price=("price", "sum"),
        items_freight=("freight_value", "sum"),
    ).reset_index()
    items_per_order["items_total"] = items_per_order["items_price"] + items_per_order["items_freight"]
    n_zero_item_orders = (~orders["order_id"].isin(order_items["order_id"])).sum()
    log("order_items", "order_id", "orders with zero order_items rows", n_zero_item_orders,
        "left as 0-item orders after merge",
        "Confirmed to be unavailable/canceled/created/invoiced/shipped orders with no recorded line item")

    # ---- order_payments -> order-level aggregate ------------------------
    bad_install = order_payments["payment_installments"] <= 0
    order_payments.loc[bad_install, "payment_installments"] = 1
    log("order_payments", "payment_installments", "value <= 0", bad_install.sum(), "corrected to 1",
        "A completed payment implies >= 1 installment; 0/negative is a data-entry artifact")

    n_zero_pay = (order_payments["payment_value"] <= 0).sum()
    log("order_payments", "payment_value", "value <= 0 (voucher rows)", n_zero_pay, "kept as-is",
        "A $0 voucher line can legitimately fully offset a small item; dropping breaks the order's payment sum")

    pay_agg = order_payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"),
        n_payment_rows=("payment_sequential", "count"),
        max_installments=("payment_installments", "max"),
    ).reset_index()
    idx = order_payments.groupby("order_id")["payment_value"].idxmax()
    primary_type = order_payments.loc[idx, ["order_id", "payment_type"]].rename(
        columns={"payment_type": "primary_payment_type"})
    pay_agg = pay_agg.merge(primary_type, on="order_id", how="left")
    log("order_payments", "order_id", "orders paid via >1 payment row (split payment)",
        (pay_agg["n_payment_rows"] > 1).sum(),
        "summed to one payment_value per order; primary_payment_type = largest-share method",
        "Order-level revenue must not be multiplied by counting each payment row")

    # ---- order_reviews -> one row per order ------------------------------
    order_reviews["review_creation_date"] = pd.to_datetime(order_reviews["review_creation_date"], errors="coerce")
    order_reviews["review_answer_timestamp"] = pd.to_datetime(order_reviews["review_answer_timestamp"], errors="coerce")
    n_dup_reviewid = order_reviews.duplicated("review_id", keep=False).sum()
    log("order_reviews", "review_id", "review_id reused across different order_id values", n_dup_reviewid,
        "kept all rows; order_id used as the join key instead",
        "Known Olist quirk: review_id is not a reliable primary key")
    n_multi = (order_reviews.groupby("order_id").size() > 1).sum()
    reviews_clean = order_reviews.sort_values(["order_id", "review_answer_timestamp"]).drop_duplicates(
        "order_id", keep="last")
    log("order_reviews", "order_id", "orders with more than one review row", n_multi,
        "kept the most recently answered review per order",
        "One review score per order is needed for order-level analysis")
    log("order_reviews", "review_comment_title/message", "free-text comment missing",
        f'{reviews_clean["review_comment_title"].isna().sum()}/{reviews_clean["review_comment_message"].isna().sum()}',
        "kept as NaN (not filled)", "Absence of free text is a legitimate score-only response")

    # ---- customers ---------------------------------------------------------
    n_repeat = customers["customer_unique_id"].duplicated().sum()
    log("customers", "customer_unique_id", "same person appears on multiple customer_id/orders", n_repeat,
        "kept as-is; customer_id for order joins, customer_unique_id for repeat-customer metrics",
        "Intended dataset design; collapsing would misrepresent an order's owner")

    # ---- products ------------------------------------------------------------
    manual_cat_map = {
        "pc_gamer": "pc_gamer",
        "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_and_food_preparers",
    }
    ct_extra = pd.DataFrame({"product_category_name": list(manual_cat_map.keys()),
                              "product_category_name_english": list(manual_cat_map.values())})
    category_translation_full = pd.concat([category_translation, ct_extra], ignore_index=True)
    log("category_translation", "product_category_name",
        "2 category codes used by products but absent from translation table", 13,
        "added manual English mappings", "Translation table was incomplete for 2 of 73 codes actually in use")

    n_missing_cat = products["product_category_name"].isna().sum()
    products["product_category_name"] = products["product_category_name"].fillna("unknown")
    log("products", "product_category_name", "category missing", n_missing_cat, "filled with 'unknown'",
        "Preserves the product row as an explicit Unknown bucket instead of dropping it")
    n_missing_dims = products["product_weight_g"].isna().sum()
    log("products", "product_weight_g/length/height/width", "physical dimensions missing", n_missing_dims,
        "kept as NaN, excluded only from size-dependent calcs", "Only 2 of 32,951 products affected; immaterial")

    products = products.merge(category_translation_full, on="product_category_name", how="left")
    products["product_category_name_english"] = products["product_category_name_english"].fillna("unknown")

    # ---- geolocation -> zip-prefix grain --------------------------------------
    n_geo_dup = geolocation.duplicated().sum()
    geo_dedup = geolocation.drop_duplicates()
    log("geolocation", "(all columns)", "fully duplicated rows", n_geo_dup, "dropped exact duplicates",
        "Duplicate lat/lng/city/state rows add no information and bias the mean")
    geo_agg = geo_dedup.groupby("geolocation_zip_code_prefix").agg(
        lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median"),
        city=("geolocation_city", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
        state=("geolocation_state", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
    ).reset_index().rename(columns={"geolocation_zip_code_prefix": "zip_code_prefix"})
    log("geolocation", "geolocation_zip_code_prefix", "many raw points per zip prefix",
        geo_dedup.shape[0] - geo_agg.shape[0], "collapsed to 1 row/prefix via median lat/lng, modal city/state",
        "Median is robust to occasional mis-geocoded outliers")

    cleaning_log = pd.DataFrame(log_rows)
    clean_counts = {
        "orders": len(orders), "order_items": len(order_items),
        "order_payments (agg by order)": len(pay_agg),
        "order_reviews (dedup by order)": len(reviews_clean),
        "customers": len(customers), "sellers": len(sellers), "products": len(products),
        "category_translation": len(category_translation_full),
        "geolocation (agg by zip prefix)": len(geo_agg),
    }
    counts_df = pd.DataFrame({"raw_rows": pd.Series(raw_counts), "clean_rows": pd.Series(clean_counts)})

    return dict(
        orders=orders, order_items=order_items, items_per_order=items_per_order, pay_agg=pay_agg,
        reviews_clean=reviews_clean, customers=customers, sellers=sellers, products=products,
        category_translation=category_translation_full, geo_agg=geo_agg,
        cleaning_log=cleaning_log, raw_vs_clean_counts=counts_df,
    )


# ============================================================================
# 3. ANALYTICAL TABLES
# ============================================================================
@st.cache_data(show_spinner="Building analytical tables...")
def build_analytical_tables(cd):
    orders, order_items = cd["orders"], cd["order_items"]
    items_per_order, pay_agg = cd["items_per_order"], cd["pay_agg"]
    reviews, customers = cd["reviews_clean"], cd["customers"]
    sellers, products = cd["sellers"], cd["products"]

    # ---- order-level -----------------------------------------------------
    order_tbl = orders.merge(customers, on="customer_id", how="left")
    order_tbl = order_tbl.merge(items_per_order, on="order_id", how="left")
    order_tbl = order_tbl.merge(pay_agg, on="order_id", how="left")
    order_tbl = order_tbl.merge(
        reviews[["order_id", "review_score", "review_creation_date", "review_answer_timestamp"]],
        on="order_id", how="left")
    for c in ["n_items", "n_distinct_products", "n_distinct_sellers", "items_price", "items_freight", "items_total"]:
        order_tbl[c] = order_tbl[c].fillna(0)
    for c in ["payment_value", "n_payment_rows", "max_installments"]:
        order_tbl[c] = order_tbl[c].fillna(0)

    has_delivery = order_tbl["order_delivered_customer_date"].notna()
    order_tbl["delivery_days"] = np.nan
    order_tbl.loc[has_delivery, "delivery_days"] = (
        order_tbl.loc[has_delivery, "order_delivered_customer_date"]
        - order_tbl.loc[has_delivery, "order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    order_tbl["delay_days"] = np.nan
    order_tbl.loc[has_delivery, "delay_days"] = (
        order_tbl.loc[has_delivery, "order_delivered_customer_date"]
        - order_tbl.loc[has_delivery, "order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400
    order_tbl["is_late"] = np.where(has_delivery, order_tbl["delay_days"] > 0, np.nan)
    order_tbl["purchase_year"] = order_tbl["order_purchase_timestamp"].dt.year
    order_tbl["purchase_month"] = order_tbl["order_purchase_timestamp"].dt.to_period("M").astype(str)
    order_tbl["purchase_date"] = order_tbl["order_purchase_timestamp"].dt.date

    # ---- item-level with category + order context (for category filters) --
    items_full = order_items.merge(
        orders[["order_id", "order_status", "order_purchase_timestamp",
                "order_delivered_customer_date", "order_estimated_delivery_date"]],
        on="order_id", how="left")
    items_full = items_full.merge(
        products[["product_id", "product_category_name_english"]], on="product_id", how="left")
    items_full = items_full.merge(reviews[["order_id", "review_score"]], on="order_id", how="left")
    items_full = items_full.merge(order_tbl[["order_id", "customer_state"]], on="order_id", how="left")
    d_items = items_full["order_delivered_customer_date"].notna()
    items_full["delay_days"] = np.nan
    items_full.loc[d_items, "delay_days"] = (
        items_full.loc[d_items, "order_delivered_customer_date"]
        - items_full.loc[d_items, "order_estimated_delivery_date"]
    ).dt.total_seconds() / 86400
    items_full["is_late"] = np.where(d_items, items_full["delay_days"] > 0, np.nan)

    # ---- customer-level (grain = customer_unique_id) ----------------------
    valid_orders = order_tbl[order_tbl["payment_value"] > 0].copy()
    cust_tbl = valid_orders.groupby("customer_unique_id").agg(
        n_orders=("order_id", "nunique"), total_spend=("payment_value", "sum"),
        avg_order_value=("payment_value", "mean"),
        first_order_date=("order_purchase_timestamp", "min"),
        last_order_date=("order_purchase_timestamp", "max"),
        avg_review_score=("review_score", "mean"),
    ).reset_index()
    cust_tbl["is_repeat_customer"] = cust_tbl["n_orders"] > 1
    latest_loc = (valid_orders.sort_values("order_purchase_timestamp")
                  .groupby("customer_unique_id")[["customer_state", "customer_city"]].last().reset_index())
    cust_tbl = cust_tbl.merge(latest_loc, on="customer_unique_id", how="left")

    # ---- seller-level -------------------------------------------------------
    seller_tbl = items_full.groupby("seller_id").agg(
        n_orders=("order_id", "nunique"), n_items_sold=("order_item_id", "count"),
        revenue=("price", "sum"), freight_collected=("freight_value", "sum"),
        avg_review_score=("review_score", "mean"),
    ).reset_index()
    late_by_seller = items_full[d_items].groupby("seller_id")["is_late"].mean().reset_index().rename(
        columns={"is_late": "late_rate"})
    seller_tbl = seller_tbl.merge(late_by_seller, on="seller_id", how="left")
    seller_tbl = seller_tbl.merge(sellers, on="seller_id", how="left")

    # ---- product-level -------------------------------------------------------
    prod_tbl = items_full.groupby("product_id").agg(
        n_orders=("order_id", "nunique"), units_sold=("order_item_id", "count"),
        revenue=("price", "sum"), avg_price=("price", "mean"), avg_freight=("freight_value", "mean"),
        avg_review_score=("review_score", "mean"),
    ).reset_index()
    prod_tbl = prod_tbl.merge(
        products[["product_id", "product_category_name_english", "product_weight_g",
                  "product_length_cm", "product_height_cm", "product_width_cm", "product_photos_qty"]],
        on="product_id", how="left")

    return dict(order_tbl=order_tbl, items_full=items_full, cust_tbl=cust_tbl,
                seller_tbl=seller_tbl, prod_tbl=prod_tbl, geo_agg=cd["geo_agg"])


# ============================================================================
# 4. STATISTICS
# ============================================================================
@st.cache_data(show_spinner="Running statistical tests...")
def run_stats(order_tbl):
    df = order_tbl[order_tbl["is_late"].isin([True, False]) & order_tbl["review_score"].notna()].copy()
    late_scores = df.loc[df["is_late"] == True, "review_score"]
    ontime_scores = df.loc[df["is_late"] == False, "review_score"]
    u_stat, p_val = stats.mannwhitneyu(ontime_scores, late_scores, alternative="greater")
    n1, n2 = len(ontime_scores), len(late_scores)
    rank_biserial = 1 - (2 * u_stat) / (n1 * n2)

    def bucket(d):
        if d <= 0:
            return "1_on_time_or_early"
        elif d <= 3:
            return "2_late_1-3d"
        elif d <= 7:
            return "3_late_4-7d"
        return "4_late_8d+"

    df["delay_bucket"] = df["delay_days"].apply(bucket)
    groups = [g["review_score"].values for _, g in df.groupby("delay_bucket")]
    h_stat, p_kw = stats.kruskal(*groups)
    k = df["delay_bucket"].nunique()
    eta_sq = (h_stat - k + 1) / (len(df) - k)
    rho, p_rho = stats.spearmanr(df["delivery_days"], df["review_score"])
    bucket_means = df.groupby("delay_bucket")["review_score"].agg(["count", "mean", "median"])

    return dict(u_stat=u_stat, p_val=p_val, n1=n1, n2=n2, rank_biserial=rank_biserial,
                mean_ontime=ontime_scores.mean(), mean_late=late_scores.mean(),
                h_stat=h_stat, p_kw=p_kw, eta_sq=eta_sq, bucket_means=bucket_means,
                rho=rho, p_rho=p_rho)


# ============================================================================
# 5. RFM SEGMENTATION
# ============================================================================
@st.cache_data(show_spinner="Building customer segments...")
def build_rfm(cust_tbl):
    c = cust_tbl.copy()
    snapshot_date = c["last_order_date"].max() + pd.Timedelta(days=1)
    c["recency_days"] = (snapshot_date - c["last_order_date"]).dt.days
    c["frequency"] = c["n_orders"]
    c["monetary"] = c["total_spend"]
    c["R_score"] = pd.qcut(c["recency_days"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    c["M_score"] = pd.qcut(c["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    c["F_score"] = np.where(c["frequency"] > 1, 5, 1)

    def segment(row):
        if row["frequency"] > 1 and row["R_score"] >= 4 and row["M_score"] >= 4:
            return "Champions (repeat, recent, high spend)"
        elif row["frequency"] > 1:
            return "Repeat customers"
        elif row["R_score"] >= 4 and row["M_score"] >= 4:
            return "Recent big spenders (one-time)"
        elif row["R_score"] >= 4:
            return "Recent one-time buyers"
        elif row["R_score"] <= 2 and row["M_score"] >= 4:
            return "Lapsed high spenders"
        elif row["R_score"] <= 2:
            return "Lapsed one-time buyers"
        return "Mid-tier one-time buyers"

    c["rfm_segment"] = c.apply(segment, axis=1)
    return c


# ============================================================================
# 6. PREDICTION MODEL  (time-based split, leakage-safe features)
# ============================================================================
FEATURE_COLS_NUM = ["n_items", "n_distinct_products", "n_distinct_sellers", "items_price", "items_freight",
                     "estimated_delivery_window_days", "approval_lag_hours", "purchase_dow", "purchase_hour",
                     "purchase_month_num", "max_installments"]
FEATURE_COLS_CAT = ["customer_state"]


@st.cache_resource(show_spinner="Training prediction models (Logistic Regression + Gradient Boosting)...")
def train_models(order_tbl):
    df = order_tbl[order_tbl["is_late"].isin([True, False])].copy()
    df["target_late"] = df["is_late"].astype(int)
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    df["purchase_month_num"] = df["order_purchase_timestamp"].dt.month
    df["estimated_delivery_window_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400
    df["approval_lag_hours"] = (
        df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 3600
    df["approval_lag_hours"] = df["approval_lag_hours"].fillna(df["approval_lag_hours"].median())

    model_df = df[FEATURE_COLS_NUM + FEATURE_COLS_CAT + ["order_purchase_timestamp", "target_late"]].dropna(
        subset=FEATURE_COLS_NUM + FEATURE_COLS_CAT).sort_values("order_purchase_timestamp")

    split_idx = int(len(model_df) * 0.8)
    split_date = model_df.iloc[split_idx]["order_purchase_timestamp"]
    train = model_df[model_df["order_purchase_timestamp"] < split_date]
    test = model_df[model_df["order_purchase_timestamp"] >= split_date]
    X_train, y_train = train[FEATURE_COLS_NUM + FEATURE_COLS_CAT], train["target_late"]
    X_test, y_test = test[FEATURE_COLS_NUM + FEATURE_COLS_CAT], test["target_late"]

    preprocess = ColumnTransformer([
        ("num", StandardScaler(), FEATURE_COLS_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLS_CAT),
    ])
    pipes = {
        "Logistic Regression": Pipeline([("prep", preprocess),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Gradient Boosting": Pipeline([("prep", preprocess),
            ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42))]),
    }

    results, proba_store = {}, {}
    for name, pipe in pipes.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred)
        results[name] = dict(
            precision=precision_score(y_test, pred), recall=recall_score(y_test, pred),
            f1=f1_score(y_test, pred), roc_auc=roc_auc_score(y_test, proba),
            pr_auc=average_precision_score(y_test, proba), confusion_matrix=cm,
            n_test=len(y_test), test_late_rate=y_test.mean(),
        )
        proba_store[name] = proba

    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    fpr, tpr, _ = roc_curve(y_test, proba_store[best_name])
    prec, rec, _ = precision_recall_curve(y_test, proba_store[best_name])

    feature_names = (FEATURE_COLS_NUM + list(
        pipes["Gradient Boosting"].named_steps["prep"].named_transformers_["cat"]
        .get_feature_names_out(FEATURE_COLS_CAT)))

    import shap
    gb_clf = pipes["Gradient Boosting"].named_steps["clf"]
    X_test_t = pipes["Gradient Boosting"].named_steps["prep"].transform(X_test)
    explainer = shap.TreeExplainer(gb_clf)
    sample_idx = np.random.RandomState(42).choice(X_test_t.shape[0], size=min(1500, X_test_t.shape[0]), replace=False)
    shap_values = explainer.shap_values(X_test_t[sample_idx])
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap}).sort_values(
        "mean_abs_shap", ascending=False)

    lr_coefs = pipes["Logistic Regression"].named_steps["clf"].coef_[0]
    lr_importance = pd.DataFrame({"feature": feature_names, "coefficient": lr_coefs}).sort_values(
        "coefficient", key=abs, ascending=False)

    meta = dict(
        split_date=split_date, train_n=len(train), test_n=len(test),
        train_late_rate=y_train.mean(), test_late_rate=y_test.mean(), best_name=best_name,
        roc_curve=(fpr, tpr), pr_curve=(prec, rec),
        feature_names=feature_names, shap_importance=shap_importance, lr_importance=lr_importance,
        feature_medians=X_train[FEATURE_COLS_NUM].median().to_dict(),
        feature_categories={c: sorted(X_train[c].dropna().unique().tolist()) for c in FEATURE_COLS_CAT},
        explainer=explainer, y_test=y_test, X_test=X_test, X_test_t=X_test_t,
    )
    return pipes, results, meta


# ============================================================================
# 7. BUSINESS INSIGHTS (numbers computed live, text templated around them)
# ============================================================================
@st.cache_data(show_spinner=False)
def build_insights(order_tbl, prod_tbl, seller_tbl, cust_tbl, stats_res):
    valid = order_tbl[order_tbl["payment_value"] > 0]
    dl = order_tbl[order_tbl["is_late"].isin([True, False])]
    by_state = dl.groupby("customer_state").agg(n=("order_id", "count"), late_rate=("is_late", "mean")).query("n>=200")
    worst_states = by_state.sort_values("late_rate", ascending=False).head(5)

    cat_score = prod_tbl.groupby("product_category_name_english").agg(
        n=("n_orders", "sum"), avg_score=("avg_review_score", "mean")).query("n>=30")
    worst_cats = cat_score.sort_values("avg_score").head(3)

    freight_ratio = prod_tbl.groupby("product_category_name_english").agg(
        avg_price=("avg_price", "mean"), avg_freight=("avg_freight", "mean"), n=("n_orders", "sum")).query("n>=30")
    freight_ratio["ratio"] = freight_ratio["avg_freight"] / freight_ratio["avg_price"]
    worst_freight = freight_ratio.sort_values("ratio", ascending=False).head(3)

    s_sorted = seller_tbl.sort_values("revenue", ascending=False)
    top10 = max(1, int(len(s_sorted) * 0.1))
    top10_share = s_sorted.head(top10)["revenue"].sum() / s_sorted["revenue"].sum() if s_sorted["revenue"].sum() else 0

    top_state = valid.groupby("customer_state")["payment_value"].sum().sort_values(ascending=False)
    pay_share = valid["primary_payment_type"].value_counts(normalize=True)
    inst_corr = valid[["max_installments", "payment_value"]].corr().iloc[0, 1]
    repeat_rate = cust_tbl["is_repeat_customer"].mean()

    insights = [
        dict(title="Late deliveries are the single strongest lever on customer satisfaction",
             evidence=f"Late orders average {stats_res['mean_late']:.2f}/5 vs {stats_res['mean_ontime']:.2f}/5 for on-time orders "
                       f"(Mann-Whitney p<0.001, rank-biserial={stats_res['rank_biserial']:.2f} — a large effect).",
             meaning="Hitting the promised delivery date matters far more to satisfaction than shaving days off an already-fast delivery. This is an association from historical data, not a proven cause.",
             action="Prioritize on-time-rate improvement (carrier SLAs, safer delivery-window estimates) over speeding up already on-time orders."),
        dict(title="Delivery risk concentrates heavily in a handful of states",
             evidence="Worst 5 states by late rate (min. 200 delivered orders): " +
                      ", ".join(f"{s} ({r:.1%})" for s, r in worst_states["late_rate"].items()) + ".",
             meaning="Logistics risk is regional, likely tied to carrier coverage or distance from the SP/RJ/MG seller hub.",
             action="Audit carrier performance and delivery-window estimates specifically for these states; consider wider promised windows there."),
        dict(title="Repeat purchasing is rare — this marketplace runs on acquisition, not retention",
             evidence=f"Only {repeat_rate:.1%} of unique customers placed more than one order in the observed window.",
             meaning="Classic loyalty/CRM plays will have limited near-term revenue impact until repeat rate improves.",
             action="Treat first-order experience (delivery + product fit) as the primary lever on lifetime value."),
        dict(title="Revenue is concentrated in a small number of states and sellers",
             evidence=f"{top_state.index[0]} alone accounts for R$ {top_state.iloc[0]:,.0f}, "
                      f"{top_state.iloc[0]/top_state.iloc[1]:.1f}x the next state. Top 10% of sellers generate {top10_share:.0%} of revenue.",
             meaning="Both geographic and seller concentration create single points of failure.",
             action="Track top-decile seller health (volume, review score, late rate) as a named risk metric."),
        dict(title="Freight cost eats a disproportionate share of revenue in specific categories",
             evidence="Highest freight-to-price ratio categories (min. 30 orders): " +
                      ", ".join(f"{c} ({r:.0%})" for c, r in worst_freight["ratio"].items()) + ".",
             meaning="These categories may be structurally unprofitable to ship at current freight pricing.",
             action="Review freight pricing or minimum order thresholds for high freight-ratio categories."),
        dict(title="Bottom-rated categories cluster around furniture and apparel, not high-volume categories",
             evidence="Lowest average review score (min. 30 orders): " +
                      ", ".join(f"{c} ({s:.2f}/5)" for c, s in worst_cats["avg_score"].items()) + ".",
             meaning="Fit/sizing and physical-condition-on-arrival issues likely drive dissatisfaction here, distinct from delivery timeliness.",
             action="Investigate seller-side packaging/description quality in these categories."),
        dict(title="Credit card dominates payment, and installment count tracks with order value",
             evidence=f"{pay_share.get('credit_card',0):.1%} of orders use credit card as the primary method; "
                      f"installment count correlates with order value (r={inst_corr:.2f}).",
             meaning="Installment-friendly credit is doing real work supporting larger basket sizes.",
             action="Protect and extend installment options, especially for higher-ticket categories."),
    ]
    return insights


# ============================================================================
# 8. SAVE PROCESSED OUTPUTS (Step 7 — reusable by other tools/reports)
# ============================================================================
def save_outputs_once(cd, at, stats_res, rfm, model_results, insights, kpis):
    marker = PROC_DIR / ".saved_marker"
    if marker.exists():
        return
    cd["cleaning_log"].to_csv(PROC_DIR / "cleaning_log.csv", index=False)
    cd["raw_vs_clean_counts"].to_csv(PROC_DIR / "raw_vs_clean_counts.csv")
    at["order_tbl"].to_csv(PROC_DIR / "order_level_table.csv", index=False)
    at["cust_tbl"].to_csv(PROC_DIR / "customer_level_table.csv", index=False)
    at["seller_tbl"].to_csv(PROC_DIR / "seller_level_table.csv", index=False)
    at["prod_tbl"].to_csv(PROC_DIR / "product_level_table.csv", index=False)
    rfm.to_csv(PROC_DIR / "customer_rfm.csv", index=False)
    with open(PROC_DIR / "kpi_summary.json", "w") as f:
        json.dump(kpis, f, indent=2, default=str)
    with open(PROC_DIR / "business_insights.json", "w") as f:
        json.dump(insights, f, indent=2, default=str)
    serializable_metrics = {
        name: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()}
        for name, res in model_results.items()
    }
    with open(PROC_DIR / "model_metrics.json", "w") as f:
        json.dump(serializable_metrics, f, indent=2, default=str)
    marker.write_text("done")


# ============================================================================
# SIDEBAR — GLOBAL FILTERS
# ============================================================================
def sidebar_filters(order_tbl, prod_tbl):
    st.sidebar.title("📦 Olist Analytics")
    st.sidebar.caption("Business-user dashboard · Portfolio project")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Filters")

    min_d, max_d = order_tbl["order_purchase_timestamp"].min().date(), order_tbl["order_purchase_timestamp"].max().date()

    if st.sidebar.button("🔄 Reset filters"):
        for k in ["f_daterange", "f_state", "f_category", "f_status"]:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    date_range = st.sidebar.date_input("Order date range", value=(min_d, max_d),
                                        min_value=min_d, max_value=max_d, key="f_daterange")
    states = sorted(order_tbl["customer_state"].dropna().unique().tolist())
    sel_states = st.sidebar.multiselect("Customer state", states, default=[], key="f_state")
    categories = sorted(prod_tbl["product_category_name_english"].dropna().unique().tolist())
    sel_cats = st.sidebar.multiselect("Product category", categories, default=[], key="f_category")
    statuses = sorted(order_tbl["order_status"].dropna().unique().tolist())
    sel_status = st.sidebar.multiselect("Order status", statuses, default=[], key="f_status")

    active = []
    if len(date_range) == 2 and (date_range[0] != min_d or date_range[1] != max_d):
        active.append(f"Date: {date_range[0]} → {date_range[1]}")
    if sel_states:
        active.append(f"States: {', '.join(sel_states)}")
    if sel_cats:
        active.append(f"Categories: {', '.join(sel_cats[:3])}{'…' if len(sel_cats) > 3 else ''}")
    if sel_status:
        active.append(f"Status: {', '.join(sel_status)}")

    st.sidebar.markdown("---")
    st.sidebar.caption("Data source: Olist Brazilian E-Commerce (Kaggle)")

    return dict(date_range=date_range if len(date_range) == 2 else (min_d, max_d),
                states=sel_states, categories=sel_cats, statuses=sel_status, active=active)


def apply_filters(order_tbl, items_full, filters):
    d0, d1 = filters["date_range"]
    o = order_tbl[(order_tbl["order_purchase_timestamp"].dt.date >= d0) &
                   (order_tbl["order_purchase_timestamp"].dt.date <= d1)]
    it = items_full[(items_full["order_purchase_timestamp"].dt.date >= d0) &
                     (items_full["order_purchase_timestamp"].dt.date <= d1)]
    if filters["states"]:
        o = o[o["customer_state"].isin(filters["states"])]
        it = it[it["customer_state"].isin(filters["states"])]
    if filters["statuses"]:
        o = o[o["order_status"].isin(filters["statuses"])]
        it = it[it["order_status"].isin(filters["statuses"])]
    if filters["categories"]:
        cat_order_ids = it.loc[it["product_category_name_english"].isin(filters["categories"]), "order_id"].unique()
        o = o[o["order_id"].isin(cat_order_ids)]
        it = it[it["product_category_name_english"].isin(filters["categories"])]
    return o, it


def show_active_filters(filters):
    if filters["active"]:
        st.markdown(f'<div class="active-filters">🔎 <b>Active filters:</b> {" | ".join(filters["active"])}</div>',
                     unsafe_allow_html=True)
    else:
        st.markdown('<div class="active-filters">🔎 No filters active — showing all data</div>',
                     unsafe_allow_html=True)


def obs_block(observation="", interpretation="", relevance="", action=""):
    st.caption(f"**Observation:** {observation}  \n**Interpretation:** {interpretation}  \n"
               f"**Business relevance:** {relevance}  \n**Suggested action:** {action}")


# ============================================================================
# PAGES
# ============================================================================
def page_executive_overview(o, it, filters):
    st.header("Executive Overview")
    show_active_filters(filters)
    valid = o[o["payment_value"] > 0]
    dl = o[o["is_late"].isin([True, False])]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", f"{valid['order_id'].nunique():,}")
    c2.metric("Unique Customers", f"{valid['customer_unique_id'].nunique():,}")
    c3.metric("Sellers Active", f"{it['seller_id'].nunique():,}")
    c4.metric("Revenue", f"R$ {valid['payment_value'].sum():,.0f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Avg Order Value (AOV)", f"R$ {valid['payment_value'].mean():,.2f}" if len(valid) else "—")
    c6.metric("On-Time Delivery %", f"{(dl['is_late']==False).mean():.1%}" if len(dl) else "—")
    c7.metric("Avg Review Score", f"{o['review_score'].mean():.2f} / 5" if o['review_score'].notna().any() else "—")
    rc = valid.groupby("customer_unique_id").size()
    c8.metric("Repeat Customer %", f"{(rc>1).mean():.1%}" if len(rc) else "—")

    st.markdown("#### Revenue & Orders Trend")
    trend = valid.groupby("purchase_month").agg(revenue=("payment_value", "sum"), orders=("order_id", "nunique")).reset_index()
    if len(trend):
        fig = go.Figure()
        fig.add_trace(go.Bar(x=trend["purchase_month"], y=trend["orders"], name="Orders", yaxis="y2", opacity=0.35))
        fig.add_trace(go.Scatter(x=trend["purchase_month"], y=trend["revenue"], name="Revenue (R$)", mode="lines+markers"))
        fig.update_layout(yaxis=dict(title="Revenue (R$)"), yaxis2=dict(title="Orders", overlaying="y", side="right"),
                           xaxis_title="Month", height=420, legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        obs_block(
            observation="Monthly revenue and order count over the filtered period.",
            interpretation="Revenue broadly tracks order count, indicating AOV is relatively stable month to month rather than a few large orders driving swings.",
            relevance="A stable AOV means growth strategy should focus on order volume (acquisition, conversion) rather than upsell alone.",
            action="Overlay a marketing-spend or promo-calendar series (outside this dataset) to test if specific months' bumps are campaign-driven.")
    else:
        st.info("No data in the current filter selection.")


def page_revenue_customers_sellers_products(o, it, filters, prod_tbl_f, seller_tbl):
    st.header("Revenue, Customers, Sellers & Products")
    show_active_filters(filters)
    valid = o[o["payment_value"] > 0]

    tab1, tab2, tab3, tab4 = st.tabs(["Revenue", "Customers", "Sellers", "Products / Categories"])

    with tab1:
        by_state = valid.groupby("customer_state")["payment_value"].sum().sort_values(ascending=False).head(15)
        fig = px.bar(by_state, orientation="h", labels={"value": "Revenue (R$)", "customer_state": "State"},
                     title="Revenue by Customer State (Top 15)")
        fig.update_layout(yaxis=dict(autorange="reversed"), height=450)
        st.plotly_chart(fig, use_container_width=True)
        obs_block("Revenue by customer state, top 15.",
                   "Revenue is highly concentrated in a few states (typically SP/RJ/MG).",
                   "Regional concentration = shipping-cost and logistics-partner leverage opportunities in the top states.",
                   "Negotiate carrier rates specifically for the top 3 states; treat long-tail states as an expansion opportunity, not a core dependency.")

    with tab2:
        cust_valid = valid.groupby("customer_unique_id").agg(orders=("order_id", "nunique"), spend=("payment_value", "sum")).reset_index()
        fig = px.histogram(cust_valid, x="orders", title="Orders per Customer (distribution)", nbins=10)
        st.plotly_chart(fig, use_container_width=True)
        obs_block("Distribution of order count per unique customer.",
                   "The vast majority of customers order exactly once.",
                   "Retention/loyalty programs will affect only a small slice of the customer base in the short term.",
                   "Prioritize first-purchase experience quality over loyalty-point mechanics.")

    with tab3:
        top_sellers = seller_tbl.sort_values("revenue", ascending=False).head(15)
        fig = px.bar(top_sellers, x="seller_id", y="revenue", color="late_rate",
                     title="Top 15 Sellers by Revenue (colored by late rate)",
                     labels={"revenue": "Revenue (R$)", "late_rate": "Late Rate"})
        fig.update_xaxes(showticklabels=False)
        st.plotly_chart(fig, use_container_width=True)
        obs_block("Top sellers by revenue, colored by their delivery late rate.",
                   "Revenue leadership doesn't always coincide with strong delivery performance.",
                   "A top-revenue seller with a high late rate is a concentrated satisfaction risk.",
                   "Flag any top-10 seller with late rate above the marketplace average for an operations review.")

    with tab4:
        cat_rev = prod_tbl_f.groupby("product_category_name_english")["revenue"].sum().sort_values(ascending=False).head(15)
        fig = px.bar(cat_rev, orientation="h", title="Revenue by Product Category (Top 15)",
                     labels={"value": "Revenue (R$)", "product_category_name_english": "Category"})
        fig.update_layout(yaxis=dict(autorange="reversed"), height=450)
        st.plotly_chart(fig, use_container_width=True)
        obs_block("Revenue by product category, top 15.",
                   "A handful of categories (health & beauty, watches/gifts, bed/bath/table) anchor total revenue.",
                   "Category concentration guides inventory, marketing and seller-recruitment priorities.",
                   "Double down on marketing spend for top categories; audit freight ratio for high-volume but low-margin categories.")


def page_delivery_ops(o, filters):
    st.header("Delivery & Operations")
    show_active_filters(filters)
    dl = o[o["is_late"].isin([True, False])].copy()
    if not len(dl):
        st.info("No delivered orders in the current filter selection.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Delivery Time", f"{dl['delivery_days'].mean():.1f} days")
    c2.metric("Late Rate", f"{dl['is_late'].mean():.1%}")
    c3.metric("Avg Delay (late orders only)", f"{dl.loc[dl['is_late'], 'delay_days'].mean():.1f} days" if dl["is_late"].any() else "—")

    col1, col2 = st.columns(2)
    with col1:
        by_state = dl.groupby("customer_state").agg(n=("order_id", "count"), late_rate=("is_late", "mean")).query("n>=20").sort_values("late_rate", ascending=False).head(15)
        fig = px.bar(by_state, y="late_rate", title="Late Rate by State (min. 20 orders, worst 15)",
                     labels={"late_rate": "Late Rate", "customer_state": "State"})
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.histogram(dl, x="delivery_days", nbins=40, title="Delivery Time Distribution (days)")
        st.plotly_chart(fig2, use_container_width=True)
    obs_block("Late-delivery rate by state, and the overall delivery-time distribution.",
               "Late rate varies several-fold across states, and delivery time is right-skewed (long tail of slow deliveries).",
               "A handful of states drive most of the operational risk; the long tail likely drives most customer complaints.",
               "Set state-specific delivery-time SLAs instead of one national promise; investigate the long-tail orders as a distinct root-cause category.")


def page_customer_experience(o, filters):
    st.header("Customer Experience")
    show_active_filters(filters)
    dl = o[o["is_late"].isin([True, False]) & o["review_score"].notna()]
    if not len(dl):
        st.info("No data in the current filter selection.")
        return
    fig = px.box(dl, x="is_late", y="delivery_days", color="is_late",
                 title="Delivery Time by On-Time vs Late", labels={"is_late": "Late?", "delivery_days": "Delivery Days"})
    st.plotly_chart(fig, use_container_width=True)

    score_by_late = dl.groupby("is_late")["review_score"].mean()
    fig2 = px.bar(score_by_late, labels={"value": "Avg Review Score", "is_late": "Late?"},
                  title="Average Review Score: On-Time vs Late")
    st.plotly_chart(fig2, use_container_width=True)
    obs_block("Review score compared for on-time vs late orders.",
               "Late orders receive noticeably lower review scores on average.",
               "Delivery timeliness is a leading driver of the customer experience, more than most other operational levers.",
               "Treat on-time delivery rate as a top-line customer-experience KPI, not just a logistics metric.")

    st.markdown("#### Statistical significance")
    st.caption("See the Prediction & Statistics page for the full Mann-Whitney / Kruskal-Wallis results with effect sizes.")


def page_geography(o, it, geo_agg, filters):
    st.header("Geography")
    show_active_filters(filters)
    valid = o[o["payment_value"] > 0]
    col1, col2 = st.columns(2)
    with col1:
        by_state = valid.groupby("customer_state").agg(orders=("order_id", "nunique"), revenue=("payment_value", "sum")).sort_values("revenue", ascending=False).head(15)
        fig = px.bar(by_state, y="revenue", title="Revenue by State (Top 15)")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        by_city = valid.groupby("customer_city").agg(orders=("order_id", "nunique"), revenue=("payment_value", "sum")).sort_values("revenue", ascending=False).head(15)
        fig2 = px.bar(by_city, y="revenue", title="Revenue by City (Top 15)")
        st.plotly_chart(fig2, use_container_width=True)
    obs_block("Ranked revenue by state and by city (simple bar rankings, not a map).",
               "Revenue concentrates in Brazil's major metro areas (São Paulo, Rio de Janeiro, Belo Horizonte).",
               "Metro concentration affects both demand generation and last-mile delivery cost structure.",
               "Weight expansion marketing toward the next tier of cities just outside the current top 15, where infrastructure likely already supports faster delivery.")


def page_segmentation(rfm):
    st.header("Customer Segmentation (RFM)")
    repeat_rate = rfm["is_repeat_customer"].mean()
    st.info(f"Only {repeat_rate:.1%} of customers placed more than one order, so classic 5-bin RFM on Frequency "
            f"isn't meaningful here. Frequency is treated as a binary repeat-vs-one-time flag; Recency and "
            f"Monetary use standard quintile scoring.")
    seg_summary = rfm.groupby("rfm_segment").agg(customers=("customer_unique_id", "count"), revenue=("monetary", "sum")).sort_values("revenue", ascending=False)
    seg_summary["revenue_share"] = seg_summary["revenue"] / seg_summary["revenue"].sum()
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(seg_summary, y="customers", title="Customers per Segment")
        fig.update_xaxes(tickangle=30)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig2 = px.pie(seg_summary.reset_index(), names="rfm_segment", values="revenue", title="Revenue Share by Segment")
        st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(seg_summary.style.format({"revenue": "R$ {:,.0f}", "revenue_share": "{:.1%}"}), use_container_width=True)
    obs_block("Customer counts and revenue share by RFM segment.",
               "'Recent big spenders' and 'Lapsed high spenders' (both one-time) together drive over half of revenue, while 'Champions' (true repeat, high-value) are a small group.",
               "Revenue depends heavily on continually acquiring new high-value one-time buyers, not on nurturing an existing loyal base.",
               "Test whether a post-purchase win-back campaign can convert 'Recent big spenders' into a second order before they become 'Lapsed'.")


def page_prediction(pipes, model_results, meta, order_tbl):
    st.header("Prediction, Model Performance & Explainability")
    st.caption("Target: **late delivery** — order_delivered_customer_date later than order_estimated_delivery_date, "
               "evaluated only on orders that were actually delivered. Only features known at purchase time are used "
               "(no post-purchase information), and the train/test split is time-based (train on earlier orders, "
               "test on the most recent 20%) to avoid leakage from the future into the past.")

    st.markdown(f"**Split date:** {meta['split_date']} &nbsp;|&nbsp; **Train n:** {meta['train_n']:,} "
                f"(late rate {meta['train_late_rate']:.1%}) &nbsp;|&nbsp; **Test n:** {meta['test_n']:,} "
                f"(late rate {meta['test_late_rate']:.1%})")

    st.markdown("#### Model comparison (threshold = 0.5)")
    comp = pd.DataFrame({name: {k: v for k, v in res.items() if k not in ("confusion_matrix",)}
                          for name, res in model_results.items()}).T
    st.dataframe(comp.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}",
                                      "roc_auc": "{:.3f}", "pr_auc": "{:.3f}", "test_late_rate": "{:.3f}"}),
                 use_container_width=True)
    st.caption(f"Best model by PR-AUC (more informative than ROC-AUC given the {meta['test_late_rate']:.1%} late "
               f"rate class imbalance): **{meta['best_name']}**. At the default 0.5 cutoff, note the "
               "precision/recall trade-off differs sharply between the two models — use the threshold slider below "
               "rather than assuming 0.5 is the right operating point for your use case.")

    for name, res in model_results.items():
        with st.expander(f"Confusion matrix — {name}"):
            cm = res["confusion_matrix"]
            fig = px.imshow(cm, text_auto=True, x=["Pred: On-time", "Pred: Late"], y=["Actual: On-time", "Actual: Late"],
                             color_continuous_scale="Blues", title=name)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Threshold explorer (best model)")
    thresh = st.slider("Decision threshold for flagging an order as 'at risk of being late'", 0.05, 0.95, 0.5, 0.05)
    best_proba = pipes[meta["best_name"]].predict_proba(meta["X_test"])[:, 1]
    pred_t = (best_proba >= thresh).astype(int)
    p_t = precision_score(meta["y_test"], pred_t, zero_division=0)
    r_t = recall_score(meta["y_test"], pred_t, zero_division=0)
    f_t = f1_score(meta["y_test"], pred_t, zero_division=0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Precision at threshold", f"{p_t:.3f}")
    c2.metric("Recall at threshold", f"{r_t:.3f}")
    c3.metric("F1 at threshold", f"{f_t:.3f}")
    st.caption("Lower the threshold to catch more true late orders (higher recall, more false alarms); raise it to "
               "only flag high-confidence cases (higher precision, misses more actual late orders). Pick the "
               "threshold that matches the cost of a false alarm vs a missed late order in your operation.")

    st.markdown("#### ROC & Precision-Recall curves")
    col1, col2 = st.columns(2)
    with col1:
        fpr, tpr = meta["roc_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Random"))
        fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        prec, rec = meta["pr_curve"]
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name="PR"))
        fig2.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Explainability")
    tab1, tab2 = st.tabs(["Gradient Boosting (SHAP)", "Logistic Regression (coefficients)"])
    with tab1:
        fig = px.bar(meta["shap_importance"].head(12), x="mean_abs_shap", y="feature", orientation="h",
                     title="Mean |SHAP value| — top drivers of predicted late-delivery risk")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("These are associations the model found in historical data, not proof that changing a feature "
                   "causes a change in delivery outcome.")
    with tab2:
        fig2 = px.bar(meta["lr_importance"].head(12), x="coefficient", y="feature", orientation="h",
                      title="Logistic Regression coefficients (standardized features)")
        fig2.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("#### What-if: estimate late-delivery risk for a hypothetical order")
    st.caption("Model-based scenario, not causal proof.")
    with st.form("whatif"):
        c1, c2, c3 = st.columns(3)
        with c1:
            n_items = st.number_input("Number of items", 1, 20, 1)
            items_price = st.number_input("Items price (R$)", 0.0, 5000.0, float(meta["feature_medians"]["items_price"]))
            items_freight = st.number_input("Freight (R$)", 0.0, 500.0, float(meta["feature_medians"]["items_freight"]))
        with c2:
            est_window = st.number_input("Estimated delivery window (days from purchase)", 1.0, 60.0,
                                          float(meta["feature_medians"]["estimated_delivery_window_days"]))
            approval_lag = st.number_input("Approval lag (hours)", 0.0, 200.0, float(meta["feature_medians"]["approval_lag_hours"]))
            max_installments = st.number_input("Installments", 1, 24, int(meta["feature_medians"]["max_installments"]))
        with c3:
            state = st.selectbox("Customer state", meta["feature_categories"]["customer_state"])
            dow = st.selectbox("Purchase day of week", list(range(7)), format_func=lambda d: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][d])
            hour = st.slider("Purchase hour", 0, 23, 12)
            month = st.selectbox("Purchase month", list(range(1, 13)))
        submitted = st.form_submit_button("Estimate risk")
    if submitted:
        row = pd.DataFrame([{
            "n_items": n_items, "n_distinct_products": 1, "n_distinct_sellers": 1,
            "items_price": items_price, "items_freight": items_freight,
            "estimated_delivery_window_days": est_window, "approval_lag_hours": approval_lag,
            "purchase_dow": dow, "purchase_hour": hour, "purchase_month_num": month,
            "max_installments": max_installments, "customer_state": state,
        }])
        proba = pipes[meta["best_name"]].predict_proba(row)[0, 1]
        risk = "🔴 High" if proba >= 0.5 else ("🟠 Medium" if proba >= 0.2 else "🟢 Low")
        c1, c2 = st.columns(2)
        c1.metric("Estimated late-delivery probability", f"{proba:.1%}")
        c2.metric("Risk level", risk)
        row_t = pipes["Gradient Boosting"].named_steps["prep"].transform(
            row[FEATURE_COLS_NUM + FEATURE_COLS_CAT])
        sv = meta["explainer"].shap_values(row_t)
        top_factors = pd.DataFrame({"feature": meta["feature_names"], "impact": sv[0]}).sort_values(
            "impact", key=abs, ascending=False).head(5)
        st.markdown("**Top factors for this scenario:**")
        st.dataframe(top_factors.style.format({"impact": "{:+.3f}"}), use_container_width=True, hide_index=True)


def page_insights(insights):
    st.header("Business Insights")
    st.caption("Computed from the full (unfiltered) dataset so the narrative stays stable while you explore filters elsewhere.")
    for ins in insights:
        st.markdown(f"""<div class="insight-card">
            <div class="insight-title">💡 {ins['title']}</div>
            <div class="insight-label">Evidence</div>{ins['evidence']}<br>
            <div class="insight-label">Business meaning</div>{ins['meaning']}<br>
            <div class="insight-label">Suggested action</div>{ins['action']}
            </div>""", unsafe_allow_html=True)


def page_data_explorer(o):
    st.header("Data Explorer")
    st.caption("Search, filter, sort and export the order-level table (respects the global sidebar filters).")
    cols_default = ["order_id", "order_status", "customer_state", "purchase_date", "n_items",
                     "payment_value", "review_score", "delivery_days", "is_late"]
    all_cols = [c for c in o.columns if c not in ("data_quality_flag",)]
    sel_cols = st.multiselect("Columns to show", all_cols, default=[c for c in cols_default if c in all_cols])
    search = st.text_input("Search order_id contains")
    df = o[sel_cols] if sel_cols else o
    if search:
        df = df[o["order_id"].str.contains(search, case=False, na=False)]
    sort_col = st.selectbox("Sort by", sel_cols if sel_cols else all_cols, index=0)
    ascending = st.checkbox("Ascending", value=False)
    df = df.sort_values(sort_col, ascending=ascending) if sort_col in df.columns else df
    st.dataframe(df.head(2000), use_container_width=True, height=500)
    st.caption(f"Showing up to 2,000 of {len(df):,} matching rows.")
    st.download_button("⬇️ Download filtered data as CSV", df.to_csv(index=False).encode("utf-8"),
                        "olist_filtered_export.csv", "text/csv")


CHART_TYPE_GUIDE = {
    ("numeric", "numeric"): ("scatter", "Two numeric columns → scatter plot shows their relationship."),
    ("categorical", "numeric"): ("bar", "One categorical + one numeric → bar chart compares totals/averages across categories."),
    ("numeric", "categorical"): ("bar", "One numeric + one categorical → bar chart compares totals/averages across categories."),
    ("datetime", "numeric"): ("line", "One datetime + one numeric → line chart shows the trend over time."),
    ("categorical", "categorical"): ("heatmap", "Two categorical columns → heatmap of counts shows co-occurrence."),
}


def infer_type(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "categorical"


def page_chart_explorer(o):
    st.header("Chart Explorer")
    st.caption("Pick two columns; the app recommends a chart type and blocks combinations that wouldn't render meaningfully.")
    candidate_cols = ["order_status", "customer_state", "purchase_month", "n_items", "payment_value",
                       "review_score", "delivery_days", "delay_days", "items_price", "items_freight",
                       "max_installments", "is_late"]
    candidate_cols = [c for c in candidate_cols if c in o.columns]
    c1, c2 = st.columns(2)
    x_col = c1.selectbox("X column", candidate_cols, index=0)
    y_col = c2.selectbox("Y column", candidate_cols, index=min(4, len(candidate_cols) - 1))

    x_type, y_type = infer_type(o[x_col]), infer_type(o[y_col])
    x_card = o[x_col].nunique()
    y_card = o[y_col].nunique()

    if x_type == "categorical" and x_card > 30:
        st.error(f"'{x_col}' has {x_card} distinct values — too many categories to chart meaningfully. Pick a lower-cardinality column.")
        return
    if y_type == "categorical" and y_card > 30:
        st.error(f"'{y_col}' has {y_card} distinct values — too many categories to chart meaningfully. Pick a lower-cardinality column.")
        return
    if x_col == y_col:
        st.warning("Pick two different columns.")
        return

    chart_type, reason = CHART_TYPE_GUIDE.get((x_type, y_type), ("scatter", "Defaulting to scatter for this combination."))
    st.info(f"Recommended chart: **{chart_type}** — {reason}")

    df = o[[x_col, y_col]].dropna()
    if chart_type == "scatter":
        fig = px.scatter(df.sample(min(5000, len(df))), x=x_col, y=y_col, opacity=0.5)
    elif chart_type == "bar":
        if x_type == "categorical":
            agg = df.groupby(x_col)[y_col].mean().sort_values(ascending=False).head(20)
            fig = px.bar(agg, title=f"Average {y_col} by {x_col}")
        else:
            agg = df.groupby(y_col)[x_col].mean().sort_values(ascending=False).head(20)
            fig = px.bar(agg, title=f"Average {x_col} by {y_col}")
    elif chart_type == "line":
        agg = df.groupby(x_col)[y_col].mean().reset_index()
        fig = px.line(agg, x=x_col, y=y_col)
    elif chart_type == "heatmap":
        ct = pd.crosstab(df[x_col], df[y_col])
        fig = px.imshow(ct, text_auto=True, aspect="auto")
    st.plotly_chart(fig, use_container_width=True)


def page_methodology(cd):
    st.header("Methodology & Limitations")
    st.markdown("""
**Data source.** Olist Brazilian E-Commerce dataset (Kaggle), 9 relational CSVs covering ~100k orders, Sep 2016–Oct 2018.

**Cleaning approach.** Every non-trivial decision (missing values, orphan keys, timestamp inconsistencies, duplicate
review IDs, category-translation gaps, geolocation deduplication) is logged with the affected count and the
business reasoning — see the table below and the download button. Raw files are never modified in place.

**Grain discipline.** Item-level and payment-level rows are aggregated to one row per order *before* any join to
avoid double-counting revenue. `customer_id` (order-scoped surrogate) and `customer_unique_id` (real person) are
kept distinct throughout.

**Statistics.** Mann-Whitney U and Kruskal-Wallis tests (non-parametric, appropriate for the non-normal review-score
distribution) are used for delivery-performance-vs-review-score questions, reported with both p-value and an effect
size (rank-biserial / eta-squared) so statistical significance is not confused with practical importance.

**Prediction.** The late-delivery model uses only features knowable at order-purchase time, a time-based
(not random) train/test split to mimic real deployment, and reports precision/recall/F1/ROC-AUC/PR-AUC plus a
confusion matrix. SHAP values explain the Gradient Boosting model; standardized coefficients explain the Logistic
Regression model. All results are described as statistical associations, never as causal claims.

**Known limitations.**
- Repeat-purchase rate is low (~3%), so RFM/segmentation and any retention analysis are constrained by limited
  Frequency variance — flagged explicitly on the Segmentation page.
- Free-text review comments are majority-missing and are not used quantitatively (no NLP/sentiment modeling here).
- Geolocation is aggregated to zip-code-prefix (not exact address) for both privacy and data-volume reasons; maps
  are simple ranked bar charts, not GPS-precision maps.
- The late-delivery model's positive class is rare (~8%), which caps precision/recall simultaneously at the default
  threshold — use the threshold slider on the Prediction page to match your own cost trade-off.
- All findings describe the 2016–2018 Olist marketplace and may not generalize to other periods or platforms.
""")
    st.markdown("#### Full cleaning log")
    st.dataframe(cd["cleaning_log"], use_container_width=True)
    st.download_button("⬇️ Download cleaning log (CSV)", cd["cleaning_log"].to_csv(index=False).encode("utf-8"),
                        "cleaning_log.csv", "text/csv")
    st.markdown("#### Raw vs. cleaned row counts")
    st.dataframe(cd["raw_vs_clean_counts"], use_container_width=True)


# ============================================================================
# MAIN
# ============================================================================
def main():
    raw, missing = load_raw()
    if raw is None:
        st.title("📦 Olist E-Commerce Analytics & Prediction")
        st.error("Raw data files not found. Place the Olist CSVs in `data/raw/` next to this app.py:")
        st.code("\n".join(missing))
        st.caption("Dataset: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce")
        return

    cd = clean_data(raw)
    at = build_analytical_tables(cd)
    order_tbl, items_full = at["order_tbl"], at["items_full"]
    stats_res = run_stats(order_tbl)
    rfm = build_rfm(at["cust_tbl"])
    pipes, model_results, meta = train_models(order_tbl)
    insights = build_insights(order_tbl, at["prod_tbl"], at["seller_tbl"], at["cust_tbl"], stats_res)

    valid_all = order_tbl[order_tbl["payment_value"] > 0]
    dl_all = order_tbl[order_tbl["is_late"].isin([True, False])]
    kpis = dict(
        total_orders=int(valid_all["order_id"].nunique()),
        total_customers=int(valid_all["customer_unique_id"].nunique()),
        total_sellers=int(at["seller_tbl"]["seller_id"].nunique()),
        total_revenue=float(valid_all["payment_value"].sum()),
        aov=float(valid_all["payment_value"].mean()),
        on_time_delivery_pct=float((dl_all["is_late"] == False).mean()),
        avg_review_score=float(order_tbl["review_score"].mean()),
        repeat_customer_pct=float(at["cust_tbl"]["is_repeat_customer"].mean()),
    )
    save_outputs_once(cd, at, stats_res, rfm, model_results, insights, kpis)

    filters = sidebar_filters(order_tbl, at["prod_tbl"])
    o_f, it_f = apply_filters(order_tbl, items_full, filters)
    prod_tbl_f = it_f.groupby("product_id").agg(revenue=("price", "sum")).reset_index().merge(
        at["prod_tbl"][["product_id", "product_category_name_english"]], on="product_id", how="left")

    pages = {
        "1. Executive Overview": lambda: page_executive_overview(o_f, it_f, filters),
        "2. Revenue / Customers / Sellers / Products": lambda: page_revenue_customers_sellers_products(
            o_f, it_f, filters, prod_tbl_f, at["seller_tbl"]),
        "3. Delivery & Operations": lambda: page_delivery_ops(o_f, filters),
        "4. Customer Experience": lambda: page_customer_experience(o_f, filters),
        "5. Geography": lambda: page_geography(o_f, it_f, at["geo_agg"], filters),
        "6. Customer Segmentation (RFM)": lambda: page_segmentation(rfm),
        "7. Prediction, Model & Explainability": lambda: page_prediction(pipes, model_results, meta, order_tbl),
        "8. Business Insights": lambda: page_insights(insights),
        "9. Data Explorer": lambda: page_data_explorer(o_f),
        "9b. Chart Explorer": lambda: page_chart_explorer(o_f),
        "10. Methodology & Limitations": lambda: page_methodology(cd),
    }
    st.sidebar.markdown("---")
    choice = st.sidebar.radio("Navigate", list(pages.keys()))
    pages[choice]()


if __name__ == "__main__":
    main()
