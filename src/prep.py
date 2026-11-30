"""Load the Olist tables and build one clean order-level table.

Every downstream analysis (cohorts, RFM, LTV) reads from `load_orders()`,
so the business definitions live here in one place:

* A "customer" is `customer_unique_id`. Olist issues a fresh `customer_id`
  per order, so grouping by `customer_id` makes everyone look one-time.
* A "purchase" is any order not canceled or unavailable. Orders still in
  shipped/invoiced/processing at export time were real purchases.
* Order value is the sum of payments (items + freight, incl. vouchers), in BRL.
* The analysis window is Jan 2017 - Aug 2018. 2016 has ~330 orders (platform
  launch) and Sep/Oct 2018 have ~20 (export cut-off), so both would distort
  the cohort rates.
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

EXCLUDED_STATUSES = {"canceled", "unavailable"}
WINDOW_START = "2017-01-01"
WINDOW_END = "2018-09-01"  # exclusive


def load_orders() -> pd.DataFrame:
    """One row per purchase: customer, timestamp, month, value."""
    orders = pd.read_csv(
        RAW / "olist_orders_dataset.csv",
        usecols=["order_id", "customer_id", "order_status", "order_purchase_timestamp"],
        parse_dates=["order_purchase_timestamp"],
    )
    customers = pd.read_csv(
        RAW / "olist_customers_dataset.csv",
        usecols=["customer_id", "customer_unique_id", "customer_state"],
    )
    payments = (
        pd.read_csv(RAW / "olist_order_payments_dataset.csv")
        .groupby("order_id", as_index=False)["payment_value"].sum()
        .rename(columns={"payment_value": "order_value"})
    )

    df = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(payments, on="order_id", how="inner")  # drops the 1 order with no payment
        .rename(columns={"order_purchase_timestamp": "purchased_at"})
    )
    df = df[~df["order_status"].isin(EXCLUDED_STATUSES)]
    df = df[(df["purchased_at"] >= WINDOW_START) & (df["purchased_at"] < WINDOW_END)]
    df["order_month"] = df["purchased_at"].dt.to_period("M")

    return df[
        ["order_id", "customer_unique_id", "customer_state",
         "purchased_at", "order_month", "order_value"]
    ].reset_index(drop=True)


def snapshot_date(df: pd.DataFrame) -> pd.Timestamp:
    """'Today' for recency: the day after the last purchase in the window."""
    return df["purchased_at"].max().normalize() + pd.Timedelta(days=1)
