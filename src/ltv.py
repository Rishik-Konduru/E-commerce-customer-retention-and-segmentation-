"""Segment-level lifetime value, measured by backtest rather than formula.

The textbook formula (AOV x purchase frequency x expected lifespan) needs a
lifespan, and with a ~3% repeat rate any lifespan you pick dominates the answer.
Instead:

1. Freeze the data at CUTOFF and segment customers using only orders before it.
2. Watch what each segment actually spends over the next HORIZON months.
3. That observed forward spend per customer is the segment's expected
   12-month future value. LTV = spend to date + expected future value.

Assumption to state in any write-up: segment behaviour in Sep 2017 - Aug 2018
is representative of the next 12 months for today's segments.
"""
import pandas as pd

from rfm import compute_rfm

CUTOFF = pd.Timestamp("2017-09-01")
HORIZON_MONTHS = 12


def forward_value_by_segment(df: pd.DataFrame) -> pd.DataFrame:
    end = CUTOFF + pd.DateOffset(months=HORIZON_MONTHS)
    before = df[df["purchased_at"] < CUTOFF]
    after = df[(df["purchased_at"] >= CUTOFF) & (df["purchased_at"] < end)]

    calib = compute_rfm(before, CUTOFF)
    fwd = after.groupby("customer_unique_id").agg(
        fwd_orders=("order_id", "nunique"), fwd_spend=("order_value", "sum"))
    calib = calib.join(fwd).fillna({"fwd_orders": 0, "fwd_spend": 0.0})

    return calib.groupby("segment").agg(
        backtest_customers=("fwd_spend", "size"),
        fwd_repurchase_rate=("fwd_orders", lambda x: (x > 0).mean()),
        fwd_value_12m=("fwd_spend", "mean"),
    )


def ltv_table(rfm_now: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Join today's segments to the backtest's forward value."""
    fwd = forward_value_by_segment(df)
    now = rfm_now.groupby("segment").agg(
        customers=("monetary", "size"), spend_to_date=("monetary", "mean"))
    t = now.join(fwd, how="left")
    t["ltv_estimate"] = t["spend_to_date"] + t["fwd_value_12m"]
    t["segment_future_value"] = t["customers"] * t["fwd_value_12m"]
    return t
