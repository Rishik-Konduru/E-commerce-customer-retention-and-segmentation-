"""RFM scoring and segmentation.

R = days since last purchase (scored 1-5 by quintile, 5 = most recent)
F = number of distinct purchase *days* (raw count; two orders on the same day
    are one split checkout, not a return visit)
M = total spend in BRL (scored 1-5 by quintile, 5 = highest)

F is deliberately NOT quintile-scored: ~98% of Olist customers have F = 1, so
quintile edges would all collapse onto 1 and the score would carry no signal.
"""
import pandas as pd

SEGMENT_ORDER = [
    "Champions", "Loyal", "Promising", "New", "Big spenders",
    "Needs attention", "At risk", "Hibernating", "Lost",
]


def compute_rfm(df: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    g = (
        df.assign(day=df["purchased_at"].dt.normalize())
        .groupby("customer_unique_id")
        .agg(last_purchase=("purchased_at", "max"),
             first_purchase=("purchased_at", "min"),
             frequency=("day", "nunique"),
             monetary=("order_value", "sum"))
    )
    g["recency_days"] = (snapshot - g["last_purchase"]).dt.days
    g["tenure_days"] = (snapshot - g["first_purchase"]).dt.days
    # rank(method="first") breaks ties so qcut always gets 5 non-empty bins
    g["r_score"] = pd.qcut(g["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    g["m_score"] = pd.qcut(g["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    g["segment"] = [assign_segment(r, f, m) for r, f, m in zip(g["r_score"], g["frequency"], g["m_score"])]
    return g


def assign_segment(r_score: int, frequency: int, m_score: int) -> str:
    """Map one customer's (R score 1-5, raw purchase-day count, M score 1-5)
    to one of the names in SEGMENT_ORDER."""
    # TODO(human): implement the segment rules.
    raise NotImplementedError


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    s = rfm.groupby("segment").agg(
        customers=("frequency", "size"),
        avg_recency_days=("recency_days", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_spend=("monetary", "mean"),
        total_spend=("monetary", "sum"),
    )
    s["share_customers"] = s["customers"] / s["customers"].sum()
    s["share_revenue"] = s["total_spend"] / s["total_spend"].sum()
    return s.reindex([x for x in SEGMENT_ORDER if x in s.index])
