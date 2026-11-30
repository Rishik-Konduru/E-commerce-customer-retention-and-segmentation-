"""Run the full retention + RFM + LTV analysis and write everything to outputs/.

    python run_analysis.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cohorts import plot_heatmap, repeat_within, retention_matrix  # noqa: E402
from ltv import ltv_table  # noqa: E402
from prep import load_orders, snapshot_date  # noqa: E402
from rfm import SEGMENT_ORDER, compute_rfm, segment_summary  # noqa: E402

OUT = ROOT / "outputs"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load_orders()
    snap = snapshot_date(df)

    # Retention
    rates, sizes = retention_matrix(df)
    rates.to_csv(OUT / "cohort_retention.csv", index_label="cohort")
    plot_heatmap(rates, sizes, OUT / "cohort_retention_heatmap.png")
    days = df.assign(d=df["purchased_at"].dt.normalize()).groupby("customer_unique_id")["d"].nunique()

    # RFM + LTV
    rfm = compute_rfm(df, snap)
    seg = segment_summary(rfm)
    ltv = ltv_table(rfm, df).reindex(seg.index)
    seg.join(ltv.drop(columns="customers")).to_csv(OUT / "segments.csv")
    rfm.to_csv(OUT / "rfm_customers.csv")

    summary = {
        "orders": int(len(df)),
        "customers": int(df["customer_unique_id"].nunique()),
        "snapshot": str(snap.date()),
        "repeat_share_ever": float((days > 1).mean()),
        "repeat_within": {m: repeat_within(df, m) for m in (3, 6, 12)},
        "mean_month_k_retention": {int(k): float(rates[k].mean()) for k in (1, 3, 6, 12)},
        "cohort_sizes": {str(k): int(v) for k, v in sizes.items()},
        "retention": {str(c): [None if v != v else round(float(v), 5) for v in row]
                      for c, row in rates.iterrows()},
        "segments": json.loads(seg.join(ltv.drop(columns="customers")).reset_index()
                               .to_json(orient="records")),
        "segment_order": SEGMENT_ORDER,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(seg.join(ltv.drop(columns="customers")).round(3).to_string())


if __name__ == "__main__":
    main()
