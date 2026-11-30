"""Monthly acquisition-cohort retention."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Sequential blue ramp (light -> dark), steps 100..700 of the reference palette.
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE = "#fcfcfb"
TEXT, TEXT_2 = "#0b0b0b", "#52514e"


def add_cohort_columns(df: pd.DataFrame) -> pd.DataFrame:
    first = df.groupby("customer_unique_id")["order_month"].transform("min")
    out = df.assign(cohort=first)
    out["months_since"] = (out["order_month"] - out["cohort"]).apply(lambda d: d.n)
    return out


def retention_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Share of each cohort that purchased in month k after their first month.

    Returns (rates, cohort_sizes). Cells the data can't observe yet (cohort +
    k is past the last month) are NaN, not 0, so censoring isn't misread as churn.
    """
    c = add_cohort_columns(df)
    active = (
        c.groupby(["cohort", "months_since"])["customer_unique_id"].nunique()
        .unstack(fill_value=0)
    )
    last = df["order_month"].max()
    # A month where no cohort bought anything still needs a column (as 0).
    active = active.reindex(columns=range((last - active.index.min()).n + 1), fill_value=0)
    sizes = active[0]
    rates = active.div(sizes, axis=0)

    for cohort in rates.index:
        horizon = (last - cohort).n
        rates.loc[cohort, rates.columns > horizon] = np.nan
    return rates, sizes


def repeat_within(df: pd.DataFrame, months: int) -> float:
    """Share of customers who place a 2nd order on a later day within N months
    of their first, among cohorts old enough to have N full months observed.
    Same-day second orders are excluded: they are split checkouts, not returns."""
    first = df.groupby("customer_unique_id")["purchased_at"].min().rename("first_at")
    d = df.join(first, on="customer_unique_id")
    end = df["purchased_at"].max()
    eligible = first[first + pd.DateOffset(months=months) <= end].index
    later = d[
        d["customer_unique_id"].isin(eligible)
        & (d["purchased_at"].dt.normalize() > d["first_at"].dt.normalize())
        & (d["purchased_at"] <= d["first_at"] + pd.DateOffset(months=months))
    ]
    return later["customer_unique_id"].nunique() / len(eligible)


def plot_heatmap(rates: pd.DataFrame, sizes: pd.Series, path) -> None:
    """Static PNG. Month 0 is 100% by definition, so it's excluded from the
    colour scale (it would wash every other cell to the lightest step)."""
    body = rates.drop(columns=0)
    vmax = np.nanpercentile(body.values, 98)
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    cmap.set_bad(SURFACE)

    fig, ax = plt.subplots(figsize=(13, 8.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(np.ma.masked_invalid(body.values * 100), cmap=cmap,
                   vmin=0, vmax=vmax * 100, aspect="auto")

    for (i, j), v in np.ndenumerate(body.values):
        if np.isnan(v):
            continue
        dark = v > vmax * 0.6
        ax.text(j, i, f"{v*100:.2f}", ha="center", va="center", fontsize=6.5,
                color="#ffffff" if dark else TEXT_2)

    ax.set_xticks(range(body.shape[1]), [str(c) for c in body.columns], fontsize=8, color=TEXT_2)
    ax.set_yticks(range(body.shape[0]),
                  [f"{p.strftime('%b %Y')}  (n={sizes[p]:,})" for p in body.index],
                  fontsize=8, color=TEXT_2)
    ax.set_xlabel("Months since first purchase", color=TEXT_2, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, body.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, body.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)

    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% of cohort purchasing that month", color=TEXT_2, fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=TEXT_2, length=0)

    fig.suptitle("Monthly cohort retention, Olist, Jan 2017 to Aug 2018",
                 x=0.06, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    ax.set_title("Share of each first-purchase cohort that bought again in month k. "
                 "Blank cells are not yet observable.",
                 loc="left", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
