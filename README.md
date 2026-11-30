# Olist e-commerce: customer retention and RFM segmentation

How many customers come back to buy again, and which customers are worth
the most? This project uses the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce):
about 100k orders across 9 linked tables.

## Questions

1. **Retention:** what share of customers buy again? Shown as a monthly cohort retention heatmap.
2. **Segments:** sort customers into RFM groups (Champions, At risk, Lost and others)
   and estimate the lifetime value of each group.

## Findings so far

Customers who placed their first order between Jan 2017 and Aug 2018 (94,707 customers, 97,910 orders):

| Metric | Value |
|---|---|
| Customers who ever bought on a second day | **2.2%** |
| Bought again within 3 / 6 / 12 months | 1.3% / 2.0% / 3.4% |
| Average share of a cohort buying in month 1 / 3 / 6 / 12 | 0.48% / 0.25% / 0.26% / 0.22% |

![Cohort retention heatmap](outputs/cohort_retention_heatmap.png)

Olist is almost entirely a one-purchase business. No first-purchase cohort
retains noticeably better than another, so the low repeat rate looks
structural rather than seasonal.

RFM segments and lifetime value: *in progress.*

## Method notes

- **Who is a customer.** `customer_unique_id` identifies a person. Olist
  issues a new `customer_id` for every order, so grouping by `customer_id`
  makes retention look like 0%.
- **What counts as a purchase.** Every order except canceled and
  unavailable ones. Two orders on the same day count as one visit; they are
  split checkouts, not return trips.
- **Time window.** Jan 2017 to Aug 2018. 2016 (the platform launch) and
  Sep/Oct 2018 (the export cut-off) have too few orders and would distort
  the rates.
- **Months not observed yet.** On the heatmap these are left blank, not
  shown as 0%. Month 0 is 100% by definition, so it is left off the colour scale.
- **RFM.** Recency and spend are scored 1–5 by quintile. Frequency is kept
  as a raw count because about 98% of customers have exactly one purchase,
  which leaves nothing for quintiles to separate.
- **Lifetime value (LTV), measured by a backtest.** The data is frozen at
  1 Sep 2017 and customers are grouped using only what was known then. The
  next 12 months of what each group actually spent gives its expected future
  value. LTV = spend to date + expected 12-month future value. Values are in
  BRL and measure order value (GMV), not Olist's margin.

## Run it

```bash
pip install -r requirements.txt

# Download the data from Kaggle into data/raw/
mkdir -p data/raw
curl -L -o data/raw/olist.zip https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce
unzip data/raw/olist.zip -d data/raw && rm data/raw/olist.zip

python run_analysis.py
```

The results go to `outputs/`: the heatmap, `cohort_retention.csv`,
`segments.csv` and `summary.json`.

## Layout

```
src/prep.py      load the data and apply the definitions above
src/cohorts.py   cohort retention table, repeat rates, heatmap
src/rfm.py       RFM scores and segment rules
src/ltv.py       lifetime value backtest by segment
run_analysis.py  runs everything and writes outputs/
```
