# Dataset Reference — Bank Customer Transactions (`bank_transactions.csv`)

This project segments real banking customers using **1,048,567 transactional records** across **884,265 unique accounts** (`2016-08-01` to `2016-10-21`, Indian Rupees `INR ₹`).

## Schema

| Column | Description |
| :--- | :--- |
| `TransactionID` | Unique identifier per transaction (`T1`, `T2`, ...). |
| `CustomerID` | Unique banking customer identifier (`C5841053`, ...). |
| `CustomerDOB` | Date of birth (`DD/MM/YY`); includes sentinel `'1/1/1800'` and missing values handled during cleaning. |
| `CustGender` | Customer gender (`M`, `F`, `T`, or missing). |
| `CustLocation` | Customer city/location. |
| `CustAccountBalance` | Customer account balance in INR (`₹`). |
| `TransactionDate` | Transaction date (`DD/MM/YY`). |
| `TransactionTime` | Transaction time encoded as `HHMMSS` integer. |
| `TransactionAmount (INR)` | Transaction amount in INR (`₹`). |

## Generated Artifacts (`data/processed/`)

After running `python -m src.train_pipeline`:

- `customers_segmented.parquet`: Full cleaned & segmented customer population (~882K rows) for instant search & lookup.
- `scatter_sample.csv`: Deterministic stratified 6,000-customer sample with PCA 2D/3D coordinates for fast Plotly rendering.
- `cleaning_summary.json`: Exact data quality audit & row-by-row cleaning counts.
- `eda_summary.json`: Full-population daily trends, top cities, demographics, age buckets, and hourly activity.
- `model_comparison.json`: Sweep results for K-Means, MiniBatchKMeans, GMM (80K sample), and DBSCAN (12K sample).
- `segment_profiles.json`: Data-derived banking segment summaries and recommendations.
