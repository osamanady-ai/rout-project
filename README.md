# SegmentAI — Banking Customer Segmentation SaaS Platform

An end-to-end **Machine Learning & Dark AI SaaS Analytics Platform** trained on **`bank_transactions.csv`** (**1,048,567** banking transactions across **884,265** unique accounts, `2016-08-01` to `2016-10-21`).

- **Currency:** USD (`$`, converted from INR using the documented 2016 average rate: `1 USD = ₹67.2`)
- **Features:** `["Frequency", "Monetary", "AccountBalance"]`
- **Selected Model:** **K-Means (`k = 4`, `StandardScaler`)** — Silhouette **`0.3733`**, Davies-Bouldin **`0.8895`**, Calinski-Harabasz **`586,858.99`**, PCA 2D variance **`79.24%`**
- **Live Demo:** https://segment-ai.streamlit.app
- **GitHub Repository:** https://github.com/osamanady-ai/rout-project

---

## Verified Key Results

### Cleaning Summary
- Raw rows: `1,048,567` → Clean rows: **`1,045,289` (`99.69%` retained)**
- Active customers: **`881,940`** · Total volume: **`$24,493,211.71` USD**

### Optimal `k` Selection (`Frequency`, `Monetary`, `AccountBalance`)
| k | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | Segment Sizes |
| :-: | ---: | ---: | ---: | :--- |
| 2 | 0.4795 | 0.9069 | 460,630 | `83.8% / 16.2%` *(too coarse)* |
| 3 | 0.3643 | 0.9875 | 563,423 | `44.1% / 39.7% / 16.2%` |
| **4 *(Selected)*** | **0.3733** | **0.8895** | **586,859** | **`39.5% / 28.8% / 15.9% / 15.7%`** |
| 5 | 0.3402 | 0.9451 | 537,403 | `31.8% / ... / 12.3%` |
| 6 | 0.3469 | 0.8436 | 520,686 | `24.3% / ... / 10.6%` |

Dropping noisy `Recency` (narrow 55-day snapshot) and collinear `AvgTransactionAmount` boosted Silhouette from **`0.2750 → 0.3733`**, lowered Davies-Bouldin from **`1.1694 → 0.8895`**, nearly doubled Calinski-Harabasz (**`310,746 → 586,859`**), and lifted PCA 2D explained variance from **`66.94% → 79.24%`**.

### Derived Customer Segments (K-Means `k = 4`)
| Segment | Cluster | Customers | Share % | Volume ($) | Vol % | Median Bal ($) | Mean Freq |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VIP Wealth Customers** | C1 | 254,259 | 28.8% | **$14,697,083** | **60.0%** | **$695.87** | 1.00 |
| **Repeat Active Customers** | C2 | 140,694 | 15.9% | $7,147,357 | 29.2% | $260.99 | **2.15** |
| **Core Everyday Customers** | C3 | 348,396 | 39.5% | $1,331,201 | 5.4% | $262.90 | 1.00 |
| **Near-Zero Balance** | C0 | 138,591 | 15.7% | $1,317,570 | 5.4% | $5.47 | 1.02 |

---

## Run Locally

```bash
pip install -r requirements.txt
python -m src.train_pipeline   # optional (artifacts already exported)
pytest -v
streamlit run app.py
```
