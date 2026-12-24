# Project Author & Contributions

**Project:** SegmentAI — Banking Customer Segmentation SaaS Platform  
**Author:** **Eng. Osama Nady** (`@osamanady-ai`)  
**Dataset:** Bank Customer Transactions (`bank_transactions.csv`)  
**Live Demo:** https://segment-ai.streamlit.app  
**GitHub Repository:** https://github.com/osamanady-ai/rout-project

---

## Solo Developer Contributions — Eng. Osama Nady (`@osamanady-ai`)

- **Data Engineering & Quality Audit (`src/preprocessing.py`):** Loaded and audited `1,048,567` raw banking transactions, fixed `DD/MM/YY` date parsing and 2-digit `CustomerDOB` century pivot relative to `2016`, handled sentinel `'1/1/1800'` dates, removed missing-balance and zero-amount rows (`99.69%` retained), imputed missing gender/location labels cleanly, and converted INR values to USD (`1 USD = ₹67.2`, 2016 rate).
- **Feature Engineering & Preprocessing (`src/feature_engineering.py`):** Aggregated customer-level profiles (`881,940` accounts), ran skewness diagnostics, evaluated feature subsets, and selected `["Frequency", "Monetary", "AccountBalance"]` with 1st–99th percentile clipping, `log1p` transform, and `StandardScaler`.
- **Unsupervised ML Modeling & Evaluation (`src/clustering.py`, `src/evaluation.py`, `src/train_pipeline.py`):** Implemented and compared **K-Means**, **MiniBatchKMeans**, **K-Means (`RobustScaler`)**, **Gaussian Mixture Models (GMM)**, and **DBSCAN** across internal validity metrics (Silhouette `0.3733`, Davies-Bouldin `0.8895`, Calinski-Harabasz `586,858.99`, PCA 2D `79.24%`), derived empirical banking segment labels, and exported reproducible model and Parquet/JSON artifacts (`models/`, `data/processed/`).
- **Jupyter Notebook (`notebook/customer_segmentation.ipynb`):** Built and executed the complete academic analysis notebook with visualizations, model comparison sweeps, cluster interpretation, and inference checks.
- **Inference & Analytics Backend (`src/prediction.py`, `src/analytics_service.py`, `src/data_loader.py`, `model/`):** Separated backend analytics, filtering, percentile scoring, report generation, input validation, and batch CSV inference from the UI.
- **Dark AI SaaS Dashboard (`app.py`, `src/ui_theme.py`, `pages/1–7`):** Designed and built the 7-page interactive **SegmentAI** Streamlit platform with custom logo branding, sparkline KPIs, radial gauge rings, interactive PCA 2D/3D charts, searchable Customer Explorer across all `881,940` accounts, live AI Prediction Studio, Business Intelligence playbook, Model Performance diagnostics, and end-to-end Pipeline Manager.
- **Testing, Documentation & Cloud Deployment (`tests/test_pipeline.py`, `README.md`, Streamlit Cloud):** Verified the pipeline with automated `pytest` tests and `AppTest`, published the public GitHub repository, and deployed the live app to Streamlit Cloud.
