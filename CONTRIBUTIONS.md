# Team Contributions

**Project:** Customer Segmentation System (Medium Difficulty — Team of 2)  
**Dataset:** UCI Online Retail Dataset

> Update the placeholder names and GitHub handles below before final submission.

## Member 1 — Data Engineering & Machine Learning Pipeline
*Name:* `Member 1 Name` (`@github-handle-1`)

- Dataset loading, encoding handling, and comprehensive data quality audit (`src/preprocessing.py`).
- Cleaning pipeline: duplicate removal, missing `CustomerID` handling, cancelled invoice separation, invalid quantity/price filtering, and non-merchandise stock code cleanup.
- Customer-level RFM & behavioral feature engineering (`src/feature_engineering.py`), skewness diagnostics, `log1p` transformation, outlier winsorization, and scaling.
- Model experimentation and comparison across K-Means (Elbow & Silhouette), Gaussian Mixture Models (BIC/AIC), and DBSCAN (`src/clustering.py`, `src/evaluation.py`).
- Data-driven segment interpretation and model artifact export (`src/train_pipeline.py`, `models/`).
- Exploratory analysis and experiment storytelling in `notebook/customer_segmentation.ipynb`.

## Member 2 — Application Architecture, UI/UX & Deployment
*Name:* `Member 2 Name` (`@github-handle-2`)

- Inference module and input validation (`src/prediction.py`, `model/predict.py`, `model/preprocess.py`).
- Design system, CSS theme, and Plotly visualization styling (`src/ui_theme.py`, `.streamlit/config.toml`).
- Multi-page Streamlit analytics dashboard (`app.py`, `pages/1_Overview.py` through `pages/5_Business_Insights.py`), including interactive filters, Customer ID lookup, live prediction form, and batch CSV scoring.
- Shared cached data/model loading layer (`src/data_loader.py`).
- Automated test suite (`tests/test_pipeline.py`), documentation (`README.md`, `data/README.md`), and deployment configuration.
