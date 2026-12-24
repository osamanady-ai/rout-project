"""End-to-end reproducible training, comparison, and artifact export pipeline
for the Bank Customer Transactions dataset (`bank_transactions.csv`).

Usage:
    python -m src.train_pipeline
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.clustering import (
    derive_segment_labels,
    run_dbscan_sweep,
    run_gmm_sweep,
    run_kmeans_sweep,
    run_minibatch_kmeans_check,
)
from src.evaluation import (
    compute_clustering_metrics,
    compute_per_cluster_silhouette,
    fit_pca_projection,
)
from src.feature_engineering import (
    FEATURE_DESCRIPTIONS,
    MODEL_FEATURES,
    build_customer_features,
    compute_skewness_report,
    fit_feature_preprocessor,
)
from src.preprocessing import clean_transactions, inspect_data_quality, load_raw_data


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def build_eda_summary(clean_df: pd.DataFrame, cust_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute real aggregated EDA summaries from ALL cleaned banking records."""
    daily = (
        clean_df.groupby("TransactionDateStr", as_index=False)
        .agg(
            Amount=("TransactionAmount", "sum"),
            Transactions=("TransactionID", "count"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("TransactionDateStr")
    )
    daily["Amount"] = daily["Amount"].round(2)
    daily["AvgTxAmount"] = (daily["Amount"] / daily["Transactions"]).round(2)

    monthly = (
        clean_df.groupby("TransactionMonth", as_index=False)
        .agg(
            Amount=("TransactionAmount", "sum"),
            Transactions=("TransactionID", "count"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("TransactionMonth")
    )
    monthly["Amount"] = monthly["Amount"].round(2)
    monthly["AvgTxAmount"] = (monthly["Amount"] / monthly["Transactions"]).round(2)

    # Top cities / locations
    loc_stats = (
        clean_df.groupby("CustLocation", as_index=False)
        .agg(
            Customers=("CustomerID", "nunique"),
            Transactions=("TransactionID", "count"),
            Amount=("TransactionAmount", "sum"),
        )
        .sort_values("Amount", ascending=False)
        .head(15)
    )
    loc_stats["Amount"] = loc_stats["Amount"].round(2)
    loc_stats["AmountSharePct"] = (
        loc_stats["Amount"] / clean_df["TransactionAmount"].sum() * 100
    ).round(2)

    # Gender distribution (customer level)
    gender_stats = (
        cust_df.groupby("CustGender", as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            TotalAmount=("Monetary", "sum"),
            MedianBalance=("AccountBalance", "median"),
            MedianSpend=("Monetary", "median"),
        )
        .sort_values("Customers", ascending=False)
    )
    gender_stats["TotalAmount"] = gender_stats["TotalAmount"].round(2)
    gender_stats["CustomerSharePct"] = (
        gender_stats["Customers"] / len(cust_df) * 100
    ).round(2)

    # Age distribution histogram bins (valid ages only)
    valid_ages = cust_df["CustomerAge"].dropna().astype(float)
    age_bins = [15, 22, 28, 35, 45, 55, 65, 101]
    age_labels = ["15–21", "22–27", "28–34", "35–44", "45–54", "55–64", "65+"]
    age_bucket = pd.cut(valid_ages, bins=age_bins, labels=age_labels, right=False)
    age_dist = (
        age_bucket.value_counts()
        .reindex(age_labels, fill_value=0)
        .rename_axis("AgeGroup")
        .reset_index(name="Customers")
    )

    # Day of week & hourly volume
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = (
        clean_df.groupby("DayOfWeek", as_index=False)
        .agg(Transactions=("TransactionID", "count"), Amount=("TransactionAmount", "sum"))
    )
    dow["DayOfWeek"] = pd.Categorical(dow["DayOfWeek"], categories=day_order, ordered=True)
    dow = dow.sort_values("DayOfWeek").dropna(subset=["DayOfWeek"])
    dow["Amount"] = dow["Amount"].round(2)

    hourly = (
        clean_df.groupby("TransactionHour", as_index=False)
        .agg(Transactions=("TransactionID", "count"), Amount=("TransactionAmount", "sum"))
        .sort_values("TransactionHour")
    )
    hourly["Amount"] = hourly["Amount"].round(2)

    # Frequency distribution
    freq_dist = (
        cust_df["Frequency"].value_counts().sort_index().rename_axis("Frequency").reset_index(name="Customers")
    )

    total_amount = float(clean_df["TransactionAmount"].sum())
    total_tx = int(len(clean_df))
    top_10_n = max(1, int(len(cust_df) * 0.10))

    return {
        "currency_symbol": "$",
        "currency_code": "USD",
        "inr_per_usd": 67.2,
        "total_customers": int(len(cust_df)),
        "total_transactions": total_tx,
        "total_amount": round(total_amount, 2),
        "total_balance": round(float(cust_df["AccountBalance"].sum()), 2),
        "total_locations": int(cust_df["CustLocation"].nunique()),
        "avg_tx_amount": round(total_amount / max(total_tx, 1), 2),
        "median_tx_amount": round(float(clean_df["TransactionAmount"].median()), 2),
        "avg_balance_per_customer": round(float(cust_df["AccountBalance"].mean()), 2),
        "median_balance_per_customer": round(float(cust_df["AccountBalance"].median()), 2),
        "avg_spend_per_customer": round(float(cust_df["Monetary"].mean()), 2),
        "median_spend_per_customer": round(float(cust_df["Monetary"].median()), 2),
        "median_customer_age": round(float(valid_ages.median()), 1) if len(valid_ages) else None,
        "repeat_customer_rate_pct": round(float((cust_df["Frequency"] > 1).mean() * 100), 2),
        "top_10_pct_spend_share": round(
            float(cust_df.nlargest(top_10_n, "Monetary")["Monetary"].sum() / cust_df["Monetary"].sum() * 100), 2
        ),
        "top_10_pct_balance_share": round(
            float(cust_df.nlargest(top_10_n, "AccountBalance")["AccountBalance"].sum() / cust_df["AccountBalance"].sum() * 100), 2
        ),
        "daily_trends": daily.to_dict(orient="records"),
        "monthly_trends": monthly.to_dict(orient="records"),
        "location_stats": loc_stats.to_dict(orient="records"),
        "gender_stats": gender_stats.to_dict(orient="records"),
        "age_distribution": age_dist.to_dict(orient="records"),
        "dow_stats": dow.to_dict(orient="records"),
        "hourly_stats": hourly.to_dict(orient="records"),
        "frequency_distribution": freq_dist.to_dict(orient="records"),
    }


def run_pipeline(
    data_path: str | Path | None = None,
    chosen_k: int | None = None,
    scaler_type: str = "standard",
    clip_quantiles: tuple[float, float] | None = (0.01, 0.99),
) -> Dict[str, Any]:
    """Execute complete preprocessing, modeling, evaluation & artifact export pipeline."""
    t0 = time.time()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("1/6 Loading banking dataset...")
    df_raw, encoding, resolved_path = load_raw_data(data_path)
    quality_report = inspect_data_quality(df_raw)
    print(f"    Loaded {resolved_path.name} ({encoding}): {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols")

    print("2/6 Cleaning transactions...")
    clean_df, audit = clean_transactions(
        df_raw,
        source_file=resolved_path.name,
        encoding_used=encoding,
    )
    print(
        f"    Clean rows: {audit.clean_rows:,} ({audit.retention_rate_pct}% retained) | "
        f"Customers: {audit.clean_unique_customers:,} | Volume: ${audit.total_clean_amount:,.2f} (USD equiv.)"
    )

    print("3/6 Engineering customer-level RFM + Wealth features...")
    cust_df, snapshot_date = build_customer_features(clean_df)
    skewness_report = compute_skewness_report(cust_df, MODEL_FEATURES)
    for feat, stats in skewness_report.items():
        print(f"    {feat:22s}: raw={stats['raw_skew']:7.3f} -> log1p={stats['log1p_skew']:7.3f}")

    print(f"4/6 Preprocessing feature matrix (clip={clip_quantiles}, log1p=True, scaler={scaler_type})...")
    X_scaled, scaler, transform_config = fit_feature_preprocessor(
        cust_df,
        features=MODEL_FEATURES,
        use_log1p=True,
        clip_quantiles=clip_quantiles,
        scaler_type=scaler_type,
    )
    X_robust, _, _ = fit_feature_preprocessor(
        cust_df,
        features=MODEL_FEATURES,
        use_log1p=True,
        clip_quantiles=clip_quantiles,
        scaler_type="robust",
    )

    print("5/6 Running clustering sweeps (K-Means, MiniBatchKMeans, GMM, DBSCAN)...")
    km_results, km_models = run_kmeans_sweep(X_scaled, range(2, 9), random_state=RANDOM_STATE, n_init=8)
    print("  --- K-Means (StandardScaler) ---")
    for r in km_results:
        print(
            f"    k={r['k']}: Sil={r['silhouette']:.4f} | DB={r['davies_bouldin']:.4f} | "
            f"CH={r['calinski_harabasz']:,.1f} | Inertia={r['inertia']:,.0f} | "
            f"min%={r['min_cluster_pct']} max%={r['max_cluster_pct']}"
        )

    # Select optimal multi-segment k cleanly maximizing Silhouette across actionable k in 3..5
    if chosen_k is None:
        candidates = [r for r in km_results if r["k"] in (3, 4, 5)]
        chosen_k = int(max(candidates, key=lambda r: r["silhouette"])["k"])

    # RobustScaler sensitivity check at chosen_k
    km_rob_res, _ = run_kmeans_sweep(X_robust, range(chosen_k, chosen_k + 1), random_state=RANDOM_STATE, n_init=8)
    km_rob_sel = km_rob_res[0]

    # MiniBatchKMeans scalability check at chosen_k
    mb_metrics, _ = run_minibatch_kmeans_check(X_scaled, k=chosen_k, random_state=RANDOM_STATE)

    # GMM sweep (fitted on deterministic 80K sample for tractability)
    gmm_results, _ = run_gmm_sweep(X_scaled, range(2, 7), random_state=RANDOM_STATE, fit_sample_size=80000)
    print("  --- GMM (80K deterministic sample, full cov) ---")
    for r in gmm_results:
        print(
            f"    k={r['k']}: Sil={r['silhouette']:.4f} | DB={r['davies_bouldin']:.4f} | "
            f"CH={r['calinski_harabasz']:,.1f} | BIC={r['bic']:,.0f}"
        )

    # DBSCAN grid search (deterministic 12K sample)
    db_results, db_sample_n = run_dbscan_sweep(
        X_scaled,
        eps_values=[0.4, 0.5, 0.6, 0.7, 0.8, 1.0],
        min_samples_values=[10, 15, 25],
        sample_size=12000,
        random_state=RANDOM_STATE,
    )
    valid_db = [r for r in db_results if r["silhouette"] is not None and r["n_clusters"] >= 2 and r["noise_ratio"] <= 0.25]
    best_db = (
        max(valid_db, key=lambda r: (r["silhouette"], -r["noise_ratio"]))
        if valid_db
        else max([r for r in db_results if r["silhouette"] is not None], key=lambda r: r["silhouette"])
    )
    print(
        f"  --- Best DBSCAN ({db_sample_n:,} sample) --- eps={best_db['eps']}, min={best_db['min_samples']}: "
        f"clusters={best_db['n_clusters']}, noise={best_db['noise_ratio']*100:.1f}%, "
        f"Sil={best_db['silhouette']}, CH={best_db['calinski_harabasz']}"
    )

    # Final model & evaluation
    final_kmeans = km_models[chosen_k]
    final_labels = final_kmeans.labels_
    final_metrics = compute_clustering_metrics(X_scaled, final_labels, silhouette_sample_size=15000, random_state=RANDOM_STATE)
    per_cluster_sil = compute_per_cluster_silhouette(X_scaled, final_labels, sample_size=15000, random_state=RANDOM_STATE)
    final_metrics["inertia"] = round(float(final_kmeans.inertia_), 2)
    final_metrics["per_cluster_silhouette"] = per_cluster_sil

    # PCA 2D & 3D (fitted on full matrix, exported on 5,000 stratified sample for fast Plotly rendering)
    _, coords_3d, explained_3d = fit_pca_projection(X_scaled, n_components=3, random_state=RANDOM_STATE)
    explained_2d = explained_3d[:2]

    cust_df["Cluster"] = final_labels.astype(np.int32)
    cluster_to_segment, segment_profiles = derive_segment_labels(cust_df, cluster_col="Cluster")
    cust_df["Segment"] = cust_df["Cluster"].map(cluster_to_segment)
    cust_df["PCA1"] = np.round(coords_3d[:, 0], 4).astype(np.float32)
    cust_df["PCA2"] = np.round(coords_3d[:, 1], 4).astype(np.float32)
    cust_df["PCA3"] = np.round(coords_3d[:, 2], 4).astype(np.float32)

    print(f"\n=== FINAL SELECTED MODEL: K-Means (k={chosen_k}) ===")
    print(f"Silhouette (15K sample): {final_metrics['silhouette']} | DB: {final_metrics['davies_bouldin']} | CH: {final_metrics['calinski_harabasz']:,.2f}")
    print(f"PCA 2D variance: {explained_2d} (total {sum(explained_2d):.2f}%)")
    for name, prof in segment_profiles.items():
        print(
            f"  [C{prof['cluster_id']}] {name:24s} | n={prof['customers']:7,} ({prof['customer_share_pct']:5.1f}%) | "
            f"Vol=${prof['total_revenue']:12,.0f} ({prof['revenue_share_pct']:4.1f}%) | "
            f"Bal=${prof['balance_median']:8,.2f} | R={prof['recency_median']:2.0f}d | F={prof['frequency_mean']:.2f}"
        )

    gmm_same_k = next((r for r in gmm_results if r["k"] == chosen_k), gmm_results[-1])
    comparison_table = [
        {
            "model": f"K-Means (k={chosen_k}, StandardScaler)",
            "n_clusters": final_metrics["n_clusters"],
            "noise_ratio_pct": 0.0,
            "silhouette": final_metrics["silhouette"],
            "davies_bouldin": final_metrics["davies_bouldin"],
            "calinski_harabasz": final_metrics["calinski_harabasz"],
            "selected": True,
            "notes": f"Full {len(cust_df):,} customers; best balance of separation, cluster share & deterministic inference.",
        },
        {
            "model": f"MiniBatchKMeans (k={chosen_k}, StandardScaler)",
            "n_clusters": mb_metrics["n_clusters"],
            "noise_ratio_pct": 0.0,
            "silhouette": mb_metrics["silhouette"],
            "davies_bouldin": mb_metrics["davies_bouldin"],
            "calinski_harabasz": mb_metrics["calinski_harabasz"],
            "selected": False,
            "notes": "Fast streaming approximation (batch_size=4096) on full customer base.",
        },
        {
            "model": f"K-Means (k={chosen_k}, RobustScaler)",
            "n_clusters": km_rob_sel["n_clusters"],
            "noise_ratio_pct": 0.0,
            "silhouette": km_rob_sel["silhouette"],
            "davies_bouldin": km_rob_sel["davies_bouldin"],
            "calinski_harabasz": km_rob_sel["calinski_harabasz"],
            "selected": False,
            "notes": "Alternative scaler sensitivity check after log1p + outlier clipping.",
        },
        {
            "model": f"GMM (k={gmm_same_k['k']}, 80K sample)",
            "n_clusters": gmm_same_k["n_clusters"],
            "noise_ratio_pct": 0.0,
            "silhouette": gmm_same_k["silhouette"],
            "davies_bouldin": gmm_same_k["davies_bouldin"],
            "calinski_harabasz": gmm_same_k["calinski_harabasz"],
            "selected": False,
            "notes": f"Probabilistic full-covariance mixture (BIC={gmm_same_k['bic']:,.0f}).",
        },
        {
            "model": f"DBSCAN (eps={best_db['eps']}, min={best_db['min_samples']}, 12K)",
            "n_clusters": best_db["n_clusters"],
            "noise_ratio_pct": round(best_db["noise_ratio"] * 100, 2),
            "silhouette": best_db["silhouette"],
            "davies_bouldin": best_db["davies_bouldin"],
            "calinski_harabasz": best_db["calinski_harabasz"],
            "selected": False,
            "notes": "Evaluated on 12K sample; continuous banking features lack crisp density gaps.",
        },
    ]

    print("6/6 Exporting models & processed artifacts...")
    feature_config = {
        **transform_config,
        "random_state": RANDOM_STATE,
        "model_type": "KMeans",
        "dataset_type": "banking",
        "currency_symbol": "$",
        "currency_code": "USD",
        "inr_per_usd": 67.2,
        "chosen_k": chosen_k,
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "skewness_report": skewness_report,
        "cluster_to_segment": {int(k): v for k, v in cluster_to_segment.items()},
        "segment_profiles": segment_profiles,
        "final_metrics": final_metrics,
        "pca_explained_2d_pct": explained_2d,
        "pca_explained_3d_pct": explained_3d,
        "dataset_source": resolved_path.name,
        "total_customers_trained": int(len(cust_df)),
        "total_volume_trained": round(float(cust_df["Monetary"].sum()), 2),
        "total_balance_trained": round(float(cust_df["AccountBalance"].sum()), 2),
    }

    joblib.dump(final_kmeans, MODELS_DIR / "kmeans_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(feature_config, MODELS_DIR / "feature_config.pkl")

    # Remove stale retail CSV if present
    stale_csv = PROCESSED_DIR / "rfm_segmented.csv"
    if stale_csv.exists():
        stale_csv.unlink()

    # Save full customer base as compact Parquet for instant Customer Explorer lookups!
    cust_df.to_parquet(PROCESSED_DIR / "customers_segmented.parquet", index=False)

    # Save deterministic stratified 6,000-customer sample for silky-smooth interactive Plotly visuals
    rng = np.random.default_rng(RANDOM_STATE)
    sample_parts = []
    target_per_seg = max(500, 6000 // chosen_k)
    for seg_name in segment_profiles.keys():
        sub = cust_df[cust_df["Segment"] == seg_name]
        n_take = min(len(sub), target_per_seg)
        sample_parts.append(sub.sample(n=n_take, random_state=RANDOM_STATE))
    scatter_sample = pd.concat(sample_parts, ignore_index=True)
    scatter_sample.to_csv(PROCESSED_DIR / "scatter_sample.csv", index=False)

    eda_summary = build_eda_summary(clean_df, cust_df)
    model_comparison = {
        "chosen_k": chosen_k,
        "kmeans_sweep": km_results,
        "gmm_sweep": gmm_results,
        "dbscan_sweep": db_results,
        "dbscan_sample_n": db_sample_n,
        "best_dbscan": best_db,
        "comparison_table": comparison_table,
        "final_metrics": final_metrics,
        "pca_explained_2d_pct": explained_2d,
        "pca_explained_3d_pct": explained_3d,
        "skewness_report": skewness_report,
    }

    (PROCESSED_DIR / "cleaning_summary.json").write_text(
        json.dumps({"quality_report": quality_report, "audit": audit.to_dict()}, indent=2),
        encoding="utf-8",
    )
    (PROCESSED_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    (PROCESSED_DIR / "model_comparison.json").write_text(json.dumps(model_comparison, indent=2), encoding="utf-8")
    (PROCESSED_DIR / "segment_profiles.json").write_text(json.dumps(segment_profiles, indent=2), encoding="utf-8")

    print(f"Done in {time.time() - t0:.1f}s! Artifacts saved to {MODELS_DIR} and {PROCESSED_DIR}")
    return feature_config


if __name__ == "__main__":
    run_pipeline()
