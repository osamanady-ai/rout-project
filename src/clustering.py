"""Clustering algorithms, sweeps, and data-driven USD banking segment labeling."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from src.evaluation import compute_clustering_metrics


SEGMENT_COLORS: Dict[str, str] = {
    "VIP Wealth Customers": "#7C5CFF",
    "Repeat Active Customers": "#38BDF8",
    "Core Everyday Customers": "#10B981",
    "Near-Zero Balance": "#F43F5E",
    "Low-Spend Inactive": "#F59E0B",
    "Affluent Savers": "#2DD4BF",
}


def run_kmeans_sweep(
    X: np.ndarray,
    k_range: range = range(2, 9),
    random_state: int = 42,
    n_init: int = 10,
    silhouette_sample_size: int = 15000,
) -> Tuple[List[Dict[str, Any]], Dict[int, KMeans]]:
    results: List[Dict[str, Any]] = []
    models: Dict[int, KMeans] = {}
    for k in k_range:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(X)
        metrics = compute_clustering_metrics(
            X, labels, silhouette_sample_size=silhouette_sample_size, random_state=random_state
        )
        metrics["k"] = int(k)
        metrics["inertia"] = round(float(model.inertia_), 2)
        results.append(metrics)
        models[int(k)] = model
    return results, models


def run_minibatch_kmeans_check(
    X: np.ndarray,
    k: int,
    random_state: int = 42,
    silhouette_sample_size: int = 15000,
) -> Tuple[Dict[str, Any], MiniBatchKMeans]:
    model = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=4096, n_init=10)
    labels = model.fit_predict(X)
    metrics = compute_clustering_metrics(
        X, labels, silhouette_sample_size=silhouette_sample_size, random_state=random_state
    )
    metrics["k"] = int(k)
    metrics["inertia"] = round(float(model.inertia_), 2)
    return metrics, model


def run_gmm_sweep(
    X: np.ndarray,
    k_range: range = range(2, 7),
    random_state: int = 42,
    covariance_type: str = "full",
    fit_sample_size: int = 80000,
    silhouette_sample_size: int = 15000,
) -> Tuple[List[Dict[str, Any]], Dict[int, GaussianMixture]]:
    rng = np.random.default_rng(random_state)
    X_fit = X[rng.choice(len(X), size=fit_sample_size, replace=False)] if len(X) > fit_sample_size else X
    results: List[Dict[str, Any]] = []
    models: Dict[int, GaussianMixture] = {}
    for k in k_range:
        model = GaussianMixture(n_components=k, covariance_type=covariance_type, random_state=random_state, n_init=3)
        labels = model.fit_predict(X_fit)
        metrics = compute_clustering_metrics(
            X_fit, labels, silhouette_sample_size=silhouette_sample_size, random_state=random_state
        )
        metrics["k"] = int(k)
        metrics["bic"] = round(float(model.bic(X_fit)), 2)
        metrics["aic"] = round(float(model.aic(X_fit)), 2)
        metrics["fit_sample_n"] = int(len(X_fit))
        results.append(metrics)
        models[int(k)] = model
    return results, models


def compute_k_distance_curve(X: np.ndarray, min_samples: int = 12, sample_size: int = 12000, random_state: int = 42) -> np.ndarray:
    if len(X) > sample_size:
        rng = np.random.default_rng(random_state)
        X_s = X[rng.choice(len(X), size=sample_size, replace=False)]
    else:
        X_s = X
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X_s)
    distances, _ = nn.kneighbors(X_s)
    return np.sort(distances[:, -1])


def run_dbscan_sweep(
    X: np.ndarray,
    eps_values: List[float] | None = None,
    min_samples_values: List[int] | None = None,
    sample_size: int = 12000,
    random_state: int = 42,
) -> Tuple[List[Dict[str, Any]], int]:
    if eps_values is None:
        eps_values = [0.35, 0.5, 0.65, 0.8, 1.0]
    if min_samples_values is None:
        min_samples_values = [10, 15, 25]
    if len(X) > sample_size:
        rng = np.random.default_rng(random_state)
        X_s = X[rng.choice(len(X), size=sample_size, replace=False)]
    else:
        X_s = X
    results: List[Dict[str, Any]] = []
    for eps in eps_values:
        for min_samples in min_samples_values:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X_s)
            metrics = compute_clustering_metrics(X_s, labels, exclude_noise=True, silhouette_sample_size=None)
            metrics["eps"] = float(eps)
            metrics["min_samples"] = int(min_samples)
            metrics["sample_n"] = int(len(X_s))
            results.append(metrics)
    return results, int(len(X_s))


def derive_segment_labels(
    customer_df: pd.DataFrame,
    cluster_col: str = "Cluster",
) -> Tuple[Dict[int, str], Dict[str, Dict[str, Any]]]:
    """Derive accurate banking segment labels strictly from actual cluster distributions (USD)."""
    stats = (
        customer_df.groupby(cluster_col)
        .agg(
            customers=("CustomerID", "count"),
            recency_median=("Recency", "median"),
            recency_mean=("Recency", "mean"),
            frequency_median=("Frequency", "median"),
            frequency_mean=("Frequency", "mean"),
            monetary_median=("Monetary", "median"),
            monetary_mean=("Monetary", "mean"),
            total_revenue=("Monetary", "sum"),
            total_balance=("AccountBalance", "sum"),
            avg_tx_median=("AvgTransactionAmount", "median"),
            avg_tx_mean=("AvgTransactionAmount", "mean"),
            balance_median=("AccountBalance", "median"),
            balance_mean=("AccountBalance", "mean"),
            age_median=("CustomerAge", "median"),
        )
        .reset_index()
    )

    n_clusters = len(stats)
    total_customers = float(len(customer_df))
    total_rev = float(customer_df["Monetary"].sum())
    total_bal = float(customer_df["AccountBalance"].sum())

    # Assign labels by real behavioral traits (no arbitrary cluster IDs!)
    assigned: Dict[int, str] = {}
    remaining = set(stats[cluster_col].astype(int).tolist())

    # 1. Identify Near-Zero Balance cluster if median balance is extremely low (< $15)
    min_bal_row = stats.loc[stats["balance_median"].idxmin()]
    if float(min_bal_row["balance_median"]) < 15.0 and n_clusters >= 4:
        cid = int(min_bal_row[cluster_col])
        assigned[cid] = "Near-Zero Balance"
        remaining.discard(cid)

    # 2. Identify Repeat Active Customers (highest mean Frequency > 1.35)
    rem_df = stats[stats[cluster_col].isin(remaining)]
    if not rem_df.empty:
        max_freq_row = rem_df.loc[rem_df["frequency_mean"].idxmax()]
        if float(max_freq_row["frequency_mean"]) > 1.35:
            cid = int(max_freq_row[cluster_col])
            assigned[cid] = "Repeat Active Customers"
            remaining.discard(cid)

    # 3. Rank remaining clusters by Monetary + Balance value
    rem_list = stats[stats[cluster_col].isin(remaining)].copy()
    rem_list["wealth_score"] = (
        rem_list["balance_median"].rank(pct=True) * 0.5
        + rem_list["monetary_median"].rank(pct=True) * 0.5
    )
    rem_list = rem_list.sort_values("wealth_score", ascending=False)

    fallback_pool = ["VIP Wealth Customers", "Core Everyday Customers", "Low-Spend Inactive", "Affluent Savers"]
    for i, (_, row) in enumerate(rem_list.iterrows()):
        cid = int(row[cluster_col])
        assigned[cid] = fallback_pool[i] if i < len(fallback_pool) else f"Segment {i + 1}"

    # Compute value ranking for display order
    g_bal = customer_df["AccountBalance"].std() or 1.0
    g_mon = customer_df["Monetary"].std() or 1.0
    g_frq = customer_df["Frequency"].std() or 1.0
    stats["value_score"] = (
        0.35 * (stats["balance_mean"] - customer_df["AccountBalance"].mean()) / g_bal
        + 0.35 * (stats["monetary_mean"] - customer_df["Monetary"].mean()) / g_mon
        + 0.30 * (stats["frequency_mean"] - customer_df["Frequency"].mean()) / g_frq
    )
    stats = stats.sort_values("value_score", ascending=False).reset_index(drop=True)

    segment_profiles: Dict[str, Dict[str, Any]] = {}
    for idx, row in stats.iterrows():
        cid = int(row[cluster_col])
        label = assigned[cid]
        cust_cnt = int(row["customers"])
        seg_rev = float(row["total_revenue"])
        seg_bal = float(row["total_balance"])
        bal_med = float(row["balance_median"])
        mon_med = float(row["monetary_median"])
        freq_mean = float(row["frequency_mean"])
        rec_med = float(row["recency_median"])
        avg_tx_med = float(row["avg_tx_median"])

        desc, strat, actions = _banking_guidance(
            label,
            bal_med=bal_med,
            mon_med=mon_med,
            freq_mean=freq_mean,
            rec_med=rec_med,
            cust_share=cust_cnt / total_customers * 100,
            rev_share=seg_rev / max(total_rev, 1e-9) * 100,
            bal_share=seg_bal / max(total_bal, 1e-9) * 100,
        )

        segment_profiles[label] = {
            "cluster_id": cid,
            "color": SEGMENT_COLORS.get(label, "#7C5CFF"),
            "rank": int(idx + 1),
            "value_score": round(float(row["value_score"]), 3),
            "customers": cust_cnt,
            "customer_share_pct": round(cust_cnt / total_customers * 100, 2),
            "total_revenue": round(seg_rev, 2),
            "revenue_share_pct": round(seg_rev / max(total_rev, 1e-9) * 100, 2),
            "total_balance": round(seg_bal, 2),
            "balance_share_pct": round(seg_bal / max(total_bal, 1e-9) * 100, 2),
            "revenue_per_customer": round(seg_rev / max(cust_cnt, 1), 2),
            "recency_median": round(rec_med, 1),
            "recency_mean": round(float(row["recency_mean"]), 1),
            "frequency_median": round(float(row["frequency_median"]), 1),
            "frequency_mean": round(freq_mean, 2),
            "monetary_median": round(mon_med, 2),
            "monetary_mean": round(float(row["monetary_mean"]), 2),
            "avg_tx_median": round(avg_tx_med, 2),
            "avg_tx_mean": round(float(row["avg_tx_mean"]), 2),
            "balance_median": round(bal_med, 2),
            "balance_mean": round(float(row["balance_mean"]), 2),
            "age_median": round(float(row["age_median"]), 1) if pd.notna(row["age_median"]) else None,
            "description": desc,
            "strategy": strat,
            "actions": actions,
            "reasoning": (
                f"Ranked #{idx + 1} by composite value score ({row['value_score']:+.2f}): "
                f"median Balance ${bal_med:,.2f}, median Spend ${mon_med:,.2f}, "
                f"mean Frequency {freq_mean:.2f} tx, median Recency {rec_med:.0f} days."
            ),
        }

    return assigned, segment_profiles


def _banking_guidance(
    label: str,
    bal_med: float,
    mon_med: float,
    freq_mean: float,
    rec_med: float,
    cust_share: float,
    rev_share: float,
    bal_share: float,
) -> Tuple[str, str, List[str]]:
    if label == "VIP Wealth Customers":
        return (
            f"Highest-balance, highest-value customers ({cust_share:.1f}% of accounts holding {bal_share:.1f}% of deposits "
            f"and {rev_share:.1f}% of spend volume). Median balance ${bal_med:,.2f}, median spend ${mon_med:,.2f}.",
            "Retain deposits via wealth advisory and convert single large spenders into repeat primary bankers.",
            [
                "Offer dedicated relationship managers, fixed deposits, and wealth management portfolios.",
                "Cross-sell premium rewards credit cards and automated bill-pay to drive repeat monthly activity.",
                "Protect high-value deposits with priority support and tailored term-deposit rates.",
            ],
        )
    if label == "Repeat Active Customers":
        return (
            f"The only multi-transaction cohort ({cust_share:.1f}% of accounts, {rev_share:.1f}% of volume) "
            f"averaging {freq_mean:.2f} transactions per account with median spend ${mon_med:,.2f} and balance ${bal_med:,.2f}.",
            "Protect repeat engagement and deepen share of wallet via rewards and lending cross-sell.",
            [
                "Launch category cashback and tiered rewards tailored for frequent transaction velocity.",
                "Offer pre-approved personal loans, EMI plans, or automated savings/investment nudges.",
                "Keep mobile/digital payment flows frictionless to preserve multi-tx loyalty.",
            ],
        )
    if label == "Near-Zero Balance":
        return (
            f"Minimal-deposit accounts ({cust_share:.1f}% of accounts holding {bal_share:.2f}% of total deposits) "
            f"with median balance ${bal_med:,.2f} and spend ${mon_med:,.2f}.",
            "Keep servicing costs lean with automated channels and incentivize balance building.",
            [
                "Route routine service requests to mobile/chat self-service automation to protect margins.",
                "Promote zero-penalty micro-recurring deposits and salary-account conversion offers.",
                "Tailor entry-level digital banking bundles for younger customers building credit history.",
            ],
        )
    if label == "Low-Spend Inactive":
        return (
            f"Low-spend accounts ({cust_share:.1f}% of accounts, {rev_share:.1f}% of spend) "
            f"with median balance ${bal_med:,.2f} and spend ${mon_med:,.2f} ({rec_med:.0f}d recency).",
            "Activate dormant balances via low-cost digital nudges and everyday payment incentives.",
            [
                "Trigger automated push/SMS campaigns promoting utility bill pay and card activation.",
                "Offer modest first-purchase cashback to build recurring transaction habits.",
                "Keep outreach automated to maximize ROI on smaller-spend accounts.",
            ],
        )
    return (
        f"Mainstream everyday banking accounts ({cust_share:.1f}% of accounts, {rev_share:.1f}% of spend, "
        f"{bal_share:.1f}% of deposits) with median balance ${bal_med:,.2f} and spend ${mon_med:,.2f}.",
        "Lift engagement into multi-transaction usage and grow recurring deposit balances.",
        [
            "Encourage recurring deposits, bill-pay auto-debits, and primary card usage.",
            "Deploy milestone cashback prompts to lift accounts from 1 to 2+ transactions per period.",
            "Cross-sell bite-sized insurance and goal-based savings products.",
        ],
    )
