"""Evaluation metrics and PCA helpers scaled cleanly for 880K+ customers."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    exclude_noise: bool = True,
    silhouette_sample_size: int | None = 15000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute Silhouette (sampled if large), Davies-Bouldin, Calinski-Harabasz & sizes."""
    labels = np.asarray(labels)
    total_points = int(len(labels))
    noise_mask = labels == -1
    noise_count = int(noise_mask.sum())
    noise_ratio = round(noise_count / total_points, 4) if total_points else 0.0

    if exclude_noise and noise_count > 0:
        valid_mask = ~noise_mask
        X_eval = X[valid_mask]
        labels_eval = labels[valid_mask]
    else:
        X_eval = X
        labels_eval = labels

    unique_labels = np.unique(labels_eval)
    n_clusters = int(len(unique_labels))
    if n_clusters < 2 or len(labels_eval) <= n_clusters:
        return {
            "n_clusters": n_clusters,
            "noise_count": noise_count,
            "noise_ratio": noise_ratio,
            "silhouette": None,
            "silhouette_sampled": False,
            "davies_bouldin": None,
            "calinski_harabasz": None,
            "cluster_sizes": {str(int(k)): int((labels == k).sum()) for k in np.unique(labels)},
        }

    use_sample = silhouette_sample_size is not None and len(labels_eval) > silhouette_sample_size
    sil = float(
        silhouette_score(
            X_eval,
            labels_eval,
            sample_size=silhouette_sample_size if use_sample else None,
            random_state=random_state,
        )
    )
    db = float(davies_bouldin_score(X_eval, labels_eval))
    ch = float(calinski_harabasz_score(X_eval, labels_eval))
    sizes = {str(int(k)): int((labels == k).sum()) for k in np.unique(labels)}
    min_share = round(min(sizes[str(int(k))] for k in unique_labels) / total_points * 100, 2)
    max_share = round(max(sizes[str(int(k))] for k in unique_labels) / total_points * 100, 2)

    return {
        "n_clusters": n_clusters,
        "noise_count": noise_count,
        "noise_ratio": noise_ratio,
        "silhouette": round(sil, 4),
        "silhouette_sampled": bool(use_sample),
        "silhouette_sample_n": int(silhouette_sample_size) if use_sample else int(len(labels_eval)),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "min_cluster_pct": min_share,
        "max_cluster_pct": max_share,
        "cluster_sizes": sizes,
    }


def compute_per_cluster_silhouette(
    X: np.ndarray,
    labels: np.ndarray,
    sample_size: int = 15000,
    random_state: int = 42,
) -> Dict[int, float]:
    """Compute average silhouette coefficient per cluster (using deterministic sample if large)."""
    labels = np.asarray(labels)
    if len(labels) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(labels), size=sample_size, replace=False)
        X_s, y_s = X[idx], labels[idx]
    else:
        X_s, y_s = X, labels

    sil_values = silhouette_samples(X_s, y_s)
    return {
        int(k): round(float(sil_values[y_s == k].mean()), 4)
        for k in sorted(np.unique(y_s))
    }


def fit_pca_projection(X: np.ndarray, n_components: int = 2, random_state: int = 42):
    """Project scaled feature matrix to 2D/3D using PCA for visualization."""
    pca = PCA(n_components=n_components, random_state=random_state)
    coords = pca.fit_transform(X)
    explained = [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_]
    return pca, coords, explained
