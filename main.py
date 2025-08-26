
#!/usr/bin/env python3
"""
ML Assignment Pipeline - Comprehensive Machine Learning Analysis

Modular pipeline for classification and clustering analysis:
• Q1a: Multi-classifier comparison with stratified CV
• Q1b: Feature selection stability analysis  
• Q1c: Robustness to noise and correlated features
• Q2a: Multi-method clustering with parameter optimization
• Q2b: Clustering robustness to noise features
• Q2c: Sample size effects on classification and clustering

Run:
    python ml_assignment_pipeline.py --data DataMatrix2025.txt --all

For specific tasks:
    python ml_assignment_pipeline.py --data DataMatrix2025.txt --q1a --q2a
"""

from __future__ import annotations
import argparse
import itertools
from pathlib import Path
from typing import Dict, List, Tuple, Iterable

import numpy as np
import pandas as pd

# Core sklearn components still used directly in experiment logic
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score, 
    f1_score,
    precision_recall_fscore_support,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_completeness_v_measure,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

# Required for Q1b experiment logic
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# Global configuration
RANDOM_STATE = 21
np.random.seed(RANDOM_STATE)

# Import modular components
from data_utils import load_data, get_class_distribution as class_distribution, stratified_sample
from models import get_classifiers, get_selectors, create_clustering_model
from evaluation_metrics import ClassificationEvaluator, ClusteringEvaluator, FeatureSelectionEvaluator, MetricCalculator
from visualization import ClassificationVisualizer, ClusteringVisualizer, FeatureSelectionVisualizer

# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(p: Path) -> None:
    """Create directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)


# Use per_class_sensitivity_specificity from MetricCalculator instead
def per_class_sens_spec(y_true: np.ndarray, y_pred: np.ndarray, labels: Iterable) -> Tuple[dict, dict]:
    """Wrapper for backward compatibility - uses evaluation_metrics module."""
    return MetricCalculator.per_class_sensitivity_specificity(y_true, y_pred, labels)


# Model definitions and feature selectors imported from models.py module


# -----------------------------
# Q1: Classification Experiments
# -----------------------------

def eval_q1a(X: np.ndarray, y: np.ndarray, outdir: Path,
             n_splits: int = 5, n_repeats: int = 2) -> pd.DataFrame:
    """
    Q1(a): Multi-classifier comparison with repeated stratified cross-validation.
    
    Evaluates 8 diverse classifiers using repeated stratified CV, computing
    accuracy, balanced accuracy, macro F1, precision, recall, and per-class
    sensitivity/specificity. Generates boxplots and sensitivity heatmaps.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target labels (n_samples,)
        outdir: Output directory for results
        n_splits: Number of CV folds
        n_repeats: Number of CV repetitions
        
    Returns:
        DataFrame with detailed per-fold metrics for all classifiers
    """
    ensure_dir(outdir)
    models = get_classifiers()

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE)
    labels = sorted(np.unique(y))

    rows = []
    fold_id = 0
    for tr_idx, te_idx in cv.split(X, y):
        fold_id += 1
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        for name, model in models.items():
            mdl = clone(model)
            mdl.fit(Xtr, ytr)
            yhat = mdl.predict(Xte)

            acc = accuracy_score(yte, yhat)
            bacc = balanced_accuracy_score(yte, yhat)
            f1m = f1_score(yte, yhat, average="macro")
            precm, recm, f1m_dummy, _ = precision_recall_fscore_support(yte, yhat, average="macro", zero_division=0)
            sens, spec = per_class_sens_spec(yte, yhat, labels)
            row = {
                "fold": fold_id,
                "classifier": name,
                "accuracy": acc,
                "balanced_accuracy": bacc,
                "macro_f1": f1m,
                "macro_precision": precm,
                "macro_recall": recm,
            }
            for c in labels:
                row[f"sens_c{c}"] = sens[c]
                row[f"spec_c{c}"] = spec[c]
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "q1a_metrics.csv", index=False)

    # Plots using visualization module
    clf_viz = ClassificationVisualizer()
    clf_viz.plot_performance_boxplot(df, metric="balanced_accuracy", 
                                     save_path=outdir / "q1a_balanced_accuracy_boxplot.png")
    
    # Add learning curves for top 3 classifiers
    from sklearn.model_selection import learning_curve
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    
    # Get top 3 performing classifiers
    mean_performance = df.groupby('classifier')['balanced_accuracy'].mean().sort_values(ascending=False)
    top_3_classifiers = mean_performance.head(3).index.tolist()
    
    for clf_name in top_3_classifiers:
        if clf_name in models:
            try:
                clf = clone(models[clf_name])
                train_sizes, train_scores, val_scores = learning_curve(
                    clf, X, y, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10),
                    scoring='balanced_accuracy', random_state=RANDOM_STATE
                )
                clf_viz.plot_learning_curves_with_validation(
                    train_scores, val_scores, train_sizes, clf_name,
                    save_path=outdir / f"q1a_learning_curves_{clf_name.replace(' ', '_')}.png"
                )
            except Exception as e:
                print(f"Could not generate learning curves for {clf_name}: {e}")
    
    # Per-class sensitivity heatmap
    sens_cols = [c for c in df.columns if c.startswith("sens_c")]
    if sens_cols:
        mean_sens = df.groupby("classifier")[sens_cols].mean()
        clf_viz.plot_metrics_heatmap(mean_sens, title="Q1(a): Mean per-class sensitivity",
                                     save_path=outdir / "q1a_mean_sensitivity_heatmap.png")

    return df


def jaccard_stability(selected_sets: List[set]) -> float:
    """Mean pairwise Jaccard across a list of selected index sets."""
    if len(selected_sets) < 2:
        return np.nan
    pairs = list(itertools.combinations(range(len(selected_sets)), 2))
    scores = []
    for i, j in pairs:
        a, b = selected_sets[i], selected_sets[j]
        inter = len(a & b)
        union = len(a | b) if len(a | b) else 1
        scores.append(inter / union)
    return float(np.mean(scores)) if scores else np.nan


def eval_q1b(X: np.ndarray, y: np.ndarray, outdir: Path,
             k_grid: List[int] = [10, 20, 40, 80],
             n_splits: int = 5, n_repeats: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Q1(b): Feature selection comparisons on a subset of classifiers.
    Returns (metrics_df, stability_df).
    """
    ensure_dir(outdir)
    # Choose 3 diverse classifiers from Q1(a)
    base_cls = {
        "LogReg (multinomial)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, tol=1e-3, C=0.5, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "RBF SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RANDOM_STATE
        ),
    }

    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=RANDOM_STATE)
    labels = sorted(np.unique(y))

    metrics_rows = []
    # Collect selected feature sets per (selector,classifier,k)
    sel_sets: Dict[Tuple[str, str, int], List[set]] = {}
    fold_id = 0

    for tr_idx, te_idx in cv.split(X, y):
        fold_id += 1
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr, yte = y[tr_idx], y[te_idx]
        for k in k_grid:
            selectors = get_selectors(k)
            for sel_name, selector in selectors.items():
                for cls_name, cls in base_cls.items():
                    # Compose pipeline: scale -> select -> classify
                    steps = []
                    # If classifier is a Pipeline, pull its steps to ensure scaler before selector
                    if isinstance(cls, Pipeline):
                        for nm, st in cls.steps:
                            if nm == "clf":
                                break
                            steps.append((nm, st))
                        clf = dict(cls.named_steps)["clf"]
                    else:
                        clf = cls
                    steps.append(("sel", selector))
                    steps.append(("clf", clf))
                    pipe = Pipeline(steps)

                    pipe.fit(Xtr, ytr)
                    yhat = pipe.predict(Xte)

                    acc = accuracy_score(yte, yhat)
                    bacc = balanced_accuracy_score(yte, yhat)
                    f1m = f1_score(yte, yhat, average="macro")
                    sens, spec = per_class_sens_spec(yte, yhat, labels)
                    row = {
                        "fold": fold_id,
                        "selector": sel_name,
                        "classifier": cls_name,
                        "k": k,
                        "accuracy": acc,
                        "balanced_accuracy": bacc,
                        "macro_f1": f1m,
                    }
                    for c in labels:
                        row[f"sens_c{c}"] = sens[c]
                        row[f"spec_c{c}"] = spec[c]
                    metrics_rows.append(row)

                    # Record selected features for stability
                    sel_step = pipe.named_steps["sel"]
                    if hasattr(sel_step, "get_support"):
                        idx = sel_step.get_support(indices=True)
                        key = (sel_name.split("@")[0], cls_name, k)
                        sel_sets.setdefault(key, []).append(set(map(int, idx)))

    mdf = pd.DataFrame(metrics_rows)
    mdf.to_csv(outdir / "q1b_metrics.csv", index=False)

    # Compute stability (mean pairwise Jaccard) per (method,classifier,k)
    stab_rows = []
    for (method, cls_name, k), sets in sel_sets.items():
        stab_rows.append({
            "method": method,
            "classifier": cls_name,
            "k": k,
            "stability_jaccard": jaccard_stability(sets),
        })
    sdf = pd.DataFrame(stab_rows)
    sdf.to_csv(outdir / "q1b_stability.csv", index=False)

    # Plots using feature selection visualizer
    fs_viz = FeatureSelectionVisualizer()
    
    # Performance vs k plots for each classifier
    for cls_name in sorted(mdf["classifier"].unique()):
        sub = mdf[mdf["classifier"] == cls_name]
        pivot = sub.groupby(["selector", "k"]).balanced_accuracy.mean().reset_index()
        pivot["method"] = pivot["selector"].str.split("@").str[0]
        
        fs_viz.plot_performance_vs_k(pivot, x_col="k", y_col="balanced_accuracy", 
                                      group_col="method",
                                      title=f"Q1(b): Perf vs k — {cls_name}",
                                      save_path=outdir / f"q1b_perf_vs_k_{cls_name.replace(' ', '_')}.png")
    
    # Add feature selection frequency heatmaps
    fs_viz.plot_feature_selection_frequency_heatmap(sel_sets, X.shape[1], outdir, 
                                                    title="Q1(b): Feature Selection Frequency")
    
    # Stability vs k plots for each classifier
    for cls_name in sorted(sdf["classifier"].unique()):
        sub = sdf[sdf["classifier"] == cls_name]
        
        fs_viz.plot_stability_vs_k(sub, x_col="k", y_col="stability_jaccard", 
                                   group_col="method",
                                   title=f"Q1(b): Stability vs k — {cls_name}",
                                   save_path=outdir / f"q1b_stability_vs_k_{cls_name.replace(' ', '_')}.png")

    return mdf, sdf


# -----------------------------
# Q1(c): Simulation — add noise or correlated features
# -----------------------------

def augment_features(X: np.ndarray, n_add: int, mode: str = "noise",
                     noise_std: float = 0.1, random_state: int = RANDOM_STATE) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    if n_add <= 0:
        return X.copy()
    if mode == "noise":
        extra = rng.normal(0.0, 1.0, size=(n, n_add))
        return np.hstack([X, extra])
    elif mode == "correlated":
        # Create linear combos of 1–3 random original features + small noise
        extra = np.zeros((n, n_add))
        for j in range(n_add):
            idx = rng.choice(d, size=rng.integers(1, 4), replace=False)
            weights = rng.normal(0, 1, size=len(idx))
            col = X[:, idx] @ weights
            col = (col - col.mean()) / (col.std() + 1e-8)
            col = col + rng.normal(0, noise_std, size=n)
            extra[:, j] = col
        return np.hstack([X, extra])
    else:
        raise ValueError("mode must be 'noise' or 'correlated'")


def eval_q1c(X: np.ndarray, y: np.ndarray, outdir: Path,
             added_levels: List[int] = [50, 150, 300],
             k_grid: List[int] = [20, 40, 80],
             n_splits: int = 5, n_repeats: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the Q1(b) protocol on datasets augmented with noise vs correlated features.
    Returns (perf_df, stability_df) concatenated across modes.
    """
    ensure_dir(outdir)
    all_perf = []
    all_stab = []
    for mode in ["noise", "correlated"]:
        for n_add in added_levels:
            X_aug = augment_features(X, n_add=n_add, mode=mode, random_state=RANDOM_STATE)
            subdir = outdir / f"{mode}_{n_add}"
            mdf, sdf = eval_q1b(X_aug, y, subdir, k_grid=k_grid, n_splits=n_splits, n_repeats=n_repeats)
            mdf.insert(0, "mode", mode)
            mdf.insert(1, "n_added", n_add)
            sdf.insert(0, "mode", mode)
            sdf.insert(1, "n_added", n_add)
            all_perf.append(mdf)
            all_stab.append(sdf)

    perf = pd.concat(all_perf, ignore_index=True)
    stab = pd.concat(all_stab, ignore_index=True)
    perf.to_csv(outdir / "q1c_perf_all.csv", index=False)
    stab.to_csv(outdir / "q1c_stability_all.csv", index=False)

    # Plots using feature selection visualizer
    fs_viz = FeatureSelectionVisualizer()
    
    # Performance vs added features
    for (method, cls_name) in sorted(stab.groupby(["method", "classifier"]).groups.keys()):
        plot_data = []
        for mode in ["noise", "correlated"]:
            sub = perf.copy()
            sub["method"] = sub["selector"].str.split("@").str[0]
            sub = sub[(sub["mode"] == mode) & (sub["classifier"] == cls_name) & (sub["method"] == method)]
            grp = sub.groupby(["n_added"]).balanced_accuracy.mean().reset_index()
            plot_data.append((mode, grp["n_added"], grp["balanced_accuracy"]))
        
        fs_viz.plot_performance_vs_added_features(plot_data,
                                                  title=f"Q1(c): Perf vs added — {method} + {cls_name}",
                                                  save_path=outdir / f"q1c_perf_vs_added_{method}_{cls_name.replace(' ', '_')}.png")
    
    # Stability vs added features
    for (method, cls_name) in sorted(stab.groupby(["method", "classifier"]).groups.keys()):
        plot_data = []
        for mode in ["noise", "correlated"]:
            sub = stab[(stab["mode"] == mode) & (stab["classifier"] == cls_name) & (stab["method"] == method)]
            grp = sub.groupby(["n_added"]).stability_jaccard.mean().reset_index()
            plot_data.append((mode, grp["n_added"], grp["stability_jaccard"]))
        
        fs_viz.plot_stability_vs_added_features(plot_data,
                                                title=f"Q1(c): Stability vs added — {method} + {cls_name}",
                                                save_path=outdir / f"q1c_stab_vs_added_{method}_{cls_name.replace(' ', '_')}.png")

    return perf, stab


# -----------------------------
# Q2: Clustering Helper Functions
# -----------------------------

def _scale(X: np.ndarray) -> np.ndarray:
    """Apply standard scaling to features."""
    return StandardScaler().fit_transform(X)

def _internal_indices(X: np.ndarray, labels: np.ndarray) -> dict:
    """
    Calculate internal clustering validation indices.
    
    Returns silhouette, calinski_harabasz, and davies_bouldin scores.
    Returns NaN for invalid clusterings (e.g., single cluster, all noise).
    """
    labs = np.asarray(labels)
    valid = len(np.unique(labs)) > 1 and np.sum(np.bincount(labs + labs.min()*-1) > 1) > 0
    out = {"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    if valid:
        try:
            out["silhouette"] = silhouette_score(X, labs)
        except Exception:
            pass
        try:
            out["calinski_harabasz"] = calinski_harabasz_score(X, labs)
        except Exception:
            pass
        try:
            out["davies_bouldin"] = davies_bouldin_score(X, labs)
        except Exception:
            pass
    return out

def _external_indices(y: np.ndarray, labels: np.ndarray) -> dict:
    """Calculate external clustering validation indices against true labels."""
    h, c, v = homogeneity_completeness_v_measure(y, labels)
    return {
        "ARI": adjusted_rand_score(y, labels),
        "NMI": normalized_mutual_info_score(y, labels),
        "homogeneity": h,
        "completeness": c,
        "v_measure": v,
    }

def _contingency_df(y: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Create normalized contingency table showing class-cluster overlap."""
    df = pd.DataFrame({"y": y, "cl": labels})
    tab = pd.crosstab(df["y"], df["cl"], normalize="index")
    return tab

def _stability_via_repeats(X: np.ndarray, method_name: str, params: dict, repeats: int = 8) -> List[float]:
    """
    Assess clustering stability by adding small jitter and measuring pairwise ARI.
    
    Returns list of pairwise ARI scores between repeated clusterings.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    labelings = []
    for r in range(repeats):
        jitter = rng.normal(0, 1e-6, size=X.shape)
        Z = X + jitter
        rs = 1000 + r
        labels = _fit_predict(method_name, Z, params, rs)
        labelings.append(labels)
    
    # Calculate pairwise ARI scores
    aris = []
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            aris.append(adjusted_rand_score(labelings[i], labelings[j]))
    return aris

def _fit_predict(method: str, X: np.ndarray, params: dict, random_state: int | None = None) -> np.ndarray:
    """
    Fit clustering model and return labels using the models registry.
    
    Handles both fit_predict and fit+predict patterns across different clustering methods.
    """
    # Only add random_state for models that support it
    models_with_random_state = {'KMeans', 'MiniBatchKMeans', 'GMM', 'Spectral'}
    
    if random_state is not None and method in models_with_random_state:
        params = params.copy()
        params['random_state'] = random_state
    
    model = create_clustering_model(method, params)
    
    if hasattr(model, 'fit_predict'):
        return model.fit_predict(X)
    else:
        # For models like GMM that need fit then predict
        model.fit(X)
        if hasattr(model, 'predict'):
            return model.predict(X)
        else:
            return model.labels_


def eval_q2a(X: np.ndarray, y: np.ndarray, outdir: Path,
             k_grid: List[int] = [4, 5, 6, 7, 8]) -> pd.DataFrame:
    """Q2(a): cluster with >=6 methods; choose k via silhouette for k-based methods;
    assess overlap vs labels and stability. Saves plots and CSVs. Returns summary DataFrame.
    """
    ensure_dir(outdir)
    Z = _scale(X)
    methods_k = ["KMeans", "MiniBatchKMeans", "GMM", "Agglomerative", "Spectral", "Birch"]
    methods_density = ["DBSCAN", "OPTICS"]

    summaries = []
    # --- k-based methods
    for m in methods_k:
        rows = []
        best = {"score": -np.inf, "k": None, "indices": None}
        for k in k_grid:
            labels = _fit_predict(m, Z, {"k": k}, RANDOM_STATE)
            inds = _internal_indices(Z, labels)
            rows.append({"k": k, **inds})
            scor = inds["silhouette"]
            if np.isfinite(scor) and scor > best["score"]:
                best = {"score": scor, "k": k, "indices": inds}
        dfk = pd.DataFrame(rows)
        dfk.to_csv(outdir / f"q2a_internal_{m}.csv", index=False)
        # Plot silhouette vs k using clustering visualizer
        cluster_viz = ClusteringVisualizer()
        cluster_viz.plot_silhouette_vs_k(dfk, save_path=outdir / f"q2a_{m}_silhouette_vs_k.png",
                                          title=f"Q2(a): {m} — silhouette vs k")

        # Final fit with best k
        kstar = int(best["k"]) if best["k"] is not None else int(np.median(k_grid))
        labels = _fit_predict(m, Z, {"k": kstar}, RANDOM_STATE)
        ext = _external_indices(y, labels)
        stab = _stability_via_repeats(Z, m, {"k": kstar}, repeats=8)
        cont = _contingency_df(y, labels)
        cont.to_csv(outdir / f"q2a_contingency_{m}.csv")
        # Class-cluster overlap heatmap using clustering visualizer
        cluster_viz.plot_contingency_heatmap(cont, title=f"Q2(a): Class–cluster overlap — {m} (k={kstar})",
                                              save_path=outdir / f"q2a_overlap_heatmap_{m}.png")
        
        # Add 2D cluster visualization
        cluster_viz.plot_cluster_visualization_2d(Z, labels, y_true=y, method='PCA',
                                                   title=f"Q2(a): {m} Clustering (k={kstar})",
                                                   save_path=outdir / f"q2a_2d_viz_pca_{m}.png")
        if len(Z) <= 1000:  # Only do t-SNE for smaller datasets
            cluster_viz.plot_cluster_visualization_2d(Z, labels, y_true=y, method='TSNE',
                                                       title=f"Q2(a): {m} Clustering (k={kstar})",
                                                       save_path=outdir / f"q2a_2d_viz_tsne_{m}.png")

        summaries.append({
            "method": m,
            "chosen_k": kstar,
            **best["indices"],
            **ext,
            "stability_ari_mean": float(np.mean(stab)),
        })

    # --- density methods: simple param grids
    # DBSCAN grid
    for m, grid in [
        ("DBSCAN", [(e, ms) for e in [0.5, 1.0, 1.5] for ms in [5, 10, 20]]),
        ("OPTICS", [(None, ms) for ms in [5, 10, 20]]),
    ]:
        rows = []
        best = {"score": -np.inf, "params": None, "indices": None}
        for (eps, ms) in grid:
            params = {"min_samples": ms}
            if m == "DBSCAN":
                params["eps"] = eps
            labels = _fit_predict(m, Z, params, RANDOM_STATE)
            inds = _internal_indices(Z, labels)
            rows.append({"eps": eps if eps is not None else np.nan, "min_samples": ms, **inds, "n_clusters": len(np.unique(labels))})
            scor = inds["silhouette"]
            if np.isfinite(scor) and scor > best["score"]:
                best = {"score": scor, "params": params, "indices": inds}
        dfd = pd.DataFrame(rows)
        dfd.to_csv(outdir / f"q2a_internal_{m}.csv", index=False)
        # Plot internal metrics vs parameters using clustering visualizer
        cluster_viz.plot_parameter_grid(dfd, method=m, 
                                         save_path=outdir / f"q2a_{m}_internal_grid.png",
                                         title=f"Q2(a): {m} — internal index")

        params = best["params"] or (grid and {"eps": grid[0][0], "min_samples": grid[0][1]} or {})
        labels = _fit_predict(m, Z, params, RANDOM_STATE)
        ext = _external_indices(y, labels)
        stab = _stability_via_repeats(Z, m, params, repeats=8)
        cont = _contingency_df(y, labels)
        cont.to_csv(outdir / f"q2a_contingency_{m}.csv")
        cluster_viz.plot_contingency_heatmap(cont, title=f"Q2(a): Class–cluster overlap — {m}",
                                              save_path=outdir / f"q2a_overlap_heatmap_{m}.png")
        
        # Add 2D cluster visualization for density methods
        cluster_viz.plot_cluster_visualization_2d(Z, labels, y_true=y, method='PCA',
                                                   title=f"Q2(a): {m} Clustering",
                                                   save_path=outdir / f"q2a_2d_viz_pca_{m}.png")
        if len(Z) <= 1000:  # Only do t-SNE for smaller datasets
            cluster_viz.plot_cluster_visualization_2d(Z, labels, y_true=y, method='TSNE',
                                                       title=f"Q2(a): {m} Clustering",
                                                       save_path=outdir / f"q2a_2d_viz_tsne_{m}.png")

        indices = best["indices"] if best["indices"] else {"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
        summaries.append({
            "method": m,
            "chosen_k": np.nan,
            **indices,
            **ext,
            "stability_ari_mean": float(np.mean(stab)),
        })

    s = pd.DataFrame(summaries)
    s.to_csv(outdir / "q2a_summary.csv", index=False)

    # Stability and external metrics bar plots using clustering visualizer
    cluster_viz = ClusteringVisualizer()
    cluster_viz.plot_stability_comparison(s, save_path=outdir / "q2a_stability_bar.png")
    
    for metric in ["ARI", "NMI", "v_measure"]:
        cluster_viz.plot_metric_comparison(s, metric=metric, 
                                           save_path=outdir / f"q2a_{metric}_bar.png",
                                           title=f"Q2(a): {metric} by method")

    return s


def eval_q2b(X: np.ndarray, y: np.ndarray, outdir: Path,
             added_levels: List[int] = [50, 150, 300]) -> pd.DataFrame:
    """Q2(b): Add noise features and rerun Q2(a) summary (lighter plots)."""
    ensure_dir(outdir)
    rows = []
    for n_add in added_levels:
        Xn = augment_features(X, n_add=n_add, mode="noise", random_state=RANDOM_STATE)
        summ = eval_q2a(Xn, y, outdir / f"noise_{n_add}")
        summ.insert(0, "n_added", n_add)
        rows.append(summ)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(outdir / "q2b_summary_all.csv", index=False)

    # Plots using clustering visualizer
    cluster_viz = ClusteringVisualizer()
    for m in sorted(df["method"].unique()):
        sub = df[df["method"] == m].sort_values("n_added")
        
        cluster_viz.plot_metric_vs_noise(sub, x_col="n_added", y_col="ARI",
                                          title=f"Q2(b): ARI vs noise — {m}",
                                          save_path=outdir / f"q2b_ARI_vs_noise_{m}.png")
        
        cluster_viz.plot_metric_vs_noise(sub, x_col="n_added", y_col="stability_ari_mean",
                                          title=f"Q2(b): Stability vs noise — {m}",
                                          ylabel="Mean ARI stability",
                                          save_path=outdir / f"q2b_Stability_vs_noise_{m}.png")
    return df


# Use stratified_sample from data_utils instead of local implementation


def eval_q2c_classification(X: np.ndarray, y: np.ndarray, outdir: Path,
                            fracs: List[float] = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
                            repeats: int = 5) -> pd.DataFrame:
    """Train a subset of classifiers vs training size; evaluate on a fixed 30% test split each repeat."""
    ensure_dir(outdir)
    rng = np.random.default_rng(RANDOM_STATE)
    base_cls = {
        "LogReg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, tol=1e-3, C=0.5, class_weight="balanced", random_state=RANDOM_STATE))]),
        "RBF SVM": Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE))]),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced_subsample", random_state=RANDOM_STATE),
    }
    rows = []
    n = len(y)
    for r in range(repeats):
        # Holdout split 70/30
        idx = rng.permutation(n)
        n_te = int(0.3 * n)
        te = idx[:n_te]
        tr = idx[n_te:]
        Xtr0, ytr0 = X[tr], y[tr]
        Xte, yte = X[te], y[te]
        for f in fracs:
            Xtr, ytr = stratified_sample(Xtr0, ytr0, f, random_state=RANDOM_STATE)
            for name, model in base_cls.items():
                mdl = clone(model)
                mdl.fit(Xtr, ytr)
                yhat = mdl.predict(Xte)
                rows.append({
                    "repeat": r,
                    "train_frac": f,
                    "classifier": name,
                    "accuracy": accuracy_score(yte, yhat),
                    "balanced_accuracy": balanced_accuracy_score(yte, yhat),
                    "macro_f1": f1_score(yte, yhat, average="macro"),
                })
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "q2c_classification_perf.csv", index=False)

    # Plot using classification visualizer
    clf_viz = ClassificationVisualizer()
    
    # Create performance deterioration curves with confidence intervals
    cluster_viz = ClusteringVisualizer()
    cluster_viz.plot_performance_deterioration_with_ci(
        df, x_col="train_frac", y_col="balanced_accuracy", group_col="classifier",
        title="Q2(c): Classification Performance vs Sample Size (with 95% CI)",
        save_path=outdir / "q2c_classification_deterioration_with_ci.png"
    )
    
    # Individual plots for each classifier
    for name in sorted(df["classifier"].unique()):
        sub = df[df["classifier"] == name]
        grp = sub.groupby("train_frac").balanced_accuracy.mean().reset_index()
        
        clf_viz.plot_learning_curve(grp, x_col="train_frac", y_col="balanced_accuracy",
                                     title=f"Q2(c): Classification vs sample size — {name}",
                                     save_path=outdir / f"q2c_classification_vs_size_{name}.png")
    return df


def eval_q2c_clustering(X: np.ndarray, y: np.ndarray, outdir: Path,
                        fracs: List[float] = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
                        methods: List[str] = ["KMeans", "GMM", "Agglomerative"],
                        k_grid: List[int] = [4, 5, 6, 7, 8]) -> pd.DataFrame:
    ensure_dir(outdir)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for f in fracs:
        Xs, ys = stratified_sample(X, y, f, random_state=RANDOM_STATE)
        Z = _scale(Xs)
        for m in methods:
            # choose k via silhouette
            best_k, best_score = None, -np.inf
            for k in k_grid:
                labels = _fit_predict(m, Z, {"k": k}, RANDOM_STATE)
                s = _internal_indices(Z, labels)["silhouette"]
                if np.isfinite(s) and s > best_score:
                    best_k, best_score = k, s
            labels = _fit_predict(m, Z, {"k": best_k}, RANDOM_STATE)
            ext = _external_indices(ys, labels)
            stab = np.mean(_stability_via_repeats(Z, m, {"k": best_k}, repeats=6))
            rows.append({"train_frac": f, "method": m, "chosen_k": best_k, "silhouette": best_score, "stability_ari_mean": stab, **ext})
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "q2c_clustering_perf.csv", index=False)

    # Plots vs sample size using clustering visualizer
    cluster_viz = ClusteringVisualizer()
    
    # Create performance deterioration curves with confidence intervals for clustering
    for metric in ["ARI", "NMI", "silhouette", "stability_ari_mean"]:
        cluster_viz.plot_performance_deterioration_with_ci(
            df, x_col="train_frac", y_col=metric, group_col="method",
            title=f"Q2(c): {metric} vs Sample Size (with 95% CI)",
            save_path=outdir / f"q2c_{metric}_deterioration_with_ci.png"
        )
    
    # Individual plots for each method
    for m in sorted(df["method"].unique()):
        sub = df[df["method"] == m].sort_values("train_frac")
        for metric in ["ARI", "NMI", "silhouette", "stability_ari_mean"]:
            cluster_viz.plot_metric_vs_sample_size(sub, x_col="train_frac", y_col=metric,
                                                    title=f"Q2(c): {metric} vs sample size — {m}",
                                                    save_path=outdir / f"q2c_{metric}_vs_size_{m}.png")
    return df


def eval_q2c(X: np.ndarray, y: np.ndarray, outdir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dir(outdir)
    df_clf = eval_q2c_classification(X, y, outdir / "classification")
    df_clu = eval_q2c_clustering(X, y, outdir / "clustering")
    return df_clf, df_clu


def main():
    """Main execution pipeline for ML assignment experiments."""
    parser = argparse.ArgumentParser(
        description="ML Assignment Pipeline - Comprehensive machine learning analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ml_assignment_pipeline.py --data DataMatrix2025.txt --all
  python ml_assignment_pipeline.py --data DataMatrix2025.txt --eda
  python ml_assignment_pipeline.py --data DataMatrix2025.txt --q1a --q2a
  python ml_assignment_pipeline.py --data DataMatrix2025.txt --q1b --out custom_results
        """
    )
    
    # Data arguments
    parser.add_argument("--data", type=str, default="DataMatrix2025.txt", 
                       help="Path to input data file (default: DataMatrix2025.txt)")
    parser.add_argument("--sep", type=str, default=None, 
                       help="Override separator (default: auto-detect whitespace)")
    parser.add_argument("--out", type=str, default="outputs", 
                       help="Output directory root (default: outputs)")
    
    # Task selection
    parser.add_argument("--eda", action="store_true",
                       help="Run comprehensive Exploratory Data Analysis")
    parser.add_argument("--q1a", action="store_true", 
                       help="Run Q1(a): Multi-classifier comparison")
    parser.add_argument("--q1b", action="store_true", 
                       help="Run Q1(b): Feature selection stability")
    parser.add_argument("--q1c", action="store_true", 
                       help="Run Q1(c): Robustness to noise features")
    parser.add_argument("--q2a", action="store_true", 
                       help="Run Q2(a): Multi-method clustering")
    parser.add_argument("--q2b", action="store_true", 
                       help="Run Q2(b): Clustering with noise features")
    parser.add_argument("--q2c", action="store_true", 
                       help="Run Q2(c): Sample size effects")
    parser.add_argument("--all", action="store_true", 
                       help="Run all experiments")
    
    args = parser.parse_args()
    
    try:
        # Load data and setup output directory
        print(f"Loading data from: {args.data}")
        X, y = load_data(args.data, sep=args.sep)
        
        outroot = Path(args.out)
        ensure_dir(outroot)
        print(f"Results will be saved to: {outroot.absolute()}")
        
        # Generate class distribution analysis
        print("Generating class distribution analysis...")
        cd = class_distribution(y)
        cd.to_csv(outroot / "class_distribution.csv")
        
        clf_viz = ClassificationVisualizer()
        clf_viz.plot_class_distribution(cd, save_path=outroot / "class_distribution.png")
        
        # Execute requested experiments
        experiments_run = []
        
        if args.eda or args.all:
            print("\n" + "="*50)
            print("Running Comprehensive Exploratory Data Analysis")
            print("="*50)
            from eda_analysis import ComprehensiveEDA
            
            # Create feature names from the dataset
            feature_names = [f"V{i+1}" for i in range(X.shape[1])]
            
            # Run comprehensive EDA
            eda = ComprehensiveEDA(X, y, feature_names=feature_names, 
                                 output_dir=outroot / "eda")
            eda_results = eda.run_full_analysis()
            experiments_run.append("EDA")
        
        if args.q1a or args.all:
            print("\n" + "="*50)
            print("Running Q1(a): Multi-classifier comparison")
            print("="*50)
            eval_q1a(X, y, outroot / "q1a", n_splits=5, n_repeats=2)
            experiments_run.append("Q1(a)")
        
        if args.q1b or args.all:
            print("\n" + "="*50)
            print("Running Q1(b): Feature selection stability")
            print("="*50)
            eval_q1b(X, y, outroot / "q1b", k_grid=[10, 20, 40, 80], n_splits=5, n_repeats=1)
            experiments_run.append("Q1(b)")
            
        if args.q1c or args.all:
            print("\n" + "="*50)
            print("Running Q1(c): Robustness to noise features")
            print("="*50)
            eval_q1c(X, y, outroot / "q1c", added_levels=[50, 150, 300], 
                     k_grid=[20, 40, 80], n_splits=5, n_repeats=1)
            experiments_run.append("Q1(c)")
        
        if args.q2a or args.all:
            print("\n" + "="*50)
            print("Running Q2(a): Multi-method clustering")
            print("="*50)
            eval_q2a(X, y, outroot / "q2a")
            experiments_run.append("Q2(a)")
        
        if args.q2b or args.all:
            print("\n" + "="*50)
            print("Running Q2(b): Clustering with noise features")
            print("="*50)
            eval_q2b(X, y, outroot / "q2b", added_levels=[50, 150, 300])
            experiments_run.append("Q2(b)")
        
        if args.q2c or args.all:
            print("\n" + "="*50)
            print("Running Q2(c): Sample size effects")
            print("="*50)
            eval_q2c(X, y, outroot / "q2c")
            experiments_run.append("Q2(c)")
        
        # Summary
        print("\n" + "="*50)
        print("EXECUTION COMPLETE")
        print("="*50)
        if experiments_run:
            print(f"Completed experiments: {', '.join(experiments_run)}")
        else:
            print("No experiments specified. Use --all, --eda, or specific --q1a, --q1b, etc.")
        print(f"All results saved to: {outroot.absolute()}")
        print("Files generated: CSVs (metrics), PNGs (visualizations)")
        
    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
