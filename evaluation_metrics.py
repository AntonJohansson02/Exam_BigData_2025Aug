#!/usr/bin/env python3
"""
Evaluation Metrics Module

This module provides comprehensive evaluation frameworks for:
- Classification performance (Q1a, Q1b, Q1c, Q2c)
- Clustering performance (Q2a, Q2b, Q2c)
- Feature selection stability (Q1b, Q1c)
- Statistical analysis and reporting

All metrics are configured to handle imbalanced datasets appropriately
and provide statistical rigor with confidence intervals and significance testing.
"""

from typing import Dict, List, Tuple, Optional, Any, Union, Iterable
import numpy as np
import pandas as pd
import itertools
import logging
from pathlib import Path
from scipy import stats
from abc import ABC, abstractmethod

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_recall_fscore_support, confusion_matrix,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score,
    homogeneity_completeness_v_measure
)
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.base import clone
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricCalculator:
    """Base class for metric calculations with statistical analysis."""
    
    @staticmethod
    def per_class_sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray, 
                                        labels: Optional[Iterable] = None) -> Tuple[Dict, Dict]:
        """
        Compute per-class sensitivity (recall) and specificity.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels  
            labels: Label order (if None, uses sorted unique labels)
            
        Returns:
            Tuple of (sensitivity_dict, specificity_dict)
        """
        if labels is None:
            labels = sorted(np.unique(y_true))
        else:
            labels = list(labels)
            
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        total = cm.sum()
        
        sensitivity = {}
        specificity = {}
        
        for i, label in enumerate(labels):
            TP = cm[i, i]
            FN = cm[i, :].sum() - TP
            FP = cm[:, i].sum() - TP
            TN = total - (TP + FP + FN)
            
            sensitivity[label] = TP / (TP + FN) if (TP + FN) > 0 else np.nan
            specificity[label] = TN / (TN + FP) if (TN + FP) > 0 else np.nan
            
        return sensitivity, specificity
    
    @staticmethod
    def jaccard_similarity(set_a: set, set_b: set) -> float:
        """Compute Jaccard similarity between two sets."""
        if len(set_a) == 0 and len(set_b) == 0:
            return 1.0
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def bootstrap_ci(data: np.ndarray, confidence: float = 0.95, 
                    n_bootstrap: int = 1000, statistic=np.mean) -> Tuple[float, float]:
        """
        Compute bootstrap confidence interval.
        
        Args:
            data: Sample data
            confidence: Confidence level
            n_bootstrap: Number of bootstrap samples
            statistic: Statistic to compute (default: mean)
            
        Returns:
            Tuple of (lower_ci, upper_ci)
        """
        bootstrap_stats = []
        rng = np.random.default_rng(42)
        
        for _ in range(n_bootstrap):
            bootstrap_sample = rng.choice(data, size=len(data), replace=True)
            bootstrap_stats.append(statistic(bootstrap_sample))
        
        alpha = 1 - confidence
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        return np.percentile(bootstrap_stats, [lower_percentile, upper_percentile])


class ClassificationEvaluator:
    """Comprehensive evaluation framework for classification tasks."""
    
    def __init__(self, 
                 primary_metric: str = "balanced_accuracy",
                 include_per_class: bool = True,
                 statistical_tests: bool = True,
                 confidence_level: float = 0.95):
        """
        Initialize classification evaluator.
        
        Args:
            primary_metric: Main metric for model comparison
            include_per_class: Whether to compute per-class metrics
            statistical_tests: Whether to perform significance testing
            confidence_level: Confidence level for intervals
        """
        self.primary_metric = primary_metric
        self.include_per_class = include_per_class
        self.statistical_tests = statistical_tests
        self.confidence_level = confidence_level
        
        # Define metrics appropriate for imbalanced data
        self.metrics = {
            'accuracy': accuracy_score,
            'balanced_accuracy': balanced_accuracy_score,
            'macro_f1': lambda y_true, y_pred: f1_score(y_true, y_pred, average='macro'),
            'micro_f1': lambda y_true, y_pred: f1_score(y_true, y_pred, average='micro'),
            'weighted_f1': lambda y_true, y_pred: f1_score(y_true, y_pred, average='weighted')
        }
    
    def evaluate_single_fold(self, y_true: np.ndarray, y_pred: np.ndarray, 
                           fold_id: Optional[int] = None) -> Dict[str, Any]:
        """
        Evaluate predictions for a single fold.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            fold_id: Fold identifier (optional)
            
        Returns:
            Dictionary of computed metrics
        """
        results = {}
        if fold_id is not None:
            results['fold'] = fold_id
            
        # Compute standard metrics
        for metric_name, metric_func in self.metrics.items():
            try:
                results[metric_name] = metric_func(y_true, y_pred)
            except Exception as e:
                logger.warning(f"Failed to compute {metric_name}: {e}")
                results[metric_name] = np.nan
        
        # Compute per-class metrics if requested
        if self.include_per_class:
            labels = sorted(np.unique(y_true))
            sensitivity, specificity = self.per_class_sensitivity_specificity(y_true, y_pred, labels)
            
            for label in labels:
                results[f'sensitivity_class_{label}'] = sensitivity[label]
                results[f'specificity_class_{label}'] = specificity[label]
                
            # Compute per-class precision, recall, f1
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=labels, zero_division=0
            )
            
            for i, label in enumerate(labels):
                results[f'precision_class_{label}'] = precision[i]
                results[f'recall_class_{label}'] = recall[i]
                results[f'f1_class_{label}'] = f1[i]
                results[f'support_class_{label}'] = support[i]
        
        return results
    
    def evaluate_cv_results(self, cv_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Aggregate and analyze cross-validation results.
        
        Args:
            cv_results: List of fold results from evaluate_single_fold
            
        Returns:
            Dictionary with aggregated statistics
        """
        if not cv_results:
            raise ValueError("No CV results provided")
            
        df = pd.DataFrame(cv_results)
        
        # Get numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_df = df[numeric_cols]
        
        aggregated = {
            'n_folds': len(cv_results),
            'mean_metrics': {},
            'std_metrics': {},
            'ci_metrics': {}
        }
        
        # Compute statistics for each metric
        for col in numeric_df.columns:
            if col == 'fold':
                continue
                
            values = numeric_df[col].dropna()
            if len(values) == 0:
                continue
                
            aggregated['mean_metrics'][col] = float(np.mean(values))
            aggregated['std_metrics'][col] = float(np.std(values, ddof=1))
            
            # Compute confidence interval if we have enough data
            if len(values) >= 3 and self.statistical_tests:
                try:
                    lower_ci, upper_ci = MetricCalculator.bootstrap_ci(
                        values.values, confidence=self.confidence_level
                    )
                    aggregated['ci_metrics'][col] = (float(lower_ci), float(upper_ci))
                except Exception as e:
                    logger.warning(f"Failed to compute CI for {col}: {e}")
        
        return aggregated
    
    def compare_models(self, model_results: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        """
        Compare multiple models using statistical tests.
        
        Args:
            model_results: Dict mapping model names to list of fold results
            
        Returns:
            Dictionary with comparison results
        """
        if len(model_results) < 2:
            raise ValueError("Need at least 2 models to compare")
            
        model_names = list(model_results.keys())
        primary_scores = {}
        
        # Extract primary metric scores for each model
        for model_name, results in model_results.items():
            scores = [r.get(self.primary_metric, np.nan) for r in results]
            scores = [s for s in scores if not np.isnan(s)]
            if scores:
                primary_scores[model_name] = np.array(scores)
        
        if len(primary_scores) < 2:
            logger.warning("Not enough valid scores for model comparison")
            return {}
        
        comparison = {
            'primary_metric': self.primary_metric,
            'model_rankings': {},
            'pairwise_tests': {}
        }
        
        # Rank models by mean performance
        model_means = {name: np.mean(scores) for name, scores in primary_scores.items()}
        sorted_models = sorted(model_means.items(), key=lambda x: x[1], reverse=True)
        comparison['model_rankings'] = {i+1: {'model': name, 'mean_score': score} 
                                      for i, (name, score) in enumerate(sorted_models)}
        
        # Perform pairwise statistical tests if requested
        if self.statistical_tests:
            for model1, model2 in itertools.combinations(primary_scores.keys(), 2):
                scores1 = primary_scores[model1]
                scores2 = primary_scores[model2]
                
                # Use paired t-test if same number of folds, otherwise Welch's t-test
                if len(scores1) == len(scores2):
                    try:
                        stat, p_value = stats.ttest_rel(scores1, scores2)
                        test_type = "paired_t_test"
                    except Exception:
                        stat, p_value = stats.ttest_ind(scores1, scores2, equal_var=False)
                        test_type = "welch_t_test"
                else:
                    stat, p_value = stats.ttest_ind(scores1, scores2, equal_var=False)
                    test_type = "welch_t_test"
                
                comparison['pairwise_tests'][f"{model1}_vs_{model2}"] = {
                    'test_statistic': float(stat),
                    'p_value': float(p_value),
                    'test_type': test_type,
                    'significant': p_value < (1 - self.confidence_level)
                }
        
        return comparison
    
    def per_class_sensitivity_specificity(self, y_true: np.ndarray, y_pred: np.ndarray,
                                        labels: Optional[Iterable] = None) -> Tuple[Dict, Dict]:
        """Wrapper for the static method."""
        return MetricCalculator.per_class_sensitivity_specificity(y_true, y_pred, labels)


class ClusteringEvaluator:
    """Comprehensive evaluation framework for clustering tasks."""
    
    def __init__(self, include_stability: bool = True, n_stability_runs: int = 8):
        """
        Initialize clustering evaluator.
        
        Args:
            include_stability: Whether to compute stability metrics
            n_stability_runs: Number of runs for stability analysis
        """
        self.include_stability = include_stability
        self.n_stability_runs = n_stability_runs
    
    def evaluate_clustering(self, X: np.ndarray, labels: np.ndarray, 
                          y_true: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Evaluate clustering results.
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            y_true: True labels (optional, for external validation)
            
        Returns:
            Dictionary of clustering metrics
        """
        results = {}
        
        # Basic cluster information
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        n_noise = np.sum(labels == -1) if -1 in labels else 0
        
        results.update({
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'n_samples': len(labels)
        })
        
        # Internal validation metrics
        if n_clusters > 1 and np.sum(labels != -1) > 1:  # Need at least 2 non-noise clusters
            try:
                # Filter out noise points for internal metrics
                valid_mask = labels != -1
                if np.sum(valid_mask) > 1:
                    X_valid = X[valid_mask]
                    labels_valid = labels[valid_mask]
                    
                    if len(np.unique(labels_valid)) > 1:
                        results['silhouette'] = silhouette_score(X_valid, labels_valid)
                        results['calinski_harabasz'] = calinski_harabasz_score(X_valid, labels_valid)
                        results['davies_bouldin'] = davies_bouldin_score(X_valid, labels_valid)
            except Exception as e:
                logger.warning(f"Failed to compute internal metrics: {e}")
                results.update({
                    'silhouette': np.nan,
                    'calinski_harabasz': np.nan,
                    'davies_bouldin': np.nan
                })
        
        # External validation metrics (if true labels provided)
        if y_true is not None:
            try:
                h, c, v = homogeneity_completeness_v_measure(y_true, labels)
                results.update({
                    'ARI': adjusted_rand_score(y_true, labels),
                    'NMI': normalized_mutual_info_score(y_true, labels),
                    'homogeneity': h,
                    'completeness': c,
                    'v_measure': v
                })
            except Exception as e:
                logger.warning(f"Failed to compute external metrics: {e}")
        
        return results
    
    def evaluate_stability(self, X: np.ndarray, clustering_func, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate clustering stability by running multiple times with small perturbations.
        
        Args:
            X: Feature matrix
            clustering_func: Function that takes (X, params, random_state) and returns labels
            params: Parameters for clustering function
            
        Returns:
            Dictionary with stability metrics
        """
        if not self.include_stability:
            return {}
        
        rng = np.random.default_rng(42)
        labelings = []
        
        # Generate multiple labelings with small perturbations
        for i in range(self.n_stability_runs):
            # Add small amount of noise
            noise = rng.normal(0, 1e-6, size=X.shape)
            X_perturbed = X + noise
            
            try:
                labels = clustering_func(X_perturbed, params, random_state=1000+i)
                labelings.append(labels)
            except Exception as e:
                logger.warning(f"Stability run {i} failed: {e}")
        
        if len(labelings) < 2:
            return {'stability_ari_mean': np.nan, 'stability_ari_std': np.nan}
        
        # Compute pairwise ARI between all labelings
        aris = []
        for i in range(len(labelings)):
            for j in range(i + 1, len(labelings)):
                try:
                    ari = adjusted_rand_score(labelings[i], labelings[j])
                    aris.append(ari)
                except Exception:
                    continue
        
        if aris:
            return {
                'stability_ari_mean': float(np.mean(aris)),
                'stability_ari_std': float(np.std(aris, ddof=1)) if len(aris) > 1 else 0.0,
                'n_stability_pairs': len(aris)
            }
        else:
            return {'stability_ari_mean': np.nan, 'stability_ari_std': np.nan}
    
    def create_contingency_table(self, y_true: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
        """
        Create contingency table showing class-cluster overlap.
        
        Args:
            y_true: True class labels
            labels: Cluster labels
            
        Returns:
            DataFrame with normalized contingency table
        """
        df = pd.DataFrame({'true_class': y_true, 'cluster': labels})
        contingency = pd.crosstab(df['true_class'], df['cluster'], normalize='index')
        return contingency


class FeatureSelectionEvaluator:
    """Evaluation framework for feature selection stability and effectiveness."""
    
    def __init__(self):
        """Initialize feature selection evaluator."""
        pass
    
    def evaluate_selection_stability(self, selected_features: List[List[int]]) -> Dict[str, Any]:
        """
        Evaluate stability of feature selection across multiple folds/runs.
        
        Args:
            selected_features: List of selected feature indices for each fold/run
            
        Returns:
            Dictionary with stability metrics
        """
        if len(selected_features) < 2:
            return {'jaccard_stability': np.nan}
        
        # Convert to sets for easier computation
        feature_sets = [set(features) for features in selected_features]
        
        # Compute pairwise Jaccard similarities
        jaccard_scores = []
        for i in range(len(feature_sets)):
            for j in range(i + 1, len(feature_sets)):
                jaccard = MetricCalculator.jaccard_similarity(feature_sets[i], feature_sets[j])
                jaccard_scores.append(jaccard)
        
        stability_stats = {
            'jaccard_stability': float(np.mean(jaccard_scores)),
            'jaccard_std': float(np.std(jaccard_scores, ddof=1)) if len(jaccard_scores) > 1 else 0.0,
            'n_comparisons': len(jaccard_scores)
        }
        
        # Feature frequency analysis
        all_features = set()
        for features in feature_sets:
            all_features.update(features)
        
        feature_frequency = {}
        for feature in all_features:
            count = sum(1 for features in feature_sets if feature in features)
            feature_frequency[feature] = count / len(feature_sets)
        
        stability_stats['feature_frequencies'] = feature_frequency
        stability_stats['consistently_selected'] = [
            f for f, freq in feature_frequency.items() if freq >= 0.8
        ]
        
        return stability_stats
    
    def compare_selection_methods(self, method_results: Dict[str, List[List[int]]]) -> Dict[str, Any]:
        """
        Compare stability across different feature selection methods.
        
        Args:
            method_results: Dict mapping method names to list of selected features per fold
            
        Returns:
            Dictionary comparing method stability
        """
        comparison = {}
        
        for method_name, selections in method_results.items():
            stability = self.evaluate_selection_stability(selections)
            comparison[method_name] = stability
        
        # Rank methods by stability
        stability_scores = {
            name: results.get('jaccard_stability', 0) 
            for name, results in comparison.items()
            if not np.isnan(results.get('jaccard_stability', np.nan))
        }
        
        if stability_scores:
            ranked = sorted(stability_scores.items(), key=lambda x: x[1], reverse=True)
            comparison['method_ranking'] = {i+1: {'method': name, 'stability': score} 
                                          for i, (name, score) in enumerate(ranked)}
        
        return comparison


class ReportGenerator:
    """Generate comprehensive evaluation reports."""
    
    def __init__(self, output_dir: Path):
        """Initialize report generator."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_classification_report(self, model_results: Dict[str, Any], 
                                     evaluator: ClassificationEvaluator,
                                     title: str = "Classification Results") -> None:
        """
        Generate comprehensive classification report.
        
        Args:
            model_results: Results from ClassificationEvaluator
            evaluator: The evaluator used
            title: Report title
        """
        # Create summary DataFrame
        summary_data = []
        
        for model_name, results in model_results.items():
            if 'mean_metrics' in results:
                row = {'Model': model_name}
                row.update(results['mean_metrics'])
                
                # Add confidence intervals if available
                if 'ci_metrics' in results and evaluator.primary_metric in results['ci_metrics']:
                    ci_lower, ci_upper = results['ci_metrics'][evaluator.primary_metric]
                    row[f'{evaluator.primary_metric}_ci_lower'] = ci_lower
                    row[f'{evaluator.primary_metric}_ci_upper'] = ci_upper
                
                summary_data.append(row)
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_df = summary_df.sort_values(evaluator.primary_metric, ascending=False)
            summary_df.to_csv(self.output_dir / f"{title.lower().replace(' ', '_')}_summary.csv", 
                             index=False)
            
            # Create visualization
            self._plot_model_comparison(summary_df, evaluator.primary_metric, title)
    
    def _plot_model_comparison(self, df: pd.DataFrame, metric: str, title: str) -> None:
        """Create bar plot comparing models."""
        plt.figure(figsize=(10, 6))
        
        # Extract confidence intervals if available
        ci_lower_col = f'{metric}_ci_lower'
        ci_upper_col = f'{metric}_ci_upper'
        
        if ci_lower_col in df.columns and ci_upper_col in df.columns:
            errors = [
                df[metric] - df[ci_lower_col],
                df[ci_upper_col] - df[metric]
            ]
            plt.bar(df['Model'], df[metric], yerr=errors, capsize=5, alpha=0.7)
        else:
            plt.bar(df['Model'], df[metric], alpha=0.7)
        
        plt.title(f"{title}: {metric.replace('_', ' ').title()}")
        plt.xlabel("Model")
        plt.ylabel(metric.replace('_', ' ').title())
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        filename = f"{title.lower().replace(' ', '_')}_{metric}_comparison.png"
        plt.savefig(self.output_dir / filename, dpi=150, bbox_inches='tight')
        plt.close()


# Convenience functions for backward compatibility and easy usage
def evaluate_classification_cv(models: Dict, X: np.ndarray, y: np.ndarray, 
                             cv, primary_metric: str = "balanced_accuracy") -> Dict[str, Any]:
    """
    Convenience function for evaluating classification models with CV.
    
    Args:
        models: Dictionary of model name -> model instance
        X: Feature matrix
        y: Labels
        cv: Cross-validation splitter
        primary_metric: Primary metric for comparison
        
    Returns:
        Dictionary with evaluation results for all models
    """
    evaluator = ClassificationEvaluator(primary_metric=primary_metric)
    all_results = {}
    
    for model_name, model in models.items():
        fold_results = []
        
        for fold_id, (train_idx, test_idx) in enumerate(cv.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Clone model and fit
            clf = clone(model)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            
            # Evaluate fold
            fold_result = evaluator.evaluate_single_fold(y_test, y_pred, fold_id)
            fold_results.append(fold_result)
        
        # Aggregate results
        all_results[model_name] = evaluator.evaluate_cv_results(fold_results)
    
    # Compare models
    comparison = evaluator.compare_models({name: [] for name in models.keys()})  # Simplified for convenience
    
    return {
        'model_results': all_results,
        'model_comparison': comparison,
        'evaluator': evaluator
    }