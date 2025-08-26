#!/usr/bin/env python3
"""
Comprehensive Exploratory Data Analysis (EDA) Module

This module provides thorough exploratory analysis capabilities including:
- Data shape, types, and missing value analysis
- Target variable distribution and imbalance assessment
- Feature distributions and statistical summaries
- Correlation analysis and feature relationships  
- Outlier detection and visualization
- Dimensionality reduction for visualization
- Class separability analysis
- Feature importance preliminary assessment
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import logging

from visualization import ClassificationVisualizer, BLUE_THEME, BLUE_PALETTE

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ComprehensiveEDA:
    """
    Comprehensive Exploratory Data Analysis toolkit.
    
    Performs thorough analysis of datasets with focus on classification tasks,
    generating publication-quality visualizations and statistical summaries.
    """
    
    def __init__(self, X: np.ndarray, y: np.ndarray, 
                 feature_names: Optional[List[str]] = None,
                 class_names: Optional[Dict[int, str]] = None,
                 output_dir: Path = Path("eda_results")):
        """
        Initialize EDA analysis.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
            feature_names: Optional list of feature names
            class_names: Optional mapping of class labels to names
            output_dir: Directory for saving results
        """
        self.X = X
        self.y = y
        self.n_samples, self.n_features = X.shape
        self.n_classes = len(np.unique(y))
        
        # Generate feature names if not provided
        if feature_names is None:
            self.feature_names = [f"Feature_{i+1}" for i in range(self.n_features)]
        else:
            self.feature_names = feature_names
            
        # Generate class names if not provided  
        if class_names is None:
            self.class_names = {cls: f"Class_{cls}" for cls in np.unique(y)}
        else:
            self.class_names = class_names
            
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize results storage
        self.results = {}
        
        logger.info(f"EDA initialized: {self.n_samples} samples, {self.n_features} features, {self.n_classes} classes")
    
    def run_full_analysis(self) -> Dict[str, Any]:
        """
        Run comprehensive EDA analysis.
        
        Returns:
            Dictionary containing all analysis results
        """
        logger.info("Starting comprehensive EDA analysis...")
        
        # 1. Basic data overview
        logger.info("1. Analyzing data overview...")
        self.analyze_data_overview()
        
        # 2. Target variable analysis
        logger.info("2. Analyzing target variable...")
        self.analyze_target_variable()
        
        # 3. Feature distributions
        logger.info("3. Analyzing feature distributions...")
        self.analyze_feature_distributions()
        
        # 4. Correlation analysis
        logger.info("4. Analyzing correlations...")
        self.analyze_correlation_analysis()
        
        # 5. Outlier analysis
        logger.info("5. Detecting outliers...")
        self.detect_outliers()
        
        # 6. Class separability
        logger.info("6. Analyzing class separability...")
        self.analyze_class_separability()
        
        # 7. Dimensionality reduction visualization
        logger.info("7. Creating dimensionality reduction visualizations...")
        self.create_dimensionality_reduction_plots()
        
        # 8. Feature importance analysis
        logger.info("8. Analyzing feature importance...")
        self.analyze_feature_importance()
        
        # 9. Statistical summaries
        logger.info("9. Computing statistical summaries...")
        self.compute_statistical_summaries()
        
        # 10. Generate report
        logger.info("10. Generating comprehensive report...")
        self.generate_report()
        
        logger.info("EDA analysis complete!")
        return self.results
    
    def analyze_data_overview(self) -> None:
        """Analyze basic data properties."""
        overview = {
            'n_samples': self.n_samples,
            'n_features': self.n_features,
            'n_classes': self.n_classes,
            'feature_names': self.feature_names,
            'class_names': self.class_names,
            'memory_usage_mb': (self.X.nbytes + self.y.nbytes) / (1024 * 1024),
            'missing_values': {
                'X_missing': np.sum(np.isnan(self.X)),
                'y_missing': np.sum(np.isnan(self.y)),
                'X_infinite': np.sum(np.isinf(self.X)),
                'missing_percentage': np.sum(np.isnan(self.X)) / self.X.size * 100
            },
            'data_types': {
                'X_dtype': str(self.X.dtype),
                'y_dtype': str(self.y.dtype)
            }
        }
        
        self.results['data_overview'] = overview
        
        # Create data overview visualization
        self._plot_data_overview()
    
    def analyze_target_variable(self) -> None:
        """Analyze target variable distribution and imbalance."""
        unique_classes, class_counts = np.unique(self.y, return_counts=True)
        class_proportions = class_counts / len(self.y)
        
        # Calculate imbalance metrics
        imbalance_ratio = np.max(class_counts) / np.min(class_counts)
        gini_impurity = 1 - np.sum(class_proportions ** 2)
        entropy = -np.sum(class_proportions * np.log2(class_proportions + 1e-10))
        
        target_analysis = {
            'class_counts': dict(zip(unique_classes, class_counts)),
            'class_proportions': dict(zip(unique_classes, class_proportions)),
            'imbalance_ratio': imbalance_ratio,
            'is_balanced': imbalance_ratio <= 2.0,
            'gini_impurity': gini_impurity,
            'entropy': entropy,
            'majority_class': unique_classes[np.argmax(class_counts)],
            'minority_class': unique_classes[np.argmin(class_counts)]
        }
        
        self.results['target_analysis'] = target_analysis
        
        # Create target variable visualizations
        self._plot_target_distribution()
        self._plot_class_imbalance_analysis()
    
    def analyze_feature_distributions(self) -> None:
        """Analyze individual feature distributions."""
        feature_stats = []
        
        for i, feature_name in enumerate(self.feature_names):
            feature_data = self.X[:, i]
            
            # Basic statistics
            stats_dict = {
                'feature_name': feature_name,
                'mean': np.mean(feature_data),
                'median': np.median(feature_data),
                'std': np.std(feature_data),
                'min': np.min(feature_data),
                'max': np.max(feature_data),
                'q25': np.percentile(feature_data, 25),
                'q75': np.percentile(feature_data, 75),
                'iqr': np.percentile(feature_data, 75) - np.percentile(feature_data, 25),
                'skewness': stats.skew(feature_data),
                'kurtosis': stats.kurtosis(feature_data),
                'range': np.max(feature_data) - np.min(feature_data),
                'cv': np.std(feature_data) / np.mean(feature_data) if np.mean(feature_data) != 0 else np.inf
            }
            
            # Normality tests
            if len(feature_data) > 3:  # Minimum for tests
                try:
                    shapiro_stat, shapiro_p = stats.shapiro(feature_data[:5000] if len(feature_data) > 5000 else feature_data)
                    stats_dict['shapiro_p'] = shapiro_p
                    stats_dict['is_normal'] = shapiro_p > 0.05
                except:
                    stats_dict['shapiro_p'] = None
                    stats_dict['is_normal'] = False
            
            # Outlier detection using IQR method
            q1, q3 = stats_dict['q25'], stats_dict['q75']
            iqr = stats_dict['iqr']
            outlier_threshold_low = q1 - 1.5 * iqr
            outlier_threshold_high = q3 + 1.5 * iqr
            outliers = np.sum((feature_data < outlier_threshold_low) | (feature_data > outlier_threshold_high))
            stats_dict['n_outliers'] = outliers
            stats_dict['outlier_percentage'] = outliers / len(feature_data) * 100
            
            feature_stats.append(stats_dict)
        
        self.results['feature_distributions'] = feature_stats
        
        # Create feature distribution visualizations
        self._plot_feature_distributions()
        self._plot_feature_statistics_summary()
    
    def analyze_correlation_analysis(self) -> None:
        """Analyze feature correlations."""
        # Pearson correlation matrix
        corr_matrix = np.corrcoef(self.X.T)
        
        # Find highly correlated feature pairs
        high_corr_pairs = []
        for i in range(self.n_features):
            for j in range(i+1, self.n_features):
                corr_val = corr_matrix[i, j]
                if abs(corr_val) > 0.8:  # High correlation threshold
                    high_corr_pairs.append({
                        'feature1': self.feature_names[i],
                        'feature2': self.feature_names[j],
                        'correlation': corr_val,
                        'feature1_idx': i,
                        'feature2_idx': j
                    })
        
        # Calculate correlation statistics
        corr_stats = {
            'correlation_matrix': corr_matrix,
            'mean_abs_correlation': np.mean(np.abs(corr_matrix[np.triu_indices_from(corr_matrix, k=1)])),
            'max_correlation': np.max(np.abs(corr_matrix[np.triu_indices_from(corr_matrix, k=1)])),
            'high_corr_pairs': high_corr_pairs,
            'n_high_corr_pairs': len(high_corr_pairs)
        }
        
        self.results['correlation_analysis'] = corr_stats
        
        # Create correlation visualizations
        self._plot_correlation_matrix()
        self._plot_high_correlation_pairs()
    
    def detect_outliers(self) -> None:
        """Detect outliers using multiple methods."""
        outlier_methods = {}
        
        # 1. IQR method (already computed in feature distributions)
        iqr_outliers = []
        for i, feature_stats in enumerate(self.results['feature_distributions']):
            iqr_outliers.append(feature_stats['n_outliers'])
        
        # 2. Z-score method
        z_scores = np.abs(stats.zscore(self.X, axis=0))
        zscore_outliers = np.sum(z_scores > 3, axis=0)  # Count outliers per feature
        
        # 3. Isolation Forest (multivariate)
        try:
            from sklearn.ensemble import IsolationForest
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            outlier_labels = iso_forest.fit_predict(self.X)
            iso_outliers = np.sum(outlier_labels == -1)
        except:
            iso_outliers = 0
        
        outlier_methods = {
            'iqr_outliers_per_feature': iqr_outliers,
            'zscore_outliers_per_feature': zscore_outliers.tolist(),
            'isolation_forest_outliers': iso_outliers,
            'total_samples': self.n_samples
        }
        
        self.results['outlier_analysis'] = outlier_methods
        
        # Create outlier visualizations
        self._plot_outlier_analysis()
    
    def analyze_class_separability(self) -> None:
        """Analyze how well classes can be separated."""
        separability_metrics = {}
        
        # 1. Per-feature class separability using F-score
        f_scores, f_pvalues = f_classif(self.X, self.y)
        
        # 2. Mutual information
        mi_scores = mutual_info_classif(self.X, self.y, random_state=42)
        
        # 3. Between-class vs within-class variance ratio
        class_means = []
        class_vars = []
        for cls in np.unique(self.y):
            class_data = self.X[self.y == cls]
            class_means.append(np.mean(class_data, axis=0))
            class_vars.append(np.var(class_data, axis=0))
        
        class_means = np.array(class_means)
        class_vars = np.array(class_vars)
        
        # Between-class variance
        global_mean = np.mean(self.X, axis=0)
        between_class_var = np.var(class_means, axis=0)
        
        # Within-class variance (average)
        within_class_var = np.mean(class_vars, axis=0)
        
        # Fisher ratio (between/within variance)
        fisher_ratios = between_class_var / (within_class_var + 1e-10)
        
        separability_metrics = {
            'f_scores': f_scores.tolist(),
            'f_pvalues': f_pvalues.tolist(),
            'mi_scores': mi_scores.tolist(),
            'fisher_ratios': fisher_ratios.tolist(),
            'most_discriminative_features': {
                'by_f_score': np.argsort(f_scores)[::-1][:10].tolist(),
                'by_mutual_info': np.argsort(mi_scores)[::-1][:10].tolist(),
                'by_fisher_ratio': np.argsort(fisher_ratios)[::-1][:10].tolist()
            }
        }
        
        self.results['class_separability'] = separability_metrics
        
        # Create separability visualizations
        self._plot_class_separability()
        self._plot_discriminative_features()
    
    def create_dimensionality_reduction_plots(self) -> None:
        """Create dimensionality reduction visualizations."""
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(self.X)
        
        # 1. PCA
        pca = PCA(n_components=min(10, self.n_features), random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        
        # 2. LDA (for supervised dimensionality reduction)
        n_components_lda = min(self.n_classes - 1, self.n_features)
        if n_components_lda > 0:
            lda = LinearDiscriminantAnalysis(n_components=n_components_lda)
            X_lda = lda.fit_transform(X_scaled, self.y)
        else:
            X_lda = None
        
        # 3. t-SNE (for smaller datasets)
        if self.n_samples <= 2000:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, self.n_samples // 4))
            X_tsne = tsne.fit_transform(X_scaled)
        else:
            X_tsne = None
        
        dim_reduction_results = {
            'pca_explained_variance_ratio': pca.explained_variance_ratio_,
            'pca_cumsum_variance': np.cumsum(pca.explained_variance_ratio_),
            'lda_available': X_lda is not None,
            'tsne_available': X_tsne is not None
        }
        
        self.results['dimensionality_reduction'] = dim_reduction_results
        
        # Create visualizations
        self._plot_pca_analysis(X_pca, pca.explained_variance_ratio_)
        if X_lda is not None:
            self._plot_lda_analysis(X_lda)
        if X_tsne is not None:
            self._plot_tsne_analysis(X_tsne)
    
    def analyze_feature_importance(self) -> None:
        """Preliminary feature importance analysis."""
        # Use multiple methods for feature importance
        importance_scores = {}
        
        # 1. Univariate scores (already computed in class separability)
        f_scores = self.results['class_separability']['f_scores']
        mi_scores = self.results['class_separability']['mi_scores']
        
        # 2. Variance-based importance
        feature_variances = np.var(self.X, axis=0)
        
        # 3. Range-based importance
        feature_ranges = np.max(self.X, axis=0) - np.min(self.X, axis=0)
        
        # Normalize scores for comparison
        def normalize_scores(scores):
            scores = np.array(scores)
            return (scores - np.min(scores)) / (np.max(scores) - np.min(scores) + 1e-10)
        
        importance_scores = {
            'f_scores_norm': normalize_scores(f_scores).tolist(),
            'mi_scores_norm': normalize_scores(mi_scores).tolist(),
            'variance_scores_norm': normalize_scores(feature_variances).tolist(),
            'range_scores_norm': normalize_scores(feature_ranges).tolist()
        }
        
        # Compute composite importance score
        composite_score = (
            normalize_scores(f_scores) + 
            normalize_scores(mi_scores) + 
            normalize_scores(feature_variances) + 
            normalize_scores(feature_ranges)
        ) / 4
        
        importance_scores['composite_score'] = composite_score.tolist()
        importance_scores['top_features'] = np.argsort(composite_score)[::-1][:20].tolist()
        
        self.results['feature_importance'] = importance_scores
        
        # Create feature importance visualizations
        self._plot_feature_importance()
    
    def compute_statistical_summaries(self) -> None:
        """Compute comprehensive statistical summaries."""
        # Overall dataset statistics
        dataset_stats = {
            'feature_stats_summary': {
                'mean_feature_mean': np.mean([f['mean'] for f in self.results['feature_distributions']]),
                'mean_feature_std': np.mean([f['std'] for f in self.results['feature_distributions']]),
                'mean_skewness': np.mean([f['skewness'] for f in self.results['feature_distributions']]),
                'mean_kurtosis': np.mean([f['kurtosis'] for f in self.results['feature_distributions']]),
                'features_with_outliers': sum(1 for f in self.results['feature_distributions'] if f['n_outliers'] > 0),
                'features_approximately_normal': sum(1 for f in self.results['feature_distributions'] 
                                                   if f.get('is_normal', False))
            },
            'correlation_summary': {
                'mean_abs_correlation': self.results['correlation_analysis']['mean_abs_correlation'],
                'max_correlation': self.results['correlation_analysis']['max_correlation'],
                'highly_correlated_features': len(self.results['correlation_analysis']['high_corr_pairs'])
            }
        }
        
        self.results['statistical_summary'] = dataset_stats
    
    def generate_report(self) -> None:
        """Generate a comprehensive text report."""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("COMPREHENSIVE EXPLORATORY DATA ANALYSIS REPORT")
        report_lines.append("=" * 80)
        
        # Data Overview
        overview = self.results['data_overview']
        report_lines.append("\n1. DATA OVERVIEW")
        report_lines.append("-" * 40)
        report_lines.append(f"Dataset Shape: {overview['n_samples']} samples × {overview['n_features']} features")
        report_lines.append(f"Number of Classes: {overview['n_classes']}")
        report_lines.append(f"Memory Usage: {overview['memory_usage_mb']:.2f} MB")
        report_lines.append(f"Missing Values: {overview['missing_values']['X_missing']} ({overview['missing_values']['missing_percentage']:.2f}%)")
        
        # Target Analysis
        target = self.results['target_analysis']
        report_lines.append("\n2. TARGET VARIABLE ANALYSIS")
        report_lines.append("-" * 40)
        report_lines.append(f"Class Distribution:")
        for cls, count in target['class_counts'].items():
            proportion = target['class_proportions'][cls]
            report_lines.append(f"  Class {cls}: {count} samples ({proportion:.1%})")
        report_lines.append(f"Imbalance Ratio: {target['imbalance_ratio']:.2f}")
        report_lines.append(f"Dataset Balance: {'Balanced' if target['is_balanced'] else 'Imbalanced'}")
        report_lines.append(f"Gini Impurity: {target['gini_impurity']:.3f}")
        report_lines.append(f"Entropy: {target['entropy']:.3f}")
        
        # Feature Analysis Summary
        stats_summary = self.results['statistical_summary']['feature_stats_summary']
        report_lines.append("\n3. FEATURE ANALYSIS SUMMARY")
        report_lines.append("-" * 40)
        report_lines.append(f"Average Feature Mean: {stats_summary['mean_feature_mean']:.3f}")
        report_lines.append(f"Average Feature Std: {stats_summary['mean_feature_std']:.3f}")
        report_lines.append(f"Average Skewness: {stats_summary['mean_skewness']:.3f}")
        report_lines.append(f"Average Kurtosis: {stats_summary['mean_kurtosis']:.3f}")
        report_lines.append(f"Features with Outliers: {stats_summary['features_with_outliers']}/{overview['n_features']}")
        report_lines.append(f"Approximately Normal Features: {stats_summary['features_approximately_normal']}/{overview['n_features']}")
        
        # Correlation Analysis
        corr_summary = self.results['statistical_summary']['correlation_summary']
        report_lines.append("\n4. CORRELATION ANALYSIS")
        report_lines.append("-" * 40)
        report_lines.append(f"Mean Absolute Correlation: {corr_summary['mean_abs_correlation']:.3f}")
        report_lines.append(f"Maximum Correlation: {corr_summary['max_correlation']:.3f}")
        report_lines.append(f"Highly Correlated Feature Pairs: {corr_summary['highly_correlated_features']}")
        
        # Class Separability
        separability = self.results['class_separability']
        top_discriminative = separability['most_discriminative_features']['by_f_score'][:5]
        report_lines.append("\n5. CLASS SEPARABILITY")
        report_lines.append("-" * 40)
        report_lines.append("Top 5 Most Discriminative Features (by F-score):")
        for i, feat_idx in enumerate(top_discriminative):
            feat_name = self.feature_names[feat_idx]
            f_score = separability['f_scores'][feat_idx]
            report_lines.append(f"  {i+1}. {feat_name}: F-score = {f_score:.3f}")
        
        # Dimensionality Reduction
        dim_red = self.results['dimensionality_reduction']
        report_lines.append("\n6. DIMENSIONALITY REDUCTION")
        report_lines.append("-" * 40)
        n_components = len(dim_red['pca_explained_variance_ratio'])
        report_lines.append(f"PCA Variance Explained (first {min(5, n_components)} components): {dim_red['pca_explained_variance_ratio'][:5]}")
        cumsum_idx = min(9, n_components - 1)
        report_lines.append(f"Cumulative Variance ({cumsum_idx + 1} components): {dim_red['pca_cumsum_variance'][cumsum_idx]:.3f}")
        
        # Recommendations
        report_lines.append("\n7. RECOMMENDATIONS")
        report_lines.append("-" * 40)
        
        # Data quality recommendations
        if overview['missing_values']['missing_percentage'] > 5:
            report_lines.append("⚠ High percentage of missing values detected - consider imputation strategies")
        
        if not target['is_balanced']:
            report_lines.append("⚠ Class imbalance detected - consider using balanced sampling or cost-sensitive methods")
        
        if corr_summary['highly_correlated_features'] > 0:
            report_lines.append("⚠ Highly correlated features found - consider dimensionality reduction")
        
        if stats_summary['features_with_outliers'] > overview['n_features'] * 0.5:
            report_lines.append("⚠ Many features contain outliers - consider robust scaling methods")
        
        # Save report with UTF-8 encoding to handle Unicode characters
        report_path = self.output_dir / "eda_comprehensive_report.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
        
        logger.info(f"Comprehensive report saved to: {report_path}")
    
    # Visualization methods
    def _plot_data_overview(self) -> None:
        """Plot data overview dashboard."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Dataset Overview', fontsize=16, fontweight='bold')
        
        # Dataset dimensions
        axes[0, 0].bar(['Samples', 'Features', 'Classes'], 
                      [self.n_samples, self.n_features, self.n_classes],
                      color=[BLUE_THEME['primary'], BLUE_THEME['secondary'], BLUE_THEME['accent']])
        axes[0, 0].set_title('Dataset Dimensions')
        axes[0, 0].set_ylabel('Count')
        
        # Missing values
        missing_data = [
            self.results['data_overview']['missing_values']['X_missing'],
            self.n_samples * self.n_features - self.results['data_overview']['missing_values']['X_missing']
        ]
        axes[0, 1].pie(missing_data, labels=['Missing', 'Present'], autopct='%1.1f%%',
                      colors=[BLUE_THEME['light'], BLUE_THEME['primary']])
        axes[0, 1].set_title('Missing Values')
        
        # Memory usage
        axes[1, 0].bar(['Dataset'], [self.results['data_overview']['memory_usage_mb']],
                      color=BLUE_THEME['primary'])
        axes[1, 0].set_title('Memory Usage (MB)')
        axes[1, 0].set_ylabel('MB')
        
        # Data types info
        axes[1, 1].text(0.1, 0.7, f"Feature dtype: {self.results['data_overview']['data_types']['X_dtype']}", 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.5, f"Target dtype: {self.results['data_overview']['data_types']['y_dtype']}", 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.1, 0.3, f"Shape: ({self.n_samples}, {self.n_features})", 
                       fontsize=12, transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Data Types & Shape')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'data_overview.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_target_distribution(self) -> None:
        """Plot target variable distribution."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Class counts
        classes = list(self.results['target_analysis']['class_counts'].keys())
        counts = list(self.results['target_analysis']['class_counts'].values())
        
        bars = ax1.bar([self.class_names[cls] for cls in classes], counts, 
                      color=BLUE_PALETTE[:len(classes)])
        ax1.set_title('Class Distribution (Counts)', fontweight='bold')
        ax1.set_ylabel('Number of Samples')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}', ha='center', va='bottom', fontweight='bold')
        
        # Class proportions
        proportions = list(self.results['target_analysis']['class_proportions'].values())
        bars2 = ax2.bar([self.class_names[cls] for cls in classes], proportions,
                       color=BLUE_PALETTE[:len(classes)])
        ax2.set_title('Class Distribution (Proportions)', fontweight='bold')
        ax2.set_ylabel('Proportion')
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_ylim(0, 1.0)
        
        # Add proportion labels
        for bar, prop in zip(bars2, proportions):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{prop:.1%}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'target_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_class_imbalance_analysis(self) -> None:
        """Plot class imbalance analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Class Imbalance Analysis', fontsize=16, fontweight='bold')
        
        target_analysis = self.results['target_analysis']
        
        # Imbalance ratio
        axes[0, 0].bar(['Imbalance Ratio'], [target_analysis['imbalance_ratio']],
                      color=BLUE_THEME['primary'])
        axes[0, 0].set_title('Class Imbalance Ratio')
        axes[0, 0].set_ylabel('Ratio')
        axes[0, 0].axhline(y=2.0, color='red', linestyle='--', label='Balance Threshold')
        axes[0, 0].legend()
        
        # Gini impurity and entropy
        metrics = ['Gini Impurity', 'Entropy']
        values = [target_analysis['gini_impurity'], target_analysis['entropy']]
        axes[0, 1].bar(metrics, values, color=[BLUE_THEME['secondary'], BLUE_THEME['accent']])
        axes[0, 1].set_title('Impurity Measures')
        axes[0, 1].set_ylabel('Value')
        
        # Class sizes comparison
        classes = list(target_analysis['class_counts'].keys())
        counts = list(target_analysis['class_counts'].values())
        
        # Highlight majority and minority classes
        colors = []
        for cls in classes:
            if cls == target_analysis['majority_class']:
                colors.append('green')
            elif cls == target_analysis['minority_class']:
                colors.append('red')  
            else:
                colors.append(BLUE_THEME['primary'])
        
        axes[1, 0].bar([self.class_names[cls] for cls in classes], counts, color=colors)
        axes[1, 0].set_title('Majority vs Minority Classes')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Balance assessment
        balance_text = "Balanced" if target_analysis['is_balanced'] else "Imbalanced"
        balance_color = "green" if target_analysis['is_balanced'] else "red"
        
        axes[1, 1].text(0.5, 0.6, balance_text, fontsize=20, fontweight='bold',
                       ha='center', va='center', color=balance_color,
                       transform=axes[1, 1].transAxes)
        axes[1, 1].text(0.5, 0.4, f"Ratio: {target_analysis['imbalance_ratio']:.2f}",
                       fontsize=14, ha='center', va='center',
                       transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Balance Assessment')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'class_imbalance_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_feature_distributions(self) -> None:
        """Plot feature distribution analysis."""
        # Select top 12 features by variance for detailed analysis
        feature_stats = self.results['feature_distributions']
        top_features_idx = sorted(range(len(feature_stats)), 
                                key=lambda i: feature_stats[i]['std'], reverse=True)[:12]
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle('Feature Distributions (Top 12 by Variance)', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        for i, feat_idx in enumerate(top_features_idx):
            feature_data = self.X[:, feat_idx]
            feature_name = self.feature_names[feat_idx]
            
            # Histogram with KDE
            axes[i].hist(feature_data, bins=30, alpha=0.7, color=BLUE_THEME['accent'], 
                        density=True, edgecolor='black', linewidth=0.5)
            
            # Add statistical info
            stats_info = feature_stats[feat_idx]
            axes[i].axvline(stats_info['mean'], color='red', linestyle='--', 
                           linewidth=2, label=f"Mean: {stats_info['mean']:.2f}")
            axes[i].axvline(stats_info['median'], color='green', linestyle='--', 
                           linewidth=2, label=f"Median: {stats_info['median']:.2f}")
            
            axes[i].set_title(f"{feature_name}\nSkew: {stats_info['skewness']:.2f}, "
                             f"Kurt: {stats_info['kurtosis']:.2f}")
            axes[i].legend(fontsize=8)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_feature_statistics_summary(self) -> None:
        """Plot feature statistics summary."""
        feature_stats = self.results['feature_distributions']
        
        # Extract statistics
        means = [f['mean'] for f in feature_stats]
        stds = [f['std'] for f in feature_stats]
        skewnesses = [f['skewness'] for f in feature_stats]
        kurtoses = [f['kurtosis'] for f in feature_stats]
        outlier_pcts = [f['outlier_percentage'] for f in feature_stats]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Feature Statistics Summary', fontsize=16, fontweight='bold')
        
        # Means distribution
        axes[0, 0].hist(means, bins=20, alpha=0.7, color=BLUE_THEME['primary'])
        axes[0, 0].set_title('Distribution of Feature Means')
        axes[0, 0].set_xlabel('Mean Value')
        axes[0, 0].set_ylabel('Frequency')
        
        # Standard deviations
        axes[0, 1].hist(stds, bins=20, alpha=0.7, color=BLUE_THEME['secondary'])
        axes[0, 1].set_title('Distribution of Feature Standard Deviations')
        axes[0, 1].set_xlabel('Standard Deviation')
        axes[0, 1].set_ylabel('Frequency')
        
        # Skewness
        axes[0, 2].hist(skewnesses, bins=20, alpha=0.7, color=BLUE_THEME['accent'])
        axes[0, 2].set_title('Distribution of Feature Skewness')
        axes[0, 2].set_xlabel('Skewness')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].axvline(0, color='red', linestyle='--', label='Normal')
        axes[0, 2].legend()
        
        # Kurtosis
        axes[1, 0].hist(kurtoses, bins=20, alpha=0.7, color=BLUE_THEME['light'])
        axes[1, 0].set_title('Distribution of Feature Kurtosis')
        axes[1, 0].set_xlabel('Kurtosis')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(0, color='red', linestyle='--', label='Normal')
        axes[1, 0].legend()
        
        # Outlier percentages
        axes[1, 1].hist(outlier_pcts, bins=20, alpha=0.7, color=BLUE_THEME['dark'])
        axes[1, 1].set_title('Distribution of Outlier Percentages')
        axes[1, 1].set_xlabel('Outlier Percentage (%)')
        axes[1, 1].set_ylabel('Frequency')
        
        # Summary statistics
        summary_text = f"""
        Mean of Means: {np.mean(means):.3f}
        Mean of Stds: {np.mean(stds):.3f}
        Mean Skewness: {np.mean(skewnesses):.3f}
        Mean Kurtosis: {np.mean(kurtoses):.3f}
        Features with outliers: {sum(1 for p in outlier_pcts if p > 0)}
        """
        axes[1, 2].text(0.1, 0.5, summary_text, fontsize=12, 
                        transform=axes[1, 2].transAxes, verticalalignment='center')
        axes[1, 2].set_title('Summary Statistics')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_statistics_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_correlation_matrix(self) -> None:
        """Plot correlation matrix heatmap."""
        corr_matrix = self.results['correlation_analysis']['correlation_matrix']
        
        # For large matrices, show a subset
        if self.n_features > 50:
            # Show top 50 most variable features
            feature_vars = np.var(self.X, axis=0)
            top_features = np.argsort(feature_vars)[-50:]
            corr_subset = corr_matrix[np.ix_(top_features, top_features)]
            feature_names_subset = [self.feature_names[i] for i in top_features]
            title_suffix = " (Top 50 by Variance)"
        else:
            corr_subset = corr_matrix
            feature_names_subset = self.feature_names
            title_suffix = ""
        
        plt.figure(figsize=(12, 10))
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_subset, dtype=bool))
        im = plt.imshow(corr_subset, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        
        # Add colorbar
        plt.colorbar(im, label='Correlation Coefficient')
        
        # Set labels (only show every nth label for readability)
        n_labels = len(feature_names_subset)
        step = max(1, n_labels // 20)  # Show at most 20 labels
        tick_positions = range(0, n_labels, step)
        tick_labels = [feature_names_subset[i] for i in tick_positions]
        
        plt.xticks(tick_positions, tick_labels, rotation=45, ha='right')
        plt.yticks(tick_positions, tick_labels)
        
        plt.title(f'Feature Correlation Matrix{title_suffix}', fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_high_correlation_pairs(self) -> None:
        """Plot high correlation pairs."""
        high_corr_pairs = self.results['correlation_analysis']['high_corr_pairs']
        
        if not high_corr_pairs:
            # Create empty plot with message
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, 'No highly correlated feature pairs found\n(threshold: |r| > 0.8)', 
                    ha='center', va='center', fontsize=16, transform=plt.gca().transAxes)
            plt.title('Highly Correlated Feature Pairs', fontweight='bold')
            plt.axis('off')
            plt.savefig(self.output_dir / 'high_correlation_pairs.png', dpi=300, bbox_inches='tight')
            plt.close()
            return
        
        # Show top 10 pairs
        top_pairs = sorted(high_corr_pairs, key=lambda x: abs(x['correlation']), reverse=True)[:10]
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 10))
        fig.suptitle('Top 10 Highly Correlated Feature Pairs', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        for i, pair in enumerate(top_pairs):
            if i >= 10:
                break
                
            feat1_data = self.X[:, pair['feature1_idx']]
            feat2_data = self.X[:, pair['feature2_idx']]
            
            # Scatter plot
            axes[i].scatter(feat1_data, feat2_data, alpha=0.5, 
                           color=BLUE_THEME['primary'], s=10)
            
            # Add correlation line
            z = np.polyfit(feat1_data, feat2_data, 1)
            p = np.poly1d(z)
            axes[i].plot(feat1_data, p(feat1_data), "r--", alpha=0.8)
            
            axes[i].set_xlabel(pair['feature1'][:15] + '...' if len(pair['feature1']) > 15 else pair['feature1'])
            axes[i].set_ylabel(pair['feature2'][:15] + '...' if len(pair['feature2']) > 15 else pair['feature2'])
            axes[i].set_title(f"r = {pair['correlation']:.3f}")
            axes[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(len(top_pairs), 10):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'high_correlation_pairs.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_outlier_analysis(self) -> None:
        """Plot outlier analysis."""
        outlier_data = self.results['outlier_analysis']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Outlier Analysis', fontsize=16, fontweight='bold')
        
        # IQR outliers per feature
        iqr_outliers = outlier_data['iqr_outliers_per_feature']
        axes[0, 0].bar(range(len(iqr_outliers)), iqr_outliers, 
                      color=BLUE_THEME['primary'], alpha=0.7)
        axes[0, 0].set_title('IQR Outliers per Feature')
        axes[0, 0].set_xlabel('Feature Index')
        axes[0, 0].set_ylabel('Number of Outliers')
        
        # Z-score outliers per feature
        zscore_outliers = outlier_data['zscore_outliers_per_feature']
        axes[0, 1].bar(range(len(zscore_outliers)), zscore_outliers,
                      color=BLUE_THEME['secondary'], alpha=0.7)
        axes[0, 1].set_title('Z-Score Outliers per Feature (|z| > 3)')
        axes[0, 1].set_xlabel('Feature Index')
        axes[0, 1].set_ylabel('Number of Outliers')
        
        # Outlier method comparison
        total_iqr = sum(iqr_outliers)
        total_zscore = sum(zscore_outliers)
        iso_outliers = outlier_data['isolation_forest_outliers']
        
        methods = ['IQR Method', 'Z-Score Method', 'Isolation Forest']
        counts = [total_iqr, total_zscore, iso_outliers]
        
        axes[1, 0].bar(methods, counts, color=[BLUE_THEME['primary'], 
                                             BLUE_THEME['secondary'], 
                                             BLUE_THEME['accent']])
        axes[1, 0].set_title('Total Outliers by Detection Method')
        axes[1, 0].set_ylabel('Number of Outliers')
        axes[1, 0].tick_params(axis='x', rotation=15)
        
        # Features with most outliers
        feature_outlier_counts = [(i, count) for i, count in enumerate(iqr_outliers)]
        top_outlier_features = sorted(feature_outlier_counts, key=lambda x: x[1], reverse=True)[:10]
        
        if top_outlier_features[0][1] > 0:  # If there are any outliers
            feat_indices, outlier_counts = zip(*top_outlier_features)
            feat_names = [self.feature_names[i][:10] + '...' if len(self.feature_names[i]) > 10 
                         else self.feature_names[i] for i in feat_indices]
            
            axes[1, 1].barh(range(len(feat_names)), outlier_counts,
                           color=BLUE_THEME['accent'])
            axes[1, 1].set_yticks(range(len(feat_names)))
            axes[1, 1].set_yticklabels(feat_names)
            axes[1, 1].set_title('Top 10 Features by Outlier Count')
            axes[1, 1].set_xlabel('Number of Outliers')
        else:
            axes[1, 1].text(0.5, 0.5, 'No outliers detected', ha='center', va='center',
                           transform=axes[1, 1].transAxes, fontsize=16)
            axes[1, 1].set_title('Features with Most Outliers')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'outlier_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_class_separability(self) -> None:
        """Plot class separability analysis."""
        separability = self.results['class_separability']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Class Separability Analysis', fontsize=16, fontweight='bold')
        
        # F-scores distribution
        f_scores = separability['f_scores']
        axes[0, 0].hist(f_scores, bins=20, alpha=0.7, color=BLUE_THEME['primary'])
        axes[0, 0].set_title('Distribution of F-Scores')
        axes[0, 0].set_xlabel('F-Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(np.mean(f_scores), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(f_scores):.2f}')
        axes[0, 0].legend()
        
        # Mutual information scores
        mi_scores = separability['mi_scores']
        axes[0, 1].hist(mi_scores, bins=20, alpha=0.7, color=BLUE_THEME['secondary'])
        axes[0, 1].set_title('Distribution of Mutual Information Scores')
        axes[0, 1].set_xlabel('MI Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(np.mean(mi_scores), color='red', linestyle='--',
                          label=f'Mean: {np.mean(mi_scores):.3f}')
        axes[0, 1].legend()
        
        # Fisher ratios
        fisher_ratios = separability['fisher_ratios']
        axes[1, 0].hist(fisher_ratios, bins=20, alpha=0.7, color=BLUE_THEME['accent'])
        axes[1, 0].set_title('Distribution of Fisher Ratios')
        axes[1, 0].set_xlabel('Fisher Ratio (Between/Within Variance)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(np.mean(fisher_ratios), color='red', linestyle='--',
                          label=f'Mean: {np.mean(fisher_ratios):.2f}')
        axes[1, 0].legend()
        
        # Top discriminative features comparison
        top_f_score = separability['most_discriminative_features']['by_f_score'][:10]
        top_mi = separability['most_discriminative_features']['by_mutual_info'][:10]
        top_fisher = separability['most_discriminative_features']['by_fisher_ratio'][:10]
        
        # Count how often each feature appears in top 10
        feature_appearances = {}
        for feat_idx in top_f_score:
            feature_appearances[feat_idx] = feature_appearances.get(feat_idx, 0) + 1
        for feat_idx in top_mi:
            feature_appearances[feat_idx] = feature_appearances.get(feat_idx, 0) + 1
        for feat_idx in top_fisher:
            feature_appearances[feat_idx] = feature_appearances.get(feat_idx, 0) + 1
        
        # Plot most consistent features
        if feature_appearances:
            sorted_features = sorted(feature_appearances.items(), key=lambda x: x[1], reverse=True)[:10]
            feat_indices, appearances = zip(*sorted_features)
            feat_names = [self.feature_names[i][:10] + '...' if len(self.feature_names[i]) > 10 
                         else self.feature_names[i] for i in feat_indices]
            
            axes[1, 1].barh(range(len(feat_names)), appearances, color=BLUE_THEME['dark'])
            axes[1, 1].set_yticks(range(len(feat_names)))
            axes[1, 1].set_yticklabels(feat_names)
            axes[1, 1].set_title('Most Consistent Discriminative Features\n(Appearances in Top 10)')
            axes[1, 1].set_xlabel('Appearances Across Methods')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'class_separability.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_discriminative_features(self) -> None:
        """Plot detailed analysis of most discriminative features."""
        separability = self.results['class_separability']
        
        # Get top 6 features by F-score for detailed analysis
        top_features = separability['most_discriminative_features']['by_f_score'][:6]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Most Discriminative Features by Class', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        for i, feat_idx in enumerate(top_features):
            feature_data = self.X[:, feat_idx]
            feature_name = self.feature_names[feat_idx]
            
            # Box plot by class
            class_data = []
            class_labels = []
            for cls in sorted(np.unique(self.y)):
                class_mask = self.y == cls
                class_data.append(feature_data[class_mask])
                class_labels.append(self.class_names[cls])
            
            bp = axes[i].boxplot(class_data, labels=class_labels, patch_artist=True)
            
            # Color boxes
            colors = BLUE_PALETTE[:len(class_labels)]
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            
            f_score = separability['f_scores'][feat_idx]
            mi_score = separability['mi_scores'][feat_idx]
            
            axes[i].set_title(f"{feature_name}\nF-score: {f_score:.2f}, MI: {mi_score:.3f}")
            axes[i].tick_params(axis='x', rotation=15)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'discriminative_features_by_class.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_pca_analysis(self, X_pca: np.ndarray, explained_variance_ratio: np.ndarray) -> None:
        """Plot PCA analysis."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Principal Component Analysis', fontsize=16, fontweight='bold')
        
        # Explained variance ratio
        n_components = len(explained_variance_ratio)
        axes[0].bar(range(1, n_components + 1), explained_variance_ratio, 
                   color=BLUE_THEME['primary'], alpha=0.7)
        axes[0].set_title('Explained Variance per Component')
        axes[0].set_xlabel('Principal Component')
        axes[0].set_ylabel('Explained Variance Ratio')
        axes[0].set_xticks(range(1, min(n_components + 1, 11)))
        
        # Cumulative explained variance
        cumsum_var = np.cumsum(explained_variance_ratio)
        axes[1].plot(range(1, n_components + 1), cumsum_var, 
                    'o-', color=BLUE_THEME['primary'], linewidth=2, markersize=6)
        axes[1].axhline(y=0.8, color='red', linestyle='--', label='80% threshold')
        axes[1].axhline(y=0.95, color='orange', linestyle='--', label='95% threshold')
        axes[1].set_title('Cumulative Explained Variance')
        axes[1].set_xlabel('Number of Components')
        axes[1].set_ylabel('Cumulative Explained Variance')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim(1, min(n_components, 10))
        
        # 2D projection
        unique_classes = sorted(np.unique(self.y))
        colors = BLUE_PALETTE[:len(unique_classes)]
        
        for i, cls in enumerate(unique_classes):
            class_mask = self.y == cls
            axes[2].scatter(X_pca[class_mask, 0], X_pca[class_mask, 1], 
                           c=colors[i], label=self.class_names[cls], alpha=0.6, s=20)
        
        axes[2].set_xlabel(f'PC1 ({explained_variance_ratio[0]:.1%} variance)')
        axes[2].set_ylabel(f'PC2 ({explained_variance_ratio[1]:.1%} variance)')
        axes[2].set_title('2D PCA Projection')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'pca_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_lda_analysis(self, X_lda: np.ndarray) -> None:
        """Plot LDA analysis."""
        if X_lda.shape[1] == 1:
            # 1D LDA
            fig, ax = plt.subplots(figsize=(12, 6))
            
            unique_classes = sorted(np.unique(self.y))
            colors = BLUE_PALETTE[:len(unique_classes)]
            
            for i, cls in enumerate(unique_classes):
                class_mask = self.y == cls
                ax.hist(X_lda[class_mask, 0], bins=20, alpha=0.6, 
                       color=colors[i], label=self.class_names[cls])
            
            ax.set_xlabel('Linear Discriminant 1')
            ax.set_ylabel('Frequency')
            ax.set_title('Linear Discriminant Analysis (1D)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
        else:
            # 2D LDA
            fig, ax = plt.subplots(figsize=(10, 8))
            
            unique_classes = sorted(np.unique(self.y))
            colors = BLUE_PALETTE[:len(unique_classes)]
            
            for i, cls in enumerate(unique_classes):
                class_mask = self.y == cls
                ax.scatter(X_lda[class_mask, 0], X_lda[class_mask, 1],
                          c=colors[i], label=self.class_names[cls], alpha=0.6, s=20)
            
            ax.set_xlabel('Linear Discriminant 1')
            ax.set_ylabel('Linear Discriminant 2')
            ax.set_title('Linear Discriminant Analysis (2D)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'lda_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_tsne_analysis(self, X_tsne: np.ndarray) -> None:
        """Plot t-SNE analysis."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        unique_classes = sorted(np.unique(self.y))
        colors = BLUE_PALETTE[:len(unique_classes)]
        
        for i, cls in enumerate(unique_classes):
            class_mask = self.y == cls
            ax.scatter(X_tsne[class_mask, 0], X_tsne[class_mask, 1],
                      c=colors[i], label=self.class_names[cls], alpha=0.6, s=20)
        
        ax.set_xlabel('t-SNE Component 1')
        ax.set_ylabel('t-SNE Component 2')
        ax.set_title('t-SNE Analysis (2D)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'tsne_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_feature_importance(self) -> None:
        """Plot feature importance analysis."""
        importance_data = self.results['feature_importance']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Feature Importance Analysis', fontsize=16, fontweight='bold')
        
        # Top features by composite score
        top_features_idx = importance_data['top_features'][:15]
        composite_scores = [importance_data['composite_score'][i] for i in top_features_idx]
        feature_names_top = [self.feature_names[i][:12] + '...' if len(self.feature_names[i]) > 12 
                            else self.feature_names[i] for i in top_features_idx]
        
        axes[0, 0].barh(range(len(feature_names_top)), composite_scores, color=BLUE_THEME['primary'])
        axes[0, 0].set_yticks(range(len(feature_names_top)))
        axes[0, 0].set_yticklabels(feature_names_top)
        axes[0, 0].set_title('Top 15 Features (Composite Score)')
        axes[0, 0].set_xlabel('Composite Importance Score')
        
        # Method comparison for top 10 features
        top_10_idx = importance_data['top_features'][:10]
        
        f_scores_top = [importance_data['f_scores_norm'][i] for i in top_10_idx]
        mi_scores_top = [importance_data['mi_scores_norm'][i] for i in top_10_idx]
        var_scores_top = [importance_data['variance_scores_norm'][i] for i in top_10_idx]
        range_scores_top = [importance_data['range_scores_norm'][i] for i in top_10_idx]
        
        x = np.arange(len(top_10_idx))
        width = 0.2
        
        axes[0, 1].bar(x - 1.5*width, f_scores_top, width, label='F-Score', color=BLUE_PALETTE[0])
        axes[0, 1].bar(x - 0.5*width, mi_scores_top, width, label='Mutual Info', color=BLUE_PALETTE[1])
        axes[0, 1].bar(x + 0.5*width, var_scores_top, width, label='Variance', color=BLUE_PALETTE[2])
        axes[0, 1].bar(x + 1.5*width, range_scores_top, width, label='Range', color=BLUE_PALETTE[3])
        
        axes[0, 1].set_title('Importance Methods Comparison (Top 10)')
        axes[0, 1].set_xlabel('Feature Rank')
        axes[0, 1].set_ylabel('Normalized Importance Score')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels([f'{i+1}' for i in range(len(top_10_idx))])
        axes[0, 1].legend()
        
        # Feature importance distribution
        all_composite_scores = importance_data['composite_score']
        axes[1, 0].hist(all_composite_scores, bins=20, alpha=0.7, color=BLUE_THEME['accent'])
        axes[1, 0].set_title('Distribution of Composite Importance Scores')
        axes[1, 0].set_xlabel('Composite Score')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(np.mean(all_composite_scores), color='red', linestyle='--',
                          label=f'Mean: {np.mean(all_composite_scores):.3f}')
        axes[1, 0].legend()
        
        # Correlation between different importance measures
        corr_data = np.array([
            importance_data['f_scores_norm'],
            importance_data['mi_scores_norm'],
            importance_data['variance_scores_norm'],
            importance_data['range_scores_norm']
        ])
        
        corr_matrix = np.corrcoef(corr_data)
        methods = ['F-Score', 'Mutual Info', 'Variance', 'Range']
        
        im = axes[1, 1].imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        axes[1, 1].set_xticks(range(len(methods)))
        axes[1, 1].set_yticks(range(len(methods)))
        axes[1, 1].set_xticklabels(methods)
        axes[1, 1].set_yticklabels(methods)
        axes[1, 1].set_title('Correlation Between Importance Methods')
        
        # Add correlation values to heatmap
        for i in range(len(methods)):
            for j in range(len(methods)):
                axes[1, 1].text(j, i, f'{corr_matrix[i, j]:.2f}', 
                               ha='center', va='center', color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black')
        
        plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_importance_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()