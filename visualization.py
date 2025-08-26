#!/usr/bin/env python3
"""
Visualization Module

This module provides comprehensive visualization capabilities for:
- Classification performance analysis (Q1a, Q1b, Q1c, Q2c)
- Clustering results visualization (Q2a, Q2b, Q2c)
- Feature selection stability analysis (Q1b, Q1c)
- Statistical analysis and reporting

All visualizations use a consistent professional blue theme with
publication-quality formatting and statistical rigor.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from pathlib import Path
import logging
from abc import ABC, abstractmethod
import itertools
from scipy import stats
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Professional blue color palette
BLUE_THEME = {
    'primary': '#1f4e79',      # Deep blue
    'secondary': '#2e75b6',     # Medium blue  
    'accent': '#5b9bd5',        # Light blue
    'light': '#b4d7ff',         # Very light blue
    'dark': '#0f2c47',          # Very dark blue
    'background': '#ffffff',    # White background
    'text': '#2c2c2c',          # Dark gray text
    'grid': '#e8e8e8',          # Light gray grid
}

# Color sequence for multiple series
BLUE_PALETTE = [
    BLUE_THEME['primary'],
    BLUE_THEME['secondary'], 
    BLUE_THEME['accent'],
    BLUE_THEME['light'],
    BLUE_THEME['dark'],
    '#8db4e2',  # Medium-light blue
    '#4a90c4',  # Medium-dark blue
    '#d1e5ff',  # Pale blue
]

class StyleManager:
    """Manages consistent styling across all visualizations."""
    
    def __init__(self, style_name: str = 'blue_professional'):
        """Initialize style manager with blue theme."""
        self.style_name = style_name
        self.setup_style()
    
    def setup_style(self):
        """Configure matplotlib with professional blue theme."""
        # Set the style parameters
        plt.style.use('default')  # Start with clean slate
        
        # Configure matplotlib parameters
        plt.rcParams.update({
            # Figure settings
            'figure.figsize': (10, 6),
            'figure.dpi': 150,
            'figure.facecolor': BLUE_THEME['background'],
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.facecolor': BLUE_THEME['background'],
            
            # Font settings
            'font.family': 'sans-serif',
            'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
            'font.size': 11,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            
            # Color settings
            'axes.facecolor': BLUE_THEME['background'],
            'axes.edgecolor': BLUE_THEME['text'],
            'axes.labelcolor': BLUE_THEME['text'],
            'text.color': BLUE_THEME['text'],
            'xtick.color': BLUE_THEME['text'],
            'ytick.color': BLUE_THEME['text'],
            
            # Grid settings
            'axes.grid': True,
            'grid.color': BLUE_THEME['grid'],
            'grid.alpha': 0.7,
            'grid.linewidth': 0.5,
            
            # Line and marker settings
            'lines.linewidth': 2,
            'lines.markersize': 6,
            'patch.linewidth': 0.5,
            'patch.facecolor': BLUE_THEME['accent'],
            
            # Legend settings
            'legend.frameon': True,
            'legend.fancybox': True,
            'legend.shadow': False,
            'legend.framealpha': 0.9,
            'legend.facecolor': BLUE_THEME['background'],
            'legend.edgecolor': BLUE_THEME['grid'],
        })
    
    def get_colors(self, n_colors: int) -> List[str]:
        """Get n colors from the blue palette."""
        if n_colors <= len(BLUE_PALETTE):
            return BLUE_PALETTE[:n_colors]
        else:
            # Generate additional blue shades if needed
            base_colors = BLUE_PALETTE
            additional = []
            for i in range(n_colors - len(BLUE_PALETTE)):
                # Create variations of existing colors
                base_idx = i % len(BLUE_PALETTE)
                base_color = BLUE_PALETTE[base_idx]
                # Add some variation (not implemented for simplicity)
                additional.append(base_color)
            return base_colors + additional
    
    def apply_professional_formatting(self, ax: plt.Axes, title: str = None):
        """Apply professional formatting to an axes object."""
        if title:
            ax.set_title(title, fontweight='bold', pad=20)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Style remaining spines
        ax.spines['left'].set_color(BLUE_THEME['text'])
        ax.spines['bottom'].set_color(BLUE_THEME['text'])
        
        # Improve grid
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_axisbelow(True)


class BaseVisualizer(ABC):
    """Base class for all visualizers with common functionality."""
    
    def __init__(self, style_manager: Optional[StyleManager] = None):
        """Initialize base visualizer."""
        self.style_manager = style_manager or StyleManager()
        self.colors = self.style_manager.get_colors(10)  # Default color set
    
    def save_figure(self, fig: plt.Figure, save_path: Union[str, Path], 
                   close_fig: bool = True):
        """Save figure with consistent settings."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        fig.savefig(save_path, dpi=300, bbox_inches='tight', 
                   facecolor=BLUE_THEME['background'], edgecolor='none')
        
        if close_fig:
            plt.close(fig)
        
        logger.info(f"Saved figure: {save_path}")


class ClassificationVisualizer(BaseVisualizer):
    """Specialized visualizer for classification tasks."""
    
    def __init__(self, style_manager: Optional[StyleManager] = None,
                 highlight_imbalance: bool = True, show_confidence: bool = True):
        """
        Initialize classification visualizer.
        
        Args:
            style_manager: Style manager instance
            highlight_imbalance: Whether to highlight minority class performance
            show_confidence: Whether to show confidence intervals where applicable
        """
        super().__init__(style_manager)
        self.highlight_imbalance = highlight_imbalance
        self.show_confidence = show_confidence
    
    def plot_model_comparison(self, results: Dict[str, Dict], 
                            primary_metric: str = 'balanced_accuracy',
                            save_path: Optional[Union[str, Path]] = None,
                            title: Optional[str] = None) -> plt.Figure:
        """
        Create bar plot comparing model performance with confidence intervals.
        
        Args:
            results: Dict of model_name -> {'mean_metrics': {}, 'ci_metrics': {}}
            primary_metric: Metric to plot
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        # Extract data
        model_names = []
        scores = []
        errors_lower = []
        errors_upper = []
        
        for model_name, result in results.items():
            if 'mean_metrics' in result and primary_metric in result['mean_metrics']:
                model_names.append(model_name)
                score = result['mean_metrics'][primary_metric]
                scores.append(score)
                
                # Get confidence intervals if available
                if (self.show_confidence and 'ci_metrics' in result 
                    and primary_metric in result['ci_metrics']):
                    ci_lower, ci_upper = result['ci_metrics'][primary_metric]
                    errors_lower.append(score - ci_lower)
                    errors_upper.append(ci_upper - score)
                else:
                    errors_lower.append(0)
                    errors_upper.append(0)
        
        if not model_names:
            raise ValueError("No valid results found for plotting")
        
        # Sort by performance
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        model_names = [model_names[i] for i in sorted_indices]
        scores = [scores[i] for i in sorted_indices]
        errors_lower = [errors_lower[i] for i in sorted_indices]
        errors_upper = [errors_upper[i] for i in sorted_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Create bars with color gradient (best to worst)
        colors = self.colors[:len(model_names)]
        bars = ax.bar(model_names, scores, color=colors, 
                     yerr=[errors_lower, errors_upper] if self.show_confidence else None,
                     capsize=5, alpha=0.8, edgecolor=BLUE_THEME['primary'], linewidth=0.5)
        
        # Highlight best performer
        if bars:
            bars[0].set_color(BLUE_THEME['primary'])
            bars[0].set_alpha(1.0)
            bars[0].set_edgecolor(BLUE_THEME['dark'])
            bars[0].set_linewidth(2)
        
        # Formatting
        metric_label = primary_metric.replace('_', ' ').title()
        ax.set_ylabel(metric_label, fontweight='bold')
        ax.set_xlabel('Model', fontweight='bold')
        
        if title is None:
            title = f'Model Performance Comparison: {metric_label}'
        
        self.style_manager.apply_professional_formatting(ax, title)
        
        # Rotate x-axis labels if needed
        if len(max(model_names, key=len)) > 12:
            plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{score:.3f}', ha='center', va='bottom', 
                   fontweight='bold', color=BLUE_THEME['text'])
        
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            class_names: Optional[List[str]] = None,
                            normalize: str = 'true',
                            save_path: Optional[Union[str, Path]] = None,
                            title: str = 'Confusion Matrix') -> plt.Figure:
        """
        Create an enhanced confusion matrix visualization.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names for classes
            normalize: 'true', 'pred', 'all', or None
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        # Compute confusion matrix
        labels = sorted(np.unique(y_true))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        if normalize:
            if normalize == 'true':
                cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            elif normalize == 'pred':
                cm = cm.astype('float') / cm.sum(axis=0)
            elif normalize == 'all':
                cm = cm.astype('float') / cm.sum()
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create heatmap with blue colormap
        cmap = plt.cm.Blues
        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # Set labels
        if class_names is None:
            class_names = [f'Class {label}' for label in labels]
        
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            color = "white" if cm[i, j] > thresh else BLUE_THEME['primary']
            text = f'{cm[i, j]:.2f}' if normalize else f'{cm[i, j]:d}'
            ax.text(j, i, text, ha="center", va="center", 
                   color=color, fontweight='bold')
        
        # Formatting
        ax.set_ylabel('True Label', fontweight='bold')
        ax.set_xlabel('Predicted Label', fontweight='bold')
        self.style_manager.apply_professional_formatting(ax, title)
        
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig
    
    def plot_per_class_performance(self, results: Dict[str, Dict], 
                                 class_labels: List[int],
                                 save_path: Optional[Union[str, Path]] = None,
                                 title: str = 'Per-Class Performance') -> plt.Figure:
        """
        Create radar chart showing per-class sensitivity and specificity.
        
        Args:
            results: Results from evaluation with per-class metrics
            class_labels: List of class labels
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        # Extract per-class metrics
        metrics_data = {}
        
        for model_name, result in results.items():
            if 'mean_metrics' not in result:
                continue
                
            sensitivity = []
            specificity = []
            
            for class_label in class_labels:
                sens_key = f'sensitivity_class_{class_label}'
                spec_key = f'specificity_class_{class_label}'
                
                if sens_key in result['mean_metrics']:
                    sensitivity.append(result['mean_metrics'][sens_key])
                if spec_key in result['mean_metrics']:
                    specificity.append(result['mean_metrics'][spec_key])
            
            if sensitivity and specificity:
                metrics_data[model_name] = {
                    'sensitivity': sensitivity,
                    'specificity': specificity
                }
        
        if not metrics_data:
            raise ValueError("No per-class metrics found")
        
        # Create figure with subplots for sensitivity and specificity
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Sensitivity plot
        x = np.arange(len(class_labels))
        width = 0.8 / len(metrics_data)
        
        for i, (model_name, data) in enumerate(metrics_data.items()):
            offset = (i - len(metrics_data)/2 + 0.5) * width
            bars = ax1.bar(x + offset, data['sensitivity'], width, 
                          label=model_name, color=self.colors[i % len(self.colors)],
                          alpha=0.8)
        
        ax1.set_xlabel('Class', fontweight='bold')
        ax1.set_ylabel('Sensitivity (Recall)', fontweight='bold')
        ax1.set_title('Per-Class Sensitivity', fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'Class {label}' for label in class_labels])
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Specificity plot
        for i, (model_name, data) in enumerate(metrics_data.items()):
            offset = (i - len(metrics_data)/2 + 0.5) * width
            bars = ax2.bar(x + offset, data['specificity'], width, 
                          label=model_name, color=self.colors[i % len(self.colors)],
                          alpha=0.8)
        
        ax2.set_xlabel('Class', fontweight='bold')
        ax2.set_ylabel('Specificity', fontweight='bold')
        ax2.set_title('Per-Class Specificity', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([f'Class {label}' for label in class_labels])
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Apply styling
        for ax in [ax1, ax2]:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.set_ylim(0, 1.0)
        
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig

    def plot_performance_boxplot(self, df: pd.DataFrame, metric: str = "balanced_accuracy",
                                group_col: str = "classifier", save_path: Optional[Path] = None,
                                title: Optional[str] = None) -> None:
        """Create boxplot for performance metric by group."""
        plt.style.use('default')
        
        if title is None:
            title = f"{metric.replace('_', ' ').title()} by {group_col.replace('_', ' ').title()}"
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create boxplot
        box_plot = df.boxplot(column=metric, by=group_col, ax=ax, rot=45, 
                             patch_artist=True, return_type='dict')
        
        # Apply blue theme to boxes
        for patch in box_plot[metric]['boxes']:
            patch.set_facecolor(BLUE_THEME['accent'])
            patch.set_alpha(0.7)
        
        ax.set_title(title)
        ax.set_xlabel('')
        plt.suptitle('')  # Remove default title
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance boxplot saved to {save_path}")
        
        plt.close()

    def plot_class_distribution(self, class_counts: pd.Series, save_path: Optional[Path] = None,
                               title: str = "Class Distribution") -> None:
        """Plot class distribution as bar chart."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(class_counts.index, class_counts.values, 
                     color=BLUE_THEME['primary'], alpha=0.8)
        
        ax.set_title(title)
        ax.set_xlabel("Class Label")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Class distribution plot saved to {save_path}")
        
        plt.close()

    def plot_metrics_heatmap(self, data: pd.DataFrame, title: str = "Metrics Heatmap",
                            save_path: Optional[Path] = None) -> None:
        """Create heatmap visualization for metrics data."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create heatmap with blue colormap
        im = ax.imshow(data.values, aspect="auto", cmap='Blues')
        
        # Set ticks and labels
        ax.set_yticks(range(len(data.index)))
        ax.set_yticklabels(data.index)
        ax.set_xticks(range(len(data.columns)))
        ax.set_xticklabels(data.columns, rotation=45)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Value")
        
        ax.set_title(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics heatmap saved to {save_path}")
        
        plt.close()

    def plot_learning_curve(self, data: pd.DataFrame, x_col: str, y_col: str,
                           title: str = "Learning Curve", save_path: Optional[Path] = None) -> None:
        """Plot learning curve (performance vs training size)."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(data[x_col], data[y_col], marker="o", 
               color=BLUE_THEME['primary'], linewidth=2, markersize=6)
        
        ax.set_xlabel(x_col.replace('_', ' ').title())
        ax.set_ylabel(y_col.replace('_', ' ').title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Learning curve saved to {save_path}")
        
        plt.close()

    def plot_learning_curves_with_validation(self, train_scores: np.ndarray, val_scores: np.ndarray, 
                                            train_sizes: np.ndarray, classifier_name: str,
                                            save_path: Optional[Path] = None,
                                            title: Optional[str] = None) -> None:
        """
        Plot learning curves showing training and validation performance.
        
        Args:
            train_scores: Training scores (n_sizes, n_folds)
            val_scores: Validation scores (n_sizes, n_folds)
            train_sizes: Training set sizes
            classifier_name: Name of the classifier
            save_path: Where to save the figure
            title: Plot title
        """
        if title is None:
            title = f"Learning Curves: {classifier_name}"
        
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Calculate means and std
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        # Plot training scores
        ax.plot(train_sizes, train_mean, 'o-', color=BLUE_THEME['primary'], 
                linewidth=2, markersize=6, label='Training Score')
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.2, color=BLUE_THEME['primary'])
        
        # Plot validation scores
        ax.plot(train_sizes, val_mean, 'o-', color=BLUE_THEME['secondary'], 
                linewidth=2, markersize=6, label='Validation Score')
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.2, color=BLUE_THEME['secondary'])
        
        ax.set_xlabel('Training Set Size', fontweight='bold')
        ax.set_ylabel('Balanced Accuracy', fontweight='bold')
        ax.set_title(title, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.0)
        
        # Style the plot
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Learning curves saved to {save_path}")
        
        plt.close()


class ClusteringVisualizer(BaseVisualizer):
    """Specialized visualizer for clustering tasks."""
    
    def plot_silhouette_analysis(self, X: np.ndarray, labels: np.ndarray,
                                save_path: Optional[Union[str, Path]] = None,
                                title: str = 'Silhouette Analysis') -> plt.Figure:
        """
        Create silhouette analysis plot.
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        from sklearn.metrics import silhouette_samples, silhouette_score
        
        # Compute silhouette scores
        silhouette_avg = silhouette_score(X, labels)
        sample_silhouette_values = silhouette_samples(X, labels)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        y_lower = 10
        unique_labels = sorted(np.unique(labels))
        
        for i, cluster_label in enumerate(unique_labels):
            if cluster_label == -1:  # Skip noise points
                continue
                
            # Aggregate silhouette scores for samples belonging to cluster
            cluster_silhouette_values = sample_silhouette_values[labels == cluster_label]
            cluster_silhouette_values.sort()
            
            size_cluster = cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster
            
            color = self.colors[i % len(self.colors)]
            ax.fill_betweenx(np.arange(y_lower, y_upper),
                            0, cluster_silhouette_values,
                            facecolor=color, edgecolor=color, alpha=0.7)
            
            # Label the silhouette plots with their cluster numbers at the middle
            ax.text(-0.05, y_lower + 0.5 * size_cluster, str(cluster_label))
            y_lower = y_upper + 10
        
        ax.set_xlabel('Silhouette Coefficient Values', fontweight='bold')
        ax.set_ylabel('Cluster Label', fontweight='bold')
        
        # Add vertical line for average silhouette score
        ax.axvline(x=silhouette_avg, color=BLUE_THEME['primary'], 
                  linestyle="--", linewidth=2, 
                  label=f'Average Score: {silhouette_avg:.3f}')
        
        ax.legend()
        self.style_manager.apply_professional_formatting(ax, title)
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig
    
    def plot_cluster_quality_comparison(self, results: Dict[str, Dict],
                                      save_path: Optional[Union[str, Path]] = None,
                                      title: str = 'Clustering Quality Comparison') -> plt.Figure:
        """
        Compare clustering algorithms using multiple internal metrics.
        
        Args:
            results: Dict of algorithm_name -> metrics dict
            save_path: Where to save the figure  
            title: Plot title
            
        Returns:
            Figure object
        """
        # Extract metrics
        algorithms = []
        silhouette_scores = []
        calinski_scores = []
        davies_bouldin_scores = []
        
        for alg_name, metrics in results.items():
            if all(metric in metrics for metric in ['silhouette', 'calinski_harabasz', 'davies_bouldin']):
                algorithms.append(alg_name)
                silhouette_scores.append(metrics['silhouette'])
                calinski_scores.append(metrics['calinski_harabasz'])
                davies_bouldin_scores.append(metrics['davies_bouldin'])
        
        if not algorithms:
            raise ValueError("No valid clustering results found")
        
        # Create subplot figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Silhouette scores (higher is better)
        bars1 = axes[0].bar(algorithms, silhouette_scores, color=self.colors[0], alpha=0.8)
        axes[0].set_title('Silhouette Score\n(Higher is Better)', fontweight='bold')
        axes[0].set_ylabel('Silhouette Score', fontweight='bold')
        
        # Calinski-Harabasz scores (higher is better)  
        bars2 = axes[1].bar(algorithms, calinski_scores, color=self.colors[1], alpha=0.8)
        axes[1].set_title('Calinski-Harabasz Index\n(Higher is Better)', fontweight='bold')
        axes[1].set_ylabel('Calinski-Harabasz Index', fontweight='bold')
        
        # Davies-Bouldin scores (lower is better)
        bars3 = axes[2].bar(algorithms, davies_bouldin_scores, color=self.colors[2], alpha=0.8)
        axes[2].set_title('Davies-Bouldin Index\n(Lower is Better)', fontweight='bold') 
        axes[2].set_ylabel('Davies-Bouldin Index', fontweight='bold')
        
        # Add value labels on bars
        for bars, values in [(bars1, silhouette_scores), 
                           (bars2, calinski_scores), 
                           (bars3, davies_bouldin_scores)]:
            for bar, value in zip(bars, values):
                if not np.isnan(value):
                    height = bar.get_height()
                    bar.axes.text(bar.get_x() + bar.get_width()/2., height,
                                 f'{value:.3f}', ha='center', va='bottom', 
                                 fontweight='bold', fontsize=9)
        
        # Apply styling to all subplots
        for ax in axes:
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig
    
    def plot_cluster_visualization_2d(self, X: np.ndarray, labels: np.ndarray,
                                     y_true: Optional[np.ndarray] = None,
                                     method: str = 'PCA',
                                     save_path: Optional[Union[str, Path]] = None,
                                     title: str = 'Cluster Visualization') -> plt.Figure:
        """
        Create 2D visualization of clustering results using dimensionality reduction.
        
        Args:
            X: Feature matrix
            labels: Cluster labels
            y_true: True class labels (optional)
            method: 'PCA' or 'TSNE'
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        # Perform dimensionality reduction
        if method == 'PCA':
            reducer = PCA(n_components=2, random_state=42)
            X_2d = reducer.fit_transform(X)
            explained_var = reducer.explained_variance_ratio_
            xlabel = f'PC1 ({explained_var[0]:.1%} variance)'
            ylabel = f'PC2 ({explained_var[1]:.1%} variance)'
        elif method == 'TSNE':
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X)-1))
            X_2d = reducer.fit_transform(X)
            xlabel = 't-SNE Component 1'
            ylabel = 't-SNE Component 2'
        else:
            raise ValueError("Method must be 'PCA' or 'TSNE'")
        
        # Create figure
        n_plots = 2 if y_true is not None else 1
        fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 6))
        if n_plots == 1:
            axes = [axes]
        
        # Plot clustering results
        unique_labels = sorted(np.unique(labels))
        colors = self.colors[:len(unique_labels)]
        
        for i, label in enumerate(unique_labels):
            if label == -1:  # Noise points
                color = 'gray'
                marker = 'x'
                alpha = 0.5
            else:
                color = colors[i % len(colors)]
                marker = 'o'
                alpha = 0.7
                
            mask = labels == label
            axes[0].scatter(X_2d[mask, 0], X_2d[mask, 1], 
                           c=color, marker=marker, alpha=alpha, s=50,
                           label=f'Cluster {label}' if label != -1 else 'Noise')
        
        axes[0].set_xlabel(xlabel, fontweight='bold')
        axes[0].set_ylabel(ylabel, fontweight='bold')
        axes[0].set_title('Clustering Results', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot true classes if available
        if y_true is not None:
            unique_classes = sorted(np.unique(y_true))
            class_colors = self.colors[:len(unique_classes)]
            
            for i, class_label in enumerate(unique_classes):
                mask = y_true == class_label
                axes[1].scatter(X_2d[mask, 0], X_2d[mask, 1],
                               c=class_colors[i % len(class_colors)], 
                               marker='o', alpha=0.7, s=50,
                               label=f'Class {class_label}')
            
            axes[1].set_xlabel(xlabel, fontweight='bold')
            axes[1].set_ylabel(ylabel, fontweight='bold')
            axes[1].set_title('True Classes', fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        # Apply styling
        for ax in axes:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        fig.suptitle(f'{title} ({method})', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig

    def plot_silhouette_vs_k(self, df: pd.DataFrame, save_path: Optional[Path] = None,
                            title: str = "Silhouette vs k") -> None:
        """Plot silhouette score vs number of clusters."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(df["k"], df["silhouette"], marker="o", 
               color=BLUE_THEME['primary'], linewidth=2, markersize=6)
        
        ax.set_xlabel("k")
        ax.set_ylabel("Silhouette")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Silhouette vs k plot saved to {save_path}")
        
        plt.close()

    def plot_contingency_heatmap(self, cont: pd.DataFrame, title: str = "Class-Cluster Overlap",
                                save_path: Optional[Path] = None) -> None:
        """Create contingency heatmap showing class-cluster overlap."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(cont.values, aspect="auto", cmap='Blues')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("P(class in cluster)")
        
        # Set ticks and labels
        ax.set_yticks(range(cont.shape[0]))
        ax.set_yticklabels(cont.index)
        ax.set_xticks(range(cont.shape[1]))
        ax.set_xticklabels(cont.columns, rotation=45)
        
        ax.set_title(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Contingency heatmap saved to {save_path}")
        
        plt.close()

    def plot_parameter_grid(self, df: pd.DataFrame, method: str, 
                           save_path: Optional[Path] = None,
                           title: str = "Parameter Grid Search") -> None:
        """Plot parameter grid search results."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if method == "DBSCAN":
            for ms in sorted(df["min_samples"].unique()):
                sub = df[df["min_samples"] == ms]
                ax.plot(sub["eps"], sub["silhouette"], marker="o", 
                       label=f"min_samples={ms}")
            ax.set_xlabel("eps")
        else:
            ax.plot(df["min_samples"], df["silhouette"], marker="o", 
                   color=BLUE_THEME['primary'])
            ax.set_xlabel("min_samples")
        
        ax.set_ylabel("Silhouette")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        if method == "DBSCAN":
            ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Parameter grid plot saved to {save_path}")
        
        plt.close()

    def plot_stability_comparison(self, df: pd.DataFrame, save_path: Optional[Path] = None,
                                 title: str = "Clustering Stability by Method") -> None:
        """Plot stability comparison across methods."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(df["method"], df["stability_ari_mean"], 
                     color=BLUE_THEME['primary'], alpha=0.8)
        
        ax.set_ylabel("Mean pairwise ARI (stability)")
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=30)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Stability comparison plot saved to {save_path}")
        
        plt.close()

    def plot_metric_comparison(self, df: pd.DataFrame, metric: str, 
                              save_path: Optional[Path] = None,
                              title: Optional[str] = None) -> None:
        """Plot metric comparison across methods."""
        if title is None:
            title = f"{metric} by Method"
            
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(df["method"], df[metric], 
                     color=BLUE_THEME['primary'], alpha=0.8)
        
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.tick_params(axis='x', rotation=30)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metric comparison plot saved to {save_path}")
        
        plt.close()

    def plot_metric_vs_noise(self, df: pd.DataFrame, x_col: str, y_col: str,
                            title: str = "Metric vs Noise Features",
                            ylabel: Optional[str] = None,
                            save_path: Optional[Path] = None) -> None:
        """Plot metric vs number of noise features."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(df[x_col], df[y_col], marker="o", 
               color=BLUE_THEME['primary'], linewidth=2, markersize=6)
        
        ax.set_xlabel("# added noise features")
        ax.set_ylabel(ylabel or y_col.replace('_', ' ').title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metric vs noise plot saved to {save_path}")
        
        plt.close()

    def plot_metric_vs_sample_size(self, df: pd.DataFrame, x_col: str, y_col: str,
                                  title: str = "Metric vs Sample Size",
                                  save_path: Optional[Path] = None) -> None:
        """Plot metric vs sample size."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(df[x_col], df[y_col], marker="o", 
               color=BLUE_THEME['primary'], linewidth=2, markersize=6)
        
        ax.set_xlabel("Train fraction")
        ax.set_ylabel(y_col.replace('_', ' ').title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metric vs sample size plot saved to {save_path}")
        
        plt.close()

    def plot_performance_deterioration_with_ci(self, df: pd.DataFrame, x_col: str, y_col: str,
                                              group_col: Optional[str] = None,
                                              title: str = "Performance vs Sample Size",
                                              save_path: Optional[Path] = None) -> None:
        """
        Plot performance deterioration curves with confidence intervals.
        
        Args:
            df: DataFrame with performance data across multiple repeats
            x_col: Column name for x-axis (e.g., 'train_frac')
            y_col: Column name for y-axis (e.g., 'balanced_accuracy') 
            group_col: Optional column to group by (e.g., 'classifier')
            title: Plot title
            save_path: Where to save the figure
        """
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        if group_col is not None:
            # Multiple series
            groups = sorted(df[group_col].unique())
            colors = [BLUE_THEME['primary'], BLUE_THEME['secondary'], BLUE_THEME['accent']]
            
            for i, group in enumerate(groups):
                group_data = df[df[group_col] == group]
                
                # Calculate statistics for each x value
                stats = group_data.groupby(x_col)[y_col].agg(['mean', 'std', 'count']).reset_index()
                
                # Calculate 95% confidence intervals
                from scipy import stats as scipy_stats
                confidence_level = 0.95
                alpha = 1 - confidence_level
                
                ci_lower = []
                ci_upper = []
                
                for _, row in stats.iterrows():
                    if row['count'] > 1:
                        se = row['std'] / np.sqrt(row['count'])
                        t_val = scipy_stats.t.ppf(1 - alpha/2, row['count'] - 1)
                        margin = t_val * se
                        ci_lower.append(row['mean'] - margin)
                        ci_upper.append(row['mean'] + margin)
                    else:
                        ci_lower.append(row['mean'])
                        ci_upper.append(row['mean'])
                
                color = colors[i % len(colors)]
                
                # Plot mean line
                ax.plot(stats[x_col], stats['mean'], 'o-', 
                       color=color, linewidth=2, markersize=6, label=group)
                
                # Plot confidence intervals
                ax.fill_between(stats[x_col], ci_lower, ci_upper,
                               alpha=0.2, color=color)
                
        else:
            # Single series
            stats = df.groupby(x_col)[y_col].agg(['mean', 'std', 'count']).reset_index()
            
            # Calculate 95% confidence intervals
            from scipy import stats as scipy_stats
            confidence_level = 0.95
            alpha = 1 - confidence_level
            
            ci_lower = []
            ci_upper = []
            
            for _, row in stats.iterrows():
                if row['count'] > 1:
                    se = row['std'] / np.sqrt(row['count'])
                    t_val = scipy_stats.t.ppf(1 - alpha/2, row['count'] - 1)
                    margin = t_val * se
                    ci_lower.append(row['mean'] - margin)
                    ci_upper.append(row['mean'] + margin)
                else:
                    ci_lower.append(row['mean'])
                    ci_upper.append(row['mean'])
            
            # Plot mean line
            ax.plot(stats[x_col], stats['mean'], 'o-', 
                   color=BLUE_THEME['primary'], linewidth=2, markersize=6)
            
            # Plot confidence intervals
            ax.fill_between(stats[x_col], ci_lower, ci_upper,
                           alpha=0.2, color=BLUE_THEME['primary'], 
                           label='95% Confidence Interval')
        
        ax.set_xlabel(x_col.replace('_', ' ').title())
        ax.set_ylabel(y_col.replace('_', ' ').title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        if group_col is not None or 'Confidence' in str(ax.get_legend_handles_labels()[1]):
            ax.legend()
        
        # Style improvements
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance deterioration plot saved to {save_path}")
        
        plt.close()


class FeatureSelectionVisualizer(BaseVisualizer):
    """Specialized visualizer for feature selection analysis."""
    
    def plot_selection_stability(self, stability_results: Dict[str, Dict],
                                save_path: Optional[Union[str, Path]] = None,
                                title: str = 'Feature Selection Stability') -> plt.Figure:
        """
        Plot feature selection stability comparison across methods.
        
        Args:
            stability_results: Results from FeatureSelectionEvaluator
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        # Extract stability scores
        methods = []
        stability_scores = []
        
        for method_name, results in stability_results.items():
            if 'jaccard_stability' in results and not np.isnan(results['jaccard_stability']):
                methods.append(method_name)
                stability_scores.append(results['jaccard_stability'])
        
        if not methods:
            raise ValueError("No valid stability results found")
        
        # Sort by stability
        sorted_indices = sorted(range(len(stability_scores)), 
                              key=lambda i: stability_scores[i], reverse=True)
        methods = [methods[i] for i in sorted_indices]
        stability_scores = [stability_scores[i] for i in sorted_indices]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bars
        bars = ax.bar(methods, stability_scores, color=self.colors[:len(methods)], 
                     alpha=0.8, edgecolor=BLUE_THEME['primary'], linewidth=0.5)
        
        # Highlight best performer
        if bars:
            bars[0].set_color(BLUE_THEME['primary'])
            bars[0].set_alpha(1.0)
            bars[0].set_edgecolor(BLUE_THEME['dark'])
            bars[0].set_linewidth(2)
        
        # Add value labels
        for bar, score in zip(bars, stability_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{score:.3f}', ha='center', va='bottom', 
                   fontweight='bold', color=BLUE_THEME['text'])
        
        # Formatting
        ax.set_ylabel('Jaccard Stability', fontweight='bold')
        ax.set_xlabel('Feature Selection Method', fontweight='bold')
        ax.set_ylim(0, 1.0)
        
        # Add reference line at 0.5
        ax.axhline(y=0.5, color=BLUE_THEME['secondary'], linestyle='--', alpha=0.7,
                  label='Moderate Stability (0.5)')
        ax.legend()
        
        self.style_manager.apply_professional_formatting(ax, title)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig
    
    def plot_feature_frequency(self, stability_results: Dict[str, Dict], 
                             top_n: int = 20,
                             save_path: Optional[Union[str, Path]] = None,
                             title: str = 'Feature Selection Frequency') -> plt.Figure:
        """
        Plot how frequently each feature is selected across methods.
        
        Args:
            stability_results: Results from FeatureSelectionEvaluator
            top_n: Number of top features to show
            save_path: Where to save the figure
            title: Plot title
            
        Returns:
            Figure object
        """
        # Aggregate feature frequencies across all methods
        all_features = {}
        
        for method_name, results in stability_results.items():
            if 'feature_frequencies' in results:
                for feature, freq in results['feature_frequencies'].items():
                    if feature not in all_features:
                        all_features[feature] = []
                    all_features[feature].append(freq)
        
        # Calculate average frequency across methods
        avg_frequencies = {}
        for feature, freqs in all_features.items():
            avg_frequencies[feature] = np.mean(freqs)
        
        if not avg_frequencies:
            raise ValueError("No feature frequency data found")
        
        # Get top N features
        sorted_features = sorted(avg_frequencies.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_features[:top_n]
        
        features, frequencies = zip(*top_features)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create horizontal bar plot for better readability
        bars = ax.barh(range(len(features)), frequencies, 
                      color=self.colors[0], alpha=0.8,
                      edgecolor=BLUE_THEME['primary'], linewidth=0.5)
        
        # Highlight consistently selected features (>0.8)
        for i, (bar, freq) in enumerate(zip(bars, frequencies)):
            if freq >= 0.8:
                bar.set_color(BLUE_THEME['primary'])
                bar.set_alpha(1.0)
        
        # Add value labels
        for i, (bar, freq) in enumerate(zip(bars, frequencies)):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                   f'{freq:.2f}', ha='left', va='center', 
                   fontweight='bold', fontsize=9)
        
        # Formatting
        ax.set_xlabel('Average Selection Frequency', fontweight='bold')
        ax.set_ylabel('Feature Index', fontweight='bold')
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels([f'Feature {f}' for f in features])
        ax.set_xlim(0, 1.0)
        
        # Add reference line at 0.8
        ax.axvline(x=0.8, color=BLUE_THEME['secondary'], linestyle='--', alpha=0.7,
                  label='High Consistency (0.8)')
        ax.legend()
        
        self.style_manager.apply_professional_formatting(ax, title)
        plt.tight_layout()
        
        if save_path:
            self.save_figure(fig, save_path, close_fig=False)
        
        return fig

    def plot_performance_vs_k(self, data: pd.DataFrame, x_col: str, y_col: str,
                              group_col: str, title: str = "Performance vs k",
                              save_path: Optional[Path] = None) -> None:
        """Plot performance vs number of features for different methods."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = [BLUE_THEME['primary'], BLUE_THEME['secondary'], BLUE_THEME['accent'], BLUE_THEME['light']]
        
        for i, (method, grp) in enumerate(data.groupby(group_col)):
            xs = sorted(grp[x_col].unique())
            ys = [grp[grp[x_col] == x][y_col].values[0] for x in xs]
            ax.plot(xs, ys, marker="o", label=method, 
                   color=colors[i % len(colors)], linewidth=2, markersize=6)
        
        ax.set_xlabel(x_col.replace('_', ' ').title())
        ax.set_ylabel(y_col.replace('_', ' ').title())
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance vs k plot saved to {save_path}")
        
        plt.close()

    def plot_stability_vs_k(self, data: pd.DataFrame, x_col: str, y_col: str,
                           group_col: str, title: str = "Stability vs k",
                           save_path: Optional[Path] = None) -> None:
        """Plot stability vs number of features for different methods."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = [BLUE_THEME['primary'], BLUE_THEME['secondary'], BLUE_THEME['accent'], BLUE_THEME['light']]
        
        for i, (method, grp) in enumerate(data.groupby(group_col)):
            xs = sorted(grp[x_col].unique())
            ys = [grp[grp[x_col] == x][y_col].values[0] for x in xs]
            ax.plot(xs, ys, marker="o", label=method,
                   color=colors[i % len(colors)], linewidth=2, markersize=6)
        
        ax.set_xlabel(x_col.replace('_', ' ').title())
        ax.set_ylabel(y_col.replace('_', ' ').title())
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Stability vs k plot saved to {save_path}")
        
        plt.close()

    def plot_performance_vs_added_features(self, plot_data: List[Tuple[str, pd.Series, pd.Series]],
                                          title: str = "Performance vs Added Features",
                                          save_path: Optional[Path] = None) -> None:
        """Plot performance vs number of added features."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = [BLUE_THEME['primary'], BLUE_THEME['secondary']]
        
        for i, (mode, x_data, y_data) in enumerate(plot_data):
            ax.plot(x_data, y_data, marker="o", label=mode,
                   color=colors[i % len(colors)], linewidth=2, markersize=6)
        
        ax.set_xlabel("# added features")
        ax.set_ylabel("Mean balanced accuracy")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance vs added features plot saved to {save_path}")
        
        plt.close()

    def plot_stability_vs_added_features(self, plot_data: List[Tuple[str, pd.Series, pd.Series]],
                                        title: str = "Stability vs Added Features",
                                        save_path: Optional[Path] = None) -> None:
        """Plot stability vs number of added features."""
        plt.style.use('default')
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = [BLUE_THEME['primary'], BLUE_THEME['secondary']]
        
        for i, (mode, x_data, y_data) in enumerate(plot_data):
            ax.plot(x_data, y_data, marker="o", label=mode,
                   color=colors[i % len(colors)], linewidth=2, markersize=6)
        
        ax.set_xlabel("# added features")
        ax.set_ylabel("Mean Jaccard stability")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Stability vs added features plot saved to {save_path}")
        
        plt.close()

    def plot_feature_selection_frequency_heatmap(self, selected_features_dict: Dict, 
                                                n_features: int, outdir: Path,
                                                title: str = "Feature Selection Frequency Heatmap") -> None:
        """
        Create heatmap showing how frequently each feature is selected across CV folds.
        
        Args:
            selected_features_dict: Dict with keys (method, classifier, k) and values as list of selected feature sets per fold
            n_features: Total number of features in dataset
            outdir: Output directory for plots
            title: Base title for plots
        """
        plt.style.use('default')
        
        # Create frequency matrix for each unique combination
        for (method, classifier, k), fold_sets in selected_features_dict.items():
            if len(fold_sets) < 2:
                continue
                
            # Create frequency array
            feature_freq = np.zeros(n_features)
            n_folds = len(fold_sets)
            
            for feature_set in fold_sets:
                for feature_idx in feature_set:
                    if feature_idx < n_features:
                        feature_freq[feature_idx] += 1
            
            # Convert to frequencies (0-1)
            feature_freq = feature_freq / n_folds
            
            # Only show features that were selected at least once
            selected_at_least_once = feature_freq > 0
            if not np.any(selected_at_least_once):
                continue
                
            # Create heatmap data
            selected_indices = np.where(selected_at_least_once)[0]
            freq_data = feature_freq[selected_indices].reshape(1, -1)
            
            # Create figure
            fig, ax = plt.subplots(figsize=(max(10, len(selected_indices)//2), 3))
            
            # Create heatmap
            im = ax.imshow(freq_data, cmap='RdYlBu_r', vmin=0, vmax=1, aspect='auto')
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, fraction=0.02)
            cbar.set_label('Selection Frequency')
            
            # Set ticks and labels
            ax.set_yticks([0])
            ax.set_yticklabels([f'{method}+{classifier}'])
            ax.set_xticks(range(len(selected_indices)))
            ax.set_xticklabels([f'F{i}' for i in selected_indices], rotation=45)
            
            # Add frequency annotations
            for i, freq in enumerate(freq_data[0]):
                color = 'white' if freq > 0.5 else 'black'
                ax.text(i, 0, f'{freq:.2f}', ha='center', va='center', 
                       color=color, fontsize=8, fontweight='bold')
            
            ax.set_title(f'{title}\n{method} + {classifier} (k={k})')
            ax.set_xlabel('Feature Index')
            
            plt.tight_layout()
            
            # Save plot
            safe_name = f"{method.replace(' ', '_')}_{classifier.replace(' ', '_')}_k{k}"
            save_path = outdir / f"feature_freq_heatmap_{safe_name}.png"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature frequency heatmap saved to {save_path}")
            
            plt.close()


class ReportGenerator(BaseVisualizer):
    """Generate comprehensive visualization reports."""
    
    def __init__(self, output_dir: Union[str, Path], 
                 style_manager: Optional[StyleManager] = None):
        """Initialize report generator."""
        super().__init__(style_manager)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_classification_report(self, results: Dict[str, Dict],
                                   y_true: Optional[np.ndarray] = None,
                                   y_pred_dict: Optional[Dict[str, np.ndarray]] = None,
                                   report_name: str = "classification_analysis") -> List[Path]:
        """
        Create comprehensive classification analysis report.
        
        Args:
            results: Model evaluation results
            y_true: True labels (optional, for confusion matrices)
            y_pred_dict: Dict of model predictions (optional)
            report_name: Base name for report files
            
        Returns:
            List of created file paths
        """
        created_files = []
        
        # Initialize visualizers
        clf_viz = ClassificationVisualizer(self.style_manager)
        
        # 1. Model comparison plot
        comparison_path = self.output_dir / f"{report_name}_model_comparison.png"
        clf_viz.plot_model_comparison(results, save_path=comparison_path)
        created_files.append(comparison_path)
        
        # 2. Per-class performance (if available)
        class_labels = set()
        has_per_class = False
        
        for res in results.values():
            for key in res.get('mean_metrics', {}):
                if key.startswith('sensitivity_class_'):
                    class_label = int(key.split('_')[-1])
                    class_labels.add(class_label)
                    has_per_class = True
        
        if has_per_class and class_labels:
            try:
                class_labels = sorted(class_labels)
                per_class_path = self.output_dir / f"{report_name}_per_class.png"
                clf_viz.plot_per_class_performance(results, class_labels, save_path=per_class_path)
                created_files.append(per_class_path)
            except ValueError as e:
                logger.warning(f"Could not create per-class plot: {e}")
        
        # 3. Confusion matrices (if predictions available)
        if y_true is not None and y_pred_dict is not None:
            for model_name, y_pred in y_pred_dict.items():
                cm_path = self.output_dir / f"{report_name}_confusion_{model_name.replace(' ', '_')}.png"
                clf_viz.plot_confusion_matrix(y_true, y_pred, 
                                            title=f"Confusion Matrix: {model_name}",
                                            save_path=cm_path)
                created_files.append(cm_path)
        
        logger.info(f"Created {len(created_files)} classification visualization files")
        return created_files


# Convenience functions for easy usage
def quick_model_comparison(results: Dict[str, Dict], 
                         save_path: Union[str, Path],
                         metric: str = 'balanced_accuracy') -> None:
    """Quick function to create model comparison plot."""
    viz = ClassificationVisualizer()
    viz.plot_model_comparison(results, primary_metric=metric, save_path=save_path)


def quick_clustering_analysis(X: np.ndarray, labels: np.ndarray,
                            save_path: Union[str, Path],
                            y_true: Optional[np.ndarray] = None) -> None:
    """Quick function to create clustering analysis plots."""
    viz = ClusteringVisualizer()
    viz.plot_cluster_visualization_2d(X, labels, y_true=y_true, save_path=save_path)


# Initialize global style manager
_global_style_manager = StyleManager()


def set_global_style(style_name: str = 'blue_professional') -> None:
    """Set global style for all visualizations."""
    global _global_style_manager
    _global_style_manager = StyleManager(style_name)