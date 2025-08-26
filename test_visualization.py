#!/usr/bin/env python3
"""
Test suite for visualization module.

This module comprehensively tests all visualization functions and ensures
they create proper plots with the blue theme and professional formatting.
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os
import tempfile
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import make_classification, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Add current directory to path to import our modules
sys.path.append(os.path.dirname(__file__))
from visualization import (
    StyleManager, ClassificationVisualizer, ClusteringVisualizer,
    FeatureSelectionVisualizer, ReportGenerator, BLUE_THEME, BLUE_PALETTE,
    quick_model_comparison, quick_clustering_analysis
)
from data_utils import load_data
from evaluation_metrics import ClassificationEvaluator, FeatureSelectionEvaluator


class TestStyleManager(unittest.TestCase):
    """Test the StyleManager class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.style_manager = StyleManager()
    
    def test_initialization(self):
        """Test style manager initialization."""
        self.assertEqual(self.style_manager.style_name, 'blue_professional')
        
        # Check that matplotlib parameters are set
        self.assertEqual(plt.rcParams['figure.facecolor'], BLUE_THEME['background'])
        self.assertEqual(plt.rcParams['axes.facecolor'], BLUE_THEME['background'])
    
    def test_get_colors(self):
        """Test color palette generation."""
        # Test getting fewer colors than available
        colors_3 = self.style_manager.get_colors(3)
        self.assertEqual(len(colors_3), 3)
        self.assertEqual(colors_3, BLUE_PALETTE[:3])
        
        # Test getting more colors than available
        colors_10 = self.style_manager.get_colors(10)
        self.assertEqual(len(colors_10), 10)
        
        # First colors should match the palette
        for i in range(min(10, len(BLUE_PALETTE))):
            self.assertEqual(colors_10[i], BLUE_PALETTE[i])
    
    def test_apply_professional_formatting(self):
        """Test professional formatting application."""
        fig, ax = plt.subplots()
        title = "Test Plot"
        
        self.style_manager.apply_professional_formatting(ax, title)
        
        # Check that spines are modified
        self.assertFalse(ax.spines['top'].get_visible())
        self.assertFalse(ax.spines['right'].get_visible())
        self.assertTrue(ax.spines['left'].get_visible())
        self.assertTrue(ax.spines['bottom'].get_visible())
        
        # Check title
        self.assertEqual(ax.get_title(), title)
        
        plt.close(fig)


class TestClassificationVisualizer(unittest.TestCase):
    """Test the ClassificationVisualizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.viz = ClassificationVisualizer()
        self.temp_dir = tempfile.mkdtemp()
        
        # Create mock evaluation results
        self.mock_results = {
            'RandomForest': {
                'mean_metrics': {
                    'accuracy': 0.85,
                    'balanced_accuracy': 0.80,
                    'macro_f1': 0.75,
                    'sensitivity_class_1': 0.82,
                    'sensitivity_class_2': 0.75,
                    'specificity_class_1': 0.90,
                    'specificity_class_2': 0.85
                },
                'ci_metrics': {
                    'balanced_accuracy': (0.75, 0.85)
                }
            },
            'LogReg': {
                'mean_metrics': {
                    'accuracy': 0.82,
                    'balanced_accuracy': 0.78,
                    'macro_f1': 0.72,
                    'sensitivity_class_1': 0.80,
                    'sensitivity_class_2': 0.73,
                    'specificity_class_1': 0.88,
                    'specificity_class_2': 0.83
                },
                'ci_metrics': {
                    'balanced_accuracy': (0.72, 0.84)
                }
            }
        }
        
        # Create sample prediction data
        self.y_true = np.array([1, 1, 2, 2, 1, 2, 1, 2, 1, 2])
        self.y_pred = np.array([1, 2, 2, 2, 1, 1, 1, 2, 1, 2])
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test visualizer initialization."""
        self.assertTrue(self.viz.highlight_imbalance)
        self.assertTrue(self.viz.show_confidence)
        self.assertIsNotNone(self.viz.style_manager)
        self.assertIsNotNone(self.viz.colors)
    
    def test_plot_model_comparison(self):
        """Test model comparison plot creation."""
        save_path = Path(self.temp_dir) / "model_comparison.png"
        
        fig = self.viz.plot_model_comparison(
            self.mock_results,
            primary_metric='balanced_accuracy',
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Check plot elements
        ax = fig.axes[0]
        self.assertEqual(len(ax.patches), 2)  # Two bars
        self.assertIn('balanced accuracy', ax.get_ylabel().lower())
        
        plt.close(fig)
    
    def test_plot_confusion_matrix(self):
        """Test confusion matrix plot creation."""
        save_path = Path(self.temp_dir) / "confusion_matrix.png"
        
        fig = self.viz.plot_confusion_matrix(
            self.y_true, self.y_pred,
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Check plot elements
        ax = fig.axes[0]
        self.assertIn('true label', ax.get_ylabel().lower())
        self.assertIn('predicted label', ax.get_xlabel().lower())
        
        plt.close(fig)
    
    def test_plot_per_class_performance(self):
        """Test per-class performance plot creation."""
        save_path = Path(self.temp_dir) / "per_class.png"
        class_labels = [1, 2]
        
        fig = self.viz.plot_per_class_performance(
            self.mock_results, class_labels,
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Should have 2 subplots (sensitivity and specificity)
        self.assertEqual(len(fig.axes), 2)
        
        plt.close(fig)
    
    def test_plot_model_comparison_no_ci(self):
        """Test model comparison without confidence intervals."""
        viz_no_ci = ClassificationVisualizer(show_confidence=False)
        
        # Remove CI data
        results_no_ci = {}
        for model, data in self.mock_results.items():
            results_no_ci[model] = {'mean_metrics': data['mean_metrics']}
        
        fig = viz_no_ci.plot_model_comparison(results_no_ci)
        
        # Should still create a valid plot
        self.assertIsInstance(fig, plt.Figure)
        
        plt.close(fig)


class TestClusteringVisualizer(unittest.TestCase):
    """Test the ClusteringVisualizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.viz = ClusteringVisualizer()
        self.temp_dir = tempfile.mkdtemp()
        
        # Generate sample clustering data
        self.X, _ = make_blobs(n_samples=100, centers=3, n_features=4, random_state=42)
        self.X = StandardScaler().fit_transform(self.X)
        
        # Create cluster labels
        kmeans = KMeans(n_clusters=3, random_state=42)
        self.labels = kmeans.fit_predict(self.X)
        
        # True labels for comparison
        self.y_true = np.random.randint(0, 3, size=100)
        
        # Mock clustering results
        self.mock_clustering_results = {
            'KMeans': {
                'silhouette': 0.45,
                'calinski_harabasz': 150.0,
                'davies_bouldin': 1.2,
                'ARI': 0.35
            },
            'GMM': {
                'silhouette': 0.42,
                'calinski_harabasz': 140.0,
                'davies_bouldin': 1.3,
                'ARI': 0.32
            }
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_plot_silhouette_analysis(self):
        """Test silhouette analysis plot creation."""
        save_path = Path(self.temp_dir) / "silhouette.png"
        
        fig = self.viz.plot_silhouette_analysis(
            self.X, self.labels,
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Check plot elements
        ax = fig.axes[0]
        self.assertIn('silhouette', ax.get_xlabel().lower())
        self.assertIn('cluster', ax.get_ylabel().lower())
        
        plt.close(fig)
    
    def test_plot_cluster_quality_comparison(self):
        """Test cluster quality comparison plot creation."""
        save_path = Path(self.temp_dir) / "cluster_quality.png"
        
        fig = self.viz.plot_cluster_quality_comparison(
            self.mock_clustering_results,
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Should have 3 subplots (one for each metric)
        self.assertEqual(len(fig.axes), 3)
        
        plt.close(fig)
    
    def test_plot_cluster_visualization_2d_pca(self):
        """Test 2D cluster visualization with PCA."""
        save_path = Path(self.temp_dir) / "clusters_pca.png"
        
        fig = self.viz.plot_cluster_visualization_2d(
            self.X, self.labels, y_true=self.y_true,
            method='PCA', save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Should have 2 subplots (clusters and true classes)
        self.assertEqual(len(fig.axes), 2)
        
        plt.close(fig)
    
    def test_plot_cluster_visualization_2d_no_true_labels(self):
        """Test 2D cluster visualization without true labels."""
        fig = self.viz.plot_cluster_visualization_2d(
            self.X, self.labels, method='PCA'
        )
        
        # Should have 1 subplot (clusters only)
        self.assertEqual(len(fig.axes), 1)
        
        plt.close(fig)


class TestFeatureSelectionVisualizer(unittest.TestCase):
    """Test the FeatureSelectionVisualizer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.viz = FeatureSelectionVisualizer()
        self.temp_dir = tempfile.mkdtemp()
        
        # Mock feature selection results
        self.mock_stability_results = {
            'Filter_MI': {
                'jaccard_stability': 0.75,
                'feature_frequencies': {0: 1.0, 1: 0.8, 2: 0.6, 3: 0.4, 4: 0.2}
            },
            'Embedded_L1': {
                'jaccard_stability': 0.65,
                'feature_frequencies': {0: 0.9, 1: 0.7, 5: 0.8, 6: 0.5, 7: 0.3}
            },
            'Wrapper_RFE': {
                'jaccard_stability': 0.80,
                'feature_frequencies': {0: 0.95, 2: 0.85, 8: 0.75, 9: 0.6, 10: 0.4}
            }
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_plot_selection_stability(self):
        """Test selection stability plot creation."""
        save_path = Path(self.temp_dir) / "stability.png"
        
        fig = self.viz.plot_selection_stability(
            self.mock_stability_results,
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Check plot elements
        ax = fig.axes[0]
        self.assertIn('stability', ax.get_ylabel().lower())
        self.assertEqual(len(ax.patches), 3)  # Three methods
        
        plt.close(fig)
    
    def test_plot_feature_frequency(self):
        """Test feature frequency plot creation."""
        save_path = Path(self.temp_dir) / "frequency.png"
        
        fig = self.viz.plot_feature_frequency(
            self.mock_stability_results,
            top_n=10,
            save_path=save_path
        )
        
        # Check that figure was created
        self.assertIsInstance(fig, plt.Figure)
        self.assertTrue(save_path.exists())
        
        # Check plot elements
        ax = fig.axes[0]
        self.assertIn('frequency', ax.get_xlabel().lower())
        
        plt.close(fig)


class TestReportGenerator(unittest.TestCase):
    """Test the ReportGenerator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.generator = ReportGenerator(self.temp_dir)
        
        # Mock classification results
        self.mock_results = {
            'Model1': {
                'mean_metrics': {
                    'accuracy': 0.85,
                    'balanced_accuracy': 0.80,
                    'sensitivity_class_1': 0.82,
                    'sensitivity_class_2': 0.75
                }
            },
            'Model2': {
                'mean_metrics': {
                    'accuracy': 0.80,
                    'balanced_accuracy': 0.75,
                    'sensitivity_class_1': 0.78,
                    'sensitivity_class_2': 0.72
                }
            }
        }
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test report generator initialization."""
        self.assertTrue(Path(self.temp_dir).exists())
        self.assertEqual(self.generator.output_dir, Path(self.temp_dir))
    
    def test_create_classification_report(self):
        """Test classification report generation."""
        created_files = self.generator.create_classification_report(
            self.mock_results,
            report_name="test_report"
        )
        
        # Should create at least one file
        self.assertGreater(len(created_files), 0)
        
        # Check that files exist
        for file_path in created_files:
            self.assertTrue(file_path.exists())
            self.assertTrue(file_path.name.endswith('.png'))


class TestIntegrationWithRealData(unittest.TestCase):
    """Test visualization with real assignment data."""
    
    def setUp(self):
        """Set up with real data if available."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_file = "DataMatrix2025.txt"
        self.has_real_data = os.path.exists(self.data_file)
        
        if self.has_real_data:
            try:
                self.X_real, self.y_real = load_data(self.data_file)
                # Use small subset for quick testing
                indices = np.random.RandomState(42).choice(
                    len(self.X_real), size=min(150, len(self.X_real)), replace=False
                )
                self.X_real = self.X_real[indices]
                self.y_real = self.y_real[indices]
            except Exception as e:
                print(f"Warning: Could not load real data: {e}")
                self.has_real_data = False
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_classification_visualization_real_data(self):
        """Test classification visualization with real dataset."""
        if not self.has_real_data:
            self.skipTest("Real data not available")
        
        # Train models on real data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_real, self.y_real, test_size=0.3, random_state=42, stratify=self.y_real
        )
        
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=10, random_state=42),
            'LogReg': LogisticRegression(max_iter=200, random_state=42)
        }
        
        # Evaluate models
        evaluator = ClassificationEvaluator()
        results = {}
        predictions = {}
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            predictions[name] = y_pred
            
            result = evaluator.evaluate_single_fold(y_test, y_pred)
            results[name] = {'mean_metrics': result}
        
        # Create visualizations
        viz = ClassificationVisualizer()
        
        # Model comparison
        save_path = Path(self.temp_dir) / "real_model_comparison.png"
        fig = viz.plot_model_comparison(results, save_path=save_path)
        
        self.assertTrue(save_path.exists())
        self.assertIsInstance(fig, plt.Figure)
        
        # Confusion matrix for best model
        best_model = max(results.keys(), 
                        key=lambda x: results[x]['mean_metrics'].get('balanced_accuracy', 0))
        
        cm_path = Path(self.temp_dir) / "real_confusion_matrix.png"
        fig_cm = viz.plot_confusion_matrix(y_test, predictions[best_model], save_path=cm_path)
        
        self.assertTrue(cm_path.exists())
        self.assertIsInstance(fig_cm, plt.Figure)
        
        plt.close('all')  # Close all figures
        
        print(f"Created real data visualizations: {save_path}, {cm_path}")
    
    def test_clustering_visualization_real_data(self):
        """Test clustering visualization with real dataset."""
        if not self.has_real_data:
            self.skipTest("Real data not available")
        
        # Scale data for clustering
        X_scaled = StandardScaler().fit_transform(self.X_real)
        
        # Perform clustering
        kmeans = KMeans(n_clusters=6, random_state=42, n_init=3)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Create visualizations
        viz = ClusteringVisualizer()
        
        # 2D visualization
        save_path = Path(self.temp_dir) / "real_clustering.png"
        fig = viz.plot_cluster_visualization_2d(
            X_scaled, cluster_labels, y_true=self.y_real,
            save_path=save_path
        )
        
        self.assertTrue(save_path.exists())
        self.assertIsInstance(fig, plt.Figure)
        
        # Silhouette analysis
        sil_path = Path(self.temp_dir) / "real_silhouette.png"
        fig_sil = viz.plot_silhouette_analysis(X_scaled, cluster_labels, save_path=sil_path)
        
        self.assertTrue(sil_path.exists())
        self.assertIsInstance(fig_sil, plt.Figure)
        
        plt.close('all')  # Close all figures
        
        print(f"Created real clustering visualizations: {save_path}, {sil_path}")


class TestConvenienceFunctions(unittest.TestCase):
    """Test convenience functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Mock results
        self.mock_results = {
            'Model1': {
                'mean_metrics': {'balanced_accuracy': 0.8}
            },
            'Model2': {
                'mean_metrics': {'balanced_accuracy': 0.75}
            }
        }
        
        # Sample data
        self.X, _ = make_blobs(n_samples=50, centers=3, random_state=42)
        self.labels = np.array([0, 0, 1, 1, 2, 2] * 8 + [0, 1])
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
        plt.close('all')
    
    def test_quick_model_comparison(self):
        """Test quick model comparison function."""
        save_path = Path(self.temp_dir) / "quick_comparison.png"
        
        # Should not raise an exception
        quick_model_comparison(self.mock_results, save_path)
        
        self.assertTrue(save_path.exists())
    
    def test_quick_clustering_analysis(self):
        """Test quick clustering analysis function."""
        save_path = Path(self.temp_dir) / "quick_clustering.png"
        
        # Should not raise an exception
        quick_clustering_analysis(self.X, self.labels, save_path)
        
        self.assertTrue(save_path.exists())


def run_comprehensive_test():
    """Run all tests and provide a comprehensive report."""
    print("="*70)
    print("COMPREHENSIVE VISUALIZATION TEST SUITE")
    print("="*70)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add all test cases
    loader = unittest.TestLoader()
    test_suite.addTest(loader.loadTestsFromTestCase(TestStyleManager))
    test_suite.addTest(loader.loadTestsFromTestCase(TestClassificationVisualizer))
    test_suite.addTest(loader.loadTestsFromTestCase(TestClusteringVisualizer))
    test_suite.addTest(loader.loadTestsFromTestCase(TestFeatureSelectionVisualizer))
    test_suite.addTest(loader.loadTestsFromTestCase(TestReportGenerator))
    test_suite.addTest(loader.loadTestsFromTestCase(TestIntegrationWithRealData))
    test_suite.addTest(loader.loadTestsFromTestCase(TestConvenienceFunctions))
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFAILURES:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback[:200]}...")
    
    if result.errors:
        print("\nERRORS:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback[:200]}...")
    
    success = len(result.failures) == 0 and len(result.errors) == 0
    print(f"\nOVERALL: {'PASS' if success else 'FAIL'}")
    
    return success


if __name__ == "__main__":
    # Run comprehensive test when executed directly
    run_comprehensive_test()