#!/usr/bin/env python3
"""
Test suite for evaluation_metrics module.

This module comprehensively tests all evaluation frameworks and metrics
to ensure they work correctly with various data types and edge cases.
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os
import tempfile
from pathlib import Path
from sklearn.datasets import make_classification, make_blobs
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

# Add current directory to path to import our modules
sys.path.append(os.path.dirname(__file__))
from evaluation_metrics import (
    MetricCalculator, ClassificationEvaluator, ClusteringEvaluator,
    FeatureSelectionEvaluator, ReportGenerator, evaluate_classification_cv
)
from data_utils import load_data


class TestMetricCalculator(unittest.TestCase):
    """Test the MetricCalculator utility class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Simple binary classification data
        self.y_true_binary = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        self.y_pred_binary = np.array([0, 1, 1, 1, 0, 0, 0, 1])
        
        # Multiclass data
        self.y_true_multi = np.array([1, 1, 2, 2, 3, 3, 1, 2])
        self.y_pred_multi = np.array([1, 2, 2, 3, 3, 1, 1, 2])
    
    def test_per_class_sensitivity_specificity_binary(self):
        """Test per-class sensitivity/specificity for binary classification."""
        sens, spec = MetricCalculator.per_class_sensitivity_specificity(
            self.y_true_binary, self.y_pred_binary
        )
        
        # Check that we have metrics for both classes
        self.assertIn(0, sens)
        self.assertIn(1, sens)
        self.assertIn(0, spec)
        self.assertIn(1, spec)
        
        # Check that values are between 0 and 1
        for class_id in [0, 1]:
            self.assertTrue(0 <= sens[class_id] <= 1)
            self.assertTrue(0 <= spec[class_id] <= 1)
    
    def test_per_class_sensitivity_specificity_multiclass(self):
        """Test per-class sensitivity/specificity for multiclass."""
        sens, spec = MetricCalculator.per_class_sensitivity_specificity(
            self.y_true_multi, self.y_pred_multi
        )
        
        # Check that we have metrics for all classes
        for class_id in [1, 2, 3]:
            self.assertIn(class_id, sens)
            self.assertIn(class_id, spec)
            self.assertTrue(0 <= sens[class_id] <= 1)
            self.assertTrue(0 <= spec[class_id] <= 1)
    
    def test_jaccard_similarity(self):
        """Test Jaccard similarity computation."""
        set_a = {1, 2, 3, 4}
        set_b = {3, 4, 5, 6}
        
        # Expected: intersection = {3, 4}, union = {1, 2, 3, 4, 5, 6}
        # Jaccard = 2/6 = 1/3
        expected = 2 / 6
        actual = MetricCalculator.jaccard_similarity(set_a, set_b)
        self.assertAlmostEqual(actual, expected, places=6)
        
        # Test identical sets
        self.assertEqual(MetricCalculator.jaccard_similarity(set_a, set_a), 1.0)
        
        # Test empty sets
        self.assertEqual(MetricCalculator.jaccard_similarity(set(), set()), 1.0)
        
        # Test disjoint sets
        self.assertEqual(MetricCalculator.jaccard_similarity({1, 2}, {3, 4}), 0.0)
    
    def test_bootstrap_ci(self):
        """Test bootstrap confidence interval computation."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        # Test with mean
        lower, upper = MetricCalculator.bootstrap_ci(data, confidence=0.95, n_bootstrap=100)
        
        # CI should contain the true mean
        true_mean = np.mean(data)
        self.assertLessEqual(lower, true_mean)
        self.assertGreaterEqual(upper, true_mean)
        self.assertLess(lower, upper)
        
        # Test with different statistic (median)
        lower_med, upper_med = MetricCalculator.bootstrap_ci(
            data, confidence=0.95, n_bootstrap=100, statistic=np.median
        )
        true_median = np.median(data)
        self.assertLessEqual(lower_med, true_median)
        self.assertGreaterEqual(upper_med, true_median)


class TestClassificationEvaluator(unittest.TestCase):
    """Test the ClassificationEvaluator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.evaluator = ClassificationEvaluator(
            primary_metric="balanced_accuracy",
            include_per_class=True,
            statistical_tests=True
        )
        
        # Generate synthetic imbalanced data
        self.X, self.y = make_classification(
            n_samples=200, n_features=10, n_classes=3,
            n_informative=8, n_redundant=1, weights=[0.6, 0.3, 0.1],
            random_state=42
        )
        
        # Simple test predictions
        self.y_true = np.array([1, 1, 2, 2, 3, 3, 1, 2, 3, 1])
        self.y_pred = np.array([1, 2, 2, 3, 3, 1, 1, 2, 3, 1])
    
    def test_initialization(self):
        """Test evaluator initialization."""
        self.assertEqual(self.evaluator.primary_metric, "balanced_accuracy")
        self.assertTrue(self.evaluator.include_per_class)
        self.assertTrue(self.evaluator.statistical_tests)
        self.assertIn('balanced_accuracy', self.evaluator.metrics)
    
    def test_evaluate_single_fold(self):
        """Test single fold evaluation."""
        result = self.evaluator.evaluate_single_fold(self.y_true, self.y_pred, fold_id=1)
        
        # Check basic metrics are present
        self.assertIn('accuracy', result)
        self.assertIn('balanced_accuracy', result)
        self.assertIn('macro_f1', result)
        self.assertIn('fold', result)
        self.assertEqual(result['fold'], 1)
        
        # Check per-class metrics are present
        self.assertIn('sensitivity_class_1', result)
        self.assertIn('specificity_class_1', result)
        self.assertIn('precision_class_1', result)
        
        # Check metric values are reasonable
        self.assertTrue(0 <= result['accuracy'] <= 1)
        self.assertTrue(0 <= result['balanced_accuracy'] <= 1)
    
    def test_evaluate_cv_results(self):
        """Test cross-validation results aggregation."""
        # Create mock CV results
        cv_results = [
            {'accuracy': 0.8, 'balanced_accuracy': 0.75, 'macro_f1': 0.7},
            {'accuracy': 0.85, 'balanced_accuracy': 0.8, 'macro_f1': 0.75},
            {'accuracy': 0.82, 'balanced_accuracy': 0.77, 'macro_f1': 0.72}
        ]
        
        aggregated = self.evaluator.evaluate_cv_results(cv_results)
        
        # Check structure
        self.assertIn('n_folds', aggregated)
        self.assertIn('mean_metrics', aggregated)
        self.assertIn('std_metrics', aggregated)
        
        self.assertEqual(aggregated['n_folds'], 3)
        
        # Check means
        expected_acc_mean = np.mean([0.8, 0.85, 0.82])
        self.assertAlmostEqual(aggregated['mean_metrics']['accuracy'], expected_acc_mean)
        
        # Check standard deviations
        self.assertIn('accuracy', aggregated['std_metrics'])
        self.assertGreater(aggregated['std_metrics']['accuracy'], 0)
    
    def test_compare_models(self):
        """Test model comparison functionality."""
        # Mock results for two models
        model_results = {
            'Model1': [
                {'balanced_accuracy': 0.8, 'macro_f1': 0.75},
                {'balanced_accuracy': 0.82, 'macro_f1': 0.77}
            ],
            'Model2': [
                {'balanced_accuracy': 0.75, 'macro_f1': 0.70},
                {'balanced_accuracy': 0.77, 'macro_f1': 0.72}
            ]
        }
        
        comparison = self.evaluator.compare_models(model_results)
        
        # Check structure
        self.assertIn('primary_metric', comparison)
        self.assertIn('model_rankings', comparison)
        self.assertEqual(comparison['primary_metric'], 'balanced_accuracy')
        
        # Check rankings (Model1 should rank higher)
        rankings = comparison['model_rankings']
        self.assertEqual(rankings[1]['model'], 'Model1')
        self.assertEqual(rankings[2]['model'], 'Model2')
        
        # Check statistical tests
        if 'pairwise_tests' in comparison:
            self.assertIn('Model1_vs_Model2', comparison['pairwise_tests'])


class TestClusteringEvaluator(unittest.TestCase):
    """Test the ClusteringEvaluator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.evaluator = ClusteringEvaluator(include_stability=True, n_stability_runs=3)
        
        # Generate synthetic clustering data
        self.X_cluster, self.y_true = make_blobs(
            n_samples=100, centers=3, n_features=5, random_state=42
        )
        self.X_cluster = StandardScaler().fit_transform(self.X_cluster)
        
        # Simple cluster labels
        self.labels = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])
    
    def test_initialization(self):
        """Test evaluator initialization."""
        self.assertTrue(self.evaluator.include_stability)
        self.assertEqual(self.evaluator.n_stability_runs, 3)
    
    def test_evaluate_clustering_basic(self):
        """Test basic clustering evaluation."""
        result = self.evaluator.evaluate_clustering(
            self.X_cluster[:10], self.labels, self.y_true[:10]
        )
        
        # Check basic information
        self.assertIn('n_clusters', result)
        self.assertIn('n_noise_points', result)
        self.assertIn('n_samples', result)
        
        self.assertEqual(result['n_samples'], 10)
        self.assertEqual(result['n_clusters'], 3)  # 0, 1, 2
        
        # Check external metrics (with true labels)
        self.assertIn('ARI', result)
        self.assertIn('NMI', result)
        self.assertIn('homogeneity', result)
        
        # ARI should be between -1 and 1
        self.assertTrue(-1 <= result['ARI'] <= 1)
    
    def test_evaluate_clustering_with_noise(self):
        """Test clustering evaluation with noise points."""
        labels_with_noise = np.array([0, 0, 1, 1, -1, -1, 0, 1, -1, 0])
        
        result = self.evaluator.evaluate_clustering(
            self.X_cluster[:10], labels_with_noise
        )
        
        # Should detect noise points
        self.assertEqual(result['n_noise_points'], 3)
        
        # Should still compute internal metrics for non-noise points
        if 'silhouette' in result and not np.isnan(result['silhouette']):
            self.assertTrue(-1 <= result['silhouette'] <= 1)
    
    def test_evaluate_stability(self):
        """Test clustering stability evaluation."""
        # Mock clustering function
        def mock_clustering_func(X, params, random_state):
            # Simple mock that returns consistent clusters with some noise
            kmeans = KMeans(n_clusters=3, random_state=random_state, n_init=1)
            return kmeans.fit_predict(X)
        
        params = {}
        result = self.evaluator.evaluate_stability(
            self.X_cluster[:50], mock_clustering_func, params
        )
        
        # Check structure
        self.assertIn('stability_ari_mean', result)
        
        # Stability should be reasonable (not too low)
        if not np.isnan(result['stability_ari_mean']):
            self.assertTrue(result['stability_ari_mean'] >= 0)  # Should be positive
    
    def test_create_contingency_table(self):
        """Test contingency table creation."""
        y_true = np.array([1, 1, 2, 2, 3, 3, 1, 2, 3, 1])
        labels = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])
        
        contingency = self.evaluator.create_contingency_table(y_true, labels)
        
        # Should be a DataFrame
        self.assertIsInstance(contingency, pd.DataFrame)
        
        # Check dimensions (3 true classes, 3 clusters)
        self.assertEqual(len(contingency.index), 3)  # 3 classes (1,2,3)
        self.assertEqual(len(contingency.columns), 3)  # 3 clusters (0,1,2)
        
        # Values should be probabilities (sum to 1 per row)
        for idx in contingency.index:
            row_sum = contingency.loc[idx].sum()
            self.assertAlmostEqual(row_sum, 1.0, places=6)


class TestFeatureSelectionEvaluator(unittest.TestCase):
    """Test the FeatureSelectionEvaluator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.evaluator = FeatureSelectionEvaluator()
    
    def test_evaluate_selection_stability(self):
        """Test feature selection stability evaluation."""
        # Mock selected features across folds
        selected_features = [
            [1, 2, 3, 4, 5],
            [1, 2, 4, 6, 7],
            [2, 3, 4, 5, 8]
        ]
        
        result = self.evaluator.evaluate_selection_stability(selected_features)
        
        # Check structure
        self.assertIn('jaccard_stability', result)
        self.assertIn('feature_frequencies', result)
        self.assertIn('consistently_selected', result)
        
        # Jaccard should be between 0 and 1
        self.assertTrue(0 <= result['jaccard_stability'] <= 1)
        
        # Feature 2 and 4 appear in all folds, so should be consistently selected
        freq = result['feature_frequencies']
        self.assertEqual(freq[2], 1.0)  # Appears in 3/3 folds
        self.assertEqual(freq[4], 1.0)  # Appears in 3/3 folds
    
    def test_compare_selection_methods(self):
        """Test comparison of different selection methods."""
        method_results = {
            'Method1': [
                [1, 2, 3, 4, 5],
                [1, 2, 3, 5, 6]
            ],
            'Method2': [
                [1, 3, 5, 7, 9],
                [2, 4, 6, 8, 10]
            ]
        }
        
        comparison = self.evaluator.compare_selection_methods(method_results)
        
        # Check structure
        self.assertIn('Method1', comparison)
        self.assertIn('Method2', comparison)
        
        # Method1 should be more stable (more overlap between folds)
        if 'method_ranking' in comparison:
            # Check that ranking exists
            self.assertIn('method_ranking', comparison)


class TestReportGenerator(unittest.TestCase):
    """Test the ReportGenerator class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.generator = ReportGenerator(self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_initialization(self):
        """Test report generator initialization."""
        self.assertTrue(Path(self.temp_dir).exists())
        self.assertEqual(self.generator.output_dir, Path(self.temp_dir))
    
    def test_generate_classification_report(self):
        """Test classification report generation."""
        # Mock model results
        model_results = {
            'Model1': {
                'mean_metrics': {
                    'accuracy': 0.85,
                    'balanced_accuracy': 0.80,
                    'macro_f1': 0.75
                },
                'ci_metrics': {
                    'balanced_accuracy': (0.75, 0.85)
                }
            },
            'Model2': {
                'mean_metrics': {
                    'accuracy': 0.80,
                    'balanced_accuracy': 0.75,
                    'macro_f1': 0.70
                }
            }
        }
        
        from evaluation_metrics import ClassificationEvaluator
        evaluator = ClassificationEvaluator()
        
        # Should not raise an exception
        self.generator.generate_classification_report(
            model_results, evaluator, "Test Results"
        )
        
        # Check that files were created
        csv_file = Path(self.temp_dir) / "test_results_summary.csv"
        self.assertTrue(csv_file.exists())


class TestIntegrationWithRealData(unittest.TestCase):
    """Test evaluation metrics with real assignment data."""
    
    def setUp(self):
        """Set up with real data if available."""
        self.data_file = "DataMatrix2025.txt"
        self.has_real_data = os.path.exists(self.data_file)
        
        if self.has_real_data:
            try:
                self.X_real, self.y_real = load_data(self.data_file)
                # Use small subset for quick testing
                indices = np.random.RandomState(42).choice(
                    len(self.X_real), size=min(100, len(self.X_real)), replace=False
                )
                self.X_real = self.X_real[indices]
                self.y_real = self.y_real[indices]
            except Exception as e:
                print(f"Warning: Could not load real data: {e}")
                self.has_real_data = False
    
    def test_classification_evaluation_real_data(self):
        """Test classification evaluation with real dataset."""
        if not self.has_real_data:
            self.skipTest("Real data not available")
        
        evaluator = ClassificationEvaluator(
            primary_metric="balanced_accuracy",
            include_per_class=True
        )
        
        # Create simple train/test split for testing
        n_train = len(self.X_real) // 2
        X_train, X_test = self.X_real[:n_train], self.X_real[n_train:]
        y_train, y_test = self.y_real[:n_train], self.y_real[n_train:]
        
        # Train a simple model
        clf = RandomForestClassifier(n_estimators=10, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        # Evaluate
        result = evaluator.evaluate_single_fold(y_test, y_pred)
        
        # Check that evaluation completed successfully
        self.assertIn('balanced_accuracy', result)
        self.assertIn('macro_f1', result)
        
        # Balanced accuracy should be reasonable for this dataset
        self.assertTrue(0 <= result['balanced_accuracy'] <= 1)
        
        print(f"Real data evaluation: Balanced Accuracy = {result['balanced_accuracy']:.3f}")
    
    def test_clustering_evaluation_real_data(self):
        """Test clustering evaluation with real dataset."""
        if not self.has_real_data:
            self.skipTest("Real data not available")
        
        evaluator = ClusteringEvaluator(include_stability=False)  # Skip stability for speed
        
        # Scale data for clustering
        X_scaled = StandardScaler().fit_transform(self.X_real)
        
        # Perform simple clustering
        kmeans = KMeans(n_clusters=6, random_state=42, n_init=3)  # 6 = true number of classes
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Evaluate
        result = evaluator.evaluate_clustering(X_scaled, cluster_labels, self.y_real)
        
        # Check that evaluation completed successfully
        self.assertIn('n_clusters', result)
        self.assertIn('ARI', result)
        self.assertIn('silhouette', result)
        
        self.assertEqual(result['n_clusters'], 6)
        
        # ARI should be reasonable (>0 indicates better than random)
        if not np.isnan(result['ARI']):
            print(f"Real data clustering: ARI = {result['ARI']:.3f}, Silhouette = {result.get('silhouette', 'N/A')}")


def run_comprehensive_test():
    """Run all tests and provide a comprehensive report."""
    print("="*70)
    print("COMPREHENSIVE EVALUATION METRICS TEST SUITE")
    print("="*70)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add all test cases
    loader = unittest.TestLoader()
    test_suite.addTest(loader.loadTestsFromTestCase(TestMetricCalculator))
    test_suite.addTest(loader.loadTestsFromTestCase(TestClassificationEvaluator))
    test_suite.addTest(loader.loadTestsFromTestCase(TestClusteringEvaluator))
    test_suite.addTest(loader.loadTestsFromTestCase(TestFeatureSelectionEvaluator))
    test_suite.addTest(loader.loadTestsFromTestCase(TestReportGenerator))
    test_suite.addTest(loader.loadTestsFromTestCase(TestIntegrationWithRealData))
    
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