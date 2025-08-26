#!/usr/bin/env python3
"""
Test suite for models module.

This module comprehensively tests all machine learning models and feature
selectors to ensure they can be created, configured, and run successfully.
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os
from sklearn.datasets import make_classification, make_blobs
from sklearn.preprocessing import StandardScaler

# Add current directory to path to import our modules
sys.path.append(os.path.dirname(__file__))
from models import (
    ModelRegistry, FeatureSelectorRegistry, TopKFromModel,
    get_classifiers, get_selectors, create_clustering_model,
    validate_classifier, validate_clustering_model
)
from data_utils import load_data


class TestModelRegistry(unittest.TestCase):
    """Test the ModelRegistry class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.registry = ModelRegistry(random_state=42)
        
        # Create sample data for testing
        self.X_class, self.y_class = make_classification(
            n_samples=100, n_features=10, n_classes=3, 
            n_informative=8, n_redundant=2, random_state=42
        )
        
        self.X_cluster, _ = make_blobs(
            n_samples=100, centers=4, n_features=5, random_state=42
        )
        self.X_cluster = StandardScaler().fit_transform(self.X_cluster)
    
    def test_initialization(self):
        """Test registry initialization."""
        self.assertIsInstance(self.registry, ModelRegistry)
        self.assertEqual(self.registry.random_state, 42)
        
        # Check that models were created
        classifiers = self.registry.get_classifiers()
        clustering_models = self.registry.get_clustering_models()
        
        self.assertGreaterEqual(len(classifiers), 8)  # Should have 8+ classifiers
        self.assertGreaterEqual(len(clustering_models), 8)  # Should have 8+ clustering models
    
    def test_get_classifiers(self):
        """Test getting classification models."""
        classifiers = self.registry.get_classifiers()
        
        # Check expected models are present
        expected_models = [
            "LogReg (multinomial)", "Linear SVM", "RBF SVM", "KNN (k=5)",
            "RandomForest", "GaussianNB", "LDA", "MLP (128)"
        ]
        
        for model_name in expected_models:
            self.assertIn(model_name, classifiers)
            # Verify it's a pipeline or estimator
            self.assertTrue(hasattr(classifiers[model_name], 'fit'))
            self.assertTrue(hasattr(classifiers[model_name], 'predict'))
    
    def test_get_classifiers_subset(self):
        """Test getting subset of classifiers."""
        subset = ["LogReg (multinomial)", "RandomForest"]
        classifiers = self.registry.get_classifiers(subset)
        
        self.assertEqual(len(classifiers), 2)
        self.assertIn("LogReg (multinomial)", classifiers)
        self.assertIn("RandomForest", classifiers)
    
    def test_get_clustering_models(self):
        """Test getting clustering models."""
        clustering_models = self.registry.get_clustering_models()
        
        # Check expected models are present
        expected_models = [
            "KMeans", "MiniBatchKMeans", "GMM", "Agglomerative", 
            "Spectral", "Birch", "DBSCAN", "OPTICS"
        ]
        
        for model_name in expected_models:
            self.assertIn(model_name, clustering_models)
            config = clustering_models[model_name]
            
            # Verify config structure
            self.assertIn("model_class", config)
            self.assertIn("param_type", config)
            self.assertIn("default_params", config)
            self.assertIn("param_grid", config)
    
    def test_create_clustering_model(self):
        """Test creating clustering model instances."""
        # Test k-based model
        kmeans = self.registry.create_clustering_model("KMeans", {"k": 3})
        self.assertEqual(kmeans.n_clusters, 3)
        self.assertTrue(hasattr(kmeans, 'fit'))
        
        # Test GMM (uses n_components)
        gmm = self.registry.create_clustering_model("GMM", {"k": 4})
        self.assertEqual(gmm.n_components, 4)
        
        # Test density-based model
        dbscan = self.registry.create_clustering_model("DBSCAN", {"eps": 0.5, "min_samples": 5})
        self.assertEqual(dbscan.eps, 0.5)
        self.assertEqual(dbscan.min_samples, 5)
        
        # Test invalid model name
        with self.assertRaises(ValueError):
            self.registry.create_clustering_model("InvalidModel", {})
    
    def test_q1b_classifiers(self):
        """Test getting Q1(b) specific classifiers."""
        q1b_classifiers = self.registry.get_q1b_classifiers()
        
        expected = ["LogReg (multinomial)", "RBF SVM", "RandomForest"]
        self.assertEqual(len(q1b_classifiers), 3)
        for model_name in expected:
            self.assertIn(model_name, q1b_classifiers)
    
    def test_clustering_model_types(self):
        """Test getting different types of clustering models."""
        k_based = self.registry.get_k_based_clustering_models()
        density_based = self.registry.get_density_based_clustering_models()
        
        # Should have models in both categories
        self.assertGreater(len(k_based), 0)
        self.assertGreater(len(density_based), 0)
        
        # No overlap between categories
        self.assertEqual(len(set(k_based) & set(density_based)), 0)


class TestFeatureSelectorRegistry(unittest.TestCase):
    """Test the FeatureSelectorRegistry class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.registry = FeatureSelectorRegistry(random_state=42)
        self.X, self.y = make_classification(
            n_samples=100, n_features=20, n_classes=3, 
            n_informative=15, random_state=42
        )
    
    def test_get_selectors(self):
        """Test getting feature selectors."""
        k = 10
        selectors = self.registry.get_selectors(k)
        
        expected_types = ["Filter_MI", "Embedded_L1", "Wrapper_RFE"]
        self.assertEqual(len(selectors), 3)
        
        for selector_name, selector in selectors.items():
            # Check name format
            self.assertTrue(any(sel_type in selector_name for sel_type in expected_types))
            self.assertTrue(f"@{k}" in selector_name)
            
            # Check functionality
            self.assertTrue(hasattr(selector, 'fit'))
            self.assertTrue(hasattr(selector, 'transform'))


class TestTopKFromModel(unittest.TestCase):
    """Test the custom TopKFromModel feature selector."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.X, self.y = make_classification(
            n_samples=100, n_features=20, n_classes=2, 
            n_informative=10, random_state=42
        )
    
    def test_basic_functionality(self):
        """Test basic TopKFromModel functionality."""
        k = 5
        selector = TopKFromModel(k=k)
        
        # Fit and transform
        X_transformed = selector.fit_transform(self.X, self.y)
        
        # Check output shape
        self.assertEqual(X_transformed.shape[0], self.X.shape[0])
        self.assertEqual(X_transformed.shape[1], k)
        
        # Check attributes exist
        self.assertTrue(hasattr(selector, 'scores_'))
        self.assertTrue(hasattr(selector, 'ranking_'))
        self.assertTrue(hasattr(selector, 'support_'))
        
        # Check support
        support = selector.get_support()
        self.assertEqual(np.sum(support), k)
        
        indices = selector.get_support(indices=True)
        self.assertEqual(len(indices), k)
    
    def test_multiclass(self):
        """Test with multiclass data."""
        X, y = make_classification(
            n_samples=100, n_features=15, n_classes=3, 
            n_informative=10, n_redundant=2, random_state=42
        )
        
        selector = TopKFromModel(k=8)
        X_transformed = selector.fit_transform(X, y)
        
        self.assertEqual(X_transformed.shape[1], 8)
    
    def test_custom_estimator(self):
        """Test with custom base estimator."""
        from sklearn.linear_model import LogisticRegression
        
        custom_estimator = LogisticRegression(penalty="l2", random_state=42)
        selector = TopKFromModel(base_estimator=custom_estimator, k=6)
        
        X_transformed = selector.fit_transform(self.X, self.y)
        self.assertEqual(X_transformed.shape[1], 6)


class TestModelValidation(unittest.TestCase):
    """Test model validation functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.registry = ModelRegistry(random_state=42)
        
        # Small sample data for quick testing
        self.X_class, self.y_class = make_classification(
            n_samples=50, n_features=8, n_classes=3, 
            n_informative=6, n_redundant=1, random_state=42
        )
        
        self.X_cluster, _ = make_blobs(
            n_samples=50, centers=3, n_features=5, random_state=42
        )
        self.X_cluster = StandardScaler().fit_transform(self.X_cluster)
    
    def test_validate_classifier(self):
        """Test classifier validation."""
        classifiers = self.registry.get_classifiers()
        
        for name, classifier in classifiers.items():
            with self.subTest(classifier=name):
                result = validate_classifier(classifier, self.X_class, self.y_class)
                
                if result["success"]:
                    self.assertEqual(result["predictions_shape"], (len(self.y_class),))
                    self.assertGreaterEqual(result["unique_predictions"], 1)
                    self.assertIsNone(result["error"])
                else:
                    # If validation failed, check error is recorded
                    self.assertIsNotNone(result["error"])
    
    def test_validate_clustering_model(self):
        """Test clustering model validation."""
        clustering_configs = self.registry.get_clustering_models()
        
        for name, config in clustering_configs.items():
            with self.subTest(clustering_model=name):
                # Test with reasonable parameters
                if config["param_type"] == "k_based":
                    params = {"k": 3}
                else:  # density_based
                    if name == "DBSCAN":
                        params = {"eps": 0.5, "min_samples": 5}
                    else:  # OPTICS
                        params = {"min_samples": 5}
                
                model = self.registry.create_clustering_model(name, params)
                result = validate_clustering_model(model, self.X_cluster)
                
                if result["success"]:
                    self.assertEqual(result["labels_shape"], (len(self.X_cluster),))
                    self.assertGreaterEqual(result["n_clusters"], 1)
                    self.assertIsNone(result["error"])
                else:
                    self.assertIsNotNone(result["error"])


class TestModelIntegration(unittest.TestCase):
    """Test models with real data from the assignment."""
    
    def setUp(self):
        """Set up with real data if available."""
        self.data_file = "DataMatrix2025.txt"
        self.has_real_data = os.path.exists(self.data_file)
        
        if self.has_real_data:
            try:
                self.X_real, self.y_real = load_data(self.data_file)
                # Use small subset for quick testing
                indices = np.random.RandomState(42).choice(
                    len(self.X_real), size=min(200, len(self.X_real)), replace=False
                )
                self.X_real = self.X_real[indices]
                self.y_real = self.y_real[indices]
            except Exception as e:
                print(f"Warning: Could not load real data: {e}")
                self.has_real_data = False
    
    def test_classifiers_with_real_data(self):
        """Test classifiers with real dataset."""
        if not self.has_real_data:
            self.skipTest("Real data not available")
        
        registry = ModelRegistry(random_state=42)
        classifiers = registry.get_classifiers()
        
        successful_models = 0
        failed_models = []
        
        for name, classifier in classifiers.items():
            result = validate_classifier(classifier, self.X_real, self.y_real)
            
            if result["success"]:
                successful_models += 1
                # Check predictions make sense
                self.assertLessEqual(result["unique_predictions"], len(np.unique(self.y_real)))
            else:
                failed_models.append((name, result["error"]))
        
        # At least 6 models should work (requirement from assignment)
        self.assertGreaterEqual(successful_models, 6, 
                               f"Failed models: {failed_models}")
        
        print(f"Successfully validated {successful_models}/{len(classifiers)} classifiers on real data")
    
    def test_clustering_with_real_data(self):
        """Test clustering models with real dataset."""
        if not self.has_real_data:
            self.skipTest("Real data not available")
        
        registry = ModelRegistry(random_state=42)
        clustering_configs = registry.get_clustering_models()
        
        # Scale data for clustering
        X_scaled = StandardScaler().fit_transform(self.X_real)
        
        successful_models = 0
        failed_models = []
        
        for name, config in clustering_configs.items():
            try:
                if config["param_type"] == "k_based":
                    params = {"k": 6}  # True number of classes
                else:
                    if name == "DBSCAN":
                        params = {"eps": 1.0, "min_samples": 10}
                    else:  # OPTICS
                        params = {"min_samples": 10}
                
                model = registry.create_clustering_model(name, params)
                result = validate_clustering_model(model, X_scaled)
                
                if result["success"]:
                    successful_models += 1
                else:
                    failed_models.append((name, result["error"]))
                    
            except Exception as e:
                failed_models.append((name, str(e)))
        
        # At least 6 clustering models should work
        self.assertGreaterEqual(successful_models, 6,
                               f"Failed models: {failed_models}")
        
        print(f"Successfully validated {successful_models}/{len(clustering_configs)} clustering models on real data")


class TestBackwardCompatibility(unittest.TestCase):
    """Test backward compatibility functions."""
    
    def test_get_classifiers_function(self):
        """Test the get_classifiers convenience function."""
        classifiers = get_classifiers()
        self.assertGreaterEqual(len(classifiers), 8)
        
        # Test with different random state
        classifiers_diff = get_classifiers(random_state=123)
        self.assertGreaterEqual(len(classifiers_diff), 8)
    
    def test_get_selectors_function(self):
        """Test the get_selectors convenience function."""
        selectors = get_selectors(k=15)
        self.assertEqual(len(selectors), 3)
        
        for name, selector in selectors.items():
            self.assertTrue("@15" in name)
    
    def test_create_clustering_model_function(self):
        """Test the create_clustering_model convenience function."""
        model = create_clustering_model("KMeans", {"k": 4})
        self.assertEqual(model.n_clusters, 4)


def run_comprehensive_test():
    """Run all tests and provide a comprehensive report."""
    print("="*70)
    print("COMPREHENSIVE MODELS TEST SUITE")
    print("="*70)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add all test cases
    loader = unittest.TestLoader()
    test_suite.addTest(loader.loadTestsFromTestCase(TestModelRegistry))
    test_suite.addTest(loader.loadTestsFromTestCase(TestFeatureSelectorRegistry))
    test_suite.addTest(loader.loadTestsFromTestCase(TestTopKFromModel))
    test_suite.addTest(loader.loadTestsFromTestCase(TestModelValidation))
    test_suite.addTest(loader.loadTestsFromTestCase(TestModelIntegration))
    test_suite.addTest(loader.loadTestsFromTestCase(TestBackwardCompatibility))
    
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