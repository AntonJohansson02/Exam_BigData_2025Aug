#!/usr/bin/env python3
"""
Comprehensive tests for the EDA Analysis Module

Tests cover:
- Basic functionality and edge cases
- Data validation and error handling
- Visualization generation
- Statistical computations
- File I/O operations
- Different dataset characteristics
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil
from unittest.mock import patch, MagicMock
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

from eda_analysis import ComprehensiveEDA


class TestComprehensiveEDA:
    """Test suite for ComprehensiveEDA class."""
    
    @pytest.fixture
    def simple_dataset(self):
        """Create a simple balanced dataset for testing."""
        np.random.seed(42)
        n_samples, n_features = 100, 5
        X = np.random.randn(n_samples, n_features)
        y = np.random.choice([0, 1, 2], n_samples)  # 3 classes
        return X, y
    
    @pytest.fixture
    def imbalanced_dataset(self):
        """Create an imbalanced dataset for testing."""
        np.random.seed(42)
        n_samples, n_features = 150, 8
        X = np.random.randn(n_samples, n_features)
        # Create imbalanced classes: 80% class 0, 15% class 1, 5% class 2
        y = np.concatenate([
            np.zeros(120),  # 80%
            np.ones(22),    # ~15%
            np.full(8, 2)   # ~5%
        ]).astype(int)
        return X, y
    
    @pytest.fixture
    def correlated_dataset(self):
        """Create dataset with highly correlated features."""
        np.random.seed(42)
        n_samples = 80
        # Create base features
        X1 = np.random.randn(n_samples, 3)
        # Create highly correlated features
        X2 = X1 + 0.1 * np.random.randn(n_samples, 3)  # Correlated with X1
        X = np.hstack([X1, X2])
        y = np.random.choice([0, 1], n_samples)
        return X, y
    
    @pytest.fixture
    def outlier_dataset(self):
        """Create dataset with outliers."""
        np.random.seed(42)
        n_samples, n_features = 100, 4
        X = np.random.randn(n_samples, n_features)
        # Add some extreme outliers
        X[0, :] = 5.0  # Outlier sample
        X[1, 0] = -4.0  # Outlier in feature 0
        y = np.random.choice([0, 1], n_samples)
        return X, y
    
    @pytest.fixture
    def temp_output_dir(self):
        """Create temporary directory for test outputs."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        # Cleanup after test
        shutil.rmtree(temp_dir)
    
    def test_initialization(self, simple_dataset, temp_output_dir):
        """Test EDA initialization with various parameters."""
        X, y = simple_dataset
        
        # Test basic initialization
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        assert eda.n_samples == 100
        assert eda.n_features == 5
        assert eda.n_classes == 3
        assert len(eda.feature_names) == 5
        assert all(name.startswith("Feature_") for name in eda.feature_names)
        
        # Test with custom feature names
        feature_names = [f"Custom_F{i}" for i in range(5)]
        eda_custom = ComprehensiveEDA(X, y, feature_names=feature_names, output_dir=temp_output_dir)
        assert eda_custom.feature_names == feature_names
        
        # Test with custom class names
        class_names = {0: "ClassA", 1: "ClassB", 2: "ClassC"}
        eda_classes = ComprehensiveEDA(X, y, class_names=class_names, output_dir=temp_output_dir)
        assert eda_classes.class_names == class_names
        
        # Test output directory creation
        assert temp_output_dir.exists()
    
    def test_data_overview_analysis(self, simple_dataset, temp_output_dir):
        """Test data overview analysis."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.analyze_data_overview()
        
        # Check results structure
        assert 'data_overview' in eda.results
        overview = eda.results['data_overview']
        
        # Check key metrics
        assert overview['n_samples'] == 100
        assert overview['n_features'] == 5
        assert overview['n_classes'] == 3
        assert overview['memory_usage_mb'] > 0
        assert 'missing_values' in overview
        assert 'data_types' in overview
        
        # Check missing values analysis
        missing = overview['missing_values']
        assert missing['X_missing'] == 0  # No missing values in test data
        assert missing['missing_percentage'] == 0.0
        
        # Check plot generation
        assert (temp_output_dir / 'data_overview.png').exists()
    
    def test_target_variable_analysis(self, imbalanced_dataset, temp_output_dir):
        """Test target variable analysis with imbalanced data."""
        X, y = imbalanced_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.analyze_target_variable()
        
        # Check results
        assert 'target_analysis' in eda.results
        target = eda.results['target_analysis']
        
        # Check class distribution
        assert len(target['class_counts']) == 3
        assert sum(target['class_counts'].values()) == 150
        
        # Check imbalance detection
        assert target['imbalance_ratio'] > 2.0  # Should detect imbalance
        assert not target['is_balanced']
        
        # Check entropy and gini
        assert 0 <= target['gini_impurity'] <= 1
        assert target['entropy'] > 0
        
        # Check majority/minority classes
        assert target['majority_class'] == 0  # Most frequent
        assert target['minority_class'] == 2  # Least frequent
        
        # Check plot generation
        assert (temp_output_dir / 'target_distribution.png').exists()
        assert (temp_output_dir / 'class_imbalance_analysis.png').exists()
    
    def test_feature_distributions_analysis(self, simple_dataset, temp_output_dir):
        """Test feature distribution analysis."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.analyze_feature_distributions()
        
        # Check results
        assert 'feature_distributions' in eda.results
        feature_stats = eda.results['feature_distributions']
        
        assert len(feature_stats) == 5  # One per feature
        
        # Check statistics for each feature
        for i, stats in enumerate(feature_stats):
            assert stats['feature_name'] == f'Feature_{i+1}'
            assert 'mean' in stats
            assert 'std' in stats
            assert 'skewness' in stats
            assert 'kurtosis' in stats
            assert 'n_outliers' in stats
            assert stats['n_outliers'] >= 0
            assert 'outlier_percentage' in stats
            assert 0 <= stats['outlier_percentage'] <= 100
        
        # Check plot generation
        assert (temp_output_dir / 'feature_distributions.png').exists()
        assert (temp_output_dir / 'feature_statistics_summary.png').exists()
    
    def test_correlation_analysis(self, correlated_dataset, temp_output_dir):
        """Test correlation analysis with correlated features."""
        X, y = correlated_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.analyze_correlation_analysis()
        
        # Check results
        assert 'correlation_analysis' in eda.results
        corr_analysis = eda.results['correlation_analysis']
        
        # Check correlation matrix
        corr_matrix = corr_analysis['correlation_matrix']
        assert corr_matrix.shape == (6, 6)
        assert np.allclose(np.diag(corr_matrix), 1.0)  # Diagonal should be 1
        
        # Should detect high correlations
        assert corr_analysis['n_high_corr_pairs'] > 0
        assert len(corr_analysis['high_corr_pairs']) > 0
        
        # Check correlation statistics
        assert corr_analysis['mean_abs_correlation'] > 0
        assert corr_analysis['max_correlation'] > 0.8  # Should find high correlations
        
        # Check plot generation
        assert (temp_output_dir / 'correlation_matrix.png').exists()
        assert (temp_output_dir / 'high_correlation_pairs.png').exists()
    
    def test_outlier_detection(self, outlier_dataset, temp_output_dir):
        """Test outlier detection with dataset containing outliers."""
        X, y = outlier_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.detect_outliers()
        
        # Check results
        assert 'outlier_analysis' in eda.results
        outlier_analysis = eda.results['outlier_analysis']
        
        # Check outlier counts
        assert len(outlier_analysis['iqr_outliers_per_feature']) == 4
        assert len(outlier_analysis['zscore_outliers_per_feature']) == 4
        
        # Should detect some outliers
        total_iqr_outliers = sum(outlier_analysis['iqr_outliers_per_feature'])
        total_zscore_outliers = sum(outlier_analysis['zscore_outliers_per_feature'])
        
        assert total_iqr_outliers > 0  # Should detect outliers
        assert total_zscore_outliers > 0
        
        # Check isolation forest
        assert outlier_analysis['isolation_forest_outliers'] >= 0
        assert outlier_analysis['total_samples'] == 100
        
        # Check plot generation
        assert (temp_output_dir / 'outlier_analysis.png').exists()
    
    def test_class_separability_analysis(self, simple_dataset, temp_output_dir):
        """Test class separability analysis."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.analyze_class_separability()
        
        # Check results
        assert 'class_separability' in eda.results
        separability = eda.results['class_separability']
        
        # Check score arrays
        assert len(separability['f_scores']) == 5
        assert len(separability['f_pvalues']) == 5
        assert len(separability['mi_scores']) == 5
        assert len(separability['fisher_ratios']) == 5
        
        # Check all scores are non-negative
        assert all(score >= 0 for score in separability['f_scores'])
        assert all(score >= 0 for score in separability['mi_scores'])
        assert all(score >= 0 for score in separability['fisher_ratios'])
        
        # Check discriminative features
        most_disc = separability['most_discriminative_features']
        assert len(most_disc['by_f_score']) == 5  # All features ranked
        assert len(most_disc['by_mutual_info']) == 5
        assert len(most_disc['by_fisher_ratio']) == 5
        
        # Check plot generation
        assert (temp_output_dir / 'class_separability.png').exists()
        assert (temp_output_dir / 'discriminative_features_by_class.png').exists()
    
    def test_dimensionality_reduction(self, simple_dataset, temp_output_dir):
        """Test dimensionality reduction analysis."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        eda.create_dimensionality_reduction_plots()
        
        # Check results
        assert 'dimensionality_reduction' in eda.results
        dim_red = eda.results['dimensionality_reduction']
        
        # Check PCA results
        assert len(dim_red['pca_explained_variance_ratio']) <= 5
        assert len(dim_red['pca_cumsum_variance']) <= 5
        assert all(0 <= var <= 1 for var in dim_red['pca_explained_variance_ratio'])
        
        # Check LDA availability (should be True for multiclass)
        assert dim_red['lda_available'] == True
        
        # Check t-SNE availability (should be True for small dataset)
        assert dim_red['tsne_available'] == True
        
        # Check plot generation
        assert (temp_output_dir / 'pca_analysis.png').exists()
        assert (temp_output_dir / 'lda_analysis.png').exists()
        assert (temp_output_dir / 'tsne_analysis.png').exists()
    
    def test_feature_importance_analysis(self, simple_dataset, temp_output_dir):
        """Test feature importance analysis."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        # Need class separability first
        eda.analyze_class_separability()
        eda.analyze_feature_importance()
        
        # Check results
        assert 'feature_importance' in eda.results
        importance = eda.results['feature_importance']
        
        # Check normalized scores
        assert len(importance['f_scores_norm']) == 5
        assert len(importance['mi_scores_norm']) == 5
        assert len(importance['variance_scores_norm']) == 5
        assert len(importance['range_scores_norm']) == 5
        assert len(importance['composite_score']) == 5
        
        # Check normalization (should be between 0 and 1)
        assert all(0 <= score <= 1 for score in importance['f_scores_norm'])
        assert all(0 <= score <= 1 for score in importance['mi_scores_norm'])
        assert all(0 <= score <= 1 for score in importance['composite_score'])
        
        # Check top features
        assert len(importance['top_features']) >= 5
        
        # Check plot generation
        assert (temp_output_dir / 'feature_importance_analysis.png').exists()
    
    def test_statistical_summaries(self, simple_dataset, temp_output_dir):
        """Test statistical summaries computation."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        # Run prerequisite analyses
        eda.analyze_feature_distributions()
        eda.analyze_correlation_analysis()
        
        eda.compute_statistical_summaries()
        
        # Check results
        assert 'statistical_summary' in eda.results
        summary = eda.results['statistical_summary']
        
        # Check feature stats summary
        feature_summary = summary['feature_stats_summary']
        assert 'mean_feature_mean' in feature_summary
        assert 'mean_feature_std' in feature_summary
        assert 'features_with_outliers' in feature_summary
        assert 'features_approximately_normal' in feature_summary
        
        # Check correlation summary
        corr_summary = summary['correlation_summary']
        assert 'mean_abs_correlation' in corr_summary
        assert 'max_correlation' in corr_summary
        assert 'highly_correlated_features' in corr_summary
    
    def test_report_generation(self, simple_dataset, temp_output_dir):
        """Test comprehensive report generation."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        # Run all analyses needed for report
        eda.analyze_data_overview()
        eda.analyze_target_variable()
        eda.analyze_feature_distributions()
        eda.analyze_correlation_analysis()
        eda.analyze_class_separability()
        eda.create_dimensionality_reduction_plots()
        eda.compute_statistical_summaries()
        
        eda.generate_report()
        
        # Check report file exists and contains expected content
        report_path = temp_output_dir / "eda_comprehensive_report.txt"
        assert report_path.exists()
        
        with open(report_path, 'r', encoding='utf-8') as f:
            report_content = f.read()
        
        # Check key sections exist
        assert "COMPREHENSIVE EXPLORATORY DATA ANALYSIS REPORT" in report_content
        assert "DATA OVERVIEW" in report_content
        assert "TARGET VARIABLE ANALYSIS" in report_content
        assert "FEATURE ANALYSIS SUMMARY" in report_content
        assert "CORRELATION ANALYSIS" in report_content
        assert "CLASS SEPARABILITY" in report_content
        assert "RECOMMENDATIONS" in report_content
    
    def test_full_analysis_pipeline(self, imbalanced_dataset, temp_output_dir):
        """Test complete analysis pipeline."""
        X, y = imbalanced_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        results = eda.run_full_analysis()
        
        # Check all expected results are present
        expected_keys = [
            'data_overview', 'target_analysis', 'feature_distributions',
            'correlation_analysis', 'outlier_analysis', 'class_separability',
            'dimensionality_reduction', 'feature_importance', 'statistical_summary'
        ]
        
        for key in expected_keys:
            assert key in results
        
        # Check that plots were generated
        expected_plots = [
            'data_overview.png', 'target_distribution.png', 
            'class_imbalance_analysis.png', 'feature_distributions.png',
            'feature_statistics_summary.png', 'correlation_matrix.png',
            'outlier_analysis.png', 'class_separability.png',
            'discriminative_features_by_class.png', 'pca_analysis.png',
            'feature_importance_analysis.png'
        ]
        
        for plot_name in expected_plots:
            assert (temp_output_dir / plot_name).exists()
        
        # Check report generation
        assert (temp_output_dir / "eda_comprehensive_report.txt").exists()
    
    def test_edge_cases(self, temp_output_dir):
        """Test edge cases and error handling."""
        # Test with minimal dataset
        X_small = np.random.randn(10, 2)
        y_small = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
        
        eda_small = ComprehensiveEDA(X_small, y_small, output_dir=temp_output_dir)
        # Should not crash with small dataset
        results = eda_small.run_full_analysis()
        assert results is not None
        
        # Test with single class (edge case for LDA)
        X_single = np.random.randn(20, 3)
        y_single = np.zeros(20)
        
        eda_single = ComprehensiveEDA(X_single, y_single, output_dir=temp_output_dir / "single_class")
        results_single = eda_single.run_full_analysis()
        assert results_single is not None
        
        # LDA should not be available for single class
        assert not results_single['dimensionality_reduction']['lda_available']
    
    def test_large_dataset_handling(self, temp_output_dir):
        """Test handling of larger datasets."""
        # Create larger dataset
        np.random.seed(42)
        X_large = np.random.randn(3000, 60)  # Larger than t-SNE threshold
        y_large = np.random.choice([0, 1, 2], 3000)
        
        eda_large = ComprehensiveEDA(X_large, y_large, output_dir=temp_output_dir)
        results = eda_large.run_full_analysis()
        
        # t-SNE should not be available for large datasets
        assert not results['dimensionality_reduction']['tsne_available']
        
        # Correlation matrix should use subset for visualization
        assert results is not None
    
    def test_missing_value_handling(self, temp_output_dir):
        """Test handling of missing values."""
        # Create dataset with NaN values
        X_missing = np.random.randn(50, 4)
        X_missing[0, 0] = np.nan
        X_missing[1, 1] = np.nan
        y_missing = np.random.choice([0, 1], 50)
        
        eda_missing = ComprehensiveEDA(X_missing, y_missing, output_dir=temp_output_dir)
        eda_missing.analyze_data_overview()
        
        # Should detect missing values
        overview = eda_missing.results['data_overview']
        assert overview['missing_values']['X_missing'] == 2
        assert overview['missing_values']['missing_percentage'] > 0
    
    def test_infinite_value_handling(self, temp_output_dir):
        """Test handling of infinite values."""
        # Create dataset with infinite values
        X_inf = np.random.randn(30, 3)
        X_inf[0, 0] = np.inf
        X_inf[1, 1] = -np.inf
        y_inf = np.random.choice([0, 1], 30)
        
        eda_inf = ComprehensiveEDA(X_inf, y_inf, output_dir=temp_output_dir)
        eda_inf.analyze_data_overview()
        
        # Should detect infinite values
        overview = eda_inf.results['data_overview']
        assert overview['missing_values']['X_infinite'] == 2
    
    @patch('matplotlib.pyplot.savefig')
    def test_plot_generation_errors(self, mock_savefig, simple_dataset, temp_output_dir):
        """Test error handling in plot generation."""
        X, y = simple_dataset
        eda = ComprehensiveEDA(X, y, output_dir=temp_output_dir)
        
        # Mock savefig to raise an exception
        mock_savefig.side_effect = Exception("Plotting error")
        
        # Should handle plotting errors gracefully
        try:
            eda.analyze_data_overview()
            # If it doesn't raise an exception, the test passes
        except Exception as e:
            # Should not propagate plotting errors
            assert "Plotting error" not in str(e)


# Integration tests
class TestEDAIntegration:
    """Integration tests for EDA with real-like data scenarios."""
    
    def test_realistic_dataset_scenario(self):
        """Test with realistic dataset scenario."""
        np.random.seed(42)
        
        # Create realistic-like dataset
        n_samples = 500
        n_features = 20
        
        # Create features with different characteristics
        X = np.random.randn(n_samples, n_features)
        
        # Add some structure
        X[:, 0] = X[:, 1] + 0.1 * np.random.randn(n_samples)  # Correlated features
        X[:, 2] = 2 * X[:, 2]  # Different scale
        X[::50, 3] = 5.0  # Some outliers
        
        # Create moderately imbalanced target
        y = np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2])
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            feature_names = [f"Feature_{i}" for i in range(n_features)]
            
            eda = ComprehensiveEDA(X, y, feature_names=feature_names, output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Check realistic expectations
            assert results['target_analysis']['is_balanced'] == False  # Moderately imbalanced
            assert results['correlation_analysis']['n_high_corr_pairs'] > 0  # Should find correlations
            assert results['outlier_analysis']['iqr_outliers_per_feature'][3] > 0  # Should find outliers
    
    def test_performance_with_large_feature_set(self):
        """Test performance with large feature set."""
        np.random.seed(42)
        
        # Large feature set
        X = np.random.randn(200, 100)
        y = np.random.choice([0, 1], 200)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, output_dir=temp_path)
            
            # Should complete without crashing
            results = eda.run_full_analysis()
            assert results is not None
            
            # Should handle large correlation matrix
            assert results['correlation_analysis']['correlation_matrix'].shape == (100, 100)


# Utility functions for running tests
def run_basic_tests():
    """Run basic functionality tests."""
    print("Running basic EDA tests...")
    
    # Create simple test dataset
    np.random.seed(42)
    X = np.random.randn(50, 4)
    y = np.random.choice([0, 1, 2], 50)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        eda = ComprehensiveEDA(X, y, output_dir=temp_path)
        results = eda.run_full_analysis()
        
        print("✅ Basic EDA test passed")
        print(f"Generated {len(list(temp_path.glob('*.png')))} plots")
        print(f"Generated {len(list(temp_path.glob('*.txt')))} reports")
        
        return results


def run_encoding_test():
    """Test the encoding fix specifically."""
    print("Testing Unicode encoding fix...")
    
    np.random.seed(42)
    X = np.random.randn(30, 3)
    y = np.random.choice([0, 1], 30)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        eda = ComprehensiveEDA(X, y, output_dir=temp_path)
        
        # Run analysis that generates report with Unicode characters
        eda.analyze_data_overview()
        eda.analyze_target_variable()
        eda.analyze_feature_distributions()
        eda.analyze_correlation_analysis()
        eda.compute_statistical_summaries()
        
        # This should not crash with encoding error
        eda.generate_report()
        
        # Check report exists and can be read
        report_path = temp_path / "eda_comprehensive_report.txt"
        assert report_path.exists()
        
        with open(report_path, 'r', encoding='utf-8') as f:
            content = f.read()
            assert len(content) > 0
            assert "⚠" in content  # Unicode warning character should be present
        
        print("✅ Unicode encoding test passed")


if __name__ == "__main__":
    # Run basic tests when script is executed directly
    print("Running EDA module tests...")
    
    try:
        run_basic_tests()
        run_encoding_test()
        print("\n🎉 All tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise