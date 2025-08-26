#!/usr/bin/env python3
"""
Simple tests for EDA Analysis Module without external dependencies.
"""

import numpy as np
import tempfile
from pathlib import Path
import traceback

from eda_analysis import ComprehensiveEDA


def test_basic_functionality():
    """Test basic EDA functionality."""
    print("Testing basic EDA functionality...")
    
    try:
        # Create test data
        np.random.seed(42)
        X = np.random.randn(50, 4)
        y = np.random.choice([0, 1, 2], 50)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Basic checks
            assert results is not None, "Results should not be None"
            assert 'data_overview' in results, "Missing data_overview"
            assert 'target_analysis' in results, "Missing target_analysis"
            assert 'feature_distributions' in results, "Missing feature_distributions"
            
            # Check file generation
            plots = list(temp_path.glob('*.png'))
            reports = list(temp_path.glob('*.txt'))
            
            assert len(plots) > 10, f"Expected >10 plots, got {len(plots)}"
            assert len(reports) >= 1, f"Expected >=1 reports, got {len(reports)}"
            
            print(f"[PASS] Basic functionality test passed!")
            print(f"   Generated {len(plots)} plots")
            print(f"   Generated {len(reports)} reports")
            
    except Exception as e:
        print(f"[FAIL] Basic functionality test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_imbalanced_data():
    """Test with imbalanced dataset."""
    print("\nTesting with imbalanced dataset...")
    
    try:
        # Create imbalanced data
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.concatenate([np.zeros(80), np.ones(15), np.full(5, 2)]).astype(int)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Check imbalance detection
            target_analysis = results['target_analysis']
            assert not target_analysis['is_balanced'], "Should detect imbalance"
            assert target_analysis['imbalance_ratio'] > 2.0, "Imbalance ratio should be >2"
            
            print("[PASS] Imbalanced data test passed!")
            
    except Exception as e:
        print(f"[FAIL] Imbalanced data test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_correlated_features():
    """Test with correlated features."""
    print("\nTesting with correlated features...")
    
    try:
        np.random.seed(42)
        n_samples = 60
        
        # Create highly correlated features
        X1 = np.random.randn(n_samples, 3)
        X2 = X1 + 0.1 * np.random.randn(n_samples, 3)  # Highly correlated
        X = np.hstack([X1, X2])
        y = np.random.choice([0, 1], n_samples)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Check correlation detection
            corr_analysis = results['correlation_analysis']
            assert corr_analysis['n_high_corr_pairs'] > 0, "Should detect high correlations"
            assert corr_analysis['max_correlation'] > 0.8, "Max correlation should be >0.8"
            
            print("[PASS] Correlated features test passed!")
            
    except Exception as e:
        print(f"[FAIL] Correlated features test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_outlier_detection():
    """Test outlier detection."""
    print("\nTesting outlier detection...")
    
    try:
        np.random.seed(42)
        X = np.random.randn(50, 3)
        
        # Add clear outliers
        X[0, :] = 5.0  # Extreme outlier
        X[1, 0] = -4.0  # Feature-specific outlier
        
        y = np.random.choice([0, 1], 50)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Check outlier detection
            outlier_analysis = results['outlier_analysis']
            total_iqr_outliers = sum(outlier_analysis['iqr_outliers_per_feature'])
            total_zscore_outliers = sum(outlier_analysis['zscore_outliers_per_feature'])
            
            assert total_iqr_outliers > 0, "Should detect IQR outliers"
            assert total_zscore_outliers > 0, "Should detect z-score outliers"
            
            print("[PASS] Outlier detection test passed!")
            
    except Exception as e:
        print(f"[FAIL] Outlier detection test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_edge_cases():
    """Test edge cases."""
    print("\nTesting edge cases...")
    
    try:
        # Test with minimal dataset
        X_small = np.random.randn(10, 2)
        y_small = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X_small, y_small, output_dir=temp_path)
            results = eda.run_full_analysis()
            assert results is not None, "Should handle small datasets"
            
        # Test with single class
        X_single = np.random.randn(20, 3)
        y_single = np.zeros(20)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda_single = ComprehensiveEDA(X_single, y_single, output_dir=temp_path)
            results_single = eda_single.run_full_analysis()
            assert results_single is not None, "Should handle single class"
            
            # LDA should not be available for single class
            assert not results_single['dimensionality_reduction']['lda_available'], \
                   "LDA should not be available for single class"
            
        print("[PASS] Edge cases test passed!")
        
    except Exception as e:
        print(f"[FAIL] Edge cases test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_unicode_encoding():
    """Test Unicode encoding in report generation."""
    print("\nTesting Unicode encoding...")
    
    try:
        np.random.seed(42)
        X = np.random.randn(30, 3)
        y = np.random.choice([0, 1], 30)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Check that report was generated and can be read
            report_path = temp_path / "eda_comprehensive_report.txt"
            assert report_path.exists(), "Report file should exist"
            
            with open(report_path, 'r', encoding='utf-8') as f:
                content = f.read()
                assert len(content) > 100, "Report should have substantial content"
                # Check for Unicode warning character
                assert "⚠" in content, "Report should contain Unicode warning characters"
            
            print("[PASS] Unicode encoding test passed!")
            
    except Exception as e:
        print(f"[FAIL] Unicode encoding test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def test_custom_parameters():
    """Test with custom parameters."""
    print("\nTesting custom parameters...")
    
    try:
        np.random.seed(42)
        X = np.random.randn(40, 4)
        y = np.random.choice([0, 1, 2], 40)
        
        # Custom feature and class names
        feature_names = ["Temperature", "Humidity", "Pressure", "Wind"]
        class_names = {0: "Sunny", 1: "Cloudy", 2: "Rainy"}
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            eda = ComprehensiveEDA(X, y, 
                                 feature_names=feature_names,
                                 class_names=class_names,
                                 output_dir=temp_path)
            results = eda.run_full_analysis()
            
            # Check custom names are used
            assert eda.feature_names == feature_names, "Custom feature names not used"
            assert eda.class_names == class_names, "Custom class names not used"
            
            # Check they appear in results
            feature_stats = results['feature_distributions'][0]
            assert feature_stats['feature_name'] == "Temperature", "Custom name not in results"
            
            print("[PASS] Custom parameters test passed!")
            
    except Exception as e:
        print(f"[FAIL] Custom parameters test failed: {e}")
        traceback.print_exc()
        return False
    
    return True


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("RUNNING EDA COMPREHENSIVE TESTS")
    print("=" * 60)
    
    tests = [
        test_basic_functionality,
        test_imbalanced_data,
        test_correlated_features,
        test_outlier_detection,
        test_edge_cases,
        test_unicode_encoding,
        test_custom_parameters
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"[ERROR] Test {test.__name__} crashed: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"Total: {passed + failed}")
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED!")
        return True
    else:
        print(f"\n⚠️  {failed} TESTS FAILED")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)