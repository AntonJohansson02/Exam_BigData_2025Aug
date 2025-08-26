#!/usr/bin/env python3
"""
Data utilities module for loading and preprocessing data.

This module provides functions for:
- Loading datasets from various formats
- Basic data validation and preprocessing
- Stratified sampling for train/test splits
- Class distribution analysis
"""

from typing import Tuple, Optional, Union
import numpy as np
import pandas as pd
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(
    path: Union[str, Path], 
    sep: Optional[str] = None,
    validate: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load dataset from file. First column is assumed to be the class label.
    
    Args:
        path: Path to the data file
        sep: Column separator. If None, auto-detects whitespace
        validate: Whether to perform basic validation
        
    Returns:
        Tuple of (X, y) where X is feature matrix and y is labels
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the data format is invalid
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    
    logger.info(f"Loading data from: {path}")
    
    try:
        if sep is None:
            # Auto-detect whitespace separation, handle quoted strings
            # First try to read with header detection
            df = pd.read_csv(path, sep=r"\s+", header=0, engine="python", quotechar='"', skipinitialspace=True, index_col=0)
        else:
            df = pd.read_csv(path, sep=sep, header=None)
            
        if df.empty:
            raise ValueError("Loaded dataframe is empty")
            
        # For files with headers and row names, the data structure is different
        if sep is None and hasattr(df, 'index'):
            # The first column after row names should be the class label
            # Features are the remaining columns
            y = df.iloc[:, 0].values  # First data column (class labels)
            X = df.iloc[:, 1:].values  # Remaining data columns (features)
        else:
            # Extract labels (first column) and features (remaining columns)
            y = df.iloc[:, 0].values
            X = df.iloc[:, 1:].values
        
        # Convert labels to integers if possible
        y = _convert_labels_to_int(y)
        
        # Convert features to float
        X = X.astype(float)
        
        if validate:
            _validate_data(X, y)
            
        logger.info(f"Data loaded successfully: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y))} classes")
        return X, y
        
    except Exception as e:
        logger.error(f"Error loading data from {path}: {str(e)}")
        raise


def _convert_labels_to_int(y: np.ndarray) -> np.ndarray:
    """Convert labels to integers, handling various input types."""
    try:
        # Try direct conversion first
        return y.astype(int)
    except (ValueError, TypeError):
        # If direct conversion fails, use factorization for string labels
        logger.warning("Labels are not numeric, converting using factorization")
        y_int, _ = pd.factorize(y)
        return y_int


def _validate_data(X: np.ndarray, y: np.ndarray) -> None:
    """Perform basic validation on the loaded data."""
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Mismatch in number of samples: X={X.shape[0]}, y={y.shape[0]}")
    
    if X.shape[0] == 0:
        raise ValueError("Dataset is empty")
        
    if X.shape[1] == 0:
        raise ValueError("No features in dataset")
        
    # Check for invalid values
    if np.any(np.isnan(X)):
        logger.warning("NaN values detected in features")
        
    if np.any(np.isinf(X)):
        logger.warning("Infinite values detected in features")


def get_class_distribution(y: np.ndarray) -> pd.Series:
    """
    Get class distribution as a pandas Series.
    
    Args:
        y: Array of class labels
        
    Returns:
        Series with class counts, indexed by class label
    """
    vals, cnts = np.unique(y, return_counts=True)
    distribution = pd.Series(cnts, index=vals).sort_index()
    
    logger.info("Class distribution:")
    for cls, count in distribution.items():
        logger.info(f"  Class {cls}: {count} samples ({count/len(y)*100:.1f}%)")
        
    return distribution


def stratified_sample(
    X: np.ndarray, 
    y: np.ndarray, 
    frac: float, 
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a stratified sample maintaining class proportions.
    
    Args:
        X: Feature matrix
        y: Labels
        frac: Fraction of data to sample (0 < frac <= 1)
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_sample, y_sample)
        
    Raises:
        ValueError: If frac is not in valid range
    """
    if not 0 < frac <= 1:
        raise ValueError(f"frac must be between 0 and 1, got {frac}")
        
    rng = np.random.default_rng(random_state)
    
    Xs, ys = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        n_samples = max(1, int(len(idx) * frac))  # Ensure at least 1 sample per class
        
        if n_samples > len(idx):
            logger.warning(f"Requested {n_samples} samples but only {len(idx)} available for class {cls}")
            n_samples = len(idx)
            
        sampled_idx = rng.choice(idx, size=n_samples, replace=False)
        Xs.append(X[sampled_idx])
        ys.append(y[sampled_idx])
    
    X_sample = np.vstack(Xs)
    y_sample = np.concatenate(ys)
    
    logger.info(f"Stratified sampling: {len(y_sample)} samples ({frac*100:.1f}% of original)")
    return X_sample, y_sample


def check_class_imbalance(y: np.ndarray, threshold: float = 0.1) -> dict:
    """
    Check for class imbalance issues.
    
    Args:
        y: Array of class labels
        threshold: Minimum fraction for a class to be considered balanced
        
    Returns:
        Dictionary with imbalance statistics
    """
    distribution = get_class_distribution(y)
    total = len(y)
    
    # Calculate imbalance metrics
    proportions = distribution / total
    min_prop = proportions.min()
    max_prop = proportions.max()
    imbalance_ratio = max_prop / min_prop
    
    # Identify minority classes
    minority_classes = proportions[proportions < threshold].index.tolist()
    
    imbalance_info = {
        'is_imbalanced': min_prop < threshold,
        'imbalance_ratio': imbalance_ratio,
        'min_class_proportion': min_prop,
        'max_class_proportion': max_prop,
        'minority_classes': minority_classes,
        'class_proportions': proportions.to_dict()
    }
    
    if imbalance_info['is_imbalanced']:
        logger.warning(f"Dataset is imbalanced! Ratio: {imbalance_ratio:.1f}:1")
        logger.warning(f"Minority classes (< {threshold*100}%): {minority_classes}")
    
    return imbalance_info


def train_test_split_stratified(
    X: np.ndarray, 
    y: np.ndarray, 
    test_size: float = 0.3, 
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train and test sets with stratification.
    
    Args:
        X: Feature matrix
        y: Labels
        test_size: Fraction of data for test set
        random_state: Random seed
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    rng = np.random.default_rng(random_state)
    n_total = len(y)
    
    # Generate indices and split
    indices = rng.permutation(n_total)
    n_test = int(test_size * n_total)
    
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    logger.info(f"Train/test split: {len(y_train)} train, {len(y_test)} test samples")
    
    return X_train, X_test, y_train, y_test