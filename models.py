#!/usr/bin/env python3
"""
Machine Learning Models Module

This module provides standardized model definitions for:
- Classification models (Q1a, Q1b, Q1c, Q2c)
- Clustering models (Q2a, Q2b, Q2c)
- Feature selection methods (Q1b, Q1c)

All models are configured with appropriate parameters for the assignment
and include proper handling of class imbalance, scaling, and reproducibility.
"""

from typing import Dict, List, Any, Union, Optional
from abc import ABC, abstractmethod
import numpy as np
import logging

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin, clone

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

# Clustering models
from sklearn.cluster import (
    KMeans, MiniBatchKMeans, AgglomerativeClustering, 
    SpectralClustering, DBSCAN, OPTICS, Birch
)
from sklearn.mixture import GaussianMixture

# Feature selection
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global random state for reproducibility
RANDOM_STATE = 21


class ModelRegistry:
    """Registry for managing and organizing model configurations."""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
        self._classifiers = {}
        self._clustering_models = {}
        self._feature_selectors = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all model configurations."""
        self._classifiers = self._create_classifiers()
        self._clustering_models = self._create_clustering_models()
    
    def _create_classifiers(self) -> Dict[str, Pipeline]:
        """
        Create classification models spanning different paradigms.
        
        Models include:
        - Linear models (LogReg, LinearSVM, LDA)
        - Non-linear models (RBF SVM, MLP, KNN)
        - Tree-based (RandomForest)
        - Probabilistic (GaussianNB)
        
        All models handle class imbalance and include proper scaling.
        """
        models = {
            "LogReg (multinomial)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(
                    max_iter=5000, 
                    tol=1e-3,
                    C=0.5,
                    class_weight="balanced", 
                    random_state=self.random_state
                )),
            ]),
            
            "Linear SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(
                    class_weight="balanced", 
                    random_state=self.random_state,
                    max_iter=5000  # Increased for convergence
                )),
            ]),
            
            "RBF SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(
                    kernel="rbf", 
                    class_weight="balanced", 
                    probability=False, 
                    random_state=self.random_state
                )),
            ]),
            
            "KNN (k=5)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]),
            
            "RandomForest": RandomForestClassifier(
                n_estimators=300, 
                n_jobs=-1, 
                class_weight="balanced_subsample", 
                random_state=self.random_state
            ),
            
            "GaussianNB": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]),
            
            "LDA": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearDiscriminantAnalysis()),
            ]),
            
            "MLP (128)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", MLPClassifier(
                    hidden_layer_sizes=(128,), 
                    max_iter=500, 
                    random_state=self.random_state,
                    early_stopping=True,
                    validation_fraction=0.1
                )),
            ]),
        }
        
        logger.info(f"Initialized {len(models)} classification models")
        return models
    
    def _create_clustering_models(self) -> Dict[str, Dict[str, Any]]:
        """
        Create clustering model configurations.
        
        Includes both k-based and density-based methods with
        appropriate parameter grids for optimization.
        """
        models = {
            # K-based clustering methods
            "KMeans": {
                "model_class": KMeans,
                "param_type": "k_based",
                "default_params": {
                    "n_init": 10,
                    "random_state": self.random_state
                },
                "param_grid": {"k": [4, 5, 6, 7, 8]}
            },
            
            "MiniBatchKMeans": {
                "model_class": MiniBatchKMeans,
                "param_type": "k_based", 
                "default_params": {
                    "random_state": self.random_state,
                    "batch_size": 256
                },
                "param_grid": {"k": [4, 5, 6, 7, 8]}
            },
            
            "GMM": {
                "model_class": GaussianMixture,
                "param_type": "k_based",
                "default_params": {
                    "covariance_type": "full",
                    "random_state": self.random_state
                },
                "param_grid": {"k": [4, 5, 6, 7, 8]}
            },
            
            "Agglomerative": {
                "model_class": AgglomerativeClustering,
                "param_type": "k_based",
                "default_params": {
                    "linkage": "ward"
                },
                "param_grid": {"k": [4, 5, 6, 7, 8]}
            },
            
            "Spectral": {
                "model_class": SpectralClustering,
                "param_type": "k_based",
                "default_params": {
                    "assign_labels": "kmeans",
                    "random_state": self.random_state,
                    "affinity": "nearest_neighbors"
                },
                "param_grid": {"k": [4, 5, 6, 7, 8]}
            },
            
            "Birch": {
                "model_class": Birch,
                "param_type": "k_based",
                "default_params": {},
                "param_grid": {"k": [4, 5, 6, 7, 8]}
            },
            
            # Density-based clustering methods
            "DBSCAN": {
                "model_class": DBSCAN,
                "param_type": "density_based",
                "default_params": {},
                "param_grid": {
                    "eps": [0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
                    "min_samples": [5, 10, 15, 20, 25]
                }
            },
            
            "OPTICS": {
                "model_class": OPTICS,
                "param_type": "density_based", 
                "default_params": {
                    "xi": 0.05
                },
                "param_grid": {
                    "min_samples": [5, 10, 15, 20, 25],
                    "xi": [0.01, 0.05, 0.1, 0.15]
                }
            }
        }
        
        logger.info(f"Initialized {len(models)} clustering models")
        return models
    
    def get_classifiers(self, subset: Optional[List[str]] = None) -> Dict[str, Pipeline]:
        """
        Get classification models.
        
        Args:
            subset: Optional list of model names to return. If None, returns all.
            
        Returns:
            Dictionary of model name -> Pipeline
        """
        if subset is None:
            return {name: clone(model) for name, model in self._classifiers.items()}
        
        return {
            name: clone(self._classifiers[name]) 
            for name in subset 
            if name in self._classifiers
        }
    
    def get_clustering_models(self, subset: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Get clustering model configurations.
        
        Args:
            subset: Optional list of model names to return. If None, returns all.
            
        Returns:
            Dictionary of model configurations
        """
        if subset is None:
            return self._clustering_models.copy()
            
        return {
            name: self._clustering_models[name].copy()
            for name in subset
            if name in self._clustering_models
        }
    
    def create_clustering_model(self, model_name: str, params: Dict[str, Any]) -> BaseEstimator:
        """
        Create a clustering model instance with given parameters.
        
        Args:
            model_name: Name of the clustering model
            params: Parameters for the model
            
        Returns:
            Instantiated model
            
        Raises:
            ValueError: If model_name is not recognized
        """
        if model_name not in self._clustering_models:
            raise ValueError(f"Unknown clustering model: {model_name}")
            
        config = self._clustering_models[model_name]
        model_class = config["model_class"]
        default_params = config["default_params"].copy()
        
        # Handle parameter mapping for k-based models
        if config["param_type"] == "k_based":
            if "k" in params:
                if model_name == "GMM":
                    default_params["n_components"] = params["k"]
                else:
                    default_params["n_clusters"] = params["k"]
        
        # Update with provided parameters
        final_params = {**default_params, **{k: v for k, v in params.items() if k != "k"}}
        
        return model_class(**final_params)
    
    def get_q1b_classifiers(self) -> Dict[str, Pipeline]:
        """Get the specific 3 diverse classifiers used in Q1(b)."""
        q1b_models = [
            "LogReg (multinomial)",
            "RBF SVM", 
            "RandomForest"
        ]
        return self.get_classifiers(q1b_models)
    
    def get_q2c_classifiers(self) -> Dict[str, Pipeline]:
        """Get the classifiers used in Q2(c) sample size analysis."""
        q2c_models = [
            "LogReg (multinomial)",
            "RBF SVM",
            "RandomForest"
        ]
        return self.get_classifiers(q2c_models)
    
    def get_k_based_clustering_models(self) -> List[str]:
        """Get list of k-based clustering model names."""
        return [
            name for name, config in self._clustering_models.items()
            if config["param_type"] == "k_based"
        ]
    
    def get_density_based_clustering_models(self) -> List[str]:
        """Get list of density-based clustering model names."""
        return [
            name for name, config in self._clustering_models.items()
            if config["param_type"] == "density_based"
        ]


class TopKFromModel(BaseEstimator, TransformerMixin):
    """
    Feature selector that fits a linear model and selects top-k features
    by absolute coefficient magnitude. Works with imbalanced datasets.
    """

    def __init__(self, base_estimator=None, k: int = 20):
        self.base_estimator = base_estimator or LogisticRegression(
            penalty="l1", 
            solver="liblinear", 
            class_weight="balanced", 
            max_iter=5000, 
            tol=1e-3,
            random_state=RANDOM_STATE
        )
        self.k = k

    def fit(self, X, y):
        """Fit the base estimator and select top-k features."""
        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(X, y)
        
        coef_ = getattr(self.estimator_, "coef_", None)
        if coef_ is None:
            raise ValueError("Base estimator must expose coef_ attribute")
        
        # Handle multiclass case
        scores = np.abs(coef_)
        if scores.ndim == 2:
            scores = scores.sum(axis=0)
        
        self.scores_ = scores
        self.ranking_ = np.argsort(scores)[::-1]
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[self.ranking_[:self.k]] = True
        
        return self

    def transform(self, X):
        """Transform X by selecting top-k features."""
        return X[:, self.support_]

    def get_support(self, indices=False):
        """Get the selected feature indices or mask."""
        return np.where(self.support_)[0] if indices else self.support_


class FeatureSelectorRegistry:
    """Registry for feature selection methods."""
    
    def __init__(self, random_state: int = RANDOM_STATE):
        self.random_state = random_state
    
    def get_selectors(self, k: int) -> Dict[str, TransformerMixin]:
        """
        Get feature selector instances for given k.
        
        Returns three types of feature selection:
        - Filter method: Mutual Information
        - Embedded method: L1 regularization 
        - Wrapper method: Recursive Feature Elimination
        """
        return {
            f"Filter_MI@{k}": SelectKBest(
                score_func=mutual_info_classif, 
                k=k
            ),
            
            f"Embedded_L1@{k}": TopKFromModel(k=k),
            
            f"Wrapper_RFE@{k}": RFE(
                estimator=LogisticRegression(
                    max_iter=5000, 
                    tol=1e-3,
                    C=0.5,
                    class_weight="balanced",
                    random_state=self.random_state
                ), 
                n_features_to_select=k, 
                step=0.1
            ),
        }


# Global instances for easy access
model_registry = ModelRegistry(random_state=RANDOM_STATE)
feature_selector_registry = FeatureSelectorRegistry(random_state=RANDOM_STATE)


# Convenience functions for backward compatibility
def get_classifiers(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Get all classification models."""
    if random_state != RANDOM_STATE:
        # Create temporary registry with different random state
        temp_registry = ModelRegistry(random_state=random_state)
        return temp_registry.get_classifiers()
    return model_registry.get_classifiers()


def get_selectors(k: int) -> Dict[str, TransformerMixin]:
    """Get feature selectors for given k."""
    return feature_selector_registry.get_selectors(k)


def create_clustering_model(model_name: str, params: Dict[str, Any]) -> BaseEstimator:
    """Create clustering model instance."""
    return model_registry.create_clustering_model(model_name, params)


# Model validation utilities
def validate_classifier(classifier, X_sample, y_sample) -> Dict[str, Any]:
    """
    Validate that a classifier can be trained and used for prediction.
    
    Args:
        classifier: The classifier to validate
        X_sample: Sample feature data
        y_sample: Sample labels
        
    Returns:
        Dictionary with validation results
    """
    try:
        # Clone to avoid modifying original
        clf = clone(classifier)
        
        # Fit and predict
        clf.fit(X_sample, y_sample)
        predictions = clf.predict(X_sample)
        
        # Try to get probabilities if available
        try:
            if hasattr(clf, "predict_proba"):
                probabilities = clf.predict_proba(X_sample)
            elif hasattr(clf, "decision_function"):
                probabilities = clf.decision_function(X_sample)
            else:
                probabilities = None
        except Exception:
            probabilities = None
        
        return {
            "success": True,
            "predictions_shape": predictions.shape,
            "unique_predictions": len(np.unique(predictions)),
            "has_probabilities": probabilities is not None,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "predictions_shape": None,
            "unique_predictions": None,
            "has_probabilities": False,
            "error": str(e)
        }


def validate_clustering_model(model, X_sample) -> Dict[str, Any]:
    """
    Validate that a clustering model can be trained and used.
    
    Args:
        model: The clustering model to validate
        X_sample: Sample feature data
        
    Returns:
        Dictionary with validation results
    """
    try:
        # Fit and predict
        if hasattr(model, 'fit_predict'):
            labels = model.fit_predict(X_sample)
        else:
            model.fit(X_sample)
            labels = model.labels_
        
        n_clusters = len(np.unique(labels))
        n_noise = np.sum(labels == -1) if -1 in labels else 0
        
        return {
            "success": True,
            "labels_shape": labels.shape,
            "n_clusters": n_clusters,
            "n_noise_points": n_noise,
            "error": None
        }
        
    except Exception as e:
        return {
            "success": False,
            "labels_shape": None,
            "n_clusters": None,
            "n_noise_points": None,
            "error": str(e)
        }