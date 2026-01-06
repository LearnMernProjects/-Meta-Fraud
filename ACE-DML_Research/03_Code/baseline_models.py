"""
STAGE 5: BASELINE MODELS MODULE
ACE-DML Research Framework - Credit Card Fraud Detection

This module provides baseline model implementations:
- XGBoost with cost-sensitive learning
- Random Forest with class weights
- SVM with probability calibration
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix,
                            roc_curve, auc)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')


class XGBoostModel:
    """XGBoost with cost-sensitive learning"""
    
    def __init__(self, scale_pos_weight=577, max_depth=6, learning_rate=0.05):
        """
        Initialize XGBoost model
        
        Args:
            scale_pos_weight: Cost weight for positive class (fraud)
            max_depth: Tree depth
            learning_rate: Learning rate
        """
        self.model = xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            max_depth=max_depth,
            learning_rate=learning_rate,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='logloss'
        )
        
    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        """Train model"""
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        return self
    
    def predict(self, X):
        """Get predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        return self.model.predict_proba(X)[:, 1]


class RandomForestModel:
    """Random Forest with class weights"""
    
    def __init__(self, n_estimators=200, max_depth=15):
        """
        Initialize Random Forest model
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            min_samples_split=5,
            min_samples_leaf=2
        )
        
    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        """Train model"""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """Get predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        return self.model.predict_proba(X)[:, 1]


class SVMModel:
    """SVM with probability calibration"""
    
    def __init__(self, kernel='rbf', C=1.0):
        """
        Initialize SVM model
        
        Args:
            kernel: Kernel type
            C: Regularization parameter
        """
        self.model = SVC(
            kernel=kernel,
            C=C,
            probability=True,
            random_state=42,
            class_weight='balanced'
        )
        
    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        """Train model"""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        """Get predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        return self.model.predict_proba(X)[:, 1]


def compute_all_metrics(y_true, y_pred_proba, y_pred=None):
    """
    Compute comprehensive evaluation metrics
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Probability predictions
        y_pred: Binary predictions (optional, computed if not provided)
    
    Returns:
        Dictionary of metrics
    """
    if y_pred is None:
        y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Classification metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_true, y_pred_proba)
    except:
        roc_auc = 0.0
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn
    }
    
    return metrics


def evaluate_model(model, X_val, y_val, model_name="Model"):
    """
    Train and evaluate model
    
    Args:
        model: Model instance
        X_val: Validation features
        y_val: Validation labels
        model_name: Model name for display
    
    Returns:
        Metrics dictionary
    """
    y_pred_proba = model.predict_proba(X_val)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    metrics = compute_all_metrics(y_val, y_pred_proba, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    return metrics


def train_baselines(X_train, y_train, X_val, y_val, cost_weights=None, verbose=True):
    """
    Train all baseline models
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        cost_weights: Dictionary of cost weights
        verbose: Print progress
    
    Returns:
        Dictionary of trained models and results
    """
    print("\n" + "="*70)
    print("TRAINING BASELINE MODELS".center(70))
    print("="*70)
    
    results = {}
    
    # 1. XGBoost
    print("\n[Baseline 1] Training XGBoost...")
    scale_pos_weight = cost_weights[1] / cost_weights[0] if cost_weights else 577
    xgb_model = XGBoostModel(scale_pos_weight=scale_pos_weight)
    xgb_model.fit(X_train, y_train, X_val, y_val)
    xgb_metrics = evaluate_model(xgb_model, X_val, y_val, "XGBoost")
    results['xgboost'] = {
        'model': xgb_model,
        'metrics': xgb_metrics
    }
    
    # 2. Random Forest
    print("\n[Baseline 2] Training Random Forest...")
    rf_model = RandomForestModel(n_estimators=200)
    rf_model.fit(X_train, y_train)
    rf_metrics = evaluate_model(rf_model, X_val, y_val, "Random Forest")
    results['random_forest'] = {
        'model': rf_model,
        'metrics': rf_metrics
    }
    
    # 3. SVM
    print("\n[Baseline 3] Training SVM...")
    svm_model = SVMModel(kernel='rbf', C=10.0)
    svm_model.fit(X_train, y_train)
    svm_metrics = evaluate_model(svm_model, X_val, y_val, "SVM")
    results['svm'] = {
        'model': svm_model,
        'metrics': svm_metrics
    }
    
    print("\n" + "="*70)
    
    return results


# ──────────────── COMPARISON FUNCTION ────────────────

def compare_baselines(results):
    """Create comparison table"""
    comparison_df = pd.DataFrame({
        'Model': ['XGBoost', 'Random Forest', 'SVM'],
        'Accuracy': [
            results['xgboost']['metrics']['accuracy'],
            results['random_forest']['metrics']['accuracy'],
            results['svm']['metrics']['accuracy']
        ],
        'Precision': [
            results['xgboost']['metrics']['precision'],
            results['random_forest']['metrics']['precision'],
            results['svm']['metrics']['precision']
        ],
        'Recall': [
            results['xgboost']['metrics']['recall'],
            results['random_forest']['metrics']['recall'],
            results['svm']['metrics']['recall']
        ],
        'F1': [
            results['xgboost']['metrics']['f1'],
            results['random_forest']['metrics']['f1'],
            results['svm']['metrics']['f1']
        ],
        'ROC-AUC': [
            results['xgboost']['metrics']['roc_auc'],
            results['random_forest']['metrics']['roc_auc'],
            results['svm']['metrics']['roc_auc']
        ]
    })
    
    return comparison_df


if __name__ == "__main__":
    print("Baseline models module loaded successfully!")
