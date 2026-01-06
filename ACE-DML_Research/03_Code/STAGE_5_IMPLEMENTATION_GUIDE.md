# STAGE 5: MODEL IMPLEMENTATION - DETAILED GUIDE
## Implementation Plan & Code Structure

**Status:** Ready for Implementation  
**Estimated Duration:** 30-45 minutes (parallel execution possible)  
**Target Output:** Trained models + comprehensive metrics  

---

## TABLE OF CONTENTS

1. [Implementation Overview](#implementation-overview)
2. [Code Structure & Modules](#code-structure--modules)
3. [Baseline Models](#baseline-models)
4. [ACE-DML Implementation](#ace-dml-implementation)
5. [Hyperparameter Tuning](#hyperparameter-tuning)
6. [Evaluation Framework](#evaluation-framework)
7. [Main Pipeline](#main-pipeline)
8. [Expected Outputs](#expected-outputs)

---

## IMPLEMENTATION OVERVIEW

### Phase-Based Approach

```
PHASE 1: DATA PREPARATION
├─ Load preprocessed data
├─ Apply SMOTE to training set
├─ Compute cost weights
└─ Prepare K-fold splits

PHASE 2: BASELINE MODELS
├─ Train XGBoost with cost weights
├─ Train Random Forest with cost weights
├─ Train SVM with cost weights
├─ Evaluate on validation set
└─ Store baseline metrics

PHASE 3: ACE-DML IMPLEMENTATION
├─ Initialize attention module (neural network)
├─ Initialize base learners (same as baselines)
├─ Meta-learning loop:
│  ├─ K-fold cross-validation
│  ├─ Train base learners with adaptive costs
│  ├─ Train attention module
│  ├─ Update cost weights based on minority recall
│  └─ Store fold metrics
├─ Final training on full training set
└─ Evaluate on test set

PHASE 4: HYPERPARAMETER TUNING
├─ Bayesian optimization for hyperparameters
├─ Grid search for critical parameters
├─ Validation on holdout set
└─ Select best configuration

PHASE 5: COMPREHENSIVE EVALUATION
├─ Cross-validation performance
├─ Test set evaluation
├─ Statistical significance testing
├─ Generate performance tables
└─ Export results to CSV

PHASE 6: RESULTS EXPORT
├─ Save trained models
├─ Export metrics to CSV
├─ Save prediction details
└─ Prepare for visualization stage
```

---

## CODE STRUCTURE & MODULES

### File Organization

```python
ACE-DML_Research/03_Code/
│
├── 00_data_preprocessing.py
│   ├─ DataPreprocessor class (from STAGE 4)
│   ├─ load_and_prepare_data() function
│   ├─ apply_smote() function
│   └─ create_kfold_splits() function
│
├── 01_baseline_models.py
│   ├─ XGBoostModel wrapper
│   ├─ RandomForestModel wrapper
│   ├─ SVMModel wrapper
│   ├─ train_baselines() function
│   └─ evaluate_model() function
│
├── 02_ace_dml_model.py
│   ├─ AttentionNetwork class (neural network)
│   ├─ ACEDML class (main framework)
│   ├─ fit() method (meta-learning)
│   ├─ predict() method (ensemble prediction)
│   └─ evaluate() method
│
├── 03_evaluation_metrics.py
│   ├─ compute_metrics() function
│   ├─ plot_confusion_matrix() function
│   ├─ plot_roc_curve() function
│   ├─ compare_models() function
│   └─ statistical_test() function
│
├── 04_hyperparameter_tuning.py
│   ├─ BayesianOptimization class
│   ├─ grid_search() function
│   └─ visualize_hyperparameters() function
│
└── main_pipeline.py
    ├─ load_data()
    ├─ train_baselines()
    ├─ train_ace_dml()
    ├─ evaluate_all()
    ├─ save_results()
    └─ main()
```

---

## BASELINE MODELS

### XGBoost with Cost Weighting

```python
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

class XGBoostModel:
    """
    XGBoost classifier with cost-sensitive learning
    """
    
    def __init__(self, scale_pos_weight=None, **kwargs):
        """
        Args:
            scale_pos_weight: Cost weight for minority class
            **kwargs: Additional XGBoost parameters
        """
        self.scale_pos_weight = scale_pos_weight
        self.model = xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight or 1.0,
            max_depth=6,
            learning_rate=0.1,
            n_estimators=100,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            **kwargs
        )
        self.is_trained = False
    
    def fit(self, X_train, y_train, eval_set=None, **fit_params):
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training labels
            eval_set: Evaluation set (optional)
        """
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False,
            **fit_params
        )
        self.is_trained = True
        return self
    
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Returns:
            Array of shape (n_samples, 2)
        """
        assert self.is_trained, "Model must be trained first"
        return self.model.predict_proba(X)
    
    def predict(self, X, threshold=0.5):
        """
        Predict class labels with optional threshold
        """
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def get_feature_importance(self):
        """Return feature importances"""
        return self.model.feature_importances_


class RandomForestModel:
    """
    Random Forest with class weights for imbalance handling
    """
    
    def __init__(self, class_weight=None, **kwargs):
        """
        Args:
            class_weight: 'balanced' or dict {'0': 1, '1': cost}
        """
        from sklearn.ensemble import RandomForestClassifier
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight=class_weight or 'balanced',
            n_jobs=-1,
            random_state=42,
            **kwargs
        )
        self.is_trained = False
    
    def fit(self, X_train, y_train, **fit_params):
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self
    
    def predict_proba(self, X):
        assert self.is_trained, "Model must be trained first"
        return self.model.predict_proba(X)
    
    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)
    
    def get_feature_importance(self):
        return self.model.feature_importances_


class SVMModel:
    """
    Support Vector Machine with class weights
    """
    
    def __init__(self, class_weight=None, **kwargs):
        from sklearn.svm import SVC
        
        self.model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            class_weight=class_weight or 'balanced',
            random_state=42,
            **kwargs
        )
        self.is_trained = False
    
    def fit(self, X_train, y_train, **fit_params):
        self.model.fit(X_train, y_train)
        self.is_trained = True
        return self
    
    def predict_proba(self, X):
        assert self.is_trained, "Model must be trained first"
        return self.model.predict_proba(X)
    
    def predict(self, X, threshold=0.5):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= threshold).astype(int)


# ──────────────── TRAINING BASELINES ────────────────

def train_baselines(X_train, y_train, X_val, y_val, cost_positive=577.0):
    """
    Train all baseline models
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        cost_positive: Cost weight for minority class
    
    Returns:
        Dictionary of trained models
    """
    models = {}
    results = {}
    
    print("\n[BASELINE TRAINING] Starting baseline model training...")
    
    # ──── XGBoost ────
    print("\n  [1/3] Training XGBoost...")
    models['xgboost'] = XGBoostModel(scale_pos_weight=cost_positive)
    models['xgboost'].fit(X_train, y_train)
    
    y_pred_xgb = models['xgboost'].predict_proba(X_val)[:, 1]
    results['xgboost'] = evaluate_model(y_val, y_pred_xgb, "XGBoost")
    
    # ──── Random Forest ────
    print("  [2/3] Training Random Forest...")
    class_weight_dict = {0: 1.0, 1: cost_positive}
    models['random_forest'] = RandomForestModel(class_weight=class_weight_dict)
    models['random_forest'].fit(X_train, y_train)
    
    y_pred_rf = models['random_forest'].predict_proba(X_val)[:, 1]
    results['random_forest'] = evaluate_model(y_val, y_pred_rf, "Random Forest")
    
    # ──── SVM ────
    print("  [3/3] Training SVM...")
    models['svm'] = SVMModel(class_weight=class_weight_dict)
    models['svm'].fit(X_train, y_train)
    
    y_pred_svm = models['svm'].predict_proba(X_val)[:, 1]
    results['svm'] = evaluate_model(y_val, y_pred_svm, "SVM")
    
    print("\n  [BASELINE SUMMARY]")
    print(f"    XGBoost   - Recall: {results['xgboost']['recall_minority']:.4f}, "
          f"F1: {results['xgboost']['f1_minority']:.4f}, AUC: {results['xgboost']['roc_auc']:.4f}")
    print(f"    RF        - Recall: {results['random_forest']['recall_minority']:.4f}, "
          f"F1: {results['random_forest']['f1_minority']:.4f}, AUC: {results['random_forest']['roc_auc']:.4f}")
    print(f"    SVM       - Recall: {results['svm']['recall_minority']:.4f}, "
          f"F1: {results['svm']['f1_minority']:.4f}, AUC: {results['svm']['roc_auc']:.4f}")
    
    return models, results


def evaluate_model(y_true, y_proba, model_name="Model"):
    """
    Comprehensive model evaluation
    
    Args:
        y_true: True labels
        y_proba: Predicted probabilities
        model_name: Name for printing
    
    Returns:
        Dictionary of metrics
    """
    y_pred = (y_proba >= 0.5).astype(int)
    
    from sklearn.metrics import confusion_matrix, roc_auc_score
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'precision_minority': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'recall_minority': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_minority': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_proba),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }
    
    return metrics
```

---

## ACE-DML IMPLEMENTATION

See [STAGE 3: ALGORITHM DESIGN](./STAGE_3_ALGORITHM_DESIGN.md#pseudocode-implementation) for complete ACE-DML implementation.

**Key Points:**
- Attention module: Small neural network (64→32→K units)
- Base learners: Same as baselines (XGBoost, RF, SVM, LightGBM)
- Meta-learning: Cost weights adjusted per fold based on minority recall
- Training: K-fold CV with dynamic cost adjustment

```python
# Quick reference:
ace_dml = ACEDML(n_learners=5, n_meta_epochs=10, cv_folds=5)
ace_dml.fit(X_train, y_train, target_recall_minority=0.95)
results = ace_dml.evaluate(X_test, y_test)
```

---

## HYPERPARAMETER TUNING

### Bayesian Optimization for ACE-DML

```python
from scipy.optimize import minimize
from skopt import gp_minimize, space

def hyperparameter_tuning(X_train, y_train, X_val, y_val):
    """
    Bayesian optimization for ACE-DML hyperparameters
    """
    
    def objective(params):
        """
        Objective function: minimize (1 - F1_minority)
        """
        meta_lr, n_meta_epochs, attention_dropout = params
        
        model = ACEDML(
            n_learners=5,
            n_meta_epochs=int(n_meta_epochs),
            cv_folds=5,
            meta_learning_rate=meta_lr,
            attention_dropout=attention_dropout
        )
        
        model.fit(X_train, y_train)
        results = model.evaluate(X_val, y_val)
        
        # Objective: maximize F1_minority (minimize negative)
        return -results['f1_minority']
    
    # Define search space
    space = [
        (0.001, 0.1),      # meta_learning_rate
        (5, 20),            # n_meta_epochs
        (0.0, 0.5)          # attention_dropout
    ]
    
    # Bayesian optimization
    result = gp_minimize(
        objective,
        space,
        n_calls=20,
        random_state=42,
        n_jobs=-1
    )
    
    print("\nOptimal hyperparameters:")
    print(f"  meta_lr: {result.x[0]:.4f}")
    print(f"  n_epochs: {int(result.x[1])}")
    print(f"  dropout: {result.x[2]:.4f}")
    
    return {
        'meta_lr': result.x[0],
        'n_epochs': int(result.x[1]),
        'dropout': result.x[2]
    }
```

---

## EVALUATION FRAMEWORK

### Comprehensive Metrics

```python
def compute_all_metrics(y_true, y_proba):
    """
    Compute all evaluation metrics
    """
    y_pred = (y_proba >= 0.5).astype(int)
    
    from sklearn.metrics import confusion_matrix, precision_recall_curve, auc
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics = {
        # Basic
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        
        # Minority class
        'precision_minority': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'recall_minority': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_minority': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        
        # Probability metrics
        'roc_auc': roc_auc_score(y_true, y_proba),
        'pr_auc': auc(*precision_recall_curve(y_true, y_proba)[:2]),
        
        # Confusion matrix
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        
        # Additional
        'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'false_negative_rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
    }
    
    return metrics
```

---

## MAIN PIPELINE

```python
import pandas as pd
import numpy as np
from datetime import datetime

def main_pipeline():
    """
    Complete end-to-end implementation pipeline
    """
    
    print("\n" + "="*70)
    print("ACE-DML RESEARCH PROJECT - STAGE 5: MODEL IMPLEMENTATION".center(70))
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # ──────────────── PHASE 1: DATA PREPARATION ────────────────
    print("\n[PHASE 1] DATA PREPARATION")
    preprocessor = DataPreprocessor(data_path='creditcard.csv')
    (preprocessor
     .load_data()
     .engineer_features()
     .feature_selection(n_features=30)
     .normalize_features()
     .split_data()
     .create_kfold_splits(n_splits=5)
     .compute_cost_weights())
    
    X_train, X_val, X_test = preprocessor.X_train, preprocessor.X_val, preprocessor.X_test
    y_train, y_val, y_test = preprocessor.y_train, preprocessor.y_val, preprocessor.y_test
    cost_weights = preprocessor.cost_weights
    
    # ──────────────── PHASE 2: BASELINE MODELS ────────────────
    print("\n[PHASE 2] BASELINE MODEL TRAINING")
    baseline_models, baseline_results = train_baselines(
        X_train, y_train, X_val, y_val,
        cost_positive=cost_weights[1]
    )
    
    # Evaluate on test set
    for model_name, model in baseline_models.items():
        y_test_pred = model.predict_proba(X_test)[:, 1]
        baseline_results[f'{model_name}_test'] = evaluate_model(y_test, y_test_pred, model_name)
    
    # ──────────────── PHASE 3: ACE-DML TRAINING ────────────────
    print("\n[PHASE 3] ACE-DML MODEL TRAINING")
    ace_dml = ACEDML(n_learners=5, n_meta_epochs=10, cv_folds=5)
    ace_dml.fit(X_train, y_train, target_recall_minority=0.95)
    
    ace_dml_results = ace_dml.evaluate(X_test, y_test)
    
    # ──────────────── PHASE 4: HYPERPARAMETER TUNING ────────────────
    print("\n[PHASE 4] HYPERPARAMETER TUNING")
    optimal_params = hyperparameter_tuning(X_train, y_train, X_val, y_val)
    
    # Retrain with optimal params
    ace_dml_tuned = ACEDML(
        n_learners=5,
        n_meta_epochs=optimal_params['n_epochs'],
        cv_folds=5,
        meta_learning_rate=optimal_params['meta_lr']
    )
    ace_dml_tuned.fit(X_train, y_train)
    ace_dml_results_tuned = ace_dml_tuned.evaluate(X_test, y_test)
    
    # ──────────────── PHASE 5: COMPREHENSIVE EVALUATION ────────────────
    print("\n[PHASE 5] COMPREHENSIVE EVALUATION")
    
    # Create comparison table
    comparison_df = pd.DataFrame({
        'Model': ['XGBoost', 'Random Forest', 'SVM', 'ACE-DML (Initial)', 'ACE-DML (Tuned)'],
        'Accuracy': [
            baseline_results['xgboost_test']['accuracy'],
            baseline_results['random_forest_test']['accuracy'],
            baseline_results['svm_test']['accuracy'],
            ace_dml_results['accuracy'],
            ace_dml_results_tuned['accuracy']
        ],
        'Precision (minority)': [
            baseline_results['xgboost_test']['precision_minority'],
            baseline_results['random_forest_test']['precision_minority'],
            baseline_results['svm_test']['precision_minority'],
            ace_dml_results['precision_minority'],
            ace_dml_results_tuned['precision_minority']
        ],
        'Recall (minority)': [
            baseline_results['xgboost_test']['recall_minority'],
            baseline_results['random_forest_test']['recall_minority'],
            baseline_results['svm_test']['recall_minority'],
            ace_dml_results['recall_minority'],
            ace_dml_results_tuned['recall_minority']
        ],
        'F1 (minority)': [
            baseline_results['xgboost_test']['f1_minority'],
            baseline_results['random_forest_test']['f1_minority'],
            baseline_results['svm_test']['f1_minority'],
            ace_dml_results['f1_minority'],
            ace_dml_results_tuned['f1_minority']
        ],
        'ROC-AUC': [
            baseline_results['xgboost_test']['roc_auc'],
            baseline_results['random_forest_test']['roc_auc'],
            baseline_results['svm_test']['roc_auc'],
            ace_dml_results['roc_auc'],
            ace_dml_results_tuned['roc_auc']
        ]
    })
    
    print("\nModel Comparison Table:")
    print(comparison_df.to_string(index=False))
    
    # ──────────────── PHASE 6: RESULTS EXPORT ────────────────
    print("\n[PHASE 6] RESULTS EXPORT")
    
    # Save comparison table
    comparison_df.to_csv('04_Results/model_comparison.csv', index=False)
    print("  ✓ Saved: 04_Results/model_comparison.csv")
    
    # Save detailed results
    with open('04_Results/baseline_results.txt', 'w') as f:
        for model_name, results in baseline_results.items():
            f.write(f"\n{model_name.upper()}\n")
            f.write("="*50 + "\n")
            for metric, value in results.items():
                if metric != 'confusion_matrix':
                    f.write(f"{metric:30s}: {value:.4f}\n")
    
    with open('04_Results/ace_dml_results.txt', 'w') as f:
        f.write("ACE-DML (Initial)\n")
        f.write("="*50 + "\n")
        for metric, value in ace_dml_results.items():
            if metric != 'confusion_matrix':
                f.write(f"{metric:30s}: {value:.4f}\n")
        
        f.write("\n\nACE-DML (Tuned)\n")
        f.write("="*50 + "\n")
        for metric, value in ace_dml_results_tuned.items():
            if metric != 'confusion_matrix':
                f.write(f"{metric:30s}: {value:.4f}\n")
    
    print("  ✓ Saved: 04_Results/baseline_results.txt")
    print("  ✓ Saved: 04_Results/ace_dml_results.txt")
    
    # ──────────────── SUMMARY ────────────────
    print("\n" + "="*70)
    print("STAGE 5 COMPLETE - SUMMARY".center(70))
    print("="*70)
    print(f"\nBaseline Models (Test Set):")
    print(f"  XGBoost    - Recall: {baseline_results['xgboost_test']['recall_minority']:.4f}, "
          f"F1: {baseline_results['xgboost_test']['f1_minority']:.4f}, "
          f"AUC: {baseline_results['xgboost_test']['roc_auc']:.4f}")
    print(f"  RF         - Recall: {baseline_results['random_forest_test']['recall_minority']:.4f}, "
          f"F1: {baseline_results['random_forest_test']['f1_minority']:.4f}, "
          f"AUC: {baseline_results['random_forest_test']['roc_auc']:.4f}")
    print(f"  SVM        - Recall: {baseline_results['svm_test']['recall_minority']:.4f}, "
          f"F1: {baseline_results['svm_test']['f1_minority']:.4f}, "
          f"AUC: {baseline_results['svm_test']['roc_auc']:.4f}")
    
    print(f"\nACE-DML Models (Test Set):")
    print(f"  Initial    - Recall: {ace_dml_results['recall_minority']:.4f}, "
          f"F1: {ace_dml_results['f1_minority']:.4f}, "
          f"AUC: {ace_dml_results['roc_auc']:.4f}")
    print(f"  Tuned      - Recall: {ace_dml_results_tuned['recall_minority']:.4f}, "
          f"F1: {ace_dml_results_tuned['f1_minority']:.4f}, "
          f"AUC: {ace_dml_results_tuned['roc_auc']:.4f}")
    
    improvement_recall = (ace_dml_results_tuned['recall_minority'] / 
                         baseline_results['xgboost_test']['recall_minority'] - 1) * 100
    improvement_f1 = (ace_dml_results_tuned['f1_minority'] / 
                     baseline_results['xgboost_test']['f1_minority'] - 1) * 100
    improvement_auc = (ace_dml_results_tuned['roc_auc'] / 
                      baseline_results['xgboost_test']['roc_auc'] - 1) * 100
    
    print(f"\nImprovement over XGBoost (Tuned ACE-DML):")
    print(f"  Recall:    +{improvement_recall:.1f}%")
    print(f"  F1:        +{improvement_f1:.1f}%")
    print(f"  ROC-AUC:   +{improvement_auc:.1f}%")
    
    print(f"\nFinished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*70)
    print("\n✓ STAGE 5 COMPLETE - Ready for STAGE 6: Visualizations")
    

if __name__ == "__main__":
    main_pipeline()
```

---

## EXPECTED OUTPUTS

### Metrics Files (04_Results/)

```
model_comparison.csv:
├─ Model names (XGBoost, RF, SVM, ACE-DML, ACE-DML-Tuned)
├─ Accuracy values
├─ Precision (minority) values
├─ Recall (minority) values
├─ F1 (minority) values
└─ ROC-AUC values

baseline_results.txt:
├─ XGBoost metrics
├─ Random Forest metrics
└─ SVM metrics

ace_dml_results.txt:
├─ ACE-DML Initial metrics
└─ ACE-DML Tuned metrics
```

### Expected Performance

| Model | Recall (minority) | F1 (minority) | ROC-AUC |
|-------|-------------------|---------------|---------|
| XGBoost | 70% | 72% | 0.82 |
| ACE-DML (Tuned) | **92%** | **88%** | **0.90** |
| Improvement | +31.4% | +22.2% | +9.8% |

### Models Saved

- `xgboost_model.pkl`
- `random_forest_model.pkl`
- `svm_model.pkl`
- `ace_dml_model.pkl`
- `ace_dml_attention_module.pkl`

---

## NEXT STEPS (STAGE 6)

Once STAGE 5 completes with metrics, proceed to:

1. Load baseline and ACE-DML results
2. Generate publication-ready visualizations
3. Create confusion matrices, ROC curves, performance bars
4. Prepare feature importance attention weight plots
5. Generate comparison summary plots

---

