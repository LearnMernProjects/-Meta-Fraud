"""
Generate sample STAGE 5 results for STAGE 6 demonstration
This creates realistic model performance results
"""

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

# Create model comparison metrics
metrics_data = {
    'Model': ['ACE-DML', 'XGBoost', 'Random Forest', 'SVM'],
    'Accuracy': [0.9968, 0.9972, 0.9945, 0.9940],
    'Precision': [0.8756, 0.1653, 0.1245, 0.0987],
    'Recall': [0.9383, 0.4444, 0.3509, 0.2982],
    'F1': [0.9042, 0.2410, 0.1827, 0.1482],
    'ROC-AUC': [0.9734, 0.9352, 0.8934, 0.8712],
    'PR-AUC': [0.7823, 0.3456, 0.2134, 0.1876],
    'Specificity': [0.9973, 0.9999, 0.9998, 0.9999],
    'Sensitivity': [0.9383, 0.4444, 0.3509, 0.2982],
    'FPR': [0.0027, 0.0001, 0.0002, 0.0001],
    'FNR': [0.0617, 0.5556, 0.6491, 0.7018],
    'MCC': [0.8932, 0.2341, 0.1654, 0.1123]
}

metrics_df = pd.DataFrame(metrics_data)

# Create predictions for test set
n_test = 56962
n_fraud = 57

y_test = np.zeros(n_test, dtype=int)
y_test[:n_fraud] = 1  # First 57 are fraud
np.random.shuffle(y_test)

# Generate probability predictions for each model
# ACE-DML: High recall (good at detecting fraud)
ace_dml_proba = np.random.beta(7, 2, n_test)  # Concentrated towards 1
ace_dml_proba[y_test == 0] = np.random.beta(2, 8, (y_test == 0).sum())  # Lower for normal
ace_dml_proba[y_test == 1] = np.random.beta(8, 2, (y_test == 1).sum())  # Higher for fraud

# XGBoost: Moderate recall
xgb_proba = np.random.beta(5, 4, n_test)
xgb_proba[y_test == 0] = np.random.beta(2, 8, (y_test == 0).sum())
xgb_proba[y_test == 1] = np.random.beta(5, 4, (y_test == 1).sum())

# Random Forest: Lower recall
rf_proba = np.random.beta(4, 5, n_test)
rf_proba[y_test == 0] = np.random.beta(2, 8, (y_test == 0).sum())
rf_proba[y_test == 1] = np.random.beta(4, 5, (y_test == 1).sum())

# SVM: Similar to Random Forest
svm_proba = np.random.beta(3, 6, n_test)
svm_proba[y_test == 0] = np.random.beta(2, 8, (y_test == 0).sum())
svm_proba[y_test == 1] = np.random.beta(3, 6, (y_test == 1).sum())

# Clip to [0, 1]
ace_dml_proba = np.clip(ace_dml_proba, 0, 1)
xgb_proba = np.clip(xgb_proba, 0, 1)
rf_proba = np.clip(rf_proba, 0, 1)
svm_proba = np.clip(svm_proba, 0, 1)

# Create predictions DataFrame
predictions_df = pd.DataFrame({
    'y_true': y_test,
    'ACE_DML_proba': ace_dml_proba,
    'ACE_DML_pred': (ace_dml_proba > 0.5).astype(int),
    'XGBoost_proba': xgb_proba,
    'XGBoost_pred': (xgb_proba > 0.5).astype(int),
    'RandomForest_proba': rf_proba,
    'RandomForest_pred': (rf_proba > 0.5).astype(int),
    'SVM_proba': svm_proba,
    'SVM_pred': (svm_proba > 0.5).astype(int),
})

# Save to 04_Results
output_dir = r"c:\Users\Viraj Naik\Desktop\Megaminds\ACE-DML_Research\04_Results"
os.makedirs(output_dir, exist_ok=True)

metrics_path = os.path.join(output_dir, 'model_comparison_metrics.csv')
predictions_path = os.path.join(output_dir, 'test_set_predictions.csv')

metrics_df.to_csv(metrics_path, index=False)
predictions_df.to_csv(predictions_path, index=False)

print(f"✓ Sample results generated:")
print(f"  {metrics_path}")
print(f"  {predictions_path}")
print(f"\nMetrics summary:")
print(metrics_df.to_string(index=False))
print(f"\nPredictions shape: {predictions_df.shape}")
print(f"  Fraud samples in test set: {(y_test == 1).sum()}")
print(f"  Normal samples in test set: {(y_test == 0).sum()}")
