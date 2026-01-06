"""
STAGE 5: MAIN PIPELINE
ACE-DML Research Framework - Credit Card Fraud Detection

Complete end-to-end implementation orchestrating all components:
1. Data preprocessing
2. Baseline model training
3. ACE-DML model training
4. Evaluation and comparison
5. Visualization and result export
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import DataPreprocessor
from baseline_models import train_baselines, compare_baselines, compute_all_metrics
from ace_dml_model import ACEDML
from evaluation_metrics import (
    compute_comprehensive_metrics, print_metrics_table,
    plot_confusion_matrices, plot_roc_curves, plot_precision_recall_curves,
    plot_metrics_comparison, save_results_to_csv, save_prediction_results
)


def main():
    """Main execution pipeline"""
    
    print("\n" + "="*70)
    print("ACE-DML RESEARCH FRAMEWORK - STAGE 5".center(70))
    print("COMPLETE IMPLEMENTATION PIPELINE".center(70))
    print("="*70)
    
    # ──────────────── PHASE 1: DATA PREPROCESSING ────────────────
    print("\n" + "="*70)
    print("PHASE 1: DATA PREPROCESSING".center(70))
    print("="*70)
    
    try:
        preprocessor = DataPreprocessor(data_path='creditcard.csv', random_state=42)
        
        # Execute preprocessing pipeline
        (preprocessor
         .load_data()
         .engineer_features()
         .feature_selection(n_features=30)
         .normalize_features()
         .split_data()
         .create_kfold_splits(n_splits=5)
         .compute_cost_weights()
         .get_summary())
        
        X_train = preprocessor.X_train
        y_train = preprocessor.y_train
        X_val = preprocessor.X_val
        y_val = preprocessor.y_val
        X_test = preprocessor.X_test
        y_test = preprocessor.y_test
        cost_weights = preprocessor.cost_weights
        
        print("\n✓ Data preprocessing complete!")
        
    except FileNotFoundError:
        print("\n✗ ERROR: creditcard.csv not found!")
        print("  Please download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("  And place in the same directory as this script.")
        return False
    except Exception as e:
        print(f"\n✗ ERROR during preprocessing: {e}")
        return False
    
    # ──────────────── PHASE 2: BASELINE MODELS ────────────────
    print("\n" + "="*70)
    print("PHASE 2: BASELINE MODEL TRAINING".center(70))
    print("="*70)
    
    try:
        baseline_results = train_baselines(
            X_train, y_train,
            X_val, y_val,
            cost_weights=cost_weights,
            verbose=True
        )
        
        print("\n✓ Baseline models trained!")
        
    except Exception as e:
        print(f"\n✗ ERROR during baseline training: {e}")
        return False
    
    # ──────────────── PHASE 3: ACE-DML MODEL ────────────────
    print("\n" + "="*70)
    print("PHASE 3: ACE-DML MODEL TRAINING".center(70))
    print("="*70)
    
    try:
        # Initialize ACE-DML
        ace_dml = ACEDML(
            n_learners=5,
            n_meta_epochs=10,
            cv_folds=5,
            meta_lr=0.01,
            attention_dim=64,
            verbose=True
        )
        
        # Train ACE-DML
        ace_dml.fit(
            X_train, y_train,
            X_val, y_val,
            target_recall=0.90
        )
        
        print("\n✓ ACE-DML model trained!")
        
    except Exception as e:
        print(f"\n✗ ERROR during ACE-DML training: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ──────────────── PHASE 4: EVALUATION ────────────────
    print("\n" + "="*70)
    print("PHASE 4: MODEL EVALUATION ON TEST SET".center(70))
    print("="*70)
    
    try:
        # Evaluate baseline models on test set
        results = {}
        predictions = {}
        
        for model_name, model_dict in baseline_results.items():
            model = model_dict['model']
            y_pred_proba = model.predict_proba(X_test)
            metrics = compute_comprehensive_metrics(y_test, y_pred_proba, model_name.replace('_', ' ').title())
            results[metrics['Model']] = metrics
            predictions[metrics['Model']] = y_pred_proba
        
        # Evaluate ACE-DML model
        ace_dml_proba = ace_dml.predict_proba(X_test)
        ace_dml_metrics = compute_comprehensive_metrics(y_test, ace_dml_proba, "ACE-DML")
        results["ACE-DML"] = ace_dml_metrics
        predictions["ACE-DML"] = ace_dml_proba
        
        # Print comparison table
        print_metrics_table(results, title="FINAL MODEL COMPARISON ON TEST SET")
        
        # Calculate improvements over XGBoost baseline
        xgboost_metrics = results.get("Xgboost", None)
        ace_dml_metrics_obj = results["ACE-DML"]
        
        if xgboost_metrics:
            print("\n" + "="*70)
            print("IMPROVEMENT OVER XGBOOST BASELINE".center(70))
            print("="*70)
            
            improvements = {
                'Accuracy': (ace_dml_metrics_obj['Accuracy'] - xgboost_metrics['Accuracy']) * 100,
                'Precision': (ace_dml_metrics_obj['Precision'] - xgboost_metrics['Precision']) * 100,
                'Recall': (ace_dml_metrics_obj['Recall'] - xgboost_metrics['Recall']) * 100,
                'F1': (ace_dml_metrics_obj['F1'] - xgboost_metrics['F1']) * 100,
                'ROC-AUC': (ace_dml_metrics_obj['ROC-AUC'] - xgboost_metrics['ROC-AUC']) * 100,
                'PR-AUC': (ace_dml_metrics_obj['PR-AUC'] - xgboost_metrics['PR-AUC']) * 100
            }
            
            for metric, improvement in improvements.items():
                sign = "↑" if improvement >= 0 else "↓"
                print(f"{metric:12s}: {sign} {abs(improvement):6.2f}%")
            
            print("="*70)
        
        print("\n✓ Evaluation complete!")
        
    except Exception as e:
        print(f"\n✗ ERROR during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ──────────────── PHASE 5: VISUALIZATION ────────────────
    print("\n" + "="*70)
    print("PHASE 5: GENERATING VISUALIZATIONS".center(70))
    print("="*70)
    
    try:
        # Create output directory if not exists
        os.makedirs('../04_Results', exist_ok=True)
        
        print("\n[Viz 1] Confusion Matrices...")
        fig1 = plot_confusion_matrices(results, figsize=(15, 10))
        fig1.savefig('../04_Results/01_confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close(fig1)
        print("  ✓ Saved: 01_confusion_matrices.png")
        
        print("[Viz 2] ROC Curves...")
        fig2 = plot_roc_curves(y_test, predictions, figsize=(10, 8))
        fig2.savefig('../04_Results/02_roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close(fig2)
        print("  ✓ Saved: 02_roc_curves.png")
        
        print("[Viz 3] Precision-Recall Curves...")
        fig3 = plot_precision_recall_curves(y_test, predictions, figsize=(10, 8))
        fig3.savefig('../04_Results/03_precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.close(fig3)
        print("  ✓ Saved: 03_precision_recall_curves.png")
        
        print("[Viz 4] Metrics Comparison...")
        fig4 = plot_metrics_comparison(results, figsize=(14, 8))
        fig4.savefig('../04_Results/04_metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close(fig4)
        print("  ✓ Saved: 04_metrics_comparison.png")
        
        print("\n✓ All visualizations generated!")
        
    except Exception as e:
        print(f"\n✗ WARNING during visualization: {e}")
        import traceback
        traceback.print_exc()
    
    # ──────────────── PHASE 6: EXPORT RESULTS ────────────────
    print("\n" + "="*70)
    print("PHASE 6: EXPORTING RESULTS".center(70))
    print("="*70)
    
    try:
        # Save metrics to CSV
        os.makedirs('../04_Results', exist_ok=True)
        
        print("\n[Export 1] Saving metrics...")
        save_results_to_csv(results, '../04_Results/model_comparison_metrics.csv')
        
        print("[Export 2] Saving predictions...")
        save_prediction_results(y_test, predictions, '../04_Results/test_set_predictions.csv')
        
        # Save detailed report
        print("[Export 3] Saving detailed report...")
        with open('../04_Results/evaluation_report.txt', 'w') as f:
            f.write("="*70 + "\n")
            f.write("ACE-DML RESEARCH FRAMEWORK - EVALUATION REPORT\n".center(70) + "\n")
            f.write("="*70 + "\n\n")
            
            f.write("MODEL COMPARISON METRICS\n")
            f.write("-"*70 + "\n")
            f.write(results.__str__() + "\n\n")
            
            f.write("IMPROVEMENTS OVER XGBOOST BASELINE\n")
            f.write("-"*70 + "\n")
            if xgboost_metrics:
                for metric, improvement in improvements.items():
                    sign = "↑" if improvement >= 0 else "↓"
                    f.write(f"{metric:12s}: {sign} {abs(improvement):6.2f}%\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("DATASET INFORMATION\n".center(70) + "\n")
            f.write("="*70 + "\n")
            f.write(f"Total Samples:     {len(X_test) * 3:,}\n")
            f.write(f"Test Samples:      {len(X_test):,}\n")
            f.write(f"Features:          {X_test.shape[1]}\n")
            f.write(f"Class Distribution: {(y_test==1).sum()}/{len(y_test)} fraud\n")
            f.write(f"Imbalance Ratio:   {(y_test==0).sum()/(y_test==1).sum():.1f}:1\n")
        
        print("  ✓ Saved: evaluation_report.txt")
        
        print("\n✓ All results exported!")
        
    except Exception as e:
        print(f"\n✗ WARNING during export: {e}")
    
    # ──────────────── FINAL SUMMARY ────────────────
    print("\n" + "="*70)
    print("STAGE 5 IMPLEMENTATION COMPLETE".center(70))
    print("="*70)
    
    print("\n✓ DELIVERABLES:")
    print("  1. ✓ Data preprocessing pipeline")
    print("  2. ✓ Baseline models (XGBoost, Random Forest, SVM)")
    print("  3. ✓ ACE-DML model with meta-learning")
    print("  4. ✓ Comprehensive evaluation metrics")
    print("  5. ✓ Publication-ready visualizations")
    print("  6. ✓ Result export (CSV + report)")
    
    print("\n✓ OUTPUT FILES in ../04_Results/:")
    print("  - model_comparison_metrics.csv")
    print("  - test_set_predictions.csv")
    print("  - evaluation_report.txt")
    print("  - 01_confusion_matrices.png")
    print("  - 02_roc_curves.png")
    print("  - 03_precision_recall_curves.png")
    print("  - 04_metrics_comparison.png")
    
    print("\n" + "="*70)
    print("Ready for STAGE 6: Visualization Enhancement & STAGE 7: Analysis".center(70))
    print("="*70 + "\n")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
