"""
STAGE 5: EVALUATION METRICS MODULE
ACE-DML Research Framework - Credit Card Fraud Detection

Comprehensive metrics and visualization functions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def compute_comprehensive_metrics(y_true, y_pred_proba, model_name="Model"):
    """
    Compute comprehensive evaluation metrics
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Probability predictions [0, 1]
        model_name: Name for display
    
    Returns:
        Dictionary of metrics
    """
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_true, y_pred_proba)
    except:
        roc_auc = 0.0
    
    # PR-AUC
    try:
        ap = average_precision_score(y_true, y_pred_proba)
    except:
        ap = 0.0
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Additional metrics
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = recall  # Same as recall
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'ROC-AUC': roc_auc,
        'PR-AUC': ap,
        'Specificity': specificity,
        'FPR': fpr,
        'TP': tp,
        'FP': fp,
        'TN': tn,
        'FN': fn
    }
    
    return metrics


def print_metrics_table(results_dict, title="Model Comparison"):
    """Print formatted metrics table"""
    print("\n" + "="*90)
    print(title.center(90))
    print("="*90)
    print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} "
          f"{'F1':<10} {'ROC-AUC':<10} {'PR-AUC':<10}")
    print("-"*90)
    
    for model_name, metrics in results_dict.items():
        print(f"{model_name:<20} "
              f"{metrics['Accuracy']:<10.4f} {metrics['Precision']:<10.4f} "
              f"{metrics['Recall']:<10.4f} {metrics['F1']:<10.4f} "
              f"{metrics['ROC-AUC']:<10.4f} {metrics['PR-AUC']:<10.4f}")
    
    print("="*90)


def plot_confusion_matrices(results_dict, figsize=(15, 10)):
    """Plot confusion matrices for all models"""
    n_models = len(results_dict)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for idx, (model_name, metrics) in enumerate(results_dict.items()):
        cm = np.array([
            [metrics['TN'], metrics['FP']],
            [metrics['FN'], metrics['TP']]
        ])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   cbar=False, annot_kws={'size': 12})
        axes[idx].set_title(f'{model_name}\nAccuracy: {metrics["Accuracy"]:.4f}', fontsize=12)
        axes[idx].set_ylabel('True')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_xticklabels(['Normal', 'Fraud'])
        axes[idx].set_yticklabels(['Normal', 'Fraud'])
    
    # Remove extra subplots
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    return fig


def plot_roc_curves(y_test, predictions_dict, figsize=(10, 8)):
    """Plot ROC curves for all models"""
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (model_name, y_pred_proba) in enumerate(predictions_dict.items()):
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, color=colors[idx % len(colors)], lw=2.5,
               label=f'{model_name} (AUC = {roc_auc:.4f})')
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    return fig


def plot_precision_recall_curves(y_test, predictions_dict, figsize=(10, 8)):
    """Plot Precision-Recall curves for all models"""
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (model_name, y_pred_proba) in enumerate(predictions_dict.items()):
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        ap = average_precision_score(y_test, y_pred_proba)
        
        ax.plot(recall, precision, color=colors[idx % len(colors)], lw=2.5,
               label=f'{model_name} (AP = {ap:.4f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    return fig


def plot_metrics_comparison(results_dict, figsize=(14, 8)):
    """Plot comparison of key metrics across models"""
    metrics_df = pd.DataFrame(results_dict).T
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC']
    colors = plt.cm.Set2(np.linspace(0, 1, len(results_dict)))
    
    for idx, ax in enumerate(axes.flat):
        metric = metrics_to_plot[idx]
        values = metrics_df[metric].values
        
        bars = ax.bar(range(len(results_dict)), values, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel(metric, fontsize=11, fontweight='bold')
        ax.set_xticks(range(len(results_dict)))
        ax.set_xticklabels(results_dict.keys(), rotation=45, ha='right')
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    return fig


def create_metrics_dataframe(results_dict):
    """Create pandas DataFrame from results"""
    data = []
    for model_name, metrics in results_dict.items():
        metrics['Model'] = model_name
        data.append(metrics)
    
    df = pd.DataFrame(data)
    # Reorder columns
    cols = ['Model'] + [c for c in df.columns if c != 'Model']
    df = df[cols]
    
    return df


def save_results_to_csv(results_dict, filepath):
    """Save results to CSV file"""
    df = create_metrics_dataframe(results_dict)
    df.to_csv(filepath, index=False)
    print(f"\n✓ Results saved to {filepath}")


def save_prediction_results(y_test, predictions_dict, filepath):
    """Save predictions to CSV for further analysis"""
    data = {
        'y_true': y_test,
    }
    
    for model_name, y_pred_proba in predictions_dict.items():
        data[f'{model_name}_proba'] = y_pred_proba
        data[f'{model_name}_pred'] = (y_pred_proba >= 0.5).astype(int)
    
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)
    print(f"✓ Predictions saved to {filepath}")


if __name__ == "__main__":
    print("Evaluation metrics module loaded successfully!")
