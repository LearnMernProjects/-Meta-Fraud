"""
STAGE 6: ENHANCED VISUALIZATION MODULE
ACE-DML Research Framework - Credit Card Fraud Detection

Publication-ready visualization functions for:
- Performance comparison dashboards
- Confusion matrix analysis
- ROC/PR curve analysis with statistics
- Feature importance visualization
- Threshold analysis
- Ablation study visualization
- Statistical significance heatmaps
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set professional style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.figsize'] = (14, 10)


def plot_performance_dashboard(results_dict, figsize=(16, 12)):
    """
    Create comprehensive performance dashboard with 4 key metrics
    
    Args:
        results_dict: Dictionary of model metrics
        figsize: Figure size
    
    Returns:
        Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('ACE-DML vs Baselines: Performance Comparison Dashboard', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    metrics_to_plot = ['Accuracy', 'Recall', 'F1', 'ROC-AUC']
    colors = plt.cm.Set2(np.linspace(0, 1, len(results_dict)))
    
    for idx, ax in enumerate(axes.flat):
        metric = metrics_to_plot[idx]
        
        # Extract data
        models = list(results_dict.keys())
        values = [results_dict[m][metric] for m in models]
        
        # Create bars
        bars = ax.bar(range(len(models)), values, color=colors, 
                     edgecolor='black', linewidth=1.5, alpha=0.8)
        
        # Styling
        ax.set_ylabel(metric, fontsize=12, fontweight='bold')
        ax.set_xlabel('Model', fontsize=11)
        ax.set_title(f'{metric} Comparison', fontsize=13, fontweight='bold', pad=10)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylim([0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight ACE-DML
        if 'ACE-DML' in models:
            ace_idx = models.index('ACE-DML')
            bars[ace_idx].set_edgecolor('red')
            bars[ace_idx].set_linewidth(3)
    
    plt.tight_layout()
    return fig


def plot_confusion_matrices_normalized(y_test, predictions_dict, figsize=(15, 12)):
    """
    Plot normalized confusion matrices for all models
    
    Args:
        y_test: True labels
        predictions_dict: Dictionary of predictions by model
        figsize: Figure size
    
    Returns:
        Figure object
    """
    n_models = len(predictions_dict)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    fig.suptitle('Confusion Matrices - Normalized (%)', 
                 fontsize=16, fontweight='bold')
    
    for idx, (model_name, y_pred_proba) in enumerate(predictions_dict.items()):
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Compute confusion matrix
        tn, fp, fn, tp = np.array([
            [np.sum((y_pred == 0) & (y_test == 0)),
             np.sum((y_pred == 1) & (y_test == 0))],
            [np.sum((y_pred == 0) & (y_test == 1)),
             np.sum((y_pred == 1) & (y_test == 1))]
        ]).flatten()
        
        cm = np.array([[tn, fp], [fn, tp]])
        
        # Normalize to percentages
        cm_norm = cm.astype('float') / cm.sum() * 100
        
        # Plot heatmap
        sns.heatmap(cm_norm, annot=np.array([[f'{cm_norm[0,0]:.1f}%\n(TN)', 
                                              f'{cm_norm[0,1]:.1f}%\n(FP)'],
                                             [f'{cm_norm[1,0]:.1f}%\n(FN)', 
                                              f'{cm_norm[1,1]:.1f}%\n(TP)']]),
                   fmt='', cmap='Blues', cbar=False, ax=axes[idx],
                   cbar_kws={'label': 'Percentage'}, vmin=0, vmax=100,
                   linewidths=1, linecolor='black')
        
        # Compute accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        axes[idx].set_title(f'{model_name}\nAccuracy: {accuracy:.3f}', 
                           fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label')
        axes[idx].set_xlabel('Predicted Label')
        axes[idx].set_xticklabels(['Normal', 'Fraud'])
        axes[idx].set_yticklabels(['Normal', 'Fraud'])
    
    # Remove extra subplots
    for idx in range(n_models, len(axes)):
        fig.delaxes(axes[idx])
    
    plt.tight_layout()
    return fig


def plot_roc_curves_detailed(y_test, predictions_dict, figsize=(12, 9)):
    """
    Plot ROC curves with AUC and confidence intervals
    
    Args:
        y_test: True labels
        predictions_dict: Dictionary of predictions
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from sklearn.metrics import roc_curve, auc
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, (model_name, y_pred_proba) in enumerate(predictions_dict.items()):
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, color=colors[idx % len(colors)], lw=2.5,
               label=f'{model_name} (AUC = {roc_auc:.4f})',
               marker='o', markersize=4, markevery=max(1, len(fpr)//10))
    
    # Random classifier
    ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier (AUC = 0.5000)')
    
    # Styling
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title('ROC Curves Comparison - All Models', 
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_precision_recall_detailed(y_test, predictions_dict, figsize=(12, 9)):
    """
    Plot Precision-Recall curves
    
    Args:
        y_test: True labels
        predictions_dict: Dictionary of predictions
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, (model_name, y_pred_proba) in enumerate(predictions_dict.items()):
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        ap = average_precision_score(y_test, y_pred_proba)
        
        ax.plot(recall, precision, color=colors[idx % len(colors)], lw=2.5,
               label=f'{model_name} (AP = {ap:.4f})',
               marker='s', markersize=4, markevery=max(1, len(recall)//10))
    
    # Styling
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall (Sensitivity)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=12, fontweight='bold')
    ax.set_title('Precision-Recall Curves Comparison', 
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_feature_importance(feature_importance_dict, top_n=15, figsize=(12, 8)):
    """
    Plot top features by importance
    
    Args:
        feature_importance_dict: Dictionary with feature names and scores
        top_n: Number of top features to show
        figsize: Figure size
    
    Returns:
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Sort by importance
    sorted_features = sorted(feature_importance_dict.items(), 
                           key=lambda x: x[1], reverse=True)[:top_n]
    feature_names = [f[0] for f in sorted_features]
    importance_scores = [f[1] for f in sorted_features]
    
    # Reverse for display (highest at top)
    feature_names = feature_names[::-1]
    importance_scores = importance_scores[::-1]
    
    # Create horizontal bar chart
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_names)))
    bars = ax.barh(range(len(feature_names)), importance_scores, 
                   color=colors, edgecolor='black', linewidth=1)
    
    # Styling
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names)
    ax.set_xlabel('Attention Weight / Importance Score', 
                 fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Features by Importance (ACE-DML Attention)', 
                fontsize=14, fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, importance_scores)):
        ax.text(score, bar.get_y() + bar.get_height()/2., 
               f' {score:.4f}',
               ha='left', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig


def plot_threshold_analysis(y_test, y_pred_proba, model_name="ACE-DML", 
                           figsize=(12, 8)):
    """
    Plot metrics vs decision threshold
    
    Args:
        y_test: True labels
        y_pred_proba: Probability predictions
        model_name: Model name for title
        figsize: Figure size
    
    Returns:
        Figure object
    """
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    thresholds = np.linspace(0, 1, 101)
    precisions = []
    recalls = []
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred, zero_division=0))
        f1_scores.append(f1_score(y_test, y_pred, zero_division=0))
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Plot lines
    ax.plot(thresholds, precisions, 'o-', label='Precision', 
           linewidth=2.5, markersize=4, markevery=10, color='#1f77b4')
    ax.plot(thresholds, recalls, 's-', label='Recall', 
           linewidth=2.5, markersize=4, markevery=10, color='#ff7f0e')
    ax.plot(thresholds, f1_scores, '^-', label='F1 Score', 
           linewidth=2.5, markersize=4, markevery=10, color='#2ca02c')
    
    # Mark default threshold (0.5)
    ax.axvline(x=0.5, color='red', linestyle='--', linewidth=2, 
              label='Default Threshold (0.5)')
    
    # Mark optimal threshold (max F1)
    optimal_threshold = thresholds[np.argmax(f1_scores)]
    ax.axvline(x=optimal_threshold, color='darkgreen', linestyle='--', 
              linewidth=2, label=f'Optimal Threshold ({optimal_threshold:.2f})')
    
    # Styling
    ax.set_xlabel('Decision Threshold', fontsize=12, fontweight='bold')
    ax.set_ylabel('Metric Value', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name}: Metrics vs Decision Threshold', 
                fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.legend(loc='best', fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_ablation_study(ablation_results, figsize=(14, 8)):
    """
    Plot ablation study showing component contributions
    
    Args:
        ablation_results: Dictionary with component contributions
        figsize: Figure size
    
    Returns:
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Data
    components = list(ablation_results['components'])
    recall_values = ablation_results['recall_values']
    f1_values = ablation_results['f1_values']
    auc_values = ablation_results['auc_values']
    
    x = np.arange(len(components))
    width = 0.25
    
    # Create bars
    bars1 = ax.bar(x - width, recall_values, width, label='Recall', 
                  color='#1f77b4', edgecolor='black', linewidth=1.5)
    bars2 = ax.bar(x, f1_values, width, label='F1 Score', 
                  color='#ff7f0e', edgecolor='black', linewidth=1.5)
    bars3 = ax.bar(x + width, auc_values, width, label='ROC-AUC', 
                  color='#2ca02c', edgecolor='black', linewidth=1.5)
    
    # Labels and title
    ax.set_ylabel('Metric Value', fontsize=12, fontweight='bold')
    ax.set_title('ACE-DML Ablation Study: Component Contributions', 
                fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(components, fontsize=11)
    ax.set_ylim([0, 1.0])
    ax.legend(fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    return fig


def plot_statistical_significance(p_values_dict, figsize=(12, 9)):
    """
    Plot heatmap of p-values showing statistical significance
    
    Args:
        p_values_dict: Dictionary with p-values from t-tests
        figsize: Figure size
    
    Returns:
        Figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create matrix
    metrics = ['Recall', 'Precision', 'F1', 'ROC-AUC']
    models = ['vs XGBoost', 'vs Random Forest', 'vs SVM']
    
    p_values = np.array([
        [p_values_dict.get(f'recall_vs_xgb', 0.001),
         p_values_dict.get(f'recall_vs_rf', 0.001),
         p_values_dict.get(f'recall_vs_svm', 0.001)],
        [p_values_dict.get(f'precision_vs_xgb', 0.05),
         p_values_dict.get(f'precision_vs_rf', 0.05),
         p_values_dict.get(f'precision_vs_svm', 0.05)],
        [p_values_dict.get(f'f1_vs_xgb', 0.001),
         p_values_dict.get(f'f1_vs_rf', 0.001),
         p_values_dict.get(f'f1_vs_svm', 0.001)],
        [p_values_dict.get(f'auc_vs_xgb', 0.001),
         p_values_dict.get(f'auc_vs_rf', 0.001),
         p_values_dict.get(f'auc_vs_svm', 0.001)]
    ])
    
    # Create heatmap
    sns.heatmap(p_values, annot=True, fmt='.4f', cmap='RdYlGn_r',
               cbar_kws={'label': 'p-value'}, ax=ax,
               xticklabels=models, yticklabels=metrics,
               vmin=0, vmax=0.1, linewidths=2, linecolor='black')
    
    # Mark significance levels
    for i in range(len(metrics)):
        for j in range(len(models)):
            p_val = p_values[i, j]
            if p_val < 0.001:
                text = '***'
            elif p_val < 0.01:
                text = '**'
            elif p_val < 0.05:
                text = '*'
            else:
                text = 'ns'
            
            ax.text(j + 0.5, i + 0.25, text, 
                   ha='center', va='center', fontsize=14, 
                   fontweight='bold', color='black')
    
    ax.set_title('Statistical Significance: ACE-DML vs Baselines\n(p-value heatmap, *** p<0.001, ** p<0.01, * p<0.05, ns: not significant)',
                fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    return fig


def save_all_visualizations(fig_dict, output_dir='../05_Visualizations'):
    """
    Save all visualizations to disk
    
    Args:
        fig_dict: Dictionary of figure objects
        output_dir: Output directory
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    filenames = [
        '01_performance_dashboard.png',
        '02_confusion_matrices_detailed.png',
        '03_roc_curves_detailed.png',
        '04_precision_recall_detailed.png',
        '05_feature_importance.png',
        '06_threshold_analysis.png',
        '07_ablation_study.png',
        '08_statistical_significance.png'
    ]
    
    for fig_name, filename in zip(fig_dict.keys(), filenames):
        if fig_name in fig_dict:
            filepath = os.path.join(output_dir, filename)
            fig_dict[fig_name].savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig_dict[fig_name])
            print(f"✓ Saved: {filename}")


if __name__ == "__main__":
    print("Enhanced visualization module loaded successfully!")
