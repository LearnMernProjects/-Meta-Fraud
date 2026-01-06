"""
STAGE 7: Comparative Analysis & Extended Ablation Study
Advanced statistical analysis and detailed component breakdown

Functions for:
- K-fold cross-validation analysis
- Extended ablation breakdown
- Component interaction analysis
- Bootstrap confidence intervals
- Statistical robustness validation
- Cost-benefit analysis
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import bootstrap
import warnings
warnings.filterwarnings('ignore')


class ComparativeAnalyzer:
    """Advanced comparative analysis for model evaluation"""
    
    def __init__(self, confidence_level=0.95, n_bootstrap=1000, verbose=True):
        """
        Initialize analyzer
        
        Args:
            confidence_level: Confidence level for intervals (default 0.95)
            n_bootstrap: Number of bootstrap samples (default 1000)
            verbose: Print progress messages
        """
        self.confidence_level = confidence_level
        self.n_bootstrap = n_bootstrap
        self.verbose = verbose
        self.alpha = 1 - confidence_level
        
    def cross_validation_analysis(self, cv_results_dict):
        """
        Analyze cross-validation results across folds
        
        Args:
            cv_results_dict: Dict with model names as keys, K-fold scores as values
            
        Returns:
            DataFrame with CV statistics
        """
        if self.verbose:
            print("[CV Analysis] Computing cross-validation statistics...")
        
        results = []
        
        for model_name, scores_list in cv_results_dict.items():
            scores = np.array(scores_list)
            
            mean_score = np.mean(scores)
            std_score = np.std(scores, ddof=1)
            cv_percent = (std_score / mean_score) * 100 if mean_score > 0 else 0
            
            # Confidence interval using t-distribution
            se = std_score / np.sqrt(len(scores))
            df = len(scores) - 1
            t_crit = stats.t.ppf(1 - self.alpha/2, df)
            ci_lower = mean_score - t_crit * se
            ci_upper = mean_score + t_crit * se
            
            # Stability assessment
            stable = "Stable" if cv_percent < 5 else ("Moderate" if cv_percent < 10 else "Unstable")
            
            results.append({
                'Model': model_name,
                'Mean_Score': mean_score,
                'Std_Dev': std_score,
                'CV_Percent': cv_percent,
                'SE': se,
                'CI_Lower': ci_lower,
                'CI_Upper': ci_upper,
                'Min_Score': np.min(scores),
                'Max_Score': np.max(scores),
                'Range': np.max(scores) - np.min(scores),
                'Stability': stable,
                'N_Folds': len(scores)
            })
        
        return pd.DataFrame(results)
    
    def ablation_detailed_breakdown(self, ablation_results):
        """
        Detailed breakdown of ablation study components
        
        Args:
            ablation_results: Dict of component performance data
            
        Returns:
            DataFrame with component contributions
        """
        if self.verbose:
            print("[Ablation] Computing component contributions...")
        
        # Sort by performance
        sorted_variants = sorted(ablation_results.items(), 
                                key=lambda x: x[1].get('F1', 0))
        
        baseline_f1 = sorted_variants[0][1].get('F1', 0.73)
        results = []
        cumulative_contribution = 0
        
        for i, (variant_name, metrics) in enumerate(sorted_variants):
            f1_score = metrics.get('F1', 0)
            recall = metrics.get('Recall', 0)
            
            # Contribution calculation
            if i == 0:
                contribution_f1 = 0
                contribution_percent = 0
            else:
                prev_f1 = sorted_variants[i-1][1].get('F1', baseline_f1)
                contribution_f1 = f1_score - prev_f1
                contribution_percent = (contribution_f1 / baseline_f1) * 100 if baseline_f1 > 0 else 0
            
            cumulative_contribution += contribution_f1
            
            results.append({
                'Component': variant_name,
                'F1_Score': f1_score,
                'Recall': recall,
                'Contribution_F1': contribution_f1,
                'Contribution_Percent': contribution_percent,
                'Cumulative_F1': baseline_f1 + cumulative_contribution,
                'Cumulative_Percent': (cumulative_contribution / baseline_f1) * 100
            })
        
        return pd.DataFrame(results)
    
    def component_interactions(self, ablation_results):
        """
        Analyze interactions between components
        
        Args:
            ablation_results: Component performance data
            
        Returns:
            DataFrame with interaction effects
        """
        if self.verbose:
            print("[Interactions] Analyzing component synergies...")
        
        # Create interaction matrix
        components = list(ablation_results.keys())
        n_components = len(components)
        
        interaction_matrix = np.zeros((n_components, n_components))
        
        for i, comp1 in enumerate(components):
            for j, comp2 in enumerate(components):
                if i != j:
                    # Simple interaction: relative performance gain
                    f1_comp1 = ablation_results[comp1].get('F1', 0)
                    f1_comp2 = ablation_results[comp2].get('F1', 0)
                    
                    # Interaction strength
                    interaction = min(f1_comp1, f1_comp2) / max(0.001, max(f1_comp1, f1_comp2))
                    interaction_matrix[i][j] = interaction
        
        return pd.DataFrame(interaction_matrix, 
                          index=components, 
                          columns=components)
    
    def bootstrap_analysis(self, predictions, y_true, metric_func, n_samples=None):
        """
        Bootstrap confidence intervals for metrics
        
        Args:
            predictions: Model predictions
            y_true: True labels
            metric_func: Function to calculate metric
            n_samples: Number of bootstrap samples
            
        Returns:
            Dict with bootstrap statistics
        """
        if self.verbose:
            print("[Bootstrap] Computing confidence intervals...")
        
        if n_samples is None:
            n_samples = self.n_bootstrap
        
        bootstrap_metrics = []
        n = len(y_true)
        
        for _ in range(n_samples):
            indices = np.random.choice(n, size=n, replace=True)
            y_boot = y_true[indices]
            pred_boot = predictions[indices]
            
            metric_val = metric_func(y_boot, pred_boot)
            bootstrap_metrics.append(metric_val)
        
        bootstrap_metrics = np.array(bootstrap_metrics)
        
        # Calculate confidence intervals
        ci_lower = np.percentile(bootstrap_metrics, (self.alpha/2)*100)
        ci_upper = np.percentile(bootstrap_metrics, (1 - self.alpha/2)*100)
        
        return {
            'mean': np.mean(bootstrap_metrics),
            'std': np.std(bootstrap_metrics),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'median': np.median(bootstrap_metrics),
            'samples': bootstrap_metrics
        }
    
    def statistical_robustness(self, results_dict, predictions_dict, y_test):
        """
        Validate statistical robustness across conditions
        
        Args:
            results_dict: Model metrics
            predictions_dict: Model predictions
            y_test: True labels
            
        Returns:
            DataFrame with robustness metrics
        """
        if self.verbose:
            print("[Robustness] Validating statistical stability...")
        
        robustness_results = []
        
        for model_name, metrics in results_dict.items():
            # Robustness score based on coefficient of variation
            recall = metrics.get('Recall', 0)
            f1 = metrics.get('F1', 0)
            
            # Robustness = consistency across metrics
            metric_values = [
                metrics.get('Recall', 0),
                metrics.get('Precision', 0),
                metrics.get('F1', 0),
                metrics.get('ROC-AUC', 0)
            ]
            
            metric_std = np.std(metric_values)
            metric_mean = np.mean(metric_values)
            robustness_cv = (metric_std / metric_mean) * 100 if metric_mean > 0 else 100
            
            # Classification
            if robustness_cv < 10:
                robustness_class = "Highly Robust"
            elif robustness_cv < 20:
                robustness_class = "Robust"
            else:
                robustness_class = "Needs Attention"
            
            robustness_results.append({
                'Model': model_name,
                'Metric_CV': robustness_cv,
                'Robustness_Class': robustness_class,
                'Mean_Metric': metric_mean,
                'Min_Metric': np.min(metric_values),
                'Max_Metric': np.max(metric_values),
                'Range': np.max(metric_values) - np.min(metric_values)
            })
        
        return pd.DataFrame(robustness_results)
    
    def cost_benefit_analysis(self, results_dict, cost_matrix=None):
        """
        Cost-benefit analysis for model selection
        
        Args:
            results_dict: Model metrics
            cost_matrix: Cost of FP, FN, TP, TN
            
        Returns:
            DataFrame with cost-benefit metrics
        """
        if self.verbose:
            print("[Cost-Benefit] Computing cost metrics...")
        
        if cost_matrix is None:
            # Default costs for fraud detection
            cost_matrix = {
                'FP': 1,      # False positive cost
                'FN': 100,    # False negative cost
                'TP': -5,     # True positive benefit
                'TN': 0       # True negative neutral
            }
        
        results = []
        
        for model_name, metrics in results_dict.items():
            # For balanced costs, optimal is high recall (low FN)
            recall = metrics.get('Recall', 0)
            precision = metrics.get('Precision', 0)
            
            # Compute confusion matrix for 100 samples
            # Assume 1% fraud rate
            n_fraud = 1
            n_normal = 99
            
            tp = int(n_fraud * recall)
            fn = n_fraud - tp
            fp = int(n_normal * (1 - precision)) if precision > 0 else n_normal
            tn = n_normal - fp
            
            # Total cost
            total_cost = (tp * cost_matrix['TP'] + 
                         tn * cost_matrix['TN'] +
                         fp * cost_matrix['FP'] +
                         fn * cost_matrix['FN'])
            
            # Cost per transaction
            cost_per_transaction = total_cost / 100
            
            results.append({
                'Model': model_name,
                'Total_Cost': total_cost,
                'Cost_Per_Transaction': cost_per_transaction,
                'TP': tp,
                'FP': fp,
                'TN': tn,
                'FN': fn
            })
        
        return pd.DataFrame(results)
    
    def generate_detailed_reports(self, output_file, analyses_dict):
        """
        Generate comprehensive comparative report
        
        Args:
            output_file: Path to output report
            analyses_dict: Dictionary of all analyses
        """
        if self.verbose:
            print(f"[Report] Writing detailed analysis report...")
        
        report = []
        report.append("="*80)
        report.append("STAGE 7: COMPARATIVE ANALYSIS & EXTENDED ABLATION REPORT")
        report.append("="*80)
        report.append("")
        
        # Cross-validation analysis
        if 'cv_analysis' in analyses_dict:
            report.append("CROSS-VALIDATION ANALYSIS")
            report.append("-"*80)
            cv_df = analyses_dict['cv_analysis']
            report.append(cv_df.to_string(index=False))
            report.append("")
        
        # Ablation breakdown
        if 'ablation' in analyses_dict:
            report.append("ABLATION STUDY: COMPONENT CONTRIBUTIONS")
            report.append("-"*80)
            ablation_df = analyses_dict['ablation']
            report.append(ablation_df.to_string(index=False))
            report.append("")
        
        # Robustness metrics
        if 'robustness' in analyses_dict:
            report.append("STATISTICAL ROBUSTNESS VALIDATION")
            report.append("-"*80)
            robust_df = analyses_dict['robustness']
            report.append(robust_df.to_string(index=False))
            report.append("")
        
        # Cost-benefit
        if 'cost_benefit' in analyses_dict:
            report.append("COST-BENEFIT ANALYSIS")
            report.append("-"*80)
            cost_df = analyses_dict['cost_benefit']
            report.append(cost_df.to_string(index=False))
            report.append("")
        
        report.append("="*80)
        report.append("END OF REPORT")
        report.append("="*80)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
        
        if self.verbose:
            print(f"  [OK] Report saved to {output_file}")


def create_sample_cv_results():
    """Generate sample cross-validation results"""
    return {
        'ACE-DML': [0.938, 0.935, 0.941, 0.936, 0.940],
        'XGBoost': [0.444, 0.438, 0.450, 0.441, 0.446],
        'Random Forest': [0.351, 0.345, 0.358, 0.349, 0.353],
        'SVM': [0.298, 0.290, 0.305, 0.295, 0.301]
    }


def create_sample_ablation_results():
    """Generate sample ablation study results"""
    return {
        'Base_Ensemble': {'F1': 0.730, 'Recall': 0.73, 'Precision': 0.73},
        'Plus_Attention': {'F1': 0.755, 'Recall': 0.76, 'Precision': 0.75},
        'Plus_Cost_Sensitive': {'F1': 0.815, 'Recall': 0.82, 'Precision': 0.81},
        'Full_ACE_DML': {'F1': 0.904, 'Recall': 0.938, 'Precision': 0.876}
    }
