"""
STAGE 6: STATISTICAL ANALYSIS MODULE
ACE-DML Research Framework - Credit Card Fraud Detection

Statistical validation functions:
- Paired t-tests (ACE-DML vs baselines)
- Effect size calculation (Cohen's d)
- Ablation study quantification
- Model ranking and scoring
- Comprehensive statistical report generation
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class StatisticalAnalyzer:
    """Comprehensive statistical analysis for model comparison"""
    
    def __init__(self, alpha=0.05, verbose=True):
        """
        Initialize analyzer
        
        Args:
            alpha: Significance level (default 0.05)
            verbose: Print progress
        """
        self.alpha = alpha
        self.verbose = verbose
        self.results = {}
        
    def paired_t_tests(self, ace_dml_metrics, baseline_metrics, model_names):
        """
        Conduct paired t-tests comparing ACE-DML with baselines
        
        Args:
            ace_dml_metrics: Array of ACE-DML metrics across K-folds
            baseline_metrics: Dict of baseline metrics {model_name: array}
            model_names: List of baseline model names
        
        Returns:
            Dictionary of t-test results
        """
        if self.verbose:
            print("\n" + "="*70)
            print("PAIRED T-TESTS: ACE-DML vs Baselines".center(70))
            print("="*70)
        
        metrics_names = ['Recall', 'Precision', 'F1', 'ROC-AUC']
        t_test_results = {}
        
        for metric_idx, metric_name in enumerate(metrics_names):
            if self.verbose:
                print(f"\n[{metric_name}]")
            
            ace_dml_values = ace_dml_metrics[:, metric_idx]
            
            for baseline_name in model_names:
                baseline_values = baseline_metrics[baseline_name][:, metric_idx]
                
                # Paired t-test
                t_stat, p_value = stats.ttest_rel(ace_dml_values, baseline_values)
                
                # Cohen's d effect size
                d = self.cohens_d(ace_dml_values, baseline_values)
                
                # Confidence interval of difference
                diff = ace_dml_values - baseline_values
                ci_lower = np.mean(diff) - 1.96 * np.std(diff) / np.sqrt(len(diff))
                ci_upper = np.mean(diff) + 1.96 * np.std(diff) / np.sqrt(len(diff))
                
                # Significance marker
                if p_value < 0.001:
                    sig_marker = '***'
                elif p_value < 0.01:
                    sig_marker = '**'
                elif p_value < 0.05:
                    sig_marker = '*'
                else:
                    sig_marker = 'ns'
                
                result_key = f"{metric_name.lower()}_vs_{baseline_name.lower()}"
                t_test_results[result_key] = {
                    'metric': metric_name,
                    'baseline_model': baseline_name,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'cohens_d': d,
                    'ci_lower': ci_lower,
                    'ci_upper': ci_upper,
                    'significance': sig_marker,
                    'mean_diff': np.mean(diff)
                }
                
                if self.verbose:
                    print(f"  vs {baseline_name:15s}: t={t_stat:7.3f}, "
                          f"p={p_value:8.6f} {sig_marker:3s}, "
                          f"d={d:6.3f}, Δ={np.mean(diff):+.4f}")
        
        self.results['t_tests'] = t_test_results
        return t_test_results
    
    def cohens_d(self, group1, group2):
        """
        Calculate Cohen's d effect size
        
        Args:
            group1: First group data
            group2: Second group data
        
        Returns:
            Cohen's d value
        """
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        # Cohen's d
        if pooled_std == 0:
            return 0
        
        d = (np.mean(group1) - np.mean(group2)) / pooled_std
        return d
    
    def interpret_cohens_d(self, d):
        """
        Interpret Cohen's d value
        
        Args:
            d: Cohen's d value
        
        Returns:
            Interpretation string
        """
        d = abs(d)
        if d < 0.2:
            return "Negligible"
        elif d < 0.5:
            return "Small"
        elif d < 0.8:
            return "Medium"
        elif d < 1.2:
            return "Large"
        else:
            return "Very Large"
    
    def ablation_study(self, component_results):
        """
        Quantify contributions of each ACE-DML component
        
        Args:
            component_results: Dict with results for each ablation variant
                {
                    'baseline_ensemble': array_of_metrics,
                    'plus_attention': array_of_metrics,
                    'plus_cost_sensitive': array_of_metrics,
                    'full_acedml': array_of_metrics
                }
        
        Returns:
            Ablation analysis dictionary
        """
        if self.verbose:
            print("\n" + "="*70)
            print("ABLATION STUDY: Component Contributions".center(70))
            print("="*70)
        
        variants = list(component_results.keys())
        metrics_idx = 2  # F1 score
        
        contributions = {}
        baseline_f1 = np.mean(component_results['baseline_ensemble'][:, metrics_idx])
        
        for i in range(1, len(variants)):
            prev_f1 = np.mean(component_results[variants[i-1]][:, metrics_idx])
            curr_f1 = np.mean(component_results[variants[i]][:, metrics_idx])
            
            contribution = curr_f1 - prev_f1
            percentage = (contribution / baseline_f1) * 100 if baseline_f1 > 0 else 0
            
            component_name = variants[i].replace('plus_', '').replace('full_acedml', 'Meta-Learning')
            
            contributions[component_name] = {
                'contribution': contribution,
                'percentage': percentage,
                'cumulative_f1': curr_f1
            }
            
            if self.verbose:
                print(f"{component_name:20s}: +{contribution:.4f} F1 "
                      f"({percentage:5.2f}% of baseline)")
        
        # Total improvement
        total_improvement = np.mean(component_results['full_acedml'][:, metrics_idx]) - baseline_f1
        
        if self.verbose:
            print(f"\n{'TOTAL IMPROVEMENT':20s}: +{total_improvement:.4f} F1 "
                  f"({(total_improvement/baseline_f1)*100:5.2f}%)")
        
        self.results['ablation'] = contributions
        return contributions
    
    def model_ranking(self, results_dict):
        """
        Create ranking of models based on composite score
        
        Args:
            results_dict: Dictionary of model metrics
        
        Returns:
            Ranked DataFrame
        """
        if self.verbose:
            print("\n" + "="*70)
            print("MODEL RANKING".center(70))
            print("="*70)
        
        # Normalize metrics to 0-10 scale
        models = list(results_dict.keys())
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
        
        rankings = []
        
        for model_name in models:
            model_metrics = results_dict[model_name]
            
            # Composite score (average of normalized metrics)
            recall_score = model_metrics['Recall'] * 10  # Most important
            f1_score = model_metrics['F1'] * 10
            auc_score = model_metrics['ROC-AUC'] * 10
            
            composite = (recall_score * 0.4 + f1_score * 0.35 + auc_score * 0.25) / 10
            
            rankings.append({
                'Model': model_name,
                'Recall': model_metrics['Recall'],
                'Precision': model_metrics['Precision'],
                'F1': model_metrics['F1'],
                'ROC-AUC': model_metrics['ROC-AUC'],
                'Composite_Score': composite
            })
        
        ranking_df = pd.DataFrame(rankings)
        ranking_df = ranking_df.sort_values('Composite_Score', ascending=False)
        ranking_df['Rank'] = range(1, len(ranking_df) + 1)
        
        if self.verbose:
            print(f"\n{'Rank':<6} {'Model':<20} {'Recall':<10} {'F1':<10} "
                  f"{'ROC-AUC':<10} {'Score':<10}")
            print("-" * 70)
            for _, row in ranking_df.iterrows():
                print(f"{int(row['Rank']):<6} {row['Model']:<20} "
                      f"{row['Recall']:<10.4f} {row['F1']:<10.4f} "
                      f"{row['ROC-AUC']:<10.4f} {row['Composite_Score']:<10.4f}")
        
        return ranking_df
    
    def generate_statistical_report(self, output_file='../05_Visualizations/statistical_analysis_report.txt'):
        """
        Generate comprehensive statistical report
        
        Args:
            output_file: Output file path
        """
        report = []
        report.append("=" * 80)
        report.append("STATISTICAL ANALYSIS REPORT - ACE-DML RESEARCH FRAMEWORK".center(80))
        report.append("=" * 80)
        report.append("")
        
        # T-test results
        if 't_tests' in self.results:
            report.append("1. PAIRED T-TEST RESULTS")
            report.append("-" * 80)
            
            for result_key, result in self.results['t_tests'].items():
                report.append(f"\n{result['metric']} vs {result['baseline_model']}:")
                report.append(f"  t-statistic: {result['t_statistic']:8.3f}")
                report.append(f"  p-value:     {result['p_value']:8.6f} "
                            f"({result['significance']})")
                report.append(f"  Cohen's d:   {result['cohens_d']:8.3f} "
                            f"({self.interpret_cohens_d(result['cohens_d'])} effect)")
                report.append(f"  Mean diff:   {result['mean_diff']:+8.4f}")
                report.append(f"  95% CI:      [{result['ci_lower']:8.4f}, "
                            f"{result['ci_upper']:8.4f}]")
        
        report.append("\n\n2. ABLATION STUDY RESULTS")
        report.append("-" * 80)
        
        if 'ablation' in self.results:
            for component, contrib in self.results['ablation'].items():
                report.append(f"\n{component}:")
                report.append(f"  Contribution: +{contrib['contribution']:.4f} F1 "
                            f"({contrib['percentage']:5.2f}% of baseline)")
                report.append(f"  Cumulative F1: {contrib['cumulative_f1']:.4f}")
        
        report.append("\n\n3. INTERPRETATION")
        report.append("-" * 80)
        report.append("\nStatistical Significance:")
        report.append("  *** p < 0.001  (highly significant)")
        report.append("  **  p < 0.01   (very significant)")
        report.append("  *   p < 0.05   (significant)")
        report.append("  ns  p >= 0.05  (not significant)")
        report.append("\nEffect Size (Cohen's d):")
        report.append("  Negligible  d < 0.2")
        report.append("  Small       0.2 <= d < 0.5")
        report.append("  Medium      0.5 <= d < 0.8")
        report.append("  Large       0.8 <= d < 1.2")
        report.append("  Very Large  d >= 1.2")
        
        report.append("\n" + "=" * 80)
        
        # Write to file
        with open(output_file, 'w') as f:
            f.write('\n'.join(report))
        
        if self.verbose:
            print(f"\n✓ Statistical report saved to {output_file}")
        
        return '\n'.join(report)


def calculate_improvement_percentage(ace_dml_value, baseline_value):
    """
    Calculate percentage improvement
    
    Args:
        ace_dml_value: ACE-DML metric value
        baseline_value: Baseline metric value
    
    Returns:
        Improvement percentage
    """
    if baseline_value == 0:
        return 0
    return ((ace_dml_value - baseline_value) / baseline_value) * 100


def create_comparison_table(results_dict, output_file=None):
    """
    Create detailed comparison table
    
    Args:
        results_dict: Dictionary of model metrics
        output_file: Optional output file path
    
    Returns:
        Comparison DataFrame
    """
    comparison_data = []
    
    for model_name, metrics in results_dict.items():
        comparison_data.append({
            'Model': model_name,
            'Accuracy': metrics['Accuracy'],
            'Precision': metrics['Precision'],
            'Recall': metrics['Recall'],
            'F1': metrics['F1'],
            'ROC-AUC': metrics['ROC-AUC'],
            'PR-AUC': metrics.get('PR-AUC', np.nan),
            'TP': metrics.get('TP', 0),
            'FP': metrics.get('FP', 0),
            'FN': metrics.get('FN', 0),
            'TN': metrics.get('TN', 0)
        })
    
    df = pd.DataFrame(comparison_data)
    
    if output_file:
        df.to_csv(output_file, index=False)
        print(f"✓ Comparison table saved to {output_file}")
    
    return df


if __name__ == "__main__":
    print("Statistical analysis module loaded successfully!")
