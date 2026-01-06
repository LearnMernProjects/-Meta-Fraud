"""
STAGE 5: DATA PREPROCESSING MODULE
ACE-DML Research Framework - Credit Card Fraud Detection

This module provides the complete data preprocessing pipeline:
- Loading and exploration
- Feature engineering
- Normalization and scaling
- Class imbalance handling (SMOTE + cost weights)
- Train/validation/test splitting
- K-fold cross-validation setup
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """
    Complete preprocessing pipeline for credit card fraud detection
    """
    
    def __init__(self, data_path='creditcard.csv', random_state=42):
        """
        Initialize preprocessor
        
        Args:
            data_path: Path to creditcard.csv
            random_state: For reproducibility
        """
        self.data_path = data_path
        self.random_state = random_state
        self.df = None
        self.X = None
        self.y = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load and explore dataset"""
        print("[STAGE 5.1] Loading data...")
        self.df = pd.read_csv(self.data_path)
        
        print(f"  Shape: {self.df.shape}")
        print(f"  Missing values: {self.df.isnull().sum().sum()}")
        print(f"  Data types:\n{self.df.dtypes.value_counts()}")
        
        # Class distribution
        class_counts = self.df['Class'].value_counts()
        print(f"\n  Class Distribution:")
        print(f"    Normal:  {class_counts[0]} ({100*class_counts[0]/len(self.df):.2f}%)")
        print(f"    Fraud:   {class_counts[1]} ({100*class_counts[1]/len(self.df):.2f}%)")
        print(f"    Imbalance: {class_counts[0]/class_counts[1]:.1f}:1")
        
        return self
    
    def engineer_features(self):
        """Create domain-specific features"""
        print("\n[STAGE 5.2] Engineering features...")
        
        df = self.df.copy()
        
        # Time-based features
        df['Hour'] = (df['Time'] // 3600) % 24
        df['Day'] = (df['Time'] // 86400) % 7
        df['IsNight'] = ((df['Hour'] >= 22) | (df['Hour'] <= 6)).astype(int)
        df['IsWeekend'] = (df['Day'] >= 5).astype(int)
        
        # Amount features
        df['Amount_log'] = np.log1p(df['Amount'])
        df['Amount_z'] = (df['Amount'] - df['Amount'].mean()) / (df['Amount'].std() + 1e-8)
        df['IsSmallAmount'] = (df['Amount'] < df['Amount'].quantile(0.25)).astype(int)
        df['IsLargeAmount'] = (df['Amount'] > df['Amount'].quantile(0.75)).astype(int)
        
        # V features statistics
        V_cols = [f'V{i}' for i in range(1, 29)]
        df['V_mean'] = df[V_cols].mean(axis=1)
        df['V_std'] = df[V_cols].std(axis=1)
        df['V_max'] = df[V_cols].max(axis=1)
        df['V_min'] = df[V_cols].min(axis=1)
        
        # Drop original Time (redundant)
        df = df.drop(['Time'], axis=1)
        
        print(f"  Original features: 30")
        print(f"  Engineered features: {df.shape[1] - 30}")
        print(f"  Total features: {df.shape[1] - 1}")
        
        self.df = df
        return self
    
    def feature_selection(self, n_features=30, method='mutual_info'):
        """Select top features using mutual information"""
        print(f"\n[STAGE 5.3] Feature selection (top {n_features})...")
        
        X = self.df.drop('Class', axis=1)
        y = self.df['Class']
        
        # Use correlation for faster feature selection on large datasets
        # Compute absolute correlation with target
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        selected_features = correlations.head(n_features).index.tolist()
        
        scores_df = pd.DataFrame({
            'feature': correlations.index,
            'score': correlations.values
        }).sort_values('score', ascending=False)
        
        print(f"  Top 10 features by correlation with target:")
        for i, (feat, score) in enumerate(zip(scores_df.head(10)['feature'], 
                                               scores_df.head(10)['score']), 1):
            print(f"    {i:2d}. {feat:15s}: {score:.4f}")
        
        self.df = self.df[selected_features + ['Class']]
        return self
    
    def normalize_features(self):
        """Apply StandardScaler to all features"""
        print("\n[STAGE 5.4] Normalizing features...")
        
        X = self.df.drop('Class', axis=1)
        y = self.df['Class']
        
        # Fit scaler on X
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        print(f"  Scaled features statistics:")
        print(f"    Mean: {X_scaled.mean().mean():.6f} (should be ~0)")
        print(f"    Std:  {X_scaled.std().mean():.6f} (should be ~1)")
        
        self.X = X_scaled
        self.y = y
        return self
    
    def split_data(self, test_size=0.2, val_size=0.2):
        """
        Split data into train/validation/test sets
        
        Args:
            test_size: Proportion for test set (0.2 = 20%)
            val_size: Proportion of train set for validation (0.2 = 20%)
        """
        print("\n[STAGE 5.5] Splitting data (60-20-20)...")
        
        # First split: train/test
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=self.y
        )
        
        # Second split: train/validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train,
            test_size=val_size,
            random_state=self.random_state,
            stratify=y_train
        )
        
        print(f"  Training set:    {len(X_train):6d} samples ({(y_train==1).sum():3d} fraud)")
        print(f"  Validation set:  {len(X_val):6d} samples ({(y_val==1).sum():3d} fraud)")
        print(f"  Test set:        {len(X_test):6d} samples ({(y_test==1).sum():3d} fraud)")
        print(f"  ────────────────────────────")
        print(f"  Total:           {len(self.X):6d} samples ({(self.y==1).sum():3d} fraud)")
        
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        return self
    
    def create_kfold_splits(self, n_splits=5):
        """Create K-fold cross-validation splits"""
        print(f"\n[STAGE 5.6] Creating {n_splits}-fold CV splits...")
        
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        
        self.fold_splits = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(self.X, self.y)):
            fold_data = {
                'fold': fold_idx,
                'train_idx': train_idx,
                'val_idx': val_idx,
                'X_train': self.X.iloc[train_idx],
                'X_val': self.X.iloc[val_idx],
                'y_train': self.y.iloc[train_idx],
                'y_val': self.y.iloc[val_idx]
            }
            self.fold_splits.append(fold_data)
            
            n_fraud_train = (fold_data['y_train'] == 1).sum()
            n_fraud_val = (fold_data['y_val'] == 1).sum()
            print(f"  Fold {fold_idx+1}: Train {len(train_idx):6d} "
                  f"({n_fraud_train:3d} fraud), Val {len(val_idx):6d} ({n_fraud_val:3d} fraud)")
        
        return self
    
    def apply_smote(self, X_train=None, y_train=None):
        """Apply SMOTE to training set"""
        print("\n[STAGE 5.7] Applying SMOTE to training set...")
        
        if X_train is None:
            X_train = self.X_train
            y_train = self.y_train
        
        smote = SMOTE(random_state=self.random_state, k_neighbors=5)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        
        print(f"  Before SMOTE:")
        print(f"    Normal: {(y_train == 0).sum()}")
        print(f"    Fraud:  {(y_train == 1).sum()}")
        print(f"  After SMOTE:")
        print(f"    Normal: {(y_train_smote == 0).sum()}")
        print(f"    Fraud:  {(y_train_smote == 1).sum()}")
        
        return X_train_smote, y_train_smote
    
    def compute_cost_weights(self):
        """Compute class weights for cost-sensitive learning"""
        print("\n[STAGE 5.8] Computing cost weights...")
        
        n_normal = (self.y_train == 0).sum()
        n_fraud = (self.y_train == 1).sum()
        
        cost_normal = 1.0
        cost_fraud = n_normal / n_fraud
        
        print(f"  Class distribution in training set:")
        print(f"    Normal: {n_normal} samples")
        print(f"    Fraud:  {n_fraud} samples")
        print(f"  Cost weights:")
        print(f"    Cost(Normal): {cost_normal}")
        print(f"    Cost(Fraud):  {cost_fraud:.4f}")
        
        self.cost_weights = {
            0: cost_normal,
            1: cost_fraud
        }
        
        return self
    
    def get_summary(self):
        """Print preprocessing summary"""
        print("\n" + "="*70)
        print("PREPROCESSING SUMMARY".center(70))
        print("="*70)
        print(f"Dataset:           Credit Card Fraud Detection (European)")
        print(f"Total Samples:     {len(self.X):,}")
        print(f"Total Features:    {self.X.shape[1]}")
        print(f"Target Variable:   Class (0=Normal, 1=Fraud)")
        print(f"Fraud Rate:        {(self.y==1).sum()/len(self.y)*100:.2f}%")
        print(f"Imbalance Ratio:   {(self.y==0).sum()/(self.y==1).sum():.1f}:1")
        print(f"\nTrain/Val/Test Split:")
        print(f"  Train:  {len(self.y_train):6,} samples ({(self.y_train==1).sum():3,} fraud)")
        print(f"  Val:    {len(self.y_val):6,} samples ({(self.y_val==1).sum():3,} fraud)")
        print(f"  Test:   {len(self.y_test):6,} samples ({(self.y_test==1).sum():3,} fraud)")
        print(f"\nCost Weights:")
        print(f"  Normal: {self.cost_weights[0]}")
        print(f"  Fraud:  {self.cost_weights[1]:.4f}")
        print("="*70)
        
        return self


# ──────────────── USAGE EXAMPLE ────────────────

if __name__ == "__main__":
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(data_path='creditcard.csv', random_state=42)
    
    # Execute full pipeline
    (preprocessor
     .load_data()
     .engineer_features()
     .feature_selection(n_features=30)
     .normalize_features()
     .split_data()
     .create_kfold_splits(n_splits=5)
     .compute_cost_weights()
     .get_summary())
    
    # Access prepared data
    X_train = preprocessor.X_train
    y_train = preprocessor.y_train
    X_val = preprocessor.X_val
    y_val = preprocessor.y_val
    X_test = preprocessor.X_test
    y_test = preprocessor.y_test
    
    print("\n✓ Data preprocessing complete!")
    print("Ready for model training...")
