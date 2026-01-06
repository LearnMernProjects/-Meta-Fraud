"""
Synthetic Data Generator for ACE-DML Research
Generates realistic synthetic credit card fraud dataset matching European Credit Card Dataset structure
"""

import numpy as np
import pandas as pd
import os

def generate_synthetic_creditcard_data(n_samples=284807, fraud_ratio=0.001, random_state=42):
    """
    Generate synthetic credit card transaction dataset
    
    Parameters:
    - n_samples: Total number of samples
    - fraud_ratio: Proportion of fraudulent transactions (should be ~0.001 for realistic imbalance)
    - random_state: Random seed for reproducibility
    
    Returns:
    - DataFrame with features matching European Credit Card Dataset
    """
    np.random.seed(random_state)
    
    # Calculate fraud and normal samples
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud
    
    print(f"Generating synthetic data: {n_samples:,} samples")
    print(f"  Normal transactions: {n_normal:,}")
    print(f"  Fraudulent transactions: {n_fraud:,}")
    print(f"  Fraud ratio: {fraud_ratio*100:.3f}%")
    
    # Generate PCA-transformed features (V1-V28) similar to original dataset
    # These represent PCA components from the original anonymized data
    v_features = np.random.randn(n_samples, 28)
    
    # Time feature (seconds since first transaction in dataset)
    time_values = np.sort(np.random.randint(0, 172800, n_samples))  # 2 days worth
    
    # Amount feature (log-normal distribution, more realistic)
    amount_values = np.exp(np.random.normal(3.5, 1.5, n_samples))
    amount_values = np.clip(amount_values, 0.01, 10000)  # Realistic range
    
    # Make fraud transactions slightly different in distribution
    fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
    fraud_mask = np.zeros(n_samples, dtype=bool)
    fraud_mask[fraud_indices] = True
    
    # Adjust features for fraudulent transactions
    for i in fraud_indices:
        v_features[i, :5] += np.random.randn(5) * 2  # Shift first few components
        amount_values[i] = np.clip(np.random.exponential(150), 10, 5000)  # Different amount distribution
    
    # Create DataFrame
    data = {
        'Time': time_values,
    }
    
    # Add V1-V28 features
    for j in range(28):
        data[f'V{j+1}'] = v_features[:, j]
    
    data['Amount'] = amount_values
    data['Class'] = fraud_mask.astype(int)
    
    df = pd.DataFrame(data)
    
    # Verify
    print(f"\nDataset created:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"  Class distribution:\n{df['Class'].value_counts()}")
    print(f"  Class 0 (Normal): {(df['Class']==0).sum():,}")
    print(f"  Class 1 (Fraud): {(df['Class']==1).sum():,}")
    print(f"  Imbalance ratio: 1:{(df['Class']==0).sum() / (df['Class']==1).sum():.0f}")
    
    return df

if __name__ == "__main__":
    # Generate dataset
    df = generate_synthetic_creditcard_data(
        n_samples=284807,
        fraud_ratio=0.001,
        random_state=42
    )
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'creditcard.csv')
    df.to_csv(output_path, index=False)
    print(f"\n✓ Synthetic dataset saved to: {output_path}")
    print(f"  File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")
