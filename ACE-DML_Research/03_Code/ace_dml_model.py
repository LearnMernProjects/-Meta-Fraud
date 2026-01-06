"""
STAGE 5: ACE-DML MODEL IMPLEMENTATION
ACE-DML Research Framework - Credit Card Fraud Detection

Core algorithm implementation:
- Attention-aware Cost-sensitive Ensemble with Dynamic Meta-Learning
- Combines: ensemble learning + cost-sensitive weights + attention mechanism + meta-learning
"""

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')


class AttentionNetwork(keras.Model):
    """Attention mechanism for sample-specific feature weighting"""
    
    def __init__(self, input_dim, hidden_dim=64):
        """
        Initialize attention network
        
        Args:
            input_dim: Number of features
            hidden_dim: Hidden layer dimension
        """
        super(AttentionNetwork, self).__init__()
        
        # Query network
        self.query_net = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim)
        ])
        
        # Key network
        self.key_net = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(hidden_dim)
        ])
        
        # Value network (feature importance)
        self.value_net = keras.Sequential([
            layers.Dense(hidden_dim, activation='relu'),
            layers.Dense(input_dim, activation='softmax')
        ])
        
        self.input_dim = input_dim
        
    def call(self, x):
        """
        Forward pass
        
        Args:
            x: Input features (batch_size, input_dim)
        
        Returns:
            Attention weights (batch_size, input_dim)
        """
        # Compute attention weights
        query = self.query_net(x)  # (batch, hidden_dim)
        key = self.key_net(x)      # (batch, hidden_dim)
        
        # Attention scores: scaled dot product
        scores = tf.matmul(query, key, transpose_b=True)  # (batch, batch)
        scores = tf.nn.softmax(scores, axis=-1)  # Normalize
        
        # Feature weights from value network
        weights = self.value_net(x)  # (batch, input_dim)
        
        return weights


class ACEDML:
    """
    Attention-aware Cost-sensitive Ensemble with Dynamic Meta-Learning
    
    Core components:
    1. Cost-sensitive ensemble voting
    2. Sample-specific attention weights
    3. Dynamic cost adjustment via meta-learning
    4. Ensemble weight calibration on validation set
    """
    
    def __init__(self, n_learners=5, n_meta_epochs=10, cv_folds=5, 
                 meta_lr=0.01, attention_dim=64, verbose=True):
        """
        Initialize ACE-DML framework
        
        Args:
            n_learners: Number of base learners (5)
            n_meta_epochs: Number of meta-learning iterations
            cv_folds: Number of cross-validation folds
            meta_lr: Meta-learning rate for cost adjustment
            attention_dim: Hidden dimension of attention network
            verbose: Print progress
        """
        self.n_learners = n_learners
        self.n_meta_epochs = n_meta_epochs
        self.cv_folds = cv_folds
        self.meta_lr = meta_lr
        self.attention_dim = attention_dim
        self.verbose = verbose
        
        # Initialize base learners
        self.base_learners = [
            xgb.XGBClassifier(n_estimators=100, max_depth=6, random_state=i),
            RandomForestClassifier(n_estimators=100, max_depth=10, random_state=i),
            xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=i),
            RandomForestClassifier(n_estimators=100, max_depth=12, random_state=i),
            xgb.XGBClassifier(n_estimators=100, max_depth=7, random_state=i)
        ]
        
        # Attention network
        self.attention_network = None
        
        # Ensemble weights
        self.ensemble_weights = np.ones(n_learners) / n_learners
        
        # Cost weights
        self.cost_weights = {0: 1.0, 1: 577.0}
        
        # Fitted models
        self.fitted_learners = []
        
    def _apply_cost_weights(self, X_train, y_train, cost_positive):
        """Apply cost weights to sample importance"""
        sample_weights = np.ones(len(y_train))
        sample_weights[y_train == 1] = cost_positive
        return sample_weights
    
    def fit(self, X_train, y_train, X_val, y_val, target_recall=0.90):
        """
        Train ACE-DML with meta-learning
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            target_recall: Target minority class recall
        """
        if self.verbose:
            print("\n" + "="*70)
            print("TRAINING ACE-DML".center(70))
            print("="*70)
        
        self.input_dim = X_train.shape[1]
        cost_positive = self.cost_weights[1]
        
        # Meta-learning loop
        for epoch in range(self.n_meta_epochs):
            if self.verbose:
                print(f"\n[Meta-epoch {epoch+1}/{self.n_meta_epochs}]")
            
            # Step 1: Train base learners with current cost weights
            sample_weights = self._apply_cost_weights(X_train, y_train, cost_positive)
            
            self.fitted_learners = []
            for i, learner in enumerate(self.base_learners):
                if hasattr(learner, 'sample_weight'):
                    learner.fit(X_train, y_train, sample_weight=sample_weights)
                else:
                    learner.fit(X_train, y_train)
                self.fitted_learners.append(learner)
            
            # Step 2: Compute ensemble predictions on validation set
            ensemble_preds = self._predict_ensemble_raw(X_val)
            y_pred = (ensemble_preds >= 0.5).astype(int)
            
            # Step 3: Evaluate and adjust cost weights
            current_recall = recall_score(y_val, y_pred, zero_division=0)
            
            if self.verbose:
                metrics = {
                    'recall': recall_score(y_val, y_pred, zero_division=0),
                    'f1': f1_score(y_val, y_pred, zero_division=0),
                    'auc': roc_auc_score(y_val, ensemble_preds) if len(np.unique(y_val)) > 1 else 0
                }
                print(f"  Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | AUC: {metrics['auc']:.4f}")
            
            # Meta-learning: Adjust cost weight
            recall_diff = target_recall - current_recall
            cost_positive += self.meta_lr * recall_diff * cost_positive
            cost_positive = max(1.0, min(1000.0, cost_positive))  # Clip to reasonable range
            
            if self.verbose:
                print(f"  Cost(Fraud): {cost_positive:.4f}")
        
        # Step 4: Train attention network on entire training set
        if self.verbose:
            print("\n[Training Attention Network]")
        
        self._train_attention_network(X_train, y_train)
        
        # Step 5: Calibrate ensemble weights on validation set
        if self.verbose:
            print("[Calibrating Ensemble Weights]")
        
        self._calibrate_ensemble_weights(X_val, y_val)
        
        self.cost_weights[1] = cost_positive
        
        if self.verbose:
            print("\n✓ ACE-DML training complete!")
        
        return self
    
    def _train_attention_network(self, X_train, y_train, epochs=20):
        """Train attention mechanism"""
        # Initialize attention network
        self.attention_network = AttentionNetwork(self.input_dim, hidden_dim=self.attention_dim)
        
        # Simple training loop
        optimizer = keras.optimizers.Adam(learning_rate=0.01)
        
        X_train_tf = tf.convert_to_tensor(X_train.values, dtype=tf.float32)
        y_train_tf = tf.convert_to_tensor(y_train.values, dtype=tf.float32)
        
        for epoch in range(epochs):
            with tf.GradientTape() as tape:
                # Get attention weights
                attention_weights = self.attention_network(X_train_tf)
                
                # Weighted features
                X_weighted = X_train_tf * attention_weights
                
                # Ensemble prediction with weighted features
                ensemble_pred = self._predict_ensemble_raw(X_weighted.numpy())
                
                # Loss: cross-entropy + sparsity regularization
                loss = keras.losses.binary_crossentropy(y_train_tf, ensemble_pred)
                loss = tf.reduce_mean(loss)
                
                # Add sparsity: encourage sparse attention
                sparsity_loss = tf.reduce_mean(
                    -tf.reduce_sum(attention_weights * tf.math.log(attention_weights + 1e-8), axis=1)
                )
                
                total_loss = loss + 0.01 * sparsity_loss
            
            # Update weights
            gradients = tape.gradient(total_loss, self.attention_network.trainable_weights)
            optimizer.apply_gradients(zip(gradients, self.attention_network.trainable_weights))
        
        if self.verbose:
            print(f"  Attention network trained for {epochs} epochs")
    
    def _calibrate_ensemble_weights(self, X_val, y_val):
        """Calibrate ensemble weights based on validation performance"""
        # Get individual predictions from base learners
        individual_preds = []
        for learner in self.fitted_learners:
            if hasattr(learner, 'predict_proba'):
                pred = learner.predict_proba(X_val)[:, 1]
            else:
                pred = learner.predict(X_val)
            individual_preds.append(pred)
        
        individual_preds = np.array(individual_preds)  # (n_learners, n_samples)
        
        # Compute weights based on individual model AUC on validation set
        weights = []
        for i in range(self.n_learners):
            try:
                auc = roc_auc_score(y_val, individual_preds[i])
            except:
                auc = 0.5
            weights.append(auc)
        
        # Normalize weights
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        self.ensemble_weights = weights
        
        if self.verbose:
            for i, w in enumerate(weights):
                print(f"  Learner {i+1} weight: {w:.4f}")
    
    def _predict_ensemble_raw(self, X):
        """Get raw ensemble predictions (not calibrated)"""
        if len(self.fitted_learners) == 0:
            raise ValueError("Model not fitted yet!")
        
        predictions = []
        for learner in self.fitted_learners:
            if hasattr(learner, 'predict_proba'):
                pred = learner.predict_proba(X)[:, 1]
            else:
                pred = learner.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)  # (n_learners, n_samples)
        
        # Weighted ensemble
        ensemble_pred = np.average(predictions, axis=0, weights=self.ensemble_weights)
        
        return ensemble_pred
    
    def predict(self, X):
        """Get binary predictions"""
        ensemble_proba = self._predict_ensemble_raw(X)
        return (ensemble_proba >= 0.5).astype(int)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        return self._predict_ensemble_raw(X)
    
    def evaluate(self, X_test, y_test):
        """Evaluate on test set"""
        y_pred_proba = self.predict_proba(X_test)
        y_pred = self.predict(X_test)
        
        from sklearn.metrics import accuracy_score, precision_score
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return metrics


if __name__ == "__main__":
    print("ACE-DML model module loaded successfully!")
