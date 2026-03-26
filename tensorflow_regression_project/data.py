"""
Data generation module for TensorFlow Dynamic Regression Project.
"""

from typing import Tuple
import numpy as np


class DataGenerator:
    """
    Reproducible data generator for regression tasks.
    Generates synthetic data with a known underlying function plus noise.
    """
    
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.RandomState(seed)
    
    def generate(self, 
                 n_samples: int, 
                 input_dim: int, 
                 output_dim: int,
                 noise_level: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic regression data.
        
        The underlying function is: y = tanh(X @ W + b) + 0.1 * X^2 + noise
        
        Args:
            n_samples: Number of samples to generate
            input_dim: Input feature dimension
            output_dim: Output/target dimension
            noise_level: Standard deviation of Gaussian noise
            
        Returns:
            X: Input data of shape (n_samples, input_dim)
            y: Target data of shape (n_samples, output_dim)
        """
        # Generate random input data
        X = self.rng.randn(n_samples, input_dim)
        
        # Create a "ground truth" linear relationship with nonlinearity
        W_true = self.rng.randn(input_dim, output_dim) * 0.5
        b_true = self.rng.randn(output_dim) * 0.1
        
        # Apply non-linear transformation
        hidden = np.tanh(X @ W_true + b_true)
        
        # Add polynomial features for complexity
        y = hidden + 0.1 * (X[:, :output_dim] ** 2) if input_dim >= output_dim else hidden
        
        # Add noise
        noise = self.rng.randn(n_samples, output_dim) * noise_level
        y = y + noise
        
        return X.astype(np.float32), y.astype(np.float32)
    
    def generate_train_val_split(self,
                                  train_samples: int,
                                  val_samples: int,
                                  input_dim: int,
                                  output_dim: int,
                                  noise_level: float = 0.1) -> Tuple:
        """Generate both training and validation datasets."""
        X_train, y_train = self.generate(
            train_samples, input_dim, output_dim, noise_level
        )
        X_val, y_val = self.generate(
            val_samples, input_dim, output_dim, noise_level
        )
        return X_train, y_train, X_val, y_val
