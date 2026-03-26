"""
Data generation module for TensorFlow Dynamic Regression Training Project.
Generates synthetic regression data with train/validation splits and reproducibility.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def generate_regression_data(input_dim=20, output_dim=1, num_samples=2000, 
                             noise_level=0.1, seed=42, train_ratio=0.8):
    """
    Generate synthetic regression data with non-linear patterns and noise.
    
    Args:
        input_dim: Number of input features
        output_dim: Number of output targets
        num_samples: Total number of samples to generate
        noise_level: Standard deviation of Gaussian noise added to targets
        seed: Random seed for reproducibility
        train_ratio: Ratio of training data (0-1)
    
    Returns:
        Dictionary containing train/validation data and scaler objects
    """
    np.random.seed(seed)
    
    # Generate random input features
    X = np.random.randn(num_samples, input_dim)
    
    # Generate targets with non-linear patterns
    # Complex non-linear function: combination of sine, quadratic, and interaction terms
    y = np.zeros((num_samples, output_dim))
    
    for i in range(output_dim):
        # Linear component
        linear_term = np.dot(X, np.random.randn(input_dim) * 0.5)
        
        # Non-linear components
        sin_term = np.sin(np.dot(X, np.random.randn(input_dim)))
        quad_term = np.sum(X[:, :5] ** 2, axis=1) * 0.1
        interaction_term = X[:, 0] * X[:, 1] * 0.5
        
        # Combine and add noise
        y[:, i] = linear_term + sin_term + quad_term + interaction_term
        y[:, i] += np.random.randn(num_samples) * noise_level
    
    # Split into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, train_size=train_ratio, random_state=seed, shuffle=True
    )
    
    # Standardize features
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    
    # Standardize targets
    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train)
    y_val = scaler_y.transform(y_val)
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'input_dim': input_dim,
        'output_dim': output_dim
    }

def create_tf_dataset(X, y, batch_size=32, shuffle=True, buffer_size=10000):
    """
    Create TensorFlow Dataset from numpy arrays.
    
    Args:
        X: Input features array
        y: Target values array
        batch_size: Batch size for training
        shuffle: Whether to shuffle the dataset
        buffer_size: Buffer size for shuffling
    
    Returns:
        TensorFlow Dataset object
    """
    import tensorflow as tf
    
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=buffer_size, reshuffle_each_iteration=True)
    
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset
