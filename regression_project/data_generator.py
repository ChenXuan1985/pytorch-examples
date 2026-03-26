"""
Data Generator for Regression Tasks

This module provides reproducible data generation for regression tasks,
including training and validation set splitting.
"""

import torch
import numpy as np


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random = __import__('random')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_polynomial_data(n_samples, input_dim=1, noise_std=0.1, seed=None):
    """
    Generate synthetic regression data based on a polynomial function.
    
    The target function is: y = sum(x_i^2) + 0.5 * sum(x_i) + noise
    
    Args:
        n_samples: Number of samples to generate
        input_dim: Dimension of input features
        noise_std: Standard deviation of Gaussian noise
        seed: Random seed for reproducibility
    
    Returns:
        X: Input features tensor of shape (n_samples, input_dim)
        y: Target values tensor of shape (n_samples, 1)
    """
    if seed is not None:
        set_seed(seed)
    
    # Generate random input features
    X = torch.randn(n_samples, input_dim)
    
    # Compute target: polynomial function with noise
    y_clean = torch.sum(X ** 2, dim=1, keepdim=True) + 0.5 * torch.sum(X, dim=1, keepdim=True)
    noise = torch.randn(n_samples, 1) * noise_std
    y = y_clean + noise
    
    return X, y


def generate_sinusoidal_data(n_samples, input_dim=1, noise_std=0.1, seed=None):
    """
    Generate synthetic regression data based on sinusoidal functions.
    
    The target function is: y = sin(pi * sum(x_i)) + 0.5 * cos(pi * mean(x_i)) + noise
    
    Args:
        n_samples: Number of samples to generate
        input_dim: Dimension of input features
        noise_std: Standard deviation of Gaussian noise
        seed: Random seed for reproducibility
    
    Returns:
        X: Input features tensor of shape (n_samples, input_dim)
        y: Target values tensor of shape (n_samples, 1)
    """
    if seed is not None:
        set_seed(seed)
    
    # Generate random input features in range [-1, 1]
    X = torch.rand(n_samples, input_dim) * 2 - 1
    
    # Compute target: sinusoidal function with noise
    sum_x = torch.sum(X, dim=1, keepdim=True)
    mean_x = torch.mean(X, dim=1, keepdim=True)
    y_clean = torch.sin(np.pi * sum_x) + 0.5 * torch.cos(np.pi * mean_x)
    noise = torch.randn(n_samples, 1) * noise_std
    y = y_clean + noise
    
    return X, y


def split_data(X, y, train_ratio=0.8, shuffle=True, seed=None):
    """
    Split data into training and validation sets.
    
    Args:
        X: Input features tensor
        y: Target values tensor
        train_ratio: Ratio of data to use for training
        shuffle: Whether to shuffle data before splitting
        seed: Random seed for reproducibility
    
    Returns:
        X_train, y_train, X_val, y_val: Split datasets
    """
    if seed is not None:
        set_seed(seed)
    
    n_samples = X.shape[0]
    n_train = int(n_samples * train_ratio)
    
    if shuffle:
        indices = torch.randperm(n_samples)
        X = X[indices]
        y = y[indices]
    
    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val = X[n_train:]
    y_val = y[n_train:]
    
    return X_train, y_train, X_val, y_val


def get_regression_dataloaders(data_type='polynomial', n_samples=1000, input_dim=10,
                                batch_size=32, train_ratio=0.8, noise_std=0.1, seed=42):
    """
    Get DataLoader objects for training and validation.
    
    Args:
        data_type: Type of data ('polynomial' or 'sinusoidal')
        n_samples: Total number of samples
        input_dim: Dimension of input features
        batch_size: Batch size for DataLoader
        train_ratio: Ratio of data for training
        noise_std: Standard deviation of noise
        seed: Random seed
    
    Returns:
        train_loader, val_loader: PyTorch DataLoader objects
        data_info: Dictionary with dataset information
    """
    # Generate data
    if data_type == 'polynomial':
        X, y = generate_polynomial_data(n_samples, input_dim, noise_std, seed)
    elif data_type == 'sinusoidal':
        X, y = generate_sinusoidal_data(n_samples, input_dim, noise_std, seed)
    else:
        raise ValueError(f"Unknown data_type: {data_type}")
    
    # Split data
    X_train, y_train, X_val, y_val = split_data(X, y, train_ratio, shuffle=True, seed=seed)
    
    # Create datasets
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    val_dataset = torch.utils.data.TensorDataset(X_val, y_val)
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    data_info = {
        'data_type': data_type,
        'input_dim': input_dim,
        'n_samples': n_samples,
        'n_train': len(train_dataset),
        'n_val': len(val_dataset),
        'noise_std': noise_std,
        'seed': seed
    }
    
    return train_loader, val_loader, data_info


if __name__ == '__main__':
    # Test data generation
    print("Testing data generation...")
    
    # Test polynomial data
    X, y = generate_polynomial_data(100, input_dim=5, seed=42)
    print(f"Polynomial data shape: X={X.shape}, y={y.shape}")
    print(f"X range: [{X.min():.3f}, {X.max():.3f}]")
    print(f"y range: [{y.min():.3f}, {y.max():.3f}]")
    
    # Test data splitting
    X_train, y_train, X_val, y_val = split_data(X, y, train_ratio=0.8, seed=42)
    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Val set: {len(X_val)} samples")
    
    # Test dataloaders
    train_loader, val_loader, data_info = get_regression_dataloaders(
        data_type='polynomial', n_samples=200, input_dim=3, batch_size=16, seed=42
    )
    print(f"\nDataLoader info: {data_info}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
