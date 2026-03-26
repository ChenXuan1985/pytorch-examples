"""
Configuration settings for TensorFlow Dynamic Regression Training Project.
All hyperparameters and training settings can be configured here.
"""

import os

# Base directory for saving results
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

# Default training configuration
DEFAULT_CONFIG = {
    # Data parameters
    'input_dim': 20,
    'output_dim': 1,
    'num_samples': 2000,
    'train_ratio': 0.8,
    'noise_level': 0.1,
    
    # Model architecture parameters
    'hidden_sizes': [64, 32],  # List of hidden layer sizes (dynamic)
    'activation': 'relu',      # Activation function: 'relu', 'tanh', 'sigmoid'
    'use_bias': True,
    'dropout_rate': 0.2,
    'use_batch_norm': True,
    
    # Training parameters
    'batch_size': 32,
    'learning_rate': 0.001,
    'epochs': 100,
    'seed': 42,
    
    # Optimizer settings
    'optimizer': 'adam',       # 'adam', 'sgd', 'rmsprop'
    'momentum': 0.9,           # For SGD/RMSProp
    
    # Loss and metrics
    'loss_function': 'mse',    # 'mse', 'mae', 'huber'
    
    # Callback settings
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
    'reduce_lr_factor': 0.5,
    
    # Logging and saving
    'save_checkpoints': True,
    'save_best_only': True,
    'verbose': 1,
}

# Create necessary directories
for directory in [RESULTS_DIR, CHECKPOINT_DIR, METRICS_DIR]:
    os.makedirs(directory, exist_ok=True)
