"""
Main training script for TensorFlow Dynamic Regression Project (TensorFlow 1.x).
Run this script to start training with custom configurations.

Usage:
    python train.py
    python train.py --epochs 200 --hidden_sizes 128 64 32 --learning_rate 0.0005
"""

import argparse
import sys
import os

# Add the tensorflow directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DEFAULT_CONFIG
from trainer import RegressionTrainer
from visualization import generate_training_summary

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='TensorFlow Dynamic Regression Training')
    
    # Data parameters
    parser.add_argument('--input_dim', type=int, default=DEFAULT_CONFIG['input_dim'],
                        help='Input dimension (default: 20)')
    parser.add_argument('--output_dim', type=int, default=DEFAULT_CONFIG['output_dim'],
                        help='Output dimension (default: 1)')
    parser.add_argument('--num_samples', type=int, default=DEFAULT_CONFIG['num_samples'],
                        help='Number of samples (default: 2000)')
    parser.add_argument('--train_ratio', type=float, default=DEFAULT_CONFIG['train_ratio'],
                        help='Train data ratio (default: 0.8)')
    parser.add_argument('--noise_level', type=float, default=DEFAULT_CONFIG['noise_level'],
                        help='Noise level in data (default: 0.1)')
    
    # Model architecture
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=DEFAULT_CONFIG['hidden_sizes'],
                        help='Hidden layer sizes (default: [64, 32])')
    parser.add_argument('--activation', type=str, default=DEFAULT_CONFIG['activation'],
                        help='Activation function (default: relu)')
    parser.add_argument('--use_bias', type=bool, default=DEFAULT_CONFIG['use_bias'],
                        help='Use bias in layers (default: True)')
    parser.add_argument('--dropout_rate', type=float, default=DEFAULT_CONFIG['dropout_rate'],
                        help='Dropout rate (default: 0.2)')
    parser.add_argument('--use_batch_norm', type=bool, default=DEFAULT_CONFIG['use_batch_norm'],
                        help='Use batch normalization (default: True)')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=DEFAULT_CONFIG['batch_size'],
                        help='Batch size (default: 32)')
    parser.add_argument('--learning_rate', type=float, default=DEFAULT_CONFIG['learning_rate'],
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG['epochs'],
                        help='Number of epochs (default: 100)')
    parser.add_argument('--seed', type=int, default=DEFAULT_CONFIG['seed'],
                        help='Random seed (default: 42)')
    
    # Optimizer settings
    parser.add_argument('--optimizer', type=str, default=DEFAULT_CONFIG['optimizer'],
                        help='Optimizer type (default: adam)')
    parser.add_argument('--momentum', type=float, default=DEFAULT_CONFIG['momentum'],
                        help='Momentum for SGD/RMSProp (default: 0.9)')
    
    # Loss function
    parser.add_argument('--loss_function', type=str, default=DEFAULT_CONFIG['loss_function'],
                        help='Loss function (default: mse)')
    
    # Callback settings
    parser.add_argument('--early_stopping_patience', type=int, default=DEFAULT_CONFIG['early_stopping_patience'],
                        help='Early stopping patience (default: 10)')
    parser.add_argument('--reduce_lr_patience', type=int, default=DEFAULT_CONFIG['reduce_lr_patience'],
                        help='Reduce LR on plateau patience (default: 5)')
    
    return parser.parse_args()

def print_model_summary(config):
    """Print model architecture summary."""
    print("\nModel Architecture Summary:")
    print("=" * 60)
    print(f"Input Dimension: {config['input_dim']}")
    print(f"Output Dimension: {config['output_dim']}")
    print(f"Hidden Layers: {config['hidden_sizes']}")
    print(f"Activation: {config['activation']}")
    print(f"Dropout Rate: {config['dropout_rate']}")
    print(f"Batch Normalization: {config['use_batch_norm']}")
    
    # Calculate approximate parameter count
    total_params = 0
    prev_size = config['input_dim']
    
    for hidden_size in config['hidden_sizes']:
        # Weights + bias
        layer_params = prev_size * hidden_size + (hidden_size if config['use_bias'] else 0)
        total_params += layer_params
        if config['use_batch_norm']:
            total_params += 2 * hidden_size  # Gamma and beta
        prev_size = hidden_size
    
    # Output layer
    total_params += prev_size * config['output_dim'] + (config['output_dim'] if config['use_bias'] else 0)
    
    print(f"Approximate Trainable Parameters: {total_params:,}")
    print("=" * 60)

def main():
    """Main training function."""
    # Parse command line arguments
    args = parse_args()
    
    # Create configuration dictionary
    config = DEFAULT_CONFIG.copy()
    config.update(vars(args))
    
    # Print model summary
    print_model_summary(config)
    
    # Initialize trainer
    trainer = RegressionTrainer(config)
    
    try:
        # Start training
        history = trainer.train()
        
        # Evaluate model
        evaluation_results = trainer.evaluate()
        
        # Generate visualization summary
        generate_training_summary(trainer)
        
        # Print final summary
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        print(f"Final Training Loss: {history['loss'][-1]:.6f}")
        print(f"Final Validation Loss: {history['val_loss'][-1]:.6f}")
        print(f"Best Validation Loss: {min(history['val_loss']):.6f}")
        print("\nFinal Evaluation Metrics:")
        for name, value in evaluation_results.items():
            print(f"  {name}: {value:.6f}")
        print("=" * 60)
        print("\nResults saved in tf_regression_project/results/ directory")
        print("Checkpoints: tf_regression_project/results/checkpoints/")
        print("Metrics & Plots: tf_regression_project/results/metrics/")
        print("=" * 60)
    
    finally:
        # Ensure session is closed
        trainer.close()

if __name__ == '__main__':
    main()
