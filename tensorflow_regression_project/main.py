"""
Main entry point for TensorFlow Dynamic Regression Training Project.
"""

import os
import argparse

import numpy as np
import tensorflow as tf

from config import Config
from data import DataGenerator
from model import DynamicRegressionModel
from trainer import Trainer

# Set TensorFlow to use CPU only (ensure GPU doesn't interfere)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='TensorFlow Dynamic Regression Training Project'
    )
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--hidden-sizes', type=int, nargs='+', default=[64, 32],
                        help='Hidden layer sizes (e.g., 128 64 32)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--dropout-rate', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--no-batch-norm', action='store_true',
                        help='Disable batch normalization')
    parser.add_argument('--save-dir', type=str, default='./results',
                        help='Directory to save results')
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Create configuration
    config = Config(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        hidden_sizes=args.hidden_sizes,
        batch_size=args.batch_size,
        seed=args.seed,
        dropout_rate=args.dropout_rate,
        use_batch_norm=not args.no_batch_norm,
        save_dir=args.save_dir
    )
    
    # Set random seeds for reproducibility
    np.random.seed(config.seed)
    tf.random.set_seed(config.seed)
    
    # Generate data
    print("Generating synthetic regression data...")
    data_gen = DataGenerator(seed=config.seed)
    X_train, y_train, X_val, y_val = data_gen.generate_train_val_split(
        train_samples=config.train_samples,
        val_samples=config.val_samples,
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        noise_level=config.noise_level
    )
    
    # Create model
    print(f"\nCreating model with architecture: {config.hidden_sizes}")
    model = DynamicRegressionModel(
        input_dim=config.input_dim,
        output_dim=config.output_dim,
        hidden_sizes=config.hidden_sizes,
        activation='relu',
        dropout_rate=config.dropout_rate,
        use_batch_norm=config.use_batch_norm
    )
    
    # Build model by calling it once
    _ = model(tf.zeros((1, config.input_dim)))
    model.summary()
    
    # Create trainer and train
    trainer = Trainer(model, config, save_dir=config.save_dir)
    history = trainer.fit(X_train, y_train, X_val, y_val)
    
    # Save results
    trainer.save_results()
    
    # Final evaluation
    print("\nFinal Evaluation on Validation Set:")
    val_predictions = model.predict(X_val, verbose=0)
    final_mse = np.mean((y_val - val_predictions) ** 2)
    final_mae = np.mean(np.abs(y_val - val_predictions))
    print(f"  MSE: {final_mse:.6f}")
    print(f"  MAE: {final_mae:.6f}")
    
    return history


if __name__ == '__main__':
    main()
