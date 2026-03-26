"""
Visualization utilities for TensorFlow Dynamic Regression Training Project.
Provides functions to plot training metrics, predictions vs actuals, etc.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import style

# Set style for better visualization
style.use('seaborn-v0_8')

# Configure matplotlib for non-interactive backend if needed
plt.switch_backend('Agg')

def plot_training_history(history, save_path=None, show_plot=False):
    """
    Plot training and validation loss/metrics over epochs.
    
    Args:
        history: Keras history object or dictionary with metrics
        save_path: Path to save the plot (if None, won't save)
        show_plot: Whether to display the plot
    
    Returns:
        matplotlib figure object
    """
    if isinstance(history, dict):
        history_dict = history
    else:
        history_dict = history.history
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot training & validation loss
    axes[0].plot(history_dict['loss'], label='Training Loss', linewidth=2)
    if 'val_loss' in history_dict:
        axes[0].plot(history_dict['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss (MSE)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=10)
    axes[0].set_ylabel('Loss', fontsize=10)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Plot training & validation MAE
    axes[1].plot(history_dict['mae'], label='Training MAE', linewidth=2)
    if 'val_mae' in history_dict:
        axes[1].plot(history_dict['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_title('Model MAE', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=10)
    axes[1].set_ylabel('MAE', fontsize=10)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # Plot learning rate if available
    if 'lr' in history_dict:
        axes[2].plot(history_dict['lr'], label='Learning Rate', linewidth=2, color='r')
        axes[2].set_title('Learning Rate', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Epoch', fontsize=10)
        axes[2].set_ylabel('LR', fontsize=10)
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_yscale('log')
    else:
        # If no LR, plot MSE as third metric
        axes[2].plot(history_dict['mse'], label='Training MSE', linewidth=2)
        if 'val_mse' in history_dict:
            axes[2].plot(history_dict['val_mse'], label='Validation MSE', linewidth=2)
        axes[2].set_title('Model MSE', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Epoch', fontsize=10)
        axes[2].set_ylabel('MSE', fontsize=10)
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
    
    # Show plot if requested
    if show_plot:
        plt.show()
    
    return fig

def plot_predictions_vs_actuals(y_true, y_pred, save_path=None, show_plot=False, title='Predictions vs Actuals'):
    """
    Plot scatter plot of predictions vs actual values.
    
    Args:
        y_true: Array of true values
        y_pred: Array of predicted values
        save_path: Path to save the plot (if None, won't save)
        show_plot: Whether to display the plot
        title: Plot title
    
    Returns:
        matplotlib figure object
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Scatter plot
    ax1.scatter(y_true, y_pred, alpha=0.6, s=50, edgecolors='w', linewidth=0.5)
    
    # Add perfect prediction line
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax1.set_title(title, fontsize=12, fontweight='bold')
    ax1.set_xlabel('Actual Values', fontsize=10)
    ax1.set_ylabel('Predicted Values', fontsize=10)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Add regression line
    z = np.polyfit(y_true.flatten(), y_pred.flatten(), 1)
    p = np.poly1d(z)
    ax1.plot(y_true, p(y_true), 'g-', linewidth=1.5, label=f'Regression Line (y={z[0]:.3f}x+{z[1]:.3f})')
    ax1.legend(fontsize=10)
    
    # Residual plot
    residuals = y_pred - y_true
    ax2.scatter(y_pred, residuals, alpha=0.6, s=50, edgecolors='w', linewidth=0.5, color='orange')
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax2.set_title('Residual Plot', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Predicted Values', fontsize=10)
    ax2.set_ylabel('Residuals', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Prediction plot saved to: {save_path}")
    
    # Show plot if requested
    if show_plot:
        plt.show()
    
    return fig

def plot_error_distribution(y_true, y_pred, save_path=None, show_plot=False):
    """
    Plot distribution of prediction errors.
    
    Args:
        y_true: Array of true values
        y_pred: Array of predicted values
        save_path: Path to save the plot (if None, won't save)
        show_plot: Whether to display the plot
    
    Returns:
        matplotlib figure object
    """
    errors = y_pred.flatten() - y_true.flatten()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Histogram
    ax1.hist(errors, bins=30, edgecolor='black', alpha=0.7)
    ax1.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax1.set_title('Distribution of Prediction Errors', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Prediction Error', fontsize=10)
    ax1.set_ylabel('Frequency', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Box plot
    ax2.boxplot(errors, vert=True, patch_artist=True)
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax2.set_title('Box Plot of Prediction Errors', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Prediction Error', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Add statistics text
    stats_text = f'Mean Error: {np.mean(errors):.4f}\n'
    stats_text += f'Std Dev: {np.std(errors):.4f}\n'
    stats_text += f'MAE: {np.mean(np.abs(errors)):.4f}\n'
    stats_text += f'RMSE: {np.sqrt(np.mean(errors**2)):.4f}'
    
    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save plot if path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error distribution plot saved to: {save_path}")
    
    # Show plot if requested
    if show_plot:
        plt.show()
    
    return fig

def generate_training_summary(trainer, save_dir=None):
    """
    Generate a complete training summary with all plots and metrics.
    
    Args:
        trainer: RegressionTrainer instance
        save_dir: Directory to save plots (defaults to METRICS_DIR)
    """
    from config import METRICS_DIR
    
    if save_dir is None:
        save_dir = METRICS_DIR
    
    timestamp = trainer.training_timestamp
    
    # Plot training history
    if trainer.history:
        history_path = os.path.join(save_dir, f'training_history_{timestamp}.png')
        plot_training_history(trainer.history, save_path=history_path)
    
    # Generate predictions on validation data
    y_val_scaled = trainer.data['y_val']
    y_pred_scaled = trainer.model.predict(trainer.data['X_val'], verbose=0)
    
    # Inverse transform to get actual values
    y_val = trainer.data['scaler_y'].inverse_transform(y_val_scaled)
    y_pred = trainer.data['scaler_y'].inverse_transform(y_pred_scaled)
    
    # Plot predictions vs actuals
    pred_plot_path = os.path.join(save_dir, f'predictions_vs_actuals_{timestamp}.png')
    plot_predictions_vs_actuals(y_val, y_pred, save_path=pred_plot_path)
    
    # Plot error distribution
    error_plot_path = os.path.join(save_dir, f'error_distribution_{timestamp}.png')
    plot_error_distribution(y_val, y_pred, save_path=error_plot_path)
    
    print(f"\nAll visualization plots saved to: {save_dir}")
