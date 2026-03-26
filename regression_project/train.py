"""
Training Script for Dynamic Regression Model

This script provides a complete training pipeline for the dynamic regression model,
including training, validation, metrics tracking, and checkpoint saving.

Usage:
    python train.py --epochs 100 --lr 0.001 --hidden_size 64 --seed 42
"""

import os
import json
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim

from model import DynamicRegressionNet, StaticRegressionNet
from data_generator import get_regression_dataloaders, set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Dynamic Regression Model')
    
    # Model parameters
    parser.add_argument('--input_dim', type=int, default=10, help='Input feature dimension')
    parser.add_argument('--hidden_size', type=int, default=64, help='Hidden layer dimension')
    parser.add_argument('--output_dim', type=int, default=1, help='Output dimension')
    parser.add_argument('--min_layers', type=int, default=1, help='Minimum number of hidden layers')
    parser.add_argument('--max_layers', type=int, default=4, help='Maximum number of hidden layers')
    parser.add_argument('--use_dynamic', action='store_true', default=True, help='Use dynamic model')
    parser.add_argument('--use_static', action='store_true', default=False, help='Use static model (baseline)')
    
    # Data parameters
    parser.add_argument('--data_type', type=str, default='polynomial', choices=['polynomial', 'sinusoidal'])
    parser.add_argument('--n_samples', type=int, default=1000, help='Total number of samples')
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Training data ratio')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--noise_std', type=float, default=0.1, help='Noise standard deviation')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay (L2 regularization)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='results', help='Output directory for results')
    parser.add_argument('--save_every', type=int, default=20, help='Save checkpoint every N epochs')
    
    return parser.parse_args()


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    return avg_loss


def validate(model, val_loader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    total_mae = 0.0
    n_batches = 0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # Forward pass
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            
            # Compute MAE
            mae = torch.abs(y_pred - y_batch).mean()
            
            total_loss += loss.item()
            total_mae += mae.item()
            n_batches += 1
    
    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    avg_mae = total_mae / n_batches if n_batches > 0 else 0.0
    
    return avg_loss, avg_mae


def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, filepath)


def save_metrics(history, filepath):
    """Save training history to JSON."""
    with open(filepath, 'w') as f:
        json.dump(history, f, indent=2)


def print_progress(epoch, epochs, train_loss, val_loss, val_mae, start_time):
    """Print training progress."""
    elapsed = time.time() - start_time
    print(f"Epoch [{epoch:3d}/{epochs}] | "
          f"Train Loss: {train_loss:.6f} | "
          f"Val Loss: {val_loss:.6f} | "
          f"Val MAE: {val_mae:.6f} | "
          f"Time: {elapsed:.2f}s")


def main():
    # Parse arguments
    args = parse_args()
    
    # Set random seed for reproducibility
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device (CPU only)
    device = torch.device('cpu')
    print(f"Using device: {device}")
    print(f"Configuration: {args}\n")
    
    # Prepare data
    print("Preparing data...")
    train_loader, val_loader, data_info = get_regression_dataloaders(
        data_type=args.data_type,
        n_samples=args.n_samples,
        input_dim=args.input_dim,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        noise_std=args.noise_std,
        seed=args.seed
    )
    print(f"Data info: {data_info}\n")
    
    # Create model
    if args.use_static:
        print("Using Static Regression Model (baseline)")
        model = StaticRegressionNet(args.input_dim, args.hidden_size, args.output_dim)
    else:
        print("Using Dynamic Regression Model")
        model = DynamicRegressionNet(
            args.input_dim, args.hidden_size, args.output_dim,
            min_layers=args.min_layers, max_layers=args.max_layers
        )
    
    model = model.to(device)
    model_info = model.get_model_info()
    print(f"Model info: {model_info}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}\n")
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Training history
    history = {
        'config': vars(args),
        'data_info': data_info,
        'model_info': model_info,
        'train_loss': [],
        'val_loss': [],
        'val_mae': []
    }
    
    # Training loop
    print("Starting training...")
    print("-" * 80)
    start_time = time.time()
    best_val_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_mae = validate(model, val_loader, criterion, device)
        
        # Record metrics
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_mae)
        
        # Print progress
        print_progress(epoch, args.epochs, train_loss, val_loss, val_mae, epoch_start)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_checkpoint_path = os.path.join(args.output_dir, 'best_model.pt')
            save_checkpoint(model, optimizer, epoch, {'val_loss': val_loss, 'val_mae': val_mae}, best_checkpoint_path)
        
        # Save checkpoint periodically
        if epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pt')
            save_checkpoint(model, optimizer, epoch, {'val_loss': val_loss, 'val_mae': val_mae}, checkpoint_path)
    
    print("-" * 80)
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f}s")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    # Save final model
    final_checkpoint_path = os.path.join(args.output_dir, 'final_model.pt')
    save_checkpoint(model, optimizer, args.epochs, 
                   {'val_loss': history['val_loss'][-1], 'val_mae': history['val_mae'][-1]}, 
                   final_checkpoint_path)
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.json')
    save_metrics(history, history_path)
    
    # Save summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'config': vars(args),
        'data_info': data_info,
        'model_info': model_info,
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'final_val_mae': history['val_mae'][-1],
        'best_val_loss': best_val_loss,
        'total_training_time': total_time
    }
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {args.output_dir}/")
    print(f"  - best_model.pt: Best model checkpoint")
    print(f"  - final_model.pt: Final model checkpoint")
    print(f"  - training_history.json: Training metrics history")
    print(f"  - summary.json: Training summary")
    
    return history


if __name__ == '__main__':
    main()
