"""
PyTorch: Dynamic Regression Training Project

A complete small-scale machine learning project based on dynamic computational graphs.
Features: dynamic layer depth, train/validation split, metrics tracking, model checkpointing,
and configurable training parameters.

This example demonstrates how to build a complete training pipeline while
retaining the flexibility of PyTorch's dynamic computation graph.

To run:
    python nn/dynamic_regression.py

To run with custom parameters:
    python nn/dynamic_regression.py --epochs 150 --hidden_size 128

Results will be saved in the 'nn/results/' directory by default.
"""

import os
import json
import random
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


class RegressionDataset(Dataset):
    """Custom Dataset for regression tasks with synthetic non-linear data."""
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class DynamicRegressionNet(nn.Module):
    """
    A dynamic regression network that uses a random number of hidden layers
    during each forward pass. This demonstrates the flexibility of PyTorch's
    dynamic computation graph.
    
    During each forward pass, the network randomly selects between 1-4 hidden
    layers, reusing the same weight matrix for all middle layers.
    """
    def __init__(self, input_size, hidden_size, output_size, min_layers=1, max_layers=4):
        super(DynamicRegressionNet, self).__init__()
        self.input_linear = nn.Linear(input_size, hidden_size)
        self.middle_linear = nn.Linear(hidden_size, hidden_size)
        self.output_linear = nn.Linear(hidden_size, output_size)
        self.activation = nn.ReLU()
        self.min_layers = min_layers
        self.max_layers = max_layers
        
    def forward(self, x):
        """
        Forward pass with dynamically determined number of hidden layers.
        Returns both the prediction and the number of layers used.
        """
        h = self.activation(self.input_linear(x))
        
        num_layers = random.randint(self.min_layers, self.max_layers)
        for _ in range(num_layers):
            h = self.activation(self.middle_linear(h))
            
        y_pred = self.output_linear(h)
        return y_pred, num_layers


def generate_data(n_samples=1000, input_dim=10, noise=0.1, test_size=0.2, random_seed=42):
    """Generate reproducible synthetic regression data with complex non-linear relationships."""
    np.random.seed(random_seed)
    
    X = np.random.randn(n_samples, input_dim)
    y = (np.sin(X[:, 0]) + 
         np.power(X[:, 1], 2) + 
         np.log(np.power(X[:, 2], 2) + 1) + 
         np.tanh(X[:, 3]) * 2 + 
         X[:, 4] * X[:, 5] + 
         np.random.normal(0, noise, n_samples))
    y = y.reshape(-1, 1)
    
    split_idx = int(n_samples * (1 - test_size))
    return (X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:])


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train the model for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    
    for batch_X, batch_y in dataloader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs, _ = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * batch_X.size(0)
        total_samples += batch_X.size(0)
    
    return total_loss / total_samples


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model and return loss and R-squared metric."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in dataloader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            outputs, _ = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item() * batch_X.size(0)
            total_samples += batch_X.size(0)
            
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(batch_y.cpu().numpy())
    
    avg_loss = total_loss / total_samples
    y_pred, y_true = np.array(all_preds), np.array(all_targets)
    ss_res = np.sum(np.square(y_true - y_pred))
    ss_tot = np.sum(np.square(y_true - np.mean(y_true)))
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return avg_loss, float(r2)


def save_checkpoint(save_dir, model, metrics, config):
    """Save model checkpoint and training metrics to disk."""
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model
    model_path = os.path.join(save_dir, f"model_{timestamp}.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, model_path)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config
    }, os.path.join(save_dir, "model_latest.pth"))
    
    # Save metrics
    metrics_path = os.path.join(save_dir, f"metrics_{timestamp}.json")
    metrics['timestamp'] = timestamp
    metrics['model_path'] = model_path
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    with open(os.path.join(save_dir, "metrics_latest.json"), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return model_path, metrics_path


def print_training_header():
    """Print a formatted header for training progress."""
    print("=" * 70)
    print(f"{'Epoch':^6} | {'Train Loss':^12} | {'Val Loss':^12} | {'R²':^8} | {'Layers':^8}")
    print("=" * 70)


def main(config):
    # Set random seeds for reproducibility
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_cuda') else 'cpu')
    print(f"Using device: {device}")
    
    # Data preparation
    print("\n=== Generating Data ===")
    X_train, X_val, y_train, y_val = generate_data(
        n_samples=config['n_samples'],
        input_dim=config['input_dim'],
        noise=config['noise'],
        test_size=config['test_size'],
        random_seed=config['seed']
    )
    print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}")
    
    train_loader = DataLoader(RegressionDataset(X_train, y_train), 
                            batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(RegressionDataset(X_val, y_val), 
                          batch_size=config['batch_size'], shuffle=False)
    
    # Model initialization
    print("\n=== Initializing Model ===")
    model = DynamicRegressionNet(
        input_size=config['input_dim'],
        hidden_size=config['hidden_size'],
        output_size=1,
        min_layers=config['min_layers'],
        max_layers=config['max_layers']
    ).to(device)
    print(f"Dynamic Regression Network: hidden layers range [{config['min_layers']}, {config['max_layers']}]")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Training setup
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'],
                         weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    # Training loop
    print("\n=== Starting Training ===")
    print(f"Total Epochs: {config['epochs']}")
    print_training_header()
    
    best_val_loss = float('inf')
    best_r2 = -float('inf')
    metrics_history = {'train_loss': [], 'val_loss': [], 'val_r2': []}
    sample_layer_count = []
    
    for epoch in range(config['epochs']):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_r2 = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        metrics_history['train_loss'].append(train_loss)
        metrics_history['val_loss'].append(val_loss)
        metrics_history['val_r2'].append(val_r2)
        
        # Track sample layer counts for reporting
        with torch.no_grad():
            _, layers = model(torch.randn(1, config['input_dim']).to(device))
            sample_layer_count.append(layers)
        
        best_val_loss = min(best_val_loss, val_loss)
        best_r2 = max(best_r2, val_r2)
        
        if (epoch + 1) % config['print_interval'] == 0 or epoch == 0:
            avg_layers = sum(sample_layer_count[-config['print_interval']:]) / min(config['print_interval'], len(sample_layer_count))
            print(f"{epoch+1:^6d} | {train_loss:^12.4f} | {val_loss:^12.4f} | {val_r2:^8.4f} | {avg_layers:^8.1f}")
    
    print("=" * 70)
    print(f"\nTraining Complete!")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best Validation R²: {best_r2:.4f}")
    
    # Save results
    print("\n=== Saving Results ===")
    final_metrics = {
        'best_val_loss': float(best_val_loss),
        'best_val_r2': float(best_r2),
        'final_train_loss': float(train_loss),
        'final_val_loss': float(val_loss),
        'final_val_r2': float(val_r2),
        'history': metrics_history,
        'config': config
    }
    
    model_path, metrics_path = save_checkpoint(config['save_dir'], model, final_metrics, config)
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='PyTorch Dynamic Regression Training Project')
    parser.add_argument('--epochs', type=int, default=100, help='number of training epochs')
    parser.add_argument('--learning_rate', '--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--hidden_size', type=int, default=64, help='hidden layer size')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--seed', type=int, default=42, help='random seed for reproducibility')
    parser.add_argument('--save_dir', type=str, default=os.path.join(os.path.dirname(__file__), 'results'), 
                        help='directory to save results')
    
    args = parser.parse_args()
    
    config = {
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'hidden_size': args.hidden_size,
        'batch_size': args.batch_size,
        'seed': args.seed,
        'input_dim': 10,
        'n_samples': 2000,
        'noise': 0.1,
        'test_size': 0.2,
        'min_layers': 1,
        'max_layers': 4,
        'weight_decay': 1e-5,
        'print_interval': 10,
        'save_dir': args.save_dir,
        'use_cuda': False
    }
    
    main(config)
