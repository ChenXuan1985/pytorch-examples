# PyTorch: Dynamic Regression Training Project

This is a complete, small-scale machine learning project demonstrating how to build a 
regression model using PyTorch's dynamic computation graph. It extends the ideas from 
`dynamic_net.py` into a fully-functional training pipeline.

## Overview

This project implements a dynamic regression network that randomly uses between 1-4 
hidden layers during each forward pass. This showcases PyTorch's ability to handle 
dynamic control flow within neural networks.

## Features

- **Dynamic Network Architecture**: Random number of hidden layers (1-4) per forward pass
- **Train/Validation Split**: 80% training, 20% validation with synthetic non-linear data
- **Training Monitoring**: Real-time metrics including Loss and R-squared (R²)
- **Model Checkpointing**: Save and load model states
- **Metrics Persistence**: Training history and results saved as JSON
- **Configurable Parameters**: Easy to adjust epochs, learning rate, hidden size, etc.

## Quick Start

### Basic Usage
```bash
cd nn
python dynamic_regression.py
```

### Custom Parameters
```bash
# Train with custom settings
python dynamic_regression.py --epochs 150 --learning_rate 0.0005 --hidden_size 128

# Specify a different random seed and save directory
python dynamic_regression.py --seed 1234 --batch_size 64 --save_dir ./my_results
```

### Available Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 100 | Number of training epochs |
| `--learning_rate`, `--lr` | 0.001 | Learning rate for optimizer |
| `--hidden_size` | 64 | Number of neurons in hidden layers |
| `--batch_size` | 32 | Batch size for training |
| `--seed` | 42 | Random seed for reproducibility |
| `--save_dir` | ./results | Directory to save models and metrics |

## Output Explanation

### Training Progress
```
======================================================================
 Epoch |  Train Loss  |   Val Loss   |    R²    |  Layers  
======================================================================
   1   |     5.7499   |     4.7374   |  0.1424  |   2.5   
  10   |     0.5325   |     0.7223   |  0.8692  |   2.3   
  20   |     0.2627   |     0.4329   |  0.9216  |   2.4   
======================================================================
```

- **Train Loss**: Mean Squared Error (MSE) on the training set
- **Val Loss**: MSE on the validation set
- **R²**: Coefficient of determination (1.0 = perfect prediction)
- **Layers**: Average number of hidden layers used in forward passes (sampled)

### Saved Files

After training, the following files will be created in the `results/` directory:

| File | Description |
|------|-------------|
| `model_*.pth` | Model checkpoint with timestamp |
| `model_latest.pth` | Latest model checkpoint for easy loading |
| `metrics_*.json` | Training metrics and configuration |
| `metrics_latest.json` | Latest training metrics |

## Loading a Trained Model

```python
import torch
from dynamic_regression import DynamicRegressionNet

# Load checkpoint
checkpoint = torch.load('results/model_latest.pth')
config = checkpoint['config']

# Create and load model
model = DynamicRegressionNet(
    input_size=config['input_dim'],
    hidden_size=config['hidden_size'],
    output_size=1
)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Make a prediction
with torch.no_grad():
    sample_input = torch.randn(1, config['input_dim'])
    prediction, num_layers = model(sample_input)
    print(f"Prediction: {prediction.item():.4f}")
    print(f"Layers used: {num_layers}")
```

## Metrics File Structure

The `metrics_latest.json` file contains:

```json
{
  "best_val_loss": 0.4329,
  "best_val_r2": 0.9216,
  "final_train_loss": 0.2627,
  "final_val_loss": 0.4329,
  "final_val_r2": 0.9216,
  "history": {
    "train_loss": [...],
    "val_loss": [...],
    "val_r2": [...]
  },
  "config": {...},
  "timestamp": "20240101_120000",
  "model_path": "./results/model_20240101_120000.pth"
}
```

## Comparison to `dynamic_net.py`

| Feature | `dynamic_net.py` | This Project |
|---------|------------------|--------------|
| Dynamic layers | ✅ | ✅ (Configurable range) |
| Train/Val split | ❌ | ✅ |
| Validation metrics | ❌ | ✅ (MSE, R²) |
| Model saving | ❌ | ✅ |
| Metrics logging | ❌ | ✅ |
| Command-line args | ❌ | ✅ |
| Learning rate scheduling | ❌ | ✅ |
| Reproducible seeds | ❌ | ✅ |
