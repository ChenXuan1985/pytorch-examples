"""
Dynamic Regression Model

This module implements a dynamic neural network for regression tasks.
Inspired by nn/dynamic_net.py, it showcases PyTorch's dynamic computation graph
capabilities by allowing variable network depth during each forward pass.
"""

import random
import torch
import torch.nn as nn


class DynamicRegressionNet(nn.Module):
    """
    A dynamic fully-connected network for regression tasks.
    
    The network has a fixed input layer and output layer, but the number of
    hidden layers can vary dynamically during each forward pass. This showcases
    PyTorch's ability to handle dynamic computation graphs.
    
    Args:
        input_dim: Dimension of input features
        hidden_dim: Dimension of hidden layers
        output_dim: Dimension of output (1 for scalar regression)
        min_layers: Minimum number of hidden layers
        max_layers: Maximum number of hidden layers
    """
    
    def __init__(self, input_dim, hidden_dim, output_dim, min_layers=1, max_layers=4):
        super(DynamicRegressionNet, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.min_layers = min_layers
        self.max_layers = max_layers
        
        # Input layer: transforms input to hidden dimension
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        
        # Dynamic hidden layers: shared weights for variable depth
        self.hidden_layer = nn.Linear(hidden_dim, hidden_dim)
        
        # Output layer: transforms hidden to output dimension
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
        # Activation function
        self.activation = nn.ReLU()
        
    def forward(self, x, num_layers=None):
        """
        Forward pass with dynamic layer depth.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            num_layers: Number of hidden layers to use. If None, randomly chosen.
        
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        # Input transformation
        h = self.activation(self.input_layer(x))
        
        # Dynamic hidden layers
        if num_layers is None:
            num_layers = random.randint(self.min_layers, self.max_layers)
        
        # Apply hidden layers with shared weights
        for _ in range(num_layers):
            h = self.activation(self.hidden_layer(h))
        
        # Output transformation
        output = self.output_layer(h)
        
        return output
    
    def get_model_info(self):
        """Return model configuration information."""
        return {
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.output_dim,
            'min_layers': self.min_layers,
            'max_layers': self.max_layers,
            'total_parameters': sum(p.numel() for p in self.parameters())
        }


class StaticRegressionNet(nn.Module):
    """
    A static fully-connected network for regression tasks (baseline comparison).
    
    This model has a fixed architecture for comparison with the dynamic model.
    """
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2):
        super(StaticRegressionNet, self).__init__()
        
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)
    
    def get_model_info(self):
        """Return model configuration information."""
        return {
            'total_parameters': sum(p.numel() for p in self.parameters())
        }
