"""
Configuration module for TensorFlow Dynamic Regression Project.
"""

from typing import List, Dict, Any
import json


class Config:
    """Training configuration with default values."""
    
    def __init__(self, 
                 epochs: int = 100,
                 learning_rate: float = 0.001,
                 hidden_sizes: List[int] = None,
                 batch_size: int = 32,
                 seed: int = 42,
                 input_dim: int = 10,
                 output_dim: int = 1,
                 train_samples: int = 1000,
                 val_samples: int = 200,
                 noise_level: float = 0.1,
                 dropout_rate: float = 0.1,
                 use_batch_norm: bool = True,
                 save_dir: str = "./results"):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.hidden_sizes = hidden_sizes or [64, 32]
        self.batch_size = batch_size
        self.seed = seed
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.train_samples = train_samples
        self.val_samples = val_samples
        self.noise_level = noise_level
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.save_dir = save_dir
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'epochs': self.epochs,
            'learning_rate': self.learning_rate,
            'hidden_sizes': self.hidden_sizes,
            'batch_size': self.batch_size,
            'seed': self.seed,
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'train_samples': self.train_samples,
            'val_samples': self.val_samples,
            'noise_level': self.noise_level,
            'dropout_rate': self.dropout_rate,
            'use_batch_norm': self.use_batch_norm,
            'save_dir': self.save_dir
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        return cls(**config_dict)
    
    def save(self, filepath: str):
        """Save configuration to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'Config':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            return cls.from_dict(json.load(f))
