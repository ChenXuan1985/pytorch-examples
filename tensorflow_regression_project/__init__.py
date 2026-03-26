"""
TensorFlow Dynamic Regression Training Project

A mini training project demonstrating dynamic neural network training with TensorFlow 2.x.
"""

from .config import Config
from .data import DataGenerator
from .model import DynamicRegressionModel
from .trainer import Trainer

__version__ = "1.0.0"
__all__ = ['Config', 'DataGenerator', 'DynamicRegressionModel', 'Trainer']
