"""
Model definition module for TensorFlow Dynamic Regression Project.
"""

from typing import List
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class DynamicRegressionModel(keras.Model):
    """
    A configurable dynamic regression model.
    
    The architecture can be configured with variable number of hidden layers
    and different hidden sizes, demonstrating dynamic network construction.
    """
    
    def __init__(self, 
                 input_dim: int,
                 output_dim: int,
                 hidden_sizes: List[int],
                 activation: str = 'relu',
                 dropout_rate: float = 0.1,
                 use_batch_norm: bool = True,
                 name: str = "DynamicRegressor"):
        super(DynamicRegressionModel, self).__init__(name=name)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_sizes = hidden_sizes
        self.activation_name = activation
        self.dropout_rate = dropout_rate
        self.use_batch_norm_flag = use_batch_norm
        
        # Build dynamic hidden layers
        self.hidden_layers = []
        for i, hidden_size in enumerate(hidden_sizes):
            self.hidden_layers.append(
                layers.Dense(
                    hidden_size,
                    activation=None,
                    name=f'hidden_{i+1}'
                )
            )
            if use_batch_norm:
                self.hidden_layers.append(layers.BatchNormalization(name=f'bn_{i+1}'))
            self.hidden_layers.append(layers.Activation(activation, name=f'{activation}_{i+1}'))
            if dropout_rate > 0:
                self.hidden_layers.append(layers.Dropout(dropout_rate, name=f'dropout_{i+1}'))
        
        # Output layer
        self.output_layer = layers.Dense(output_dim, name='output')
    
    def call(self, inputs, training=None):
        """Forward pass through the network."""
        x = inputs
        for layer in self.hidden_layers:
            if isinstance(layer, (layers.BatchNormalization, layers.Dropout)):
                x = layer(x, training=training)
            else:
                x = layer(x)
        return self.output_layer(x)
    
    def get_config(self):
        """Get model configuration for serialization."""
        return {
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'hidden_sizes': self.hidden_sizes,
            'activation': self.activation_name,
            'dropout_rate': self.dropout_rate,
            'use_batch_norm': self.use_batch_norm_flag
        }
