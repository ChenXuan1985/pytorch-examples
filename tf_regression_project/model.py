"""
Dynamic Regression Model for TensorFlow 1.x.
Supports variable layer sizes, configurable activations, and common training utilities.
"""

import tensorflow as tf
import numpy as np

def get_activation(activation_name):
    """Get activation function by name."""
    activations = {
        'relu': tf.nn.relu,
        'tanh': tf.nn.tanh,
        'sigmoid': tf.nn.sigmoid,
        'leaky_relu': tf.nn.leaky_relu,
        'elu': tf.nn.elu,
        'linear': None
    }
    return activations.get(activation_name.lower(), tf.nn.relu)

def get_optimizer(optimizer_name, learning_rate, momentum=0.9):
    """Get optimizer by name with configuration."""
    optimizers_dict = {
        'adam': tf.train.AdamOptimizer(learning_rate=learning_rate),
        'sgd': tf.train.GradientDescentOptimizer(learning_rate=learning_rate),
        'rmsprop': tf.train.RMSPropOptimizer(learning_rate=learning_rate, momentum=momentum),
        'adagrad': tf.train.AdagradOptimizer(learning_rate=learning_rate)
    }
    return optimizers_dict.get(optimizer_name.lower(), tf.train.AdamOptimizer(learning_rate=learning_rate))

def get_loss_function(loss_name):
    """Get loss function by name."""
    def mse_loss(y_true, y_pred):
        return tf.reduce_mean(tf.square(y_true - y_pred))
    
    def mae_loss(y_true, y_pred):
        return tf.reduce_mean(tf.abs(y_true - y_pred))
    
    def huber_loss(y_true, y_pred, delta=1.0):
        error = y_true - y_pred
        is_small_error = tf.abs(error) <= delta
        small_error_loss = tf.square(error) / 2
        large_error_loss = delta * (tf.abs(error) - (delta / 2))
        return tf.reduce_mean(tf.where(is_small_error, small_error_loss, large_error_loss))
    
    losses_dict = {
        'mse': mse_loss,
        'mae': mae_loss,
        'huber': huber_loss
    }
    return losses_dict.get(loss_name.lower(), mse_loss)

class DynamicRegressionModel:
    """
    Dynamic regression model with configurable hidden layers and architecture (TensorFlow 1.x).
    
    Features:
    - Variable number of hidden layers with custom sizes
    - Configurable activation functions
    - Optional batch normalization and dropout
    - Easy modification and extension
    """
    
    def __init__(self, input_dim, output_dim, hidden_sizes=[64, 32], 
                 activation='relu', use_bias=True, dropout_rate=0.2, 
                 use_batch_norm=True):
        """
        Initialize the dynamic regression model.
        
        Args:
            input_dim: Number of input features
            output_dim: Number of output targets
            hidden_sizes: List of integers defining hidden layer sizes (e.g., [64, 32, 16])
            activation: Activation function to use
            use_bias: Whether to use bias in dense layers
            dropout_rate: Dropout rate (0 = no dropout)
            use_batch_norm: Whether to use batch normalization
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_sizes = hidden_sizes
        self.activation_fn = get_activation(activation)
        self.use_bias = use_bias
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # Placeholders
        self.X = tf.placeholder(tf.float32, [None, input_dim], name='X')
        self.y = tf.placeholder(tf.float32, [None, output_dim], name='y')
        self.training = tf.placeholder(tf.bool, name='training')
        
        # Build model
        self._build_model()
        
    def _build_model(self):
        """Build the model graph."""
        x = self.X
        
        # Build hidden layers dynamically
        for i, hidden_size in enumerate(self.hidden_sizes):
            # Dense layer
            x = tf.layers.dense(
                x,
                hidden_size,
                use_bias=self.use_bias,
                name=f'hidden_dense_{i}'
            )
            
            # Batch normalization
            if self.use_batch_norm:
                x = tf.layers.batch_normalization(
                    x,
                    training=self.training,
                    name=f'batch_norm_{i}'
                )
            
            # Activation
            if self.activation_fn is not None:
                x = self.activation_fn(x)
            
            # Dropout
            if self.dropout_rate > 0:
                x = tf.layers.dropout(
                    x,
                    rate=self.dropout_rate,
                    training=self.training,
                    name=f'dropout_{i}'
                )
        
        # Output layer
        self.output = tf.layers.dense(x, self.output_dim, use_bias=self.use_bias, name='output')
    
    def get_output(self):
        """Get model output tensor."""
        return self.output

def create_placeholders(input_dim, output_dim):
    """Create input and output placeholders."""
    X = tf.placeholder(tf.float32, [None, input_dim], name='X')
    y = tf.placeholder(tf.float32, [None, output_dim], name='y')
    training = tf.placeholder(tf.bool, name='training')
    return X, y, training

def create_model(X, training, config):
    """
    Create model graph based on configuration.
    
    Args:
        X: Input placeholder
        training: Training mode placeholder
        config: Configuration dictionary
    
    Returns:
        Model output tensor
    """
    x = X
    
    # Build hidden layers dynamically
    for i, hidden_size in enumerate(config['hidden_sizes']):
        # Dense layer
        x = tf.layers.dense(
            x,
            hidden_size,
            use_bias=config['use_bias'],
            name=f'hidden_dense_{i}'
        )
        
        # Batch normalization
        if config['use_batch_norm']:
            x = tf.layers.batch_normalization(
                x,
                training=training,
                name=f'batch_norm_{i}'
            )
        
        # Activation
        activation_fn = get_activation(config['activation'])
        if activation_fn is not None:
            x = activation_fn(x)
        
        # Dropout
        if config['dropout_rate'] > 0:
            x = tf.layers.dropout(
                x,
                rate=config['dropout_rate'],
                training=training,
                name=f'dropout_{i}'
            )
    
    # Output layer
    output = tf.layers.dense(x, config['output_dim'], use_bias=config['use_bias'], name='output')
    return output
