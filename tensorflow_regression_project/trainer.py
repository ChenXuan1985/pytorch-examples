"""
Training module for TensorFlow Dynamic Regression Project.
"""

import os
import json
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model import DynamicRegressionModel
from config import Config


class Trainer:
    """Training manager handling the training loop, validation, and logging."""
    
    def __init__(self, 
                 model: DynamicRegressionModel,
                 config: Config,
                 save_dir: str = "./results"):
        self.model = model
        self.config = config
        self.save_dir = save_dir
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Setup optimizer
        self.optimizer = keras.optimizers.Adam(learning_rate=config.learning_rate)
        
        # Metrics tracking
        self.train_loss_metric = keras.metrics.Mean(name='train_loss')
        self.val_loss_metric = keras.metrics.Mean(name='val_loss')
        self.val_mae_metric = keras.metrics.MeanAbsoluteError(name='val_mae')
        
        # History for logging
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae': [],
            'learning_rate': config.learning_rate
        }
    
    @tf.function
    def train_step(self, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        """Single training step."""
        with tf.GradientTape() as tape:
            predictions = self.model(x, training=True)
            loss = tf.reduce_mean(tf.square(y - predictions))
        
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        self.train_loss_metric.update_state(loss)
        return loss
    
    @tf.function
    def val_step(self, x: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Single validation step."""
        predictions = self.model(x, training=False)
        loss = tf.reduce_mean(tf.square(y - predictions))
        
        self.val_loss_metric.update_state(loss)
        self.val_mae_metric.update_state(y, predictions)
        
        return loss, predictions
    
    def train_epoch(self, 
                    train_dataset: tf.data.Dataset,
                    val_dataset: tf.data.Dataset) -> Dict[str, float]:
        """Train for one epoch and validate."""
        # Reset metrics
        self.train_loss_metric.reset_state()
        self.val_loss_metric.reset_state()
        self.val_mae_metric.reset_state()
        
        # Training loop
        for x_batch, y_batch in train_dataset:
            self.train_step(x_batch, y_batch)
        
        # Validation loop
        for x_batch, y_batch in val_dataset:
            self.val_step(x_batch, y_batch)
        
        return {
            'train_loss': float(self.train_loss_metric.result()),
            'val_loss': float(self.val_loss_metric.result()),
            'val_mae': float(self.val_mae_metric.result())
        }
    
    def fit(self, 
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_val: np.ndarray,
            y_val: np.ndarray) -> Dict[str, List[float]]:
        """Full training loop."""
        
        # Create datasets
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(buffer_size=1000, seed=self.config.seed)
        train_dataset = train_dataset.batch(self.config.batch_size)
        
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_dataset = val_dataset.batch(self.config.batch_size)
        
        print(f"\n{'='*60}")
        print(f"Starting Training")
        print(f"{'='*60}")
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Epochs: {self.config.epochs}")
        print(f"Batch size: {self.config.batch_size}")
        print(f"Learning rate: {self.config.learning_rate}")
        print(f"Hidden sizes: {self.config.hidden_sizes}")
        print(f"{'='*60}\n")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.config.epochs):
            metrics = self.train_epoch(train_dataset, val_dataset)
            
            # Record history
            self.history['train_loss'].append(metrics['train_loss'])
            self.history['val_loss'].append(metrics['val_loss'])
            self.history['val_mae'].append(metrics['val_mae'])
            
            # Print progress every 10 epochs and at the start/end
            if epoch % 10 == 0 or epoch == self.config.epochs - 1 or epoch < 5:
                print(f"Epoch {epoch+1:3d}/{self.config.epochs} | "
                      f"Train Loss: {metrics['train_loss']:.6f} | "
                      f"Val Loss: {metrics['val_loss']:.6f} | "
                      f"Val MAE: {metrics['val_mae']:.6f}")
            
            # Save best model
            if metrics['val_loss'] < best_val_loss:
                best_val_loss = metrics['val_loss']
                self.save_checkpoint('best_model')
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best Validation Loss: {best_val_loss:.6f}")
        print(f"{'='*60}\n")
        
        return self.history
    
    def save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.save_dir, f"{name}.weights.h5")
        self.model.save_weights(checkpoint_path)
    
    def save_results(self):
        """Save training history and config."""
        # Save history
        history_path = os.path.join(self.save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # Save config
        config_path = os.path.join(self.save_dir, 'config.json')
        self.config.save(config_path)
        
        print(f"Results saved to: {self.save_dir}")
        print(f"  - {history_path}")
        print(f"  - {config_path}")
        print(f"  - {os.path.join(self.save_dir, 'best_model.weights.h5')}")
