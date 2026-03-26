"""
Training module for TensorFlow Dynamic Regression Project (TensorFlow 1.0.0 compatible).
Simplified implementation for maximum compatibility.
"""

import os
import json
import datetime
import numpy as np
import tensorflow as tf

from config import CHECKPOINT_DIR, METRICS_DIR
from model import get_optimizer, get_loss_function
from data_generator import generate_regression_data

class RegressionTrainer:
    """
    Trainer class for managing the training process of regression models.
    Simplified for TensorFlow 1.0.0 compatibility.
    """
    
    def __init__(self, config):
        """
        Initialize the trainer with configuration.
        """
        self.config = config
        self.seed = config['seed']
        
        # Set random seeds for reproducibility
        np.random.seed(self.seed)
        
        # Generate and prepare data
        self.data = generate_regression_data(
            input_dim=config['input_dim'],
            output_dim=config['output_dim'],
            num_samples=config['num_samples'],
            noise_level=config['noise_level'],
            seed=self.seed,
            train_ratio=config['train_ratio']
        )
        
        # Training state
        self.session = None
        self.saver = None
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.current_learning_rate = config['learning_rate']
        
        # Training history
        self.history = {
            'loss': [],
            'val_loss': [],
            'mae': [],
            'val_mae': [],
            'lr': []
        }
        
        self.training_timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        
        # Build graph
        self._build_graph()
    
    def _build_graph(self):
        """Build the TensorFlow computation graph - simplified for TF 1.0."""
        # Create placeholders
        self.X = tf.placeholder(tf.float32, [None, self.config['input_dim']], name='X')
        self.y = tf.placeholder(tf.float32, [None, self.config['output_dim']], name='y')
        
        # Build simple model without complex layers for maximum compatibility
        x = self.X
        
        # Input layer normalization
        x = tf.nn.l2_normalize(x, 1)
        
        # Hidden layers with dropout (simplified implementation)
        for i, hidden_size in enumerate(self.config['hidden_sizes']):
            # Manual dense layer
            input_dim = x.get_shape()[1].value
            stddev = np.sqrt(2.0 / (input_dim + hidden_size))  # He initialization
            weights = tf.Variable(tf.random_normal([input_dim, hidden_size], stddev=stddev),
                                name=f'weights_{i}')
            biases = tf.Variable(tf.constant(0.01, shape=[hidden_size]),
                                name=f'biases_{i}')
            x = tf.matmul(x, weights) + biases
            
            # Simple activation
            x = tf.nn.relu(x)
            
            # Add Gaussian noise as regularization instead of dropout
            noise = tf.random_normal(tf.shape(x), mean=0.0, stddev=0.1)
            x = x + noise
        
        # Output layer
        input_dim = x.get_shape()[1].value
        output_weights = tf.Variable(tf.random_normal([input_dim, self.config['output_dim']], stddev=0.01),
                                   name='output_weights')
        output_biases = tf.Variable(tf.constant(0.01, shape=[self.config['output_dim']]),
                                 name='output_biases')
        self.output = tf.matmul(x, output_weights) + output_biases
        
        # Loss function (MSE)
        self.loss = tf.reduce_mean(tf.square(self.y - self.output))
        
        # Additional metrics (MAE)
        self.mae = tf.reduce_mean(tf.abs(self.y - self.output))
        
        # Optimizer - use SGD for maximum compatibility
        self.optimizer = tf.train.GradientDescentOptimizer(self.config['learning_rate'])
        self.train_op = self.optimizer.minimize(self.loss)
        
        # Model saver
        self.saver = tf.train.Saver(max_to_keep=5)
    
    def _create_batches(self, X, y, batch_size, shuffle=True):
        """Create batches from data."""
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        
        if shuffle:
            np.random.shuffle(indices)
        
        for start_idx in range(0, n_samples - batch_size + 1, batch_size):
            batch_indices = indices[start_idx:start_idx + batch_size]
            yield X[batch_indices], y[batch_indices]
    
    def train(self):
        """Start the training process."""
        print("=" * 60)
        print("Starting training with configuration:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        print("=" * 60)
        
        # Create session
        config = tf.ConfigProto(device_count={'GPU': 0})  # Force CPU
        
        self.session = tf.Session(config=config)
        self.session.run(tf.initialize_all_variables())
        
        # Training loop
        for epoch in range(self.config['epochs']):
            # Training phase
            train_losses = []
            train_maes = []
            
            for batch_X, batch_y in self._create_batches(
                self.data['X_train'],
                self.data['y_train'],
                self.config['batch_size'],
                shuffle=True
            ):
                feed_dict = {
                    self.X: batch_X,
                    self.y: batch_y
                }
                
                _, loss, mae = self.session.run(
                    [self.train_op, self.loss, self.mae],
                    feed_dict=feed_dict
                )
                
                train_losses.append(loss)
                train_maes.append(mae)
            
            avg_train_loss = np.mean(train_losses)
            avg_train_mae = np.mean(train_maes)
            
            # Validation phase
            val_losses = []
            val_maes = []
            
            for batch_X, batch_y in self._create_batches(
                self.data['X_val'],
                self.data['y_val'],
                self.config['batch_size'],
                shuffle=False
            ):
                feed_dict = {
                    self.X: batch_X,
                    self.y: batch_y
                }
                
                loss, mae = self.session.run(
                    [self.loss, self.mae],
                    feed_dict=feed_dict
                )
                
                val_losses.append(loss)
                val_maes.append(mae)
            
            avg_val_loss = np.mean(val_losses)
            avg_val_mae = np.mean(val_maes)
            
            # Update history
            self.history['loss'].append(float(avg_train_loss))
            self.history['val_loss'].append(float(avg_val_loss))
            self.history['mae'].append(float(avg_train_mae))
            self.history['val_mae'].append(float(avg_val_mae))
            self.history['lr'].append(float(self.current_learning_rate))
            
            # Print progress
            if self.config['verbose'] > 0:
                print(f"Epoch {epoch + 1}/{self.config['epochs']} - "
                      f"loss: {avg_train_loss:.6f} - "
                      f"mae: {avg_train_mae:.6f} - "
                      f"val_loss: {avg_val_loss:.6f} - "
                      f"val_mae: {avg_val_mae:.6f}")
            
            # Early stopping check
            if avg_val_loss < self.best_val_loss:
                self.best_val_loss = avg_val_loss
                self.patience_counter = 0
                
                # Save best model
                if self.config['save_checkpoints'] and self.config['save_best_only']:
                    self._save_checkpoint(epoch, is_best=True)
            else:
                self.patience_counter += 1
                
                # Reduce learning rate on plateau
                if (self.config['reduce_lr_patience'] > 0 and 
                    self.patience_counter > self.config['reduce_lr_patience']):
                    self.current_learning_rate *= self.config['reduce_lr_factor']
                    # Recreate optimizer with new learning rate
                    self.optimizer = tf.train.GradientDescentOptimizer(self.current_learning_rate)
                    self.train_op = self.optimizer.minimize(self.loss)
                    print(f"Reducing learning rate to {self.current_learning_rate:.2e}")
                
                # Early stopping
                if (self.config['early_stopping_patience'] > 0 and 
                    self.patience_counter >= self.config['early_stopping_patience']):
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        # Save final model
        self._save_checkpoint(self.config['epochs'] - 1, is_final=True)
        
        # Save training history
        self._save_final_results()
        
        return self.history
    
    def _save_checkpoint(self, epoch, is_best=False, is_final=False):
        """Save model checkpoint."""
        if is_final:
            checkpoint_name = f'final_model_{self.training_timestamp}'
        elif is_best:
            checkpoint_name = f'best_model_{self.training_timestamp}'
        else:
            checkpoint_name = f'model_epoch_{epoch + 1}_{self.training_timestamp}'
        
        checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_name)
        
        os.makedirs(checkpoint_path, exist_ok=True)
        save_path = os.path.join(checkpoint_path, 'model.ckpt')
        
        self.saver.save(self.session, save_path)
        
        if is_final:
            print(f"\nFinal model saved to: {checkpoint_path}")
        elif is_best:
            print(f"Best model (val_loss: {self.best_val_loss:.6f}) saved to: {checkpoint_path}")
    
    def _save_final_results(self):
        """Save final model, training history, and configuration."""
        # Save training history as JSON
        history_path = os.path.join(
            METRICS_DIR,
            f'training_history_{self.training_timestamp}.json'
        )
        
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to: {history_path}")
        
        # Save configuration as JSON
        config_path = os.path.join(
            METRICS_DIR,
            f'config_{self.training_timestamp}.json'
        )
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"Configuration saved to: {config_path}")
        
        # Save CSV log
        csv_path = os.path.join(
            METRICS_DIR,
            f'training_log_{self.training_timestamp}.csv'
        )
        
        with open(csv_path, 'w') as f:
            f.write('epoch,loss,mae,val_loss,val_mae,lr\n')
            for i in range(len(self.history['loss'])):
                f.write(f"{i + 1},"
                        f"{self.history['loss'][i]:.10f},"
                        f"{self.history['mae'][i]:.10f},"
                        f"{self.history['val_loss'][i]:.10f},"
                        f"{self.history['val_mae'][i]:.10f},"
                        f"{self.history['lr'][i]:.10f}\n")
        print(f"Training log saved to: {csv_path}")
    
    def evaluate(self):
        """Evaluate the model on validation data."""
        if self.session is None:
            raise ValueError("Model not trained. Call train() first.")
        
        print("\n" + "=" * 60)
        print("Evaluating model on validation data...")
        
        feed_dict = {
            self.X: self.data['X_val'],
            self.y: self.data['y_val']
        }
        
        loss, mae = self.session.run(
            [self.loss, self.mae],
            feed_dict=feed_dict
        )
        
        avg_val_loss = float(loss)
        avg_val_mae = float(mae)
        
        metrics_dict = {
            'loss': avg_val_loss,
            'mae': avg_val_mae,
            'best_val_loss': float(self.best_val_loss)
        }
        
        print(f"  Final Validation Loss: {avg_val_loss:.6f}")
        print(f"  Final Validation MAE: {avg_val_mae:.6f}")
        print(f"  Best Validation Loss: {self.best_val_loss:.6f}")
        print("=" * 60)
        
        # Save evaluation results
        eval_path = os.path.join(
            METRICS_DIR,
            f'evaluation_results_{self.training_timestamp}.json'
        )
        with open(eval_path, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        print(f"Evaluation results saved to: {eval_path}")
        
        return metrics_dict
    
    def predict(self, X):
        """Make predictions on new data."""
        if self.session is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Standardize input using training scaler
        X_scaled = self.data['scaler_X'].transform(X)
        
        # Make predictions
        feed_dict = {
            self.X: X_scaled
        }
        predictions_scaled = self.session.run(self.output, feed_dict=feed_dict)
        
        # Inverse transform predictions
        predictions = self.data['scaler_y'].inverse_transform(predictions_scaled)
        
        return predictions
    
    def close(self):
        """Close the TensorFlow session."""
        if self.session is not None:
            self.session.close()
