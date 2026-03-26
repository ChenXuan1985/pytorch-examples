"""
训练脚本：完整的训练、验证和结果保存流程
"""
import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config import TrainingConfig
from data import create_dataloaders
from model import DynamicRegressionNet


class Trainer:
    """训练器：封装训练、验证和保存逻辑"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device("cpu")
        
        torch.manual_seed(config.seed)
        
        self.train_loader, self.val_loader = create_dataloaders(config)
        
        self.model = DynamicRegressionNet(
            input_dim=config.input_dim,
            hidden_size=config.hidden_size,
            output_dim=config.output_dim,
            min_layers=config.min_dynamic_layers,
            max_layers=config.max_dynamic_layers,
        ).to(self.device)
        
        self.criterion = nn.MSELoss()
        self.optimizer = Adam(
            self.model.parameters(), 
            lr=config.learning_rate,
            weight_decay=1e-5
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, 
            mode="min", 
            factor=0.5, 
            patience=10
        )
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.val_maes: List[float] = []
        self.best_val_loss = float("inf")
        self.best_epoch = 0
        
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def train_epoch(self) -> float:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_x, batch_y in self.train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self) -> Dict[str, float]:
        """在验证集上评估"""
        self.model.eval()
        total_loss = 0.0
        total_mae = 0.0
        num_samples = 0
        
        with torch.no_grad():
            for batch_x, batch_y in self.val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                mae = torch.abs(outputs - batch_y).mean()
                
                total_loss += loss.item() * batch_x.size(0)
                total_mae += mae.item() * batch_x.size(0)
                num_samples += batch_x.size(0)
        
        return {
            "val_loss": total_loss / num_samples,
            "val_mae": total_mae / num_samples,
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存模型检查点"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_maes": self.val_maes,
            "config": self.config.__dict__,
        }
        
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
    
    def save_training_summary(self):
        """保存训练摘要"""
        summary = {
            "timestamp": datetime.now().isoformat(),
            "config": self.config.__dict__,
            "results": {
                "best_epoch": self.best_epoch,
                "best_val_loss": self.best_val_loss,
                "final_train_loss": self.train_losses[-1] if self.train_losses else None,
                "final_val_loss": self.val_losses[-1] if self.val_losses else None,
                "final_val_mae": self.val_maes[-1] if self.val_maes else None,
            },
            "training_history": {
                "train_losses": self.train_losses,
                "val_losses": self.val_losses,
                "val_maes": self.val_maes,
            },
        }
        
        path = self.checkpoint_dir / "training_summary.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        return path
    
    def train(self):
        """完整训练流程"""
        print(self.config)
        print(f"\n模型参数数量: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"训练开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-" * 60)
        
        start_time = time.time()
        
        for epoch in range(1, self.config.epochs + 1):
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            val_metrics = self.validate()
            self.val_losses.append(val_metrics["val_loss"])
            self.val_maes.append(val_metrics["val_mae"])
            
            self.scheduler.step(val_metrics["val_loss"])
            
            is_best = val_metrics["val_loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics["val_loss"]
                self.best_epoch = epoch
            
            if epoch % self.config.log_interval == 0 or epoch == 1:
                print(
                    f"Epoch [{epoch:3d}/{self.config.epochs}] "
                    f"Train Loss: {train_loss:.6f} | "
                    f"Val Loss: {val_metrics['val_loss']:.6f} | "
                    f"Val MAE: {val_metrics['val_mae']:.6f}"
                    f"{'  * BEST' if is_best else ''}"
                )
            
            if epoch % self.config.save_interval == 0:
                self.save_checkpoint(epoch, is_best)
        
        total_time = time.time() - start_time
        
        print("-" * 60)
        print(f"训练完成！总耗时: {total_time:.2f} 秒")
        print(f"最佳验证损失: {self.best_val_loss:.6f} (Epoch {self.best_epoch})")
        
        self.save_checkpoint(self.config.epochs, is_best=False)
        summary_path = self.save_training_summary()
        
        print(f"\n结果已保存:")
        print(f"  - 检查点目录: {self.checkpoint_dir.absolute()}")
        print(f"  - 训练摘要: {summary_path}")
        
        return {
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "total_time": total_time,
        }


def main():
    config = TrainingConfig.from_args()
    trainer = Trainer(config)
    results = trainer.train()
    
    print("\n" + "=" * 60)
    print("训练结果摘要")
    print("=" * 60)
    print(f"最佳 Epoch: {results['best_epoch']}")
    print(f"最佳验证损失: {results['best_val_loss']:.6f}")
    print(f"总训练时间: {results['total_time']:.2f} 秒")


if __name__ == "__main__":
    main()
