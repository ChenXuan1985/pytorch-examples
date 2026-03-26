"""
配置模块：定义所有可配置的训练参数
"""
import argparse
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrainingConfig:
    epochs: int = 100
    learning_rate: float = 1e-3
    hidden_size: int = 64
    batch_size: int = 32
    seed: int = 42
    
    input_dim: int = 20
    output_dim: int = 1
    train_samples: int = 800
    val_samples: int = 200
    
    min_dynamic_layers: int = 0
    max_dynamic_layers: int = 4
    
    checkpoint_dir: str = "checkpoints"
    log_interval: int = 10
    save_interval: int = 20
    
    @classmethod
    def from_args(cls) -> "TrainingConfig":
        parser = argparse.ArgumentParser(
            description="PyTorch 动态回归训练示例"
        )
        parser.add_argument("--epochs", type=int, default=cls.epochs,
                          help=f"训练轮数 (默认: {cls.epochs})")
        parser.add_argument("--learning_rate", type=float, default=cls.learning_rate,
                          help=f"学习率 (默认: {cls.learning_rate})")
        parser.add_argument("--hidden_size", type=int, default=cls.hidden_size,
                          help=f"隐藏层大小 (默认: {cls.hidden_size})")
        parser.add_argument("--batch_size", type=int, default=cls.batch_size,
                          help=f"批次大小 (默认: {cls.batch_size})")
        parser.add_argument("--seed", type=int, default=cls.seed,
                          help=f"随机种子 (默认: {cls.seed})")
        parser.add_argument("--train_samples", type=int, default=cls.train_samples,
                          help=f"训练样本数 (默认: {cls.train_samples})")
        parser.add_argument("--val_samples", type=int, default=cls.val_samples,
                          help=f"验证样本数 (默认: {cls.val_samples})")
        parser.add_argument("--checkpoint_dir", type=str, default=cls.checkpoint_dir,
                          help=f"检查点保存目录 (默认: {cls.checkpoint_dir})")
        parser.add_argument("--log_interval", type=int, default=cls.log_interval,
                          help=f"日志输出间隔 (默认: {cls.log_interval})")
        parser.add_argument("--save_interval", type=int, default=cls.save_interval,
                          help=f"检查点保存间隔 (默认: {cls.save_interval})")
        
        args = parser.parse_args()
        return cls(
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            batch_size=args.batch_size,
            seed=args.seed,
            train_samples=args.train_samples,
            val_samples=args.val_samples,
            checkpoint_dir=args.checkpoint_dir,
            log_interval=args.log_interval,
            save_interval=args.save_interval,
        )
    
    def __str__(self) -> str:
        lines = ["=" * 50, "训练配置", "=" * 50]
        for field, value in self.__dict__.items():
            lines.append(f"  {field}: {value}")
        lines.append("=" * 50)
        return "\n".join(lines)
