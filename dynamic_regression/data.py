"""
数据生成模块：生成可重复的训练和验证数据集
"""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


class RegressionDataset(Dataset):
    """
    回归数据集：生成带有非线性关系的合成数据
    
    目标函数: y = sum(x_i * w_i) + 0.5 * sin(sum(x_i)) + noise
    这确保了数据具有线性和非线性成分
    """
    
    def __init__(
        self, 
        num_samples: int, 
        input_dim: int, 
        seed: int,
        noise_std: float = 0.1
    ):
        self.num_samples = num_samples
        self.input_dim = input_dim
        
        generator = torch.Generator()
        generator.manual_seed(seed)
        
        self.x = torch.randn(num_samples, input_dim, generator=generator)
        
        self.weights = torch.randn(input_dim, generator=generator)
        
        linear_part = self.x @ self.weights
        nonlinear_part = 0.5 * torch.sin(linear_part)
        noise = torch.randn(num_samples, 1, generator=generator) * noise_std
        
        self.y = (linear_part + nonlinear_part).unsqueeze(1) + noise
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


def create_dataloaders(
    config: "TrainingConfig"
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证数据加载器
    
    Args:
        config: 训练配置对象
        
    Returns:
        (train_loader, val_loader): 训练和验证数据加载器
    """
    train_dataset = RegressionDataset(
        num_samples=config.train_samples,
        input_dim=config.input_dim,
        seed=config.seed,
    )
    
    val_dataset = RegressionDataset(
        num_samples=config.val_samples,
        input_dim=config.input_dim,
        seed=config.seed + 1000,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    from config import TrainingConfig
    
    config = TrainingConfig()
    train_loader, val_loader = create_dataloaders(config)
    
    print(f"训练集批次数: {len(train_loader)}")
    print(f"验证集批次数: {len(val_loader)}")
    
    for x, y in train_loader:
        print(f"批次形状: x={x.shape}, y={y.shape}")
        break
