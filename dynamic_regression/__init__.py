"""
动态回归训练项目

基于 PyTorch 的动态神经网络回归示例，展示：
- 动态计算图（每次前向传播随机层数）
- 完整的训练/验证流程
- 结果保存和可配置参数
"""

from .config import TrainingConfig
from .model import DynamicRegressionNet, DeterministicDynamicNet
from .data import RegressionDataset, create_dataloaders

__all__ = [
    "TrainingConfig",
    "DynamicRegressionNet", 
    "DeterministicDynamicNet",
    "RegressionDataset",
    "create_dataloaders",
]
