"""
动态回归模型：实现动态层数的神经网络

借鉴 nn/dynamic_net.py 的思想：
- 每次前向传播随机选择隐藏层数量
- 复用中间层权重
- 展示 PyTorch 动态计算图的特性
"""
import random
import torch
import torch.nn as nn
from typing import Optional


class DynamicRegressionNet(nn.Module):
    """
    动态回归网络
    
    特点：
    1. 输入层：将输入映射到隐藏空间
    2. 中间层：可复用的隐藏层，每次前向传播随机使用 0~N 次
    3. 输出层：将隐藏表示映射到输出
    4. 残差连接：帮助梯度流动
    """
    
    def __init__(
        self, 
        input_dim: int, 
        hidden_size: int, 
        output_dim: int,
        min_layers: int = 0,
        max_layers: int = 4,
        use_residual: bool = True
    ):
        super(DynamicRegressionNet, self).__init__()
        
        self.min_layers = min_layers
        self.max_layers = max_layers
        self.use_residual = use_residual
        
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )
        
        self.middle_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )
        
        self.output_layer = nn.Linear(hidden_size, output_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        
        num_layers = random.randint(self.min_layers, self.max_layers)
        
        for _ in range(num_layers):
            residual = h
            h = self.middle_layer(h)
            if self.use_residual and h.shape == residual.shape:
                h = h + residual * 0.5
        
        y_pred = self.output_layer(h)
        return y_pred
    
    def get_dynamic_info(self) -> dict:
        """返回当前前向传播的动态层数信息"""
        return {
            "current_layers": random.randint(self.min_layers, self.max_layers),
            "min_layers": self.min_layers,
            "max_layers": self.max_layers,
        }


class DeterministicDynamicNet(DynamicRegressionNet):
    """
    确定性版本的动态网络
    
    用于验证和测试，层数可以固定或通过参数指定
    """
    
    def __init__(self, *args, fixed_layers: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_layers = fixed_layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        
        if self.fixed_layers is not None:
            num_layers = self.fixed_layers
        else:
            num_layers = random.randint(self.min_layers, self.max_layers)
        
        for _ in range(num_layers):
            residual = h
            h = self.middle_layer(h)
            if self.use_residual and h.shape == residual.shape:
                h = h + residual * 0.5
        
        y_pred = self.output_layer(h)
        return y_pred


if __name__ == "__main__":
    model = DynamicRegressionNet(
        input_dim=20,
        hidden_size=64,
        output_dim=1,
        min_layers=0,
        max_layers=4,
    )
    
    x = torch.randn(32, 20)
    
    print("模型结构:")
    print(model)
    print(f"\n参数总数: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n多次前向传播测试（观察动态层数变化）:")
    for i in range(5):
        y = model(x)
        info = model.get_dynamic_info()
        print(f"  第 {i+1} 次: 动态层数范围 [{info['min_layers']}, {info['max_layers']}]")
