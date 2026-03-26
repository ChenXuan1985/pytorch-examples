# 动态回归训练项目

基于 PyTorch 的动态神经网络回归示例，展示 PyTorch 动态计算图的特性。

## 项目特点

- **动态计算图**: 每次前向传播随机选择隐藏层数量（0~4层），复用中间层权重
- **完整训练流程**: 包含数据生成、训练、验证、结果保存
- **可配置参数**: 支持命令行参数配置训练超参数
- **CPU 可运行**: 无需 GPU，可在任何环境运行

## 文件结构

```
dynamic_regression/
├── __init__.py      # 包初始化
├── config.py        # 配置模块（可配置参数）
├── data.py          # 数据生成模块
├── model.py         # 动态回归模型
├── train.py         # 训练脚本
└── README.md        # 本说明文件
```

## 快速开始

### 1. 默认参数运行

```bash
cd dynamic_regression
python train.py
```

### 2. 自定义参数运行

```bash
python train.py --epochs 200 --learning_rate 0.001 --hidden_size 128 --batch_size 64 --seed 123
```

### 3. 查看帮助信息

```bash
python train.py --help
```

## 可配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 100 | 训练轮数 |
| `--learning_rate` | 0.001 | 学习率 |
| `--hidden_size` | 64 | 隐藏层大小 |
| `--batch_size` | 32 | 批次大小 |
| `--seed` | 42 | 随机种子 |
| `--train_samples` | 800 | 训练样本数 |
| `--val_samples` | 200 | 验证样本数 |
| `--checkpoint_dir` | checkpoints | 检查点保存目录 |

## 输出结果

训练完成后会生成：

1. **checkpoints/** - 检查点目录
   - `checkpoint_epoch_N.pt` - 周期性保存的检查点
   - `best_model.pt` - 最佳模型检查点

2. **training_summary.json** - 训练摘要
   - 配置信息
   - 最佳验证损失和对应 epoch
   - 完整训练历史

## 示例输出

```
==================================================
训练配置
==================================================
  epochs: 100
  learning_rate: 0.001
  hidden_size: 64
  batch_size: 32
  seed: 42
  ...
==================================================

模型参数数量: 8,577
训练开始时间: 2026-03-26 18:00:00
------------------------------------------------------------
Epoch [  1/100] Train Loss: 1.234567 | Val Loss: 1.123456 | Val MAE: 0.876543
Epoch [ 10/100] Train Loss: 0.345678 | Val Loss: 0.334567 | Val MAE: 0.456789  * BEST
Epoch [ 20/100] Train Loss: 0.123456 | Val Loss: 0.123456 | Val MAE: 0.234567  * BEST
...
------------------------------------------------------------
训练完成！总耗时: 15.23 秒
最佳验证损失: 0.056789 (Epoch 87)

结果已保存:
  - 检查点目录: .../checkpoints
  - 训练摘要: .../checkpoints/training_summary.json
```

## 核心概念

### 动态计算图

本项目的核心是 `DynamicRegressionNet` 模型，它展示了 PyTorch 动态计算图的特性：

```python
def forward(self, x):
    h = self.input_layer(x)
    
    # 每次前向传播随机选择层数
    num_layers = random.randint(0, 4)
    
    # 复用中间层权重
    for _ in range(num_layers):
        h = self.middle_layer(h)
    
    return self.output_layer(h)
```

这种设计允许：
- 使用标准 Python 控制流（循环、条件）
- 动态改变网络结构
- 权重共享

## 依赖

- Python 3.7+
- PyTorch 1.0+

仅使用 Python 标准库和 PyTorch，无需其他依赖。
