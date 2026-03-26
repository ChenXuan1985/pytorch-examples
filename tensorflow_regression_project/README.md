# TensorFlow Dynamic Regression Training Project

一个基于 TensorFlow 2.x 的动态回归训练小项目，展示了从简单示例脚本到完整迷你训练项目的升级。

## 项目结构

```
tensorflow_regression_project/
├── __init__.py          # 包初始化，导出核心类
├── main.py              # 项目入口，命令行参数解析
├── config.py            # 配置管理
├── data.py              # 数据生成器
├── model.py             # 动态回归模型定义
├── trainer.py           # 训练管理器
└── README.md            # 本说明文档
```

## 模块职责

| 文件 | 职责 |
|------|------|
| `config.py` | 集中管理所有训练参数，支持序列化/反序列化 |
| `data.py` | 可重复的数据生成，支持训练/验证集分离 |
| `model.py` | 动态网络架构，支持可变层数和配置 |
| `trainer.py` | 训练循环、验证评估、指标记录、模型保存 |
| `main.py` | 项目入口，整合各模块，解析命令行参数 |

## 特性

- **模块化设计**: 配置、数据、模型、训练逻辑分离
- **动态网络架构**: 可配置隐藏层数量和每层的神经元数量
- **可重复数据生成**: 使用随机种子确保实验可复现
- **训练/验证分离**: 自动生成训练集和验证集
- **完整训练流程**: 包含训练循环、验证评估和指标记录
- **结果持久化**: 保存模型权重、训练历史和配置
- **CPU 友好**: 无需 GPU，纯 CPU 运行

## 环境要求

- Python 3.7+
- TensorFlow 2.x
- NumPy

### 安装依赖

```bash
pip install tensorflow numpy
```

## 快速开始

### 1. 基本运行（使用默认参数）

```bash
cd tensorflow_regression_project
python main.py
```

### 2. 自定义参数运行

```bash
cd tensorflow_regression_project
python main.py \
    --epochs 200 \
    --learning-rate 0.001 \
    --hidden-sizes 128 64 32 \
    --batch-size 64 \
    --seed 42
```

### 3. 不同网络架构示例

**浅层网络（1层）:**
```bash
python main.py --hidden-sizes 64 --epochs 50
```

**深层网络（4层）:**
```bash
python main.py --hidden-sizes 256 128 64 32 --epochs 150 --learning-rate 0.0005
```

**无 Batch Normalization:**
```bash
python main.py --hidden-sizes 128 64 --no-batch-norm
```

## 命令行参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--epochs` | int | 100 | 训练轮数 |
| `--learning-rate` | float | 0.001 | 学习率 |
| `--hidden-sizes` | int list | [64, 32] | 隐藏层大小，可传入多个值 |
| `--batch-size` | int | 32 | 批次大小 |
| `--seed` | int | 42 | 随机种子，用于结果复现 |
| `--dropout-rate` | float | 0.1 | Dropout 比率 |
| `--no-batch-norm` | flag | False | 禁用 Batch Normalization |
| `--save-dir` | str | ./results | 结果保存目录 |

## 输出文件

运行后会在 `--save-dir` 目录下生成以下文件：

```
results/
├── best_model.weights.h5    # 最佳模型权重
├── training_history.json    # 训练历史记录
└── config.json              # 训练配置
```

### 查看训练历史

```python
import json

with open('results/training_history.json', 'r') as f:
    history = json.load(f)

print("训练损失:", history['train_loss'])
print("验证损失:", history['val_loss'])
print("验证MAE:", history['val_mae'])
```

## 代码使用示例

### 作为模块导入使用

```python
from tensorflow_regression_project import Config, DataGenerator, DynamicRegressionModel, Trainer

# 创建配置
config = Config(
    epochs=100,
    learning_rate=0.001,
    hidden_sizes=[64, 32],
    batch_size=32
)

# 生成数据
data_gen = DataGenerator(seed=42)
X_train, y_train, X_val, y_val = data_gen.generate_train_val_split(
    train_samples=1000,
    val_samples=200,
    input_dim=10,
    output_dim=1
)

# 创建模型
model = DynamicRegressionModel(
    input_dim=10,
    output_dim=1,
    hidden_sizes=[64, 32]
)

# 训练
trainer = Trainer(model, config)
history = trainer.fit(X_train, y_train, X_val, y_val)
trainer.save_results()
```

## 示例输出

```
Generating synthetic regression data...

Creating model with architecture: [64, 32]
Model: "DynamicRegressor"
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
... (model summary) ...
=================================================================
Total params: 2,689
Trainable params: 2,593
Non-trainable params: 96
_________________________________________________________________

============================================================
Starting Training
============================================================
Training samples: 1000
Validation samples: 200
Epochs: 100
Batch size: 32
Learning rate: 0.001
Hidden sizes: [64, 32]
============================================================

Epoch   1/100 | Train Loss: 1.234567 | Val Loss: 1.123456 | Val MAE: 0.876543
Epoch   2/100 | Train Loss: 0.987654 | Val Loss: 0.987654 | Val MAE: 0.765432
...
Epoch 100/100 | Train Loss: 0.012345 | Val Loss: 0.023456 | Val MAE: 0.123456

============================================================
Training Complete!
Best Validation Loss: 0.023456
============================================================

Results saved to: ./results
  - ./results/training_history.json
  - ./results/config.json
  - ./results/best_model.weights.h5

Final Evaluation on Validation Set:
  MSE: 0.023456
  MAE: 0.123456
```

## 与仓库其他示例的关系

本项目升级了 `autograd/tf_two_layer_net.py` 的教学内容：

| 升级点 | 原示例 | 本项目 |
|--------|--------|--------|
| TensorFlow 版本 | 1.x 静态图 | 2.x 动态图 |
| 项目结构 | 单文件脚本 | 模块化多文件项目 |
| 网络架构 | 固定2层 | 可配置任意层数 |
| 数据 | 单次随机生成 | 可重复的训练/验证分离 |
| 训练流程 | 简单循环 | 完整的训练管理器 |
| 结果保存 | 无 | checkpoint + metrics + config |
| 参数配置 | 硬编码 | 命令行参数 + Config 类 |

## 扩展建议

1. **添加 TensorBoard 支持**: 在 Trainer 中添加 `tf.summary` 记录
2. **早停机制**: 添加 EarlyStopping 回调
3. **学习率调度**: 使用 `keras.callbacks.LearningRateScheduler`
4. **更多评估指标**: 添加 R²、RMSE 等指标
5. **真实数据集**: 替换为 sklearn 的波士顿房价或糖尿病数据集

## 许可证

与主仓库保持一致。
