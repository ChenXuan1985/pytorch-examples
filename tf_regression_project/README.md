# TensorFlow 动态回归训练项目

这是一个基于 TensorFlow 的动态回归训练迷你项目，从简单的教学脚本升级为完整的训练框架，支持可配置的模型架构和训练参数。

## 项目特点

- **动态模型架构**: 支持可变层数、可配置隐藏层结构
- **完整训练流程**: 数据生成 → 训练 → 验证 → 结果保存
- **可配置参数**: epochs、learning_rate、hidden_size、seed、batch_size 等
- **训练可视化**: 损失曲线、预测图、误差分布图
- **结果持久化**: Checkpoint 保存、训练日志、指标可视化

## 文件结构

```
tf_regression_project/
├── __init__.py          # 包初始化文件
├── config.py            # 配置文件（所有训练参数）
├── data_generator.py    # 数据生成模块
├── model.py             # 动态回归模型定义
├── trainer.py           # 训练器类（训练、验证、保存）
├── visualization.py     # 可视化工具
├── train.py             # 主训练脚本（运行入口）
└── results/             # 训练结果输出目录
    ├── checkpoints/     # 模型检查点
    └── metrics/         # 训练指标和可视化
```

## 安装依赖

```bash
pip install tensorflow numpy matplotlib scikit-learn --user
```

## 快速开始

### 1. 默认配置运行

```bash
cd tf_regression_project
python train.py
```

### 2. 自定义参数运行

```bash
# 修改训练轮次和学习率
python train.py --epochs 200 --learning_rate 0.0005

# 使用更深的网络
python train.py --hidden_sizes 128 64 32 16 --epochs 150

# 调整批次大小和优化器
python train.py --batch_size 64 --optimizer sgd --momentum 0.95
```

### 3. 完整自定义示例

```bash
python train.py \
    --input_dim 10 \
    --output_dim 1 \
    --num_samples 5000 \
    --hidden_sizes 256 128 64 \
    --activation relu \
    --dropout_rate 0.3 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --epochs 100 \
    --seed 42 \
    --optimizer adam \
    --loss_function mse \
    --early_stopping_patience 15 \
    --reduce_lr_patience 5
```

## 运行输出说明

训练过程中会显示：

1. **模型架构摘要** - 显示各层形状和参数数量
2. **训练进度** - 每个 epoch 的训练损失和验证损失
3. **回调信息** - 提前停止、学习率调整等信息
4. **最终评估** - 在验证集上的最终指标

## 结果查看

训练完成后，所有结果保存在 `tf_regression_project/results/` 目录：

### 1. 模型检查点 (`checkpoints/`)

- `final_model_YYYYMMDD-HHMMSS/` - 最终模型权重
- `model_YYYYMMDD-HHMMSS/` - 每个 epoch 的检查点（保存最佳模型）

### 2. 指标和可视化 (`metrics/`)

- `training_log_YYYYMMDD-HHMMSS.csv` - CSV 格式的训练日志
- `training_history_YYYYMMDD-HHMMSS.json` - JSON 格式的训练历史
- `config_YYYYMMDD-HHMMSS.json` - 本次训练的配置参数
- `evaluation_results_YYYYMMDD-HHMMSS.json` - 最终评估结果
- `training_history_YYYYMMDD-HHMMSS.png` - 训练历史曲线（Loss、MAE、MSE）
- `predictions_vs_actuals_YYYYMMDD-HHMMSS.png` - 预测值与真实值对比图
- `error_distribution_YYYYMMDD-HHMMSS.png` - 预测误差分布图
- `tensorboard_YYYYMMDD-HHMMSS/` - TensorBoard 日志

## 关键配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `input_dim` | 20 | 输入特征维度 |
| `output_dim` | 1 | 输出目标维度 |
| `num_samples` | 2000 | 总样本数 |
| `train_ratio` | 0.8 | 训练集比例 |
| `hidden_sizes` | [64, 32] | 隐藏层大小（列表格式） |
| `activation` | 'relu' | 激活函数 |
| `dropout_rate` | 0.2 | Dropout 比率 |
| `use_batch_norm` | True | 是否使用批归一化 |
| `batch_size` | 32 | 批次大小 |
| `learning_rate` | 0.001 | 学习率 |
| `epochs` | 100 | 训练轮次 |
| `seed` | 42 | 随机种子 |
| `optimizer` | 'adam' | 优化器类型 |
| `loss_function` | 'mse' | 损失函数 |
| `early_stopping_patience` | 10 | 提前停止等待轮次 |
| `reduce_lr_patience` | 5 | 学习率调整等待轮次 |

## 支持的配置选项

### 激活函数 (`activation`)
- `relu`, `tanh`, `sigmoid`, `leaky_relu`, `elu`, `selu`

### 优化器 (`optimizer`)
- `adam`, `sgd`, `rmsprop`, `adagrad`, `adamax`

### 损失函数 (`loss_function`)
- `mse` (均方误差), `mae` (平均绝对误差), `huber`, `mape`

## 项目亮点

1. **动态性**: 通过 `hidden_sizes` 参数灵活配置网络深度和宽度
2. **可重复性**: 通过 `seed` 参数确保实验可重复
3. **训练策略**: 支持提前停止、学习率衰减等正则化策略
4. **可视化**: 自动生成训练曲线、预测对比图、误差分布图
5. **模块化设计**: 代码结构清晰，易于扩展和修改

## 扩展建议

1. **添加新的模型结构**: 在 `model.py` 中添加新的模型类
2. **自定义数据**: 修改 `data_generator.py` 加载真实数据
3. **添加更多指标**: 在 `trainer.py` 的 `compile` 中添加更多 metrics
4. **超参数搜索**: 创建脚本进行网格搜索或随机搜索
5. **添加测试集评估**: 扩展 `evaluate` 方法支持单独的测试集
