# Dynamic Regression Training Project

基于 PyTorch 动态计算图的回归训练示例，从 `nn/dynamic_net.py` 扩展为完整训练项目。

## 文件结构

```
regression_project/
├── model.py           # 动态回归模型
├── data_generator.py  # 数据生成
├── train.py           # 训练脚本
└── README.md          # 说明文档
```

## 运行方式

```bash
python train.py --epochs 100 --lr 0.001 --hidden_size 64 --seed 42
```

## 核心参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--epochs` | 训练轮数 | 100 |
| `--lr` | 学习率 | 1e-3 |
| `--hidden_size` | 隐藏层维度 | 64 |
| `--seed` | 随机种子 | 42 |

运行后会在 `results/` 目录生成模型检查点和训练指标。
