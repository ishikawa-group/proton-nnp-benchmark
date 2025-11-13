# MACE 结果目录结构

本目录用于存放 MACE 模型的所有输出结果，统一管理便于查找和对比。

## 目录结构

```
result/mace/
├── finetune/                    # 标准微调脚本的结果
│   ├── 20251113_145230/        # 带时间戳的结果目录
│   │   ├── MACE_models/        # 模型文件
│   │   ├── predictions/        # 预测结果
│   │   ├── plots/             # 图表
│   │   └── *.log              # 日志文件
│   └── latest/                 # 指向最新结果的软链接
│
├── finetune_official/          # 官方微调脚本的结果
│   ├── 20251113_150000/       # 带时间戳的结果目录
│   │   ├── checkpoints/       # 训练检查点
│   │   ├── results/           # 结果文件
│   │   ├── logs/              # 日志目录
│   │   └── config.txt         # 配置记录
│   └── latest/                # 指向最新结果的软链接
│
├── md/                         # MD模拟结果
│   ├── 20251113_160000/       # 带时间戳的MD运行目录
│   │   ├── trajectories/      # 轨迹文件
│   │   ├── diffusion_analysis_*/ # 扩散分析结果
│   │   └── *.log             # MD日志
│   └── latest/               # 指向最新结果的软链接
│
└── analysis/                   # 其他分析结果
    ├── rdf/                   # 径向分布函数分析
    ├── transport/             # 输运性质分析
    └── percolation/           # 渗流网络分析
```

## 使用说明

### 1. 微调结果

- `finetune/`: 使用自定义 Python 脚本的微调结果
- `finetune_official/`: 使用 MACE 官方 CLI 工具的微调结果
- 每次运行都会创建带时间戳的目录，并更新`latest`软链接

### 2. MD 模拟结果

- 包含不同温度下的轨迹文件
- 扩散分析结果会保存在子目录中
- 可以运行多次分析而不覆盖原始轨迹

### 3. 快速访问

使用`latest`软链接可以快速访问最新的结果：

```bash
# 查看最新微调结果
ls result/mace/finetune/latest/

# 查看最新MD结果
ls result/mace/md/latest/
```

### 4. 结果对比

所有结果都在同一目录下，便于：

- 对比不同时间的训练结果
- 比较不同配置的性能
- 与其他模型（如 MatterSim）进行对比

## 注意事项

- 时间戳格式：`YYYYMMDD_HHMMSS`
- 软链接会自动更新到最新运行
- 重要结果建议手动备份或重命名
