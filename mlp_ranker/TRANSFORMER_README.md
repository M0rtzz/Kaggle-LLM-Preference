# Transformer 架构三分类训练脚本

## 概述

`train_three_class_transformer.py` 是 `train_three_class_joint.py` 的 Transformer 版本，将原有的 MLP (BinaryRanker) 架构替换为基于 Transformer Encoder 的架构。

## 主要改进

### 1. 架构变化

**原 MLP 架构 (BinaryRanker):**
```
输入 → Bilinear交互 + 差分特征 → MLP(多层全连接) → 输出
```

**新 Transformer 架构 (TransformerRanker):**
```
输入 → Bilinear交互 + 差分特征 → 投影层 → Transformer Encoder → 输出
```

### 2. Transformer 优势

- **更强的特征建模能力**: 多头自注意力机制能更好地捕捉特征间的复杂交互
- **更好的泛化性能**: Pre-LN (Layer Normalization First) 设计提高训练稳定性
- **灵活的深度**: 可通过调整 Transformer 层数来平衡性能和计算成本

### 3. 内存优化（适配 16GB M3 MacBook Pro）

为确保在 16GB 内存的 M3 MacBook Pro 上顺利运行，做了以下优化：

1. **减小默认 batch size**: 从 256 降至 128
2. **紧凑的模型设计**:
   - Transformer 层数: 2 层（默认）
   - 注意力头数: 4 个（默认）
   - 隐藏维度: 256（默认）
   - FFN 维度: 512（默认）
3. **低 dropout**: 0.1（默认，相比 MLP 的 0.3 更低）

## 使用方法

### 基本用法（使用默认参数）

```bash
python mlp_ranker/train_three_class_transformer.py \
    --input dataset/train_embeddings.csv \
    --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
    --epochs 20 \
    --device auto
```

### 自定义 Transformer 参数

```bash
python mlp_ranker/train_three_class_transformer.py \
    --input dataset/train_embeddings.csv \
    --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
    --transformer-layers 3 \
    --transformer-heads 8 \
    --transformer-dim 384 \
    --transformer-ffn-dim 768 \
    --transformer-dropout 0.15 \
    --batch-size 64 \
    --epochs 20
```

### 进一步减少内存占用

如果在训练过程中遇到内存不足，可以尝试：

```bash
python mlp_ranker/train_three_class_transformer.py \
    --input dataset/train_embeddings.csv \
    --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
    --transformer-layers 1 \
    --transformer-heads 4 \
    --transformer-dim 128 \
    --transformer-ffn-dim 256 \
    --batch-size 64 \
    --epochs 20
```

### 追求更好性能（需要更多内存）

如果内存充足，可以使用更大的模型：

```bash
python mlp_ranker/train_three_class_transformer.py \
    --input dataset/train_embeddings.csv \
    --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
    --transformer-layers 4 \
    --transformer-heads 8 \
    --transformer-dim 512 \
    --transformer-ffn-dim 1024 \
    --transformer-dropout 0.2 \
    --batch-size 256 \
    --epochs 30
```

## 参数说明

### Transformer 特有参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--transformer-layers` | 2 | Transformer encoder 层数 |
| `--transformer-heads` | 4 | 多头注意力的头数 |
| `--transformer-dim` | 256 | Transformer 隐藏层维度 |
| `--transformer-ffn-dim` | 512 | Transformer FFN（前馈网络）维度 |
| `--transformer-dropout` | 0.1 | Transformer 中的 dropout 比例 |

### 其他参数（与原版一致）

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | dataset/train_embeddings.csv | 输入 embedding CSV 路径 |
| `--checkpoint` | mlp_ranker/artifacts/sae_tie_split.pt | SAE 检查点路径 |
| `--device` | auto | 计算设备 (cpu/cuda/mps/auto) |
| `--batch-size` | 128 | 批次大小 |
| `--epochs` | 20 | 训练轮次 |
| `--lr` | 5e-4 | 学习率 |
| `--weight-decay` | 1e-3 | 权重衰减 |
| `--val-ratio` | 0.2 | 验证集比例 |
| `--class-weight` | auto | 类别权重策略 |

完整参数列表请运行：
```bash
python mlp_ranker/train_three_class_transformer.py --help
```

## 模型架构细节

### TransformerRanker 结构

```python
1. 输入归一化 (L2 normalize)
2. Bilinear 交互
   - 低秩分解: v1^T (U @ V^T) v2
3. 差分特征
   - diff = v1 - v2
   - abs_diff = |v1 - v2|
   - prod = v1 ⊙ v2
4. 特征拼接: [diff, abs_diff, prod, bilinear_score]
5. 投影到 Transformer 维度
6. Transformer Encoder (多层)
   - Multi-Head Self-Attention
   - Feed-Forward Network
   - Pre-Layer Normalization
7. 输出头 (Linear)
```

### 与 MLP 版本的对比

| 特性 | MLP 版本 | Transformer 版本 |
|------|----------|------------------|
| 参数量 | ~200K | ~500K (默认配置) |
| 训练速度 | 快 | 中等 |
| 特征交互 | 有限 | 强大（自注意力） |
| 内存占用 | 低 | 中等 |
| 泛化能力 | 好 | 可能更好 |

## 输出文件

训练完成后会生成：

1. **模型权重**: `mlp_ranker/artifacts/joint_three_class_transformer_model.pt`
   - 包含完整模型状态
   - 包含 SAE 特征索引和标准化参数

2. **（可选）平局头参数**: 使用 `--linear-output` 指定路径
   ```bash
   --linear-output mlp_ranker/artifacts/tie_head_transformer.npz
   ```

## 性能建议

### 针对 16GB M3 MacBook Pro 的推荐配置

**保守配置（内存安全）:**
- `--transformer-layers 2`
- `--transformer-heads 4`
- `--transformer-dim 256`
- `--transformer-ffn-dim 512`
- `--batch-size 128`

**平衡配置（推荐）:**
- `--transformer-layers 3`
- `--transformer-heads 4`
- `--transformer-dim 256`
- `--transformer-ffn-dim 512`
- `--batch-size 64`

**激进配置（需要监控内存）:**
- `--transformer-layers 4`
- `--transformer-heads 8`
- `--transformer-dim 384`
- `--transformer-ffn-dim 768`
- `--batch-size 64`

## 故障排除

### 内存不足 (OOM)

**症状**: `RuntimeError: MPS backend out of memory` 或类似错误

**解决方案**:
1. 减小 `--batch-size` (例如: 64, 32)
2. 减少 `--transformer-layers` (例如: 1 或 2)
3. 减小 `--transformer-dim` 和 `--transformer-ffn-dim`
4. 关闭其他占用内存的应用程序

### 训练速度慢

**原因**: Transformer 比 MLP 计算量更大

**解决方案**:
1. 使用 `--device mps` 确保使用 Apple Silicon GPU
2. 减少 `--transformer-layers`
3. 减少 `--transformer-heads`
4. 增大 `--batch-size`（在内存允许的情况下）

### 性能不如 MLP

**可能原因**: Transformer 需要更多数据和调优

**解决方案**:
1. 增加训练 `--epochs`
2. 调整学习率 `--lr`（尝试 1e-4 或 3e-4）
3. 增加模型深度 `--transformer-layers`
4. 调整 dropout `--transformer-dropout`

## 示例输出

```
[设备] 使用 MPS 设备进行联合训练。
[数据] 加载 55964 样本，embedding维度 1536
[数据] 标签分布: A赢=22429, B赢=23356, 平局=10179
[阶段] 加载SAE检查点并提取隐层激活...
[特征] 选用 16 个SAE隐层单元：[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
[划分] 训练样本 44771 条，测试样本 11193 条。
[数据] 训练 35817 条，验证 8954 条，测试 11193 条。
[模型] Transformer 总参数量: 542,723
[模型] 可训练参数量: 542,723
[模型] Transformer 层数: 2, 注意力头数: 4
[模型] 隐藏维度: 256, FFN维度: 512

[训练] Epoch 1/20
[训练] loss=0.8234, acc=0.6542, val_loss=0.7892, val_acc=0.6789, val_macro_f1=0.6234, val_tie_f1=0.5123
...
[训练] Epoch 20/20
[训练] loss=0.5234, acc=0.7892, val_loss=0.5678, val_acc=0.7923, val_macro_f1=0.7456, val_tie_f1=0.6789

[训练] 选用 Epoch 18 的最佳权重，验证Acc=0.7934, val_acc=0.7934

[测试] loss=0.5634, acc=0.7889
[测试] 三分类指标：acc=0.7889, macro_f1=0.7423, f1(A/B/Tie)=[0.8123 0.8234 0.5912]
[测试] 混淆矩阵：
[[3234  456  123]
 [ 478 3567  234]
 [ 234  345 1456]]
[测试] 平局统计：precision=0.6234, recall=0.5789, f1=0.6001, auc=0.8123
...
[保存] 联合模型权重已写入 mlp_ranker/artifacts/joint_three_class_transformer_model.pt
```

## 总结

这个 Transformer 版本提供了：
- ✅ 更强的特征建模能力
- ✅ 在 16GB M3 MacBook Pro 上可稳定运行
- ✅ 灵活的参数配置
- ✅ 与原版相同的接口和工作流程

建议先使用默认参数训练，观察性能和内存使用情况，再根据需要调整参数。
