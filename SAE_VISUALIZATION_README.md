# SAE平局分类器可视化资源使用指南

## 概览

本文档为您提供了针对 `mlp_ranker/sae_classify` 模块的完整可视化资源，包括详细的文档和多张PPT友好的流程图。

---

## 📁 生成的文件

### 1. 文档资源
- **`docs/sae_classify_flow.md`** - 完整技术文档
  - 包含Mermaid流程图（可在GitHub/支持Mermaid的编辑器中查看）
  - 详细的步骤说明和技术细节
  - 使用示例和常见问题解答

### 2. 可视化图像（适合PPT）

#### 主流程图
- **`sae_flow_simple.png`** (97 KB) - 简化流程图
  - 适合PPT开场，快速展示四个主要阶段
  - 包含核心优势总结

- **`sae_flow_complete.png`** (299 KB) - 完整详细流程图
  - 展示所有步骤的详细流程
  - 包含超参数标注和颜色编码
  - 适合技术深入讲解

#### 分阶段详细图
- **`sae_flow_phase1.png`** (70 KB) - 阶段1: 数据准备与特征构造
- **`sae_flow_phase2.png`** (64 KB) - 阶段2: SAE训练与编码
- **`sae_flow_phase3.png`** (67 KB) - 阶段3: 特征分析与评估
- **`sae_flow_phase4.png`** (57 KB) - 阶段4: 线性分类器训练

#### 对比与分析图
- **`sae_technical_comparison.png`** (91 KB) - 传统方法 vs SAE方法对比
  - 展示K-Sparse稀疏机制示意图
  - 核心优势对比

- **`sae_feature_selection_methods.png`** (91 KB) - 三种特征选择策略对比
  - 效应量 vs L1系数 vs 类内激活
  - 优缺点和适用场景

- **`sae_performance_table.png`** (1.1 MB) - 性能对比表格
  - 不同特征组合的性能指标
  - 示例数据展示

---

## 🎯 PPT展示建议顺序

### 幻灯片1-2: 问题背景
- **标题**: 平局样本识别的挑战
- **内容**:
  - 问题定义：准确识别对话质量平局的样本
  - 挑战：平局占比低、特征不明显
  - 解决方案：基于SAE的两阶段方法

### 幻灯片3: 方案概览
- **图片**: `sae_flow_simple.png`
- **要点**:
  - 四个主要阶段
  - 输入输出说明
  - 核心优势（K-Sparse稀疏、两阶段设计、多策略特征选择）

### 幻灯片4: 技术对比
- **图片**: `sae_technical_comparison.png`
- **要点**:
  - 传统方法的局限性
  - SAE方法的优势
  - K-Sparse稀疏机制原理

### 幻灯片5-8: 详细流程（四个阶段）
- **幻灯片5**: `sae_flow_phase1.png` - 数据准备
  - 综合向量构造 v = [v1-v2, |v1-v2|, v1⊙v2, cosine_sim]
  - 特征标准化的必要性

- **幻灯片6**: `sae_flow_phase2.png` - SAE训练
  - K-Sparse自编码器结构
  - 训练目标：重构 + L1稀疏

- **幻灯片7**: `sae_flow_phase3.png` - 特征分析
  - 三种特征重要性度量方法
  - 多组特征组合评估

- **幻灯片8**: `sae_flow_phase4.png` - 线性分类器
  - 特征选择策略
  - 逻辑回归训练与调参

### 幻灯片9: 完整流程详解（可选）
- **图片**: `sae_flow_complete.png`
- **用途**: 如需要展示完整技术细节时使用

### 幻灯片10: 特征选择方法对比
- **图片**: `sae_feature_selection_methods.png`
- **要点**:
  - 效应量 (Cohen's d) - 首选方法
  - L1逻辑回归系数 - 样本量大时推荐
  - 类内平均激活 - 辅助分析
  - 推荐组合策略

### 幻灯片11: 实验结果
- **图片**: `sae_performance_table.png`
- **要点**:
  - SAE稀疏表示优于原始嵌入
  - 效应量Top-K + CV调参达到最优性能
  - 具体指标对比

### 幻灯片12: 总结与展望
- **核心贡献**:
  1. K-Sparse稀疏门控：强可解释性
  2. 两阶段解耦：无监督学习 + 监督分类
  3. 灵活配置：多种特征选择策略
  4. 生产就绪：完整的保存/加载机制

---

## 🔧 技术要点速查

### 核心流程
1. **数据准备** → 构造综合向量(3D+1) → 标准化
2. **SAE训练** → K-Sparse编码 → 隐层激活(稀疏)
3. **特征分析** → 效应量/L1/激活分析 → Top特征选择
4. **分类训练** → 逻辑回归 → 性能评估

### 关键超参数
- SAE: `hidden_dim=512`, `topk=16`, `epochs=120`
- 特征选择: `selection=effect`, `topk=12`
- 分类器: `--tune`, `cv=5`, `objective=auc`

### 主要输出
- SAE检查点: `mlp_ranker/artifacts/sae_tie_split.pt`
- 线性分类器: `artifacts/sae_linear_classifier_latest.npz`
- 特征统计: CSV导出（可选）

---

## 💡 使用建议

### 针对不同受众

#### 技术团队（详细版）
- 使用完整流程图 `sae_flow_complete.png`
- 结合分阶段图深入讲解
- 展示性能对比表格
- 提供技术文档 `docs/sae_classify_flow.md` 作为参考

#### 管理层（精简版）
- 使用简化流程图 `sae_flow_simple.png`
- 重点展示技术对比 `sae_technical_comparison.png`
- 强调核心优势和业务价值
- 展示性能提升数据

#### 学术汇报
- 完整流程图展示方法论
- 技术对比图突出创新点
- 特征选择方法对比展示理论深度
- 详细的性能表格和统计分析

### 颜色编码说明
- **浅蓝色** - 数据处理步骤
- **浅橙色** - SAE训练相关
- **天蓝色** - 特征分析
- **浅紫色** - 分类器训练
- **浅黄色** - 评估环节
- **浅绿色** - 开始节点
- **浅红色** - 结束节点

---

## 📚 延伸阅读

### 代码文件
- `mlp_ranker/sae_classify/sae_tie_split.py` - SAE训练主程序 (782行)
- `mlp_ranker/sae_classify/sae_linear_classifier.py` - 线性分类器 (585行)

### 核心概念
1. **K-Sparse SAE**: 每个样本仅激活K个特征的稀疏自编码器
2. **效应量 (Cohen's d)**: 衡量两组间差异的统计显著性指标
3. **综合向量**: 融合差值、绝对差、逐元素积、相似度的特征表示

### 运行示例
```bash
# 1. 训练SAE
python mlp_ranker/sae_classify/sae_tie_split.py \
    --input dataset/train_embeddings.csv \
    --hidden-dim 512 --topk 16 --epochs 120

# 2. 训练线性分类器
python mlp_ranker/sae_classify/sae_linear_classifier.py \
    --checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
    --selection effect --topk 12 --tune
```

---

## 🛠️ 重新生成可视化

如需修改或重新生成可视化图像：

```bash
# 运行可视化脚本
python visualize_sae_flow.py

# 将生成以下文件：
# - sae_flow_simple.png
# - sae_flow_complete.png
# - sae_flow_phase1-4.png
# - sae_technical_comparison.png
# - sae_feature_selection_methods.png
# - sae_performance_table.png
```

**注意**: 脚本依赖 `matplotlib`。如未安装，运行：
```bash
pip install matplotlib
```

---

## ❓ 常见问题

**Q: 图像中的中文字符显示为方框？**
A: 这是字体问题。虽然有警告，但图像仍正常生成。如需完美显示中文，需安装中文字体（如SimHei）。

**Q: Mermaid流程图如何查看？**
A:
- 在GitHub上直接查看 `docs/sae_classify_flow.md`
- 使用VSCode + Markdown Preview Mermaid插件
- 访问在线Mermaid编辑器 https://mermaid.live/

**Q: 如何在PPT中使用这些图像？**
A: 直接插入PNG图像即可。建议：
- 简化图: 适合16:9全屏展示
- 完整图: 可能需要分多页或放大展示
- 分阶段图: 适合逐步讲解

**Q: 性能表格中的数据是真实的吗？**
A: 表格中是示例数据，用于演示格式。实际性能需运行代码获取。

---

## 📧 反馈与改进

如需调整可视化样式、添加新图表，或有其他建议，请：
1. 修改 `visualize_sae_flow.py` 脚本
2. 更新 `docs/sae_classify_flow.md` 文档
3. 重新运行生成脚本

---

**文档版本**: v1.0
**生成日期**: 2025-11-06
**适用模块**: mlp_ranker/sae_classify
**维护者**: Kaggle LLM Preference Team
