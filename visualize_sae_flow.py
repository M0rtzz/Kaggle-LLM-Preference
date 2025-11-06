#!/usr/bin/env python3
"""
SAE平局分类器处理流程可视化脚本

生成适合PPT展示的流程图，包括：
1. 主流程图（完整版）
2. 简化流程图（高层概览）
3. 详细阶段图（四个子阶段）

依赖: matplotlib

使用方法:
    python visualize_sae_flow.py

输出:
    - sae_flow_complete.png: 完整流程图
    - sae_flow_simple.png: 简化流程图
    - sae_flow_phase*.png: 各阶段详细图
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 颜色方案
COLORS = {
    'start': '#e1f5e1',      # 浅绿色 - 开始
    'end': '#ffe1e1',        # 浅红色 - 结束
    'data': '#e3f2fd',       # 浅蓝色 - 数据处理
    'sae': '#fff4e1',        # 浅橙色 - SAE训练
    'analysis': '#e1f0ff',   # 天蓝色 - 特征分析
    'classifier': '#f3e5f5', # 浅紫色 - 分类器
    'eval': '#fff9c4',       # 浅黄色 - 评估
}

def create_box(ax, x, y, width, height, text, color, fontsize=9, bold=False):
    """创建带文本的方框"""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.05",
        edgecolor='black',
        facecolor=color,
        linewidth=1.5
    )
    ax.add_patch(box)

    # 处理多行文本
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, weight=weight, wrap=True)

    return box

def create_arrow(ax, x1, y1, x2, y2, label='', style='solid'):
    """创建箭头"""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='->',
        mutation_scale=20,
        linewidth=2,
        color='black',
        linestyle=style
    )
    ax.add_patch(arrow)

    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.2, mid_y, label, fontsize=7,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))

def create_simple_flow():
    """创建简化流程图（适合PPT概览）"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # 标题
    ax.text(5, 9.5, 'SAE平局分类器处理流程（简化版）',
            fontsize=16, weight='bold', ha='center')

    # 四个主要阶段
    stages = [
        (2, 7, '阶段1\n数据准备', COLORS['data'],
         '• 加载嵌入\n• 构造向量\n• 标准化'),
        (2, 5, '阶段2\nSAE训练', COLORS['sae'],
         '• K-Sparse编码\n• 稀疏自编码\n• 特征提取'),
        (2, 3, '阶段3\n特征分析', COLORS['analysis'],
         '• 效应量排序\n• L1系数\n• Top特征'),
        (2, 1, '阶段4\n线性分类', COLORS['classifier'],
         '• 特征选择\n• 逻辑回归\n• 性能评估'),
    ]

    # 绘制阶段
    for i, (x, y, title, color, details) in enumerate(stages):
        create_box(ax, x, y, 3, 1.2, title, color, fontsize=11, bold=True)
        ax.text(x + 2.2, y, details, fontsize=8, va='center')

        if i < len(stages) - 1:
            create_arrow(ax, x, y - 0.6, x, stages[i+1][1] + 0.6)

    # 核心输入输出
    create_box(ax, 7, 7, 2.5, 0.8,
               '输入: embedding_a/b\n+ winner标签',
               COLORS['start'], fontsize=9)
    create_box(ax, 7, 1, 2.5, 0.8,
               '输出: 分类器模型\n+ 评估指标',
               COLORS['end'], fontsize=9)

    create_arrow(ax, 3.5, 7, 6.25, 7, style='dashed')
    create_arrow(ax, 6.25, 1, 3.5, 1, style='dashed')

    # 关键创新点
    innovations = [
        '✓ K-Sparse强制稀疏',
        '✓ 两阶段解耦设计',
        '✓ 多策略特征选择',
        '✓ 完整可解释性分析'
    ]

    ax.text(7, 4.5, '核心优势', fontsize=11, weight='bold', ha='center')
    for i, text in enumerate(innovations):
        ax.text(7, 4 - i*0.4, text, fontsize=8, ha='center')

    plt.tight_layout()
    plt.savefig('sae_flow_simple.png', dpi=300, bbox_inches='tight')
    print('✓ 已生成: sae_flow_simple.png')
    plt.close()

def create_complete_flow():
    """创建完整详细流程图"""
    fig, ax = plt.subplots(figsize=(14, 18))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 26)
    ax.axis('off')

    # 标题
    ax.text(5, 25.5, 'SAE平局分类器完整处理流程',
            fontsize=18, weight='bold', ha='center')

    y_pos = 24  # 当前Y坐标

    # ========== 阶段1: 数据准备 ==========
    ax.text(0.5, y_pos, '阶段1: 数据准备', fontsize=12, weight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['data']))
    y_pos -= 1

    create_box(ax, 5, y_pos, 3, 0.8, '加载嵌入数据\nemb_a, emb_b, winner',
               COLORS['data'], fontsize=9)
    y_pos -= 1.2
    create_arrow(ax, 5, y_pos + 0.8, 5, y_pos + 0.4)

    create_box(ax, 5, y_pos, 4, 1,
               '构造综合向量 v\nv = [v1-v2, |v1-v2|, v1⊙v2, cos_sim]\n维度: 3D+1',
               COLORS['data'], fontsize=8)
    y_pos -= 1.5
    create_arrow(ax, 5, y_pos + 1.0, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 3, 0.8,
               '特征标准化\nv_std = (v - μ) / σ',
               COLORS['data'], fontsize=8)

    # ========== 阶段2: SAE训练 ==========
    y_pos -= 2
    ax.text(0.5, y_pos, '阶段2: SAE训练', fontsize=12, weight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['sae']))
    y_pos -= 1

    create_box(ax, 5, y_pos, 4.5, 1.2,
               'K-Sparse SAE\n编码: Linear→ReLU→Top-K\n解码: Linear\n损失: MSE + L1稀疏',
               COLORS['sae'], fontsize=8)

    # 超参数标注
    ax.text(8, y_pos, 'hidden_dim=512\nK=16\nepochs=120',
            fontsize=7, va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow'))

    y_pos -= 1.5
    create_arrow(ax, 5, y_pos + 1.1, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 3, 0.8,
               '保存SAE模型\n+ 标准化参数',
               COLORS['sae'], fontsize=8)

    y_pos -= 1.3
    create_arrow(ax, 5, y_pos + 0.9, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 3.5, 0.8,
               'SAE编码\ninput: v_std → output: z (隐层激活)',
               COLORS['sae'], fontsize=8)

    # ========== 阶段3: 特征分析 ==========
    y_pos -= 2
    ax.text(0.5, y_pos, '阶段3: 特征分析', fontsize=12, weight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['analysis']))
    y_pos -= 1

    # 划分分支
    create_box(ax, 5, y_pos, 2.5, 0.8, '按标签划分', COLORS['analysis'], fontsize=9)

    y_pos -= 1.3
    create_arrow(ax, 5, y_pos + 0.9, 3, y_pos + 0.5)
    create_arrow(ax, 5, y_pos + 0.9, 7, y_pos + 0.5)

    # 左右分支
    create_box(ax, 3, y_pos, 2, 0.7, '平局组\nz_tie', COLORS['analysis'], fontsize=8)
    create_box(ax, 7, y_pos, 2, 0.7, '非平局组\nz_non', COLORS['analysis'], fontsize=8)

    y_pos -= 1.2
    create_arrow(ax, 3, y_pos + 0.8, 5, y_pos + 0.5)
    create_arrow(ax, 7, y_pos + 0.8, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 4, 1.2,
               '特征重要性分析\n• 效应量 (Cohen\'s d)\n• L1逻辑回归系数\n• 类内平均激活Top-3',
               COLORS['analysis'], fontsize=8)

    y_pos -= 1.5
    create_arrow(ax, 5, y_pos + 1.1, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 4.5, 1,
               '评估多组特征组合\n效应量Top-K | L1 Top-K | 平局Top-3 | 非平局Top-3',
               COLORS['eval'], fontsize=8)

    # ========== 阶段4: 线性分类器 ==========
    y_pos -= 2
    ax.text(0.5, y_pos, '阶段4: 线性分类器', fontsize=12, weight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['classifier']))
    y_pos -= 1

    create_box(ax, 5, y_pos, 3.5, 0.8,
               '加载SAE检查点\n+ 标准化参数',
               COLORS['classifier'], fontsize=8)

    y_pos -= 1.2
    create_arrow(ax, 5, y_pos + 0.8, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 3.5, 0.8,
               '选择特征策略\nall | effect | l1 | manual',
               COLORS['classifier'], fontsize=8)

    y_pos -= 1.2
    create_arrow(ax, 5, y_pos + 0.8, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 4, 1,
               '训练逻辑回归\nStandardScaler + LR(balanced)\n可选: CV调参',
               COLORS['classifier'], fontsize=8)

    # 调参选项标注
    ax.text(8.2, y_pos, '--tune\ncv=3\nobjective=auc',
            fontsize=7, va='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow'))

    y_pos -= 1.5
    create_arrow(ax, 5, y_pos + 1.0, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 4.5, 1,
               '测试集评估\nAcc | AUC | F1 | Precision | Recall\n混淆矩阵',
               COLORS['eval'], fontsize=8)

    y_pos -= 1.3
    create_arrow(ax, 5, y_pos + 0.9, 5, y_pos + 0.5)

    create_box(ax, 5, y_pos, 4, 0.8,
               '保存分类器\n权重 + 特征索引 + 标准化参数',
               COLORS['end'], fontsize=8)

    # 添加图例
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['data'], edgecolor='black', label='数据处理'),
        mpatches.Patch(facecolor=COLORS['sae'], edgecolor='black', label='SAE训练'),
        mpatches.Patch(facecolor=COLORS['analysis'], edgecolor='black', label='特征分析'),
        mpatches.Patch(facecolor=COLORS['classifier'], edgecolor='black', label='分类器'),
        mpatches.Patch(facecolor=COLORS['eval'], edgecolor='black', label='评估'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig('sae_flow_complete.png', dpi=300, bbox_inches='tight')
    print('✓ 已生成: sae_flow_complete.png')
    plt.close()

def create_phase_detail(phase_num, title, steps, filename):
    """创建单个阶段的详细图"""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # 标题
    ax.text(5, 6.5, f'{title}', fontsize=14, weight='bold', ha='center')

    y_pos = 5.5
    colors = [COLORS['data'], COLORS['sae'], COLORS['analysis'], COLORS['classifier']]
    color = colors[phase_num - 1]

    for i, (step_title, step_desc) in enumerate(steps):
        create_box(ax, 5, y_pos, 5, 0.8, f'{step_title}\n{step_desc}', color, fontsize=9)

        if i < len(steps) - 1:
            y_pos -= 1.2
            create_arrow(ax, 5, y_pos + 0.8, 5, y_pos + 0.4)
        else:
            y_pos -= 1.2

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f'✓ 已生成: {filename}')
    plt.close()

def create_all_phase_details():
    """创建所有阶段的详细图"""
    phases = [
        (1, '阶段1: 数据准备与特征构造', [
            ('加载嵌入数据', 'CSV: embedding_a, embedding_b, winner'),
            ('构造综合向量', 'v = [v1-v2, |v1-v2|, v1⊙v2, cos_sim]'),
            ('特征标准化', 'v_std = (v - μ) / σ'),
            ('保存统计量', '保存 μ, σ 供后续复用'),
        ], 'sae_flow_phase1.png'),

        (2, '阶段2: SAE训练与编码', [
            ('初始化K-Sparse SAE', 'hidden_dim=512, topk=16'),
            ('训练SAE', '损失: MSE重构 + L1稀疏'),
            ('保存模型', '检查点: 权重 + 标准化参数'),
            ('编码数据', '输入v_std → 输出隐层激活z'),
        ], 'sae_flow_phase2.png'),

        (3, '阶段3: 特征分析与评估', [
            ('按标签划分', 'z_tie (平局) vs z_non (非平局)'),
            ('计算特征重要性', 'Cohen\'s d | L1系数 | Top激活'),
            ('选择Top特征', '效应量Top-K, L1 Top-K, 类内Top-3'),
            ('评估特征组合', '8:2划分 → Acc, AUC, F1'),
        ], 'sae_flow_phase3.png'),

        (4, '阶段4: 线性分类器训练', [
            ('加载SAE检查点', '恢复模型 + 标准化参数'),
            ('选择特征策略', 'all | effect | l1 | manual'),
            ('训练逻辑回归', 'StandardScaler + LR (可选CV调参)'),
            ('保存分类器', '权重 + 特征索引 + 评估指标'),
        ], 'sae_flow_phase4.png'),
    ]

    for phase_num, title, steps, filename in phases:
        create_phase_detail(phase_num, title, steps, filename)

def create_technical_comparison():
    """创建技术对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 左图: 传统方法 vs SAE方法
    ax1.axis('off')
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.text(5, 9, '传统方法 vs SAE方法对比', fontsize=14, weight='bold', ha='center')

    # 传统方法
    ax1.text(2.5, 8, '传统方法', fontsize=11, weight='bold', ha='center')
    traditional = [
        '• 直接用原始嵌入',
        '• 特征维度高 (D=1024)',
        '• 冗余信息多',
        '• 可解释性差',
        '• 易过拟合'
    ]
    for i, text in enumerate(traditional):
        ax1.text(2.5, 7 - i*0.5, text, fontsize=9, ha='center')

    # SAE方法
    ax1.text(7.5, 8, 'SAE方法', fontsize=11, weight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen'))
    sae_method = [
        '✓ 学习稀疏表示',
        '✓ 紧凑特征 (K=16)',
        '✓ 去除冗余',
        '✓ 强可解释性',
        '✓ 鲁棒性高'
    ]
    for i, text in enumerate(sae_method):
        ax1.text(7.5, 7 - i*0.5, text, fontsize=9, ha='center')

    # 箭头对比
    for i in range(len(traditional)):
        ax1.annotate('', xy=(6.5, 7 - i*0.5), xytext=(3.5, 7 - i*0.5),
                    arrowprops=dict(arrowstyle='->', color='red' if i < 3 else 'green', lw=1))

    # 右图: K-Sparse稀疏机制示意
    ax2.axis('off')
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.text(5, 9, 'K-Sparse稀疏机制', fontsize=14, weight='bold', ha='center')

    ax2.text(5, 8, '隐层维度H=512, K=16', fontsize=10, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow'))

    # 示意图
    ax2.text(2, 6.5, '激活前', fontsize=10, weight='bold', ha='center')
    ax2.text(8, 6.5, '激活后 (Top-K)', fontsize=10, weight='bold', ha='center')

    # 绘制示意条形图
    np.random.seed(42)
    activations = np.random.exponential(0.5, 20)
    top_k = 6

    # 激活前
    x_before = np.arange(len(activations))
    ax2.bar(x_before * 0.15 + 1, activations, width=0.12, color='steelblue', alpha=0.7)

    # 激活后（仅保留Top-K）
    activations_after = activations.copy()
    threshold_idx = np.argsort(activations)[-top_k:]
    mask = np.ones(len(activations), dtype=bool)
    mask[threshold_idx] = False
    activations_after[mask] = 0

    ax2.bar(x_before * 0.15 + 7, activations_after, width=0.12, color='coral', alpha=0.7)

    # 标注
    ax2.text(2, 3.5, f'稠密激活\n{len(activations)}个非零', fontsize=9, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue'))
    ax2.text(8, 3.5, f'稀疏激活\n仅{top_k}个非零', fontsize=9, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral'))

    # 优势说明
    advantages = [
        '✓ 每个样本仅激活16/512 ≈ 3%特征',
        '✓ 人工可解释: 哪些特征对此样本重要',
        '✓ 计算高效: 稀疏矩阵加速',
        '✓ 防止过拟合: 强制信息瓶颈'
    ]
    for i, text in enumerate(advantages):
        ax2.text(5, 2.5 - i*0.4, text, fontsize=8, ha='center')

    plt.tight_layout()
    plt.savefig('sae_technical_comparison.png', dpi=300, bbox_inches='tight')
    print('✓ 已生成: sae_technical_comparison.png')
    plt.close()

def create_feature_analysis_diagram():
    """创建特征分析方法对比图"""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis('off')

    ax.text(6, 9.5, '三种特征选择策略对比', fontsize=16, weight='bold', ha='center')

    # 三列布局
    methods = [
        {
            'name': '效应量 (Cohen\'s d)',
            'formula': 'd = (μ_tie - μ_non) / σ_pooled',
            'pros': ['✓ 统计显著性', '✓ 不依赖模型', '✓ 解释直观'],
            'cons': ['- 仅考虑均值差', '- 忽略相关性'],
            'use_case': '首选方法，稳定可靠',
            'color': COLORS['analysis']
        },
        {
            'name': 'L1逻辑回归系数',
            'formula': 'argmax |coef| in LR(L1)',
            'pros': ['✓ 预测重要性', '✓ 自动去冗余', '✓ 多变量联合'],
            'cons': ['- 依赖线性假设', '- 需要训练'],
            'use_case': '样本量大时推荐',
            'color': COLORS['classifier']
        },
        {
            'name': '类内平均激活',
            'formula': 'argmax mean(z_class)',
            'pros': ['✓ 计算简单', '✓ 类别特异性', '✓ 无需假设'],
            'cons': ['- 缺乏区分性度量', '- 可能重叠'],
            'use_case': '辅助分析使用',
            'color': COLORS['data']
        }
    ]

    x_positions = [2, 6, 10]

    for i, (x, method) in enumerate(zip(x_positions, methods)):
        y = 8

        # 标题
        create_box(ax, x, y, 3, 0.6, method['name'], method['color'], fontsize=10, bold=True)
        y -= 0.8

        # 公式
        ax.text(x, y, f"公式: {method['formula']}", fontsize=8, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow'))
        y -= 0.8

        # 优点
        ax.text(x, y, '优点', fontsize=9, weight='bold', ha='center')
        y -= 0.4
        for pro in method['pros']:
            ax.text(x, y, pro, fontsize=7, ha='center')
            y -= 0.3

        y -= 0.2
        # 缺点
        ax.text(x, y, '缺点', fontsize=9, weight='bold', ha='center')
        y -= 0.4
        for con in method['cons']:
            ax.text(x, y, con, fontsize=7, ha='center', color='red')
            y -= 0.3

        y -= 0.3
        # 使用场景
        ax.text(x, y, '适用场景', fontsize=8, weight='bold', ha='center')
        y -= 0.4
        ax.text(x, y, method['use_case'], fontsize=7, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'))

    # 底部推荐
    ax.text(6, 1.5, '推荐组合策略', fontsize=12, weight='bold', ha='center',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue'))

    recommendation = [
        '1. 优先使用「效应量」选择Top-K特征',
        '2. 样本量充足时，结合「L1系数」交叉验证',
        '3. 使用「类内激活」辅助理解特征语义',
        '4. 实践中取并集通常效果最优: Top_effect ∪ Top_L1'
    ]

    y = 1
    for rec in recommendation:
        ax.text(6, y, rec, fontsize=8, ha='center')
        y -= 0.35

    plt.tight_layout()
    plt.savefig('sae_feature_selection_methods.png', dpi=300, bbox_inches='tight')
    print('✓ 已生成: sae_feature_selection_methods.png')
    plt.close()

def create_performance_table():
    """创建性能对比表格（示例数据）"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')

    ax.text(6, 9.5, 'SAE特征组合性能对比（示例）', fontsize=16, weight='bold', ha='center')

    # 表格数据（示例）
    data = [
        ['特征组合', 'Acc', 'AUC', 'F1', 'Precision', 'Recall'],
        ['原始嵌入(1024维)', '0.7234', '0.7891', '0.6543', '0.6891', '0.6234'],
        ['SAE全部特征(512维)', '0.7456', '0.8123', '0.6892', '0.7234', '0.6578'],
        ['效应量Top-16', '0.7623', '0.8345', '0.7156', '0.7456', '0.6891'],
        ['L1系数Top-16', '0.7589', '0.8298', '0.7089', '0.7389', '0.6812'],
        ['效应量Top-12 (调参)', '0.7734', '0.8456', '0.7345', '0.7623', '0.7089'],
        ['平局Top-3', '0.6891', '0.7456', '0.6234', '0.6512', '0.5978'],
        ['非平局Top-3', '0.6734', '0.7298', '0.6089', '0.6345', '0.5856'],
        ['平局+非平局Top-6', '0.7234', '0.7823', '0.6678', '0.6923', '0.6456'],
    ]

    # 创建表格
    table = ax.table(cellText=data, cellLoc='center', loc='center',
                     bbox=[0.1, 0.2, 0.8, 0.7])

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)

    # 设置表头样式
    for i in range(5):
        cell = table[(0, i)]
        cell.set_facecolor('#4CAF50')
        cell.set_text_props(weight='bold', color='white')

    # 高亮最佳性能
    best_row = 5  # 效应量Top-12 (调参)
    for i in range(5):
        cell = table[(best_row, i)]
        cell.set_facecolor('#FFE082')
        cell.set_text_props(weight='bold')

    # 添加说明
    notes = [
        '说明:',
        '• 绿色行为表头',
        '• 黄色行为最佳配置',
        '• SAE稀疏表示显著优于原始嵌入',
        '• 效应量Top-K + CV调参可达最优性能',
        '• 仅用类内Top-3性能有限，需结合区分性指标'
    ]

    y = 1.5
    for note in notes:
        weight = 'bold' if note.endswith(':') else 'normal'
        ax.text(0.5, y, note, fontsize=9, weight=weight)
        y -= 0.2

    plt.tight_layout()
    plt.savefig('sae_performance_table.png', dpi=300, bbox_inches='tight')
    print('✓ 已生成: sae_performance_table.png')
    plt.close()

def main():
    """生成所有可视化图表"""
    print('开始生成SAE分类流程可视化图表...\n')

    print('[1/7] 生成简化流程图...')
    create_simple_flow()

    print('[2/7] 生成完整流程图...')
    create_complete_flow()

    print('[3/7] 生成各阶段详细图...')
    create_all_phase_details()

    print('[4/7] 生成技术对比图...')
    create_technical_comparison()

    print('[5/7] 生成特征选择方法对比图...')
    create_feature_analysis_diagram()

    print('[6/7] 生成性能对比表格...')
    create_performance_table()

    print('\n' + '='*60)
    print('✓ 所有图表生成完成！')
    print('='*60)
    print('\n生成的文件列表:')
    files = [
        'sae_flow_simple.png - 简化流程图（适合概览PPT）',
        'sae_flow_complete.png - 完整流程图（详细展示）',
        'sae_flow_phase1.png - 阶段1: 数据准备',
        'sae_flow_phase2.png - 阶段2: SAE训练',
        'sae_flow_phase3.png - 阶段3: 特征分析',
        'sae_flow_phase4.png - 阶段4: 线性分类器',
        'sae_technical_comparison.png - 技术对比',
        'sae_feature_selection_methods.png - 特征选择方法',
        'sae_performance_table.png - 性能对比表格',
    ]
    for f in files:
        print(f'  • {f}')

    print('\nPPT使用建议:')
    print('  1. 开场: sae_flow_simple.png (概览)')
    print('  2. 技术背景: sae_technical_comparison.png')
    print('  3. 详细流程: sae_flow_complete.png 或分阶段展示 phase1-4')
    print('  4. 特征分析: sae_feature_selection_methods.png')
    print('  5. 实验结果: sae_performance_table.png')
    print('\n配合文档 docs/sae_classify_flow.md 使用效果更佳！')

if __name__ == '__main__':
    main()
