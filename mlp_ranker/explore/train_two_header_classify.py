"""
双头输出训练脚本：先判平局，再判胜负。

架构要点：
- 模型输出 tie_logit 与 winner_logits
- 训练同时优化两个头（BCE + CE）
- 推理：若 sigmoid(tie_logit) ≥ 阈值 → 平局，否则 winner argmax

此脚本包含完整的模型架构、损失函数和训练流程，无需外部模块依赖。
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_


# ========== 模型架构 ==========

def build_features(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """
    基于两条嵌入向量构造差分特征。

    参数:
        v1: 张量 [B, d]，response A的嵌入
        v2: 张量 [B, d]，response B的嵌入

    返回:
        拼接后的特征 [B, 3d]：[差分, 绝对差分, Hadamard积]
    """
    delta = v1 - v2
    abs_delta = delta.abs()
    hadamard = v1 * v2
    return torch.cat([delta, abs_delta, hadamard], dim=-1)


def build_tie_features_v2(
    v1: torch.Tensor,
    v2: torch.Tensor,
    direction_w: torch.Tensor | None = None,
    topk_dims: list[int] | None = None,
    delta_std: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    增强型平局判定特征（V2）：通过丰富的统计特征放大微弱的判别信号。

    设计理念：
    - 平局 = 高度不确定性 = 特征分布模糊
    - 需要捕捉差分向量Δ的"形状"、"方向"、"尺度"等多维度信息

    参数:
        v1: [B, d] response A的嵌入
        v2: [B, d] response B的嵌入
        direction_w: [d] 可选的判别方向先验（mean(Δ_A) - mean(Δ_B)）
        topk_dims: 可选的Top-K判别维度索引列表
        delta_std: [d] 可选的Δ标准差（用于白化特征）
        eps: 数值稳定性小常数

    返回:
        [B, n_features] 增强特征向量（约30-50维）

    特征组成：
    1. 相似度基础特征（3维）：cos, L2, L2²
    2. 多尺度范数（6维）：L1/L2/L∞ + 比率
    3. 分布统计特征（8维）：偏度/峰度/熵/稀疏度/分位数
    4. 方向一致性（3维，需direction_w）：投影/对齐度/夹角
    5. Top-K维度聚合（6维，需topk_dims）：判别维度的统计量
    6. 白化增强特征（12维，需delta_std）：白化后的统计量
    """
    B, d = v1.shape
    device = v1.device
    features = []

    # ========== 1. 相似度基础特征（3维） ==========
    cos = F.cosine_similarity(v1, v2, dim=-1, eps=eps).unsqueeze(-1)  # [B, 1]
    l2 = torch.norm(v1 - v2, p=2, dim=-1, keepdim=True)                # [B, 1]
    l2_sq = l2 * l2                                                    # [B, 1]
    features.extend([cos, l2, l2_sq])

    # ========== 2. 多尺度范数特征（6维） ==========
    delta = v1 - v2  # [B, d]
    l1 = torch.norm(delta, p=1, dim=-1, keepdim=True)                 # [B, 1]
    l_inf = torch.norm(delta, p=float('inf'), dim=-1, keepdim=True)   # [B, 1]

    # 范数比率（形状信息）
    l1_l2_ratio = l1 / (l2 + eps)      # [B, 1]
    linf_l2_ratio = l_inf / (l2 + eps) # [B, 1]
    linf_l1_ratio = l_inf / (l1 + eps) # [B, 1]

    features.extend([l1, l_inf, l1_l2_ratio, linf_l2_ratio, linf_l1_ratio])

    # ========== 3. 分布统计特征（8维） ==========
    # 3.1 偏度和峰度（高阶矩）
    delta_mean = delta.mean(dim=-1, keepdim=True)  # [B, 1]
    delta_centered = delta - delta_mean             # [B, d]
    delta_std_local = delta.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)  # [B, 1]

    # 偏度 = E[(X-μ)³] / σ³
    skewness = (delta_centered.pow(3).mean(dim=-1, keepdim=True)) / (delta_std_local.pow(3) + eps)  # [B, 1]

    # 峰度 = E[(X-μ)⁴] / σ⁴
    kurtosis = (delta_centered.pow(4).mean(dim=-1, keepdim=True)) / (delta_std_local.pow(4) + eps)  # [B, 1]

    # 3.2 稀疏度（小值比例）
    sparsity_01 = (delta.abs() < 0.1).float().mean(dim=-1, keepdim=True)  # [B, 1]
    sparsity_025 = (delta.abs() < 0.25).float().mean(dim=-1, keepdim=True)  # [B, 1]

    # 3.3 分位数特征（25%, 50%, 75%）
    delta_sorted = delta.abs().sort(dim=-1)[0]  # [B, d] 升序
    q25_idx = max(1, int(d * 0.25))
    q50_idx = max(1, int(d * 0.50))
    q75_idx = max(1, int(d * 0.75))

    q25 = delta_sorted[:, q25_idx].unsqueeze(-1)  # [B, 1]
    q50 = delta_sorted[:, q50_idx].unsqueeze(-1)  # [B, 1]
    q75 = delta_sorted[:, q75_idx].unsqueeze(-1)  # [B, 1]
    iqr = q75 - q25  # 四分位距 [B, 1]

    features.extend([skewness, kurtosis, sparsity_01, sparsity_025, q25, q50, q75, iqr])

    # ========== 4. 方向一致性特征（3维，可选） ==========
    if direction_w is not None:
        w = direction_w.view(1, -1).to(device)  # [1, d]
        w_norm = torch.norm(w, p=2).clamp_min(eps)
        w_unit = w / w_norm  # [1, d]

        # 4.1 在判别方向上的投影（有向距离）
        proj_w = (delta * w_unit).sum(dim=-1, keepdim=True)  # [B, 1]

        # 4.2 方向对齐度（无向相似度）
        alignment = proj_w.abs() / (l2 + eps)  # [B, 1]

        # 4.3 夹角余弦
        cos_w = proj_w / (l2 + eps)  # [B, 1]

        features.extend([proj_w, alignment, cos_w])

    # ========== 5. Top-K维度聚合特征（6维，可选） ==========
    if topk_dims is not None and len(topk_dims) > 0:
        dims_t = torch.tensor(topk_dims, dtype=torch.long, device=device)
        delta_topk = delta.index_select(dim=-1, index=dims_t)  # [B, k]

        # 5.1 Top-K维度的统计量
        topk_mean = delta_topk.mean(dim=-1, keepdim=True)  # [B, 1]
        topk_std = delta_topk.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)  # [B, 1]
        topk_max = delta_topk.abs().amax(dim=-1, keepdim=True)  # [B, 1]
        topk_min = delta_topk.abs().amin(dim=-1, keepdim=True)  # [B, 1]

        # 5.2 Top-K占总能量的比例
        topk_energy = (delta_topk ** 2).sum(dim=-1, keepdim=True)  # [B, 1]
        total_energy = (delta ** 2).sum(dim=-1, keepdim=True).clamp_min(eps)  # [B, 1]
        topk_energy_ratio = topk_energy / total_energy  # [B, 1]

        # 5.3 Top-K的L2范数
        topk_l2 = torch.norm(delta_topk, p=2, dim=-1, keepdim=True)  # [B, 1]

        features.extend([topk_mean, topk_std, topk_max, topk_min, topk_energy_ratio, topk_l2])

    # ========== 6. 白化增强特征（12维，可选） ==========
    if delta_std is not None:
        std = delta_std.view(1, -1).to(device)  # [1, d]
        delta_whitened = delta / std.clamp_min(eps)  # [B, d]

        # 6.1 白化后的多尺度范数
        w_l1 = torch.norm(delta_whitened, p=1, dim=-1, keepdim=True)  # [B, 1]
        w_l2 = torch.norm(delta_whitened, p=2, dim=-1, keepdim=True)  # [B, 1]
        w_linf = torch.norm(delta_whitened, p=float('inf'), dim=-1, keepdim=True)  # [B, 1]

        # 6.2 白化后的分布统计
        w_mean = delta_whitened.mean(dim=-1, keepdim=True)  # [B, 1]
        w_std = delta_whitened.std(dim=-1, keepdim=True, unbiased=False).clamp_min(eps)  # [B, 1]

        # 6.3 白化后的稀疏度（不同阈值）
        w_frac_01 = (delta_whitened.abs() < 0.1).float().mean(dim=-1, keepdim=True)  # [B, 1]
        w_frac_025 = (delta_whitened.abs() < 0.25).float().mean(dim=-1, keepdim=True)  # [B, 1]
        w_frac_05 = (delta_whitened.abs() < 0.5).float().mean(dim=-1, keepdim=True)  # [B, 1]

        # 6.4 白化后的分位数
        w_sorted = delta_whitened.abs().sort(dim=-1)[0]  # [B, d]
        w_q50 = w_sorted[:, q50_idx].unsqueeze(-1)  # [B, 1]
        w_q75 = w_sorted[:, q75_idx].unsqueeze(-1)  # [B, 1]

        # 6.5 白化后的能量集中度
        w_energy_ratio = (delta_whitened ** 2).amax(dim=-1, keepdim=True) / (w_l2 ** 2 + eps)  # [B, 1]

        features.extend([w_l1, w_l2, w_linf, w_mean, w_std, w_frac_01, w_frac_025, w_frac_05, w_q50, w_q75, w_energy_ratio])

    # 拼接所有特征
    result = torch.cat(features, dim=-1)  # [B, n_features]
    return result


class TwoHeadRanker(nn.Module):
    """
    双头排序器（增强版V2）：
    - tie头：二分类logit，判定是否平局（使用增强特征+更大容量）
    - winner头：二分类logits，判定A/B胜负

    结构改进：
    1) Tie头使用build_tie_features_v2获取丰富的统计特征（30-50维）
    2) Tie头网络容量增大（mlp_hidden//2 → mlp_hidden，3层深度）
    3) Winner头保持原有结构（基于差分特征）
    4) 支持方向先验和Top-K维度信息注入
    """

    def __init__(
        self,
        d: int,
        low_rank: int = 128,
        mlp_hidden: int = 256,
        normalize_inputs: bool = True,
        dropout: float = 0.1,
        # V2增强特征开关
        use_enhanced_tie_features: bool = True,
        # V2特征依赖的先验信息（可选）
        direction_w: torch.Tensor | None = None,
        topk_dims: list[int] | None = None,
        tie_delta_std: torch.Tensor | None = None,
        # 向后兼容的旧特征开关（use_enhanced=False时生效）
        use_tie_sim_features: bool = True,
        use_tie_whitened_diff: bool = False,
        tie_small_threshold: float = 0.25,
    ) -> None:
        super().__init__()
        self.normalize_inputs = normalize_inputs
        self.use_enhanced_tie_features = use_enhanced_tie_features

        # 保存先验信息为buffer（避免参数化）
        if direction_w is not None:
            self.register_buffer("direction_w", direction_w.view(-1))
        else:
            self.direction_w = None  # type: ignore[assignment]

        if topk_dims is not None:
            self.topk_dims = list(topk_dims)
        else:
            self.topk_dims = None

        if tie_delta_std is not None:
            self.register_buffer("tie_delta_std", tie_delta_std.view(-1))
        else:
            self.tie_delta_std = None  # type: ignore[assignment]

        # 旧版兼容参数
        self.use_tie_sim_features = use_tie_sim_features
        self.use_tie_whitened_diff = bool(use_tie_whitened_diff and (tie_delta_std is not None))
        self.tie_small_threshold = float(tie_small_threshold)

        # Bilinear交互（保留，作为额外线索）
        self.u_proj = nn.Linear(d, low_rank, bias=False)
        self.v_proj = nn.Linear(d, low_rank, bias=False)
        self.bilinear_scale = 1.0 / math.sqrt(max(low_rank, 1))

        # Winner头特征（不变）
        feature_dim = 3 * d
        self.feature_norm = nn.LayerNorm(feature_dim)

        # Tie头特征维度计算
        if self.use_enhanced_tie_features:
            # V2增强特征维度估算（根据build_tie_features_v2）
            # 基础：3(cos/L2/L2²) + 5(L1/L∞/比率) + 8(分布统计) = 16维
            tie_feature_dim = 3 + 5 + 8  # 基础16维
            if self.direction_w is not None:
                tie_feature_dim += 3  # 方向特征
            if self.topk_dims is not None and len(self.topk_dims) > 0:
                tie_feature_dim += 6  # Top-K特征
            if self.tie_delta_std is not None:
                tie_feature_dim += 11  # 白化特征（实际11维，不是12）
        else:
            # 旧版特征维度
            tie_extra = (3 if self.use_tie_sim_features else 0) + (4 if self.use_tie_whitened_diff else 0)
            tie_feature_dim = feature_dim + tie_extra

        self.tie_feature_norm = nn.LayerNorm(tie_feature_dim)

        # Tie头MLP（V2增强：更大容量+更深层次）
        if self.use_enhanced_tie_features:
            self.tie_mlp = nn.Sequential(
                nn.Linear(tie_feature_dim, mlp_hidden),      # 从mlp_hidden//2增大到mlp_hidden
                nn.GELU(),
                nn.LayerNorm(mlp_hidden),                    # 添加LayerNorm稳定训练
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, mlp_hidden // 2),      # 额外一层
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden // 2, 1),               # 输出logit
            )
        else:
            # 旧版tie头（兼容）
            self.tie_mlp = nn.Sequential(
                nn.Linear(tie_feature_dim, mlp_hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden // 2, 1),
            )

        # Winner头MLP（不变）
        self.win_mlp = nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 2),  # logits: [A, B]
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """参数初始化（保守）。"""
        nn.init.xavier_normal_(self.u_proj.weight, gain=0.01)
        nn.init.xavier_normal_(self.v_proj.weight, gain=0.01)
        for module in [self.tie_mlp, self.win_mlp]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播。

        参数:
            v1: [B, d]，response A嵌入
            v2: [B, d]，response B嵌入
        返回:
            tie_logit: [B, 1]，平局logit（sigmoid后为平局概率）
            winner_logits: [B, 2]，A/B胜负logits
        """
        if self.normalize_inputs:
            v1 = F.normalize(v1, p=2, dim=-1)
            v2 = F.normalize(v2, p=2, dim=-1)

        # Bilinear交互（保留但未直接使用）
        h1 = self.u_proj(v1)
        h2 = self.v_proj(v2)
        _score_bilinear = (h1 * h2).sum(dim=-1, keepdim=True) * self.bilinear_scale

        # Winner头特征（不变）
        features = build_features(v1, v2)
        features = self.feature_norm(features)

        # Tie头特征构建
        if self.use_enhanced_tie_features:
            # V2增强特征
            tie_features = build_tie_features_v2(
                v1, v2,
                direction_w=self.direction_w,
                topk_dims=self.topk_dims,
                delta_std=self.tie_delta_std,
            )
            tie_features = self.tie_feature_norm(tie_features)
        else:
            # 旧版特征（向后兼容）
            if self.use_tie_sim_features or self.use_tie_whitened_diff:
                extras = []
                if self.use_tie_sim_features:
                    cos = F.cosine_similarity(v1, v2, dim=-1, eps=1e-8).unsqueeze(-1)
                    delta = v1 - v2
                    l2 = torch.norm(delta, p=2, dim=-1, keepdim=True)
                    l2sq = l2 * l2
                    extras.extend([cos, l2, l2sq])
                if self.use_tie_whitened_diff and self.tie_delta_std is not None:
                    delta = v1 - v2
                    scaled = delta / self.tie_delta_std
                    l2w = torch.norm(scaled, p=2, dim=-1, keepdim=True)
                    l1w = scaled.abs().mean(dim=-1, keepdim=True)
                    linfw = scaled.abs().amax(dim=-1, keepdim=True)
                    frac_small = (scaled.abs() < self.tie_small_threshold).float().mean(dim=-1, keepdim=True)
                    extras.extend([l2w, l1w, linfw, frac_small])
                tie_features = torch.cat([features] + extras, dim=-1)
                tie_features = self.tie_feature_norm(tie_features)
            else:
                tie_features = features

        # 前向传播
        tie_logit = self.tie_mlp(tie_features)          # [B, 1]
        winner_logits = self.win_mlp(features)          # [B, 2]
        return tie_logit, winner_logits


def predict_two_head(
    tie_logit: torch.Tensor,
    winner_logits: torch.Tensor,
    tie_threshold: float = 0.6,
) -> torch.Tensor:
    """
    双头推理：
    - 若 sigmoid(tie_logit) ≥ tie_threshold → 预测平局(2)
    - 否则 winner = argmax(winner_logits) → 0(A) / 1(B)
    返回: [B] 的三分类标签
    """
    tie_prob = torch.sigmoid(tie_logit.squeeze())
    is_tie = tie_prob >= tie_threshold
    winner = torch.argmax(winner_logits, dim=-1)
    pred = torch.where(is_tie, torch.full_like(winner, 2), winner)
    return pred


class BinaryRankerWithUncertainty(nn.Module):
    """
    兼容旧版：分数+置信度的排序器。

    注意：新训练脚本已切换到 TwoHeadRanker；该类保留用于分析脚本等兼容场景。
    """

    def __init__(
        self,
        d: int,
        low_rank: int = 128,
        mlp_hidden: int = 256,
        confidence_hidden: int = 128,
        normalize_inputs: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.normalize_inputs = normalize_inputs

        self.u_proj = nn.Linear(d, low_rank, bias=False)
        self.v_proj = nn.Linear(d, low_rank, bias=False)
        self.bilinear_scale = 1.0 / math.sqrt(max(low_rank, 1))

        feature_dim = 3 * d
        self.feature_norm = nn.LayerNorm(feature_dim)

        self.score_mlp = nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, 1),
        )

        self.confidence_mlp = nn.Sequential(
            nn.Linear(feature_dim, confidence_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(confidence_hidden, 1),
            nn.Sigmoid(),
        )

        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_normal_(self.u_proj.weight, gain=0.01)
        nn.init.xavier_normal_(self.v_proj.weight, gain=0.01)
        for module in [self.score_mlp, self.confidence_mlp]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.normalize_inputs:
            v1 = F.normalize(v1, p=2, dim=-1)
            v2 = F.normalize(v2, p=2, dim=-1)

        h1 = self.u_proj(v1)
        h2 = self.v_proj(v2)
        score_bilinear = (h1 * h2).sum(dim=-1, keepdim=True) * self.bilinear_scale

        features = build_features(v1, v2)
        features = self.feature_norm(features)
        score_feat = self.score_mlp(features)
        score = self.alpha * score_bilinear + self.beta * score_feat + self.bias
        confidence = self.confidence_mlp(features)
        return score, confidence, score_bilinear


def predict_with_threshold(
    score: torch.Tensor,
    confidence: torch.Tensor,
    threshold: float = 0.6
) -> torch.Tensor:
    """旧版推理：置信度阈值控制平局。"""
    score = score.squeeze()
    confidence = confidence.squeeze()
    is_tie = (confidence < threshold)
    winner = (score <= 0).long()
    pred = torch.where(is_tie, torch.full_like(winner, 2), winner)
    return pred


# ========== 损失函数 ==========

class BinaryRankingLoss(nn.Module):
    """
    二分类排序损失 + 不确定性正则化。

    损失组成：
    ℒ = ℒ_ranking + λ₁·ℒ_tie_confidence + λ₂·ℒ_tie_score

    其中：
    - ℒ_ranking: 非平局样本的加权二分类损失
    - ℒ_tie_confidence: 平局样本的置信度正则（鼓励低confidence）
    - ℒ_tie_score: 平局样本的分数正则（鼓励|score|接近0）
    """

    def __init__(
        self,
        tie_confidence_weight: float = 1.0,
        tie_score_weight: float = 0.5,
        confidence_weighting: bool = True,
        min_confidence_weight: float = 0.1,
    ) -> None:
        """
        参数:
            tie_confidence_weight: 平局置信度正则权重（λ₁）
            tie_score_weight: 平局分数正则权重（λ₂）
            confidence_weighting: 是否用置信度加权非平局损失
            min_confidence_weight: 置信度权重下限（避免完全忽略低置信样本）
        """
        super().__init__()
        self.tie_confidence_weight = tie_confidence_weight
        self.tie_score_weight = tie_score_weight
        self.confidence_weighting = confidence_weighting
        self.min_confidence_weight = min_confidence_weight

    def forward(
        self,
        score: torch.Tensor,
        confidence: torch.Tensor,
        label: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        计算损失。

        参数:
            score: [B, 1] or [B]，偏好分数
            confidence: [B, 1] or [B]，置信度 ∈ [0,1]
            label: [B]，真实标签（0=A赢，1=B赢，2=平局）

        返回:
            loss: 标量总损失
            metrics: 损失组件字典（用于日志）
        """
        score = score.squeeze()
        confidence = confidence.squeeze()

        device = score.device
        metrics = {}

        # ========== 1. 非平局样本：Pairwise Ranking Loss ==========
        non_tie_mask = (label != 2)
        ranking_loss = torch.tensor(0.0, device=device)

        if non_tie_mask.any():
            # 将0/1标签转为±1符号
            # label=0 (A赢) → y=+1 (score应该>0)
            # label=1 (B赢) → y=-1 (score应该<0)
            y_sign = torch.where(label[non_tie_mask] == 0,
                                torch.ones(1, device=device),
                                -torch.ones(1, device=device))

            s = score[non_tie_mask].squeeze()

            # Pairwise Ranking Loss (Hinge Loss with margin)
            # 目标：y*s > margin
            margin = 1.0
            ranking_loss = torch.relu(margin - y_sign * s).mean()

            metrics['ranking_loss'] = ranking_loss.item()
            metrics['non_tie_confidence_mean'] = confidence[non_tie_mask].mean().item() if non_tie_mask.any() else 0.0
        else:
            metrics['ranking_loss'] = 0.0
            metrics['non_tie_confidence_mean'] = 0.0

        # ========== 2. 置信度Hinge Loss（硬边界约束） ==========
        conf_hinge_loss = torch.tensor(0.0, device=device)

        # 非平局样本：confidence应该 > 0.75（上边界）
        if non_tie_mask.any():
            conf_pos = confidence[non_tie_mask].squeeze()
            upper_threshold = 0.75
            # Hinge: 如果conf < 0.75，惩罚 (0.75 - conf)
            loss_pos = torch.relu(upper_threshold - conf_pos).mean()

            conf_hinge_loss = conf_hinge_loss + 5.0 * loss_pos  # 强权重

            metrics['non_tie_confidence_mean'] = conf_pos.mean().item()
        else:
            metrics['non_tie_confidence_mean'] = 0.0

        # 平局样本：confidence应该 < 0.35（下边界）
        if (label == 2).any():
            conf_neg = confidence[label == 2].squeeze()
            lower_threshold = 0.35
            # Hinge: 如果conf > 0.35，惩罚 (conf - 0.35)
            loss_neg = torch.relu(conf_neg - lower_threshold).mean()

            conf_hinge_loss = conf_hinge_loss + 5.0 * loss_neg  # 强权重

            metrics['tie_confidence_loss'] = loss_neg.item()
            metrics['tie_confidence_mean'] = conf_neg.mean().item()
        else:
            metrics['tie_confidence_loss'] = 0.0
            metrics['tie_confidence_mean'] = 0.0

        # 额外：Margin违反惩罚（确保conf_neg < conf_pos - 0.4）
        if non_tie_mask.any() and (label == 2).any():
            margin = 0.4
            conf_pos_mean = confidence[non_tie_mask].mean()
            conf_neg_mean = confidence[label == 2].mean()
            margin_violation = torch.relu(conf_neg_mean - conf_pos_mean + margin)
            conf_hinge_loss = conf_hinge_loss + 10.0 * margin_violation  # 极强权重

            metrics['margin_violation'] = margin_violation.item()
        else:
            metrics['margin_violation'] = 0.0

        # ========== 3. 平局样本：分数正则化 ==========
        tie_score_loss = torch.tensor(0.0, device=device)

        if (label == 2).any():
            s_tie = score[label == 2]

            # 鼓励分数接近0：平局意味着A和B难分伯仲
            tie_score_loss = s_tie.pow(2).mean()

            metrics['tie_score_loss'] = tie_score_loss.item()
            metrics['tie_score_abs_mean'] = s_tie.abs().mean().item()
        else:
            metrics['tie_score_loss'] = 0.0
            metrics['tie_score_abs_mean'] = 0.0

        # ========== 4. 总损失 ==========
        total_loss = (
            ranking_loss
            + self.tie_confidence_weight * conf_hinge_loss  # 使用Hinge Loss
            + self.tie_score_weight * tie_score_loss
        )

        metrics['total_loss'] = total_loss.item()

        return total_loss, metrics


class TwoHeadLoss(nn.Module):
    """
    双头损失：
    - tie头：二分类（tie vs non-tie）BCEWithLogitsLoss
    - winner头：仅在非平局样本上进行A/B二分类CrossEntropyLoss

    总损失：L = λ_tie * L_tie + λ_win * L_win

    可选：winner类不均衡时的类别权重（weights长度2，顺序为[A,B]）。
    """

    def __init__(
        self,
        tie_weight: float = 1.0,
        win_weight: float = 1.0,
        class_weights: torch.Tensor | None = None,
        tie_pos_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.tie_weight = float(tie_weight)
        self.win_weight = float(win_weight)
        # 简化处理：直接保存为属性（已在调用处放置到正确device）。
        self.class_weights = class_weights
        # 平局头BCE正类权重（平局=1）
        self.tie_pos_weight = tie_pos_weight

    def forward(
        self,
        tie_logit: torch.Tensor,
        winner_logits: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """计算双头损失。

        参数:
            tie_logit: [B,1] 平局logit
            winner_logits: [B,2] A/B胜负logits
            label: [B] 0=A赢, 1=B赢, 2=平局
        返回:
            (loss, metrics)
        """
        device = winner_logits.device
        metrics: dict[str, float] = {}

        # 1) tie头（tie=1, non-tie=0）
        tie_target = (label == 2).float().unsqueeze(-1)  # [B,1]
        if self.tie_pos_weight is not None:
            bce = nn.BCEWithLogitsLoss(pos_weight=self.tie_pos_weight)
            tie_loss = bce(tie_logit, tie_target)
        else:
            tie_loss = F.binary_cross_entropy_with_logits(tie_logit, tie_target)
        metrics['tie_loss'] = tie_loss.item()

        # 2) winner头（仅非平局样本）
        non_tie = (label != 2)
        if non_tie.any():
            y_win = label[non_tie].long()  # 0 or 1
            logits_win = winner_logits[non_tie]
            win_loss = F.cross_entropy(logits_win, y_win, weight=self.class_weights)
            metrics['win_loss'] = win_loss.item()
        else:
            win_loss = torch.tensor(0.0, device=device)
            metrics['win_loss'] = 0.0

        total = self.tie_weight * tie_loss + self.win_weight * win_loss
        metrics['total_loss'] = total.item()
        return total, metrics


class FocalBinaryRankingLoss(BinaryRankingLoss):
    """
    Focal Loss变种：对困难样本（预测错误）施加更大惩罚。

    适用场景：
    - 数据存在噪声标注
    - 简单样本过多导致模型过拟合
    """

    def __init__(
        self,
        gamma: float = 2.0,
        tie_confidence_weight: float = 1.0,
        tie_score_weight: float = 0.5,
        confidence_weighting: bool = True,
        min_confidence_weight: float = 0.1,
    ) -> None:
        """
        参数:
            gamma: Focal调制系数（越大越关注困难样本）
            其他参数同父类
        """
        super().__init__(
            tie_confidence_weight=tie_confidence_weight,
            tie_score_weight=tie_score_weight,
            confidence_weighting=confidence_weighting,
            min_confidence_weight=min_confidence_weight,
        )
        self.gamma = gamma

    def forward(
        self,
        score: torch.Tensor,
        confidence: torch.Tensor,
        label: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        前向传播（Focal Loss版本）。
        """
        score = score.squeeze()
        confidence = confidence.squeeze()

        device = score.device
        metrics = {}

        # ========== 1. 非平局样本：Focal二分类损失 + 置信度鼓励 ==========
        non_tie_mask = (label != 2)
        ranking_loss = torch.tensor(0.0, device=device)

        if non_tie_mask.any():
            y_binary = (label[non_tie_mask] == 0).float()
            s = score[non_tie_mask]
            c = confidence[non_tie_mask]

            # 计算BCE
            bce = F.binary_cross_entropy_with_logits(s, y_binary, reduction='none')

            # Focal调制：(1 - p_t)^gamma
            # p_t是模型对正确类别的预测概率
            prob = torch.sigmoid(s)
            p_t = torch.where(y_binary == 1, prob, 1 - prob)
            focal_weight = (1 - p_t).pow(self.gamma)

            # 结合置信度权重
            if self.confidence_weighting:
                conf_weight = self.min_confidence_weight + (1.0 - self.min_confidence_weight) * c
                total_weight = focal_weight * conf_weight
            else:
                total_weight = focal_weight

            ranking_loss = (total_weight * bce).mean()

            # 🔥 关键修复：强烈鼓励非平局样本的高置信度
            confidence_target = torch.ones_like(c)
            confidence_bce = F.binary_cross_entropy(c.clamp(min=1e-7, max=1-1e-7), confidence_target)
            ranking_loss = ranking_loss + 1.0 * confidence_bce

            metrics['ranking_loss'] = ranking_loss.item()
            metrics['non_tie_confidence_mean'] = c.mean().item()
            metrics['focal_weight_mean'] = focal_weight.mean().item()
        else:
            metrics['ranking_loss'] = 0.0
            metrics['non_tie_confidence_mean'] = 0.0
            metrics['focal_weight_mean'] = 0.0

        # ========== 2-3. 平局损失（同父类） ==========
        tie_mask = (label == 2)
        tie_conf_loss = torch.tensor(0.0, device=device)
        tie_score_loss = torch.tensor(0.0, device=device)

        if tie_mask.any():
            c_tie = confidence[tie_mask]
            s_tie = score[tie_mask]

            tie_conf_loss = c_tie.mean()
            tie_score_loss = s_tie.pow(2).mean()

            metrics['tie_confidence_loss'] = tie_conf_loss.item()
            metrics['tie_confidence_mean'] = c_tie.mean().item()
            metrics['tie_score_loss'] = tie_score_loss.item()
            metrics['tie_score_abs_mean'] = s_tie.abs().mean().item()
        else:
            metrics['tie_confidence_loss'] = 0.0
            metrics['tie_confidence_mean'] = 0.0
            metrics['tie_score_loss'] = 0.0
            metrics['tie_score_abs_mean'] = 0.0

        # ========== 4. 总损失 ==========
        total_loss = (
            ranking_loss
            + self.tie_confidence_weight * tie_conf_loss
            + self.tie_score_weight * tie_score_loss
        )

        metrics['total_loss'] = total_loss.item()

        return total_loss, metrics


# ========== 训练辅助函数 ==========

def compute_direction_prior(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    normalize: bool = True,
) -> torch.Tensor | None:
    """基于训练集估计方向先验w = mean(Δ_A) − mean(Δ_B)。

    参数:
        rows: 训练样本（embedding_a, embedding_b, label）
        normalize: 是否在计算前对向量做L2归一化（与模型一致）
    返回:
        单位向量w: [d]；若A/B不足则返回None
    """
    deltas_a: list[torch.Tensor] = []
    deltas_b: list[torch.Tensor] = []
    for a, b, y in rows:
        if normalize:
            a = torch.nn.functional.normalize(a, p=2, dim=0)
            b = torch.nn.functional.normalize(b, p=2, dim=0)
        d = a - b
        if y == 0:
            deltas_a.append(d)
        elif y == 1:
            deltas_b.append(d)
    if not deltas_a or not deltas_b:
        return None
    da = torch.stack(deltas_a, dim=0).mean(dim=0)
    db = torch.stack(deltas_b, dim=0).mean(dim=0)
    w = da - db
    n = torch.norm(w, p=2)
    if n.item() == 0:
        return None
    return w / n


def compute_delta_std(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    normalize: bool = True,
) -> torch.Tensor:
    """估计差分向量Δ=v1-v2逐维标准差，用于Tie头白化差分特征。

    参数:
        rows: 训练样本（embedding_a, embedding_b, label）
        normalize: 是否先做L2归一化（与模型口径一致）
    返回:
        std: [d]，按维度的标准差，做最小值截断避免除零
    """
    deltas: list[torch.Tensor] = []
    for a, b, _ in rows:
        if normalize:
            a = torch.nn.functional.normalize(a, p=2, dim=0)
            b = torch.nn.functional.normalize(b, p=2, dim=0)
        deltas.append((a - b).unsqueeze(0))
    if not deltas:
        raise RuntimeError("无样本用于估计Δ标准差")
    D = torch.cat(deltas, dim=0)
    std = D.std(dim=0, unbiased=False).clamp_min(1e-6)
    return std


def _l2_normalize_rows(rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """对数据行的两个嵌入向量做L2归一化。

    说明：与模型的 `normalize_inputs=True` 一致，便于与诊断脚本口径统一。
    """
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        a_n = torch.nn.functional.normalize(a, p=2, dim=0)
        b_n = torch.nn.functional.normalize(b, p=2, dim=0)
        out.append((a_n, b_n, y))
    return out


def compute_topk_dimensions(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    k: int,
    normalize: bool = True,
) -> list[int]:
    """基于单因素ANOVA的维度打分，返回Top-K维度索引。

    方法与 diagnose_embeddings.analyze_per_dimension_variance 对齐：
    - 以差分向量 Δ = v_a - v_b 为分析对象
    - 按标签分组（A赢、B赢、平局），计算每一维的F统计量
    - 排序取Top-K维度

    参数:
        rows: (embedding_a, embedding_b, label) 列表
        k: 选择的Top-K维度
        normalize: 是否在计算前对向量做L2归一化（与模型一致）
    返回:
        维度索引列表（升序无要求）
    """
    if not rows:
        return []

    data = list(rows)
    if normalize:
        data = _l2_normalize_rows(data)

    # 收集差分向量，按标签分组
    deltas_by_label = {0: [], 1: [], 2: []}
    for a, b, y in data:
        deltas_by_label[y].append((a - b).unsqueeze(0))

    # 任一类别缺失也可以做ANOVA（降为两组），但至少两组、且每组≥2
    groups: list[torch.Tensor] = []
    for lbl in [0, 1, 2]:
        if len(deltas_by_label[lbl]) >= 2:
            groups.append(torch.cat(deltas_by_label[lbl], dim=0))  # [n_i, d]

    if len(groups) < 2:
        # 判别信息不足，回退为"全维"
        d = rows[0][0].numel()
        return list(range(min(k, d)))

    # 计算每一维的F统计量（离线实现）
    # F = MS_between / MS_within
    # MS_between = SS_between / (g - 1),  MS_within = SS_within / (N_total - g)
    # SS_between = Σ n_i (mean_i - grand_mean)^2
    # SS_within  = Σ Σ (x - mean_i)^2
    with torch.no_grad():
        # 对齐到同设备/类型以获得更快计算
        device = groups[0].device
        dtype = groups[0].dtype
        means = [g.mean(dim=0) for g in groups]             # [d] x g
        ns = [g.shape[0] for g in groups]
        grand_mean = (sum(m * n for m, n in zip(means, ns)) / float(sum(ns)))

        ss_between = torch.zeros_like(grand_mean)
        for m, n in zip(means, ns):
            ss_between = ss_between + float(n) * (m - grand_mean) ** 2  # [d]
        ss_within_terms = []
        for g, m in zip(groups, means):
            diff = g - m  # [n_i, d]
            ss_within_terms.append((diff * diff).sum(dim=0))
        ss_within = torch.stack(ss_within_terms, dim=0).sum(dim=0)  # [d]

        g = float(len(groups))
        n_total = float(sum(ns))
        ms_between = ss_between / max(g - 1.0, 1.0)
        ms_within = ss_within / max(n_total - g, 1.0)
        # 避免除零
        f_vals = (ms_between / (ms_within + 1e-12)).cpu().numpy()

    # 选择Top-K
    d = f_vals.shape[0]
    k_eff = max(1, min(k, d))
    idx = f_vals.argsort()[::-1][:k_eff].tolist()
    return idx


def slice_rows_by_dims(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    dims: Sequence[int],
) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """将每行(a, b)嵌入裁剪到指定维度集合。

    注意：保持标签不变，返回新列表，保证原数据不被修改。
    """
    if not dims:
        return list(rows)
    dims_t = torch.tensor(dims, dtype=torch.long)
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        out.append((a.index_select(0, dims_t), b.index_select(0, dims_t), y))
    return out


def set_seed(seed: int) -> None:
    """设定随机种子，确保训练过程可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EmbeddingDataset(Dataset):
    """封装嵌入CSV的数据集，输出 (embedding_a, embedding_b, label)。"""

    def __init__(self, rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.rows[idx]


@dataclass
class BatchStat:
    """用于聚合批次统计信息。"""

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    # 损失组件统计
    total_ranking_loss: float = 0.0
    total_tie_conf_loss: float = 0.0
    total_tie_score_loss: float = 0.0
    # 双头损失统计
    total_tie_loss: float = 0.0
    total_win_loss: float = 0.0
    # 置信度统计
    total_non_tie_conf: float = 0.0
    total_tie_conf: float = 0.0
    non_tie_count: int = 0
    tie_count: int = 0

    def update(
        self,
        loss: float,
        correct: int,
        batch_size: int,
        metrics: dict[str, float]
    ) -> None:
        """更新统计量。"""
        self.total_loss += loss * batch_size
        self.total_correct += correct
        self.total_samples += batch_size

        # 损失组件
        self.total_ranking_loss += metrics.get('ranking_loss', 0.0) * batch_size
        self.total_tie_conf_loss += metrics.get('tie_confidence_loss', 0.0) * batch_size
        self.total_tie_score_loss += metrics.get('tie_score_loss', 0.0) * batch_size
        self.total_tie_loss += metrics.get('tie_loss', 0.0) * batch_size
        self.total_win_loss += metrics.get('win_loss', 0.0) * batch_size

        # 置信度统计
        if 'non_tie_confidence_mean' in metrics:
            self.total_non_tie_conf += metrics['non_tie_confidence_mean'] * batch_size
            self.non_tie_count += batch_size
        if 'tie_confidence_mean' in metrics:
            self.total_tie_conf += metrics['tie_confidence_mean'] * batch_size
            self.tie_count += batch_size

    def summarize(self) -> dict[str, float]:
        """返回聚合后的指标。"""
        n = max(self.total_samples, 1)
        return {
            'loss': self.total_loss / n,
            'acc': self.total_correct / n,
            'ranking_loss': self.total_ranking_loss / n,
            'tie_conf_loss': self.total_tie_conf_loss / n,
            'tie_score_loss': self.total_tie_score_loss / n,
            'tie_loss': self.total_tie_loss / n,
            'win_loss': self.total_win_loss / n,
            'non_tie_conf': self.total_non_tie_conf / max(self.non_tie_count, 1),
            'tie_conf': self.total_tie_conf / max(self.tie_count, 1),
        }


def read_embedding_csv(path: Path, limit: int | None = None) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """
    从三向量CSV读取数据，返回 (v1, v2, label) 列表。

    预期CSV列：
    - embedding_prompt: prompt向量
    - embedding_a: response_a向量
    - embedding_b: response_b向量

    输入编码策略（正交去投影）：
    - 记 p_hat = e_p / ||e_p||₂（如 ||e_p||≈0 则跳过）
    - v_a = e_a - (e_a·p_hat) p_hat
    - v_b = e_b - (e_b·p_hat) p_hat

    直觉：去除回答在"prompt方向"的分量，弱化公共语境的主导效应，
    保留与prompt正交的差异成分，提升A/B区分度；其余训练流程保持不变。
    """
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'embedding_prompt' not in reader.fieldnames:
            raise ValueError("输入CSV缺少必需列 embedding_prompt/embedding_a/embedding_b（已放弃旧版格式）")
        for i, row in enumerate(reader):
            e_p = torch.tensor(
                list(map(float, row["embedding_prompt"].split())),
                dtype=torch.float32
            )
            e_a = torch.tensor(
                list(map(float, row["embedding_a"].split())),
                dtype=torch.float32
            )
            e_b = torch.tensor(
                list(map(float, row["embedding_b"].split())),
                dtype=torch.float32
            )

            # 正交去投影
            n = torch.norm(e_p, p=2)
            if n.item() > 1e-12:
                p_hat = e_p / n
                v1 = e_a - (torch.dot(e_a, p_hat) * p_hat)
                v2 = e_b - (torch.dot(e_b, p_hat) * p_hat)
            else:
                # 极端情况：prompt接近零向量，退化为原始答案向量
                v1, v2 = e_a, e_b

            label = determine_label(row)
            rows.append((v1, v2, label))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def determine_label(row: dict) -> int:
    """
    根据CSV行中的胜负标记确定三分类标签。

    返回:
        0: A赢
        1: B赢
        2: 平局
    """
    a_flag = int(row["winner_model_a"])
    b_flag = int(row["winner_model_b"])
    tie_flag = int(row["winner_tie"])
    votes = a_flag + b_flag + tie_flag
    if votes != 1:
        raise ValueError(f"无效标签: {row['id']} -> ({a_flag}, {b_flag}, {tie_flag})")
    if a_flag:
        return 0
    if b_flag:
        return 1
    return 2


def split_dataset(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    test_ratio: float,
    seed: int
) -> Tuple[EmbeddingDataset, EmbeddingDataset]:
    """按类别分层划分训练集和验证集。"""
    rng = random.Random(seed)
    buckets: dict[int, list[Tuple[torch.Tensor, torch.Tensor, int]]] = {0: [], 1: [], 2: []}

    for row in rows:
        buckets[row[2]].append(row)

    train_rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    valid_rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []

    for label, items in buckets.items():
        if not items:
            continue
        rng.shuffle(items)
        pivot = int(math.floor(len(items) * (1.0 - test_ratio)))
        if 0 < pivot < len(items):
            train_rows.extend(items[:pivot])
            valid_rows.extend(items[pivot:])
        elif pivot <= 0:
            valid_rows.extend(items)
        else:
            train_rows.extend(items)

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)

    return EmbeddingDataset(train_rows), EmbeddingDataset(valid_rows)


def collate_batch(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将样本打包成批次张量。"""
    a_list, b_list, label_list = zip(*batch)
    v1 = torch.stack(a_list)
    v2 = torch.stack(b_list)
    labels = torch.tensor(label_list, dtype=torch.long)
    return v1, v2, labels


def train_one_epoch(
    model: TwoHeadRanker,
    criterion: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    log_interval: int = 20,
    grad_clip: float | None = None,
    random_swap_p: float = 0.0,
    direction_w: torch.Tensor | None = None,
    lambda_dir: float = 0.0,
) -> BatchStat:
    """训练单个epoch。"""
    model.train()
    stat = BatchStat()

    for step, (v1, v2, labels) in enumerate(loader, start=1):
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        # 随机A/B对调增强
        if random_swap_p > 0:
            swap_mask = (torch.rand_like(labels.float()) < random_swap_p)
            if swap_mask.any():
                v1_tmp = v1.clone()
                v1[swap_mask] = v2[swap_mask]
                v2[swap_mask] = v1_tmp[swap_mask]

                # 非平局标签互换
                flip_mask = swap_mask & (labels != 2)
                labels[flip_mask] = 1 - labels[flip_mask]

        optimizer.zero_grad()

        # 前向传播
        tie_logit, win_logits = model(v1, v2)

        # 计算损失
        loss, metrics = criterion(tie_logit, win_logits, labels)

        # 方向先验正则：鼓励 y_sign·(Δ·w) 足够大（线性一致性）
        if direction_w is not None and lambda_dir > 0:
            v1_eff = torch.nn.functional.normalize(v1, p=2, dim=-1) if model.normalize_inputs else v1
            v2_eff = torch.nn.functional.normalize(v2, p=2, dim=-1) if model.normalize_inputs else v2
            delta = (v1_eff - v2_eff)
            # y_sign: A赢=+1, B赢=-1，仅对非平局样本
            non_tie = (labels != 2)
            if non_tie.any():
                y_sign = torch.where(labels[non_tie] == 0,
                                     torch.ones(1, device=device),
                                     -torch.ones(1, device=device))
                s_dir = (delta[non_tie] @ direction_w.to(device)).squeeze()
                margin = 0.5
                dir_loss = torch.relu(margin - y_sign * s_dir).mean()
                loss = loss + lambda_dir * dir_loss
                metrics['dir_loss'] = float(dir_loss.item())

        # 反向传播
        loss.backward()

        if grad_clip and grad_clip > 0:
            clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        # 计算准确率
        with torch.no_grad():
            pred = predict_two_head(tie_logit, win_logits, tie_threshold)
            correct = (pred == labels).sum().item()
            stat.update(loss.item(), correct, labels.size(0), metrics)

        # 日志输出
        if step % log_interval == 0 or step == 1:
            pred_sample = pred[:3].cpu().tolist()
            label_sample = labels[:3].cpu().tolist()
            tie_prob_sample = torch.sigmoid(tie_logit[:3].squeeze()).cpu().tolist()
            win_logits_sample = win_logits[:3].cpu().tolist()

            print(f"[Epoch {epoch:02d} Step {step:04d}] "
                  f"loss={loss.item():.4f} acc={correct / labels.size(0):.3f}")
            print(f"  样例: pred={pred_sample}, true={label_sample}")
            print(f"  tie_prob={[f'{c:.3f}' for c in (tie_prob_sample if isinstance(tie_prob_sample, list) else [tie_prob_sample])]} ")

    return stat


@torch.no_grad()
def evaluate(
    model: TwoHeadRanker,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    symmetrize: bool = False,
) -> Tuple[BatchStat, float, float]:
    """在验证集上评估。"""
    model.eval()
    stat = BatchStat()

    # 混淆矩阵：3×3（0=A赢，1=B赢，2=平局）
    confusion = torch.zeros(3, 3, dtype=torch.long, device=device)
    n_true_tie = 0
    n_pred_tie = 0

    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        # 前向传播（可选A/B对调集成）
        tie_logit, win_logits = model(v1, v2)
        if symmetrize:
            tie_logit_ba, win_logits_ba = model(v2, v1)
            # 平局头对称性：直接对logit取均值
            tie_logit = (tie_logit + tie_logit_ba) / 2.0
            # 胜负头对称性：BA方向需要交换[A,B]列再平均
            win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
            win_logits = (win_logits + win_logits_ba_swapped) / 2.0

        # 计算损失
        loss, metrics = criterion(tie_logit, win_logits, labels)

        # 预测
        pred = predict_two_head(tie_logit, win_logits, tie_threshold)

        # 统计
        stat.update(loss.item(), (pred == labels).sum().item(), labels.size(0), metrics)

        # 混淆矩阵
        for t, p in zip(labels, pred):
            confusion[t.long(), p.long()] += 1
        n_true_tie += int((labels == 2).sum().item())
        n_pred_tie += int((pred == 2).sum().item())

    # 输出评估结果
    summary = stat.summarize()

    # 计算胜负分类准确率（仅在非平局样本上）
    total_winlose = confusion[0, :].sum() + confusion[1, :].sum()
    correct_winlose = confusion[0, 0] + confusion[1, 1]
    winlose_acc = (correct_winlose.float() / total_winlose.clamp_min(1).float()).item()

    # 计算平局二分类准确率（在所有样本上计算是否为平局）
    # 正确预测为平局 + 正确预测为非平局
    total_samples = confusion.sum()
    tie_correct_as_tie = confusion[2, 2]  # 真平局预测为平局
    non_tie_correct_as_non_tie = confusion[0, 0] + confusion[0, 1] + confusion[1, 0] + confusion[1, 1]  # 真非平局预测为非平局
    tie_acc_binary = ((tie_correct_as_tie + non_tie_correct_as_non_tie).float() / total_samples.clamp_min(1).float()).item()

    print(f"\n[Eval  {epoch:02d}] loss={summary['loss']:.4f} acc={summary['acc']:.3f}")
    print(f"  胜负分类准确率(不含平局)={winlose_acc:.3f}  平局二分类准确率(所有样本)={tie_acc_binary:.3f}")
    # 打印关键损失组件（如有）
    if 'tie_loss' in summary or 'win_loss' in summary:
        t = summary.get('tie_loss', float('nan'))
        w = summary.get('win_loss', float('nan'))
        print(f"  组件损失: tie={t:.4f}, win={w:.4f}")

    # 混淆矩阵
    print("  混淆矩阵(行=真实,列=预测):")
    confusion_cpu = confusion.cpu()
    print(confusion_cpu.numpy())

    # 计算各类别的详细指标（二分类方式）
    # 收集所有预测和标签
    all_labels_list = []
    all_predictions_list = []

    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        tie_logit, win_logits = model(v1, v2)
        if symmetrize:
            tie_logit_ba, win_logits_ba = model(v2, v1)
            tie_logit = (tie_logit + tie_logit_ba) / 2.0
            win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
            win_logits = (win_logits + win_logits_ba_swapped) / 2.0

        pred = predict_two_head(tie_logit, win_logits, tie_threshold)
        all_labels_list.extend(labels.cpu().numpy())
        all_predictions_list.extend(pred.cpu().numpy())

    all_labels = np.array(all_labels_list)
    all_predictions = np.array(all_predictions_list)

    # 计算每个类别的二分类性能指标
    class_names = ["A赢", "B赢", "平局"]
    per_class_accuracies = []
    per_class_precisions = []
    per_class_recalls = []
    per_class_f1s = []

    for class_idx in range(3):
        # 二分类标签：当前类别 vs 其他类别
        class_labels = (all_labels == class_idx).astype(int)
        class_predictions = (all_predictions == class_idx).astype(int)

        # 计算准确率 (TP + TN) / total
        correct_predictions = np.sum(class_labels == class_predictions)
        total_samples = len(all_labels)
        accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0

        # 计算精确率 TP / (TP + FP)
        tp = np.sum((class_predictions == 1) & (class_labels == 1))
        fp = np.sum((class_predictions == 1) & (class_labels == 0))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # 计算召回率 TP / (TP + FN)
        fn = np.sum((class_predictions == 0) & (class_labels == 1))
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # 计算F1分数
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class_accuracies.append(accuracy)
        per_class_precisions.append(precision)
        per_class_recalls.append(recall)
        per_class_f1s.append(f1)

        print(f"  {class_names[class_idx]}: 准确率={accuracy:.4f}, 精确率={precision:.4f}, 召回率={recall:.4f}, F1={f1:.4f}, 支持样本数={np.sum(all_labels == class_idx)}")

    # 各类别召回率（保持原有的混淆矩阵召回率作为参考）
    recalls = confusion_cpu.diag().float() / confusion_cpu.sum(dim=1).clamp_min(1).float()
    print(f"  类别召回(混淆矩阵): A赢={recalls[0]:.3f}, B赢={recalls[1]:.3f}, 平局={recalls[2]:.3f}")
    total_n = int(confusion.sum().item())
    print(f"  平局占比: true={n_true_tie/max(total_n,1):.3f}, pred={n_pred_tie/max(total_n,1):.3f}")

    # 计算宏平均指标
    macro_accuracy = np.mean(per_class_accuracies)
    macro_precision = np.mean(per_class_precisions)
    macro_recall = np.mean(per_class_recalls)
    macro_f1 = np.mean(per_class_f1s)
    print(f"  宏平均: 准确率={macro_accuracy:.4f}, 精确率={macro_precision:.4f}, 召回率={macro_recall:.4f}, F1={macro_f1:.4f}")

    return stat, winlose_acc, tie_acc_binary


def _auc_rank_based(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """无依赖计算ROC-AUC（仅非平局样本）。"""
    s = scores.detach().cpu().numpy().astype(float)
    y = labels.detach().cpu().numpy().astype(int)
    mask = (y != 2)
    s = s[mask]
    y = (y[mask] == 0).astype(int)  # A赢为正类
    if s.size == 0 or y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    import numpy as np  # 局部导入以保持文件顶部整洁
    ranks = s.argsort().argsort().astype(float) + 1.0
    n_pos = y.sum()
    n_neg = (1 - y).sum()
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _auc_binary_rank(scores: torch.Tensor, y_binary: torch.Tensor) -> float:
    """基于秩的二分类ROC-AUC计算（y_binary∈{0,1}）。"""
    s = scores.detach().cpu().numpy().astype(float)
    y = y_binary.detach().cpu().numpy().astype(int)
    if s.size == 0:
        return float('nan')
    import numpy as np  # 局部导入
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    ranks = s.argsort().argsort().astype(float) + 1.0
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def run_training(args: argparse.Namespace) -> None:
    """主训练入口。"""
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(args.seed)

    # 读取数据
    csv_path = Path(args.input).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_path}")

    limit = args.toy_samples if args.toy_samples else None
    rows = read_embedding_csv(csv_path, limit=limit)
    if not rows:
        raise RuntimeError("输入数据为空，无法训练。")

    # 统计标签分布
    label_counts = [0, 0, 0]
    for _, _, label in rows:
        label_counts[label] += 1

    dim = rows[0][0].numel()
    print(f"加载样本 {len(rows)} 条，嵌入维度 {dim}。使用设备: {device}")
    print(f"标签计数: A赢={label_counts[0]}, B赢={label_counts[1]}, 平局={label_counts[2]}")

    # 划分数据集
    train_set, valid_set = split_dataset(rows, args.test_ratio, seed=args.seed)

    # Top-K特征选择（在训练集上拟合，避免信息泄露）
    topk_dims: list[int] | None = None
    if args.use_topk_features and args.top_k > 0:
        topk_dims = compute_topk_dimensions(train_set.rows, k=args.top_k, normalize=args.normalize)
        if topk_dims:
            print(f"\nTop-K特征识别: 选出 {len(topk_dims)} 个判别力最强的维度")
            # 注意：启用增强特征时，不裁剪数据维度，而是将topk_dims传给模型
            # 模型会在这些维度上提取聚合统计特征（均值/方差/能量等）
            if not getattr(args, 'use_enhanced_tie_features', True):
                # 旧版行为：裁剪数据到Top-K维度
                old_dim = dim
                train_set.rows = slice_rows_by_dims(train_set.rows, topk_dims)
                valid_set.rows = slice_rows_by_dims(valid_set.rows, topk_dims)
                dim = len(topk_dims)
                print(f"  → 裁剪数据维度: {old_dim} → {dim}")
                topk_dims = None  # 裁剪后topk_dims失去意义
            else:
                print(f"  → 保留完整维度 {dim}，Top-K维度索引传给模型用于特征聚合")
        else:
            print("\nTop-K特征选择失败或数据不足，回退为全维训练。")

    # 基于训练集估计方向先验w（在可能的Top-K裁剪之后）
    direction_w: torch.Tensor | None = None
    if args.use_direction_prior:
        direction_w = compute_direction_prior(train_set.rows, normalize=args.normalize)
        if direction_w is not None:
            print("\n方向先验 w 已估计：")
            print(f"  ‖w‖2 = {torch.norm(direction_w).item():.4f}")
        else:
            print("\n方向先验 w 估计失败（A/B类别样本不足或零向量）")
    # 训练集Loader（可选过采样平局样本）
    sampler = None
    if getattr(args, 'oversample_tie', False):
        from torch.utils.data import WeightedRandomSampler
        labels_arr = torch.tensor([y for _, _, y in train_set.rows], dtype=torch.long)
        tie_count = int((labels_arr == 2).sum().item())
        non_tie_count = len(train_set.rows) - tie_count
        if tie_count > 0 and non_tie_count > 0:
            target = args.oversample_tie_ratio
            w_non = 1.0
            w_tie = (target * non_tie_count) / max((1.0 - target) * tie_count, 1e-8)
            weights = torch.tensor([w_tie if y == 2 else w_non for y in labels_arr], dtype=torch.float)
            sampler = WeightedRandomSampler(weights, num_samples=len(train_set.rows), replacement=True)
            print(f"启用Tie过采样: target_ratio={target:.2f}, w_tie={w_tie:.3f}, w_non={w_non:.3f}")
        else:
            print("Tie过采样开启但类别计数不足，回退为普通采样。")
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=0,
        collate_fn=collate_batch,
    )
    valid_loader = DataLoader(
        valid_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch
    )

    # 创建模型（双头V2增强版）
    # 估计Δ标准差（用于白化特征）
    delta_std = compute_delta_std(train_set.rows, normalize=args.normalize)

    # V2增强特征开关（默认启用）
    use_enhanced = getattr(args, 'use_enhanced_tie_features', True)

    model = TwoHeadRanker(
        d=dim,
        low_rank=args.low_rank,
        mlp_hidden=args.mlp_hidden,
        normalize_inputs=args.normalize,
        dropout=args.dropout,
        # V2增强特征参数
        use_enhanced_tie_features=use_enhanced,
        direction_w=direction_w if use_enhanced else None,
        topk_dims=topk_dims if use_enhanced else None,
        tie_delta_std=delta_std,
        # 旧版兼容参数（use_enhanced=False时生效）
        use_tie_sim_features=args.use_tie_sim_features,
        use_tie_whitened_diff=args.use_tie_whitened_diff,
        tie_small_threshold=args.tie_small_threshold,
    ).to(device)

    if use_enhanced:
        print("\n✅ 使用增强型平局判定特征（V2）")
        feat_count = 3 + 6 + 8  # 基础特征
        if direction_w is not None:
            print(f"  - 方向一致性特征: +3维")
            feat_count += 3
        if topk_dims is not None:
            print(f"  - Top-K聚合特征: +6维 (基于 {len(topk_dims)} 个判别维度)")
            feat_count += 6
        if delta_std is not None:
            print(f"  - 白化增强特征: +12维")
            feat_count += 12
        print(f"  总计: ~{feat_count} 维增强特征 (vs 旧版3-7维)")
        print(f"  Tie头容量: mlp_hidden={args.mlp_hidden} (vs 旧版{args.mlp_hidden//2})")
    else:
        print("\n⚠️  使用旧版平局判定特征（兼容模式）")

    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # winner类权重（可选）：在训练集上按A/B非平局计数构建
    class_weights = None
    if args.class_weighted:
        a_count = sum(1 for _, _, y in train_set.rows if y == 0)
        b_count = sum(1 for _, _, y in train_set.rows if y == 1)
        if a_count > 0 and b_count > 0:
            total = a_count + b_count
            # 反频率权重
            w_a = total / (2.0 * a_count)
            w_b = total / (2.0 * b_count)
            class_weights = torch.tensor([w_a, w_b], dtype=torch.float32, device=device)
            print(f"使用类别权重: A={w_a:.3f}, B={w_b:.3f}")
        else:
            print("类别权重启用但A/B非平局样本不足，忽略。")

    # 平局pos_weight：缺省按 non_tie/tie 自动计算
    tie_pos_weight = None
    if getattr(args, 'tie_pos_weight', None) is not None and args.tie_pos_weight > 0:
        tie_pos_weight = torch.tensor([args.tie_pos_weight], dtype=torch.float32, device=device)
        print(f"使用指定tie_pos_weight: {args.tie_pos_weight:.3f}")
    else:
        tie_count_tr = sum(1 for _, _, y in train_set.rows if y == 2)
        non_tie_count_tr = len(train_set.rows) - tie_count_tr
        if tie_count_tr > 0 and non_tie_count_tr > 0:
            pos_w = non_tie_count_tr / float(tie_count_tr)
            tie_pos_weight = torch.tensor([pos_w], dtype=torch.float32, device=device)
            print(f"自动计算tie_pos_weight: {pos_w:.3f} (non_tie/tie)")

    # 创建损失函数（双头）
    criterion = TwoHeadLoss(
        tie_weight=args.tie_weight,
        win_weight=args.win_weight,
        class_weights=class_weights,
        tie_pos_weight=tie_pos_weight,
    )

    # 动态权重管理
    adaptive_tie_weight = getattr(args, 'adaptive_tie_weight', False)
    initial_tie_weight = args.tie_weight
    current_tie_weight = initial_tie_weight

    # 预热策略参数
    tie_warmup_epochs = getattr(args, 'tie_warmup_epochs', 0)
    if tie_warmup_epochs > 0:
        print(f"\n🔥 启用Tie头预热策略: 前 {tie_warmup_epochs} 个epoch仅训练tie头（winner_weight=0）")

    # 创建优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # 学习率调度器
    scheduler = None
    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=args.scheduler_patience,
            verbose=True
        )

    # 训练循环
    best_acc = 0.0
    best_winlose_acc = 0.0
    best_tie_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # 预热策略：前N个epoch只训练tie头
        if epoch <= tie_warmup_epochs:
            criterion.tie_weight = current_tie_weight
            criterion.win_weight = 0.0
            print(f"  [预热模式] 仅优化tie头: tie_weight={current_tie_weight:.1f}, win_weight=0.0")
        else:
            criterion.tie_weight = current_tie_weight
            criterion.win_weight = args.win_weight
            if epoch == tie_warmup_epochs + 1:
                print(f"  [正常模式] 恢复联合训练: tie_weight={current_tie_weight:.1f}, win_weight={args.win_weight:.1f}")

        # 训练
        train_stat = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            tie_threshold=args.tie_threshold,
            log_interval=args.log_interval,
            grad_clip=args.grad_clip,
            random_swap_p=args.random_swap_p,
            direction_w=direction_w.to(device) if direction_w is not None else None,
            lambda_dir=args.lambda_dir,
        )

        train_summary = train_stat.summarize()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n[Train {epoch:02d}] "
              f"loss={train_summary['loss']:.4f} "
              f"acc={train_summary['acc']:.3f} "
              f"lr={current_lr:.2e}")
        if 'tie_loss' in train_summary or 'win_loss' in train_summary:
            print(f"  组件损失: tie={train_summary.get('tie_loss', float('nan')):.4f}, "
                  f"win={train_summary.get('win_loss', float('nan')):.4f}")

        # 评估
        eval_stat, winlose_acc_eval, tie_acc_eval = evaluate(
            model=model,
            criterion=criterion,
            loader=valid_loader,
            device=device,
            epoch=epoch,
            tie_threshold=args.tie_threshold,
            symmetrize=args.symmetrize_eval,
        )

        eval_summary = eval_stat.summarize()

        # 计算AUC
        # - 非平局AUC：winner头 logit差的线性可分性
        # - 平局判定AUC：tie头 logit 对"是否平局"的判别
        model.eval()
        all_scores = []  # winner差
        all_labels = []
        all_tie_scores = []  # tie logits
        all_tie_labels = []  # 0/1（二分类：1=平局）
        with torch.no_grad():
            for v1, v2, labels in valid_loader:
                v1 = v1.to(device)
                v2 = v2.to(device)
                tie_logit, win_logits = model(v1, v2)
                if args.symmetrize_eval:
                    tie_logit_ba, win_logits_ba = model(v2, v1)
                    tie_logit = (tie_logit + tie_logit_ba) / 2.0
                    win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                    win_logits = (win_logits + win_logits_ba_swapped) / 2.0
                # 用winner头的logit差作为判别分数计算AUC
                score = (win_logits[:, 0] - win_logits[:, 1]).unsqueeze(-1)
                all_scores.append(score.squeeze())
                all_labels.append(labels.to(device))
                # 收集平局AUC需要的logit与标签
                all_tie_scores.append(tie_logit.squeeze())
                all_tie_labels.append((labels == 2).long())
        all_scores_t = torch.cat(all_scores, dim=0)
        all_labels_t = torch.cat(all_labels, dim=0)
        auc = _auc_rank_based(all_scores_t, all_labels_t)
        all_tie_scores_t = torch.cat(all_tie_scores, dim=0)
        all_tie_labels_t = torch.cat(all_tie_labels, dim=0)
        tie_auc = _auc_binary_rank(all_tie_scores_t, all_tie_labels_t)
        print(f"  非平局AUC: {auc:.3f}")
        print(f"  平局判定AUC: {tie_auc:.3f}")

        # 动态tie_weight调整（基于tie_auc）
        if adaptive_tie_weight and epoch > tie_warmup_epochs:
            auc_threshold = getattr(args, 'adaptive_tie_auc_threshold', 0.65)
            boost_factor = getattr(args, 'adaptive_tie_boost_factor', 1.5)
            max_tie_weight = getattr(args, 'adaptive_tie_max_weight', 5.0)

            if tie_auc < auc_threshold and current_tie_weight < max_tie_weight:
                old_weight = current_tie_weight
                current_tie_weight = min(current_tie_weight * boost_factor, max_tie_weight)
                print(f"  ⚡ 动态调整: tie_auc={tie_auc:.3f} < {auc_threshold:.2f}")
                print(f"    → tie_weight: {old_weight:.2f} → {current_tie_weight:.2f} (boost={boost_factor:.1f}x)")

        # 阈值策略：acc/macro-F1/二元F1网格 + 占比对齐建议 + 可选自动采用 + 占比限幅
        if args.tune_threshold or args.auto_tie_threshold != 'none' or args.print_threshold_suggestion:
            import numpy as np
            th_grid = np.arange(args.tie_th_grid_min, args.tie_th_grid_max + 1e-9, args.tie_th_grid_step).tolist()
            best_th_acc = args.tie_threshold
            best_acc_eval = -1.0
            best_th_macro = args.tie_threshold
            best_macro = -1.0
            best_th_bin_f1 = args.tie_threshold
            best_bin_f1 = -1.0

            def macro_f1_from_confusion(cf: torch.Tensor) -> float:
                cf = cf.float()
                f1s = []
                for c in range(3):
                    tp = cf[c, c]
                    fp = cf[:, c].sum() - tp
                    fn = cf[c, :].sum() - tp
                    prec = tp / (tp + fp + 1e-8)
                    rec = tp / (tp + fn + 1e-8)
                    f1 = 2 * prec * rec / (prec + rec + 1e-8)
                    f1s.append(f1)
                return float(torch.stack(f1s).mean().item())

            def _binary_f1(tp, fp, fn):
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                return 2 * prec * rec / (prec + rec + 1e-8)

            for th in th_grid:
                acc_val_sum = 0.0
                n_total = 0
                confusion = torch.zeros(3, 3, dtype=torch.long)
                # 二元(Tie vs Non-Tie)统计
                tp_tie = 0.0
                fp_tie = 0.0
                fn_tie = 0.0
                n_pred_tie_grid = 0
                for v1, v2, labels in valid_loader:
                    v1 = v1.to(device)
                    v2 = v2.to(device)
                    tie_logit, win_logits = model(v1, v2)
                    if args.symmetrize_eval:
                        tie_logit_ba, win_logits_ba = model(v2, v1)
                        tie_logit = (tie_logit + tie_logit_ba) / 2.0
                        win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                        win_logits = (win_logits + win_logits_ba_swapped) / 2.0
                    pred = predict_two_head(tie_logit, win_logits, tie_threshold=th)
                    acc_val_sum += (pred.cpu() == labels.cpu()).float().sum().item()
                    n_total += labels.size(0)
                    for t, p in zip(labels, pred):
                        confusion[t.long(), p.long()] += 1
                    # 二元T/N统计
                    y_tie = (labels == 2)
                    p_tie = (pred == 2)
                    n_pred_tie_grid += int(p_tie.sum().item())
                    tp_tie += float((y_tie & p_tie).sum().item())
                    fp_tie += float((~y_tie & p_tie).sum().item())
                    fn_tie += float((y_tie & (~p_tie)).sum().item())
                acc_val = acc_val_sum / max(n_total, 1)
                macro_f1 = macro_f1_from_confusion(confusion)
                bin_f1 = _binary_f1(tp_tie, fp_tie, fn_tie)
                if acc_val > best_acc_eval:
                    best_acc_eval = acc_val
                    best_th_acc = th
                if macro_f1 > best_macro:
                    best_macro = macro_f1
                    best_th_macro = th
                if bin_f1 > best_bin_f1:
                    best_bin_f1 = bin_f1
                    best_th_bin_f1 = th
            if args.tune_threshold:
                print(f"  阈值建议(acc最大): th={best_th_acc:.2f}, val acc={best_acc_eval:.3f}")
                print(f"  阈值建议(macro-F1最大): th={best_th_macro:.2f}, macro-F1={best_macro:.3f}")
                print(f"  阈值建议(二元F1最大): th={best_th_bin_f1:.2f}, bin-F1={best_bin_f1:.3f}")

            # 占比对齐阈值：按tie_prob分位数与真实平局占比对齐
            all_probs = []
            all_labels_bin = []
            with torch.no_grad():
                for v1, v2, labels in valid_loader:
                    v1 = v1.to(device)
                    v2 = v2.to(device)
                    tie_logit, _ = model(v1, v2)
                    if args.symmetrize_eval:
                        tie_logit_ba, _ = model(v2, v1)
                        tie_logit = (tie_logit + tie_logit_ba) / 2.0
                    probs = torch.sigmoid(tie_logit.squeeze()).detach().cpu()
                    all_probs.append(probs)
                    all_labels_bin.append((labels == 2).long())
            probs_all = torch.cat(all_probs, dim=0)
            ybin_all = torch.cat(all_labels_bin, dim=0)
            true_rate = float(ybin_all.float().mean().item())
            nprob = probs_all.numel()
            if nprob > 0:
                k = int(round(true_rate * nprob))
                sorted_probs, _ = torch.sort(probs_all, descending=True)
                if 0 < k < nprob:
                    th_rate = float(sorted_probs[k - 1].item())
                elif k == 0:
                    th_rate = 1.0
                else:
                    th_rate = 0.0
                print(f"  阈值建议(占比对齐): th={th_rate:.3f} (true tie rate={true_rate:.3f})")

                # 自动采用策略（带占比限幅）
                chosen = None
                if args.auto_tie_threshold == 'rate':
                    chosen = th_rate
                    print(f"  => 采用占比对齐阈值: {chosen:.3f}")
                elif args.auto_tie_threshold == 'acc':
                    chosen = best_th_acc
                    print(f"  => 采用acc最大阈值: {chosen:.3f}")
                elif args.auto_tie_threshold == 'macro_f1':
                    chosen = best_th_macro
                    print(f"  => 采用macro-F1最大阈值: {chosen:.3f}")
                elif args.auto_tie_threshold == 'binary_f1':
                    chosen = best_th_bin_f1
                    print(f"  => 采用二元F1最大阈值: {chosen:.3f}")

                # 若采用的是acc/macro/bin方案，进行占比限幅校正
                if chosen is not None and args.auto_tie_threshold != 'rate':
                    # 计算采用该阈值下的预测平局占比
                    pred_tie_total = 0
                    n_total = 0
                    for v1, v2, labels in valid_loader:
                        v1 = v1.to(device); v2 = v2.to(device)
                        tie_logit, win_logits = model(v1, v2)
                        if args.symmetrize_eval:
                            tie_logit_ba, win_logits_ba = model(v2, v1)
                            tie_logit = (tie_logit + tie_logit_ba) / 2.0
                            win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                            win_logits = (win_logits + win_logits_ba_swapped) / 2.0
                        pred = predict_two_head(tie_logit, win_logits, tie_threshold=chosen)
                        pred_tie_total += int((pred == 2).sum().item())
                        n_total += labels.size(0)
                    pred_rate = pred_tie_total / max(n_total, 1)
                    if abs(pred_rate - true_rate) > args.tie_rate_tolerance:
                        print(f"  => 占比限幅触发: 预测平局占比={pred_rate:.3f} 偏离真实={true_rate:.3f} 超过容忍{args.tie_rate_tolerance:.3f}，改用占比对齐阈值 {th_rate:.3f}")
                        chosen = th_rate
                if chosen is not None:
                    args.tie_threshold = chosen

        # 学习率调度
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(eval_summary['loss'])
            else:
                scheduler.step()

        # 保存最佳模型（可选按AUC或Acc）
        metric_value = auc if args.early_stop_metric == 'auc' else eval_summary['acc']
        if metric_value > best_acc:
            best_acc = metric_value
            best_winlose_acc = float(winlose_acc_eval)
            best_tie_acc = float(tie_acc_eval)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "epoch": epoch,
                    "dim": dim,
                    "best_metric": best_acc,
                },
                args.output,
            )
            print(f"  => 最佳{args.early_stop_metric}提升到 {best_acc:.3f}，保存模型到 {args.output}")

    print(f"\n{'='*60}")
    print(
        f"训练完成！最佳验证{args.early_stop_metric}: {best_acc:.3f}，"
        f"对应胜负分类准确率 {best_winlose_acc:.3f}，平局判定准确率 {best_tie_acc:.3f}。"
    )
    print(f"{'='*60}\n")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    default_input = project_root / "dataset" / "train_embeddings.csv"
    default_output = project_root / "mlp_ranker" / "artifacts" / "light_ranker_two_header.pt"

    parser = argparse.ArgumentParser(description="训练双头排序模型（平局→胜负）")

    # 数据参数
    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入CSV路径")
    parser.add_argument("--output", type=str, default=str(default_output), help="模型保存路径")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="验证集占比")
    parser.add_argument("--toy-samples", type=int, default=0, help="Toy模式样本数（0=完整数据）")
    parser.add_argument("--top-k", type=int, default=512, help="按ANOVA选择的Top-K特征维度数")

    # 训练参数
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="权重衰减")
    parser.add_argument("--grad-clip", type=float, default=0.5, help="梯度裁剪阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="训练设备")

    # 模型参数
    parser.add_argument("--low-rank", type=int, default=128, help="Bilinear低秩维度")
    parser.add_argument("--mlp-hidden", type=int, default=256, help="MLP隐层宽度（winner头使用该宽度，tie头用其一半）")
    parser.add_argument("--normalize", action="store_true", help="对输入嵌入做L2归一化（强烈推荐）")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout比例")

    # 方向先验
    parser.add_argument("--use-direction-prior", action="store_true", help="使用训练集估计的方向先验w进行正则化")
    parser.add_argument("--lambda-dir", type=float, default=0.05, help="方向一致性正则权重")

    # 损失函数参数（双头）
    parser.add_argument("--tie-weight", type=float, default=2.0, help="tie头损失权重λ_tie（V2默认2.0，旧版1.0）")
    parser.add_argument("--win-weight", type=float, default=1.0, help="winner头损失权重λ_win")
    parser.add_argument("--class-weighted", action="store_true", help="winner头对A/B使用类权重（按训练集反频率）")
    parser.add_argument("--tie-pos-weight", type=float, default=None, help="平局BCE正类权重（平局=1）；缺省按non_tie/tie自动计算")

    # V2训练策略（增强tie头学习）
    parser.add_argument("--adaptive-tie-weight", action="store_true", help="启用动态tie_weight调整（当tie_auc低时自动增大权重）")
    parser.add_argument("--adaptive-tie-auc-threshold", type=float, default=0.65, help="动态调整触发阈值（tie_auc < 此值时增大权重）")
    parser.add_argument("--adaptive-tie-boost-factor", type=float, default=1.5, help="动态调整倍率（每次乘以此因子）")
    parser.add_argument("--adaptive-tie-max-weight", type=float, default=5.0, help="tie_weight的最大值上限")
    parser.add_argument("--tie-warmup-epochs", type=int, default=0, help="Tie头预热轮数（前N个epoch仅训练tie头，winner_weight=0）")

    # 推理参数
    parser.add_argument("--tie-threshold", type=float, default=0.52, help="平局判定的概率阈值（sigmoid(tie_logit) ≥ 阈值 → 平局）")
    parser.add_argument("--symmetrize-eval", action="store_true", help="验证时进行A/B对调集成以提升稳健性")
    parser.add_argument("--tune-threshold", action="store_true", help="在验证集上网格搜索最佳tie阈值")
    parser.add_argument("--tie-th-grid-min", type=float, default=0.2, help="阈值网格下界")
    parser.add_argument("--tie-th-grid-max", type=float, default=0.9, help="阈值网格上界")
    parser.add_argument("--tie-th-grid-step", type=float, default=0.02, help="阈值网格步长")
    parser.add_argument("--auto-tie-threshold", type=str, default='rate', choices=['none','rate','acc','macro_f1','binary_f1'], help="自动阈值策略：占比对齐/acc最大/macro-F1最大/二元F1最大")
    parser.add_argument("--print-threshold-suggestion", action="store_true", help="打印阈值建议（当auto=none时仅打印不采用）")
    parser.add_argument("--tie-rate-tolerance", type=float, default=0.08, help="当auto采用acc/macro/bin方案时，预测平局占比与真实占比的最大允许偏差（超出则回退占比对齐）")

    # 数据增强
    parser.add_argument("--random-swap-p", type=float, default=0.5, help="训练时A/B随机对调概率")
    parser.add_argument("--oversample-tie", action="store_true", help="训练时对平局样本过采样（仅影响采样分布）")
    parser.add_argument("--oversample-tie-ratio", type=float, default=0.45, help="过采样目标平局占比（0-0.9）")

    # 学习率调度
    parser.add_argument("--lr-scheduler", type=str, default="cosine", choices=["none", "cosine", "plateau"], help="学习率调度策略")
    parser.add_argument("--scheduler-patience", type=int, default=2, help="Plateau调度器耐心轮数")

    # 早停指标
    parser.add_argument("--early-stop-metric", type=str, default="acc", choices=["acc", "auc"], help="保存最佳模型使用的指标")

    # 便捷关闭开关（默认开启时可关闭）
    parser.add_argument("--no-normalize", dest="normalize", action="store_false", help="关闭L2归一化")
    parser.add_argument("--no-direction-prior", dest="use_direction_prior", action="store_false", help="关闭方向先验正则")
    parser.add_argument("--no-symmetrize-eval", dest="symmetrize_eval", action="store_false", help="关闭验证集A/B对调集成")
    parser.add_argument("--no-tune-threshold", dest="tune_threshold", action="store_false", help="关闭验证阈值网格搜索")
    parser.add_argument("--no-topk", dest="use_topk_features", action="store_false", help="关闭Top-K特征选择，使用全维")
    parser.add_argument("--no-tie-sim-features", dest="use_tie_sim_features", action="store_false", help="关闭tie头相似度特征（cos/L2/L2²）")
    parser.add_argument("--no-tie-whitened-diff", dest="use_tie_whitened_diff", action="store_false", help="关闭tie头白化差分特征")
    parser.add_argument("--tie-small-threshold", type=float, default=0.25, help="白化差分小阈值τ，用于frac_small特征")

    # 日志
    parser.add_argument("--log-interval", type=int, default=20, help="训练日志打印间隔")

    # 默认开关
    parser.set_defaults(
        normalize=True,
        use_direction_prior=True,
        symmetrize_eval=True,
        tune_threshold=True,
        early_stop_metric="auc",
        use_topk_features=True,
        use_tie_sim_features=True,
        use_tie_whitened_diff=True,
    )

    return parser.parse_args()


def main() -> None:
    """主函数。"""
    args = parse_args()
    if args.toy_samples and args.toy_samples < 16:
        raise ValueError("toy_samples 至少为 16。")

    run_training(args)


if __name__ == "__main__":
    main()
