"""
双头输出的排序器架构：先判定是否平局，再判定A/B胜负。

设计动机：
- 将“是否平局”的判别从“置信度”解耦，单独以二分类建模（tie vs non-tie）
- 在判定为非平局后，再进行A/B胜负二分类（winner: A vs B）
- 推理时以平局头的概率阈值决策；非平局时取胜负头的argmax
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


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


# ============================
# 兼容保留：旧版单头+置信度模型
# ============================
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
