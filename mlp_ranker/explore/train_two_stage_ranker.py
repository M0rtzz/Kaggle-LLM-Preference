"""
两阶段测试训练脚本：先用 TieNet 预测是否平局，再用 WinnerNet 预测 A/B 胜负。

目标：
- 训练与评估流程尽量复用/对齐 `train_mlp_ranker.py` 的日志与指标输出
- 两个网络分开训练（同一批次中联合反向传播，但损失分别计算），推理严格“先判平局，非平局再判胜负”

使用说明（示例）：
- 全量训练：
  python mlp_ranker/train_two_stage_ranker.py --epochs 5 --batch-size 256 --class-weighted --lr-scheduler cosine
- 小样本快速自检：
  python mlp_ranker/train_two_stage_ranker.py --toy-samples 64 --epochs 1 --batch-size 32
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

# 复用特征构造
def build_features(v1: torch.Tensor, v2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    基于两条嵌入向量构造差分特征。

    参数:
        v1: 张量 [B, d]
        v2: 张量 [B, d]
    返回:
        x: 拼接后的特征 [B, 3d]
        delta: 差分向量 [B, d]
    """
    delta = v1 - v2
    abs_delta = delta.abs()
    hadamard = v1 * v2
    x = torch.cat([delta, abs_delta, hadamard], dim=-1)
    return x, delta


# =====================
# 通用工具与数据读取
# =====================
def set_seed(seed: int) -> None:
    """设定随机种子以保证可复现性。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EmbeddingDataset(Dataset):
    """嵌入对数据集：返回 (embedding_a, embedding_b, label)。"""

    def __init__(self, rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        return self.rows[idx]


@dataclass
class BatchStat:
    """聚合批次统计用于日志输出。

    说明：为了监控方案中的三项关键构件（BCE/Focal、pairwise AUC替代、margin一致性），
    在原有字段基础上新增 tie_bce、tie_auc_reg、tie_consistency 三个指标的加权累计。
    """

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0
    total_tie_loss: float = 0.0
    total_win_loss: float = 0.0
    total_tie_bce: float = 0.0
    total_tie_auc_reg: float = 0.0
    total_tie_consistency: float = 0.0

    def update(self, loss: float, correct: int, batch_size: int, metrics: dict[str, float]) -> None:
        self.total_loss += loss * batch_size
        self.total_correct += correct
        self.total_samples += batch_size
        self.total_tie_loss += metrics.get("tie_loss", 0.0) * batch_size
        self.total_win_loss += metrics.get("win_loss", 0.0) * batch_size
        self.total_tie_bce += metrics.get("tie_bce", 0.0) * batch_size
        self.total_tie_auc_reg += metrics.get("tie_auc_reg", 0.0) * batch_size
        self.total_tie_consistency += metrics.get("tie_consistency", 0.0) * batch_size

    def summarize(self) -> dict[str, float]:
        n = max(self.total_samples, 1)
        return {
            "loss": self.total_loss / n,
            "acc": self.total_correct / n,
            "tie_loss": self.total_tie_loss / n,
            "win_loss": self.total_win_loss / n,
            "tie_bce": self.total_tie_bce / n,
            "tie_auc_reg": self.total_tie_auc_reg / n,
            "tie_consistency": self.total_tie_consistency / n,
        }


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


def read_embedding_csv(path: Path, limit: int | None = None) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """
    读取三向量CSV，按 `train_mlp_ranker.py` 的正交去投影策略构造 (v1, v2, label)。

    预期CSV列：embedding_prompt, embedding_a, embedding_b, winner_* 三列。
    """
    rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "embedding_prompt" not in reader.fieldnames:
            raise ValueError("输入CSV缺少必需列 embedding_prompt/embedding_a/embedding_b（已放弃旧版格式）")
        for i, row in enumerate(reader):
            e_p = torch.tensor(list(map(float, row["embedding_prompt"].split())), dtype=torch.float32)
            e_a = torch.tensor(list(map(float, row["embedding_a"].split())), dtype=torch.float32)
            e_b = torch.tensor(list(map(float, row["embedding_b"].split())), dtype=torch.float32)

            n = torch.norm(e_p, p=2)
            if n.item() > 1e-12:
                p_hat = e_p / n
                v1 = e_a - (torch.dot(e_a, p_hat) * p_hat)
                v2 = e_b - (torch.dot(e_b, p_hat) * p_hat)
            else:
                v1, v2 = e_a, e_b

            label = determine_label(row)
            rows.append((v1, v2, label))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def split_dataset(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    test_ratio: float,
    seed: int,
) -> Tuple[EmbeddingDataset, EmbeddingDataset]:
    """按类别分层划分训练/验证集，保证类别比例稳定。"""
    rng = random.Random(seed)
    buckets: dict[int, list[Tuple[torch.Tensor, torch.Tensor, int]]] = {0: [], 1: [], 2: []}
    for row in rows:
        buckets[row[2]].append(row)

    train_rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    valid_rows: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for _, items in buckets.items():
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
    """按批次堆叠样本。"""
    a_list, b_list, label_list = zip(*batch)
    v1 = torch.stack(a_list)
    v2 = torch.stack(b_list)
    labels = torch.tensor(label_list, dtype=torch.long)
    return v1, v2, labels


# =====================
# 损失函数与优化辅助
# =====================
def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Focal-BCE（对不均衡/噪声鲁棒）：
    - logits: [B,1]
    - targets: [B,1] ∈ [0,1]（可为软标签）
    - gamma: 聚焦参数（1.5~2.0常用）
    - pos_weight: 正类权重（BCE的pos_weight，用于应对平局少数类）
    """
    # BCE with logits，reduction='none'
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")  # [B,1]
    # p_t = target*σ + (1-target)*(1-σ)
    prob = torch.sigmoid(logits)
    pt = targets * prob + (1.0 - targets) * (1.0 - prob)
    focal = (1.0 - pt).pow(gamma) * bce
    return focal.mean()


def pairwise_auc_surrogate(
    scores_pos: torch.Tensor,
    scores_neg: torch.Tensor,
    max_pairs: int = 2048,
) -> torch.Tensor:
    """
    基于softplus(-Δ)的pairwise AUC替代：E[softplus(-(s⁺-s⁻))]。

    为避免O(N²)，在正负样本对上限为max_pairs随机采样。
    参数:
        scores_pos: [N_pos]
        scores_neg: [N_neg]
        max_pairs: 采样的正负对上限
    返回: 标量损失
    """
    n_pos = scores_pos.numel()
    n_neg = scores_neg.numel()
    if n_pos == 0 or n_neg == 0:
        return scores_pos.new_tensor(0.0)
    # 全对数量
    total_pairs = n_pos * n_neg
    if total_pairs <= max_pairs:
        # 全部配对
        diff = scores_pos.view(-1, 1) - scores_neg.view(1, -1)  # [N_pos, N_neg]
        loss = F.softplus(-diff).mean()
        return loss
    # 随机采样若干对
    device = scores_pos.device
    idx_pos = torch.randint(0, n_pos, (max_pairs,), device=device)
    idx_neg = torch.randint(0, n_neg, (max_pairs,), device=device)
    s_pos = scores_pos.index_select(0, idx_pos)
    s_neg = scores_neg.index_select(0, idx_neg)
    loss = F.softplus(-(s_pos - s_neg)).mean()
    return loss


def pcgrad_combine(grads_list: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    """
    PCGrad投影并聚合多任务/多项损失的梯度（投影冲突分量）。
    输入 grads_list: 长度为T（任务数），每项是与参数列表等长的梯度张量列表。
    返回: 与参数列表等长的聚合梯度张量列表。
    参考: PCGrad (NeurIPS'20)
    """
    if not grads_list:
        return []
    T = len(grads_list)
    P = len(grads_list[0])
    # 复制一份用于原地修改
    proj_grads = [[g.clone() if g is not None else None for g in grads] for grads in grads_list]

    # 两两投影：若 g_i · g_j < 0，则 g_i <- g_i - proj_{g_j}(g_i)
    for i in range(T):
        for j in range(T):
            if i == j:
                continue
            gi = proj_grads[i]
            gj = proj_grads[j]
            # 计算内积与范数
            dot = None
            norm2 = None
            for p in range(P):
                gi_p = gi[p]
                gj_p = gj[p]
                if gi_p is None or gj_p is None:
                    continue
                d = torch.dot(gi_p.view(-1), gj_p.view(-1))
                n2 = torch.dot(gj_p.view(-1), gj_p.view(-1))
                dot = d if dot is None else dot + d
                norm2 = n2 if norm2 is None else norm2 + n2
            if dot is None or norm2 is None or norm2.item() <= 0:
                continue
            if dot.item() < 0:
                coeff = dot / norm2
                for p in range(P):
                    if gi[p] is not None and gj[p] is not None:
                        gi[p] = gi[p] - coeff * gj[p]

    # 平均聚合
    agg: list[torch.Tensor] = []
    for p in range(P):
        buf = None
        cnt = 0
        for t in range(T):
            g = proj_grads[t][p]
            if g is None:
                continue
            buf = g if buf is None else buf + g
            cnt += 1
        if buf is None:
            agg.append(None)  # type: ignore[arg-type]
        else:
            agg.append(buf / max(cnt, 1))
    return agg


def fit_temperature_on_valid(
    tie_logits: torch.Tensor,
    tie_targets: torch.Tensor,
    init_T: float = 1.0,
    steps: int = 200,
    lr: float = 0.05,
) -> float:
    """
    仅在验证集拟合温度缩放T：最小化BCE(σ(logit/T), y)。
    返回最优T（>0）。
    """
    # 展平，确保与BCE输入尺寸一致
    tie_logits = tie_logits.view(-1)
    tie_targets = tie_targets.view(-1)
    device = tie_logits.device
    tau = torch.tensor(math.log(math.expm1(max(init_T, 1e-4))), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([tau], lr=lr)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        T = F.softplus(tau) + 1e-4  # >0
        scaled = tie_logits / T
        loss = bce(scaled, tie_targets)
        loss.backward()
        opt.step()
    T = float((F.softplus(tau) + 1e-4).detach().item())
    return max(1e-4, min(T, 100.0))


# =====================
# 特征选择与先验（与原脚本对齐）
# =====================
def _l2_normalize_rows(rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]]) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """对每行的两个嵌入向量做L2归一化。"""
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        a_n = F.normalize(a, p=2, dim=0)
        b_n = F.normalize(b, p=2, dim=0)
        out.append((a_n, b_n, y))
    return out


def compute_topk_dimensions(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    k: int,
    normalize: bool = True,
) -> list[int]:
    """
    基于单因素ANOVA的维度打分，返回Top-K维度索引（与 diagnose_embeddings 口径一致）。
    """
    if not rows:
        return []

    data = list(rows)
    if normalize:
        data = _l2_normalize_rows(data)

    deltas_by_label = {0: [], 1: [], 2: []}
    for a, b, y in data:
        deltas_by_label[y].append((a - b).unsqueeze(0))

    groups: list[torch.Tensor] = []
    for lbl in [0, 1, 2]:
        if len(deltas_by_label[lbl]) >= 2:
            groups.append(torch.cat(deltas_by_label[lbl], dim=0))  # [n_i, d]

    if len(groups) < 2:
        d = rows[0][0].numel()
        return list(range(min(k, d)))

    # 计算逐维F统计量
    # F = MS_between / MS_within
    # MS_between = SS_between / (g - 1),  MS_within = SS_within / (N_total - g)
    # SS_between = Σ n_i (mean_i - grand_mean)^2
    means = [g.mean(dim=0) for g in groups]
    ns = [g.size(0) for g in groups]
    grand_mean = (sum(m * n for m, n in zip(means, ns)) / max(sum(ns), 1)).detach()

    ss_between = sum(n * (m - grand_mean).pow(2) for m, n in zip(means, ns))
    ss_between = ss_between  # [d]
    g = float(len(groups))
    ms_between = ss_between / max(g - 1.0, 1.0)

    ss_within = sum(((G - m) ** 2).sum(dim=0) for G, m in zip(groups, means))
    n_total = float(sum(ns))
    ms_within = ss_within / max(n_total - g, 1.0)

    F_score = ms_between / (ms_within + 1e-12)
    topk = torch.topk(F_score, k=min(k, F_score.numel()), largest=True).indices.tolist()
    return topk


def slice_rows_by_dims(rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]], dims: Sequence[int]) -> list[Tuple[torch.Tensor, torch.Tensor, int]]:
    """将每行向量切到所选维度，标签保持不变。"""
    if not dims:
        return list(rows)
    idx = torch.tensor(dims, dtype=torch.long)
    out: list[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for a, b, y in rows:
        out.append((a.index_select(0, idx), b.index_select(0, idx), y))
    return out


def compute_direction_prior(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    normalize: bool = True,
) -> torch.Tensor | None:
    """基于训练集估计方向先验 w = mean(Δ_A) − mean(Δ_B)。"""
    deltas_a: list[torch.Tensor] = []
    deltas_b: list[torch.Tensor] = []
    for a, b, y in rows:
        if normalize:
            a = F.normalize(a, p=2, dim=0)
            b = F.normalize(b, p=2, dim=0)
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
    """
    估计差分向量 Δ=v1-v2 的逐维标准差（训练集上）。

    用于构造“白化”的差分相似度特征，帮助 TieNet 更稳健衡量相似程度。
    """
    deltas: list[torch.Tensor] = []
    for a, b, _ in rows:
        if normalize:
            a = F.normalize(a, p=2, dim=0)
            b = F.normalize(b, p=2, dim=0)
        deltas.append((a - b).unsqueeze(0))
    if not deltas:
        raise RuntimeError("无训练样本用于估计Δ标准差")
    D = torch.cat(deltas, dim=0)  # [N, d]
    std = D.std(dim=0, unbiased=False).clamp_min(1e-6)
    return std


def build_near_boundary_sampler(
    rows: Sequence[Tuple[torch.Tensor, torch.Tensor, int]],
    whiten_std: torch.Tensor,
    near_frac: float = 0.3,
    tie_near_far_ratio: Tuple[float, float, float] = (1.0, 2.0, 1.0),
) -> torch.Tensor:
    """
    基于“近边界优先”的重采样权重：
    - 近边界度量：白化差分的L2范数（越小越近边界）
    - 非平局样本按 near_frac（升序）划分近/远两段
    - 返回每个样本的采样权重，供 WeightedRandomSampler 使用

    参数:
        rows: 训练集条目 (v1, v2, label)
        whiten_std: [d] 来自训练集Δ的标准差，用于白化
        near_frac: 非平局中“近边界”比例（如0.3→取前30%）
        tie_near_far_ratio: 目标比例（平局:近非平局:远非平局）
    返回:
        weights: [N] 逐样本权重（张量）
    """
    N = len(rows)
    if N == 0:
        return torch.ones(0)
    dstd = whiten_std.view(-1)
    # 计算非平局的白化距离
    non_indices = []
    non_scores = []
    tie_indices = []
    for idx, (a, b, y) in enumerate(rows):
        if y == 2:
            tie_indices.append(idx)
        else:
            delta = (a - b) / dstd
            score = torch.norm(delta, p=2).item()
            non_indices.append(idx)
            non_scores.append(score)
    weights = torch.ones(N, dtype=torch.float32)
    if not non_indices:
        # 全是平局，平权
        return weights
    # 找近/远阈值
    import numpy as np
    non_scores_np = np.array(non_scores, dtype=float)
    order = np.argsort(non_scores_np)  # 升序
    k = int(round(len(order) * near_frac))
    k = max(0, min(k, len(order)))
    near_set = set(int(non_indices[i]) for i in order[:k])
    far_set = set(int(non_indices[i]) for i in order[k:])

    w_tie, w_near, w_far = tie_near_far_ratio
    for idx in range(N):
        if idx in near_set:
            weights[idx] = float(w_near)
        elif idx in far_set:
            weights[idx] = float(w_far)
        else:  # tie
            weights[idx] = float(w_tie)
    return weights


# =====================
# 两阶段模型定义
# =====================
class TieNet(nn.Module):
    """
    平局判定网络：仅使用相似度特征，输出平局logit。

    特征：
    - cos = cosine_similarity(v1, v2)
    - l2  = ||v1 - v2||_2
    - l2sq = l2^2
    不再使用拆分特征（如 delta/abs_delta/hadamard）。
    """

    def __init__(
        self,
        d: int,
        mlp_hidden: int = 256,
        normalize_inputs: bool = True,
        dropout: float = 0.2,
        tie_hidden_factor: float = 1.0,
        use_similarity_features: bool = True,
        whiten_std: torch.Tensor | None = None,
        use_whitened_diff: bool = True,
        small_diff_threshold: float = 0.25,
    ) -> None:
        super().__init__()
        self.normalize_inputs = normalize_inputs
        self.use_whitened_diff = bool(use_whitened_diff and (whiten_std is not None))
        self.small_threshold = float(small_diff_threshold)

        if whiten_std is not None:
            self.register_buffer("whiten_std", whiten_std.view(1, -1))
        else:
            self.whiten_std = None  # type: ignore[assignment]

        feature_dim = 3 + (4 if self.use_whitened_diff else 0)  # [cos, l2, l2^2] + [l2w, l1w, linfw, frac_small]
        self.feature_norm = nn.LayerNorm(feature_dim)
        hidden = max(int(mlp_hidden * tie_hidden_factor), 1)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),  # [B,1]
        )

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        if self.normalize_inputs:
            v1 = F.normalize(v1, p=2, dim=-1)
            v2 = F.normalize(v2, p=2, dim=-1)
        cos = F.cosine_similarity(v1, v2, dim=-1, eps=1e-8).unsqueeze(-1)
        delta = v1 - v2
        l2 = torch.norm(delta, p=2, dim=-1, keepdim=True)
        l2sq = l2 * l2
        feats = [cos, l2, l2sq]
        if self.use_whitened_diff and self.whiten_std is not None:
            scaled = delta / self.whiten_std  # [B, d]
            l2w = torch.norm(scaled, p=2, dim=-1, keepdim=True)
            l1w = scaled.abs().mean(dim=-1, keepdim=True)
            linfw = scaled.abs().amax(dim=-1, keepdim=True)
            frac_small = (scaled.abs() < self.small_threshold).float().mean(dim=-1, keepdim=True)
            feats += [l2w, l1w, linfw, frac_small]
        feat_sim = torch.cat(feats, dim=-1)
        feat_sim = self.feature_norm(feat_sim)
        return self.mlp(feat_sim)  # [B,1]


class WinnerNet(nn.Module):
    """
    胜负判定网络：输入 (v1, v2) 构造差分特征，输出 A/B 二分类 logits。
    """

    def __init__(self, d: int, mlp_hidden: int = 256, normalize_inputs: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.normalize_inputs = normalize_inputs
        feature_dim = 3 * d
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 2),  # [B,2]
        )

    def forward(self, v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
        if self.normalize_inputs:
            v1 = F.normalize(v1, p=2, dim=-1)
            v2 = F.normalize(v2, p=2, dim=-1)
        feat, _ = build_features(v1, v2)
        feat = self.feature_norm(feat)
        return self.mlp(feat)  # [B,2]


def predict_two_stage(
    tie_logit: torch.Tensor,
    win_logits: torch.Tensor,
    tie_threshold: float = 0.6,
    tie_temperature: float = 1.0,
) -> torch.Tensor:
    """两阶段推理：先阈值判平局，非平局取胜负argmax，返回三分类标签。

    增补：支持对 tie_logit 进行温度缩放（后验校准）。
    """
    if tie_temperature is not None and tie_temperature > 0:
        tie_logit_eff = tie_logit / tie_temperature
    else:
        tie_logit_eff = tie_logit
    tie_prob = torch.sigmoid(tie_logit_eff.squeeze())
    is_tie = tie_prob >= tie_threshold
    winner = torch.argmax(win_logits, dim=-1)
    return torch.where(is_tie, torch.full_like(winner, 2), winner)


# =====================
# 训练与评估（分开训练两个网络）
# =====================
def train_tie_epoch(
    tie_net: TieNet,
    win_net_eval: WinnerNet,
    loader: DataLoader,
    optimizer_tie: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    log_interval: int = 20,
    grad_clip: float | None = None,
    random_swap_p: float = 0.0,
    tie_pos_weight: torch.Tensor | None = None,
    tie_focal_gamma: float = 1.8,
    lambda_auc: float = 0.7,
    pairwise_max_pairs: int = 2048,
    lambda_consistency: float = 0.5,
    consistency_alpha: float = 4.0,
    use_pcgrad: bool = False,
    tie_temperature: float = 1.0,
) -> BatchStat:
    """
    仅训练TieNet。

    损失组成：
    - Focal-BCE（增强稳定性、应对少数类/噪声）
    - pairwise AUC替代（直接优化排序/AUROC）
    - margin一致性（让平局概率随胜负边距单调）

    预测acc使用当前win_net_eval参与推断（两阶段）。
    可选PCGrad用于三项损失的梯度冲突抑制。
    """
    tie_net.train()
    win_net_eval.eval()
    stat = BatchStat()

    for step, (v1, v2, labels) in enumerate(loader, start=1):
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        if random_swap_p > 0:
            swap_mask = (torch.rand_like(labels.float()) < random_swap_p)
            if swap_mask.any():
                v1_tmp = v1.clone()
                v1[swap_mask] = v2[swap_mask]
                v2[swap_mask] = v1_tmp[swap_mask]
                flip_mask = swap_mask & (labels != 2)
                labels[flip_mask] = 1 - labels[flip_mask]

        optimizer_tie.zero_grad()
        tie_logit = tie_net(v1, v2)  # [B,1]
        tie_target = (labels == 2).float().unsqueeze(-1)

        # 1) Focal-BCE
        loss_bce = focal_bce_with_logits(tie_logit, tie_target, gamma=tie_focal_gamma, pos_weight=tie_pos_weight)

        # 2) Pairwise AUC surrogate（仅使用 tie vs non-tie 的成对差）
        pos_mask = (labels == 2)
        neg_mask = (labels != 2)
        if pos_mask.any() and neg_mask.any() and lambda_auc > 0:
            s_pos = tie_logit[pos_mask].detach().reshape(-1)  # 防止过拟合正负差？不detach以便反传；这里保持可导
            s_pos = tie_logit[pos_mask].reshape(-1)
            s_neg = tie_logit[neg_mask].reshape(-1)
            loss_auc = pairwise_auc_surrogate(s_pos, s_neg, max_pairs=pairwise_max_pairs)
        else:
            loss_auc = tie_logit.new_tensor(0.0)

        # 3) Margin一致性（使用当前winner头的边距作为软监督目标）
        if lambda_consistency > 0:
            with torch.no_grad():
                win_logits = win_net_eval(v1, v2)
                margin = (win_logits[:, 0] - win_logits[:, 1]).abs().unsqueeze(-1)  # [B,1]
                target_soft = torch.exp(-consistency_alpha * margin).clamp(0.0, 1.0)
            loss_cons = F.binary_cross_entropy_with_logits(tie_logit, target_soft, reduction="mean")
        else:
            loss_cons = tie_logit.new_tensor(0.0)

        # 聚合/PCGrad
        if use_pcgrad:
            params = [p for p in tie_net.parameters() if p.requires_grad]
            grads_list: list[list[torch.Tensor]] = []
            # 逐项反传获得梯度
            for w, l in [(1.0, loss_bce), (lambda_auc, loss_auc), (lambda_consistency, loss_cons)]:
                if w == 0 or l.detach().item() == 0.0:
                    grads_list.append([None for _ in params])  # type: ignore[list-item]
                    continue
                g = torch.autograd.grad(w * l, params, retain_graph=True, allow_unused=True)
                # 将None替换为0张量
                g = [torch.zeros_like(p) if (gi is None) else gi for gi, p in zip(g, params)]
                grads_list.append(g)
            agg = pcgrad_combine(grads_list)
            # 写入梯度
            for p, g in zip(params, agg):
                if g is not None:
                    p.grad = g
            if grad_clip and grad_clip > 0:
                clip_grad_norm_(tie_net.parameters(), grad_clip)
            optimizer_tie.step()
            tie_loss = loss_bce + lambda_auc * loss_auc + lambda_consistency * loss_cons
        else:
            tie_loss = loss_bce + lambda_auc * loss_auc + lambda_consistency * loss_cons
            tie_loss.backward()
            if grad_clip and grad_clip > 0:
                clip_grad_norm_(tie_net.parameters(), grad_clip)
            optimizer_tie.step()

        with torch.no_grad():
            win_logits = win_net_eval(v1, v2)
            pred = predict_two_stage(tie_logit, win_logits, tie_threshold, tie_temperature=tie_temperature)
            correct = (pred == labels).sum().item()
            stat.update(float(tie_loss.item()), correct, labels.size(0), {
                "tie_loss": float(tie_loss.item()),
                "win_loss": 0.0,
                "tie_bce": float(loss_bce.item()),
                "tie_auc_reg": float(loss_auc.item()) if isinstance(loss_auc, torch.Tensor) else float(loss_auc),
                "tie_consistency": float(loss_cons.item()) if isinstance(loss_cons, torch.Tensor) else float(loss_cons),
            })

        if step % log_interval == 0 or step == 1:
            tie_prob_sample = torch.sigmoid((tie_logit[:3] / max(tie_temperature, 1e-6)).squeeze()).detach().cpu().tolist()
            print(f"[Epoch {epoch:02d} Tie ] loss={float(tie_loss.item()):.4f} acc={correct / labels.size(0):.3f}")
            print(f"  components: bce={float(loss_bce.item()):.4f}, auc={float(loss_auc.item()) if isinstance(loss_auc, torch.Tensor) else float(loss_auc):.4f}, cons={float(loss_cons.item()) if isinstance(loss_cons, torch.Tensor) else float(loss_cons):.4f}")
            print(f"  tie_prob={[f'{c:.3f}' for c in (tie_prob_sample if isinstance(tie_prob_sample, list) else [tie_prob_sample])]} ")

    return stat


def train_win_epoch(
    tie_net_eval: TieNet,
    win_net: WinnerNet,
    loader: DataLoader,
    optimizer_win: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    tie_temperature: float = 1.0,
    log_interval: int = 20,
    grad_clip: float | None = None,
    random_swap_p: float = 0.0,
    class_weights: torch.Tensor | None = None,
    direction_w: torch.Tensor | None = None,
    lambda_dir: float = 0.0,
) -> BatchStat:
    """仅训练WinnerNet：在非平局样本上用CE，方向先验（可选）。acc用当前tie_net_eval参与推断。"""
    tie_net_eval.eval()
    win_net.train()

    ce = nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else nn.CrossEntropyLoss()
    stat = BatchStat()

    for step, (v1, v2, labels) in enumerate(loader, start=1):
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        if random_swap_p > 0:
            swap_mask = (torch.rand_like(labels.float()) < random_swap_p)
            if swap_mask.any():
                v1_tmp = v1.clone()
                v1[swap_mask] = v2[swap_mask]
                v2[swap_mask] = v1_tmp[swap_mask]
                flip_mask = swap_mask & (labels != 2)
                labels[flip_mask] = 1 - labels[flip_mask]

        non_tie_mask = (labels != 2)
        if not non_tie_mask.any():
            # 无有效样本，跳过该步但保持日志节奏
            if step % log_interval == 0 or step == 1:
                print(f"[Epoch {epoch:02d} Win ] 无非平局样本，跳过该步。")
            continue

        optimizer_win.zero_grad()
        v1_nt = v1[non_tie_mask]
        v2_nt = v2[non_tie_mask]
        y_nt = labels[non_tie_mask]
        win_logits_nt = win_net(v1_nt, v2_nt)
        win_loss = ce(win_logits_nt, y_nt)

        # 方向先验（仅非平局样本）
        if direction_w is not None and lambda_dir > 0:
            v1_eff = F.normalize(v1_nt, p=2, dim=-1) if tie_net_eval.normalize_inputs else v1_nt
            v2_eff = F.normalize(v2_nt, p=2, dim=-1) if tie_net_eval.normalize_inputs else v2_nt
            delta = (v1_eff - v2_eff)
            y_sign = torch.where(y_nt == 0, torch.ones(1, device=device), -torch.ones(1, device=device))
            s_dir = (delta @ direction_w.to(device)).squeeze()
            margin = 0.5
            dir_loss = torch.relu(margin - y_sign * s_dir).mean()
            loss = win_loss + lambda_dir * dir_loss
        else:
            loss = win_loss

        loss.backward()
        if grad_clip and grad_clip > 0:
            clip_grad_norm_(win_net.parameters(), grad_clip)
        optimizer_win.step()

        with torch.no_grad():
            tie_logit = tie_net_eval(v1, v2)
            win_logits = win_net(v1, v2)
            pred = predict_two_stage(tie_logit, win_logits, tie_threshold, tie_temperature=tie_temperature)
            correct = (pred == labels).sum().item()
            stat.update(float(loss.item()), correct, labels.size(0), {"tie_loss": 0.0, "win_loss": float(win_loss.item())})

        if step % log_interval == 0 or step == 1:
            print(f"[Epoch {epoch:02d} Win ] loss={float(loss.item()):.4f} acc={correct / labels.size(0):.3f}")
    return stat


@torch.no_grad()
def evaluate(
    tie_net: TieNet,
    win_net: WinnerNet,
    loader: DataLoader,
    device: torch.device,
    epoch: int,
    tie_threshold: float,
    tie_temperature: float = 1.0,
    symmetrize: bool = False,
    tie_pos_weight: torch.Tensor | None = None,
) -> Tuple[BatchStat, float, float]:
    """在验证集评估两阶段模型。"""
    tie_net.eval()
    win_net.eval()
    bce = nn.BCEWithLogitsLoss(pos_weight=tie_pos_weight)
    ce = nn.CrossEntropyLoss()

    stat = BatchStat()
    confusion = torch.zeros(3, 3, dtype=torch.long, device=device)

    n_true_tie = 0
    n_pred_tie = 0
    for v1, v2, labels in loader:
        v1 = v1.to(device)
        v2 = v2.to(device)
        labels = labels.to(device)

        tie_logit = tie_net(v1, v2)
        if symmetrize:
            tie_logit_ba = tie_net(v2, v1)
            tie_logit = (tie_logit + tie_logit_ba) / 2.0

        # 胜负头：为简化评估，一次性对全部样本计算，然后参与loss时只取非平局
        win_logits = win_net(v1, v2)
        if symmetrize:
            win_logits_ba = win_net(v2, v1)
            win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
            win_logits = (win_logits + win_logits_ba_swapped) / 2.0

        # 损失：平局BCE + 非平局CE
        tie_target = (labels == 2).float().unsqueeze(-1)
        tie_loss = bce(tie_logit, tie_target)
        non_tie_mask = (labels != 2)
        if non_tie_mask.any():
            win_loss = ce(win_logits[non_tie_mask], labels[non_tie_mask])
        else:
            win_loss = torch.tensor(0.0, device=device)
        loss = tie_loss + win_loss

        pred = predict_two_stage(tie_logit, win_logits, tie_threshold, tie_temperature=tie_temperature)
        n_true_tie += int((labels == 2).sum().item())
        n_pred_tie += int((pred == 2).sum().item())

        stat.update(float(loss.item()), int((pred == labels).sum().item()), labels.size(0), {
            "tie_loss": float(tie_loss.item()),
            "win_loss": float(win_loss.item()),
        })

        for t, p in zip(labels, pred):
            confusion[t.long(), p.long()] += 1

    summary = stat.summarize()
    # 计算准确率：总体、胜负（不含平局）、平局二元（全量）与平局召回
    total_winlose = confusion[0, :].sum() + confusion[1, :].sum()
    correct_winlose = confusion[0, 0] + confusion[1, 1]
    winlose_acc = (correct_winlose.float() / total_winlose.clamp_min(1).float()).item()
    # 平局二元准确率(全量)：把“是否平局”当作二分类，统计TP+TN
    tn = (confusion[0, 0] + confusion[0, 1] + confusion[1, 0] + confusion[1, 1]).float()
    tp = confusion[2, 2].float()
    total_n = confusion.sum().clamp_min(1).float()
    tie_binary_acc = float((tp + tn) / total_n)
    # 平局召回（仅平局样本上）
    tie_total = confusion[2, :].sum()
    tie_correct = confusion[2, 2]
    tie_recall = (tie_correct.float() / tie_total.clamp_min(1).float()).item()

    print(f"\n[Eval  {epoch:02d}] loss={summary['loss']:.4f} acc={summary['acc']:.3f}")
    print(f"  胜负分类准确率(不含平局)={winlose_acc:.3f}  平局二元准确率(全量)={tie_binary_acc:.3f}")
    print(f"  平局召回(仅平局样本)={tie_recall:.3f}")
    print(f"  组件损失: tie={summary.get('tie_loss', float('nan')):.4f}, win={summary.get('win_loss', float('nan')):.4f}")
    print("  混淆矩阵(行=真实,列=预测):")
    print(confusion.cpu().numpy())
    recalls = confusion.diag().float() / confusion.sum(dim=1).clamp_min(1).float()
    print(f"  类别召回: A赢={recalls[0]:.3f}, B赢={recalls[1]:.3f}, 平局={recalls[2]:.3f}")
    tie_rate_true = n_true_tie / max(int(confusion.sum().item()), 1)
    tie_rate_pred = n_pred_tie / max(int(confusion.sum().item()), 1)
    print(f"  平局占比: true={tie_rate_true:.3f}, pred={tie_rate_pred:.3f}")

    return stat, winlose_acc, tie_binary_acc


def _auc_rank_based(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """无依赖近似ROC-AUC（仅非平局样本）。"""
    s = scores.detach().cpu().numpy().astype(float)
    y = labels.detach().cpu().numpy().astype(int)
    mask = (y != 2)
    s = s[mask]
    y = (y[mask] == 0).astype(int)  # A赢为正类
    if s.size == 0 or y.sum() == 0 or (1 - y).sum() == 0:
        return float("nan")
    import numpy as np  # 局部导入
    ranks = s.argsort().argsort().astype(float) + 1.0
    n_pos = y.sum()
    n_neg = (1 - y).sum()
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _auc_binary_rank(scores: torch.Tensor, y_binary: torch.Tensor) -> float:
    """基于秩的二分类ROC-AUC（y_binary∈{0,1}，1表示正类）。"""
    s = scores.detach().cpu().numpy().astype(float)
    y = y_binary.detach().cpu().numpy().astype(int)
    if s.size == 0:
        return float("nan")
    import numpy as np
    n_pos = y.sum()
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = s.argsort().argsort().astype(float) + 1.0
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def run_training(args: argparse.Namespace) -> None:
    """主训练入口：加载数据、构建模型、循环训练与评估。"""
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(args.seed)

    csv_path = Path(args.input).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到输入文件: {csv_path}")

    limit = args.toy_samples if args.toy_samples else None
    rows = read_embedding_csv(csv_path, limit=limit)
    if not rows:
        raise RuntimeError("输入数据为空，无法训练。")

    # 标签统计
    label_counts = [0, 0, 0]
    for _, _, y in rows:
        label_counts[y] += 1

    dim = rows[0][0].numel()
    print(f"加载样本 {len(rows)} 条，嵌入维度 {dim}。使用设备: {device}")
    print(f"标签计数: A赢={label_counts[0]}, B赢={label_counts[1]}, 平局={label_counts[2]}")

    # 划分数据
    train_set, valid_set = split_dataset(rows, args.test_ratio, seed=args.seed)

    # Top-K 特征选择（在训练集上拟合，避免泄露）
    if args.use_topk_features and args.top_k > 0:
        topk_dims = compute_topk_dimensions(train_set.rows, k=args.top_k, normalize=args.normalize)
        if topk_dims:
            old_dim = dim
            train_set.rows = slice_rows_by_dims(train_set.rows, topk_dims)
            valid_set.rows = slice_rows_by_dims(valid_set.rows, topk_dims)
            dim = len(topk_dims)
            print(f"\nTop-K特征选择: K={len(topk_dims)} （由 {old_dim} 维降至 {dim} 维）")
        else:
            print("\nTop-K特征选择失败或数据不足，回退为全维。")

    # 方向先验（可选）
    direction_w: torch.Tensor | None = None
    if args.use_direction_prior:
        direction_w = compute_direction_prior(train_set.rows, normalize=args.normalize)
        if direction_w is not None:
            print("\n方向先验 w 已估计：")
            print(f"  ‖w‖2 = {torch.norm(direction_w).item():.4f}")
        else:
            print("\n方向先验 w 估计失败（A/B样本不足）")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_batch)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)
    # 为TieNet构建专用Loader：优先近边界抽样，其次普通过采样
    tie_train_loader = train_loader
    if getattr(args, 'near_boundary_sampling', False):
        from torch.utils.data import WeightedRandomSampler
        weights = build_near_boundary_sampler(
            train_set.rows,
            whiten_std=compute_delta_std(train_set.rows, normalize=args.normalize),
            near_frac=args.near_frac,
            tie_near_far_ratio=(1.0, args.near_ratio, 1.0),
        )
        sampler = WeightedRandomSampler(weights, num_samples=len(train_set), replacement=True)
        tie_train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, shuffle=False, num_workers=0, collate_fn=collate_batch)
        print(f"启用近边界采样: near_frac={args.near_frac:.2f}, 比例(tie:near:far)=1:{args.near_ratio:.1f}:1")
    elif getattr(args, 'oversample_tie', False):
        from torch.utils.data import WeightedRandomSampler
        labels_arr = torch.tensor([y for _, _, y in train_set.rows], dtype=torch.long)
        tie_count = int((labels_arr == 2).sum().item())
        non_tie_count = len(train_set) - tie_count
        if tie_count > 0 and non_tie_count > 0:
            target = args.oversample_tie_ratio
            w_non = 1.0
            w_tie = (target * non_tie_count) / max((1.0 - target) * tie_count, 1e-8)
            weights = torch.tensor([w_tie if y == 2 else w_non for y in labels_arr], dtype=torch.float)
            sampler = WeightedRandomSampler(weights, num_samples=len(train_set), replacement=True)
            tie_train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, shuffle=False, num_workers=0, collate_fn=collate_batch)
            print(f"启用TieNet过采样: target_ratio={target:.2f}, w_tie={w_tie:.3f}, w_non={w_non:.3f}")
        else:
            print("TieNet过采样开启但类别计数不足，回退为普通采样。")

    # 两阶段模型
    # 估计Δ标准差用于白化差分特征
    delta_std = compute_delta_std(train_set.rows, normalize=args.normalize)

    tie_net = TieNet(
        d=dim,
        mlp_hidden=args.mlp_hidden,
        normalize_inputs=args.normalize,
        dropout=args.dropout,
        tie_hidden_factor=args.tie_hidden_factor,
        use_similarity_features=args.use_similarity_features,
        whiten_std=delta_std,
        use_whitened_diff=args.use_whitened_diff,
        small_diff_threshold=args.tie_small_threshold,
    ).to(device)
    win_net = WinnerNet(d=dim, mlp_hidden=args.mlp_hidden, normalize_inputs=args.normalize, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in tie_net.parameters()) + sum(p.numel() for p in win_net.parameters())
    print(f"\n模型参数量（Tie+Win总和）: {n_params:,}")

    # winner 类权重（按训练集非平局计数）
    class_weights = None
    if args.class_weighted:
        a_count = sum(1 for _, _, y in train_set.rows if y == 0)
        b_count = sum(1 for _, _, y in train_set.rows if y == 1)
        if a_count > 0 and b_count > 0:
            total = a_count + b_count
            w_a = total / (2.0 * a_count)
            w_b = total / (2.0 * b_count)
            class_weights = torch.tensor([w_a, w_b], dtype=torch.float32, device=device)
            print(f"使用类别权重: A={w_a:.3f}, B={w_b:.3f}")
        else:
            print("类别权重启用但A/B非平局样本不足，忽略。")

    # tie 正类权重（BCE的pos_weight）：按训练集平局/非平局比例自动设置，或使用用户指定
    tie_pos_weight: torch.Tensor | None
    if args.tie_pos_weight is not None and args.tie_pos_weight > 0:
        tie_pos_weight = torch.tensor([args.tie_pos_weight], dtype=torch.float32, device=device)
        print(f"使用指定的平局pos_weight: {args.tie_pos_weight:.3f}")
    else:
        tie_count = sum(1 for _, _, y in train_set.rows if y == 2)
        non_tie_count = len(train_set.rows) - tie_count
        if tie_count > 0 and non_tie_count > 0:
            pos_w = non_tie_count / float(tie_count)
            tie_pos_weight = torch.tensor([pos_w], dtype=torch.float32, device=device)
            print(f"自动计算平局pos_weight: {pos_w:.3f} (non_tie/tie)")
        else:
            tie_pos_weight = None
            print("平局或非平局计数为0，跳过pos_weight。")

    # 优化器与调度（分开）
    optimizer_tie = torch.optim.AdamW(tie_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_win = torch.optim.AdamW(win_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler_tie = None
    scheduler_win = None
    if args.lr_scheduler == "cosine":
        scheduler_tie = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_tie, T_max=args.epochs)
        scheduler_win = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_win, T_max=args.epochs)
    elif args.lr_scheduler == "plateau":
        scheduler_tie = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_tie, mode="min", factor=0.5, patience=args.scheduler_patience, verbose=True)
        scheduler_win = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_win, mode="min", factor=0.5, patience=args.scheduler_patience, verbose=True)

    best_metric = 0.0
    best_winlose_acc = 0.0
    best_tie_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # 先训练TieNet，再训练WinnerNet
        train_stat_tie = train_tie_epoch(
            tie_net=tie_net,
            win_net_eval=win_net,
            loader=tie_train_loader,
            optimizer_tie=optimizer_tie,
            device=device,
            epoch=epoch,
            tie_threshold=args.tie_threshold,
            log_interval=args.log_interval,
            grad_clip=args.grad_clip,
            random_swap_p=args.random_swap_p,
            tie_pos_weight=tie_pos_weight,
            tie_focal_gamma=args.tie_focal_gamma,
            lambda_auc=args.lambda_auc,
            pairwise_max_pairs=args.pairwise_max_pairs,
            lambda_consistency=args.lambda_consistency,
            consistency_alpha=args.consistency_alpha,
            use_pcgrad=args.use_pcgrad,
            tie_temperature=args.tie_temperature,
        )
        train_sum_tie = train_stat_tie.summarize()
        lr_tie = optimizer_tie.param_groups[0]["lr"]
        print(f"\n[Train-Tie {epoch:02d}] loss={train_sum_tie['tie_loss']:.4f} acc={train_sum_tie['acc']:.3f} lr={lr_tie:.2e}")
        print(f"  components(avg): bce={train_sum_tie.get('tie_bce', float('nan')):.4f}, auc={train_sum_tie.get('tie_auc_reg', float('nan')):.4f}, cons={train_sum_tie.get('tie_consistency', float('nan')):.4f}")

        if epoch > args.tie_warmup_epochs:
            train_stat_win = train_win_epoch(
                tie_net_eval=tie_net,
                win_net=win_net,
                loader=train_loader,
                optimizer_win=optimizer_win,
                device=device,
                epoch=epoch,
                tie_threshold=args.tie_threshold,
                tie_temperature=args.tie_temperature,
                log_interval=args.log_interval,
                grad_clip=args.grad_clip,
                random_swap_p=args.random_swap_p,
                class_weights=class_weights,
                direction_w=direction_w.to(device) if direction_w is not None else None,
                lambda_dir=args.lambda_dir,
            )
            train_sum_win = train_stat_win.summarize()
            lr_win = optimizer_win.param_groups[0]["lr"]
            print(f"[Train-Win {epoch:02d}] loss={train_sum_win['win_loss']:.4f} acc={train_sum_win['acc']:.3f} lr={lr_win:.2e}")
        else:
            print(f"[Train-Win {epoch:02d}] 跳过（Tie预热进行中: {args.tie_warmup_epochs} 轮）")

        eval_stat, winlose_acc_eval, tie_acc_eval = evaluate(
            tie_net=tie_net,
            win_net=win_net,
            loader=valid_loader,
            device=device,
            epoch=epoch,
            tie_threshold=args.tie_threshold,
            tie_temperature=args.tie_temperature,
            symmetrize=args.symmetrize_eval,
            tie_pos_weight=tie_pos_weight,
        )
        eval_sum = eval_stat.summarize()

        # 计算AUC：
        # - 非平局AUC：winner logits 差值
        # - 平局判定AUC：tie logit 对“是否平局”的判别
        tie_net.eval(); win_net.eval()
        all_scores, all_labels = [], []
        all_tie_scores, all_tie_labels = [], []
        with torch.no_grad():
            for v1, v2, labels in valid_loader:
                v1 = v1.to(device)
                v2 = v2.to(device)
                # 收集 tie logits（含可选对调集成）
                tie_logit = tie_net(v1, v2)
                if args.symmetrize_eval:
                    tie_logit_ba = tie_net(v2, v1)
                    tie_logit = (tie_logit + tie_logit_ba) / 2.0
                all_tie_scores.append(tie_logit.squeeze())
                all_tie_labels.append((labels == 2).long())
                win_logits = win_net(v1, v2)
                if args.symmetrize_eval:
                    win_logits_ba = win_net(v2, v1)
                    win_logits = (win_logits + win_logits_ba[:, [1, 0]]) / 2.0
                score = (win_logits[:, 0] - win_logits[:, 1]).unsqueeze(-1)
                all_scores.append(score.squeeze())
                all_labels.append(labels.to(device))
        auc = _auc_rank_based(torch.cat(all_scores, dim=0), torch.cat(all_labels, dim=0))
        tie_auc = _auc_binary_rank(torch.cat(all_tie_scores, dim=0), torch.cat(all_tie_labels, dim=0))
        print(f"  非平局AUC: {auc:.3f}")
        print(f"  平局判定AUC: {tie_auc:.3f}")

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
            # 统计真实平局占比
            true_tie_total = 0
            total_n = 0
            for _, _, labels in valid_set.rows:
                if isinstance(labels, torch.Tensor):
                    lbl = int(labels)
                else:
                    lbl = int(labels)
                if lbl == 2:
                    true_tie_total += 1
                total_n += 1
            true_tie_rate = true_tie_total / max(total_n, 1)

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

            # 校准：温度缩放（可选），先在验证集拟合T，再据此进行阈值网格评估
            if getattr(args, 'calibrate_tie', False):
                all_logits = []
                all_targets = []
                with torch.no_grad():
                    for v1, v2, labels in valid_loader:
                        v1 = v1.to(device); v2 = v2.to(device)
                        tie_logit = tie_net(v1, v2)
                        if args.symmetrize_eval:
                            tie_logit = (tie_logit + tie_net(v2, v1)) / 2.0
                        all_logits.append(tie_logit.squeeze())
                        all_targets.append((labels.to(device) == 2).float())
                logits_all = torch.cat(all_logits, dim=0)
                targets_all = torch.cat(all_targets, dim=0)
                T_new = fit_temperature_on_valid(logits_all, targets_all.unsqueeze(-1), init_T=max(args.tie_temperature, 1e-4))
                args.tie_temperature = T_new
                print(f"  温度缩放: T={T_new:.3f}（已用于阈值评估与后续推断）")

            # 扫描阈值
            def _binary_f1(tp, fp, fn):
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                return 2 * prec * rec / (prec + rec + 1e-8)

            for th in th_grid:
                acc_val_sum = 0.0
                n_total = 0
                confusion = torch.zeros(3, 3, dtype=torch.long)
                n_pred_tie = 0
                tp_tie = 0.0
                fp_tie = 0.0
                fn_tie = 0.0
                for v1, v2, labels in valid_loader:
                    v1 = v1.to(device)
                    v2 = v2.to(device)
                    tie_logit = tie_net(v1, v2)
                    win_logits = win_net(v1, v2)
                    if args.symmetrize_eval:
                        tie_logit = (tie_logit + tie_net(v2, v1)) / 2.0
                        win_logits = (win_logits + win_net(v2, v1)[:, [1, 0]]) / 2.0
                    pred = predict_two_stage(tie_logit, win_logits, tie_threshold=th, tie_temperature=args.tie_temperature)
                    n_pred_tie += int((pred == 2).sum().item())
                    acc_val_sum += (pred.cpu() == labels.cpu()).float().sum().item()
                    n_total += labels.size(0)
                    for t, p in zip(labels, pred):
                        confusion[t.long(), p.long()] += 1
                    # 二元T/N统计
                    y_tie = (labels == 2)
                    p_tie = (pred == 2)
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
            print(f"  阈值建议(acc最大): th={best_th_acc:.2f}, val acc={best_acc_eval:.3f}")
            print(f"  阈值建议(macro-F1最大): th={best_th_macro:.2f}, macro-F1={best_macro:.3f}")
            print(f"  阈值建议(二元F1最大): th={best_th_bin_f1:.2f}, bin-F1={best_bin_f1:.3f}")

            # 占比对齐阈值（按tie_prob分位数）
            # 收集全部tie_prob
            all_probs = []
            for v1, v2, _labels in valid_loader:
                v1 = v1.to(device); v2 = v2.to(device)
                tie_logit = tie_net(v1, v2)
                if args.symmetrize_eval:
                    tie_logit = (tie_logit + tie_net(v2, v1)) / 2.0
                probs = torch.sigmoid((tie_logit.squeeze() / max(args.tie_temperature, 1e-6))).detach().cpu()
                all_probs.append(probs)
            probs_all = torch.cat(all_probs, dim=0)
            n = probs_all.numel()
            if n > 0:
                k = int(round(true_tie_rate * n))
                sorted_probs, _ = torch.sort(probs_all, descending=True)
                if 0 < k < n:
                    th_rate = float(sorted_probs[k - 1].item())
                elif k == 0:
                    th_rate = 1.0
                else:
                    th_rate = 0.0
                print(f"  阈值建议(占比对齐): th={th_rate:.3f} (true tie rate={true_tie_rate:.3f})")

                # 自动更新策略（带占比限幅）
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

                if chosen is not None and args.auto_tie_threshold != 'rate':
                    # 计算采用该阈值下的预测平局占比
                    pred_tie_total = 0
                    n_total2 = 0
                    for v1, v2, labels in valid_loader:
                        v1 = v1.to(device); v2 = v2.to(device)
                        tie_logit = tie_net(v1, v2)
                        win_logits = win_net(v1, v2)
                        if args.symmetrize_eval:
                            tie_logit = (tie_logit + tie_net(v2, v1)) / 2.0
                            win_logits = (win_logits + win_net(v2, v1)[:, [1, 0]]) / 2.0
                        pred = predict_two_stage(tie_logit, win_logits, tie_threshold=chosen, tie_temperature=args.tie_temperature)
                        pred_tie_total += int((pred == 2).sum().item())
                        n_total2 += labels.size(0)
                    pred_rate = pred_tie_total / max(n_total2, 1)
                    if abs(pred_rate - true_tie_rate) > args.tie_rate_tolerance:
                        print(f"  => 占比限幅触发: 预测平局占比={pred_rate:.3f} 偏离真实={true_tie_rate:.3f} 超过容忍{args.tie_rate_tolerance:.3f}，改用占比对齐阈值 {th_rate:.3f}")
                        chosen = th_rate
                if chosen is not None:
                    args.tie_threshold = chosen

        # 学习率调度
        if scheduler_tie is not None:
            if isinstance(scheduler_tie, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler_tie.step(eval_sum.get("tie_loss", eval_sum["loss"]))
            else:
                scheduler_tie.step()
        if scheduler_win is not None and epoch > args.tie_warmup_epochs:
            if isinstance(scheduler_win, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler_win.step(eval_sum.get("win_loss", eval_sum["loss"]))
            else:
                scheduler_win.step()

        # 保存最佳模型（可选按AUC或Acc）
        metric_value = auc if args.early_stop_metric == "auc" else eval_sum["acc"]
        if metric_value > best_metric:
            best_metric = metric_value
            best_winlose_acc = float(winlose_acc_eval)
            best_tie_acc = float(tie_acc_eval)
            torch.save(
                {
                    "tie_state": tie_net.state_dict(),
                    "win_state": win_net.state_dict(),
                    "config": vars(args),
                    "epoch": epoch,
                    "dim": dim,
                    "best_metric": best_metric,
                },
                args.output,
            )
            print(f"  => 最佳{args.early_stop_metric}提升到 {best_metric:.3f}，保存模型到 {args.output}")

    # 在最佳模型上做完整评估
    checkpoint = torch.load(args.output, map_location=device, weights_only=False)
    tie_net.load_state_dict(checkpoint['tie_state'])
    win_net.load_state_dict(checkpoint['win_state'])

    tie_net.eval()
    win_net.eval()
    all_labels = []
    all_preds = []
    all_tie_scores = []
    all_tie_labels = []
    all_win_scores = []
    all_win_labels_binary = []

    with torch.no_grad():
        for v1, v2, labels in valid_loader:
            v1 = v1.to(device)
            v2 = v2.to(device)
            tie_logit = tie_net(v1, v2)
            if args.symmetrize_eval:
                tie_logit_ba = tie_net(v2, v1)
                tie_logit = (tie_logit + tie_logit_ba) / 2.0

            win_logits = win_net(v1, v2)
            if args.symmetrize_eval:
                win_logits_ba = win_net(v2, v1)
                win_logits_ba_swapped = win_logits_ba[:, [1, 0]]
                win_logits = (win_logits + win_logits_ba_swapped) / 2.0

            pred = predict_two_stage(tie_logit, win_logits, args.tie_threshold, tie_temperature=args.tie_temperature)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(pred.cpu().numpy())
            all_tie_scores.extend(tie_logit.squeeze().cpu().numpy())
            all_tie_labels.extend((labels == 2).cpu().numpy())
            all_win_scores.extend((win_logits[:, 0] - win_logits[:, 1]).cpu().numpy())
            all_win_labels_binary.extend((labels == 0).cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_tie_scores = np.array(all_tie_scores)
    all_tie_labels = np.array(all_tie_labels)
    all_win_scores = np.array(all_win_scores)
    all_win_labels_binary = np.array(all_win_labels_binary)

    # 计算详细指标
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, roc_auc_score,
        confusion_matrix as sklearn_cm
    )

    # 整体准确率
    overall_acc = accuracy_score(all_labels, all_preds)

    # 各类别准确率（都用二分类方式，在所有样本上计算）
    # A赢准确率：二分类准确率（是否为A赢）
    a_binary_true = (all_labels == 0).astype(int)
    a_binary_pred = (all_preds == 0).astype(int)
    acc_a = (a_binary_true == a_binary_pred).sum() / len(all_labels)

    # B赢准确率：二分类准确率（是否为B赢）
    b_binary_true = (all_labels == 1).astype(int)
    b_binary_pred = (all_preds == 1).astype(int)
    acc_b = (b_binary_true == b_binary_pred).sum() / len(all_labels)

    # 平局准确率：二分类准确率（是否为平局），使用所有样本
    tie_binary_true = (all_labels == 2).astype(int)  # 真实是否平局
    tie_binary_pred = (all_preds == 2).astype(int)   # 预测是否平局
    acc_tie = (tie_binary_true == tie_binary_pred).sum() / len(all_labels)

    # 胜负准确率：在非平局样本上的准确率
    mask_non_tie = (all_labels != 2)
    if mask_non_tie.sum() > 0:
        acc_winlose = (all_labels[mask_non_tie] == all_preds[mask_non_tie]).sum() / mask_non_tie.sum()
    else:
        acc_winlose = 0.0

    per_class_acc = np.array([acc_a, acc_b, acc_tie])

    # 各类别精确率、召回率（二分类方式）
    # A赢二分类精确率和召回率
    a_tp = ((a_binary_true == 1) & (a_binary_pred == 1)).sum()
    a_fp = ((a_binary_true == 0) & (a_binary_pred == 1)).sum()
    a_fn = ((a_binary_true == 1) & (a_binary_pred == 0)).sum()
    a_precision = a_tp / max(a_tp + a_fp, 1)
    a_recall = a_tp / max(a_tp + a_fn, 1)

    # B赢二分类精确率和召回率
    b_tp = ((b_binary_true == 1) & (b_binary_pred == 1)).sum()
    b_fp = ((b_binary_true == 0) & (b_binary_pred == 1)).sum()
    b_fn = ((b_binary_true == 1) & (b_binary_pred == 0)).sum()
    b_precision = b_tp / max(b_tp + b_fp, 1)
    b_recall = b_tp / max(b_tp + b_fn, 1)

    # 平局二分类精确率和召回率已在后面计算
    precision = np.array([a_precision, b_precision, 0.0])  # 平局的会在后面覆盖
    recall = np.array([a_recall, b_recall, 0.0])  # 平局的会在后面覆盖

    # 各类别二分类AUC
    cm = sklearn_cm(all_labels, all_preds, labels=[0, 1, 2])
    prob_matrix = np.zeros((len(all_labels), 3))

    # 构建概率矩阵用于AUC计算
    prob_matrix[:, 2] = 1.0 / (1.0 + np.exp(-all_tie_scores))  # tie概率
    non_tie_pred_mask = (all_preds != 2)
    if non_tie_pred_mask.sum() > 0:
        prob_matrix[non_tie_pred_mask, 0] = 1.0 / (1.0 + np.exp(-(all_win_scores[non_tie_pred_mask])))
        prob_matrix[non_tie_pred_mask, 1] = 1.0 / (1.0 + np.exp(all_win_scores[non_tie_pred_mask]))

    # 归一化
    prob_sums = prob_matrix.sum(axis=1, keepdims=True)
    prob_sums = np.where(prob_sums == 0, 1.0, prob_sums)  # 避免除以0
    prob_matrix = prob_matrix / prob_sums

    # 计算二分类AUC
    binary_aucs = np.zeros(3)
    for i in range(3):
        binary_labels = (all_labels == i).astype(int)
        if len(np.unique(binary_labels)) > 1:
            try:
                binary_aucs[i] = roc_auc_score(binary_labels, prob_matrix[:, i])
            except:
                binary_aucs[i] = np.nan

    # 计算平局召回率（在真实平局样本上的召回率）
    tie_true_mask = (all_labels == 2)
    if tie_true_mask.sum() > 0:
        tie_recall = (all_preds[tie_true_mask] == 2).sum() / tie_true_mask.sum()
    else:
        tie_recall = 0.0

    # 计算平局预测准确率（在预测为平局的样本中，真实标签为平局的比例，即精确率）
    tie_pred_mask = (all_preds == 2)
    if tie_pred_mask.sum() > 0:
        tie_precision = (all_labels[tie_pred_mask] == 2).sum() / tie_pred_mask.sum()
    else:
        tie_precision = 0.0

    # ==================== 最终汇总输出 ====================
    print("\n" + "=" * 80)
    print("训练完成 - 最终评估结果（基于验证集的最佳模型）")
    print("=" * 80)
    print(f"\n【核心指标】")
    print(f"  三分类准确率（Overall Accuracy）: {overall_acc:.4f}")
    print(f"  平局预测准确率（Tie Precision）: {tie_precision:.4f}")
    print(f"  平局预测召回率（Tie Recall）: {tie_recall:.4f}")
    print(f"  胜负预测准确率（Win/Loss Accuracy）: {acc_winlose:.4f}")

    print(f"\n【各类别详细指标】")
    print(f"  A赢准确率: {acc_a:.4f} | 精确率: {a_precision:.4f} | 召回率: {a_recall:.4f} | AUC: {binary_aucs[0]:.4f}")
    print(f"  B赢准确率: {acc_b:.4f} | 精确率: {b_precision:.4f} | 召回率: {b_recall:.4f} | AUC: {binary_aucs[1]:.4f}")
    print(f"  平局准确率: {acc_tie:.4f} | 精确率: {tie_precision:.4f} | 召回率: {tie_recall:.4f} | AUC: {binary_aucs[2]:.4f}")

    print(f"\n【混淆矩阵】")
    print(f"       预测A  预测B  预测平局")
    print(f"真A    {cm[0, 0]:5d}  {cm[0, 1]:5d}  {cm[0, 2]:7d}")
    print(f"真B    {cm[1, 0]:5d}  {cm[1, 1]:5d}  {cm[1, 2]:7d}")
    print(f"真平局  {cm[2, 0]:5d}  {cm[2, 1]:5d}  {cm[2, 2]:7d}")

    print(f"\n【最佳检查点】")
    print(f"  保存路径: {args.output}")
    print(f"  轮次: {checkpoint['epoch']}")
    print(f"  最佳{args.early_stop_metric}: {best_metric:.4f}")
    print(f"  当时胜负准确率: {best_winlose_acc:.4f}")
    print(f"  当时平局准确率: {best_tie_acc:.4f}")

    print("\n" + "=" * 80)



def parse_args() -> argparse.Namespace:
    """解析命令行参数，与原脚本保持一致选项。"""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    default_input = project_root / "dataset" / "train_embeddings.csv"
    default_output = project_root / "mlp_ranker" / "artifacts" / "light_ranker_two_stage.pt"

    parser = argparse.ArgumentParser(description="两阶段（先平局，再胜负）排序模型训练脚本")

    # 数据
    parser.add_argument("--input", type=str, default=str(default_input), help="嵌入CSV路径")
    parser.add_argument("--output", type=str, default=str(default_output), help="模型保存路径")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="验证集占比")
    parser.add_argument("--toy-samples", type=int, default=0, help="Toy模式样本数（0=完整数据）")
    parser.add_argument("--top-k", type=int, default=512, help="按ANOVA选择的Top-K特征维度数")

    # 训练
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="批大小")
    parser.add_argument("--lr", type=float, default=5e-4, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="权重衰减")
    parser.add_argument("--grad-clip", type=float, default=0.5, help="梯度裁剪阈值")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default=None, help="训练设备")
    parser.add_argument("--tie-warmup-epochs", type=int, default=0, help="仅训练TieNet的预热轮数（随后再训练WinnerNet）")

    # 模型
    parser.add_argument("--mlp-hidden", type=int, default=256, help="MLP隐层宽度")
    parser.add_argument("--tie-hidden-factor", type=float, default=1.0, help="TieNet隐层宽度倍数（hidden=mlp_hidden*tie_hidden_factor）")
    parser.add_argument("--use-similarity-features", action="store_true", help="TieNet拼接距离与余弦特征")
    parser.add_argument("--normalize", action="store_true", help="对输入嵌入做L2归一化（推荐）")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout比例")
    parser.add_argument("--tie-small-threshold", type=float, default=0.25, help="白化差分的“小差分”阈值，用于frac_small特征")

    # 方向先验
    parser.add_argument("--use-direction-prior", action="store_true", help="使用训练集估计的方向先验w进行正则化")
    parser.add_argument("--lambda-dir", type=float, default=0.05, help="方向一致性正则权重")

    # 损失权重
    parser.add_argument("--tie-weight", type=float, default=1.0, help="平局头损失权重")
    parser.add_argument("--win-weight", type=float, default=1.0, help="胜负头损失权重")
    parser.add_argument("--class-weighted", action="store_true", help="winner头对A/B使用类权重（按训练集反频率）")
    parser.add_argument("--tie-pos-weight", type=float, default=None, help="BCE正类权重（平局=1的pos_weight）。缺省则按训练集比率自动计算")
    # 平局头增强项
    parser.add_argument("--tie-focal-gamma", type=float, default=1.8, help="Focal-BCE的gamma（建议1.5~2.0）")
    parser.add_argument("--lambda-auc", type=float, default=0.7, help="pairwise AUC替代项的损失权重")
    parser.add_argument("--pairwise-max-pairs", type=int, default=2048, help="pairwise AUC采样的正负对上限")
    parser.add_argument("--lambda-consistency", type=float, default=0.5, help="margin一致性正则权重")
    parser.add_argument("--consistency-alpha", type=float, default=4.0, help="margin一致性中的α（target=exp(-α·margin)）")
    parser.add_argument("--use-pcgrad", action="store_true", help="对TieNet的三项损失使用PCGrad缓解冲突")

    # 推理
    parser.add_argument("--tie-threshold", type=float, default=0.6, help="平局判定概率阈值")
    parser.add_argument("--symmetrize-eval", action="store_true", help="验证时A/B对调集成")
    parser.add_argument("--tune-threshold", action="store_true", help="在验证集上网格搜索最佳tie阈值")
    parser.add_argument("--tie-th-grid-min", type=float, default=0.2, help="阈值搜索下界")
    parser.add_argument("--tie-th-grid-max", type=float, default=0.8, help="阈值搜索上界")
    parser.add_argument("--tie-th-grid-step", type=float, default=0.05, help="阈值搜索步长")
    parser.add_argument("--auto-tie-threshold", type=str, default='rate', choices=['none','rate','acc','macro_f1','binary_f1'], help="自动阈值策略：占比对齐/acc最大/macro-F1最大/二元F1最大")
    parser.add_argument("--print-threshold-suggestion", action="store_true", help="仅打印阈值建议而不强制采用（当auto为none时生效）")
    parser.add_argument("--tie-rate-tolerance", type=float, default=0.08, help="auto采用acc/macro/bin方案时，预测平局占比与真实占比的最大允许偏差；超出则回退占比对齐")

    # 数据增强
    parser.add_argument("--random-swap-p", type=float, default=0.5, help="训练时A/B随机对调概率")
    parser.add_argument("--oversample-tie", action="store_true", help="TieNet训练过采样平局样本")
    parser.add_argument("--oversample-tie-ratio", type=float, default=0.5, help="TieNet训练中目标平局占比（0.0-0.9）")
    parser.add_argument("--near-boundary-sampling", action="store_true", help="TieNet使用近边界优先的重采样策略（取代简单过采样）")
    parser.add_argument("--near-frac", type=float, default=0.3, help="非平局中近边界样本比例（按白化L2升序取前near_frac部分）")
    parser.add_argument("--near-ratio", type=float, default=2.0, help="采样比例(tie:near:far)=1:near_ratio:1")

    # 调度
    parser.add_argument("--lr-scheduler", type=str, default="cosine", choices=["none", "cosine", "plateau"], help="学习率调度策略")
    parser.add_argument("--scheduler-patience", type=int, default=2, help="Plateau调度器耐心轮数")

    # 早停指标
    parser.add_argument("--early-stop-metric", type=str, default="acc", choices=["acc", "auc"], help="保存最佳模型使用的指标")
    # 校准
    parser.add_argument("--calibrate-tie", action="store_true", help="验证时对tie头做温度缩放校准并应用于阈值/推断")
    parser.add_argument("--tie-temperature", type=float, default=1.0, help="平局头温度（>0），当启用校准时会被自动更新")

    # 便捷关闭（默认开启）
    parser.add_argument("--no-normalize", dest="normalize", action="store_false", help="关闭L2归一化")
    parser.add_argument("--no-direction-prior", dest="use_direction_prior", action="store_false", help="关闭方向先验")
    parser.add_argument("--no-symmetrize-eval", dest="symmetrize_eval", action="store_false", help="关闭A/B对调集成")
    parser.add_argument("--no-tune-threshold", dest="tune_threshold", action="store_false", help="关闭阈值网格搜索")
    parser.add_argument("--no-topk", dest="use_topk_features", action="store_false", help="关闭Top-K选择，使用全维")
    parser.add_argument("--no-whitened-diff", dest="use_whitened_diff", action="store_false", help="关闭白化差分相似度特征")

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
        use_similarity_features=True,
        use_whitened_diff=True,
        calibrate_tie=True,
        use_pcgrad=True,
        near_boundary_sampling=True,
    )

    return parser.parse_args()


def main() -> None:
    """命令行入口。"""
    args = parse_args()
    if args.toy_samples and args.toy_samples < 16:
        raise ValueError("toy_samples 至少为 16。")
    run_training(args)


if __name__ == "__main__":
    main()
