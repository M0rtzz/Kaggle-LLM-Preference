"""
基于Batch Top‑K稀疏自编码器（SAE）的平局/非平局划分与特征分析脚本。

功能概述：
- 读取本地CSV（embedding_a/embedding_b + winner列），构造与二分类方案输入同形状的综合向量 v。
  具体为：[v1 - v2, |v1 - v2|, v1 ⊙ v2] 拼接一个相似度标量（默认余弦相似度），得到维度 3D + 1。
- 在 v 上训练一个 K‑Sparse 自编码器（Top‑K 稀疏门控在隐层，逐样本取前 K 激活）。
- 按标签划分平局(2)/非平局(0/1)，收集 SAE 编码后的中间激活 z。
- 统计两个类别各自隐单元的平均激活强度，分别提取 Top‑3 特征索引。
- 统计差异最明显的 Top‑K 特征（效应量与 L1 逻辑回归），输出推荐组合并直接评估判别能力。
- 分别用：
  (1) 平局Top‑3特征，(2) 非平局Top‑3特征，(3) 两者合并特征，进行平局/非平局二分类（8:2切分），输出准确率/AUC/F1等指标。

使用示例：
    python mlp_ranker/sae_classify/sae_tie_split.py \
        --input ../dataset/train_embeddings.csv \
        --hidden-dim 512 --topk 16 --epochs 20 --batch-size 512

快速小样本检查：
    python mlp_ranker/sae_classify/sae_tie_split.py --test --test-rows 512

说明：
- 与 mlp_ranker/train_binary_with_uncertainty.py 的输入“形状”一致：3D+1。
- 其中 +1 的标量我们采用余弦相似度近似（离线、确定性），不依赖已训练的Bilinear参数。
- SAE 仅做重构学习与稀疏约束，不使用标签参与训练；标签仅用于后续分析与评估。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split


# ===============================
# 数据与特征构造
# ===============================

def string_to_embedding(s: str) -> np.ndarray:
    """将空格分隔的向量字符串解析为 numpy 数组。"""
    return np.fromstring(s, sep=' ')


def determine_label(row: pd.Series) -> int:
    """
    根据 winner_model_a/b/tie 列确定标签。
    返回: 0=A赢, 1=B赢, 2=平局
    """
    if row['winner_model_a'] == 1:
        return 0
    elif row['winner_model_b'] == 1:
        return 1
    elif row['winner_tie'] == 1:
        return 2
    else:
        raise ValueError(f"No winner found in row {row['id']}")


def load_embeddings_csv(csv_path: str, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    加载包含 embedding_a/embedding_b 和 winner 列的CSV。

    返回：
        emb_a: [N, D]
        emb_b: [N, D]
        labels: [N] (0/1/2)
        ids: [N]
    """
    df = pd.read_csv(csv_path)

    emb_a = np.stack([string_to_embedding(s) for s in df['embedding_a']])
    emb_b = np.stack([string_to_embedding(s) for s in df['embedding_b']])

    if normalize:
        emb_a = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
        emb_b = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)

    labels = np.array([determine_label(row) for _, row in df.iterrows()])
    ids = df['id'].values

    print(f"[数据] 加载 {len(labels)} 样本，embedding维度 {emb_a.shape[1]}")
    print(f"[数据] 标签分布: A赢={np.sum(labels==0)}, B赢={np.sum(labels==1)}, 平局={np.sum(labels==2)}")
    return emb_a, emb_b, labels, ids


def build_composite_vector(emb_a: np.ndarray, emb_b: np.ndarray, use_cosine_score: bool = True) -> np.ndarray:
    """
    按照 BinaryRanker 的输入形状构造综合向量 v：
    v = [v1-v2, |v1-v2|, v1⊙v2, score]
    其中 score 默认采用余弦相似度，保证维度为 3D+1。
    """
    assert emb_a.shape == emb_b.shape
    v1 = emb_a
    v2 = emb_b
    diff = v1 - v2
    abs_diff = np.abs(diff)
    prod = v1 * v2

    feats = np.concatenate([diff, abs_diff, prod], axis=1)
    if use_cosine_score:
        # 余弦相似度，形状 [N, 1]
        cos = np.sum(v1 * v2, axis=1, keepdims=True)
        v = np.concatenate([feats, cos], axis=1)
    else:
        # 若不使用相似度，占位 0（保持形状一致）
        zeros = np.zeros((v1.shape[0], 1), dtype=feats.dtype)
        v = np.concatenate([feats, zeros], axis=1)
    return v


def standardize_features(x: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对输入特征做标准化（逐维零均值、单位方差）。

    说明：
    - Top‑K SAE 对不同量纲/尺度的特征较敏感，标准化可提升学习到的字典原子可解释性。
    - 返回标准化后的数据以及用于逆变换的均值与标准差。
    """
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    x_std = (x - mean) / std
    return x_std, mean.squeeze(0), std.squeeze(0)


# ===============================
# K‑Sparse SAE 模型
# ===============================

class KSparseSAE(nn.Module):
    """
    K‑Sparse 自编码器：
    - 编码：Linear → ReLU → Top‑K（按样本维度取前K，其余置零）
    - 解码：Linear → 重构输入
    - 训练目标：MSE重构损失 + L1稀疏正则（对激活）
    """

    def __init__(self, input_dim: int, hidden_dim: int, topk: int):
        super().__init__()
        assert 1 <= topk <= hidden_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.topk = topk

        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)

        self.reset_parameters()

    def reset_parameters(self):
        """参数初始化（Xavier）"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _topk_mask(x: torch.Tensor, k: int) -> torch.Tensor:
        """逐样本对隐层激活做Top‑K掩码，保留前K，其余置零。"""
        # x: [B, H]
        if k >= x.size(1):
            return x
        values, indices = torch.topk(x, k=k, dim=1)
        mask = torch.zeros_like(x)
        mask.scatter_(1, indices, 1.0)
        return x * mask

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = F.relu(h)
        h = self._topk_mask(h, self.topk)
        return h

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h


@dataclass
class TrainConfig:
    epochs: int = 120
    batch_size: int = 512
    lr: float = 1e-3
    lr_scheduler: str = 'cosine'
    lr_min: float = 1e-4
    warmup_epochs: int = 5
    warmup_start_factor: float = 0.2
    weight_decay: float = 1e-4
    l1_coef: float = 1e-3
    l1_warmup_epochs: int = 5
    code_ortho_coef: float = 0.0   # 代码去相关惩罚系数（鼓励特征独立）
    dict_ortho_coef: float = 0.0   # 字典正交惩罚系数（W^T W 近似 I）
    normalize_decoder: bool = True # 每步对解码器列做单位化，提升可解释性
    grad_clip_norm: float = 1.0


def train_sae(model: KSparseSAE, data: np.ndarray, device: torch.device, cfg: TrainConfig) -> None:
    """
    训练 K‑Sparse SAE（仅使用重构损失 + L1）。
    """

    def _resolve_lr(epoch_id: int) -> float:
        """根据调度策略返回当前 epoch 应使用的学习率。"""
        if cfg.lr_scheduler != 'cosine':
            return cfg.lr
        if cfg.warmup_epochs > 0 and epoch_id <= cfg.warmup_epochs:
            ratio = epoch_id / max(1, cfg.warmup_epochs)
            start = max(1e-6, cfg.warmup_start_factor)
            return cfg.lr * (start + (1.0 - start) * ratio)
        effective_total = max(1, cfg.epochs - cfg.warmup_epochs)
        progress = (epoch_id - cfg.warmup_epochs) / effective_total
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return cfg.lr_min + (cfg.lr - cfg.lr_min) * cosine

    def _resolve_l1(epoch_id: int) -> float:
        """为 L1 正则系数做热身，避免初期梯度过稀疏。"""
        if cfg.l1_warmup_epochs <= 0:
            return cfg.l1_coef
        ratio = min(1.0, epoch_id / max(1, cfg.l1_warmup_epochs))
        return cfg.l1_coef * ratio

    model.to(device)
    dataset = TensorDataset(torch.from_numpy(data).float())
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    for epoch in range(1, cfg.epochs + 1):
        current_lr = _resolve_lr(epoch)
        current_l1 = _resolve_l1(epoch)
        for group in opt.param_groups:
            group['lr'] = current_lr
        model.train()
        total_loss = 0.0
        total_n = 0
        total_recon = 0.0
        total_l1 = 0.0
        total_code = 0.0
        total_dict = 0.0
        for (x_batch,) in loader:
            x = x_batch.to(device)
            x_hat, h = model(x)

            # 1) 重构损失（MSE）
            recon = F.mse_loss(x_hat, x)

            # 2) 稀疏正则（L1）
            l1 = h.abs().mean()

            # 3) 代码去相关（batch级别的协方差矩阵的非对角项惩罚）
            code_ortho = torch.tensor(0.0, device=device)
            if cfg.code_ortho_coef > 0 and h.size(0) > 1:
                h_c = h - h.mean(dim=0, keepdim=True)
                cov = (h_c.T @ h_c) / (h_c.size(0) - 1.0)
                off_diag = cov - torch.diag(torch.diag(cov))
                code_ortho = (off_diag.pow(2).mean())

            # 4) 字典正交惩罚 W^T W ~ I（提升原子可区分性）
            dict_ortho = torch.tensor(0.0, device=device)
            if cfg.dict_ortho_coef > 0:
                W = model.decoder.weight  # [input_dim, hidden_dim]
                # 列单位化后，W^T W 应接近单位阵
                WT_W = torch.matmul(W.T, W)
                I = torch.eye(WT_W.size(0), device=device)
                dict_ortho = ((WT_W - I).pow(2).mean())

            loss = (
                recon
                + current_l1 * l1
                + cfg.code_ortho_coef * code_ortho
                + cfg.dict_ortho_coef * dict_ortho
            )

            opt.zero_grad()
            loss.backward()
            if cfg.grad_clip_norm > 0:
                clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            opt.step()

            # 可选：每步对解码器列做单位化（防止尺度不确定性，提升可解释性）
            if cfg.normalize_decoder:
                with torch.no_grad():
                    W = model.decoder.weight.data  # [input_dim, hidden_dim]
                    W = F.normalize(W, dim=0)      # 列单位范数
                    model.decoder.weight.data = W

            bs = x.size(0)
            total_loss += loss.item() * bs
            total_n += bs
            total_recon += recon.item() * bs
            total_l1 += l1.item() * bs
            total_code += (float(code_ortho.item()) if cfg.code_ortho_coef > 0 else 0.0) * bs
            total_dict += (float(dict_ortho.item()) if cfg.dict_ortho_coef > 0 else 0.0) * bs

        avg_loss = total_loss / max(1, total_n)
        avg_recon = total_recon / max(1, total_n)
        avg_l1 = total_l1 / max(1, total_n)
        avg_code = total_code / max(1, total_n)
        avg_dict = total_dict / max(1, total_n)
        print(
            f"[SAE] Epoch {epoch}/{cfg.epochs}  Loss={avg_loss:.6f} | "
            f"Recon={avg_recon:.6f}  L1={avg_l1:.6f} (×{current_l1:.2e}) | "
            f"Code={avg_code:.6f} (×{cfg.code_ortho_coef:.2e})  Dict={avg_dict:.6f} (×{cfg.dict_ortho_coef:.2e}) | "
            f"LR={current_lr:.2e}"
        )


def get_sae_codes(model: KSparseSAE, data: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    """
    前向编码，返回隐层激活 z（已Top‑K稀疏）。
    """
    model.eval()
    dataset = TensorDataset(torch.from_numpy(data).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    codes: List[np.ndarray] = []
    with torch.no_grad():
        for (x_batch,) in loader:
            x = x_batch.to(device)
            h = model.encode(x)
            codes.append(h.cpu().numpy())
    return np.concatenate(codes, axis=0)


def _mps_available() -> bool:
    """检查当前 PyTorch 是否支持 MPS 设备。"""
    return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()


def resolve_device(device_arg: str) -> torch.device:
    """
    根据用户输入及硬件可用性自动选择 PyTorch 设备。

    参数：
        device_arg: 命令行参数指定的设备标识（auto/cpu/cuda/mps）
    返回：
        torch.device 对象，用于模型训练与推理。
    """
    if device_arg == 'auto':
        if torch.cuda.is_available():
            print("[设备] 自动检测到 CUDA，可用于训练。")
            return torch.device('cuda')
        if _mps_available():
            print("[设备] 自动检测到 MPS（Apple GPU），可用于训练。")
            return torch.device('mps')
        print("[设备] 未检测到 CUDA/MPS，回退到 CPU。")
        return torch.device('cpu')

    if device_arg == 'cuda':
        if torch.cuda.is_available():
            return torch.device('cuda')
        print("[设备] 指定了 CUDA，但当前环境不可用，自动回退到 CPU。")
        return torch.device('cpu')

    if device_arg == 'mps':
        if _mps_available():
            return torch.device('mps')
        print("[设备] 指定了 MPS，但当前环境不可用，自动回退到 CPU。")
        return torch.device('cpu')

    return torch.device('cpu')


def save_sae_checkpoint(output_path: Path, model: KSparseSAE, cfg: TrainConfig, mean: np.ndarray, std: np.ndarray) -> None:
    """
    保存 SAE 训练产物，包含模型参数、标准化统计量与训练配置。

    参数：
        output_path: 保存文件路径。
        model: 已训练完成的 KSparseSAE 模型。
        cfg: 训练超参数配置。
        mean/std: 特征标准化使用的均值与标准差，后续复用需保持一致。
    """
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        'state_dict': model.state_dict(),
        'train_config': asdict(cfg),
        'model_meta': {
            'input_dim': model.input_dim,
            'hidden_dim': model.hidden_dim,
            'topk': model.topk,
        },
        'feature_mean': mean.astype(np.float32),
        'feature_std': std.astype(np.float32),
    }
    torch.save(payload, str(output_path))
    print(f"[保存] SAE 模型与标准化统计已保存到 {output_path}")


# ===============================
# 特征分析与评估
# ===============================

def select_topk_features_by_mean_activation(codes: np.ndarray, k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据平均激活强度选取Top‑k隐单元。

    返回：
        indices: Top‑k索引（按激活从高到低）
        values: 对应平均激活值
    """
    mean_act = codes.mean(axis=0)  # [H]
    idx = np.argsort(-mean_act)[:k]
    return idx, mean_act[idx]


def feature_effect_size(z_tie: np.ndarray, z_non: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    计算每个隐单元的效应量（Cohen's d）：
        d = (mean_tie - mean_non) / pooled_std
    值越大越能区分平局；负值代表更偏向非平局。
    """
    mean_t = z_tie.mean(axis=0)
    mean_n = z_non.mean(axis=0)
    var_t = z_tie.var(axis=0, ddof=1) if z_tie.shape[0] > 1 else np.zeros_like(mean_t)
    var_n = z_non.var(axis=0, ddof=1) if z_non.shape[0] > 1 else np.zeros_like(mean_n)
    nt = max(1, z_tie.shape[0])
    nn = max(1, z_non.shape[0])
    pooled = np.sqrt(((nt - 1) * var_t + (nn - 1) * var_n) / max(1, (nt + nn - 2)) + eps)
    d = (mean_t - mean_n) / pooled
    return d


def rank_features_by_logistic_l1(z: np.ndarray, y: np.ndarray, C: float = 0.1, max_iter: int = 300) -> np.ndarray:
    """
    使用 L1 正则的逻辑回归在 z 上拟合 tie(1)/non‑tie(0)，返回按 |coef| 排序的特征索引。
    """
    try:
        clf = LogisticRegression(penalty='l1', C=C, solver='liblinear', class_weight='balanced', max_iter=max_iter)
        clf.fit(z, y)
        coef = np.abs(clf.coef_.reshape(-1))
        order = np.argsort(-coef)
        return order
    except Exception:
        # 退化兜底：按均值差排序
        diff = np.abs(z[y == 1].mean(axis=0) - z[y == 0].mean(axis=0))
        return np.argsort(-diff)


def dictionary_block_energy(decoder_weight: torch.Tensor, input_dim: int) -> Dict[int, Dict[str, float]]:
    """
    统计每个隐单元对应字典原子在四个子块上的能量占比：
      - diff (0:D)，abs (D:2D)，prod (2D:3D)，score (最后1维)
    返回：{j: {block: ratio, ...}}
    """
    W = decoder_weight.detach().cpu().numpy()  # [input_dim, hidden_dim]
    D = (input_dim - 1) // 3
    res: Dict[int, Dict[str, float]] = {}
    for j in range(W.shape[1]):
        wj = W[:, j]
        e_diff = float(np.sum(wj[0:D] ** 2))
        e_abs = float(np.sum(wj[D:2 * D] ** 2))
        e_prod = float(np.sum(wj[2 * D:3 * D] ** 2))
        e_score = float((wj[-1]) ** 2)
        s = e_diff + e_abs + e_prod + e_score + 1e-12
        res[j] = {
            'diff': e_diff / s,
            'abs': e_abs / s,
            'prod': e_prod / s,
            'score': e_score / s,
        }
    return res


def evaluate_binary_classification(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> dict:
    """
    用 LogisticRegression 对二分类（tie vs non‑tie）做 8:2 划分评估。

    返回：metrics 字典（acc/auc/f1/precision/recall/cm）。
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # 若特征全零/常数，逻辑回归可能报错；加上微小噪声稳定性
    eps = 1e-8
    X_train = X_train + eps * np.random.randn(*X_train.shape)
    X_test = X_test + eps * np.random.randn(*X_test.shape)

    clf = LogisticRegression(max_iter=200, class_weight='balanced', solver='liblinear')
    clf.fit(X_train, y_train)

    prob = clf.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)

    metrics = {
        'acc': accuracy_score(y_test, pred),
        'auc': roc_auc_score(y_test, prob) if len(np.unique(y_test)) == 2 else 0.0,
        'f1': f1_score(y_test, pred, zero_division=0),
        'precision': precision_score(y_test, pred, zero_division=0),
        'recall': recall_score(y_test, pred, zero_division=0),
        'cm': confusion_matrix(y_test, pred, labels=[0, 1]),
    }
    return metrics


def print_binary_metrics(title: str, m: dict) -> None:
    """打印二分类评估指标。"""
    print(f"\n[{title}] 二分类（tie=1, non‑tie=0）")
    print(f"  Acc   : {m['acc']:.4f}")
    print(f"  AUC   : {m['auc']:.4f}")
    print(f"  F1    : {m['f1']:.4f}")
    print(f"  Prec  : {m['precision']:.4f}")
    print(f"  Recall: {m['recall']:.4f}")
    print(f"  CM    :\n{m['cm']}")


# ===============================
# 主流程
# ===============================

def main():
    parser = argparse.ArgumentParser(description="使用SAE对平局/非平局进行划分与分析")

    # 数据
    parser.add_argument('--input', type=str, default=None, help='输入CSV路径；默认自动解析为仓库根目录下 dataset/train_embeddings.csv')
    parser.add_argument('--normalize', action='store_true', default=True, help='是否对输入embedding做L2归一化')
    parser.add_argument('--test', action='store_true', default=False, help='是否启用小样本测试模式')
    parser.add_argument('--test-rows', type=int, default=512, help='小样本测试行数')

    # SAE
    parser.add_argument('--hidden-dim', type=int, default=512, help='SAE隐层维度')
    parser.add_argument('--topk', type=int, default=16, help='Top‑K稀疏门控的K')
    parser.add_argument('--epochs', type=int, default=120, help='SAE训练轮数')
    parser.add_argument('--batch-size', type=int, default=512, help='SAE批量大小')
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--lr-min', type=float, default=1e-4, help='余弦退火的最小学习率')
    parser.add_argument('--lr-scheduler', type=str, default='cosine', choices=['none', 'cosine'], help='学习率调度策略')
    parser.add_argument('--warmup-epochs', type=int, default=5, help='学习率热身轮数')
    parser.add_argument('--warmup-start-factor', type=float, default=0.2, help='热身初始比例（乘以基础学习率）')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--l1-coef', type=float, default=1e-3, help='L1稀疏正则系数')
    parser.add_argument('--l1-warmup-epochs', type=int, default=5, help='L1正则热身轮数，可缓解初期梯度过稀疏')

    # SAE 解释性增强项
    parser.add_argument('--code-ortho-coef', type=float, default=1e-3, help='代码去相关惩罚系数（协方差非对角项）')
    parser.add_argument('--dict-ortho-coef', type=float, default=1e-4, help='字典正交惩罚系数（W^T W ~ I）')
    parser.add_argument('--no-normalize-decoder', action='store_true', help='关闭解码器列单位化（默认开启）')
    parser.add_argument('--grad-clip-norm', type=float, default=1.0, help='梯度裁剪的最大范数，0 表示禁用')

    # 分析与导出
    parser.add_argument('--export-csv', type=str, default=None, help='可选：将Top特征统计导出为CSV')
    parser.add_argument('--topn', type=int, default=10, help='输出前N个区分性最强的特征（按效应量/逻辑回归L1）')
    parser.add_argument('--eval-topk', type=int, default=3, help='评估推荐特征时使用的Top-K大小')

    # 设备
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'], help='训练设备选择，auto 会自动检测 CUDA/MPS')
    parser.add_argument('--model-output', type=str, default=None, help='训练结束后保存SAE模型与标准化统计的路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')

    args = parser.parse_args()

    # 随机性控制
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    print(f"[设备] 本次训练使用 {device.type.upper()} 设备。")

    # 解析输入路径（相对于脚本文件位置，而非当前工作目录）
    file_dir = Path(__file__).resolve().parent
    default_csv = (file_dir / '../../dataset/train_embeddings.csv').resolve()
    csv_path = Path(args.input).expanduser().resolve() if args.input else default_csv

    if not csv_path.exists():
        raise FileNotFoundError(
            f"未找到输入CSV: {csv_path}\n"
            f"请先生成嵌入文件，或显式传入 --input。\n"
            f"示例：\n"
            f"  1) 生成全部嵌入：python process_embeddings.py --input dataset/train.csv --output dataset/train_embeddings.csv\n"
            f"  2) 小样本检查：python process_embeddings.py --test --test-rows 3\n"
            f"  3) 显式指定路径：python mlp_ranker/sae_classify/sae_tie_split.py --input dataset/train_embeddings.csv"
        )

    # 加载数据并构造 v
    emb_a, emb_b, labels, ids = load_embeddings_csv(str(csv_path), normalize=args.normalize)

    if args.test:
        n = min(args.test_rows, emb_a.shape[0])
        emb_a = emb_a[:n]
        emb_b = emb_b[:n]
        labels = labels[:n]
        ids = ids[:n]
        print(f"[测试模式] 仅使用前 {n} 条样本")

    v = build_composite_vector(emb_a, emb_b, use_cosine_score=True)
    # 标准化以提升训练稳定性与原子可解释性
    v_std, v_mean, v_std_scale = standardize_features(v)
    input_dim = v_std.shape[1]
    print(f"[特征] 综合向量 v 形状: {v.shape}（应为 3D+1）")
    print(f"[特征] 标准化后 v_std 形状: {v_std.shape}")

    # SAE 训练
    sae = KSparseSAE(input_dim=input_dim, hidden_dim=args.hidden_dim, topk=args.topk)
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_scheduler=args.lr_scheduler,
        lr_min=args.lr_min,
        warmup_epochs=args.warmup_epochs,
        warmup_start_factor=args.warmup_start_factor,
        weight_decay=args.weight_decay,
        l1_coef=args.l1_coef,
        l1_warmup_epochs=args.l1_warmup_epochs,
        code_ortho_coef=args.code_ortho_coef,
        dict_ortho_coef=args.dict_ortho_coef,
        normalize_decoder=not args.no_normalize_decoder,
        grad_clip_norm=args.grad_clip_norm,
    )
    train_sae(sae, v_std, device, cfg)

    model_output_path = (
        Path(args.model_output).expanduser()
        if args.model_output
        else (file_dir.parent / 'artifacts/sae_tie_split.pt')
    )
    if args.test and args.model_output is None:
        model_output_path = model_output_path.with_name('sae_tie_split_test.pt')
    save_sae_checkpoint(model_output_path, sae, cfg, v_mean, v_std_scale)

    # SAE 编码
    z = get_sae_codes(sae, v_std, device)
    print(f"[编码] 获得隐层激活 z 形状: {z.shape}")

    # 按标签划分
    tie_mask = (labels == 2)
    non_mask = ~tie_mask
    z_tie = z[tie_mask]
    z_non = z[non_mask]
    print(f"[划分] tie: {z_tie.shape[0]}  | non‑tie: {z_non.shape[0]}")

    # 提取Top‑3激活特征（各自类内平均激活最高）
    tie_idx, tie_vals = select_topk_features_by_mean_activation(z_tie, k=3) if z_tie.shape[0] > 0 else (np.array([], dtype=int), np.array([]))
    non_idx, non_vals = select_topk_features_by_mean_activation(z_non, k=3) if z_non.shape[0] > 0 else (np.array([], dtype=int), np.array([]))

    print("\n[特征] 平局类 Top‑3 隐单元 (index, mean_activation):")
    for i, vmean in zip(tie_idx, tie_vals):
        print(f"  #{int(i)} \t {float(vmean):.6f}")

    print("\n[特征] 非平局类 Top‑3 隐单元 (index, mean_activation):")
    for i, vmean in zip(non_idx, non_vals):
        print(f"  #{int(i)} \t {float(vmean):.6f}")

    # ========== 额外：区分性排序与字典原子解读 ==========
    # 按效应量（Cohen's d）排序、按L1逻辑回归排序
    d = feature_effect_size(z_tie, z_non)
    order_effect = np.argsort(-np.abs(d))[:args.topn]

    y_binary = (labels == 2).astype(int)
    order_l1 = rank_features_by_logistic_l1(z, y_binary, C=0.1)[:args.topn]

    print("\n[排序] 按效应量 |d| Top 特征索引与符号（正=偏向平局，负=偏向非平局）：")
    print("  idx : d")
    for j in order_effect:
        print(f"  {int(j):4d} : {float(d[j]):+.4f}")

    print("\n[排序] 按逻辑回归(L1) |coef| Top 特征索引：")
    print("  ", order_l1.tolist())

    eval_topk = max(1, args.eval_topk)
    effect_top = order_effect[:min(eval_topk, order_effect.size)]
    l1_top = order_l1[:min(eval_topk, order_l1.size)]

    print(f"\n[推荐] 效应量 Top-{effect_top.size}: {effect_top.tolist()}")
    print(f"[推荐] 逻辑回归(L1) Top-{l1_top.size}: {l1_top.tolist()}")

    combo_top = np.unique(np.concatenate([effect_top, l1_top])) if (effect_top.size + l1_top.size) > 0 else np.array([], dtype=int)

    # 字典原子在子块的能量占比，帮助理解特征“关注的是哪一类输入子块”
    block_energy = dictionary_block_energy(sae.decoder.weight, input_dim)
    def _fmt_block(j: int) -> str:
        be = block_energy[j]
        return f"diff={be['diff']:.2f}, abs={be['abs']:.2f}, prod={be['prod']:.2f}, score={be['score']:.2f}"

    print("\n[解释] 按效应量Top特征的字典原子子块能量占比：")
    for j in order_effect[:min(5, len(order_effect))]:
        print(f"  #{int(j)} -> {_fmt_block(int(j))}")

    # 可选导出CSV（包含均值/密度/效应量/子块能量）
    if args.export_csv is not None:
        # 统计密度（激活非零比例）与均值
        def density_mean(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            den = (arr > 0).mean(axis=0)
            mea = arr.mean(axis=0)
            return den, mea
        den_t, mea_t = density_mean(z_tie)
        den_n, mea_n = density_mean(z_non)

        rows = []
        for j in range(z.shape[1]):
            be = block_energy[j]
            rows.append({
                'feature': j,
                'density_tie': float(den_t[j]) if z_tie.shape[0] > 0 else 0.0,
                'density_non': float(den_n[j]) if z_non.shape[0] > 0 else 0.0,
                'mean_tie': float(mea_t[j]) if z_tie.shape[0] > 0 else 0.0,
                'mean_non': float(mea_n[j]) if z_non.shape[0] > 0 else 0.0,
                'effect_size_d': float(d[j]),
                'block_diff': be['diff'],
                'block_abs': be['abs'],
                'block_prod': be['prod'],
                'block_score': be['score'],
            })
        pd.DataFrame(rows).to_csv(args.export_csv, index=False)
        print(f"\n[导出] 特征统计已保存到: {args.export_csv}")

    # ========== 三组二分类评估 ==========
    y_binary = (labels == 2).astype(int)  # tie=1, non‑tie=0

    # 0) 推荐特征评估（效应量Top-K / L1 Top-K / 合并）
    if effect_top.size > 0:
        X_eff = z[:, effect_top]
        m_eff = evaluate_binary_classification(X_eff, y_binary)
        print_binary_metrics(f"使用效应量Top-{effect_top.size}", m_eff)
    else:
        print(f"\n[使用效应量Top-{eval_topk}] 无可用特征，跳过评估。")

    if l1_top.size > 0:
        X_l1 = z[:, l1_top]
        m_l1 = evaluate_binary_classification(X_l1, y_binary)
        print_binary_metrics(f"使用L1 Top-{l1_top.size}", m_l1)
    else:
        print(f"\n[使用L1 Top-{eval_topk}] 无可用特征，跳过评估。")

    if combo_top.size > 0:
        X_combo = z[:, combo_top]
        m_combo = evaluate_binary_classification(X_combo, y_binary)
        print_binary_metrics(f"使用效应量+L1 Top-{combo_top.size}", m_combo)
    else:
        print("\n[使用效应量+L1组合] 无可用特征，跳过评估。")

    # 1) 仅平局Top‑3
    if tie_idx.size > 0:
        X1 = z[:, tie_idx]
        m1 = evaluate_binary_classification(X1, y_binary)
        print_binary_metrics("使用平局Top‑3", m1)
    else:
        print("\n[使用平局Top‑3] 无平局样本或无法提取特征，跳过评估。")

    # 2) 仅非平局Top‑3
    if non_idx.size > 0:
        X2 = z[:, non_idx]
        m2 = evaluate_binary_classification(X2, y_binary)
        print_binary_metrics("使用非平局Top‑3", m2)
    else:
        print("\n[使用非平局Top‑3] 无非平局样本或无法提取特征，跳过评估。")

    # 3) 合并（去重）
    merged_idx = np.unique(np.concatenate([tie_idx, non_idx])) if (tie_idx.size + non_idx.size) > 0 else np.array([], dtype=int)
    if merged_idx.size > 0:
        X3 = z[:, merged_idx]
        m3 = evaluate_binary_classification(X3, y_binary)
        print_binary_metrics("使用平局Top‑3 + 非平局Top‑3", m3)
    else:
        print("\n[使用合并特征] 无可用特征，跳过评估。")


if __name__ == '__main__':
    main()
