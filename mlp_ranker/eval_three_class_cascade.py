"""
级联三分类推理脚本（不训练）：

思路：
- 第一步（平局判定）：加载 `sae_linear_classifier.py` 训练好的线性分类器（.npz），
  使用同一套 SAE 标准化与编码，将样本判定为「平局/非平局」。
- 第二步（胜负判定）：对第一步中预测为非平局的样本，加载 `explore/train_binary_no_tie.py`
  训练好的无平局二分类模型（.pt），判定 A 赢或 B 赢。
- 最终将三类标签合并：0=A赢，1=B赢，2=平局，并在指定数据集上评估准确率与混淆矩阵。

使用示例：
    python mlp_ranker/eval_three_class_cascade.py \
        --input dataset/train_embeddings.csv \
        --sae-checkpoint mlp_ranker/artifacts/sae_tie_split.pt \
        --tie-linear mlp_ranker/artifacts/sae_linear_classifier_latest.npz \
        --winner-model mlp_ranker/artifacts/binary_no_tie_model.pt

说明：
- 该脚本完全离线运行，仅使用本地模型与数据。
- 不进行任何再训练，仅加载已存在的模型文件。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

# 确保脚本以绝对路径执行时也能定位到项目根目录（支持 `from mlp_ranker import ...`）
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 项目内导入（均为本地模块，不依赖网络）
from mlp_ranker.explore.train_binary_with_uncertainty import (
    BinaryRanker,
    load_embeddings_csv,
)
from mlp_ranker.sae_classify.sae_linear_classifier import (
    load_sae_checkpoint,
    apply_standardization,
    load_linear_classifier_artifact,
)
from mlp_ranker.sae_classify.sae_tie_split import (
    build_composite_vector,
    get_sae_codes,
    resolve_device,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="级联三分类推理与评估（无需训练）")
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/train_embeddings.csv",
        help="输入嵌入CSV路径",
    )
    parser.add_argument(
        "--sae-checkpoint",
        type=str,
        default="mlp_ranker/artifacts/sae_tie_split.pt",
        help="SAE检查点路径（用于平局线性分类器的特征编码）",
    )
    parser.add_argument(
        "--tie-linear",
        type=str,
        default="mlp_ranker/artifacts/sae_linear_classifier_latest.npz",
        help="平局线性分类器的 .npz 路径",
    )
    parser.add_argument(
        "--winner-model",
        type=str,
        default="mlp_ranker/artifacts/binary_no_tie_model.pt",
        help="无平局胜负模型的 .pt 路径（仅用于非平局样本）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="计算设备（仅影响SAE编码与winner模型推理）",
    )
    parser.add_argument(
        "--override-tie-threshold",
        type=float,
        default=None,
        help="可选：覆盖线性分类器自带阈值，设为概率阈值t（预测t及以上为平局）",
    )
    return parser.parse_args()


def predict_tie_labels(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    sae_ckpt: Path,
    tie_linear_npz: Path,
    device: torch.device,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    使用SAE+线性分类器进行平局二分类预测。

    输入：
        emb_a/emb_b: 原始嵌入矩阵（已或未归一化均可，此处后续统一按SAE流程处理）。
        sae_ckpt: SAE检查点路径。
        tie_linear_npz: 线性分类器参数文件。
        device: 计算设备。
    输出：
        tie_pred: [N] 0/1（二分类，1=预测平局）。
        thr: 使用的概率阈值。
        tie_prob: [N] 预测为平局的概率（线性模型输出的正类概率）。
    复杂度：
        - SAE编码 O(N × D × K)（取决于实现），线性分类 O(N × d_sel)。
    """
    # 加载线性分类器以及其使用的特征索引与训练指标（含threshold）
    tie_pipe, feature_idx, metrics = load_linear_classifier_artifact(tie_linear_npz)
    thr = float(metrics.get("threshold", 0.5))

    # 加载SAE，并按与训练一致的流程得到编码z
    sae, feat_mean, feat_std = load_sae_checkpoint(sae_ckpt, device)
    v = build_composite_vector(emb_a, emb_b, use_cosine_score=True)
    v_std = apply_standardization(v, feat_mean, feat_std)
    z = get_sae_codes(sae, v_std, device)

    # 取出被选中特征并做概率预测
    X = z[:, feature_idx]
    tie_prob = tie_pipe.predict_proba(X)[:, 1]
    tie_pred = (tie_prob >= thr).astype(np.int64)
    return tie_pred, thr, tie_prob


def predict_winner_labels(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    winner_pt: Path,
    device: torch.device,
) -> np.ndarray:
    """
    使用无平局二分类模型预测 A/B 胜者。

    输入：
        emb_a/emb_b: 原始嵌入矩阵（BinaryRanker 内部会进行 L2 归一化）。
        winner_pt: `.pt` 参数文件路径（对应 BinaryRanker.state_dict()）。
        device: 计算设备。
    输出：
        win_pred: [N] 0/1（0=A赢，1=B赢）。
    假设与注意：
        - 模型结构与训练时默认配置一致（low_rank=64, mlp_hidden=256, dropout=0.3）。
        - 输入维度从emb_a.shape[1]自动推断。
    """
    input_dim = int(emb_a.shape[1])
    model = BinaryRanker(input_dim=input_dim)
    model.load_state_dict(torch.load(str(winner_pt), map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        v1 = torch.from_numpy(emb_a).float().to(device)
        v2 = torch.from_numpy(emb_b).float().to(device)
        # 说明：BinaryRanker 在 mlp_ranker/explore/train_binary_no_tie.py 的训练中，
        # 使用标签编码 A=0, B=1，因此其 sigmoid(logit) 在该权重下可理解为 P(B wins)。
        prob = model.predict_proba(v1, v2).squeeze(1)  # [N]
        # 概率>=0.5 预测 B(1)，否则 A(0)
        win_pred = (prob >= 0.5).long()
    return win_pred.cpu().numpy()


def main() -> None:
    args = parse_args()

    # 路径解析
    csv_path = Path(args.input).expanduser().resolve()
    sae_ckpt = Path(args.sae_checkpoint).expanduser().resolve()
    tie_npz = Path(args.tie_linear).expanduser().resolve()
    win_pt = Path(args.winner_model).expanduser().resolve()

    # 设备解析（遵循SAE与BinaryRanker的实现）
    device = resolve_device(args.device)
    print(f"[设备] 使用 {device.type.upper()} 进行推理")

    # 加载数据（保持与现有工具一致的解析与归一化）
    emb_a, emb_b, labels, ids = load_embeddings_csv(str(csv_path), normalize=True)

    # 1) 平局判定
    tie_pred, default_thr, tie_prob = predict_tie_labels(
        emb_a, emb_b, sae_ckpt, tie_npz, device
    )
    thr_used = float(args.override_tie_threshold) if args.override_tie_threshold is not None else float(default_thr)
    if args.override_tie_threshold is not None:
        # 重新应用用户阈值
        tie_pred = (tie_prob >= thr_used).astype(np.int64)
    print(f"[平局] 使用阈值 threshold={thr_used:.3f}，预测平局占比={tie_pred.mean():.2%}")

    # 2) 胜负判定（仅在非平局样本上进行）
    non_tie_mask = (tie_pred == 0)
    win_pred = np.zeros_like(tie_pred)
    if non_tie_mask.any():
        win_pred_sub = predict_winner_labels(
            emb_a[non_tie_mask], emb_b[non_tie_mask], win_pt, device
        )
        win_pred[non_tie_mask] = win_pred_sub
    # tie置为2
    final_pred = win_pred.copy()
    final_pred[tie_pred == 1] = 2

    # 三分类评估
    acc = accuracy_score(labels, final_pred)
    cm = confusion_matrix(labels, final_pred, labels=[0, 1, 2])

    print("\n[评估] 级联三分类")
    print(f"  样本数: {len(labels)}")
    print(f"  准确率: {acc:.4f}")
    print("  混淆矩阵 [行=真, 列=预测] (0=A,1=B,2=TIE):")
    print(cm)


if __name__ == "__main__":
    main()
