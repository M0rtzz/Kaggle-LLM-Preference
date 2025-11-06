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
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, auc
)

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


def calculate_multiclass_auc(labels, predictions_proba, n_classes=3):
    """
    计算多类别AUC分数（macro、micro、weighted）

    参数:
        labels: 真实标签 [N]
        predictions_proba: 预测概率矩阵 [N, n_classes]
        n_classes: 类别数量

    返回:
        dict: 包含macro、micro、weighted AUC的字典
    """
    from sklearn.preprocessing import label_binarize

    # 将标签二值化
    y_bin = label_binarize(labels, classes=list(range(n_classes)))

    # 计算macro AUC (每个类别独立计算AUC，然后取平均)
    macro_auc = roc_auc_score(y_bin, predictions_proba, average='macro', multi_class='ovr')

    # 计算micro AUC (所有样本一起计算，不考虑类别不平衡)
    micro_auc = roc_auc_score(y_bin, predictions_proba, average='micro', multi_class='ovr')

    # 计算weighted AUC (按类别样本数加权平均)
    weighted_auc = roc_auc_score(y_bin, predictions_proba, average='weighted', multi_class='ovr')

    # 计算每个类别的AUC
    class_aucs = []
    for i in range(n_classes):
        if len(np.unique(y_bin[:, i])) > 1:  # 确保有正负样本
            class_auc = roc_auc_score(y_bin[:, i], predictions_proba[:, i])
            class_aucs.append(class_auc)
        else:
            class_aucs.append(0.0)

    return {
        'macro_auc': macro_auc,
        'micro_auc': micro_auc,
        'weighted_auc': weighted_auc,
        'class_aucs': class_aucs  # [A_wins_auc, B_wins_auc, Tie_auc]
    }


def calculate_per_class_accuracy(labels, predictions, n_classes=3):
    """
    计算各类别的准确率（都用二分类方式，在所有样本上计算）
    - A赢准确率：二分类准确率（是否为A赢）
    - B赢准确率：二分类准确率（是否为B赢）
    - 平局准确率：二分类准确率（是否为平局）

    参数:
        labels: 真实标签 [N] (0=A赢, 1=B赢, 2=平局)
        predictions: 预测标签 [N]
        n_classes: 类别数

    返回:
        per_class_acc: 各类别准确率 [acc_a, acc_b, acc_tie_binary]
    """
    per_class_acc = np.zeros(n_classes)

    # A赢准确率：二分类准确率（是否为A赢）
    a_binary_true = (labels == 0).astype(int)
    a_binary_pred = (predictions == 0).astype(int)
    per_class_acc[0] = np.sum(a_binary_true == a_binary_pred) / len(labels)

    # B赢准确率：二分类准确率（是否为B赢）
    b_binary_true = (labels == 1).astype(int)
    b_binary_pred = (predictions == 1).astype(int)
    per_class_acc[1] = np.sum(b_binary_true == b_binary_pred) / len(labels)

    # 平局准确率：二分类准确率（是否为平局），使用所有样本
    tie_binary_true = (labels == 2).astype(int)
    tie_binary_pred = (predictions == 2).astype(int)
    per_class_acc[2] = np.sum(tie_binary_true == tie_binary_pred) / len(labels)

    return per_class_acc


def calculate_binary_auc_per_class(labels, prob_matrix, n_classes=3):
    """
    为每个类别计算二分类AUC（该类别 vs 其他类别）

    参数:
        labels: 真实标签 [N]
        prob_matrix: 预测概率矩阵 [N, n_classes]
        n_classes: 类别数

    返回:
        binary_aucs: 每个类别的二分类AUC
    """
    binary_aucs = np.zeros(n_classes)

    for i in range(n_classes):
        binary_labels = (labels == i).astype(int)
        if len(np.unique(binary_labels)) > 1:  # 确保有正负样本
            try:
                binary_aucs[i] = roc_auc_score(binary_labels, prob_matrix[:, i])
            except Exception:
                binary_aucs[i] = 0.0
        else:
            binary_aucs[i] = 0.0

    return binary_aucs


def evaluate_detailed_metrics(labels, final_pred, tie_prob, tie_pred, win_pred, cm, thr_used):
    """
    详细的级联三分类评估，包含各类统计指标和解读

    参数:
        labels: 真实标签 [N] (0=A赢, 1=B赢, 2=平局)
        final_pred: 最终预测标签 [N]
        tie_prob: 平局概率 [N]
        tie_pred: 平局预测结果 [N] (0=非平局, 1=平局)
        win_pred: 胜负预测结果 [N] (0=A赢, 1=B赢)
        cm: 混淆矩阵 [3,3]
    """
    print("\n" + "="*80)
    print("级联三分类系统详细评估报告")
    print("="*80)

    # 1. 基础指标
    overall_acc = accuracy_score(labels, final_pred)
    print(f"\n📊 整体性能指标:")
    print(f"  总样本数: {len(labels):,}")
    print(f"  整体准确率 (Overall Accuracy): {overall_acc:.4f} ({overall_acc*100:.2f}%)")

    # 2. 各类别详细指标
    print(f"\n🎯 各类别性能详情:")

    per_class_acc = calculate_per_class_accuracy(labels, final_pred)

    # 计算各类别的二分类精确率和召回率
    # A赢
    a_binary_true = (labels == 0).astype(int)
    a_binary_pred = (final_pred == 0).astype(int)
    a_tp = ((a_binary_true == 1) & (a_binary_pred == 1)).sum()
    a_fp = ((a_binary_true == 0) & (a_binary_pred == 1)).sum()
    a_fn = ((a_binary_true == 1) & (a_binary_pred == 0)).sum()
    a_precision = a_tp / max(a_tp + a_fp, 1)
    a_recall = a_tp / max(a_tp + a_fn, 1)
    a_f1 = 2 * a_precision * a_recall / max(a_precision + a_recall, 1e-8)

    # B赢
    b_binary_true = (labels == 1).astype(int)
    b_binary_pred = (final_pred == 1).astype(int)
    b_tp = ((b_binary_true == 1) & (b_binary_pred == 1)).sum()
    b_fp = ((b_binary_true == 0) & (b_binary_pred == 1)).sum()
    b_fn = ((b_binary_true == 1) & (b_binary_pred == 0)).sum()
    b_precision = b_tp / max(b_tp + b_fp, 1)
    b_recall = b_tp / max(b_tp + b_fn, 1)
    b_f1 = 2 * b_precision * b_recall / max(b_precision + b_recall, 1e-8)

    class_names = ['A赢', 'B赢', '平局']

    # A赢
    print(f"  A赢:")
    print(f"    准确率 (Accuracy): {per_class_acc[0]:.4f}")
    print(f"    精确率 (Precision): {a_precision:.4f}")
    print(f"    召回率 (Recall): {a_recall:.4f}")
    print(f"    F1分数: {a_f1:.4f}")
    print(f"    支持样本数: {np.sum(labels == 0):,}")

    # B赢
    print(f"  B赢:")
    print(f"    准确率 (Accuracy): {per_class_acc[1]:.4f}")
    print(f"    精确率 (Precision): {b_precision:.4f}")
    print(f"    召回率 (Recall): {b_recall:.4f}")
    print(f"    F1分数: {b_f1:.4f}")
    print(f"    支持样本数: {np.sum(labels == 1):,}")

    # 平局（二分类方式）
    tie_true = (labels == 2)
    tie_pred = (final_pred == 2)
    tie_tp = (tie_true & tie_pred).sum()
    tie_fn = (tie_true & ~tie_pred).sum()
    tie_fp = (~tie_true & tie_pred).sum()

    if (tie_tp + tie_fn) > 0:
        tie_recall = tie_tp / (tie_tp + tie_fn)
    else:
        tie_recall = 0.0

    if (tie_tp + tie_fp) > 0:
        tie_precision = tie_tp / (tie_tp + tie_fp)
    else:
        tie_precision = 0.0

    print(f"  平局 (二分类：是否平局):")
    print(f"    准确率 (Accuracy): {per_class_acc[2]:.4f}")
    print(f"    精确率 (Precision): {tie_precision:.4f}")
    print(f"    召回率 (Recall): {tie_recall:.4f}")
    print(f"    F1分数: {2 * tie_precision * tie_recall / (tie_precision + tie_recall + 1e-8):.4f}")
    print(f"    支持样本数: {np.sum(labels == 2):,}")

    # 3. 平均指标（基于二分类指标的平均）
    print(f"\n📈 平均指标:")
    macro_precision = (a_precision + b_precision + tie_precision) / 3.0
    macro_recall = (a_recall + b_recall + tie_recall) / 3.0
    tie_f1 = 2 * tie_precision * tie_recall / (tie_precision + tie_recall + 1e-8)
    macro_f1 = (a_f1 + b_f1 + tie_f1) / 3.0
    print(f"  Macro Precision: {macro_precision:.4f}")
    print(f"  Macro Recall: {macro_recall:.4f}")
    print(f"  Macro F1: {macro_f1:.4f}")

    a_support = np.sum(labels == 0)
    b_support = np.sum(labels == 1)
    tie_support = np.sum(labels == 2)
    total = a_support + b_support + tie_support

    weighted_precision = (a_precision * a_support + b_precision * b_support + tie_precision * tie_support) / max(total, 1)
    weighted_recall = (a_recall * a_support + b_recall * b_support + tie_recall * tie_support) / max(total, 1)
    weighted_f1 = (a_f1 * a_support + b_f1 * b_support + tie_f1 * tie_support) / max(total, 1)
    print(f"  Weighted Precision: {weighted_precision:.4f}")
    print(f"  Weighted Recall: {weighted_recall:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")

    # 4. 构建概率矩阵用于AUC计算
    print(f"\n📊 AUC分数:")

    # 构造三分类概率矩阵
    n_samples = len(labels)
    prob_matrix = np.zeros((n_samples, 3))

    # 平局概率
    prob_matrix[:, 2] = tie_prob

    # A/B赢概率 (对非平局样本分配概率)
    non_tie_mask = (tie_pred == 0)
    if non_tie_mask.any():
        # 对于非平局样本，A赢概率 = 1 - win_pred, B赢概率 = win_pred
        prob_matrix[non_tie_mask, 0] = 1 - win_pred[non_tie_mask]  # A赢概率
        prob_matrix[non_tie_mask, 1] = win_pred[non_tie_mask]      # B赢概率

    # 归一化概率矩阵
    prob_matrix = prob_matrix / prob_matrix.sum(axis=1, keepdims=True)

    # 计算多类别AUC和二分类AUC
    auc_results = calculate_multiclass_auc(labels, prob_matrix)
    binary_aucs = calculate_binary_auc_per_class(labels, prob_matrix)

    print(f"  多分类AUC:")
    print(f"    Macro AUC (一对多): {auc_results['macro_auc']:.4f}")
    print(f"    Micro AUC (一对多): {auc_results['micro_auc']:.4f}")
    print(f"    Weighted AUC (一对多): {auc_results['weighted_auc']:.4f}")

    print(f"  各类别AUC (二分类：该类 vs 其他):")
    for i, name in enumerate(class_names):
        print(f"    {name}: {binary_aucs[i]:.4f}")

    # 5. 混淆矩阵分析
    print(f"\n🔍 混淆矩阵分析:")
    print("  格式: [行=真实, 列=预测] (0=A赢, 1=B赢, 2=平局)")
    print("  " + "-"*40)
    print("  预测→  A赢    B赢    平局    真实总数")
    for i in range(3):
        print(f"  {class_names[i]:<4}  {cm[i,0]:>5}  {cm[i,1]:>5}  {cm[i,2]:>5}  {cm[i].sum():>8}")
    print("  " + "-"*40)
    print(f"  预测总数  {cm[:,0].sum():>5}  {cm[:,1].sum():>5}  {cm[:,2].sum():>5}  {cm.sum():>8}")

    # 6. 错误分析
    print(f"\n📋 错误分析:")
    total_errors = np.sum(labels != final_pred)
    print(f"  总错误样本数: {total_errors:,} ({total_errors/len(labels)*100:.2f}%)")

    # 主要错误类型
    if total_errors > 0:
        error_types = []
        for i in range(3):  # 真实类别
            for j in range(3):  # 预测类别
                if i != j and cm[i, j] > 0:
                    error_pct = cm[i, j] / total_errors * 100
                    error_types.append((class_names[i], class_names[j], cm[i, j], error_pct))

        error_types.sort(key=lambda x: x[3], reverse=True)
        print("  主要错误类型:")
        for true_label, pred_label, count, pct in error_types[:5]:  # 显示前5种错误
            print(f"    {true_label} → {pred_label}: {count:,} 次 ({pct:.1f}%)")

    # 7. 级联系统特定分析
    print(f"\n🔗 级联系统分析 (各类别详细性能):")

    # 胜负总体性能（在非平局样本上）
    non_tie_samples = (labels != 2)
    print(f"\n  胜负性能 (A赢+B赢 的非平局样本):")
    if np.sum(non_tie_samples) > 0:
        non_tie_pred_correct = np.sum((labels == final_pred) & non_tie_samples)
        winlose_acc = non_tie_pred_correct / np.sum(non_tie_samples)
        print(f"    准确率 (仅非平局样本): {winlose_acc:.4f} ({non_tie_pred_correct}/{np.sum(non_tie_samples)})")
    else:
        print(f"    准确率 (仅非平局样本): 无非平局样本")

    # 对A赢类别的分析
    true_a_win = (labels == 0)
    pred_a_win = (final_pred == 0)
    a_win_correct = np.sum(true_a_win & pred_a_win)
    a_win_total = np.sum(true_a_win)

    print(f"\n  A赢 性能统计:")
    if a_win_total > 0:
        a_win_recall = a_win_correct / a_win_total
        print(f"    召回率 (Recall): {a_win_recall:.4f} ({a_win_correct}/{a_win_total})")
        print(f"    准确率 (Accuracy): {per_class_acc[0]:.4f}")
    else:
        print(f"    无A赢样本")

    # 对B赢类别的分析
    true_b_win = (labels == 1)
    pred_b_win = (final_pred == 1)
    b_win_correct = np.sum(true_b_win & pred_b_win)
    b_win_total = np.sum(true_b_win)

    print(f"\n  B赢 性能统计:")
    if b_win_total > 0:
        b_win_recall = b_win_correct / b_win_total
        print(f"    召回率 (Recall): {b_win_recall:.4f} ({b_win_correct}/{b_win_total})")
        print(f"    准确率 (Accuracy): {per_class_acc[1]:.4f}")
    else:
        print(f"    无B赢样本")

    # 平局二分类性能
    print(f"\n  平局 性能统计 (二分类：是否平局):")
    print(f"    准确率 (Accuracy): {per_class_acc[2]:.4f}")
    print(f"    精确率 (Precision): {tie_precision:.4f}")
    print(f"    召回率 (Recall): {tie_recall:.4f}")

    # 8. 阈值敏感性
    print(f"\n⚙️ 系统参数:")
    print(f"  平局检测阈值: {thr_used:.3f}")
    pred_tie_rate = (final_pred == 2).sum() / len(final_pred) if len(final_pred) > 0 else 0.0
    true_tie_rate = (labels == 2).sum() / len(labels) if len(labels) > 0 else 0.0
    print(f"  平局预测比例: {pred_tie_rate:.2%}")
    print(f"  真实平局比例: {true_tie_rate:.2%}")

    # 9. 详细分类报告
    print(f"\n📄 详细分类报告:")
    print(classification_report(
        labels, final_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    ))

    print("="*80)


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
    model.load_state_dict(torch.load(str(winner_pt), map_location=device, weights_only=True))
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

    # 计算混淆矩阵
    cm = confusion_matrix(labels, final_pred, labels=[0, 1, 2])

    # 详细三分类评估
    evaluate_detailed_metrics(labels, final_pred, tie_prob, tie_pred, win_pred, cm, thr_used)


if __name__ == "__main__":
    main()
