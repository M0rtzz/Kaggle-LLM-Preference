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
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, auc, precision_recall_curve
)
from sklearn.calibration import calibration_curve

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
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="运行扩展实验并生成可视化图表",
    )
    parser.add_argument(
        "--experiment-output-dir",
        type=str,
        default="mlp_ranker/experiment_results",
        help="实验结果输出目录",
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


def experiment_threshold_sweep(
    labels: np.ndarray,
    tie_prob: np.ndarray,
    win_pred: np.ndarray,
    output_dir: Path,
    thresholds: np.ndarray = None
) -> None:
    """
    实验1: 阈值扫描分析

    目的: 分析不同平局阈值对系统整体性能的影响

    该实验扫描一系列阈值，计算每个阈值下的：
    - 整体准确率
    - 各类别召回率
    - 平局预测比例

    生成图表:
    - threshold_sweep_metrics.png: 阈值vs各项指标曲线图

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 81)

    results = {
        'threshold': [],
        'overall_acc': [],
        'a_win_recall': [],
        'b_win_recall': [],
        'tie_recall': [],
        'tie_precision': [],
        'tie_pred_ratio': []
    }

    for thr in thresholds:
        # 重新计算预测
        tie_pred = (tie_prob >= thr).astype(np.int64)
        non_tie_mask = (tie_pred == 0)

        final_pred = np.full_like(tie_pred, 2)  # 默认平局
        final_pred[non_tie_mask] = win_pred[non_tie_mask]

        # 计算指标
        overall_acc = accuracy_score(labels, final_pred)

        # 各类别召回率
        a_recall = np.sum((labels == 0) & (final_pred == 0)) / max(np.sum(labels == 0), 1)
        b_recall = np.sum((labels == 1) & (final_pred == 1)) / max(np.sum(labels == 1), 1)
        tie_recall = np.sum((labels == 2) & (final_pred == 2)) / max(np.sum(labels == 2), 1)

        # 平局精确率
        tie_precision = np.sum((labels == 2) & (final_pred == 2)) / max(np.sum(final_pred == 2), 1)

        # 平局预测比例
        tie_ratio = np.mean(final_pred == 2)

        results['threshold'].append(thr)
        results['overall_acc'].append(overall_acc)
        results['a_win_recall'].append(a_recall)
        results['b_win_recall'].append(b_recall)
        results['tie_recall'].append(tie_recall)
        results['tie_precision'].append(tie_precision)
        results['tie_pred_ratio'].append(tie_ratio)

    # 绘制结果
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 子图1: 整体准确率
    axes[0, 0].plot(results['threshold'], results['overall_acc'], 'b-', linewidth=2)
    axes[0, 0].set_xlabel('Tie Threshold', fontsize=12)
    axes[0, 0].set_ylabel('Overall Accuracy', fontsize=12)
    axes[0, 0].set_title('Overall Accuracy vs Threshold', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # 子图2: 各类别召回率
    axes[0, 1].plot(results['threshold'], results['a_win_recall'], 'r-', label='A Wins Recall', linewidth=2)
    axes[0, 1].plot(results['threshold'], results['b_win_recall'], 'g-', label='B Wins Recall', linewidth=2)
    axes[0, 1].plot(results['threshold'], results['tie_recall'], 'orange', label='Tie Recall', linewidth=2)
    axes[0, 1].set_xlabel('Tie Threshold', fontsize=12)
    axes[0, 1].set_ylabel('Recall', fontsize=12)
    axes[0, 1].set_title('Per-Class Recall vs Threshold', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    # 子图3: 平局预测比例
    axes[1, 0].plot(results['threshold'], results['tie_pred_ratio'], 'purple', linewidth=2)
    axes[1, 0].axhline(y=np.mean(labels == 2), color='orange', linestyle='--',
                       label=f'True Tie Ratio: {np.mean(labels == 2):.3f}', linewidth=2)
    axes[1, 0].set_xlabel('Tie Threshold', fontsize=12)
    axes[1, 0].set_ylabel('Predicted Tie Ratio', fontsize=12)
    axes[1, 0].set_title('Predicted Tie Ratio vs Threshold', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)

    # 子图4: 平局精确率和召回率
    axes[1, 1].plot(results['threshold'], results['tie_precision'], 'b-', label='Tie Precision', linewidth=2)
    axes[1, 1].plot(results['threshold'], results['tie_recall'], 'r-', label='Tie Recall', linewidth=2)
    axes[1, 1].set_xlabel('Tie Threshold', fontsize=12)
    axes[1, 1].set_ylabel('Score', fontsize=12)
    axes[1, 1].set_title('Tie Precision & Recall vs Threshold', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "threshold_sweep_metrics.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Threshold sweep plot saved to: {output_path}")


def experiment_roc_curves(
    labels: np.ndarray,
    prob_matrix: np.ndarray,
    output_dir: Path
) -> None:
    """
    实验2: ROC曲线分析

    目的: 为每个类别绘制ROC曲线，评估分类器的区分能力

    ROC曲线展示了在不同阈值下真阳性率(TPR)和假阳性率(FPR)的权衡。
    曲线下面积(AUC)越大，分类器性能越好。

    生成图表:
    - roc_curves.png: 三个类别的ROC曲线

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    from sklearn.preprocessing import label_binarize

    class_names = ['A Wins', 'B Wins', 'Tie']
    colors = ['red', 'green', 'orange']

    # 二值化标签
    y_bin = label_binarize(labels, classes=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], prob_matrix[:, i])
        roc_auc = auc(fpr, tpr)

        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f'{name} (AUC = {roc_auc:.4f})')

    # 对角线参考线
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')

    ax.set_xlabel('False Positive Rate', fontsize=14)
    ax.set_ylabel('True Positive Rate', fontsize=14)
    ax.set_title('ROC Curves for Three-Class Cascade Classifier', fontsize=16, fontweight='bold')
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "roc_curves.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ ROC curves plot saved to: {output_path}")


def experiment_precision_recall_curves(
    labels: np.ndarray,
    prob_matrix: np.ndarray,
    output_dir: Path
) -> None:
    """
    实验3: Precision-Recall曲线分析

    目的: 分析每个类别的精确率-召回率权衡，特别适合类别不平衡的情况

    PR曲线在类别不平衡时比ROC曲线更有信息量，因为它直接关注正类的性能。

    生成图表:
    - precision_recall_curves.png: 三个类别的PR曲线

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    from sklearn.preprocessing import label_binarize

    class_names = ['A Wins', 'B Wins', 'Tie']
    colors = ['red', 'green', 'orange']

    y_bin = label_binarize(labels, classes=[0, 1, 2])

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (name, color) in enumerate(zip(class_names, colors)):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], prob_matrix[:, i])
        pr_auc = auc(recall, precision)

        ax.plot(recall, precision, color=color, linewidth=2.5,
                label=f'{name} (AUC = {pr_auc:.4f})')

    ax.set_xlabel('Recall', fontsize=14)
    ax.set_ylabel('Precision', fontsize=14)
    ax.set_title('Precision-Recall Curves for Three-Class Cascade Classifier',
                 fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / "precision_recall_curves.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Precision-Recall curves plot saved to: {output_path}")


def experiment_cascade_stage_analysis(
    labels: np.ndarray,
    tie_prob: np.ndarray,
    tie_pred: np.ndarray,
    win_pred: np.ndarray,
    final_pred: np.ndarray,
    output_dir: Path
) -> None:
    """
    实验4: 级联阶段性能分析

    目的: 独立分析两个阶段的性能，理解级联系统中的误差来源

    分析内容:
    - 第一阶段(平局判定)的准确率
    - 第二阶段(胜负判定)的准确率
    - 两阶段的错误传播

    生成图表:
    - cascade_stage_performance.png: 两阶段性能对比

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    # 第一阶段：平局vs非平局的二分类性能
    true_tie_binary = (labels == 2).astype(int)
    pred_tie_binary = tie_pred.astype(int)

    stage1_acc = accuracy_score(true_tie_binary, pred_tie_binary)
    stage1_tie_recall = np.sum((true_tie_binary == 1) & (pred_tie_binary == 1)) / max(np.sum(true_tie_binary == 1), 1)
    stage1_tie_precision = np.sum((true_tie_binary == 1) & (pred_tie_binary == 1)) / max(np.sum(pred_tie_binary == 1), 1)
    stage1_non_tie_recall = np.sum((true_tie_binary == 0) & (pred_tie_binary == 0)) / max(np.sum(true_tie_binary == 0), 1)

    # 第二阶段：在真实非平局样本上的A/B胜负判定性能
    true_non_tie = (labels != 2)
    if true_non_tie.any():
        stage2_labels = labels[true_non_tie]
        stage2_pred = final_pred[true_non_tie]
        stage2_acc = accuracy_score(stage2_labels, stage2_pred)
    else:
        stage2_acc = 0.0

    # 级联整体性能
    overall_acc = accuracy_score(labels, final_pred)

    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 子图1: 各阶段准确率对比
    stages = ['Stage 1\n(Tie Detection)', 'Stage 2\n(Winner Prediction)', 'Overall\n(Cascade)']
    accuracies = [stage1_acc, stage2_acc, overall_acc]
    colors_bar = ['#3498db', '#e74c3c', '#2ecc71']

    bars = axes[0].bar(stages, accuracies, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].set_title('Accuracy at Each Cascade Stage', fontsize=14, fontweight='bold')
    axes[0].set_ylim([0, 1])
    axes[0].grid(True, alpha=0.3, axis='y')

    # 添加数值标签
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{acc:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    # 子图2: 第一阶段详细指标
    stage1_metrics = ['Tie Recall', 'Tie Precision', 'Non-Tie Recall', 'Overall Acc']
    stage1_values = [stage1_tie_recall, stage1_tie_precision, stage1_non_tie_recall, stage1_acc]

    bars = axes[1].barh(stage1_metrics, stage1_values, color='#3498db', alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1].set_xlabel('Score', fontsize=12)
    axes[1].set_title('Stage 1: Tie Detection Performance', fontsize=14, fontweight='bold')
    axes[1].set_xlim([0, 1])
    axes[1].grid(True, alpha=0.3, axis='x')

    for bar, val in zip(bars, stage1_values):
        width = bar.get_width()
        axes[1].text(width + 0.02, bar.get_y() + bar.get_height()/2.,
                    f'{val:.4f}', ha='left', va='center', fontsize=10, fontweight='bold')

    # 子图3: 错误流向 (Sankey-style简化版)
    # 计算第一阶段的正确/错误数量
    stage1_correct = np.sum(true_tie_binary == pred_tie_binary)
    stage1_error = np.sum(true_tie_binary != pred_tie_binary)

    # 在第一阶段正确的样本中，第二阶段的表现
    stage1_correct_mask = (true_tie_binary == pred_tie_binary)
    stage2_correct_given_stage1_correct = np.sum((labels == final_pred) & stage1_correct_mask)
    stage2_error_given_stage1_correct = np.sum((labels != final_pred) & stage1_correct_mask)

    # 第一阶段错误必然导致整体错误（因为进入了错误的分支）
    stage2_error_given_stage1_error = stage1_error

    data = {
        'Stage 1 Correct': stage1_correct,
        'Stage 1 Error': stage1_error,
        'Final Correct\n(S1✓)': stage2_correct_given_stage1_correct,
        'Final Error\n(S1✓)': stage2_error_given_stage1_correct,
        'Final Error\n(S1✗)': stage2_error_given_stage1_error
    }

    labels_flow = list(data.keys())
    values_flow = list(data.values())
    colors_flow = ['#2ecc71', '#e74c3c', '#27ae60', '#e67e22', '#c0392b']

    axes[2].bar(range(len(labels_flow)), values_flow, color=colors_flow, alpha=0.7,
                edgecolor='black', linewidth=1.5)
    axes[2].set_xticks(range(len(labels_flow)))
    axes[2].set_xticklabels(labels_flow, rotation=15, ha='right', fontsize=9)
    axes[2].set_ylabel('Sample Count', fontsize=12)
    axes[2].set_title('Error Propagation Through Cascade', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')

    for i, (val, label) in enumerate(zip(values_flow, labels_flow)):
        axes[2].text(i, val + max(values_flow)*0.02, f'{val}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / "cascade_stage_performance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Cascade stage analysis plot saved to: {output_path}")


def experiment_confidence_calibration(
    labels: np.ndarray,
    prob_matrix: np.ndarray,
    output_dir: Path
) -> None:
    """
    实验5: 置信度校准分析

    目的: 评估模型预测概率的校准程度（预测概率是否反映真实置信度）

    分析内容:
    - 按预测最大概率分桶，计算每桶的实际准确率
    - 绘制校准曲线（理想情况下应在对角线上）
    - ECE (Expected Calibration Error) 指标

    生成图表:
    - confidence_calibration.png: 置信度校准曲线和准确率vs置信度

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    # 获取预测类别和最大概率
    pred_classes = np.argmax(prob_matrix, axis=1)
    max_probs = np.max(prob_matrix, axis=1)
    correct = (pred_classes == labels)

    # 按置信度分桶统计
    n_bins = 10
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    bin_accs = []
    bin_confs = []
    bin_counts = []

    for i in range(n_bins):
        mask = (max_probs >= bins[i]) & (max_probs < bins[i+1])
        if i == n_bins - 1:  # 最后一个bin包含右边界
            mask = (max_probs >= bins[i]) & (max_probs <= bins[i+1])

        if mask.sum() > 0:
            bin_acc = correct[mask].mean()
            bin_conf = max_probs[mask].mean()
            bin_count = mask.sum()
        else:
            bin_acc = 0
            bin_conf = bin_centers[i]
            bin_count = 0

        bin_accs.append(bin_acc)
        bin_confs.append(bin_conf)
        bin_counts.append(bin_count)

    bin_accs = np.array(bin_accs)
    bin_confs = np.array(bin_confs)
    bin_counts = np.array(bin_counts)

    # 计算ECE (Expected Calibration Error)
    ece = np.sum(bin_counts * np.abs(bin_accs - bin_confs)) / np.sum(bin_counts)

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 子图1: 校准曲线
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')
    axes[0].plot(bin_confs, bin_accs, 'o-', linewidth=2.5, markersize=8,
                 color='#e74c3c', label=f'Model (ECE={ece:.4f})')

    # 添加误差带（基于样本数量）
    for i in range(len(bin_confs)):
        if bin_counts[i] > 0:
            axes[0].plot([bin_confs[i], bin_confs[i]], [0, bin_accs[i]],
                        'r-', alpha=0.3, linewidth=1)

    axes[0].set_xlabel('Confidence (Predicted Probability)', fontsize=14)
    axes[0].set_ylabel('Accuracy', fontsize=14)
    axes[0].set_title('Confidence Calibration Curve', fontsize=16, fontweight='bold')
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])

    # 子图2: 准确率和样本分布 vs 置信度
    ax2_twin = axes[1].twinx()

    # 准确率柱状图
    bars = axes[1].bar(bin_centers, bin_accs, width=0.08, alpha=0.6,
                       color='#3498db', edgecolor='black', linewidth=1.5, label='Accuracy')

    # 样本数量曲线
    line = ax2_twin.plot(bin_centers, bin_counts, 'o-', linewidth=2.5, markersize=8,
                         color='#e74c3c', label='Sample Count')

    axes[1].set_xlabel('Confidence Bin', fontsize=14)
    axes[1].set_ylabel('Accuracy', fontsize=14, color='#3498db')
    ax2_twin.set_ylabel('Sample Count', fontsize=14, color='#e74c3c')
    axes[1].set_title('Accuracy & Sample Distribution vs Confidence', fontsize=16, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1])

    # 合并图例
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11)

    plt.tight_layout()
    output_path = output_dir / "confidence_calibration.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Confidence calibration plot saved to: {output_path}")
    print(f"    ECE (Expected Calibration Error): {ece:.4f}")


def experiment_confusion_heatmap(
    labels: np.ndarray,
    final_pred: np.ndarray,
    output_dir: Path
) -> None:
    """
    实验6: 混淆矩阵热图

    目的: 用热图形式可视化混淆矩阵，更直观地展示分类错误模式

    生成图表:
    - confusion_matrix_heatmap.png: 归一化和绝对数量的混淆矩阵热图

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    class_names = ['A Wins', 'B Wins', 'Tie']
    cm = confusion_matrix(labels, final_pred, labels=[0, 1, 2])

    # 归一化混淆矩阵（按行归一化，即按真实类别归一化）
    cm_normalized = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 子图1: 绝对数量
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', square=True,
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, ax=axes[0], linewidths=1, linecolor='gray')
    axes[0].set_xlabel('Predicted Label', fontsize=14)
    axes[0].set_ylabel('True Label', fontsize=14)
    axes[0].set_title('Confusion Matrix (Absolute Counts)', fontsize=16, fontweight='bold')

    # 子图2: 归一化（百分比）
    sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Oranges', square=True,
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Proportion'}, ax=axes[1], linewidths=1, linecolor='gray')
    axes[1].set_xlabel('Predicted Label', fontsize=14)
    axes[1].set_ylabel('True Label', fontsize=14)
    axes[1].set_title('Confusion Matrix (Normalized by True Label)', fontsize=16, fontweight='bold')

    plt.tight_layout()
    output_path = output_dir / "confusion_matrix_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Confusion matrix heatmap saved to: {output_path}")


def experiment_error_analysis_by_confidence(
    labels: np.ndarray,
    prob_matrix: np.ndarray,
    final_pred: np.ndarray,
    output_dir: Path
) -> None:
    """
    实验7: 按置信度的错误分析

    目的: 分析模型在不同置信度水平下的错误率和错误类型分布

    分析内容:
    - 不同置信度区间的错误率
    - 高置信度错误样本的类别分布
    - 低置信度样本的类别分布

    生成图表:
    - error_analysis_by_confidence.png: 置信度vs错误率、错误类型分布

    使用方法:
        python mlp_ranker/eval_three_class_cascade.py --run-experiments
    """
    pred_classes = np.argmax(prob_matrix, axis=1)
    max_probs = np.max(prob_matrix, axis=1)
    errors = (pred_classes != labels)

    # 按置信度分桶
    confidence_bins = [(0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 1.0)]
    bin_labels = ['0.0-0.5', '0.5-0.7', '0.7-0.85', '0.85-0.95', '0.95-1.0']

    bin_error_rates = []
    bin_sample_counts = []
    error_type_counts = {label: [] for label in bin_labels}

    class_names = ['A Wins', 'B Wins', 'Tie']

    for (low, high), label in zip(confidence_bins, bin_labels):
        if high == 1.0:
            mask = (max_probs >= low) & (max_probs <= high)
        else:
            mask = (max_probs >= low) & (max_probs < high)

        if mask.sum() > 0:
            error_rate = errors[mask].mean()
            sample_count = mask.sum()

            # 错误类型分布（真实类别）
            error_mask = mask & errors
            error_true_labels = labels[error_mask]

            type_counts = [np.sum(error_true_labels == i) for i in range(3)]
        else:
            error_rate = 0
            sample_count = 0
            type_counts = [0, 0, 0]

        bin_error_rates.append(error_rate)
        bin_sample_counts.append(sample_count)
        for i, count in enumerate(type_counts):
            error_type_counts[label].append(count)

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 子图1: 错误率 vs 置信度
    axes[0, 0].bar(bin_labels, bin_error_rates, color='#e74c3c', alpha=0.7,
                   edgecolor='black', linewidth=1.5)
    axes[0, 0].set_xlabel('Confidence Range', fontsize=12)
    axes[0, 0].set_ylabel('Error Rate', fontsize=12)
    axes[0, 0].set_title('Error Rate by Confidence Level', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    for i, (rate, count) in enumerate(zip(bin_error_rates, bin_sample_counts)):
        axes[0, 0].text(i, rate + 0.01, f'{rate:.3f}\n(n={count})',
                       ha='center', va='bottom', fontsize=9)

    # 子图2: 样本分布 vs 置信度
    axes[0, 1].bar(bin_labels, bin_sample_counts, color='#3498db', alpha=0.7,
                   edgecolor='black', linewidth=1.5)
    axes[0, 1].set_xlabel('Confidence Range', fontsize=12)
    axes[0, 1].set_ylabel('Sample Count', fontsize=12)
    axes[0, 1].set_title('Sample Distribution by Confidence Level', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    for i, count in enumerate(bin_sample_counts):
        axes[0, 1].text(i, count + max(bin_sample_counts)*0.01, f'{count}',
                       ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 子图3: 错误类型堆叠条形图
    x = np.arange(len(bin_labels))
    width = 0.6

    bottom = np.zeros(len(bin_labels))
    colors_stacked = ['#e74c3c', '#3498db', '#f39c12']

    for i, (class_name, color) in enumerate(zip(class_names, colors_stacked)):
        counts = [error_type_counts[label][i] for label in bin_labels]
        axes[1, 0].bar(x, counts, width, label=class_name, bottom=bottom,
                      color=color, alpha=0.8, edgecolor='black', linewidth=1)
        bottom += np.array(counts)

    axes[1, 0].set_xlabel('Confidence Range', fontsize=12)
    axes[1, 0].set_ylabel('Error Count', fontsize=12)
    axes[1, 0].set_title('Error Type Distribution by Confidence', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(bin_labels)
    axes[1, 0].legend(fontsize=11)
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 子图4: 置信度分布直方图（正确 vs 错误）
    correct_probs = max_probs[~errors]
    error_probs = max_probs[errors]

    axes[1, 1].hist(correct_probs, bins=30, alpha=0.6, color='green',
                    label=f'Correct (n={len(correct_probs)})', edgecolor='black', linewidth=0.5)
    axes[1, 1].hist(error_probs, bins=30, alpha=0.6, color='red',
                    label=f'Error (n={len(error_probs)})', edgecolor='black', linewidth=0.5)
    axes[1, 1].set_xlabel('Confidence', fontsize=12)
    axes[1, 1].set_ylabel('Count', fontsize=12)
    axes[1, 1].set_title('Confidence Distribution: Correct vs Error', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=11)
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    output_path = output_dir / "error_analysis_by_confidence.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Error analysis by confidence plot saved to: {output_path}")


def run_all_experiments(
    labels: np.ndarray,
    final_pred: np.ndarray,
    tie_prob: np.ndarray,
    tie_pred: np.ndarray,
    win_pred: np.ndarray,
    prob_matrix: np.ndarray,
    output_dir: Path
) -> None:
    """
    运行所有实验并生成可视化报告
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("运行扩展实验套件")
    print("="*80)

    print("\n[实验1] 阈值扫描分析...")
    experiment_threshold_sweep(labels, tie_prob, win_pred, output_dir)

    print("\n[实验2] ROC曲线分析...")
    experiment_roc_curves(labels, prob_matrix, output_dir)

    print("\n[实验3] Precision-Recall曲线分析...")
    experiment_precision_recall_curves(labels, prob_matrix, output_dir)

    print("\n[实验4] 级联阶段性能分析...")
    experiment_cascade_stage_analysis(labels, tie_prob, tie_pred, win_pred, final_pred, output_dir)

    print("\n[实验5] 置信度校准分析...")
    experiment_confidence_calibration(labels, prob_matrix, output_dir)

    print("\n[实验6] 混淆矩阵热图...")
    experiment_confusion_heatmap(labels, final_pred, output_dir)

    print("\n[实验7] 按置信度的错误分析...")
    experiment_error_analysis_by_confidence(labels, prob_matrix, final_pred, output_dir)

    print("\n" + "="*80)
    print(f"✓ 所有实验完成！结果保存在: {output_dir}")
    print("="*80)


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

    # 运行扩展实验（如果指定）
    if args.run_experiments:
        # 构建概率矩阵
        n_samples = len(labels)
        prob_matrix = np.zeros((n_samples, 3))
        prob_matrix[:, 2] = tie_prob

        non_tie_mask = (tie_pred == 0)
        if non_tie_mask.any():
            prob_matrix[non_tie_mask, 0] = 1 - win_pred[non_tie_mask]
            prob_matrix[non_tie_mask, 1] = win_pred[non_tie_mask]

        # 归一化概率矩阵
        prob_matrix = prob_matrix / prob_matrix.sum(axis=1, keepdims=True)

        output_dir = Path(args.experiment_output_dir).expanduser().resolve()
        run_all_experiments(labels, final_pred, tie_prob, tie_pred, win_pred, prob_matrix, output_dir)


if __name__ == "__main__":
    main()
