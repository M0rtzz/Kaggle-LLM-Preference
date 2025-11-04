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
    acc = accuracy_score(labels, final_pred)
    print(f"\n📊 整体性能指标:")
    print(f"  总样本数: {len(labels):,}")
    print(f"  准确率 (Accuracy): {acc:.4f} ({acc*100:.2f}%)")

    # 2. 各类别详细指标
    print(f"\n🎯 各类别性能详情:")
    precision = precision_score(labels, final_pred, average=None, zero_division=0)
    recall = recall_score(labels, final_pred, average=None, zero_division=0)
    f1 = f1_score(labels, final_pred, average=None, zero_division=0)

    class_names = ['A赢', 'B赢', '平局']
    for i, name in enumerate(class_names):
        support = np.sum(labels == i)
        print(f"  {name}:")
        print(f"    精确率 (Precision): {precision[i]:.4f}")
        print(f"    召回率 (Recall): {recall[i]:.4f}")
        print(f"    F1分数: {f1[i]:.4f}")
        print(f"    支持样本数: {support:,}")

    # 3. 平均指标
    print(f"\n📈 平均指标:")
    print(f"  Macro Precision: {precision_score(labels, final_pred, average='macro', zero_division=0):.4f}")
    print(f"  Macro Recall: {recall_score(labels, final_pred, average='macro', zero_division=0):.4f}")
    print(f"  Macro F1: {f1_score(labels, final_pred, average='macro', zero_division=0):.4f}")
    print(f"  Weighted Precision: {precision_score(labels, final_pred, average='weighted', zero_division=0):.4f}")
    print(f"  Weighted Recall: {recall_score(labels, final_pred, average='weighted', zero_division=0):.4f}")
    print(f"  Weighted F1: {f1_score(labels, final_pred, average='weighted', zero_division=0):.4f}")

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

    # 计算多类别AUC
    auc_results = calculate_multiclass_auc(labels, prob_matrix)

    print(f"  Macro AUC: {auc_results['macro_auc']:.4f}")
    print(f"  Micro AUC: {auc_results['micro_auc']:.4f}")
    print(f"  Weighted AUC: {auc_results['weighted_auc']:.4f}")
    print(f"  各类别AUC:")
    for i, name in enumerate(class_names):
        print(f"    {name}: {auc_results['class_aucs'][i]:.4f}")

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
    print(f"\n🔗 级联系统分析:")

    # 平局检测性能
    true_tie = (labels == 2)
    pred_tie = (final_pred == 2)
    tie_correct = np.sum(true_tie & pred_tie)
    tie_total = np.sum(true_tie)
    tie_pred_total = np.sum(pred_tie)

    if tie_total > 0:
        tie_recall = tie_correct / tie_total
        print(f"  平局检测召回率: {tie_recall:.4f} ({tie_correct}/{tie_total})")

    if tie_pred_total > 0:
        tie_precision = tie_correct / tie_pred_total
        print(f"  平局检测精确率: {tie_precision:.4f} ({tie_correct}/{tie_pred_total})")

    # 胜负分类性能 (仅在非平局样本上)
    non_tie_samples = ~true_tie
    if np.sum(non_tie_samples) > 0:
        non_tie_pred_correct = np.sum((labels == final_pred) & non_tie_samples)
        winlose_acc = non_tie_pred_correct / np.sum(non_tie_samples)
        print(f"  胜负分类准确率: {winlose_acc:.4f} (非平局样本)")

    # 8. 阈值敏感性
    print(f"\n⚙️ 系统参数:")
    print(f"  平局检测阈值: {thr_used:.3f}")
    print(f"  平局预测比例: {tie_pred.mean():.2%}")
    print(f"  真实平局比例: {true_tie.mean():.2%}")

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
