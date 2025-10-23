"""
基于已训练SAE的隐层激活特征，训练线性分类器区分平局/非平局。

功能概述：
- 加载 CSV 中的 embedding_a/embedding_b，并构造与 SAE 相同的综合向量。
- 读取 sae_tie_split.py 保存的模型检查点，复用标准化统计量，将输入映射至 SAE 隐空间。
- 根据指定策略（全部/效应量Top-K/L1筛选/手动指定）挑选隐层激活特征。
- 训练逻辑回归线性分类器并输出准确率、AUC、F1、精确率、召回率与混淆矩阵。
- 可选地将线性分类器参数与所选特征索引另存为 .npz 文件。

使用示例：
    python mlp_ranker/sae_classify/sae_linear_classifier.py \\
        --input dataset/train_embeddings.csv \\
        --checkpoint mlp_ranker/sae_classify/artifacts/sae_tie_split.pt \\
        --selection effect --topk 12 --linear-output mlp_ranker/sae_classify/artifacts/tie_linear_effect_top12.npz
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import codecs
try:
    from _codecs import encode as _codecs_encode  # type: ignore
except ImportError:  # pragma: no cover
    _codecs_encode = None
try:
    from torch.serialization import add_safe_globals
except ImportError:
    add_safe_globals = None
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split

import sys

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    # 确保脚本直接运行时也能定位项目根目录下的包
    sys.path.insert(0, str(PROJECT_ROOT))

from mlp_ranker.sae_classify.sae_tie_split import (  # pylint: disable=wrong-import-position
    KSparseSAE,
    build_composite_vector,
    feature_effect_size,
    get_sae_codes,
    load_embeddings_csv,
    rank_features_by_logistic_l1,
    resolve_device,
)


def load_sae_checkpoint(checkpoint_path: Path, device: torch.device) -> Tuple[KSparseSAE, np.ndarray, np.ndarray]:
    """
    从磁盘载入 SAE 模型检查点。

    参数：
        checkpoint_path: 保存的 .pt 文件路径。
        device: 目标 PyTorch 设备，用于加载模型参数。
    返回：
        model: 已恢复参数的 KSparseSAE 模型。
        feat_mean/std: 标准化所需的均值与标准差。
    """
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"未找到SAE检查点文件：{checkpoint_path}")

    checkpoint_str = str(checkpoint_path)
    if add_safe_globals is not None:
        # 允许 numpy 保存的数组对象安全恢复，避免 weights_only=True 触发的反序列化拒绝
        safe_objects = [
            np.core.multiarray._reconstruct,  # type: ignore[attr-defined]
            np.ndarray,
            np.dtype,
        ]
        if _codecs_encode is not None:
            safe_objects.append(_codecs_encode)
        safe_objects.append(codecs.encode)
        add_safe_globals(safe_objects)
    try:
        # 新版PyTorch建议显式启用weights_only以减少Pickle反序列化风险
        payload = torch.load(checkpoint_str, map_location=device, weights_only=True)
    except TypeError:
        # 旧版PyTorch不支持weights_only参数，回退到默认行为
        payload = torch.load(checkpoint_str, map_location=device)
    except (RuntimeError, pickle.UnpicklingError) as exc:
        if "weights_only=True" in str(exc) or "Weights only load failed" in str(exc):
            # 检查点保存了 numpy dtype 等对象时，weights_only 模式会拒绝加载；此时在本地受信任路径回退
            payload = torch.load(checkpoint_str, map_location=device)
        else:
            raise
    if 'model_meta' not in payload:
        raise KeyError("检查点缺少 model_meta 字段，无法恢复 SAE。")

    meta = payload['model_meta']
    model = KSparseSAE(
        input_dim=int(meta['input_dim']),
        hidden_dim=int(meta['hidden_dim']),
        topk=int(meta['topk']),
    )
    model.load_state_dict(payload['state_dict'])
    model.to(device)
    model.eval()

    feat_mean = np.asarray(payload['feature_mean'])
    feat_std = np.asarray(payload['feature_std'])
    if feat_mean.ndim != 1 or feat_std.ndim != 1:
        raise ValueError("feature_mean 或 feature_std 形状异常，预期为一维向量。")
    return model, feat_mean, feat_std


def apply_standardization(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    使用保存的均值与标准差对特征做标准化。

    参数：
        x: 原始综合向量。
        mean/std: 训练时保存的标准化统计量。
    返回：
        标准化后的特征矩阵。
    """
    if x.shape[1] != mean.shape[0]:
        raise ValueError(f"输入维度 {x.shape[1]} 与标准化均值长度 {mean.shape[0]} 不一致。")
    return (x - mean.reshape(1, -1)) / (std.reshape(1, -1) + 1e-8)


def parse_manual_indices(raw: Optional[str], hidden_dim: int) -> np.ndarray:
    """
    解析手动传入的特征索引列表。

    参数：
        raw: 逗号分隔的索引字符串。
        hidden_dim: SAE 隐层维度，用于合法性校验。
    返回：
        升序且去重的索引数组。
    """
    if raw is None:
        raise ValueError("选择 manual 时必须通过 --feature-indices 提供索引。")
    parts: List[int] = []
    for token in raw.split(','):
        token = token.strip()
        if not token:
            continue
        idx = int(token)
        if idx < 0 or idx >= hidden_dim:
            raise ValueError(f"索引 {idx} 超出范围 [0, {hidden_dim - 1}]。")
        parts.append(idx)
    if not parts:
        raise ValueError("手动索引列表为空，请至少提供一个索引。")
    return np.unique(np.asarray(parts, dtype=int))


def select_features(
    z: np.ndarray,
    labels: np.ndarray,
    strategy: str,
    topk: int,
    manual_indices: Optional[str],
) -> np.ndarray:
    """
    根据不同策略选择用于线性分类的 SAE 特征索引。

    参数：
        z: SAE 隐层激活矩阵。
        labels: 原始 winner 标签（0/1/2）。
        strategy: 特征选择策略（all/effect/l1/manual）。
        topk: 当策略需要Top-K时的特征数量。
        manual_indices: 手动给定的索引字符串。
    返回：
        选中的隐层特征索引数组。
    """
    hidden_dim = z.shape[1]
    y_binary = (labels == 2).astype(int)

    if strategy == 'all':
        return np.arange(hidden_dim)

    if strategy == 'manual':
        return parse_manual_indices(manual_indices, hidden_dim)

    if strategy == 'effect':
        tie_mask = labels == 2
        non_mask = ~tie_mask
        if tie_mask.sum() == 0 or non_mask.sum() == 0:
            raise ValueError("效应量策略需要同时存在平局与非平局样本。")
        d = np.abs(feature_effect_size(z[tie_mask], z[non_mask]))
        order = np.argsort(-d)
        return order[:min(topk, hidden_dim)]

    if strategy == 'l1':
        order = rank_features_by_logistic_l1(z, y_binary)
        return order[:min(topk, hidden_dim)]

    raise ValueError(f"未知的特征选择策略：{strategy}")


def train_linear_classifier(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[LogisticRegression, dict]:
    """
    训练逻辑回归线性分类器并返回评估指标。

    参数：
        X: 特征矩阵。
        y: 标签（tie=1, non-tie=0）。
        seed: 随机种子。
    返回：
        clf: 已拟合的逻辑回归模型。
        metrics: 评估指标字典。
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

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
    return clf, metrics


def save_linear_classifier(path: Path, clf: LogisticRegression, feature_idx: np.ndarray, metrics: dict) -> None:
    """
    将线性分类器参数与评估指标保存为 .npz 文件。

    参数：
        path: 目标文件路径。
        clf: 已训练的逻辑回归模型。
        feature_idx: 使用的特征索引。
        metrics: 评估指标字典。
    """
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        coef=clf.coef_,
        intercept=clf.intercept_,
        feature_indices=feature_idx,
        metrics=metrics,
    )
    print(f"[保存] 线性分类器参数已写入 {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="使用SAE隐层特征训练平局/非平局线性分类器")
    parser.add_argument('--input', type=str, default=None, help='输入嵌入CSV路径，默认 dataset/train_embeddings.csv')
    parser.add_argument('--checkpoint', type=str, default=None, help='sae_tie_split.py 保存的SAE检查点路径，默认 artifacts/sae_tie_split.pt')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'], help='选择计算设备')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--selection', type=str, default='effect', choices=['all', 'effect', 'l1', 'manual'], help='特征选择策略')
    parser.add_argument('--topk', type=int, default=16, help='Top-K 特征数量（effect/l1 模式生效）')
    parser.add_argument('--feature-indices', type=str, default=None, help='手动指定特征索引，逗号分隔（配合 selection=manual）')
    parser.add_argument('--normalize', action='store_true', default=True, help='加载嵌入时是否做L2归一化')
    parser.add_argument('--linear-output', type=str, default=None, help='可选：保存线性分类器参数的 .npz 路径')

    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    print(f"[设备] 使用 {device.type.upper()} 设备进行特征编码。")

    script_dir = THIS_FILE.parent
    default_csv = (script_dir / '../../dataset/train_embeddings.csv').resolve()
    default_ckpt = (script_dir / 'artifacts/sae_tie_split.pt').resolve()

    csv_path = Path(args.input).expanduser().resolve() if args.input else default_csv
    model_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else default_ckpt

    print(f"[数据] 使用输入CSV: {csv_path}")
    print(f"[模型] 使用SAE检查点: {model_path}")

    emb_a, emb_b, labels, _ = load_embeddings_csv(str(csv_path), normalize=args.normalize)
    model, feat_mean, feat_std = load_sae_checkpoint(model_path, device)

    v = build_composite_vector(emb_a, emb_b, use_cosine_score=True)
    v_std = apply_standardization(v, feat_mean, feat_std)

    z = get_sae_codes(model, v_std, device)
    print(f"[特征] SAE 激活矩阵形状: {z.shape}")

    feature_idx = select_features(z, labels, args.selection, args.topk, args.feature_indices)
    print(f"[特征] 选择的隐层索引: {feature_idx.tolist()}")

    X = z[:, feature_idx]
    y_binary = (labels == 2).astype(int)
    clf, metrics = train_linear_classifier(X, y_binary, args.seed)

    print("\n[评估] 线性分类结果（tie=1, non-tie=0）")
    print(f"  Acc   : {metrics['acc']:.4f}")
    print(f"  AUC   : {metrics['auc']:.4f}")
    print(f"  F1    : {metrics['f1']:.4f}")
    print(f"  Prec  : {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  CM    :\n{metrics['cm']}")

    if args.linear_output is not None:
        save_linear_classifier(Path(args.linear_output), clf, feature_idx, metrics)


if __name__ == '__main__':
    main()
