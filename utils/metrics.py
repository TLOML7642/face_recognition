"""
utils/metrics.py

统一管理所有评估指标，避免在 train / eval 中重复造轮子
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# =========================================================
# 基础工具：收集预测
# =========================================================
@torch.no_grad()
def collect_predictions(
    model,
    dataloader,
    device,
    image_key: str = "image",
    label_key: str = "label"
):
    """
    收集模型在 dataloader 上的预测结果

    Returns:
        y_true (np.ndarray)
        y_pred (np.ndarray)
    """
    model.eval()

    all_preds = []
    all_labels = []

    for batch in dataloader:
        images = batch[image_key].to(device)
        labels = batch[label_key].to(device)

        logits = model(images)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()

    return y_true, y_pred


# =========================================================
# 分类评估（核心接口）
# =========================================================
@torch.no_grad()
def evaluate_classification(
    model,
    dataloader,
    device,
    average: str = "macro",
    return_detail: bool = False
):
    """
    分类任务通用评估接口（train.py / eval.py 统一用这个）

    Args:
        average: "macro" | "micro" | "weighted"
        return_detail: 是否返回详细指标

    Returns:
        metrics (dict)
            - accuracy
            - f1
            - (optional) precision / recall / confusion_matrix
    """
    y_true, y_pred = collect_predictions(model, dataloader, device)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    if return_detail:
        metrics.update({
            "precision": precision_score(
                y_true, y_pred, average=average, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, average=average, zero_division=0
            ),
            # ndarray → list，确保可 JSON / checkpoint 保存
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
        })

    return metrics


# =========================================================
# Top-K Accuracy（备用，高阶）
# =========================================================
@torch.no_grad()
def topk_accuracy(
    model,
    dataloader,
    device,
    k: int = 5,
    image_key: str = "image",
    label_key: str = "label"
):
    """
    Top-K Accuracy（检索 / 多候选分类场景）
    """
    model.eval()

    correct = 0
    total = 0

    for batch in dataloader:
        images = batch[image_key].to(device)
        labels = batch[label_key].to(device)

        logits = model(images)
        _, topk = torch.topk(logits, k, dim=1)

        correct += (topk == labels.unsqueeze(1)).any(dim=1).sum().item()
        total += labels.size(0)

    return correct / total if total > 0 else 0.0


# =========================================================
# 日志友好格式化
# =========================================================
def format_metrics(metrics: dict) -> str:
    """
    将 metrics dict 格式化成日志字符串
    """
    msg = []
    for k, v in metrics.items():
        if isinstance(v, (float, np.floating)):
            msg.append(f"{k}={v:.4f}")
        else:
            msg.append(f"{k}={v}")
    return " | ".join(msg)
