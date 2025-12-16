import os
import json
import datetime
import logging
from typing import Dict

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm

from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

############################################################
# 一、配置区（你只需要改这里）
############################################################

# ===== 模型 =====
MODEL_PATH = "../models/train2/best_r1_ep5_step2680_f10.6595.pth"

# ===== 数据 =====
TEST_ROOT = "../data/Test"
BATCH_SIZE = 32
NUM_WORKERS = 2

# ===== 结果 & 日志路径 =====
RESULT_ROOT = "../results/test"
LOG_ROOT = "../logs/test"

# ===== 设备 =====
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== 类别映射（必须和训练一致）=====
IDX_TO_CLASS = {
    0: "Anger",
    1: "Contempt",
    2: "disgust",
    3: "fear",
    4: "happy",
    5: "neutral",
    6: "sad",
    7: "surprise",
}
NUM_CLASSES = len(IDX_TO_CLASS)

############################################################
# 二、日志系统
############################################################

def setup_logger() -> logging.Logger:
    os.makedirs(LOG_ROOT, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = os.path.join(LOG_ROOT, f"test_{timestamp}.log")

    logger = logging.getLogger("TestLogger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s"
    )

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)

    return logger

############################################################
# 三、模型定义（与训练完全一致）
############################################################

class ExpressionModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=False,
            num_classes=0
        )

        feature_dim = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x

############################################################
# 四、数据预处理 & DataLoader
############################################################

def build_test_loader():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = ImageFolder(TEST_ROOT, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    return loader, dataset.classes

############################################################
# 五、模型加载
############################################################

def load_model() -> nn.Module:
    model = ExpressionModel(NUM_CLASSES)
    state = torch.load(MODEL_PATH, map_location=DEVICE)

    # 兼容你训练时是否用 payload 包裹
    if "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)

    model.to(DEVICE)
    model.eval()
    return model

############################################################
# 六、评估模块（tqdm + 全指标）
############################################################

@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    class_names: list,
    logger: logging.Logger
) -> Dict:
    logger.info("Start evaluating on full test set")

    all_preds, all_labels = [], []

    progress = tqdm(
        dataloader,
        desc="Evaluating",
        ncols=120,
        unit="batch"
    )

    for images, labels in progress:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        logits = model(images)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    acc = accuracy_score(all_labels, all_preds)

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average=None,
        zero_division=0
    )

    f1_macro = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )[2]

    f1_micro = precision_recall_fscore_support(
        all_labels, all_preds, average="micro", zero_division=0
    )[2]

    f1_weighted = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )[2]

    conf_mat = confusion_matrix(all_labels, all_preds)

    cls_report = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4
    )

    logger.info(f"Accuracy      : {acc:.4f}")
    logger.info(f"F1-macro      : {f1_macro:.4f}")
    logger.info(f"F1-micro      : {f1_micro:.4f}")
    logger.info(f"F1-weighted   : {f1_weighted:.4f}")

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_micro": f1_micro,
        "f1_weighted": f1_weighted,
        "per_class": {
            class_names[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
            for i in range(len(class_names))
        },
        "confusion_matrix": conf_mat.tolist(),
        "classification_report": cls_report
    }

############################################################
# 七、结果保存
############################################################

def save_results(results: Dict):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    os.makedirs(RESULT_ROOT, exist_ok=True)

    json_path = os.path.join(RESULT_ROOT, f"test_result_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    report_path = os.path.join(
        RESULT_ROOT, f"test_classification_report_{timestamp}.txt"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(results["classification_report"])

############################################################
# 八、主入口
############################################################

def main():
    logger = setup_logger()

    logger.info(f"Device     : {DEVICE}")
    logger.info(f"Model path : {MODEL_PATH}")
    logger.info(f"Test data  : {TEST_ROOT}")

    model = load_model()
    test_loader, class_names = build_test_loader()

    logger.info(f"Test samples: {len(test_loader.dataset)}")
    logger.info(f"Num classes : {len(class_names)}")

    results = evaluate(model, test_loader, class_names, logger)
    save_results(results)

    logger.info("Test finished successfully")

############################################################
# 九、脚本入口
############################################################

if __name__ == "__main__":
    main()
