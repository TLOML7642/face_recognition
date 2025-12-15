import os
import json
import datetime
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

############################################################
# 一、配置区
############################################################

# ================= 模型 =================
MODEL_PATH = "models/best_model.pth"

# ================= 数据 =================
TEST_ROOT = "../data/Test"
BATCH_SIZE = 32

# ================= 设备 =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ================= 类别映射 =================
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
# 二、模型定义（必须与训练一致）
############################################################

class ExpressionModel(nn.Module):
    def __init__(self, num_classes):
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
# 三、测试集预处理
############################################################

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

############################################################
# 四、模型加载
############################################################

def load_model():
    model = ExpressionModel(NUM_CLASSES)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model

############################################################
# 五、测试 DataLoader
############################################################

def build_test_loader():
    dataset = ImageFolder(
        root=TEST_ROOT,
        transform=test_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    return loader, dataset.classes

############################################################
# 六、评估模块（增强版）
############################################################

@torch.no_grad()
def evaluate_and_save(model, dataloader, class_names):
    """
    对最优模型进行全方位评估，并保存结果
    """
    model.eval()

    all_preds = []
    all_labels = []

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(images)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ================= 核心指标 =================
    acc = accuracy_score(all_labels, all_preds)

    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average=None,
        zero_division=0
    )

    f1_macro = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0
    )[2]

    f1_micro = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="micro",
        zero_division=0
    )[2]

    f1_weighted = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="weighted",
        zero_division=0
    )[2]

    conf_mat = confusion_matrix(all_labels, all_preds)

    cls_report = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4
    )

    # ================= 打印结果 =================
    print("\n================ 最终测试评估结果 ================\n")
    print(f"Overall Accuracy : {acc:.4f}")
    print(f"F1-macro         : {f1_macro:.4f}")
    print(f"F1-micro         : {f1_micro:.4f}")
    print(f"F1-weighted      : {f1_weighted:.4f}\n")

    print("Classification Report:")
    print(cls_report)

    print("Confusion Matrix:")
    print(conf_mat)

    # ================= 保存结果 =================
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    base_dir = os.path.join(
        os.path.dirname(MODEL_PATH),
        "results",
        "test"
    )
    os.makedirs(base_dir, exist_ok=True)

    # 1️⃣ JSON 总结果
    result_json = {
        "timestamp": timestamp,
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
        }
    }

    json_path = os.path.join(
        base_dir,
        f"test_result_{timestamp}.json"
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=4, ensure_ascii=False)

    # 2️⃣ Confusion Matrix CSV
    cm_path = os.path.join(
        base_dir,
        f"test_confusion_matrix_{timestamp}.csv"
    )
    np.savetxt(cm_path, conf_mat, delimiter=",", fmt="%d")

    # 3️⃣ Classification Report TXT
    report_path = os.path.join(
        base_dir,
        f"test_classification_report_{timestamp}.txt"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(cls_report)

    print("\n评估结果已保存至:")
    print(base_dir)

############################################################
# 七、主入口
############################################################

def main():
    print(f"使用设备: {DEVICE}")
    print(f"模型路径: {MODEL_PATH}")
    print(f"测试集路径: {TEST_ROOT}")

    model = load_model()
    test_loader, class_names = build_test_loader()

    print(f"测试样本总数: {len(test_loader.dataset)}")
    print(f"类别数量: {len(class_names)}")

    evaluate_and_save(model, test_loader, class_names)

############################################################
# 八、脚本入口
############################################################

if __name__ == "__main__":
    main()
