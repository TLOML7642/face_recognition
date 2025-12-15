import os
import itertools
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import timm

# ================= utils =================
from utils.data_model import FaceExpressionDataset
from utils.transforms import build_train_augmentation, build_eval_transform
from utils.metrics import evaluate_classification
from utils.experiment_manager import ExperimentManager

# =========================================================
# 1. 实验配置（⚠️ 所有你可能调的参数都在这里）
# =========================================================

# ---------- 路径 ----------
DATA_ROOT = "../data"
TRAIN_DIR = os.path.join(DATA_ROOT, "Train")
DEV_DIR = os.path.join(DATA_ROOT, "dev")

EXP_ROOT = "../result"
EXP_NAME = "train_efficientnet_b0"

# ---------- 设备 ----------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 训练参数 ----------
BATCH_SIZE = 32
NUM_WORKERS = 0       #数据加载并行度
EPOCHS_LIST = [5]

# ---------- 优化器 ----------
LR_LIST = [1e-3]
WEIGHT_DECAY_LIST = [1e-4]

# ---------- 训练策略 ----------
EVAL_INTERVAL = 20          # 每 N 个 batch 评估一次
FREEZE_EPOCHS = 1           # 冻结 backbone 的 epoch 数
LABEL_SMOOTHING = 0.1
GRAD_CLIP_NORM = 5.0

# ---------- 随机种子 ----------
SEED = 42


# =========================================================
# 2. 模型定义
# =========================================================
class ExpressionModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            num_classes=0
        )

        feat_dim = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.classifier(x)


# =========================================================
# 3. 单轮训练
# =========================================================
def train_one_round(exp, lr, wd, epochs, loaders, train_dataset, num_classes):

    model = ExpressionModel(num_classes).to(DEVICE)

    # ---------- class weight ----------
    class_weight = train_dataset.get_class_weight().to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weight,
        label_smoothing=LABEL_SMOOTHING
    )

    best_f1 = 0.0
    global_step = 0

    for epoch in range(epochs):
        exp.logger.info(f"Epoch [{epoch + 1}/{epochs}]")

        # ---------- 冻结 / 解冻 backbone ----------
        freeze = epoch < FREEZE_EPOCHS
        for p in model.backbone.parameters():
            p.requires_grad = not freeze

        exp.logger.info(
            "Backbone frozen" if freeze else "Backbone unfrozen"
        )

        optimizer = AdamW(
            [
                {"params": model.backbone.parameters(), "lr": lr * 0.05},
                {"params": model.classifier.parameters(), "lr": lr},
            ],
            weight_decay=wd
        )

        model.train()
        loop = tqdm(loaders["train"], ncols=120)

        for batch in loop:
            global_step += 1

            imgs = batch["image"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()

            loop.set_postfix(
                loss=f"{loss.item():.4f}",
                step=global_step
            )

            # ---------- Step 级评估 ----------
            if global_step % EVAL_INTERVAL == 0:
                acc, f1 = evaluate_classification(
                    model,
                    loaders["dev"],
                    device=DEVICE
                )

                exp.logger.info(
                    f"[Eval] step={global_step} | "
                    f"Acc={acc:.4f} | F1={f1:.4f}"
                )

                # ---------- Checkpoint ----------
                if f1 > best_f1:
                    best_f1 = f1
                    exp.save_checkpoint(
                        model=model,
                        metric=f1,
                        step=global_step,
                        epoch=epoch + 1
                    )

    return best_f1


# =========================================================
# 4. 主入口
# =========================================================
def main():
    # ---------- Experiment Manager ----------
    exp = ExperimentManager(
        exp_root=EXP_ROOT,
        exp_name=EXP_NAME,
        seed=SEED
    )

    exp.logger.info(f"Using device: {DEVICE}")

    # ---------- transforms ----------
    train_tf = build_train_augmentation()
    dev_tf = build_eval_transform()

    # ---------- dataset ----------
    train_ds = FaceExpressionDataset(TRAIN_DIR, train_tf)
    dev_ds = FaceExpressionDataset(DEV_DIR, dev_tf)

    loaders = {
        "train": DataLoader(
            train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
        ),
        "dev": DataLoader(
            dev_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
        ),
    }

    num_classes = train_ds.num_classes
    exp.logger.info(f"Num classes: {num_classes}")

    # ---------- 超参搜索 ----------
    round_id = 0
    for lr, wd, ep in itertools.product(
        LR_LIST, WEIGHT_DECAY_LIST, EPOCHS_LIST
    ):
        round_id += 1
        exp.logger.info(
            f"=== Round {round_id} | lr={lr}, wd={wd}, ep={ep} ==="
        )

        best_f1 = train_one_round(
            exp,
            lr,
            wd,
            ep,
            loaders,
            train_ds,
            num_classes
        )

        exp.logger.info(
            f"Round {round_id} finished | Best F1={best_f1:.4f}"
        )


if __name__ == "__main__":
    main()
