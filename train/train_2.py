import os
import itertools
from collections import Counter

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import timm

from sklearn.metrics import accuracy_score, f1_score

# =========================================================
# 全局配置
# =========================================================
DATA_ROOT = "../data"
TRAIN_DIR = os.path.join(DATA_ROOT, "Train")
DEV_DIR = os.path.join(DATA_ROOT, "dev")

MODEL_DIR = "../models/train2"
os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 32
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 超参搜索（可扩展）
LR_LIST = [1e-3]
WEIGHT_DECAY_LIST = [1e-4]
EPOCHS_LIST = [5]

EVAL_INTERVAL = 20       # 每 20 个 batch 评估
FREEZE_EPOCHS = 1        # 冻结 backbone 的 epoch 数
LABEL_SMOOTHING = 0.1

# =========================================================
# Dataset
# =========================================================
class AffectNetDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.class_to_idx = {
            "Anger": 0,
            "Contempt": 1,
            "disgust": 2,
            "fear": 3,
            "happy": 4,
            "neutral": 5,
            "sad": 6,
            "surprise": 7,
        }

        self.samples = []
        for cname, label in self.class_to_idx.items():
            cdir = os.path.join(root_dir, cname)
            if not os.path.isdir(cdir):
                continue
            for f in os.listdir(cdir):
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.samples.append((os.path.join(cdir, f), label))

        print(f"[Dataset] {root_dir} samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return {"image": img, "label": label}


# =========================================================
# 计算 class_weight（核心）
# =========================================================
def compute_class_weight(dataset):
    labels = [label for _, label in dataset.samples]
    counter = Counter(labels)
    total = sum(counter.values())
    weights = [total / counter[i] for i in range(len(counter))]
    return torch.tensor(weights, dtype=torch.float)


# =========================================================
# Model
# =========================================================
class ExpressionModel(nn.Module):
    def __init__(self, num_classes):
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
# Dev 评估
# =========================================================
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        imgs = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        logits = model(imgs)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return acc, f1


# =========================================================
# 单轮训练
# =========================================================
def train_one_round(round_id, lr, wd, epochs, loaders, train_dataset, num_classes):
    model = ExpressionModel(num_classes).to(DEVICE)

    # ===== class_weight + label_smoothing =====
    class_weight = compute_class_weight(train_dataset).to(DEVICE)
    criterion = nn.CrossEntropyLoss(
        weight=class_weight,
        label_smoothing=LABEL_SMOOTHING
    )

    best_f1 = 0.0
    global_step = 0

    for epoch in range(epochs):
        print(f"\nEpoch [{epoch+1}/{epochs}]")

        # ===== 冻结 / 解冻 backbone =====
        if epoch < FREEZE_EPOCHS:
            for p in model.backbone.parameters():
                p.requires_grad = False
            print(">> Backbone frozen")
        else:
            for p in model.backbone.parameters():
                p.requires_grad = True
            print(">> Backbone unfrozen")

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            loop.set_postfix(loss=f"{loss.item():.4f}", step=global_step)

            # ===== Step 级评估 =====
            if global_step % EVAL_INTERVAL == 0:
                acc, f1 = evaluate(model, loaders["dev"])
                print(
                    f"[Eval] round={round_id} step={global_step} "
                    f"lr={lr} wd={wd} | DevAcc={acc:.4f} | DevF1={f1:.4f}"
                )

                if f1 > best_f1:
                    best_f1 = f1
                    save_path = os.path.join(
                        MODEL_DIR,
                        f"best_r{round_id}_ep{epoch+1}_step{global_step}_f1{f1:.4f}.pth"
                    )
                    torch.save(model.state_dict(), save_path)
                    print(f">>> 🔥 New Best Model Saved | F1={f1:.4f}")

    return best_f1


# =========================================================
# 主入口
# =========================================================
def main():
    print(f"Using device: {DEVICE}")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    dev_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    train_ds = AffectNetDataset(TRAIN_DIR, train_tf)
    dev_ds = AffectNetDataset(DEV_DIR, dev_tf)

    loaders = {
        "train": DataLoader(train_ds, BATCH_SIZE, True, num_workers=NUM_WORKERS),
        "dev": DataLoader(dev_ds, BATCH_SIZE, False, num_workers=NUM_WORKERS),
    }

    num_classes = len(train_ds.class_to_idx)
    print(f"Num classes: {num_classes}")

    round_id = 0
    for lr, wd, ep in itertools.product(LR_LIST, WEIGHT_DECAY_LIST, EPOCHS_LIST):
        round_id += 1
        print(f"\n=== Round {round_id} | lr={lr}, wd={wd}, ep={ep} ===")
        best_f1 = train_one_round(
            round_id, lr, wd, ep, loaders, train_ds, num_classes
        )
        print(f"Round {round_id} best F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
