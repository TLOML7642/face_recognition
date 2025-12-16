import os
import random
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from tqdm import tqdm

from utils.logger import get_logger
from utils.data_model import FaceExpressionDataset


# ============================================================
# 全局配置区（只需要改这里）
# ============================================================
DATA_ROOT = "../data"          # 数据集根目录，内部应包含 Train / Dev / Test 三个子目录
NUM_CLASSES = 8                # 分类类别数，用于模型最后一层输出维度，必须与 Dataset 的类别映射一致

BATCH_SIZE = 32                # 每个 batch 的样本数量，影响显存占用与训练稳定性
EPOCHS = 20                    # 训练总轮数（完整遍历训练集的次数）
LR = 1e-3                      # 学习率，控制参数更新步长，过大会发散，过小会收敛慢
NUM_WORKERS = 4                # DataLoader 子进程数量，用于并行加载数据，通常设为 CPU 核心数的一半左右
SEED = 42                      # 随机种子，用于保证实验可复现（数据顺序、初始化一致）

LOG_DIR = "./run_logs/train"   # 训练日志保存目录（控制台输出 + 文件记录）
LOG_LEVEL = "INFO"             # 日志级别（DEBUG / INFO / WARNING / ERROR）

DEVICE = torch.device(         # 训练所使用的计算设备
    "cuda" if torch.cuda.is_available() else "cpu"
)                               # 优先使用 GPU（CUDA），否则回退到 CPU


# ================= 随机种子 =================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================= 训练一个 epoch =================
def train_one_epoch(model, loader, optimizer, criterion, device, logger, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(
        loader,
        desc=f"Train Epoch [{epoch}]",
        ncols=110,
        leave=False
    )

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += batch_size

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct / total:.4f}"
        })

    avg_loss = total_loss / total
    acc = correct / total

    logger.info(
        f"[Train] Epoch {epoch} | Loss: {avg_loss:.4f} | Acc: {acc:.4f}"
    )


# ================= 验证 / 测试 =================
@torch.no_grad()
def evaluate(model, loader, criterion, device, logger, split="Dev"):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(
        loader,
        desc=f"{split} Eval",
        ncols=110,
        leave=False
    )

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += batch_size

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{correct / total:.4f}"
        })

    avg_loss = total_loss / total
    acc = correct / total

    logger.info(
        f"[{split}] Loss: {avg_loss:.4f} | Acc: {acc:.4f}"
    )

    return acc


# ================= 主函数 =================
def main():
    # -------- logger --------
    logger = get_logger(
        logger_name="train_logger",
        log_dir=LOG_DIR,
        log_level=getattr(logging, LOG_LEVEL)
    )

    logger.info("========== Training Started ==========")

    # -------- seed --------
    set_seed(SEED)
    logger.info(f"Random seed set to {SEED}")

    # -------- device --------
    device = DEVICE
    logger.info(f"Using device: {device}")

    # -------- transforms（官方 EfficientNet 规范） --------
    weights = EfficientNet_B0_Weights.DEFAULT
    train_tf = weights.transforms()
    val_tf = weights.transforms()

    # -------- dataset --------
    train_ds = FaceExpressionDataset(DATA_ROOT, split="Train", transform=train_tf)
    dev_ds = FaceExpressionDataset(DATA_ROOT, split="Dev", transform=val_tf)
    test_ds = FaceExpressionDataset(DATA_ROOT, split="Test", transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    dev_loader = DataLoader(
        dev_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    logger.info(
        f"Dataset loaded | Train: {len(train_ds)} | Dev: {len(dev_ds)} | Test: {len(test_ds)}"
    )

    # -------- model（修复 weights Warning） --------
    model = efficientnet_b0(weights=weights)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )

    model.to(device)
    logger.info("Model: EfficientNet-B0 (ImageNet pretrained)")

    # -------- optimizer & loss --------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    criterion = nn.CrossEntropyLoss()

    # -------- training loop --------
    best_acc = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        logger.info(f"========== Epoch {epoch}/{EPOCHS} ==========")

        train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            logger,
            epoch
        )

        acc = evaluate(
            model,
            dev_loader,
            criterion,
            device,
            logger,
            split="Dev"
        )

        if acc > best_acc:
            best_acc = acc
            torch.save(
                model.state_dict(),
                "checkpoints/best_model.pth"
            )
            logger.info(f"[Best] New best Dev Acc: {best_acc:.4f}")

    # -------- final test --------
    logger.info("========== Final Test ==========")
    evaluate(
        model,
        test_loader,
        criterion,
        device,
        logger,
        split="Test"
    )

    logger.info("========== Training Finished ==========")


if __name__ == "__main__":
    main()
