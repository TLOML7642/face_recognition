import os
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import timm


###############################################
# 一、全局配置区（路径 & 超参数前置，方便统一修改）
###############################################

# ===== 数据路径 =====
DATA_ROOT = "../data"                  # 数据集根目录
TRAIN_DIR = os.path.join(DATA_ROOT, "Train")
VAL_DIR = os.path.join(DATA_ROOT, "Test")

# ===== 模型保存路径 =====
MODEL_DIR = "../models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

# ===== 训练参数 =====
BATCH_SIZE = 32
NUM_WORKERS = 0                     # Windows 可设为 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== 轻量网格搜索参数（CPU 友好）=====
LR_LIST = [1e-3, 5e-4]
WEIGHT_DECAY_LIST = [1e-4]
EPOCHS_LIST = [5]                   # CPU 不建议太大


###############################################
# 二、Dataset：基于 Train / Test 文件夹结构
###############################################

class AffectNetDataset(Dataset):
    """
    适用于以下目录结构：
    root/
        ├── Anger/
        ├── Contempt/
        ├── disgust/
        ├── ...
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        # 固定标签映射（避免因 os.listdir 顺序导致标签错乱）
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

        # 遍历所有类别文件夹
        for class_name, label in self.class_to_idx.items():
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append(
                        (os.path.join(class_dir, fname), label)
                    )

        print(f"[Dataset] {root_dir} samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # 返回 dict，便于后续扩展
        return {
            "image": image,
            "label": label
        }


###############################################
# 三、模型：EfficientNet-B0 + 自定义分类头
###############################################

class ExpressionModel(nn.Module):
    """
    EfficientNet-B0 作为特征提取器
    自定义 MLP 分类头
    """

    def __init__(self, num_classes):
        super().__init__()

        # timm 加载预训练模型，去掉原分类头
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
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
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


###############################################
# 四、单模型训练函数（保存最佳模型）
###############################################

def train_one_model(
    model,
    dataloaders,
    device,
    lr,
    weight_decay,
    epochs
):
    """
    完整训练流程：
    - train / val
    - 保存验证集准确率最高的模型
    """

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    best_acc = 0.0

    for epoch in range(epochs):
        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print("-" * 50)

        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()

            running_loss = 0.0
            running_correct = 0
            total = 0

            loader = dataloaders[phase]
            loop = tqdm(loader, desc=phase, ncols=100)

            for batch in loop:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * images.size(0)
                running_correct += (preds == labels).sum().item()
                total += labels.size(0)

                loop.set_postfix(loss=f"{loss.item():.4f}")

            epoch_loss = running_loss / total
            epoch_acc = running_correct / total

            print(f"{phase} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            # 保存验证集最优模型
            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f">>> 保存最佳模型到 {BEST_MODEL_PATH}")

    print(f"\n训练完成，最佳验证准确率：{best_acc:.4f}")
    return best_acc


###############################################
# 五、轻量网格搜索（CPU 友好）
###############################################

def hyperparameter_search(dataloaders, num_classes):
    print("\n=== 开始轻量超参数搜索 ===")

    best_score = 0.0
    best_params = None

    for lr, wd, ep in itertools.product(
        LR_LIST, WEIGHT_DECAY_LIST, EPOCHS_LIST
    ):
        print(f"\n尝试参数：lr={lr}, wd={wd}, epochs={ep}")

        model = ExpressionModel(num_classes).to(DEVICE)

        acc = train_one_model(
            model=model,
            dataloaders=dataloaders,
            device=DEVICE,
            lr=lr,
            weight_decay=wd,
            epochs=ep
        )

        if acc > best_score:
            best_score = acc
            best_params = (lr, wd, ep)

    print(
        f"\n最佳参数：lr={best_params[0]}, wd={best_params[1]}, epochs={best_params[2]}"
    )
    return best_params


###############################################
# 六、主函数 main()
###############################################

def main():
    print(f"使用设备：{DEVICE}")

    # 创建模型保存目录
    os.makedirs(MODEL_DIR, exist_ok=True)

    ###############################################
    # 数据增强
    ###############################################
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    ###############################################
    # Dataset / DataLoader
    ###############################################
    train_dataset = AffectNetDataset(TRAIN_DIR, transform=train_transform)
    val_dataset = AffectNetDataset(VAL_DIR, transform=val_transform)

    num_classes = len(train_dataset.class_to_idx)
    print(f"检测到类别数：{num_classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    dataloaders = {
        "train": train_loader,
        "val": val_loader
    }

    ###############################################
    # 超参数搜索
    ###############################################
    best_lr, best_wd, best_epochs = hyperparameter_search(
        dataloaders,
        num_classes
    )

    ###############################################
    # 最终训练（使用最佳参数）
    ###############################################
    print("\n=== 使用最佳参数进行最终训练 ===")

    final_model = ExpressionModel(num_classes).to(DEVICE)

    train_one_model(
        model=final_model,
        dataloaders=dataloaders,
        device=DEVICE,
        lr=best_lr,
        weight_decay=best_wd,
        epochs=best_epochs
    )

    print(f"\n流程结束，模型已保存至：{BEST_MODEL_PATH}")


###############################################
# 七、脚本入口
###############################################

if __name__ == "__main__":
    main()
