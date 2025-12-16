import os
from torch.utils.data import Dataset
from PIL import Image


class FaceExpressionDataset(Dataset):
    """
    统一支持 Train / Dev / Test 三分法的人脸表情数据集
    """

    def __init__(self, root_dir, split="Train", transform=None):
        """
        Args:
            root_dir: 数据集根目录（例如 ../data）
            split: "Train" | "Dev" | "Test"
            transform: torchvision.transforms
        """
        assert split in ["Train", "Dev", "Test"], \
            "split must be one of ['Train', 'Dev', 'Test']"

        self.split = split
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform

        # ⚠️ 类别映射必须固定，不能乱改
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

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        self.samples = []

        for class_name, label in self.class_to_idx.items():
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append(
                        (os.path.join(class_dir, fname), label)
                    )

        print(f"[{split}] Total samples: {len(self.samples)}")

    @property
    def num_classes(self):
        return len(self.class_to_idx)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        返回标准 PyTorch 形式：
            image: torch.Tensor [C, H, W]
            label: int
        """
        img_path, label = self.samples[idx]

        # 1. 加载图像
        image = Image.open(img_path).convert("RGB")

        # 2. 数据增强 / 归一化
        if self.transform is not None:
            image = self.transform(image)

        # 3. 关键：返回 Tuple，而不是 dict
        return image, label

    def get_class_weight(self):
        """
        计算类别权重（用于 CrossEntropyLoss(weight=...)）
        """
        import torch
        from collections import Counter

        labels = [label for _, label in self.samples]
        counter = Counter(labels)

        total = sum(counter.values())
        weights = []

        for i in range(len(self.class_to_idx)):
            weights.append(total / counter.get(i, 1))

        weights = torch.tensor(weights, dtype=torch.float)
        weights = weights / weights.mean()

        return weights
