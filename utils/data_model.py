import os
from torch.utils.data import Dataset
from PIL import Image

#处理数据,结果直接用于构建dataset

class FaceExpressionDataset(Dataset):
    def __init__(self, root_dir, split="Train", transform=None):
        """
        root_dir: data 目录路径
        split: "Train" 或 "Test"
        transform: torchvision transforms
        """

        assert split in ["Train", "Test"], "split must be 'Train' or 'Test'"

        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform

        # 标签与数字的固定映射（非常重要）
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

        # 遍历类别文件夹
        for class_name, label in self.class_to_idx.items():
            class_dir = os.path.join(self.root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, label))

        print(f"[{split}] Total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label
