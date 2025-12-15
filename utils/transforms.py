#图像增强
# image_augment.py

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def build_train_augmentation(img_size=224):
    """
    训练阶段图像增强策略（表情识别友好）
    """
    return transforms.Compose([

        # 统一尺寸
        transforms.Resize(
            (img_size, img_size),
            interpolation=InterpolationMode.BILINEAR
        ),

        # 随机水平翻转（表情左右对称）
        transforms.RandomHorizontalFlip(p=0.5),

        # 轻微旋转（避免破坏表情）
        transforms.RandomRotation(
            degrees=10,
            interpolation=InterpolationMode.BILINEAR
        ),

        # 颜色扰动（模拟光照变化）
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15,
            hue=0.05
        ),

        # 轻微仿射变换
        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),

        # 转 tensor
        transforms.ToTensor(),
    ])


def build_eval_transform(img_size=224):
    """
    dev / test 阶段（无增强）
    """
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
