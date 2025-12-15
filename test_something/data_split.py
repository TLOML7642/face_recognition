import os
import shutil
import math
import random

# =========================
# 配置区
# =========================
DATA_ROOT = "../data"
TEST_DIR = os.path.join(DATA_ROOT, "test")
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
DEV_DIR = os.path.join(DATA_ROOT, "dev")

SHUFFLE = True
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def split_files(files):
    """
    按 3:2:2 拆分（向上取整）
    """
    total = len(files)
    unit = math.ceil(total / 7)

    n_test = min(unit * 3, total)
    n_train = min(unit * 2, total - n_test)
    n_dev = min(unit * 2, total - n_test - n_train)

    test_part = files[:n_test]
    train_part = files[n_test:n_test + n_train]
    dev_part = files[n_test + n_train:n_test + n_train + n_dev]

    return test_part, train_part, dev_part


def check_dir_exists(path):
    """目标目录必须已存在"""
    if not os.path.isdir(path):
        raise RuntimeError(f"目录不存在（请先建好）：{path}")


def main():
    print(f"开始拆分 test 数据: {TEST_DIR}")

    for class_name in os.listdir(TEST_DIR):
        test_class_dir = os.path.join(TEST_DIR, class_name)

        if not os.path.isdir(test_class_dir):
            continue

        print(f"\n处理类别: {class_name}")

        train_class_dir = os.path.join(TRAIN_DIR, class_name)
        dev_class_dir = os.path.join(DEV_DIR, class_name)

        # 强制检查：标签目录必须存在
        check_dir_exists(train_class_dir)
        check_dir_exists(dev_class_dir)

        files = [
            f for f in os.listdir(test_class_dir)
            if f.lower().endswith(VALID_EXT)
        ]

        if not files:
            print("  跳过（该类别下无文件）")
            continue

        if SHUFFLE:
            random.shuffle(files)

        test_part, train_part, dev_part = split_files(files)

        print(
            f"  总数 {len(files)} | "
            f"test={len(test_part)} "
            f"train={len(train_part)} "
            f"dev={len(dev_part)}"
        )

        # 移动到 train
        for fname in train_part:
            shutil.move(
                os.path.join(test_class_dir, fname),
                os.path.join(train_class_dir, fname)
            )

        # 移动到 dev
        for fname in dev_part:
            shutil.move(
                os.path.join(test_class_dir, fname),
                os.path.join(dev_class_dir, fname)
            )

    print("\n全部类别拆分完成。")


if __name__ == "__main__":
    main()
