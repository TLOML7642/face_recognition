import os


class Config:
    def __init__(self):
        # 项目根目录（自动获取，不需要手动写）
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 数据路径
        self.data_dir = os.path.join(self.root, "data")
        self.train_dir = os.path.join(self.data_dir, "Train")
        self.test_dir = os.path.join(self.data_dir, "Test")
        self.label_file = os.path.join(self.data_dir, "labels.csv")

        # 训练输出路径（模型、结果等）
        self.model_dir = os.path.join(self.root, "save_model")
        self.result_dir = os.path.join(self.root, "result")

        # 模型保存路径（可按需新增）
        self.best_model_path = os.path.join(self.model_dir, "best_face_model.pth")
        self.last_model_path = os.path.join(self.model_dir, "last_face_model.pth")

        # 训练配置
        self.img_size = 224  # 模型输入尺寸
        self.batch_size = 32
        self.num_workers = 4

        self.learning_rate = 1e-4
        self.num_epochs = 30

        # 类别数量（可以动态计算，也可手动给）
        self.num_classes = 8  # anger、happy 等 8 类

        # 使用哪种 backbone 模型
        self.backbone = "resnet18"  # resnet18 / efficientnet_b0 / mobilenet_v2

        # -----------------------------
        # 数据增强配置（utils/transforms.py）
        # -----------------------------
        self.augmentation = {
            "horizontal_flip": True,
            "rotation": 20,
            "color_jitter": True,
        }

        # 日志配置（utils/logger.py）
        self.log_file = os.path.join(self.root, "result", "train.log")

        # Streamlit 前端相关
        self.streamlit_port = 8501
        self.streamlit_host = "0.0.0.0"

        # 本地服务器（Flask/FastAPI）
        self.server_host = "127.0.0.1"
        self.server_port = 5000

        # 人脸检测模型（可换：dlib、mediapipe、yolov8-face）
        self.face_detector = "mediapipe"


if __name__ == "__main__":
    cfg = Config()
    print("项目根目录:", cfg.root)
    print("训练数据路径:", cfg.train_dir)

