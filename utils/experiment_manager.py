#统筹器,方便调用复用代码
# utils/experiment_manager.py

import os
import json
from datetime import datetime


class ExperimentManager:
    """
    实验级管理器：
    - 统一管理日志、checkpoint、最优指标
    - 不参与训练、不计算 loss、不算指标
    """

    def __init__(
        self,
        exp_name: str,
        config: dict,
        logger,
        checkpoint_manager,
        monitor: str = "f1",
        mode: str = "max"
    ):
        """
        Args:
            exp_name: 实验名称（如 affectnet_efficientnet）
            config: 超参数配置 dict
            logger: utils/logger.py 中的 logger
            checkpoint_manager: CheckpointManager 实例
            monitor: 监控指标（默认 f1）
            mode: max / min
        """
        self.exp_name = exp_name
        self.config = config
        self.logger = logger
        self.ckpt = checkpoint_manager

        self.monitor = monitor
        self.mode = mode

        self.best_metric = None
        self.best_step = None
        self.best_epoch = None

        self.start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.logger.info("=" * 60)
        self.logger.info(f"[Experiment] {self.exp_name}")
        self.logger.info(f"[Start Time] {self.start_time}")
        self.logger.info(f"[Config] {json.dumps(self.config, indent=2)}")
        self.logger.info("=" * 60)

    def is_better(self, metric: float) -> bool:
        if self.best_metric is None:
            return True
        if self.mode == "max":
            return metric > self.best_metric
        return metric < self.best_metric

    def update(
        self,
        *,
        model,
        optimizer,
        metrics: dict,
        step: int,
        epoch: int,
        prefix: str = ""
    ):
        """
        更新实验状态：
        - 打印日志
        - 判断是否最优
        - 保存模型（由 checkpoint_manager 决定清理）
        """

        metric_value = metrics.get(self.monitor)
        assert metric_value is not None, f"Metric `{self.monitor}` not found."

        # 1️⃣ 打印评估日志
        metric_str = " | ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        self.logger.info(
            f"[Eval]{prefix} epoch={epoch} step={step} | {metric_str}"
        )

        # 2️⃣ 判断是否最优
        if self.is_better(metric_value):
            prev = self.best_metric
            self.best_metric = metric_value
            self.best_step = step
            self.best_epoch = epoch

            self.logger.info(
                f"[Best] {self.monitor}: {prev} → {metric_value:.4f}"
            )

            # 3️⃣ 保存模型
            filename = (
                f"best_epoch{epoch}_step{step}_"
                f"{self.monitor}_{metric_value:.4f}.pth"
            )

            self.ckpt.save(
                model=model,
                optimizer=optimizer,
                filename=filename,
                metrics=metrics,
                step=step,
                epoch=epoch
            )

    def summary(self):
        """
        训练结束后调用
        """
        self.logger.info("=" * 60)
        self.logger.info("[Experiment Finished]")
        self.logger.info(f"Best {self.monitor}: {self.best_metric}")
        self.logger.info(f"Best Epoch: {self.best_epoch}")
        self.logger.info(f"Best Step: {self.best_step}")
        self.logger.info("=" * 60)
