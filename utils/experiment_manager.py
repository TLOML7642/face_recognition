# utils/experiment_manager.py

import os
import json
import random
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import torch


class ExperimentManager:
    """
    轻量级实验管理器（推荐版本）：
    - 管理实验目录结构
    - 初始化 logger
    - 统一保存 checkpoint
    - 记录最优指标
    """

    def __init__(
        self,
        exp_root: str,
        exp_name: str,
        seed: int = 42,
        monitor: str = "f1",
        mode: str = "max",
    ):
        self.exp_root = Path(exp_root)
        self.exp_name = exp_name
        self.exp_dir = self.exp_root / self.exp_name

        self.monitor = monitor
        self.mode = mode
        self.seed = seed

        # ---------- dirs ----------
        self.log_dir = self.exp_dir / "logs"
        self.ckpt_dir = self.exp_dir / "checkpoints"

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # ---------- seed ----------
        self._set_seed(seed)

        # ---------- logger ----------
        self.logger = self._build_logger()

        # ---------- best record ----------
        self.best_metric = None
        self.best_epoch = None
        self.best_step = None

        self.start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # ---------- header ----------
        self.logger.info("=" * 60)
        self.logger.info(f"[Experiment] {self.exp_name}")
        self.logger.info(f"[Experiment Dir] {self.exp_dir}")
        self.logger.info(f"[Seed] {self.seed}")
        self.logger.info(f"[Start Time] {self.start_time}")
        self.logger.info("=" * 60)

    # =====================================================
    # utils
    # =====================================================
    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _build_logger(self):
        logger = logging.getLogger(self.exp_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if logger.handlers:
            return logger

        log_file = self.log_dir / f"train_{datetime.now().strftime('%m%d_%H%M%S')}.log"

        formatter = logging.Formatter(
            "[%(asctime)s][%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # file handler
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)

        # console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)

        logger.addHandler(fh)
        logger.addHandler(ch)

        return logger

    # =====================================================
    # checkpoint
    # =====================================================
    def is_better(self, metric: float) -> bool:
        if self.best_metric is None:
            return True
        return metric > self.best_metric if self.mode == "max" else metric < self.best_metric

    def save_checkpoint(
        self,
        *,
        model,
        metric: float,
        step: int,
        epoch: int,
        optimizer=None,
    ):
        if not self.is_better(metric):
            return

        prev = self.best_metric
        self.best_metric = metric
        self.best_step = step
        self.best_epoch = epoch

        self.logger.info(
            f"[Best] {self.monitor}: {prev} → {metric:.4f}"
        )

        filename = (
            f"best_epoch{epoch}_step{step}_"
            f"{self.monitor}_{metric:.4f}.pth"
        )

        save_path = self.ckpt_dir / filename

        state = {
            "model": model.state_dict(),
            "metric": metric,
            "epoch": epoch,
            "step": step,
            "seed": self.seed,
        }

        if optimizer is not None:
            state["optimizer"] = optimizer.state_dict()

        torch.save(state, save_path)

        self.logger.info(f"[Checkpoint Saved] {save_path}")

    # =====================================================
    # summary
    # =====================================================
    def summary(self):
        self.logger.info("=" * 60)
        self.logger.info("[Experiment Finished]")
        self.logger.info(f"Best {self.monitor}: {self.best_metric}")
        self.logger.info(f"Best Epoch: {self.best_epoch}")
        self.logger.info(f"Best Step: {self.best_step}")
        self.logger.info("=" * 60)
