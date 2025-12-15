#模型保留策略
import os
import json
import torch
from typing import Optional


class CheckpointManager:
    """
    统一管理模型 checkpoint 的保存与清理

    功能：
    - 保留最近 N 个 checkpoint
    - 可选：额外保留 Top-K F1 的 checkpoint
    """

    def __init__(
        self,
        save_dir: str,
        keep_last_n: int = 5,
        keep_best_k: int = 0,
        monitor: str = "f1"
    ):
        """
        Args:
            save_dir (str): checkpoint 保存目录
            keep_last_n (int): 保留最近 N 个 checkpoint（按时间）
            keep_best_k (int): 保留 F1 最优的 K 个 checkpoint（0 表示关闭）
            monitor (str): 监控指标名称（默认 f1）
        """
        self.save_dir = save_dir
        self.keep_last_n = keep_last_n
        self.keep_best_k = keep_best_k
        self.monitor = monitor

        os.makedirs(self.save_dir, exist_ok=True)

    def save(
        self,
        model,
        filename: str,
        metrics: Optional[dict] = None,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        optimizer=None
    ):
        """
        保存模型并触发清理逻辑
        """

        ckpt_path = os.path.join(self.save_dir, filename)

        payload = {
            "model_state": model.state_dict(),
            "metrics": metrics or {},
            "step": step,
            "epoch": epoch,
        }

        if optimizer is not None:
            payload["optimizer_state"] = optimizer.state_dict()

        torch.save(payload, ckpt_path)

        # 同步保存元信息，便于排序与分析
        self._save_meta(ckpt_path, payload)

        self._cleanup()

    def _save_meta(self, ckpt_path: str, payload: dict):
        meta_path = ckpt_path.replace(".pth", ".meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "metrics": payload.get("metrics", {}),
                    "step": payload.get("step"),
                    "epoch": payload.get("epoch"),
                },
                f,
                indent=2
            )

    def _cleanup(self):
        """
        清理旧 checkpoint
        """

        ckpts = [
            f for f in os.listdir(self.save_dir)
            if f.endswith(".pth")
        ]

        if not ckpts:
            return

        ckpt_paths = [
            os.path.join(self.save_dir, f) for f in ckpts
        ]

        # 按时间排序（旧 → 新）
        ckpt_paths.sort(key=os.path.getmtime)

        protected = set()

        # 1️⃣ 保护 Top-K F1
        if self.keep_best_k > 0:
            scored = []
            for path in ckpt_paths:
                meta = self._load_meta(path)
                score = meta.get("metrics", {}).get(self.monitor)
                if score is not None:
                    scored.append((score, path))

            scored.sort(key=lambda x: x[0], reverse=True)
            for _, path in scored[:self.keep_best_k]:
                protected.add(path)

        # 2️⃣ 保留最近 N 个
        recent = ckpt_paths[-self.keep_last_n:]
        protected.update(recent)

        # 3️⃣ 删除其余
        for path in ckpt_paths:
            if path not in protected:
                self._safe_remove(path)

    def _load_meta(self, ckpt_path: str) -> dict:
        meta_path = ckpt_path.replace(".pth", ".meta.json")
        if not os.path.exists(meta_path):
            return {}
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _safe_remove(self, ckpt_path: str):
        """
        同时删除 checkpoint 与 meta 文件
        """
        try:
            os.remove(ckpt_path)
        except FileNotFoundError:
            pass

        meta_path = ckpt_path.replace(".pth", ".meta.json")
        if os.path.exists(meta_path):
            try:
                os.remove(meta_path)
            except FileNotFoundError:
                pass
