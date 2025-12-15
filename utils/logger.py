import os
import sys
import logging
from datetime import datetime
from typing import Optional


def _get_entry_program_name() -> str:
    try:
        entry = os.path.basename(sys.argv[0])
        name, _ = os.path.splitext(entry)
        return name if name else "program"
    except Exception:
        return "program"


def _get_default_log_dir() -> str:
    """
    默认日志目录：project_root / logs_data
    """
    utils_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(utils_dir)
    return os.path.join(project_root, "logs_data")


def get_logger(
    logger_name: str = "global_logger",
    log_level: int = logging.INFO,
    log_dir: Optional[str] = None
) -> logging.Logger:
    """
    创建并返回 logger（单例）

    日志目录优先级：
    1. 用户传入 log_dir
    2. 默认 project_root / logs_data

    日志文件名：
    程序名_MM.DD_HH-MM-SS.log
    """

    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    logger.propagate = False

    # ---------- 日志目录 ----------
    if log_dir is None:
        log_dir = _get_default_log_dir()

    log_dir = os.path.abspath(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    # ---------- 日志文件 ----------
    program_name = _get_entry_program_name()
    time_str = datetime.now().strftime("%m.%d_%H-%M-%S")
    log_file = os.path.join(log_dir, f"{program_name}_{time_str}.log")

    # ---------- 日志格式 ----------
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ---------- Handler ----------
    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8",
        delay=True
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info("Logger initialized")
    logger.info(f"Log directory: {log_dir}")
    logger.info(f"Log file: {log_file}")

    return logger



"""
使用示例:以train.py为例

# ================= 全局配置区（最前面） =================
LOG_DIR = "./run_logs/train"
LOG_LEVEL = "INFO"
# ========================================================

import logging
from utils.logger import get_logger

logger = get_logger(
    log_dir=LOG_DIR,
    log_level=getattr(logging, LOG_LEVEL)
)


生成目录结构:
run_logs/
└── train/
    └── train_12.14_20-30-15.log

"""