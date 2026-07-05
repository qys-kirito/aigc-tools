"""
崩铁AI - 统一日志
支持控制台 + 可选文件输出，通过 config / 环境变量配置。
"""
import logging
import os
import sys

_configured = False


def setup_logging(level=None, log_file=None):
    """初始化根 logger（幂等，重复调用无副作用）"""
    global _configured
    if _configured:
        return logging.getLogger("btai")

    from config import LOG_LEVEL, LOG_FILE

    lvl = (level or LOG_LEVEL or "INFO").upper()
    log_path = log_file if log_file is not None else LOG_FILE

    logger = logging.getLogger("btai")
    logger.setLevel(getattr(logging, lvl, logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(fmt)
        logger.addHandler(console)

        if log_path:
            try:
                os.makedirs(os.path.dirname(log_path), exist_ok=True)
                fh = logging.FileHandler(log_path, encoding="utf-8")
                fh.setFormatter(fmt)
                logger.addHandler(fh)
            except OSError:
                logger.warning("无法创建日志文件: %s", log_path)

    _configured = True
    return logger


def get_logger(name=None):
    """获取子 logger；首次调用时自动 setup"""
    if not _configured:
        setup_logging()
    return logging.getLogger(f"btai.{name}" if name else "btai")
