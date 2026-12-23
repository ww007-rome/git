"""让 Ultralytics 在完全离线、且不写用户目录的情况下运行。

Ultralytics 默认会尝试联网下载 Arial 字体用于绘图。这里改为使用 Windows 自带字体；
缓存目录统一指向项目内，避免触碰用户目录或等待被墙的下载。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType


PROJECT_DIR = Path(__file__).resolve().parent


def configure_environment() -> None:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib"))
    os.environ.setdefault("TORCH_HOME", str(PROJECT_DIR / ".torch-cache"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    for key in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR", "TORCH_HOME"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)


def _local_font_candidates(font: str) -> list[Path]:
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if "Unicode" in font:
        return [fonts_dir / "msyh.ttc", fonts_dir / "simhei.ttf", fonts_dir / "simsun.ttc"]
    return [
        fonts_dir / "arial.ttf",
        fonts_dir / "segoeui.ttf",
        Path(sys.prefix) / "Lib" / "site-packages" / "matplotlib" / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf",
    ]


def load_yolo():
    """导入 YOLO 并替换字体下载函数；返回 ultralytics.YOLO。"""
    configure_environment()
    from ultralytics import YOLO
    import ultralytics.utils.checks as checks

    original = checks.check_font

    def local_check_font(font: str = "Arial.ttf"):
        for candidate in _local_font_candidates(str(font)):
            if candidate.exists():
                return str(candidate)
        # 极端情况下退回 matplotlib 自带字体，保证绝不联网。
        import matplotlib

        fallback = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
        if fallback.exists():
            return str(fallback)
        raise FileNotFoundError(f"未找到可用的本地字体：{font}")

    # data.utils / plotting 等模块可能在 import 时绑定了 check_font 的旧引用。
    for module in list(sys.modules.values()):
        if not isinstance(module, ModuleType) or not module.__name__.startswith("ultralytics"):
            continue
        if getattr(module, "check_font", None) is original:
            setattr(module, "check_font", local_check_font)
    return YOLO
