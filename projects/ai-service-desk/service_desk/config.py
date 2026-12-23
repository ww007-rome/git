"""应用路径与可选的大模型配置。

默认是零依赖的离线演示模式；配置 OpenAI 兼容接口后，会自动启用模型润色、
摘要和低置信意图兜底。密钥只从环境变量或项目目录下的 .env 读取。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
KB_DIR = BASE_DIR / "kb"
DATA_DIR = Path(os.environ.get("SERVICE_DESK_DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = Path(os.environ.get("SERVICE_DESK_DB_PATH", str(DATA_DIR / "service_desk.sqlite3")))
DOTENV_PATH = BASE_DIR / ".env"


def load_dotenv(path: Path = DOTENV_PATH) -> None:
    """读取简单的 KEY=VALUE 配置；不覆盖进程里已显式设置的环境变量。"""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class LLMSettings:
    enabled: bool
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float
    max_tokens: int

    @property
    def mode_label(self) -> str:
        return f"在线模型 · {self.model}" if self.enabled else "离线演示"

    def public_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "mode": "online" if self.enabled else "offline",
            "mode_label": self.mode_label,
            "model": self.model if self.enabled else None,
            "base_url": self.base_url if self.enabled else None,
        }


def get_llm_settings() -> LLMSettings:
    load_dotenv()
    disabled = os.environ.get("LLM_DISABLED", "").strip().lower() in {"1", "true", "yes", "on"}
    explicit_key = os.environ.get("LLM_API_KEY", "").strip()
    api_key = explicit_key or os.environ.get("DEEPSEEK_API_KEY", "").strip() or os.environ.get(
        "DASHSCOPE_API_KEY", ""
    ).strip()
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()
    if not base_url:
        if os.environ.get("DASHSCOPE_API_KEY") and not os.environ.get("DEEPSEEK_API_KEY"):
            base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            model = model or "qwen-plus"
        else:
            base_url = "https://api.deepseek.com/v1"
            model = model or "deepseek-chat"
    try:
        timeout = float(os.environ.get("LLM_TIMEOUT_SECONDS", "30"))
    except ValueError:
        timeout = 30.0
    try:
        max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "600"))
    except ValueError:
        max_tokens = 600
    # 本地 Ollama 的 OpenAI 兼容端点不要求 API Key。
    local_endpoint = any(host in base_url for host in ("127.0.0.1", "localhost", "::1"))
    enabled = not disabled and bool(base_url and model and (api_key or explicit_key or local_endpoint))
    return LLMSettings(
        enabled=enabled,
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        timeout_seconds=max(3.0, timeout),
        max_tokens=max(64, max_tokens),
    )


RAG_THRESHOLD = float(os.environ.get("RAG_THRESHOLD", "0.55"))
MAX_UNRESOLVED = int(os.environ.get("MAX_UNRESOLVED", "3"))
MAX_MESSAGE_CHARS = 2000


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
