"""可选的 OpenAI 兼容 Chat Completions 客户端（仅用标准库）。"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from .config import LLMSettings, get_llm_settings


logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, settings: LLMSettings | None = None) -> None:
        self._explicit_settings = settings

    @property
    def settings(self) -> LLMSettings:
        return self._explicit_settings or get_llm_settings()

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> str | None:
        """调用 /chat/completions；失败返回 None，让上层安全降级到离线规则。"""
        settings = self.settings
        if not settings.enabled:
            return None
        payload: dict[str, Any] = {
            "model": settings.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or settings.max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            f"{settings.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {settings.api_key or 'local'}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, list):  # 少数兼容接口返回内容块数组
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            if not isinstance(content, str) or not content.strip():
                return None
            return content.strip()
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as exc:
            logger.warning("LLM call failed, falling back to offline mode: %s", type(exc).__name__)
            return None
