"""在文本落库、生成摘要或送往模型之前进行敏感信息脱敏。"""

from __future__ import annotations

import re


_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # 带标签的密码、口令、验证码：保留标签，抹掉后面的值。
    (
        re.compile(
            r"(?i)(密码|口令|验证码|校验码|动态码|密钥|令牌|password|passwd|pwd|otp|access[_-]?token)"
            r"(\s*(?:是|为|is|=|:|：)\s*|\s+)[^\s，。,；;、]{2,64}"
        ),
        r"\1\2[已脱敏]",
    ),
    (
        re.compile(r"(?i)(authorization|bearer)(\s*[:：]?\s*)[A-Za-z0-9._~+/=-]{8,}"),
        r"\1\2[已脱敏]",
    ),
    (re.compile(r"(?i)\b(?:sk|ak)-[A-Za-z0-9_-]{12,}\b"), "[密钥已脱敏]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号已脱敏]"),
    (re.compile(r"(?<![0-9A-Za-z])\d{17}[\dXx](?![0-9A-Za-z])"), "[证件号已脱敏]"),
    (
        re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
        "[邮箱已脱敏]",
    ),
    # 银行卡号（16–19 位，允许每 4 位一个空格或短横线）。
    (
        re.compile(r"(?<!\d)(?:\d[ -]?){15,18}\d(?!\d)"),
        "[银行卡号已脱敏]",
    ),
]


def redact_sensitive(text: str) -> str:
    """对常见凭据和个人信息做保守替换。

    这是演示级规则脱敏，不能替代生产环境的 DLP。系统提示也会提醒用户
    不要向助手上传真实密码、验证码、身份证号或公司机密。
    """
    cleaned = text or ""
    for pattern, replacement in _PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def contains_sensitive(text: str) -> bool:
    return redact_sensitive(text) != (text or "")
