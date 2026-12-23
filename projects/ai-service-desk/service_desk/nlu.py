"""规则快路径：意图识别与报修槽位抽取。"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


INTENT_LABELS = {
    "policy": "制度问答",
    "repair": "设备报修",
    "ticket_query": "工单进度",
    "account": "账号状态",
    "human": "人工服务",
    "complaint": "投诉建议",
    "greeting": "问候",
    "unknown": "待澄清",
}

REPAIR_SLOT_LABELS = {
    "employee_id": "员工号",
    "department": "所属部门",
    "device_id": "设备编号",
    "symptom": "故障现象",
    "started_at": "发生时间",
    "urgency": "紧急程度",
}
REPAIR_SLOT_ORDER = ["employee_id", "department", "device_id", "symptom", "started_at", "urgency"]

DEPARTMENTS = [
    "人力资源部", "信息技术部", "研发部", "财务部", "市场部", "运维部", "行政部",
    "采购部", "销售部", "法务部", "产品部", "设计部", "客服部", "运营部", "审计部",
]

_DANGER = re.compile(r"冒烟|烧焦|焦味|漏电|电池鼓包|异常发烫|起火|着火")
_GREETING = re.compile(r"^(你好|您好|嗨|哈喽|hello|hi|在吗|早上好|上午好|下午好|晚上好)[!！。.？?~\s]*$", re.I)


def wants_human(text: str) -> bool:
    if re.search(r"人工(?:服务|客服)?(?:的)?(?:电话|热线|时间|几点|怎么联系|联系方式)", text):
        return False
    return bool(
        re.search(
            r"转(?:接)?人工|找人工|要人工|人工客服|真人客服|人工服务(?!时间|电话|热线)|"
            r"(?:^|[，,。\s])(?:请)?人工(?:来|帮|处理)?(?:$|[，,。！!\s])|转坐席|找客服经理",
            text,
            re.I,
        )
    )


def is_complaint(text: str) -> bool:
    return bool(
        re.search(
            r"投诉|举报|差评|服务态度(?:很|太|真)?差|非常不满意|很不满意|我要反映|强烈不满|要求赔偿",
            text,
        )
    )


def classify_intent(text: str) -> dict[str, Any]:
    """返回 intent / confidence / route；得分相同时按业务风险优先。"""
    text = (text or "").strip()
    if wants_human(text):
        return {"intent": "human", "confidence": 0.99, "route": "rule_fastpath"}
    if is_complaint(text):
        return {"intent": "complaint", "confidence": 0.98, "route": "rule_fastpath"}
    if _GREETING.match(text):
        return {"intent": "greeting", "confidence": 0.99, "route": "rule_fastpath"}

    lowered = text.lower()
    scores: dict[str, float] = defaultdict(float)

    # 工单查询
    for pattern, weight in [
        (r"工单.{0,6}(?:进度|状态|到哪|处理|审核|查询|结果)", 4.0),
        (r"(?:查|查询|看|问).{0,8}(?:工单|报修进度|维修进度)", 4.0),
        (r"(?:报修|维修|工单).{0,3}(?:进度|到哪一步|处理到哪)", 3.5),
        (r"(?:我的|查一下|查下).{0,3}工单", 3.0),
        (r"TK[-_\s]?\d{8}[-_\s]?\d{3}", 5.0),
        (r"工单", 1.0),
    ]:
        if re.search(pattern, text, re.I):
            scores["ticket_query"] += weight

    # 账号状态 / 解锁
    for pattern, weight in [
        (r"(?:账号|账户|帐号).{0,5}(?:状态|锁定|被锁|锁住|冻结|异常|解锁)", 4.0),
        (r"(?:查|查询|看看|看一下).{0,8}(?:账号|账户|帐号)", 3.5),
        (r"(?:我的|这个|公司)(?:账号|账户|帐号)", 2.0),
        (r"忘记密码|忘了密码|密码忘了|重置密码|密码过期|密码要过期", 3.5),
        (r"\bMFA\b|多因素认证|账号解锁|账户解锁", 2.5),
        (r"账号|账户|帐号", 0.8),
    ]:
        if re.search(pattern, text, re.I):
            scores["account"] += weight

    # 设备报修：具体故障词权重高
    repair_terms = [
        "无法开机", "开不了机", "不能开机", "打不开机", "屏幕黑屏", "黑屏", "蓝屏", "花屏",
        "屏幕闪烁", "闪屏", "屏幕碎了", "屏幕碎裂", "死机", "自动重启", "频繁掉线", "掉线",
        "无法连接网络", "连不上网", "无法上网", "卡纸", "无法打印", "不能打印", "不打印", "打印不了",
        "键盘失灵", "键盘没反应", "鼠标失灵", "鼠标没反应", "没有声音", "无声", "无法充电",
        "充不进电", "电池鼓包", "异常发烫", "烧焦味", "焦味", "冒烟", "进水", "摔坏",
        "运行缓慢", "很卡", "卡顿", "风扇异响", "有异响", "摄像头无法使用", "麦克风无声",
        "无法识别", "打不开", "坏了", "故障", "失灵", "破损",
    ]
    matched_repair = 0
    for term in repair_terms:
        if term.lower() in lowered:
            matched_repair += 1
            scores["repair"] += 1.7
    for pattern, weight in [
        (r"报修|维修|修电脑|修一下|安排.{0,4}(?:维修|检测)", 1.6),
        (r"(?:电脑|笔记本|打印机|显示器|键盘|鼠标|网络|设备).{0,8}(?:坏|故障|不工作|有问题|用不了)", 1.4),
        (r"(?:电脑|打印机|显示器|键盘|鼠标|电池|风扇).{0,6}(?:响|发烫|慢|卡)", 1.0),
    ]:
        if re.search(pattern, text):
            scores["repair"] += weight

    # 制度 / 流程问答
    for pattern, weight in [
        (r"制度|规定|规范|政策|指南|管理办法|流程|标准|要求|原则", 2.2),
        (r"怎么(?:办|样|申请|安装|连接|查看|设置|恢复|更换|开通|处理)?|如何|多久|多少|哪里|哪些|是否|能不能|可以.{0,8}吗|有什么(?:要求|规定|条件)", 0.7),
        (r"申请|审批|开通|安装|授权|正版|许可证|续期|领用|借用|归还|资产|备份|版本历史|误删|恢复", 0.9),
        (r"VPN|Wi-?Fi|无线|有线网络|邮箱|补丁|系统更新|源代码|密码管理器", 1.0),
        (r"生成式\s*AI|AI\s*工具|人工智能|代码助手|大模型|ChatGPT|Copilot", 1.2),
        (r"输错|错误密码|连续失败|尝试次数|错误次数|锁定|解锁", 1.2),
        (r"服务台.{0,5}(?:时间|电话|热线)|人工(?:客服|服务)?(?:电话|热线|时间|几点)|内部系统|打印机|电脑|账号|密码", 0.8),
    ]:
        if re.search(pattern, text, re.I):
            scores["policy"] += weight

    if not scores:
        # 对“帮我想想”“这个怎么办”之类没有领域词的句子给较低置信度。
        if re.search(r"怎么|如何|什么|为什么|能不能|可以", text):
            return {"intent": "unknown", "confidence": 0.28, "route": "rule_fastpath"}
        return {"intent": "unknown", "confidence": 0.15, "route": "rule_fastpath"}

    priority = {"complaint": 5, "human": 4, "repair": 3, "ticket_query": 2, "account": 2, "policy": 1}
    intent = max(scores, key=lambda name: (scores[name], priority.get(name, 0)))
    top_score = scores[intent]
    # 防止单个泛词（如“电脑”）把闲聊误判成制度问答。
    if top_score < 0.95:
        return {"intent": "unknown", "confidence": round(min(0.39, 0.2 + top_score * 0.15), 2), "route": "rule_fastpath"}
    confidence = round(min(0.95, 0.55 + top_score * 0.075), 2)
    return {"intent": intent, "confidence": confidence, "route": "rule_fastpath"}


def extract_ticket_no(text: str) -> str | None:
    match = re.search(r"TK[-_\s]?(\d{8})[-_\s]?(\d{3})", text or "", re.I)
    return f"TK-{match.group(1)}-{match.group(2)}" if match else None


def extract_employee_id(text: str) -> str | None:
    text = text or ""
    labeled = re.search(
        r"(?:员工号|员工编号|工号|账号|账户|帐号)\s*(?:是|为|:|：)?\s*([A-Za-z]{1,4}\d{4,})",
        text,
        re.I,
    )
    if labeled:
        return labeled.group(1).upper()
    standalone = re.search(
        r"(?<![A-Za-z0-9])(?:IT|FN|MK|EMP|HR|AD|OPS|FIN|MKT)\d{5,}(?![A-Za-z0-9])",
        text,
        re.I,
    )
    return standalone.group(0).upper() if standalone else None


def extract_device_id(text: str) -> str | None:
    text = text or ""
    labeled = re.search(
        r"(?:设备编号|设备号|资产编号|资产号|主机名|电脑编号)\s*(?:是|为|:|：)?\s*([A-Za-z]{2,5}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Za-z0-9]{4,})",
        text,
        re.I,
    )
    if labeled:
        return labeled.group(1).upper()
    standalone = re.search(
        r"(?<![A-Za-z0-9])(?:PC|NB|PR|DT|MON|SW|TP|LT)-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![A-Za-z0-9])",
        text,
        re.I,
    )
    return standalone.group(0).upper() if standalone else None


def extract_department(text: str) -> str | None:
    text = text or ""
    for department in sorted(DEPARTMENTS, key=len, reverse=True):
        if department in text:
            return department
    # 兼容更短的简称，如“研发部”“财务部”已在上表。
    match = re.search(r"(?:部门|属于|来自)\s*(?:是|为|:|：)?\s*([\u4e00-\u9fff]{2,7}(?:部|中心|组))", text)
    if match:
        candidate = match.group(1)
        if candidate not in {"部门", "这个部门", "哪个部门"}:
            return candidate
    return None


def extract_urgency(text: str) -> str | None:
    text = text or ""
    if re.search(r"不紧急|不着急|普通|低优先|低优先|方便时|有空再|时间不急|不急", text):
        return "普通"
    if re.search(r"非常紧急|特别紧急|十分紧急|十万火急|最高优先|立刻|立即|马上|极其紧急", text):
        return "非常紧急"
    if re.search(r"紧急|比较急|很急|挺急|尽快|着急|急用|快点|优先处理|(?:^|[，,。；;\s])急(?:$|[，,。；;！!\s])", text):
        return "紧急"
    if _DANGER.search(text):
        return "非常紧急"
    return None


def extract_started_at(text: str) -> str | None:
    text = text or ""
    labeled = re.search(
        r"(?:发生时间|开始时间|出现时间|出问题的时间)\s*(?:是|为|:|：)?\s*([^，,。；;\n]{1,24})",
        text,
    )
    if labeled:
        value = labeled.group(1).strip(" ，,。；;")
        if value:
            return value[:24]
    # 星期几 / 昨天下午等相对时间
    day = r"(?:今天|昨天|前天|上周|本周|这周|上个?月)"
    period = r"(?:上午|下午|中午|晚上|早上|凌晨|傍晚)?"
    weekday = r"(?:上|本|这)?(?:周|星期|礼拜)[一二三四五六日天]"
    patterns = [
        rf"{weekday}{period}",
        rf"{day}{period}",
        r"\d{1,2}月\d{1,2}[日号]?\s*(?:上午|下午|中午|晚上)?",
        r"\d{1,2}[:：]\d{2}(?:\s*左右)?",
        r"\d+\s*(?:小时|分钟|天)前",
        r"(?:刚刚|刚才|昨晚|今早|今晨)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(0).strip()
    return None


_SYMPTOM_PHRASES = [
    "摄像头无法使用", "无法连接网络", "麦克风无声", "键盘没反应", "鼠标没反应",
    "键盘失灵", "鼠标失灵", "屏幕闪烁", "屏幕碎裂", "屏幕碎了", "屏幕黑屏",
    "无法充电", "充不进电", "电池鼓包", "异常发烫", "风扇异响", "运行缓慢",
    "自动重启", "频繁掉线", "无法打印", "不能打印", "无法识别", "无法开机",
    "开不了机", "不能开机", "打不开机", "打不开", "没反应", "黑屏", "蓝屏", "花屏",
    "闪屏", "死机", "掉线", "连不上网", "无法上网", "卡纸", "不打印", "没有声音",
    "无声", "烧焦味", "焦味", "冒烟", "进水", "漏水", "摔坏", "破损", "异响",
    "很卡", "卡顿", "发烫", "失灵", "坏了", "用不了", "不显示",
]


def extract_symptom(text: str) -> str | None:
    text = text or ""
    found: list[str] = []
    for phrase in sorted(_SYMPTOM_PHRASES, key=len, reverse=True):
        if phrase in text and not any(phrase in existing for existing in found):
            found.append(phrase)
    # 去掉被更长命中词包含的短词
    found = [p for p in found if not any(p != other and p in other for other in found)]
    if found:
        # 保持原文出现顺序
        found.sort(key=text.find)
        return "、".join(found[:4])
    labeled = re.search(
        r"(?:故障现象|症状|现象|问题是|问题为)\s*(?:是|为|:|：)?\s*([^。；;\n]{2,40})",
        text,
    )
    if labeled:
        candidate = re.split(r"[，,]", labeled.group(1))[0].strip(" 。；;")
        if candidate and not re.fullmatch(r"(?:报修|维修|故障|坏了)", candidate):
            return candidate[:40]
    return None


def apply_safety_urgency(slots: dict[str, str], text: str) -> None:
    if _DANGER.search(text or ""):
        slots["urgency"] = "非常紧急"


def parse_repair_slots(text: str) -> dict[str, str]:
    slots: dict[str, str] = {}
    employee_id = extract_employee_id(text)
    department = extract_department(text)
    device_id = extract_device_id(text)
    symptom = extract_symptom(text)
    started_at = extract_started_at(text)
    urgency = extract_urgency(text)
    if employee_id:
        slots["employee_id"] = employee_id
    if department:
        slots["department"] = department
    if device_id:
        slots["device_id"] = device_id
    if symptom:
        slots["symptom"] = symptom
    if started_at:
        slots["started_at"] = started_at
    if urgency:
        slots["urgency"] = urgency
    apply_safety_urgency(slots, text)
    return slots


def missing_repair_slots(slots: dict[str, str]) -> list[str]:
    return [slot for slot in REPAIR_SLOT_ORDER if not slots.get(slot)]


def has_danger_signal(text: str) -> bool:
    return bool(_DANGER.search(text or ""))
