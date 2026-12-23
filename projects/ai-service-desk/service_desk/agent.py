"""对话编排：混合意图路由、槽位收集、RAG、工具调用与人工交接。"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from . import config, nlu, repository as repo
from .db import init_db
from .llm import LLMClient
from .privacy import redact_sensitive
from .rag import KnowledgeBase, build_context


class ConversationNotFound(Exception):
    pass


class InvalidMessage(ValueError):
    pass


class ServiceDeskAgent:
    def __init__(self, kb: KnowledgeBase | None = None, llm: LLMClient | None = None) -> None:
        init_db()
        self.kb = kb or KnowledgeBase()
        self.llm = llm or LLMClient()

    # ------------------------------------------------------------------ public API

    def new_conversation(self) -> dict[str, Any]:
        conversation = repo.create_conversation()
        state = self._default_state()
        repo.save_state(conversation["id"], state)
        text, meta = self._greeting(state)
        message = repo.add_message(conversation["id"], "assistant", text, meta)
        return {
            "conversation": conversation,
            "messages": [message],
            "state": self.public_state(state),
            "config": self.public_config(),
        }

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        conversation = repo.get_conversation(conversation_id)
        if not conversation:
            raise ConversationNotFound(conversation_id)
        state = self._merged_state(repo.get_state(conversation_id))
        return {
            "conversation": conversation,
            "messages": repo.get_messages(conversation_id),
            "state": self.public_state(state),
            "config": self.public_config(),
        }

    def public_config(self) -> dict[str, Any]:
        data = self.llm.settings.public_dict()
        data["rag_enabled"] = True
        data["kb_chunks"] = len(self.kb)
        data["kb_documents"] = len(list(config.KB_DIR.glob("*.md")))
        data["rag_threshold"] = config.RAG_THRESHOLD
        return data

    def handle_message(
        self, conversation_id: str, raw_text: str, request_id: str | None = None
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not repo.get_conversation(conversation_id):
            raise ConversationNotFound(conversation_id)
        if request_id:
            cached = repo.get_cached_turn(request_id)
            if cached is not None:
                if cached.get("conversation_id") != conversation_id:
                    raise InvalidMessage("request_id 已用于其他会话")
                return cached
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise InvalidMessage("消息不能为空")
        if len(raw_text) > config.MAX_MESSAGE_CHARS:
            raise InvalidMessage(f"消息过长，请控制在 {config.MAX_MESSAGE_CHARS} 字以内")

        # 用户原文只在本次内存中经过；落库、模型与工单都只用已脱敏版本。
        text = redact_sensitive(raw_text.strip())
        repo.maybe_set_title(conversation_id, text)
        repo.add_message(conversation_id, "user", text, {"redacted": text != raw_text.strip()})
        state = self._merged_state(repo.get_state(conversation_id))
        reply_text, meta = self._respond(conversation_id, state, text)
        message = repo.add_message(conversation_id, "assistant", reply_text, meta)
        repo.save_state(conversation_id, state)
        repo.touch_conversation(conversation_id)

        latency_ms = max(1, int((time.perf_counter() - started) * 1000))
        repo.add_log(
            conversation_id=conversation_id,
            intent=str(meta.get("intent") or "unknown"),
            route=str(meta.get("route") or "unknown"),
            confidence=meta.get("confidence"),
            citations=meta.get("citations") or [],
            latency_ms=latency_ms,
            status=str(meta.get("status") or "answered"),
            detail=str(meta.get("detail") or ""),
        )
        response = {
            "conversation_id": conversation_id,
            "message": message,
            "messages": [message],
            "state": self.public_state(state),
        }
        if request_id:
            repo.save_cached_turn(request_id, conversation_id, response)
        return response

    # ------------------------------------------------------------------ state helpers

    @staticmethod
    def _default_state() -> dict[str, Any]:
        return {
            "flow": None,
            "intent": None,
            "intent_label": None,
            "confidence": None,
            "route": None,
            "citations": [],
            "slots": {},
            "missing_slots": [],
            "draft_summary": "",
            "unresolved": 0,
            "awaiting_human": False,
            "handoff_no": None,
            "last_ticket_no": None,
        }

    def _merged_state(self, raw: dict[str, Any]) -> dict[str, Any]:
        state = self._default_state()
        state.update(raw or {})
        return state

    def public_state(self, state: dict[str, Any]) -> dict[str, Any]:
        slots = state.get("slots") or {}
        slot_progress = [
            {
                "key": key,
                "label": nlu.REPAIR_SLOT_LABELS[key],
                "value": slots.get(key, ""),
                "done": bool(slots.get(key)),
            }
            for key in nlu.REPAIR_SLOT_ORDER
        ]
        handoff = None
        if state.get("handoff_no"):
            handoff = repo.get_handoff(state["handoff_no"])
        return {
            "flow": state.get("flow"),
            "intent": state.get("intent"),
            "intent_label": state.get("intent_label") or "等待提问",
            "confidence": state.get("confidence"),
            "route": state.get("route"),
            "citations": state.get("citations") or [],
            "slots": slots,
            "slot_progress": slot_progress,
            "missing_slots": [
                {"key": key, "label": nlu.REPAIR_SLOT_LABELS[key]}
                for key in state.get("missing_slots") or []
            ],
            "draft_summary": state.get("draft_summary") or "",
            "unresolved": state.get("unresolved", 0),
            "awaiting_human": bool(state.get("awaiting_human")),
            "handoff_no": state.get("handoff_no"),
            "handoff": handoff,
            "last_ticket_no": state.get("last_ticket_no"),
        }

    @staticmethod
    def _reset_flow(state: dict[str, Any]) -> None:
        state["flow"] = None
        state["slots"] = {}
        state["missing_slots"] = []
        state["draft_summary"] = ""

    def _emit(
        self,
        state: dict[str, Any],
        text: str,
        *,
        intent: str,
        route: str,
        confidence: float | None,
        status: str,
        citations: list[dict[str, Any]] | None = None,
        **extra: Any,
    ) -> tuple[str, dict[str, Any]]:
        label = nlu.INTENT_LABELS.get(intent, intent)
        state["intent"] = intent
        state["intent_label"] = label
        state["route"] = route
        state["confidence"] = confidence
        state["citations"] = citations or []
        meta: dict[str, Any] = {
            "intent": intent,
            "intent_label": label,
            "route": route,
            "confidence": confidence,
            "status": status,
            "citations": citations or [],
        }
        meta.update(extra)
        return text, meta

    # ------------------------------------------------------------------ conversation router

    def _respond(
        self, conversation_id: str, state: dict[str, Any], text: str
    ) -> tuple[str, dict[str, Any]]:
        if re.fullmatch(r"(?:返回)?主菜单[。！!]*", text):
            self._reset_flow(state)
            state["unresolved"] = 0
            return self._greeting(state)

        # 已在人工队列：不重复建单；若人工已解决则释放会话，可继续咨询。
        if state.get("awaiting_human"):
            handoff = repo.get_handoff(state.get("handoff_no") or "")
            if (
                handoff and handoff["status"] == "处理中"
                and re.search(r"已解决|解决了|谢谢.*(?:可以|好了)|问题.*解决", text)
            ):
                repo.update_handoff_status(handoff["handoff_no"], "已解决")
                state["awaiting_human"] = False
                state["handoff_no"] = None
                state["unresolved"] = 0
                return self._emit(
                    state, "很高兴问题已经解决，本次人工移交已关闭。如果还有其他 IT 问题，随时告诉我。",
                    intent="human", route="handoff_closed", confidence=1.0,
                    status="resolved", quick_replies=["返回主菜单"],
                )
            if handoff and handoff["status"] == "已解决":
                state["awaiting_human"] = False
                state["handoff_no"] = None
                state["unresolved"] = 0
            else:
                if handoff and handoff["status"] == "处理中":
                    message = (
                        f"人工客服 {handoff['assignee']} 已接手移交单 {handoff['handoff_no']}，"
                        "请直接补充问题或材料，我会继续记录在当前会话中。"
                    )
                else:
                    message = (
                        f"你的问题已在人工队列中（移交单 {state.get('handoff_no')}），"
                        "请稍候；如需补充信息可直接发送，我会一并保留。"
                    )
                extra: dict[str, Any] = {"handoff": handoff}
                if handoff and handoff["status"] == "处理中":
                    extra["quick_replies"] = ["谢谢，已解决"]
                return self._emit(
                    state, message, intent="human", route="handoff_waiting",
                    confidence=1.0, status="handoff", **extra,
                )

        # 任何阶段都可以明确要求人工；投诉按高优先级直接建移交单。
        if nlu.wants_human(text):
            return self._handoff(
                conversation_id, state, text, trigger_code="user_request",
                trigger_reason="用户主动要求转人工", priority="中",
                intent="human", confidence=0.99,
            )
        if nlu.is_complaint(text):
            return self._handoff(
                conversation_id, state, text, trigger_code="complaint",
                trigger_reason="投诉 / 强烈不满，高优先级", priority="高",
                intent="complaint", confidence=0.98,
            )

        flow = state.get("flow")
        if flow == "repair_collect":
            return self._continue_repair_collect(conversation_id, state, text)
        if flow == "repair_confirm":
            return self._continue_repair_confirm(conversation_id, state, text)
        if flow == "ticket_id":
            return self._continue_ticket_query(conversation_id, state, text)
        if flow == "account_id":
            return self._continue_account_query(conversation_id, state, text)

        classification = self._classify(text)
        intent = classification["intent"]
        confidence = float(classification["confidence"])
        route = classification["route"]

        if intent == "greeting":
            state["unresolved"] = 0
            return self._greeting(state)
        if intent == "policy":
            return self._answer_policy(conversation_id, state, text, confidence, route)
        if intent == "repair":
            state["unresolved"] = 0
            self._reset_flow(state)
            state["flow"] = "repair_collect"
            return self._continue_repair_collect(conversation_id, state, text, new_request=True)
        if intent == "ticket_query":
            state["unresolved"] = 0
            ticket_no = nlu.extract_ticket_no(text)
            if ticket_no:
                return self._ticket_lookup(conversation_id, state, ticket_no, confidence, route)
            state["flow"] = "ticket_id"
            sample = self._sample_ticket_no(state)
            message = (
                "可以，我来帮你查工单进度。请发送工单号（形如 TK-20261218-001），"
                f"例如：{sample}。"
            )
            return self._emit(
                state, message, intent="ticket_query", route="slot_filling",
                confidence=confidence, status="awaiting_input",
                quick_replies=[sample],
            )
        if intent == "account":
            state["unresolved"] = 0
            employee_id = nlu.extract_employee_id(text)
            if employee_id:
                return self._account_lookup(conversation_id, state, employee_id, confidence, route)
            state["flow"] = "account_id"
            return self._emit(
                state,
                "可以帮你查询账号状态（只读）。请提供员工号，例如 IT2026001；"
                "查询结果仅用于演示，不会修改账号或解锁。",
                intent="account", route="slot_filling", confidence=confidence,
                status="awaiting_input", quick_replies=["IT2026001"],
            )
        if intent in {"human", "complaint"}:
            # 理论上前面已处理，这里保留防御式分支。
            return self._handoff(
                conversation_id, state, text, trigger_code=intent,
                trigger_reason="用户主动要求转人工" if intent == "human" else "投诉 / 强烈不满，高优先级",
                priority="中" if intent == "human" else "高",
                intent=intent, confidence=confidence,
            )
        return self._clarify_or_handoff(
            conversation_id, state, text,
            message="我还没完全理解你的问题。你可以换一种说法，或告诉我你想办理的事项：制度咨询、设备报修、查工单、查账号状态。",
            intent="unknown", route=route, confidence=confidence, status="unresolved",
        )

    # ------------------------------------------------------------------ greeting & classification

    def _suggestions(self) -> list[dict[str, str]]:
        return [
            {
                "title": "密码多久需要更换？", "subtitle": "信息安全 · 制度问答",
                "text": "公司制度规定密码多久需要更换一次？", "icon": "shield",
            },
            {
                "title": "电脑无法开机怎么报修？", "subtitle": "设备报修 · 多轮收集",
                "text": "我的笔记本电脑无法开机，想报修。", "icon": "tool",
            },
            {
                "title": "查一下示例工单进度", "subtitle": "工单查询 · 实时数据",
                "text": f"帮我查工单 {self._sample_ticket_no(None)} 的进度", "icon": "ticket",
            },
            {
                "title": "账号被锁了怎么办？", "subtitle": "账号状态 · 只读查询",
                "text": "我的账号被锁了，应该怎么办？", "icon": "key",
            },
            {
                "title": "公司对 AI 工具怎么规定？", "subtitle": "生成式 AI · 合规使用",
                "text": "公司对使用AI工具有什么规定？", "icon": "spark",
            },
        ]

    def _greeting(self, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if state.get("awaiting_human"):
            return self._emit(
                state, "你当前仍在人工队列中，已有客服会接着处理。请稍候；人工标记解决后即可开始新的咨询。",
                intent="human", route="handoff_waiting", confidence=1.0,
                status="handoff", quick_replies=[],
            )
        text = (
            "你好，我是企服台 IT 智能助手。我可以帮你查 IT 制度、报修设备、查询工单进度和账号状态。"
            "下面的问题可以直接点，也可以输入你想办理的事项。"
        )
        return self._emit(
            state, text, intent="greeting", route="greeting",
            confidence=1.0, status="greeted", suggestions=self._suggestions(),
            quick_replies=[], question_examples=[],
        )

    def _classify(self, text: str) -> dict[str, Any]:
        result = nlu.classify_intent(text)
        if result["intent"] != "unknown" or not self.llm.enabled:
            return result
        allowed = ["policy", "repair", "ticket_query", "account", "complaint", "human", "greeting", "unknown"]
        answer = self.llm.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是企业 IT 服务台的意图分类器。只返回 JSON："
                        '{"intent":"类别"}。类别只能是：' + "、".join(allowed) +
                        "。不要解释，不要补充信息。"
                    ),
                },
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_tokens=40,
        )
        if answer:
            match = re.search(r'"intent"\s*:\s*"([a-z_]+)"', answer)
            if match and match.group(1) in allowed and match.group(1) != "unknown":
                return {"intent": match.group(1), "confidence": 0.72, "route": "llm_classifier"}
        return result

    # ------------------------------------------------------------------ RAG policy Q&A

    def _answer_policy(
        self, conversation_id: str, state: dict[str, Any], text: str,
        confidence: float, route: str,
    ) -> tuple[str, dict[str, Any]]:
        hits = self.kb.search(text, top_k=4, threshold=config.RAG_THRESHOLD)
        if not hits:
            return self._clarify_or_handoff(
                conversation_id, state, text,
                message=(
                    "我在现有知识库中没有找到足够可靠的依据，不能贸然回答。"
                    "你可以换一种说法、补充具体制度名称，或回复“转人工”由人工客服协助确认。"
                ),
                intent="policy", route="rag_low_confidence", confidence=0.25,
                status="abstained", detail="RAG 相关度低于阈值",
            )
        citations = self.kb.citations(hits)
        retrieval_confidence = float(hits[0]["confidence"])
        answer = self.kb.extractive_answer(text, hits)
        final_route = "rag_extractive"
        detail = f"BM25 top1={hits[0]['score']:.2f}"
        if self.llm.enabled:
            generated = self._llm_rag_answer(text, hits)
            if generated:
                answer = generated
                final_route = "rag_llm"
                detail = f"BM25 top1={hits[0]['score']:.2f}; LLM 生成并校验引用"
        state["unresolved"] = 0
        return self._emit(
            state, answer, intent="policy", route=final_route,
            confidence=retrieval_confidence, status="answered",
            citations=citations, detail=detail, quick_replies=["转人工"],
            intent_confidence=confidence, intent_route=route,
        )

    def _llm_rag_answer(self, question: str, hits: list[dict[str, Any]]) -> str | None:
        system = (
            "你是企业 IT 服务台知识问答助手。只能根据给出的【知识片段】回答，不得使用模型自身知识补充事实。"
            "每个事实结论后必须标注对应的片段编号，例如 [1]。如果片段不足以回答，只输出 INSUFFICIENT_EVIDENCE。"
            "回答简洁准确，使用中文，不要编造链接、电话、数字或政策。"
        )
        user = f"【知识片段】\n{build_context(hits)}\n\n【用户问题】\n{question}"
        answer = self.llm.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.05,
        )
        if not answer or "INSUFFICIENT_EVIDENCE" in answer:
            return None
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        if not cited or any(n < 1 or n > len(hits) for n in cited):
            return None
        return answer.strip()

    # ------------------------------------------------------------------ repair slot-filling

    def _sample_ticket_no(self, state: dict[str, Any] | None) -> str:
        if state and state.get("last_ticket_no"):
            return state["last_ticket_no"]
        tickets = repo.list_tickets(limit=20)
        if not tickets:
            return "TK-20261218-001"
        for ticket in tickets:
            if ticket["status"] in {"待受理", "处理中"} and ticket["ticket_no"] != "TK-20261219-002":
                return ticket["ticket_no"]
        return tickets[0]["ticket_no"]

    def _missing_quick_replies(self, missing: list[str]) -> list[str]:
        if not missing:
            return []
        mapping = {
            "employee_id": ["IT2026001"],
            "department": ["研发部", "财务部", "行政部"],
            "device_id": ["PC-2024-018"],
            "symptom": ["无法开机", "屏幕黑屏", "打印机卡纸"],
            "started_at": ["今天上午", "昨天下午", "上周五"],
            "urgency": ["普通", "紧急", "非常紧急"],
        }
        return mapping.get(missing[0], [])

    def _slot_filling_reply(self, state: dict[str, Any], new_request: bool = False) -> tuple[str, dict[str, Any]]:
        slots = state["slots"]
        missing = nlu.missing_repair_slots(slots)
        state["missing_slots"] = missing
        state["flow"] = "repair_collect"
        if not slots:
            text = (
                "好的，我来帮你报修。请一次性提供：员工号、所属部门、设备编号、故障现象、"
                "发生时间和紧急程度；也可以一项一项告诉我。"
            )
        elif missing:
            recorded_bits = []
            for key in nlu.REPAIR_SLOT_ORDER:
                if slots.get(key):
                    recorded_bits.append(f"{nlu.REPAIR_SLOT_LABELS[key]}：{slots[key]}")
            missing_labels = "、".join(nlu.REPAIR_SLOT_LABELS[key] for key in missing)
            lead = "好的，我来帮你报修。" if new_request else "已记录。"
            text = f"{lead}{'；'.join(recorded_bits)}。还需要补充：{missing_labels}。"
        else:
            text = ""
        quick = self._missing_quick_replies(missing)
        extra: dict[str, Any] = {
            "slots": slots, "missing_slots": missing, "quick_replies": quick,
        }
        if missing:
            return self._emit(
                state, text, intent="repair", route="slot_filling",
                confidence=0.95, status="slot_pending", **extra,
            )
        # 六项齐全 → 进入人工确认，绝不自动创建写入型工单。
        state["flow"] = "repair_confirm"
        state["missing_slots"] = []
        state["draft_summary"] = self._summarize_slots(slots, text="")
        extra["quick_replies"] = ["确认创建", "取消报修"]
        notice = ""
        if nlu.has_danger_signal(" ".join(str(v) for v in slots.values())):
            notice = "\n安全提示：设备出现疑似烧焦、冒烟或电池异常时，请立即停止使用并断开电源，远离易燃物，不要自行拆机。"
        text = (
            "信息已收集完整，请核对报修摘要：\n"
            f"{state['draft_summary']}\n"
            "回复“确认创建”提交工单；如需放弃请回复“取消报修”。" + notice
        )
        return self._emit(
            state, text, intent="repair", route="slot_confirm",
            confidence=0.98, status="awaiting_confirmation",
            draft_summary=state["draft_summary"], **extra,
        )

    def _continue_repair_collect(
        self, conversation_id: str, state: dict[str, Any], text: str, new_request: bool = False
    ) -> tuple[str, dict[str, Any]]:
        if re.search(r"^(取消|算了|不用了|不报了|先不报了|取消报修|放弃|不修了|退出报修)[。！!]*$", text):
            self._reset_flow(state)
            return self._emit(
                state, "好的，已取消本次报修登记，没有创建工单。还有其他需要帮忙的吗？",
                intent="repair", route="slot_cancel", confidence=1.0,
                status="cancelled", quick_replies=["密码多久需要更换？", "转人工"],
            )
        if self._maybe_switch_intent(text, {"ticket_query", "account", "policy"}):
            self._reset_flow(state)
            return self._respond(conversation_id, state, text)
        slots = state.get("slots") or {}
        found = nlu.parse_repair_slots(text)
        slots.update(found)
        nlu.apply_safety_urgency(slots, text)
        state["slots"] = slots
        return self._slot_filling_reply(state, new_request=new_request)

    def _summarize_slots(self, slots: dict[str, str], text: str) -> str:
        template = (
            f"【报修摘要】{slots.get('department', '')}员工 {slots.get('employee_id', '')} 反馈设备 "
            f"{slots.get('device_id', '')} 自 {slots.get('started_at', '')} 起出现"
            f"{slots.get('symptom', '') or '故障'}，紧急程度：{slots.get('urgency', '')}。"
        )
        if not self.llm.enabled:
            return template
        answer = self.llm.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "你是 IT 服务台的报修摘要助手。只根据提供的槽位写一句话事实性摘要，"
                        "不得推测故障原因，不得补充未提供的设备、时间、员工或风险信息。"
                        "保留全部槽位值，使用中文，以“【报修摘要】”开头。"
                    ),
                },
                {"role": "user", "content": json.dumps(slots, ensure_ascii=False)},
            ],
            temperature=0.05,
            max_tokens=220,
        )
        return answer.strip() if answer and len(answer.strip()) <= 360 else template

    def _continue_repair_confirm(
        self, conversation_id: str, state: dict[str, Any], text: str
    ) -> tuple[str, dict[str, Any]]:
        if re.search(r"取消|不用了|算了|放弃|不报了|返回|重来|填错|修改|更正|改一下", text):
            self._reset_flow(state)
            return self._emit(
                state, "好的，本次报修已取消，没有创建工单。你可以重新发送“设备报修”，把正确信息告诉我。",
                intent="repair", route="slot_cancel", confidence=1.0, status="cancelled",
            )
        confirm_text = re.sub(r"\s+", "", text)
        is_confirm = bool(
            re.fullmatch(r"(?:确认创建|确认提交|提交工单|确定创建|确认|确定|提交|创建|是的|好的|可以|没问题|对|是)[。！!~～]*", confirm_text)
            or re.search(r"确认创建|确认提交|提交工单|确定创建|同意创建", confirm_text)
        )
        if is_confirm:
            slots = state.get("slots") or {}
            if nlu.missing_repair_slots(slots):
                state["flow"] = "repair_collect"
                return self._slot_filling_reply(state)
            ticket = repo.create_ticket(
                conversation_id=conversation_id,
                employee_id=slots["employee_id"], department=slots["department"],
                device_id=slots["device_id"], symptom=slots["symptom"],
                started_at=slots["started_at"], urgency=slots["urgency"],
                summary=state.get("draft_summary") or self._summarize_slots(slots, ""),
            )
            state["last_ticket_no"] = ticket["ticket_no"]
            self._reset_flow(state)
            state["unresolved"] = 0
            assignee_text = ticket["assignee"] or "待分配"
            message = (
                f"工单创建成功，工单号：{ticket['ticket_no']}。\n"
                f"当前状态：{ticket['status']}；紧急程度：{ticket['urgency']}；处理人：{assignee_text}。\n"
                f"{ticket['summary']}\n"
                f"请保存工单号。发送“查工单 {ticket['ticket_no']}”可随时查询进度。"
            )
            return self._emit(
                state, message, intent="repair", route="tool.create_ticket",
                confidence=1.0, status="ticket_created", ticket=ticket,
                quick_replies=[f"查工单 {ticket['ticket_no']}", "返回主菜单"],
            )
        if self._maybe_switch_intent(text, {"ticket_query", "account", "policy"}):
            self._reset_flow(state)
            return self._respond(conversation_id, state, text)
        return self._emit(
            state, "请回复“确认创建”提交工单，或回复“取消报修”放弃本次登记。如需更正信息，可回复“修改”。",
            intent="repair", route="slot_confirm", confidence=0.98,
            status="awaiting_confirmation", draft_summary=state.get("draft_summary", ""),
            slots=state.get("slots") or {}, missing_slots=[],
            quick_replies=["确认创建", "取消报修"],
        )

    # ------------------------------------------------------------------ ticket & account tools

    def _ticket_lookup(
        self, conversation_id: str, state: dict[str, Any], ticket_no: str,
        confidence: float = 1.0, route: str = "rule_fastpath",
    ) -> tuple[str, dict[str, Any]]:
        ticket = repo.get_ticket(ticket_no)
        if not ticket:
            state["flow"] = "ticket_id"
            return self._clarify_or_handoff(
                conversation_id, state, ticket_no,
                message=(
                    f"没有查到工单 {ticket_no}。请检查工单号是否完整，格式形如 TK-20261218-001；"
                    "也可以回复“转人工”由客服协助查询。"
                ),
                intent="ticket_query", route="tool.get_ticket", confidence=confidence,
                status="unresolved", detail="ticket_not_found",
                quick_replies=[self._sample_ticket_no(state), "转人工"],
            )
        state["flow"] = None
        state["unresolved"] = 0
        state["last_ticket_no"] = ticket["ticket_no"]
        assignee = ticket["assignee"] or "待分配"
        message = (
            f"工单 {ticket['ticket_no']} 当前状态：{ticket['status']}。\n"
            f"紧急程度：{ticket['urgency']}；处理人：{assignee}；设备：{ticket['device_id']}。\n"
            f"故障摘要：{ticket['summary']}\n"
            f"提交时间：{ticket['created_at'][:16].replace('T', ' ')}；"
            f"最近更新：{ticket['updated_at'][:16].replace('T', ' ')}。"
        )
        return self._emit(
            state, message, intent="ticket_query", route="tool.get_ticket",
            confidence=1.0, status="ticket_found", ticket=ticket,
            quick_replies=["转人工", "返回主菜单"],
        )

    def _continue_ticket_query(
        self, conversation_id: str, state: dict[str, Any], text: str
    ) -> tuple[str, dict[str, Any]]:
        if re.search(r"^(取消|算了|不用了|返回|退出|不查了)[。！!]*$", text):
            state["flow"] = None
            return self._emit(
                state, "好的，已退出工单查询。还需要办理其他事项吗？", intent="ticket_query",
                route="slot_cancel", confidence=1.0, status="cancelled",
            )
        ticket_no = nlu.extract_ticket_no(text)
        if ticket_no:
            return self._ticket_lookup(conversation_id, state, ticket_no)
        # 用户改问别的事项：跳出当前槽位，继续正常路由。
        if self._maybe_switch_intent(text, {"policy", "repair", "account"}):
            state["flow"] = None
            return self._respond(conversation_id, state, text)
        return self._emit(
            state, "请发送要查询的工单号，格式形如 TK-20261218-001。",
            intent="ticket_query", route="slot_filling", confidence=0.95,
            status="awaiting_input", quick_replies=[self._sample_ticket_no(state)],
        )

    def _account_lookup(
        self, conversation_id: str, state: dict[str, Any], employee_id: str,
        confidence: float = 1.0, route: str = "rule_fastpath",
    ) -> tuple[str, dict[str, Any]]:
        account = repo.get_account(employee_id)
        if not account:
            state["flow"] = "account_id"
            return self._clarify_or_handoff(
                conversation_id, state, employee_id,
                message=(
                    f"没有查到工号 {employee_id} 的演示账号。请检查工号是否正确，"
                    "或回复“转人工”由人工客服核实。"
                ),
                intent="account", route="tool.get_account", confidence=confidence,
                status="unresolved", detail="account_not_found",
                quick_replies=["IT2026001", "转人工"],
            )
        state["flow"] = None
        state["unresolved"] = 0
        mfa = "已开启" if account["mfa_enabled"] else "未开启"
        lines = [
            f"工号 {account['employee_id']} 的账号状态：{account['status']}。",
            f"所属部门：{account['department']}；MFA：{mfa}；密码将在 {account['password_expires_in_days']} 天后到期。",
        ]
        if account["status"] == "已锁定":
            lines.append(
                f"锁定原因：{account['locked_reason']}。通常 30 分钟后自动解锁；"
                "如急需解锁，请回复“转人工”核验身份，IT 不会向你索要密码或验证码。"
            )
        elif account["password_expires_in_days"] <= 7:
            lines.append("密码即将到期，请尽快通过自助服务门户更换。")
        elif not account["mfa_enabled"]:
            lines.append("当前未开启 MFA，建议尽快在账号安全中心开启多因素认证。")
        else:
            lines.append("账号当前可正常使用。本查询只读，不会修改密码、权限或解锁状态。")
        safe_account = {
            key: account[key] for key in (
                "employee_id", "name", "department", "status", "locked_reason",
                "password_expires_in_days", "mfa_enabled",
            )
        }
        return self._emit(
            state, "\n".join(lines), intent="account", route="tool.get_account",
            confidence=1.0, status="account_found", account=safe_account,
            quick_replies=["转人工", "返回主菜单"],
        )

    def _continue_account_query(
        self, conversation_id: str, state: dict[str, Any], text: str
    ) -> tuple[str, dict[str, Any]]:
        if re.search(r"^(取消|算了|不用了|返回|退出|不查了)[。！!]*$", text):
            state["flow"] = None
            return self._emit(
                state, "好的，已退出账号状态查询。还需要办理其他事项吗？", intent="account",
                route="slot_cancel", confidence=1.0, status="cancelled",
            )
        employee_id = nlu.extract_employee_id(text)
        if employee_id:
            return self._account_lookup(conversation_id, state, employee_id)
        if self._maybe_switch_intent(text, {"policy", "repair", "ticket_query"}):
            state["flow"] = None
            return self._respond(conversation_id, state, text)
        return self._emit(
            state, "请提供要查询的员工号，例如 IT2026001；演示账号为虚构数据。",
            intent="account", route="slot_filling", confidence=0.95,
            status="awaiting_input", quick_replies=["IT2026001"],
        )

    @staticmethod
    def _maybe_switch_intent(text: str, allowed: set[str]) -> bool:
        """槽位收集过程中允许用户改办另一件事，不把新诉求硬塞进旧槽位。"""
        if len(text.strip()) <= 2:
            return False
        result = nlu.classify_intent(text)
        return result["intent"] in allowed and float(result["confidence"]) >= 0.65

    # ------------------------------------------------------------------ fallback & handoff

    def _clarify_or_handoff(
        self,
        conversation_id: str,
        state: dict[str, Any],
        text: str,
        *,
        message: str,
        intent: str,
        route: str,
        confidence: float | None,
        status: str,
        detail: str = "",
        **extra: Any,
    ) -> tuple[str, dict[str, Any]]:
        state["unresolved"] = int(state.get("unresolved", 0)) + 1
        if state["unresolved"] >= config.MAX_UNRESOLVED:
            return self._handoff(
                conversation_id, state, text, trigger_code="consecutive_unresolved",
                trigger_reason=f"连续 {config.MAX_UNRESOLVED} 轮未解决", priority="普通",
                intent="human", confidence=1.0,
            )
        remaining = config.MAX_UNRESOLVED - state["unresolved"]
        hint = f"\n（再出现 {remaining} 次无法确认的情况，我会为你转接人工客服。）"
        extras = {"quick_replies": ["转人工", "返回主菜单"]}
        extras.update(extra)
        return self._emit(
            state, message + hint, intent=intent, route=route, confidence=confidence,
            status=status, detail=detail, **extras,
        )

    def _build_handoff_summary(
        self, state: dict[str, Any], text: str, trigger_code: str
    ) -> str:
        slots = state.get("slots") or {}
        if trigger_code == "user_request":
            compact = " ".join(text.split())
            if len(compact) <= 12 or nlu.wants_human(compact):
                request = f"用户主动要求人工服务；此前业务意图：{state.get('intent_label') or '暂无'}。"
            else:
                request = compact[:160]
        elif trigger_code == "complaint":
            request = " ".join(text.split())[:160]
        else:
            request = text[:160]
        confirmed = []
        for key in nlu.REPAIR_SLOT_ORDER:
            if slots.get(key):
                confirmed.append(f"{nlu.REPAIR_SLOT_LABELS[key]}：{slots[key]}")
        if state.get("last_ticket_no"):
            confirmed.append(f"关联工单：{state['last_ticket_no']}")
        if not confirmed:
            confirmed.append("暂未确认业务实体信息")
        attempted = []
        citations = state.get("citations") or []
        if citations:
            attempted.append(f"已检索 IT 知识库，最高相关度 {citations[0].get('confidence', 0)}")
        if trigger_code == "complaint":
            attempted.append("已识别为高优先级投诉并登记人工移交单")
        if slots:
            attempted.append("已尝试通过多轮对话收集报修槽位")
        if flow := state.get("flow"):
            labels = {"repair_collect": "报修信息收集", "repair_confirm": "报修草稿确认", "ticket_id": "工单号查询", "account_id": "员工号查询"}
            attempted.append(f"当前处于{labels.get(flow, flow)}阶段")
        if not attempted:
            attempted.append(f"已将问题路由至 {nlu.INTENT_LABELS.get(state.get('intent') or '', '待澄清')} 流程")
        if trigger_code == "user_request":
            unresolved = "用户主动要求人工协助。"
        elif trigger_code == "complaint":
            unresolved = "高优先级投诉 / 强烈不满，需要人工跟进并回访。"
        else:
            unresolved = f"连续 {state.get('unresolved', 0)} 轮低置信或知识库未命中，自动回复无法可靠解决。"
        return (
            f"用户诉求：{request}\n"
            f"已确认信息：{'；'.join(confirmed)}。\n"
            f"已尝试步骤：{'；'.join(attempted)}。\n"
            f"未解决点：{unresolved}"
        )

    def _handoff(
        self,
        conversation_id: str,
        state: dict[str, Any],
        text: str,
        *,
        trigger_code: str,
        trigger_reason: str,
        priority: str,
        intent: str,
        confidence: float = 1.0,
    ) -> tuple[str, dict[str, Any]]:
        existing_no = state.get("handoff_no")
        existing = repo.get_handoff(existing_no) if existing_no else None
        if existing and existing["status"] != "已解决":
            handoff = existing
        else:
            summary = self._build_handoff_summary(state, text, trigger_code)
            handoff = repo.create_handoff(
                conversation_id=conversation_id,
                ticket_no=state.get("last_ticket_no") or "",
                trigger_reason=trigger_reason, summary=summary, priority=priority,
            )
        state["awaiting_human"] = True
        state["handoff_no"] = handoff["handoff_no"]
        state["flow"] = None
        state["slots"] = {}
        state["missing_slots"] = []
        state["draft_summary"] = ""
        if intent == "complaint":
            message = (
                f"非常抱歉给你带来不便。我已记录你的反馈，并作为高优先级事项转交人工客服，"
                f"移交单号：{handoff['handoff_no']}。人工客服会尽快接入。"
            )
        elif trigger_code == "consecutive_unresolved":
            message = (
                "这个问题我暂时没能可靠地解决。我已整理当前上下文并为你转接人工客服，"
                f"移交单号：{handoff['handoff_no']}，你不需要重复描述已知信息。"
            )
        else:
            message = (
                f"已为你安排人工客服，移交单号：{handoff['handoff_no']}。"
                "已确认的信息、已尝试步骤和未解决点会一并交接，你不需要重复描述。"
            )
        return self._emit(
            state, message, intent=intent, route="handoff", confidence=confidence,
            status="handoff", handoff=handoff,
            quick_replies=[],
        )

    def close_handoff_context(self, conversation_id: str) -> None:
        """管理端关闭移交单后，让会话可以重新开始；由 API 层在需要时调用。"""
        state = self._merged_state(repo.get_state(conversation_id))
        state["awaiting_human"] = False
        state["handoff_no"] = None
        state["unresolved"] = 0
        repo.save_state(conversation_id, state)
