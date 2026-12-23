"""服务台后端的标准库 unittest 测试（无需联网、无需外部模型）。

在项目目录运行：
    ..\..\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path


os.environ["LLM_DISABLED"] = "1"
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from service_desk import config, db, nlu, repository as repo  # noqa: E402
from service_desk.agent import ServiceDeskAgent  # noqa: E402
from service_desk.privacy import redact_sensitive  # noqa: E402
from service_desk.rag import KnowledgeBase, query_keywords  # noqa: E402
from service_desk.web import create_app  # noqa: E402


class BaseCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="service-desk-test-")
        self.old_data, self.old_db = config.DATA_DIR, config.DB_PATH
        config.DATA_DIR = Path(self.temp.name)
        config.DB_PATH = config.DATA_DIR / "test.sqlite3"
        db.init_db()
        self.agent = ServiceDeskAgent()
        self.client = create_app(self.agent).test_client()

    def tearDown(self) -> None:
        config.DATA_DIR, config.DB_PATH = self.old_data, self.old_db
        self.temp.cleanup()

    def new_conversation(self) -> str:
        response = self.client.post("/api/conversations", json={})
        self.assertEqual(response.status_code, 201)
        return response.get_json()["conversation"]["id"]

    def ask(self, conversation_id: str, text: str, request_id: str | None = None) -> dict:
        payload: dict = {"message": text}
        if request_id:
            payload["client_message_id"] = request_id
        response = self.client.post(f"/api/conversations/{conversation_id}/messages", json=payload)
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()

    def complete_repair(self, conversation_id: str) -> dict:
        return self.ask(
            conversation_id,
            "帮我报修：工号 IT2026001，研发部，设备 PC-2024-018，昨天下午开始无法开机、屏幕黑屏，比较紧急。",
        )


class PrivacyAndNluTests(unittest.TestCase):
    def test_redaction_hides_credentials_and_pii(self) -> None:
        raw = "我的密码是 Abc@12345，验证码：654321，手机号 13800138000，邮箱 test@example.com，密钥 sk-abcdefghijklmnop"
        redacted = redact_sensitive(raw)
        for secret in ("Abc@12345", "654321", "13800138000", "test@example.com", "sk-abcdefghijklmnop"):
            self.assertNotIn(secret, redacted)
        self.assertIn("[已脱敏]", redacted)
        self.assertIn("[手机号已脱敏]", redacted)
        self.assertNotIn("12345", redacted)

    def test_redaction_handles_whitespace_password(self) -> None:
        redacted = redact_sensitive("密码 Abc98765 不要外传")
        self.assertNotIn("Abc98765", redacted)
        self.assertIn("密码", redacted)

    def test_intent_fastpath(self) -> None:
        cases = {
            "公司制度规定密码多久需要更换一次？": "policy",
            "VPN怎么申请？": "policy",
            "连续输错密码几次会被锁定？": "policy",
            "公司对使用AI工具有什么规定？": "policy",
            "财务报表打印不了怎么办": "repair",
            "我的笔记本电脑无法开机，想报修。": "repair",
            "帮我查工单 TK-20261218-001 的进度": "ticket_query",
            "查一下账号 FN2026018 的状态": "account",
            "我要投诉，维修服务态度太差了": "complaint",
            "请转人工": "human",
            "人工客服电话是多少？": "policy",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(nlu.classify_intent(text)["intent"], expected)
        self.assertEqual(nlu.classify_intent("今天天气怎么样")["intent"], "unknown")

    def test_slot_extraction_from_one_message(self) -> None:
        text = "帮我报修：工号 IT2026001，研发部，设备 PC-2024-018，昨天下午开始无法开机、屏幕黑屏，比较紧急。"
        slots = nlu.parse_repair_slots(text)
        self.assertEqual(slots["employee_id"], "IT2026001")
        self.assertEqual(slots["department"], "研发部")
        self.assertEqual(slots["device_id"], "PC-2024-018")
        self.assertEqual(slots["symptom"], "无法开机、屏幕黑屏")
        self.assertEqual(slots["started_at"], "昨天下午")
        self.assertEqual(slots["urgency"], "紧急")
        self.assertEqual(nlu.missing_repair_slots(slots), [])

    def test_relative_time_and_danger_override(self) -> None:
        for text, expected in [("今天上午", "今天上午"), ("上周五", "上周五"), ("12月21日下午", "12月21日下午"), ("3小时前", "3小时前")]:
            with self.subTest(text=text):
                self.assertEqual(nlu.extract_started_at(text), expected)
        slots = nlu.parse_repair_slots("工号 IT2026001，研发部，设备 PC-2024-018，闻到焦味，不紧急")
        self.assertEqual(slots["urgency"], "非常紧急")
        self.assertTrue(nlu.has_danger_signal("闻到焦味"))


class RagTests(BaseCase):
    def test_password_question_gets_grounded_answer_and_citation(self) -> None:
        knowledge = KnowledgeBase()
        hits = knowledge.search("公司制度规定密码多久需要更换一次？", threshold=config.RAG_THRESHOLD)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["doc_id"], "SEC-001")
        self.assertIn("90 天", knowledge.extractive_answer("公司制度规定密码多久需要更换一次？", hits))

    def test_out_of_scope_questions_are_not_given_fabricated_answers(self) -> None:
        knowledge = KnowledgeBase()
        for query in ("公司食堂的补贴标准是多少？", "报销流程是什么？", "停车位怎么申请？", "实习生的工资标准是多少？"):
            with self.subTest(query=query):
                self.assertEqual(knowledge.search(query, threshold=config.RAG_THRESHOLD), [])
        self.assertEqual(query_keywords("密码多久需要更换一次？"), ["密码", "更换"])

    def test_rag_answer_has_source_metadata_and_low_confidence_abstains(self) -> None:
        cid = self.new_conversation()
        good = self.ask(cid, "公司制度规定密码多久需要更换一次？")
        meta = good["message"]["meta"]
        self.assertEqual(meta["route"], "rag_extractive")
        self.assertEqual(meta["status"], "answered")
        self.assertTrue(meta["citations"])
        self.assertEqual(meta["citations"][0]["doc_id"], "SEC-001")
        self.assertIn("[1]", good["message"]["content"])
        low = self.ask(cid, "公司食堂的补贴标准是多少？")
        self.assertEqual(low["message"]["meta"]["status"], "abstained")
        self.assertEqual(low["message"]["meta"]["route"], "rag_low_confidence")
        self.assertNotIn("90 天", low["message"]["content"])
        self.assertIn("没有找到足够可靠的依据", low["message"]["content"])

    def test_optional_llm_route_requires_valid_citation_and_falls_back(self) -> None:
        class ScriptedLLM:
            enabled = True
            settings = config.LLMSettings(True, "http://fake.invalid/v1", "", "fake-model", 5.0, 200)

            def __init__(self, responses):
                self.responses = list(responses)
                self.calls = []

            def complete(self, messages, **kwargs):
                self.calls.append(messages)
                return self.responses.pop(0) if self.responses else None

        # 合法编号引用：采用模型生成的回答并保留来源元数据
        fake = ScriptedLLM(["普通办公账号每 90 天更换一次密码 [1]。"])
        self.agent.llm = fake
        cid = self.new_conversation()
        result = self.ask(cid, "公司制度规定密码多久需要更换一次？")
        self.assertEqual(result["message"]["meta"]["route"], "rag_llm")
        self.assertEqual(result["message"]["meta"]["citations"][0]["doc_id"], "SEC-001")
        self.assertIn("[1]", result["message"]["content"])
        self.assertTrue(fake.calls)
        self.assertIn("只能根据给出的【知识片段】", fake.calls[0][0]["content"])

        # 越界引用编号：不信任模型，回退为有依据的抽取式回答
        self.agent.llm = ScriptedLLM(["这是没有依据的编造内容 [9]。"])
        cid = self.new_conversation()
        result = self.ask(cid, "公司制度规定密码多久需要更换一次？")
        self.assertEqual(result["message"]["meta"]["route"], "rag_extractive")
        self.assertIn("90 天", result["message"]["content"])
        self.assertNotIn("编造", result["message"]["content"])

        # 模型无法确认依据：回退到抽取式回答
        self.agent.llm = ScriptedLLM(["INSUFFICIENT_EVIDENCE"])
        cid = self.new_conversation()
        result = self.ask(cid, "公司制度规定密码多久需要更换一次？")
        self.assertEqual(result["message"]["meta"]["route"], "rag_extractive")

        # 可选分类兜底：规则未知时让模型分类；即使随后 RAG 拒答，也可追踪意图路径
        fake_classifier = ScriptedLLM(['{"intent":"policy"}'])
        self.agent.llm = fake_classifier
        cid = self.new_conversation()
        result = self.ask(cid, "火星基地的食堂几点开饭")
        self.assertEqual(result["message"]["meta"]["intent"], "policy")
        self.assertEqual(result["message"]["meta"]["status"], "abstained")
        self.assertEqual(len(fake_classifier.calls), 1)
        self.assertIn("意图分类器", fake_classifier.calls[0][0]["content"])


class ConversationWorkflowTests(BaseCase):
    def test_repair_collect_confirm_idempotency_and_query(self) -> None:
        cid = self.new_conversation()
        first = self.ask(cid, "我的笔记本电脑无法开机，想报修。")
        self.assertEqual(first["message"]["meta"]["status"], "slot_pending")
        self.assertEqual(first["state"]["slots"], {"symptom": "无法开机"})
        self.assertEqual(len(repo.list_tickets()), 3, "收集槽位阶段不应写工单")

        for text, key in [("IT2026001", "employee_id"), ("研发部", "department"), ("PC-2024-018", "device_id"), ("昨天下午", "started_at")]:
            result = self.ask(cid, text)
            self.assertEqual(result["state"]["slots"][key], {"IT2026001": "IT2026001"}.get(text, text))
            self.assertNotEqual(result["message"]["meta"]["status"], "awaiting_confirmation")
        self.assertEqual(len(repo.list_tickets()), 3)
        result = self.ask(cid, "比较紧急")
        self.assertEqual(result["message"]["meta"]["status"], "awaiting_confirmation")
        self.assertEqual(result["message"]["meta"]["quick_replies"], ["确认创建", "取消报修"])
        self.assertEqual(result["state"]["slots"]["started_at"], "昨天下午")
        self.assertEqual(len(repo.list_tickets()), 3, "用户确认之前绝不能创建工单")

        created = self.ask(cid, "确认创建", request_id="turn-create-001")
        ticket = created["message"]["meta"]["ticket"]
        self.assertEqual(created["message"]["meta"]["route"], "tool.create_ticket")
        self.assertRegex(ticket["ticket_no"], r"^TK-\d{8}-001$")
        self.assertEqual(ticket["urgency"], "紧急")
        self.assertEqual(ticket["status"], "待受理")
        self.assertEqual(len(repo.list_tickets()), 4)
        # 同一个请求重试返回同一结果，不重复建单
        duplicate = self.ask(cid, "确认创建", request_id="turn-create-001")
        self.assertEqual(duplicate["message"]["id"], created["message"]["id"])
        self.assertEqual(len(repo.list_tickets()), 4)
        # 重试请求携带原始文本也不应再次进入创建流程
        self.assertEqual(duplicate["message"]["meta"]["ticket"]["ticket_no"], ticket["ticket_no"])

        looked_up = self.ask(cid, f"查一下工单 {ticket['ticket_no']} 的进度")
        self.assertEqual(looked_up["message"]["meta"]["route"], "tool.get_ticket")
        self.assertEqual(looked_up["message"]["meta"]["ticket"]["ticket_no"], ticket["ticket_no"])
        self.assertIn("待受理", looked_up["message"]["content"])

    def test_repair_cancel_has_no_write(self) -> None:
        cid = self.new_conversation()
        self.complete_repair(cid)
        cancelled = self.ask(cid, "取消报修")
        self.assertEqual(cancelled["message"]["meta"]["status"], "cancelled")
        self.assertEqual(len(repo.list_tickets()), 3)

    def test_ambiguous_confirm_does_not_create_ticket(self) -> None:
        cid = self.new_conversation()
        self.complete_repair(cid)
        not_confirm = self.ask(cid, "好的，先帮我查一下账号吧")
        self.assertEqual(not_confirm["message"]["meta"]["intent"], "account")
        self.assertEqual(not_confirm["message"]["meta"]["status"], "awaiting_input")
        self.assertEqual(len(repo.list_tickets()), 3)

    def test_slot_flow_can_switch_intent(self) -> None:
        cid = self.new_conversation()
        self.ask(cid, "我要报修，电脑蓝屏了")
        switched = self.ask(cid, "查一下账号 FN2026018 的状态")
        self.assertIsNone(switched["state"]["flow"])
        self.assertEqual(switched["message"]["meta"]["route"], "tool.get_account")
        account = switched["message"]["meta"]["account"]
        self.assertEqual(account["status"], "已锁定")
        self.assertNotIn("password", account)

    def test_account_lookup_is_read_only(self) -> None:
        cid = self.new_conversation()
        before = repo.get_account("IT2026001")
        result = self.ask(cid, "查询账号状态 IT2026001")
        self.assertEqual(result["message"]["meta"]["status"], "account_found")
        self.assertEqual(repo.get_account("IT2026001"), before)
        not_found = self.ask(cid, "查账号 ZZ9999999")
        self.assertEqual(not_found["message"]["meta"]["status"], "unresolved")

    def test_sensitive_data_is_redacted_before_storage(self) -> None:
        cid = self.new_conversation()
        raw = "我的密码是 SuperSecret987!，验证码：654321，手机号 13800138000"
        self.ask(cid, raw)
        stored = repo.get_messages(cid)
        self.assertFalse(any("SuperSecret987!" in m["content"] for m in stored))
        self.assertFalse(any("654321" in m["content"] for m in stored))
        self.assertFalse(any("13800138000" in m["content"] for m in stored))
        db_bytes = config.DB_PATH.read_bytes()
        for secret in (b"SuperSecret987!", b"654321", b"13800138000"):
            self.assertNotIn(secret, db_bytes)

    def test_message_validation(self) -> None:
        cid = self.new_conversation()
        self.assertEqual(self.client.post("/api/conversations/missing/messages", json={"message": "hi"}).status_code, 404)
        self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages", json={"message": "   "}).status_code, 400)
        self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages", json={"message": "a" * 2001}).status_code, 400)
        self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages", json={"message": 123}).status_code, 400)
        self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages", data="not json").status_code, 400)


class HandoffAndLogTests(BaseCase):
    def test_complaint_creates_high_priority_handoff_with_four_sections(self) -> None:
        cid = self.new_conversation()
        self.complete_repair(cid)
        self.ask(cid, "确认创建")
        result = self.ask(cid, "我要投诉，维修服务态度太差了。")
        meta = result["message"]["meta"]
        self.assertEqual(meta["route"], "handoff")
        self.assertEqual(result["state"]["handoff_no"], meta["handoff"]["handoff_no"])
        handoff = meta["handoff"]
        self.assertEqual(handoff["priority"], "高")
        self.assertEqual(handoff["status"], "待接入")
        self.assertIn("维修服务态度太差了", handoff["summary"])
        for heading in ("用户诉求：", "已确认信息：", "已尝试步骤：", "未解决点："):
            self.assertIn(heading, handoff["summary"])
        # 已等待人工时不重复建移交单
        repeat = self.ask(cid, "有人吗？")
        self.assertEqual(repeat["state"]["handoff_no"], handoff["handoff_no"])
        self.assertEqual(len(repo.list_handoffs()), 1)

    def test_consecutive_unresolved_auto_handoff(self) -> None:
        cid = self.new_conversation()
        r1 = self.ask(cid, "今天天气怎么样？")
        self.assertEqual(r1["message"]["meta"]["status"], "unresolved")
        self.assertEqual(r1["state"]["unresolved"], 1)
        r2 = self.ask(cid, "公司食堂的补贴标准是多少？")
        self.assertEqual(r2["message"]["meta"]["status"], "abstained")
        self.assertEqual(r2["state"]["unresolved"], 2)
        self.assertFalse(r2["state"]["awaiting_human"])
        r3 = self.ask(cid, "报销流程是什么？")
        self.assertEqual(r3["message"]["meta"]["route"], "handoff")
        self.assertEqual(r3["message"]["meta"]["handoff"]["priority"], "普通")
        self.assertIn("连续 3 轮未解决", r3["message"]["meta"]["handoff"]["trigger_reason"])
        self.assertTrue(r3["state"]["awaiting_human"])
        self.assertEqual(len(repo.list_handoffs()), 1)

    def test_admin_handoff_lifecycle_releases_conversation(self) -> None:
        cid = self.new_conversation()
        handed = self.ask(cid, "请转人工")
        handoff_no = handed["state"]["handoff_no"]
        waiting = self.client.get("/api/handoffs").get_json()["items"]
        self.assertEqual(waiting[0]["handoff_no"], handoff_no)
        accepted = self.client.post(f"/api/handoffs/{handoff_no}/accept", json={})
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.get_json()["handoff"]["status"], "处理中")
        reminder = self.ask(cid, "有人接手了吗？")
        self.assertEqual(reminder["message"]["meta"]["route"], "handoff_waiting")
        self.assertIn("已接手", reminder["message"]["content"])
        closed = self.client.post(f"/api/handoffs/{handoff_no}/close", json={})
        self.assertEqual(closed.status_code, 200)
        self.assertEqual(closed.get_json()["handoff"]["status"], "已解决")
        self.assertFalse(self.client.get(f"/api/conversations/{cid}").get_json()["state"]["awaiting_human"])
        next_reply = self.ask(cid, "公司制度规定密码多久需要更换一次？")
        self.assertEqual(next_reply["message"]["meta"]["status"], "answered")

    def test_ticket_admin_api_and_logs(self) -> None:
        cid = self.new_conversation()
        self.ask(cid, "公司制度规定密码多久需要更换一次？")
        updated = self.client.patch("/api/tickets/TK-20261218-001", json={"status": "已解决"})
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(repo.get_ticket("TK-20261218-001")["status"], "已解决")
        self.assertEqual(self.client.patch("/api/tickets/TK-20261218-001", json={"status": "不存在的状态"}).status_code, 400)
        self.assertEqual(self.client.patch("/api/tickets/TK-NOT-FOUND", json={"status": "已关闭"}).status_code, 404)
        logs = self.client.get("/api/logs").get_json()
        self.assertEqual(len(logs["items"]), 1)
        self.assertEqual(logs["items"][0]["intent"], "policy")
        self.assertEqual(logs["items"][0]["status"], "answered")
        self.assertEqual(len(logs["items"][0]["citations"]), 1)
        self.assertEqual(logs["metrics"]["total_interactions"], 1)
        self.assertEqual(logs["metrics"]["handoff_rate"], 0.0)
        self.assertNotIn("password", json.dumps(logs).lower())


if __name__ == "__main__":
    unittest.main()
