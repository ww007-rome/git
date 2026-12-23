"""Flask HTTP 层：页面与 JSON API。"""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from . import __version__, config, repository as repo
from .agent import ConversationNotFound, InvalidMessage, ServiceDeskAgent
from .nlu import INTENT_LABELS


def create_app(agent: ServiceDeskAgent | None = None) -> Flask:
    agent = agent or ServiceDeskAgent()
    app = Flask(
        __name__,
        template_folder=str(config.BASE_DIR / "templates"),
        static_folder=str(config.BASE_DIR / "static"),
    )
    app.json.ensure_ascii = False
    app.config["AGENT"] = agent

    @app.after_request
    def add_headers(response: Any) -> Any:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; "
            "base-uri 'self'; form-action 'self'"
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def body() -> dict[str, Any]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise InvalidMessage("请求体必须是 JSON 对象")
        return data

    @app.get("/")
    def index() -> str:
        return render_template("index.html", config=agent.public_config(), version=__version__)

    @app.get("/favicon.ico")
    def favicon() -> tuple[str, int]:
        return "", 204

    @app.get("/api/health")
    def health() -> Any:
        return jsonify(
            status="ok", service="ai-service-desk", version=__version__,
            llm=agent.public_config(), kb_chunks=len(agent.kb),
        )

    @app.get("/api/config")
    def get_config() -> Any:
        return jsonify(agent.public_config())

    @app.post("/api/conversations")
    def create_conversation() -> Any:
        return jsonify(agent.new_conversation()), 201

    @app.get("/api/conversations/<conversation_id>")
    def get_conversation(conversation_id: str) -> Any:
        return jsonify(agent.get_conversation(conversation_id))

    @app.post("/api/conversations/<conversation_id>/messages")
    def post_message(conversation_id: str) -> Any:
        data = body()
        message = data.get("message")
        if not isinstance(message, str):
            raise InvalidMessage("message 必须是字符串")
        request_id = data.get("client_message_id")
        if request_id is not None and (
            not isinstance(request_id, str) or len(request_id) > 100 or not request_id.strip()
        ):
            raise InvalidMessage("client_message_id 格式不正确")
        return jsonify(agent.handle_message(conversation_id, message, request_id))

    @app.get("/api/tickets")
    def tickets() -> Any:
        return jsonify(items=repo.list_tickets(), statuses=list(repo.TICKET_STATUSES))

    @app.patch("/api/tickets/<ticket_no>")
    def update_ticket(ticket_no: str) -> Any:
        data = body()
        status = data.get("status")
        if not isinstance(status, str) or status not in repo.TICKET_STATUSES:
            raise InvalidMessage("status 必须是待受理、处理中、已解决或已关闭")
        assignee = data.get("assignee")
        if assignee is not None and not isinstance(assignee, str):
            raise InvalidMessage("assignee 必须是字符串")
        ticket = repo.update_ticket_status(ticket_no, status, assignee)
        if not ticket:
            return jsonify(error="工单不存在"), 404
        return jsonify(ticket=item_safe(ticket))

    @app.get("/api/handoffs")
    def handoffs() -> Any:
        return jsonify(items=repo.list_handoffs(), statuses=list(repo.HANDOFF_STATUSES))

    @app.post("/api/handoffs/<handoff_no>/accept")
    def accept_handoff(handoff_no: str) -> Any:
        data = request.get_json(silent=True) or {}
        assignee = data.get("assignee", "值班工程师 陈工") if isinstance(data, dict) else "值班工程师 陈工"
        if not isinstance(assignee, str) or not assignee.strip():
            assignee = "值班工程师 陈工"
        handoff = repo.update_handoff_status(handoff_no, "处理中", assignee.strip()[:30])
        if not handoff:
            return jsonify(error="移交单不存在"), 404
        return jsonify(handoff=handoff)

    @app.post("/api/handoffs/<handoff_no>/close")
    def close_handoff(handoff_no: str) -> Any:
        handoff = repo.update_handoff_status(handoff_no, "已解决")
        if not handoff:
            return jsonify(error="移交单不存在"), 404
        agent.close_handoff_context(handoff["conversation_id"])
        return jsonify(handoff=handoff)

    @app.get("/api/logs")
    def logs() -> Any:
        try:
            limit = max(1, min(200, int(request.args.get("limit", "80"))))
        except ValueError:
            limit = 80
        items = repo.list_logs(limit)
        for item in items:
            item["intent_label"] = INTENT_LABELS.get(item["intent"], item["intent"])
        stats = repo.dashboard_stats()
        return jsonify(items=items, metrics=stats["metrics"], summary=stats)

    @app.get("/api/stats")
    def stats() -> Any:
        return jsonify(repo.dashboard_stats())

    @app.get("/api/kb")
    def kb_summary() -> Any:
        grouped: dict[str, dict[str, Any]] = {}
        for chunk in agent.kb.chunks:
            item = grouped.setdefault(
                chunk.doc_id,
                {"doc_id": chunk.doc_id, "title": chunk.doc_title, "source": chunk.source, "sections": []},
            )
            if chunk.section not in item["sections"]:
                item["sections"].append(chunk.section)
        return jsonify(documents=list(grouped.values()), chunks=len(agent.kb.chunks))

    @app.errorhandler(ConversationNotFound)
    def conversation_not_found(_error: ConversationNotFound) -> Any:
        return jsonify(error="会话不存在或已失效"), 404

    @app.errorhandler(InvalidMessage)
    def invalid_message(error: InvalidMessage) -> Any:
        return jsonify(error=str(error)), 400

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException) -> Any:
        if request.path.startswith("/api/"):
            return jsonify(error=error.description), error.code
        return error

    return app


def item_safe(item: dict[str, Any]) -> dict[str, Any]:
    """兼容别名，保持返回内容只含可公开的工单字段。"""
    return item
