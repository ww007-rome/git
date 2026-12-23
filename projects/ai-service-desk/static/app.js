(() => {
  "use strict";

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  const STORAGE_KEY = "qifutai.conversation.v1";
  const SLOT_LABELS = {
    employee_id: "员工号",
    department: "所属部门",
    device_id: "设备编号",
    symptom: "故障现象",
    started_at: "发生时间",
    urgency: "紧急程度",
  };
  const SLOT_ORDER = ["employee_id", "department", "device_id", "symptom", "started_at", "urgency"];
  const ROUTE_LABELS = {
    greeting: "问候",
    rule_fastpath: "规则快路径",
    llm_classifier: "大模型分类兜底",
    rag_extractive: "RAG · 原文抽取",
    rag_llm: "RAG · 大模型回答",
    rag_low_confidence: "RAG · 低相关拒答",
    slot_filling: "多轮槽位收集",
    slot_confirm: "工单人工确认",
    slot_cancel: "取消槽位流程",
    "tool.create_ticket": "HTTP 工具 · 创建工单",
    "tool.get_ticket": "HTTP 工具 · 查询工单",
    "tool.get_account": "HTTP 工具 · 查询账号",
    handoff: "人工交接 · 已建单",
    handoff_waiting: "人工队列 · 等待接入",
    handoff_closed: "人工已确认解决",
  };
  const INTENT_TAG_CLASS = {
    policy: "tag-blue",
    repair: "tag-amber",
    ticket_query: "tag-green",
    account: "tag-blue",
    human: "tag-red",
    complaint: "tag-red",
    greeting: "tag-neutral",
    unknown: "tag-neutral",
  };
  const LOG_STATUS = {
    answered: "已答复",
    abstained: "低置信拒答",
    unresolved: "待澄清 / 未命中",
    handoff: "已转人工",
    ticket_created: "工单已创建",
    ticket_found: "工单已命中",
    account_found: "账号已查询",
    slot_pending: "槽位采集中",
    awaiting_confirmation: "等待确认",
    awaiting_input: "等待补充",
    cancelled: "已取消",
    resolved: "已解决",
    greeted: "问候",
  };
  const VIEW_META = {
    chat: ["智能接待", "IT 问题，一次说清；每一步都有依据。"],
    tickets: ["工单中心", "集中查看报修工单，模拟服务台推进处理状态。"],
    handoffs: ["人工队列", "低置信、投诉与主动转人工的会话，在这里无缝接手。"],
    logs: ["运行日志", "追踪每次请求的意图、执行路径、引用与耗时，定位 bad case。"],
    knowledge: ["知识库", "本地制度文档按小节切块索引，回答只引用检索命中的片段。"],
  };
  const SUGGESTION_ICONS = { shield: "shield", tool: "monitor", ticket: "ticket", key: "key", spark: "sparkles" };

  const session = { id: null, messages: [], serverState: {}, config: {} };
  const ui = { view: "chat", sending: false, tickets: [], handoffs: [], logs: [], kb: [], toastTimer: null };

  function icon(name) {
    return `<svg aria-hidden="true"><use href="#i-${name}"></use></svg>`;
  }

  function esc(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatText(raw) {
    return esc(raw)
      .replace(/\n/g, "<br>")
      .replace(/\[(\d+)\]/g, '<span class="cite-ref">[$1]</span>');
  }

  function dateValue(value) {
    if (!value) return null;
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? null : date;
  }

  function formatTime(value) {
    const date = dateValue(value) || new Date();
    return date.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit", hour12: false });
  }

  function formatDateTime(value) {
    const date = dateValue(value);
    if (!date) return value ? String(value).slice(0, 16) : "—";
    const pad = (n) => String(n).padStart(2, "0");
    return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
  }

  async function api(path, options = {}) {
    const config = { method: options.method || "GET", headers: { Accept: "application/json" }, ...options };
    if (options.body && !config.headers["Content-Type"]) config.headers["Content-Type"] = "application/json";
    let response;
    try {
      response = await fetch(path, config);
    } catch (networkError) {
      const error = new Error("无法连接到本地服务，请确认启动窗口仍在运行");
      error.status = 0;
      throw error;
    }
    let data = null;
    try { data = await response.json(); } catch (_parseError) { data = null; }
    if (!response.ok) {
      const error = new Error((data && data.error) || `请求失败（${response.status}）`);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function showToast(message) {
    const node = $("#toast");
    node.textContent = message;
    node.classList.add("show");
    window.clearTimeout(ui.toastTimer);
    ui.toastTimer = window.setTimeout(() => node.classList.remove("show"), 2600);
  }

  async function copyText(text, successMessage = "已复制") {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const area = document.createElement("textarea");
        area.value = text;
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        area.remove();
      }
      showToast(successMessage);
    } catch (_error) {
      showToast("复制失败，请手动选择文本");
    }
  }

  // ------------------------------- rendering -------------------------------

  function statusClass(status) {
    return ({
      "待受理": "status-pending",
      "待接入": "status-pending",
      "处理中": "status-progress",
      "已解决": "status-done",
      "已关闭": "status-closed",
      "已锁定": "status-failed",
    })[status] || "status-closed";
  }

  function priorityClass(value) {
    if (["非常紧急", "高"].includes(value)) return "priority-high";
    if (["紧急", "中"].includes(value)) return "priority-mid";
    return "priority-normal";
  }

  function logStatusClass(status) {
    if (["answered", "ticket_created", "ticket_found", "account_found", "resolved"].includes(status)) return "status-done";
    if (["handoff"].includes(status)) return "status-pending";
    if (["unresolved", "abstained"].includes(status)) return "status-failed";
    if (["ticket_created", "ticket_found"].includes(status)) return "status-progress";
    return "status-progress";
  }

  function renderCitations(citations) {
    if (!Array.isArray(citations) || !citations.length) return "";
    const items = citations.map((citation) => `
      <details class="citation-item">
        <summary>
          <span class="citation-num">${Number(citation.index) || 1}</span>
          <span class="citation-title-text">《${esc(citation.doc_title)}》 · ${esc(citation.section)}</span>
        </summary>
        <div class="citation-body">
          <p>${esc(citation.excerpt)}</p>
          <span class="citation-source">${esc(citation.doc_id)} · ${esc(citation.source)}</span>
        </div>
      </details>`).join("");
    return `<div class="citations"><div class="citations-title">${icon("book")}参考依据 · 点击展开原文片段</div>${items}</div>`;
  }

  function renderQuickReplies(replies) {
    if (!Array.isArray(replies) || !replies.length) return "";
    return `<div class="quick-replies">${replies.map((reply) =>
      `<button type="button" class="quick-reply" data-quick="${esc(reply)}">${esc(reply)}</button>`).join("")}</div>`;
  }

  function renderSuggestions(suggestions) {
    if (!Array.isArray(suggestions) || !suggestions.length) return "";
    return `<div class="suggestions">${suggestions.map((item) => {
      const iconName = SUGGESTION_ICONS[item.icon] || "chat";
      return `<button type="button" class="suggestion" data-suggestion="${esc(item.text)}">
        <span class="suggestion-icon">${icon(iconName)}</span>
        <span class="suggestion-copy"><strong>${esc(item.title)}</strong><span>${esc(item.subtitle)}</span></span>
      </button>`;
    }).join("")}</div>`;
  }

  function renderTicketCard(ticket, route) {
    if (!ticket) return "";
    const created = route === "tool.create_ticket";
    const fields = [
      ["所属部门", ticket.department],
      ["申请人", ticket.employee_id],
      ["设备编号", ticket.device_id],
      ["紧急程度", ticket.urgency],
      ["发生时间", ticket.started_at],
      ["当前处理人", ticket.assignee || "待分配"],
    ].map(([label, value]) => `<div><span class="field-label">${label}</span><span class="field-value">${esc(value)}</span></div>`).join("");
    return `<div class="rich-card ticket-card">
      <div class="rich-head">${icon("ticket")}<span>${created ? "新工单已创建" : "工单进度快照"}</span><span class="status-badge ${statusClass(ticket.status)}">${esc(ticket.status)}</span></div>
      <div class="rich-body">
        <div class="rich-no"><span>${esc(ticket.ticket_no)}</span><button type="button" data-copy="${esc(ticket.ticket_no)}" title="复制工单号" aria-label="复制工单号">${icon("copy")}</button></div>
        <div class="ticket-grid">${fields}</div>
        <p class="rich-summary">${esc(ticket.summary)}</p>
      </div>
    </div>`;
  }

  function renderAccountCard(account) {
    if (!account) return "";
    return `<div class="rich-card account-card">
      <div class="rich-head">${icon("user")}<span>账号状态快照 · 只读</span><span class="status-badge ${statusClass(account.status)}">${esc(account.status)}</span></div>
      <div class="rich-body">
        <div class="rich-no"><span>${esc(account.employee_id)}</span><span class="cell-sub">${esc(account.name)}</span></div>
        <div class="ticket-grid">
          <div><span class="field-label">所属部门</span><span class="field-value">${esc(account.department)}</span></div>
          <div><span class="field-label">MFA</span><span class="field-value">${account.mfa_enabled ? "已开启" : "未开启"}</span></div>
          <div><span class="field-label">密码到期</span><span class="field-value">${esc(account.password_expires_in_days)} 天后</span></div>
        </div>
      </div>
    </div>`;
  }

  function renderHandoffCard(handoff) {
    if (!handoff) return "";
    return `<div class="rich-card handoff-card">
      <div class="rich-head">${icon("users")}<span>人工移交摘要</span><span class="status-badge ${statusClass(handoff.status)}">${esc(handoff.status)}</span></div>
      <div class="rich-body">
        <div class="rich-no"><span>${esc(handoff.handoff_no)}</span><span class="status-badge ${priorityClass(handoff.priority)}">优先级 · ${esc(handoff.priority)}</span></div>
        <pre class="handoff-preview">${esc(handoff.summary)}</pre>
        <button type="button" class="rich-link" data-nav="handoffs">查看人工队列${icon("arrow")}</button>
      </div>
    </div>`;
  }

  function renderMessage(message) {
    const isUser = message.role === "user";
    const meta = message.meta || {};
    let body = `<p class="message-text">${formatText(message.content)}</p>`;
    if (!isUser) {
      if (meta.ticket) body += renderTicketCard(meta.ticket, meta.route);
      if (meta.account) body += renderAccountCard(meta.account);
      if (meta.handoff) body += renderHandoffCard(meta.handoff);
      body += renderCitations(meta.citations);
      body += renderSuggestions(meta.suggestions);
      body += renderQuickReplies(meta.quick_replies);
    }
    return `<article class="message-row ${isUser ? "user" : "assistant"}" data-message-id="${esc(message.id)}">
      <div class="msg-avatar ${isUser ? "user" : "assistant"}">${isUser ? "我" : icon("spark")}</div>
      <div class="message-content">
        <div class="msg-byline"><strong>${isUser ? "你" : "企服台助手"}</strong><span>${formatTime(message.created_at)}</span></div>
        <div class="message-bubble">${body}</div>
      </div>
    </article>`;
  }

  function renderMessages() {
    const list = $("#messageList");
    let html = session.messages.map(renderMessage).join("");
    if (ui.sending) {
      html += `<article class="message-row assistant typing-row"><div class="msg-avatar assistant">${icon("spark")}</div><div class="message-content"><div class="msg-byline"><strong>企服台助手</strong><span>正在处理</span></div><div class="message-bubble"><span class="typing-dots"><i></i><i></i><i></i></span></div></div></article>`;
    }
    list.innerHTML = html;
    updateTraceCount();
    window.requestAnimationFrame(() => { list.scrollTop = list.scrollHeight; });
  }

  function updateTraceCount() {
    const turns = session.messages.filter((message) => message.role === "user").length;
    $("#traceCount").textContent = turns ? `${turns} 轮对话` : "新会话";
  }

  function updateContext() {
    const state = session.serverState || {};
    const intent = state.intent || null;
    const badge = $("#intentBadge");
    badge.className = `tag ${INTENT_TAG_CLASS[intent] || "tag-neutral"}`;
    badge.textContent = state.intent_label || "等待提问";
    const confidence = typeof state.confidence === "number" ? Math.max(0, Math.min(1, state.confidence)) : null;
    $("#confidenceValue").textContent = confidence === null ? "—" : `${Math.round(confidence * 100)}%`;
    $("#confidenceBar").style.width = confidence === null ? "0%" : `${Math.round(confidence * 100)}%`;
    const route = state.route || "";
    $("#routeValue").textContent = route ? (ROUTE_LABELS[route] || route) : "—";
    $("#routeValue").title = route;
    renderSlots(state);
    renderSources(state.citations || []);
    const idNode = $("#sessionId");
    idNode.textContent = session.id ? `会话 #${session.id.slice(0, 8)}` : "会话 —";
    idNode.title = session.id || "";
  }

  function renderSlots(state = {}) {
    const progress = Array.isArray(state.slot_progress) && state.slot_progress.length
      ? state.slot_progress
      : SLOT_ORDER.map((key) => ({ key, label: SLOT_LABELS[key], value: "", done: false }));
    const doneCount = progress.filter((item) => item.done && item.value).length;
    $("#slotsCount").textContent = `${doneCount} / ${SLOT_ORDER.length}`;
    $("#slotList").innerHTML = progress.map((item) => `
      <div class="slot-row ${item.done && item.value ? "done" : ""}">
        <span class="slot-dot">${icon("check")}</span>
        <span class="slot-label">${esc(item.label)}</span>
        <span class="slot-value" title="${esc(item.value || "")}">${item.done && item.value ? esc(item.value) : "待补充"}</span>
      </div>`).join("");
  }

  function renderSources(citations) {
    const container = $("#sourceList");
    if (!citations.length) {
      container.innerHTML = '<p class="source-empty">当前回答暂无引用。制度问答会自动展示命中的原文片段与文档章节。</p>';
      return;
    }
    container.innerHTML = citations.map((citation) => `
      <div class="source-item">
        <span class="source-no">${Number(citation.index) || 1}</span>
        <span class="source-copy"><strong title="${esc(citation.doc_title)}">${esc(citation.doc_title)}</strong><small title="${esc(citation.section)}">${esc(citation.section)}</small></span>
      </div>`).join("");
  }

  function applyConversation(data) {
    session.id = data.conversation.id;
    session.messages = Array.isArray(data.messages) ? data.messages : [];
    session.serverState = data.state || {};
    if (data.config) {
      session.config = data.config;
      applyConfig();
    }
    try { window.localStorage.setItem(STORAGE_KEY, session.id); } catch (_error) { /* storage can be disabled */ }
    renderMessages();
    updateContext();
  }

  function applyConfig() {
    const config = session.config || {};
    $("#modeLabel").textContent = config.mode_label || "离线演示";
    $("#kbMeta").textContent = `${config.kb_chunks ?? "—"} 个知识片段 · ${config.kb_documents ?? "—"} 篇文档`;
  }

  // ------------------------------- actions -------------------------------

  async function loadConfig() {
    try {
      session.config = await api("/api/config");
      applyConfig();
    } catch (_error) {
      $("#modeLabel").textContent = "连接异常";
    }
  }

  async function refreshStats() {
    try {
      const stats = await api("/api/stats");
      const setBadge = (id, count, warn = false) => {
        const badge = $(id);
        badge.textContent = String(count ?? 0);
        badge.classList.toggle("is-zero", !count);
        if (warn) badge.classList.toggle("has-items", Boolean(count));
      };
      setBadge("#ticketBadge", stats.open_tickets || 0);
      setBadge("#handoffBadge", stats.waiting_handoffs || 0, true);
      setBadge("#logBadge", stats.metrics ? stats.metrics.total_interactions : 0);
    } catch (_error) { /* badges are non-critical */ }
  }

  async function createConversation(silent = false) {
    if (ui.sending) return;
    try {
      const data = await api("/api/conversations", { method: "POST", body: "{}" });
      applyConversation(data);
      if (!silent) showToast("已开启新对话");
      refreshStats();
      $("#composer").focus();
    } catch (error) {
      showToast(error.message);
    }
  }

  async function refreshConversation() {
    if (!session.id) return;
    try {
      const data = await api(`/api/conversations/${encodeURIComponent(session.id)}`);
      session.messages = data.messages || [];
      session.serverState = data.state || {};
      renderMessages();
      updateContext();
    } catch (_error) { /* keep the existing view */ }
  }

  async function restoreConversation() {
    let stored = null;
    try { stored = window.localStorage.getItem(STORAGE_KEY); } catch (_error) { stored = null; }
    if (stored) {
      try {
        const data = await api(`/api/conversations/${encodeURIComponent(stored)}`);
        applyConversation(data);
        return;
      } catch (error) {
        if (error.status !== 404) showToast("读取历史会话失败，已新建对话");
      }
    }
    await createConversation(true);
  }

  function autoResize() {
    const area = $("#composer");
    area.style.height = "auto";
    area.style.height = `${Math.min(area.scrollHeight, 132)}px`;
    updateComposerState();
  }

  function updateComposerState() {
    $("#sendBtn").disabled = ui.sending || !$("#composer").value.trim();
  }

  function randomId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") return window.crypto.randomUUID();
    return `turn-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }

  async function sendMessage(explicitText) {
    const input = $("#composer");
    const text = String(explicitText ?? input.value).trim();
    if (!text || ui.sending) return;
    if (!session.id) await createConversation(true);
    if (!session.id) return;
    const conversationId = session.id;
    ui.sending = true;
    const localId = `local-${Date.now()}`;
    session.messages.push({ id: localId, role: "user", content: text, meta: {}, created_at: new Date().toISOString() });
    input.value = "";
    autoResize();
    renderMessages();
    updateComposerState();
    const clientMessageId = randomId();
    try {
      const data = await api(`/api/conversations/${encodeURIComponent(conversationId)}/messages`, {
        method: "POST",
        body: JSON.stringify({ message: text, client_message_id: clientMessageId }),
      });
      if (session.id !== conversationId) return;
      ui.sending = false;
      session.messages.push(data.message);
      session.serverState = data.state || {};
      renderMessages();
      updateContext();
      updateComposerState();
      refreshStats();
    } catch (error) {
      if (session.id !== conversationId) return;
      ui.sending = false;
      const index = session.messages.findIndex((message) => message.id === localId);
      if (index >= 0) session.messages.splice(index, 1);
      if (!input.value) input.value = text;
      autoResize();
      renderMessages();
      updateComposerState();
      showToast(error.message || "发送失败，请稍后重试");
    }
  }

  function closeSidebar() {
    $("#sidebar").classList.remove("open");
    $("#sidebarOverlay").classList.remove("show");
  }

  function openSidebar() {
    $("#sidebar").classList.add("open");
    $("#sidebarOverlay").classList.add("show");
  }

  function switchView(view) {
    if (!VIEW_META[view]) return;
    ui.view = view;
    $$(".nav-item").forEach((button) => button.classList.toggle("active", button.dataset.view === view));
    $$(".view").forEach((section) => section.classList.toggle("active", section.id === `${view}View`));
    const [title, subtitle] = VIEW_META[view];
    $("#viewTitle").textContent = title;
    $("#viewSubtitle").textContent = subtitle;
    closeSidebar();
    if (view === "chat") {
      window.requestAnimationFrame(() => {
        const list = $("#messageList");
        list.scrollTop = list.scrollHeight;
      });
    } else if (view === "tickets") loadTickets();
    else if (view === "handoffs") loadHandoffs();
    else if (view === "logs") loadLogs();
    else if (view === "knowledge") loadKnowledge();
  }

  // ------------------------------- tickets -------------------------------

  function statCards(items) {
    return items.map((item) => `
      <div class="stat-card ${item.color || ""}">
        <span class="stat-label">${esc(item.label)}</span>
        <strong class="stat-value">${esc(item.value)}</strong>
        <span class="stat-note">${esc(item.note || "")}</span>
      </div>`).join("");
  }

  async function loadTickets() {
    const container = $("#ticketList");
    if (!ui.tickets.length) container.innerHTML = '<div class="loading-block">正在加载工单…</div>';
    try {
      const data = await api("/api/tickets");
      ui.tickets = data.items || [];
      renderTickets();
    } catch (error) {
      container.innerHTML = `<div class="loading-block">${esc(error.message)}</div>`;
    }
  }

  function renderTickets() {
    const tickets = ui.tickets;
    const count = (status) => tickets.filter((ticket) => ticket.status === status).length;
    $("#ticketStats").innerHTML = statCards([
      { label: "工单总数", value: tickets.length, note: "对话建单与演示种子", color: "blue" },
      { label: "待受理", value: count("待受理"), note: "等待服务台接单", color: "amber" },
      { label: "处理中", value: count("处理中"), note: "工程师正在跟进", color: "blue" },
      { label: "已解决", value: count("已解决") + count("已关闭"), note: "完成闭环或已归档", color: "green" },
    ]);
    if (!tickets.length) {
      $("#ticketList").innerHTML = '<div class="empty-state">还没有工单。到智能接待里说“设备报修”，走完确认流程后会出现在这里。</div>';
      return;
    }
    const rows = tickets.map((ticket) => {
      let action = '<span class="cell-sub">已归档</span>';
      if (ticket.status === "待受理") action = `<button type="button" class="action-btn" data-ticket-action="start" data-ticket-no="${esc(ticket.ticket_no)}">开始处理</button>`;
      else if (ticket.status === "处理中") action = `<button type="button" class="action-btn success" data-ticket-action="solve" data-ticket-no="${esc(ticket.ticket_no)}">标记已解决</button>`;
      else if (ticket.status === "已解决") action = `<button type="button" class="action-btn muted" data-ticket-action="close" data-ticket-no="${esc(ticket.ticket_no)}">关闭工单</button>`;
      const origin = ticket.conversation_id && ticket.conversation_id !== "演示会话" ? `会话 #${ticket.conversation_id.slice(0, 8)}` : "演示种子";
      return `<tr>
        <td><span class="ticket-code">${esc(ticket.ticket_no)}</span><span class="cell-sub">${esc(origin)}</span></td>
        <td><span class="cell-main">${esc(ticket.symptom)}</span><span class="cell-sub">${esc(ticket.summary)}</span></td>
        <td><span class="cell-main">${esc(ticket.employee_id)}</span><span class="cell-sub">${esc(ticket.department)}</span></td>
        <td><span class="status-badge ${priorityClass(ticket.urgency)}">${esc(ticket.urgency)}</span></td>
        <td><span class="status-badge ${statusClass(ticket.status)}">${esc(ticket.status)}</span></td>
        <td><span class="cell-main">${esc(ticket.assignee || "待分配")}</span><span class="cell-sub">${formatDateTime(ticket.updated_at)}</span></td>
        <td>${action}</td>
      </tr>`;
    }).join("");
    $("#ticketList").innerHTML = `<table class="datatable">
      <thead><tr><th>工单号</th><th>故障摘要</th><th>申请人与部门</th><th>紧急程度</th><th>状态</th><th>处理人 / 更新时间</th><th>操作</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  }

  async function handleTicketAction(button) {
    const action = button.dataset.ticketAction;
    const ticketNo = button.dataset.ticketNo;
    const nextStatus = { start: "处理中", solve: "已解决", close: "已关闭" }[action];
    if (!ticketNo || !nextStatus) return;
    button.disabled = true;
    try {
      await api(`/api/tickets/${encodeURIComponent(ticketNo)}`, {
        method: "PATCH",
        body: JSON.stringify({ status: nextStatus }),
      });
      showToast(`${ticketNo} 已更新为「${nextStatus}」`);
      await Promise.all([loadTickets(), refreshStats()]);
    } catch (error) {
      button.disabled = false;
      showToast(error.message);
    }
  }

  // ------------------------------- handoffs -------------------------------

  async function loadHandoffs() {
    const container = $("#handoffList");
    if (!ui.handoffs.length) container.innerHTML = '<div class="empty-state">正在加载人工队列…</div>';
    try {
      const data = await api("/api/handoffs");
      ui.handoffs = data.items || [];
      renderHandoffs();
    } catch (error) {
      container.innerHTML = `<div class="empty-state">${esc(error.message)}</div>`;
    }
  }

  function renderHandoffs() {
    const items = ui.handoffs;
    const count = (status) => items.filter((item) => item.status === status).length;
    $("#handoffStats").innerHTML = statCards([
      { label: "待接入", value: count("待接入"), note: "需要人工尽快接手", color: "amber" },
      { label: "处理中", value: count("处理中"), note: "已有客服跟进", color: "blue" },
      { label: "已解决", value: count("已解决"), note: "用户会话已释放", color: "green" },
      { label: "高优先级", value: items.filter((item) => item.priority === "高").length, note: "投诉与强烈不满", color: "red" },
    ]);
    if (!items.length) {
      $("#handoffList").innerHTML = '<div class="empty-state">人工队列还是空的。可以试试在对话中发送“我要投诉”，或连续三次询问知识库未覆盖的问题。</div>';
      return;
    }
    $("#handoffList").innerHTML = items.map((item) => {
      let actions = "";
      if (item.status === "待接入") {
        actions = `<button type="button" class="action-btn" data-handoff-action="accept" data-handoff-no="${esc(item.handoff_no)}">一键接手${icon("arrow")}</button>`;
      } else if (item.status === "处理中") {
        actions = `<button type="button" class="action-btn success" data-handoff-action="close" data-handoff-no="${esc(item.handoff_no)}">标记已解决</button>`;
      }
      const owner = item.status === "待接入"
        ? `尚未分配 · 创建于 ${formatDateTime(item.created_at)}`
        : `${esc(item.assignee || "客服")} · 更新于 ${formatDateTime(item.updated_at)}`;
      const priority = priorityClass(item.priority);
      return `<article class="handoff-item ${priority}">
        <div class="handoff-head">
          <span class="handoff-no">${esc(item.handoff_no)}</span>
          <span class="status-badge ${priority}">优先级 · ${esc(item.priority)}</span>
          <span class="status-badge ${statusClass(item.status)}">${esc(item.status)}</span>
          <span class="handoff-time">${formatDateTime(item.created_at)}</span>
        </div>
        <p class="handoff-reason">${icon("alert")}触发原因：${esc(item.trigger_reason)}${item.ticket_no ? ` · 关联工单 ${esc(item.ticket_no)}` : ""}</p>
        <pre class="handoff-summary">${esc(item.summary)}</pre>
        <div class="handoff-foot"><span class="handoff-owner">${owner}</span><div class="handoff-actions">${actions}</div></div>
      </article>`;
    }).join("");
  }

  async function handleHandoffAction(button) {
    const action = button.dataset.handoffAction;
    const handoffNo = button.dataset.handoffNo;
    if (!handoffNo) return;
    button.disabled = true;
    try {
      let result;
      if (action === "accept") {
        result = await api(`/api/handoffs/${encodeURIComponent(handoffNo)}/accept`, {
          method: "POST",
          body: JSON.stringify({ assignee: "值班工程师 陈工" }),
        });
        showToast(`${handoffNo} 已由 ${result.handoff.assignee} 接手`);
      } else if (action === "close") {
        result = await api(`/api/handoffs/${encodeURIComponent(handoffNo)}/close`, { method: "POST", body: "{}" });
        showToast(`${handoffNo} 已标记解决，原会话已释放`);
        if (session.id && result.handoff.conversation_id === session.id) await refreshConversation();
      } else {
        return;
      }
      await Promise.all([loadHandoffs(), refreshStats()]);
    } catch (error) {
      button.disabled = false;
      showToast(error.message);
    }
  }

  // ------------------------------- logs -------------------------------

  async function loadLogs() {
    const container = $("#logList");
    if (!ui.logs.length) container.innerHTML = '<div class="loading-block">正在加载运行日志…</div>';
    try {
      const data = await api("/api/logs?limit=100");
      ui.logs = data.items || [];
      const metrics = data.metrics || {};
      const avg = Number(metrics.avg_latency_ms || 0);
      const latency = avg >= 1000 ? `${(avg / 1000).toFixed(2)} s` : `${Math.round(avg)} ms`;
      $("#logMetrics").innerHTML = statCards([
        { label: "总交互次数", value: metrics.total_interactions ?? 0, note: "真实请求，已排除纯问候", color: "blue" },
        { label: "自助解决率", value: `${metrics.self_service_rate ?? 0}%`, note: "未转人工且未拒答的占比", color: "green" },
        { label: "转人工率", value: `${metrics.handoff_rate ?? 0}%`, note: "主动、投诉与连续未解决", color: "amber" },
        { label: "平均端到端耗时", value: latency, note: "本地执行，不含网络波动", color: "blue" },
      ]);
      if (!ui.logs.length) {
        container.innerHTML = '<div class="empty-state">还没有交互日志。到智能接待里发起一次提问，这里就会留下可追溯记录。</div>';
        return;
      }
      const rows = ui.logs.map((item) => {
        const conf = typeof item.confidence === "number" ? `${Math.round(item.confidence * 100)}%` : "—";
        const statusText = LOG_STATUS[item.status] || item.status;
        const routeText = ROUTE_LABELS[item.route] || item.route;
        const citationCount = Array.isArray(item.citations) ? item.citations.length : 0;
        return `<tr>
          <td class="nowrap">${formatDateTime(item.created_at)}</td>
          <td><span class="cell-main">${esc(item.intent_label || item.intent)}</span></td>
          <td><code title="${esc(item.route)}">${esc(routeText)}</code></td>
          <td>${conf}</td>
          <td><span class="status-badge ${logStatusClass(item.status)}">${esc(statusText)}</span></td>
          <td>${citationCount ? `${citationCount} 条` : "—"}</td>
          <td class="nowrap">${esc(item.latency_ms)} ms</td>
        </tr>`;
      }).join("");
      container.innerHTML = `<table class="datatable log-table">
        <thead><tr><th>时间</th><th>识别意图</th><th>执行路径</th><th>置信度</th><th>结果状态</th><th>引用</th><th>耗时</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    } catch (error) {
      container.innerHTML = `<div class="loading-block">${esc(error.message)}</div>`;
    }
  }

  // ------------------------------- knowledge -------------------------------

  async function loadKnowledge() {
    try {
      const data = await api("/api/kb");
      ui.kb = data.documents || [];
      const sections = new Set();
      ui.kb.forEach((doc) => doc.sections.forEach((section) => sections.add(`${doc.doc_id}:${section}`)));
      $("#kbHighlights").innerHTML = `
        <div class="kb-hero-copy">
          <span class="kb-eyebrow">${icon("shield")}KNOWLEDGE GROUNDING</span>
          <h3>回答之前，先在制度里找到依据</h3>
          <p>员工提问后，系统用 BM25 从切块后的制度文本召回相关内容；只有实词覆盖率与相关度同时达标，才会生成带 [1] 编号引用的回答。相关度不足时明确拒答，而不是编造。</p>
        </div>
        <div class="kb-hero-stats">
          <div class="kb-hero-chip"><strong>${ui.kb.length}</strong><span>篇演示文档</span></div>
          <div class="kb-hero-chip"><strong>${Number(data.chunks) || 0}</strong><span>个检索片段</span></div>
          <div class="kb-hero-chip"><strong>${sections.size}</strong><span>个制度主题</span></div>
        </div>`;
      $("#kbList").innerHTML = ui.kb.map((doc) => `
        <article class="kb-card">
          <div class="kb-file-icon">${icon("file")}</div>
          <div class="kb-card-body">
            <h3>${esc(doc.title)}</h3>
            <p class="kb-meta">${esc(doc.doc_id)} · ${esc(String(doc.source || "").replace(`${doc.doc_id}_`, ""))}</p>
            <div class="kb-sections">${doc.sections.map((section) => `<span class="kb-chip">${esc(section)}</span>`).join("")}</div>
          </div>
        </article>`).join("");
    } catch (error) {
      $("#kbList").innerHTML = `<div class="empty-state">${esc(error.message)}</div>`;
    }
  }

  // ------------------------------- events & init -------------------------------

  function bindEvents() {
    $("#composer").addEventListener("input", autoResize);
    $("#composer").addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendMessage();
      }
    });
    $("#sendBtn").addEventListener("click", () => sendMessage());
    $("#newChatBtn").addEventListener("click", async () => {
      if (ui.sending) return;
      closeSidebar();
      await createConversation(false);
      switchView("chat");
    });
    $("#mobileMenuBtn").addEventListener("click", openSidebar);
    $("#sidebarOverlay").addEventListener("click", closeSidebar);
    $$(".nav-item").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.view)));

    $("#messageList").addEventListener("click", (event) => {
      const suggestion = event.target.closest("[data-suggestion]");
      if (suggestion) { sendMessage(suggestion.dataset.suggestion); return; }
      const quick = event.target.closest("[data-quick]");
      if (quick) { sendMessage(quick.dataset.quick); return; }
      const nav = event.target.closest("[data-nav]");
      if (nav) { switchView(nav.dataset.nav); return; }
      const copy = event.target.closest("[data-copy]");
      if (copy) copyText(copy.dataset.copy, "已复制工单号");
    });
    $("#copySessionBtn").addEventListener("click", () => {
      if (session.id) copyText(session.id, "已复制会话 ID");
      else showToast("会话尚未创建");
    });
    $("#ticketList").addEventListener("click", (event) => {
      const button = event.target.closest("[data-ticket-action]");
      if (button) handleTicketAction(button);
    });
    $("#handoffList").addEventListener("click", (event) => {
      const button = event.target.closest("[data-handoff-action]");
      if (button) handleHandoffAction(button);
    });
    document.addEventListener("click", (event) => {
      const button = event.target.closest("[data-refresh]");
      if (!button) return;
      const target = button.dataset.refresh;
      if (target === "tickets") loadTickets();
      else if (target === "handoffs") loadHandoffs();
      else if (target === "logs") loadLogs();
      else if (target === "knowledge") loadKnowledge();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeSidebar();
      const tag = (event.target.tagName || "").toLowerCase();
      if (event.key.toLowerCase() === "n" && !event.ctrlKey && !event.metaKey && !event.altKey && !["input", "textarea"].includes(tag)) {
        event.preventDefault();
        $("#newChatBtn").click();
      }
    });
  }

  async function init() {
    const now = new Date();
    $("#dateLabel").textContent = new Intl.DateTimeFormat("zh-CN", { month: "long", day: "numeric", weekday: "short" }).format(now);
    bindEvents();
    renderSlots({});
    updateContext();
    updateComposerState();
    await Promise.all([loadConfig(), refreshStats()]);
    await restoreConversation();
    $("#composer").focus();
  }

  init().catch((error) => {
    showToast(error.message || "初始化失败");
  });
})();
