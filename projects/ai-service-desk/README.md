# 企服台 · 企业 IT 服务台智能助手

一个可直接在本机运行的 AI 应用开发项目：**本地 RAG 制度问答 + 多轮报修槽位 + 工单工具闭环 + 人工交接 + 运行日志**。页面、后端、知识库、测试与运行脚本都随项目交付；默认不配置模型密钥也能完整演示。

![RAG 回答与引用溯源](docs/screenshots/service-desk-rag.png)

## 1. 立即运行

要求 Python 3.10+（已在 Python 3.10.11 验证）。建议在仓库根目录创建 `.venv`，安装依赖后进入本项目运行：

```powershell
# 在仓库根目录执行一次
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r projects\ai-service-desk\requirements.txt

# 启动网页助手
cd projects\ai-service-desk
..\..\.venv\Scripts\python.exe -X utf8 app.py --port 7860 --open
```

macOS / Linux：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r projects/ai-service-desk/requirements.txt
cd projects/ai-service-desk
python app.py --port 7860 --open
```

Windows 也可以在仓库根目录直接双击 `一键启动-IT服务台.bat`（前提是已经按上面创建了 `.venv` 并安装依赖），或在本目录运行 `.\run_demo.ps1 -Port 7860`。启动成功时黑色窗口会显示本地地址并保持打开，这是正常现象；关闭窗口或按 `Ctrl+C` 才会停止服务。

浏览器会打开 <http://127.0.0.1:7860>。终端按 `Ctrl+C` 停止；服务只监听本机回环地址，不对外网开放。首次启动时自动在 `data/service_desk.sqlite3` 创建演示数据库并写入 3 个演示账号与 3 个示例工单。该运行期数据库不提交到 Git，删除它即可重置演示。

> 所有演示数据、账号、电话、制度均为**虚构示例**。本项目的“密码”“验证码”等脱敏规则只是工程演示，不是生产级 DLP；请勿录入真实凭据或敏感资料。

### 依赖与环境

- 后端依赖见 [`requirements.txt`](requirements.txt)：只有 Flask；其余为 Python 标准库与 SQLite。
- 已验证环境：Python 3.10.11 + Flask 3.1.0。
- 前端为原生 HTML/CSS/JavaScript，不需要 Node.js、npm 或任何 CDN。

## 2. 推荐的 3 分钟演示路线

| 步骤 | 操作 | 看到的工程能力 |
|---|---|---|
| 1 | 在欢迎卡片点击“密码多久需要更换？”，或输入“公司制度规定密码多久需要更换一次？” | 回答给出 90/60 天并带 `[1]`；气泡内可展开原文；右侧显示意图、置信度、执行路径与知识来源 |
| 2 | 点击“发起新对话”，发送下方向量中的整句报修信息 | 6 项槽位被抽取，右侧 6/6；先展示摘要与“确认创建 / 取消报修”，**确认前不写工单** |
| 3 | 点击“确认创建” | 返回真实工单号与工单卡片；`工单中心` 出现新工单，可继续“开始处理 / 标记已解决 / 关闭工单” |
| 4 | 发送“查一下工单 TK-20261218-001 的进度”或直接查刚创建的工单 | 实时读取 SQLite 工单状态，不是模型编造结果 |
| 5 | 发送“我要投诉，维修服务态度太差了。” | 生成**高优先级**人工移交单；切换到“人工队列”点击“一键接手”，状态变为处理中 |
| 6 | 打开“运行日志” | 看到真实请求的意图、路由、置信度、引用数和耗时；指标来自 SQLite 的 `interaction_logs` |

一键填满报修槽位的示例（直接粘贴到输入框）：

```text
帮我报修：工号 IT2026001，研发部，设备 PC-2024-018，昨天下午开始无法开机、屏幕黑屏，比较紧急。
```

还可以试：

- 账号只读查询：`查询账号状态 IT2026001`、`查一下账号 FN2026018 的状态`
- 低置信拒答：`公司食堂的补贴标准是多少？`（知识库没有财务/福利制度，应明确拒答，而不是硬答）
- 连续未解决：连续 3 次询问超出知识库的问题后自动转人工
- 槽位进行中改办他事：回复“我要报修”→再说“查一下账号 FN2026018 的状态”，会跳出报修槽位并正确路由
- 人工接手后输入“谢谢，已解决”：若已由人工接手，可结束本次移交并重新开始咨询

![报修信息 6/6 确认界面](docs/screenshots/service-desk-repair-confirm.png)

## 3. 功能与实现对应关系

| 能力 | 实现位置 | 说明 |
|---|---|---|
| 混合意图路由 | `service_desk/nlu.py`、`agent.py` | 关键词规则快路径；规则不确定且配置了 LLM 时调用模型分类兜底；不把“人工客服电话是多少”误当转人工 |
| 多轮槽位 | `agent.py` | 员工号、部门、设备编号、故障现象、发生时间、紧急程度；LLM 可选地润色摘要，离线使用固定模板 |
| RAG 与引用 | `rag.py`、`kb/*.md` | 7 篇虚构制度、39 个片段；中文单字/二元词 BM25 + 实词覆盖率；回答只引用检索片段 |
| 选择性模型增强 | `llm.py` | OpenAI 兼容 `/chat/completions`，仅标准库 `urllib`；无密钥、超时、返回无效引用时全部安全退回离线 |
| 工具与数据 | `repository.py`、`db.py` | SQLite 表：tickets/accounts/handoffs/messages/logs/turn_requests；账号查询只读 |
| 写操作确认与幂等 | `agent.py` | `repair_confirm` 状态，只有明确确认才创建；同一个 `client_message_id` 重试返回缓存结果，不重复建单 |
| 人工交接 | `agent.py`、`repository.py` | 主动要求、投诉高优先级、连续 3 轮未解决；摘要含用户诉求/已确认信息/已尝试步骤/未解决点 |
| 脱敏 | `privacy.py` | 带标签的密码/验证码/密钥、手机/邮箱/证件/银行卡等；落库和送 LLM 前调用 |
| 可观测性 | `repository.py`、前端 | 交互日志、工单/人工队列统计；每次请求记录 route、confidence、latency、status |
| 前端 | `templates/index.html`、`static/app.js`、`static/styles.css` | 原生 HTML/CSS/JS，零 CDN/在线字体；响应式三栏、消息流式打字态、引用折叠、卡片、看板 |

RAG 不是“所有问题都答”：`confidence = (1 - exp(-BM25/4.5)) × 实词覆盖率`，默认阈值 0.55。阈值以下是 `rag_low_confidence` 拒答并累计未解决轮次；阈值以上才进入抽取式或可选 LLM 回答。该设计用于演示可解释的拒答与引用边界，不是通用语义检索的替代品。

## 4. 架构与目录

```text
浏览器（原生 JS：对话/工单/人工/日志/知识库）
   │  JSON over fetch
Flask 路由层  web.py
   │
ServiceDeskAgent  agent.py ── 隐私脱敏 privacy.py（写库/送模型前）
   ├─ 规则意图/槽位 NLU nlu.py ──可选─▶ LLM 分类兜底 llm.py
   ├─ BM25 KnowledgeBase rag.py ◀── kb/*.md
   ├─ 工具接口 repository.py ◀──▶ SQLite data/service_desk.sqlite3
   └─ 状态机：报修槽位→确认→建单；工单/账号查询；低置信拒答；人工移交
```

```text
ai-service-desk/
├─ app.py                      # 启动入口：--host / --port / --open
├─ run_demo.ps1 / 启动演示.cmd
├─ service_desk/
│  ├─ config.py                # env/.env 与可选 LLM 设置
│  ├─ db.py                    # 表结构、种子数据
│  ├─ repository.py            # SQL、工单、账号、移交单、日志
│  ├─ privacy.py               # 脱敏
│  ├─ rag.py                   # BM25、关键词覆盖率、抽取式回答、引用
│  ├─ nlu.py                   # 意图规则、槽位解析、时间/紧急程度
│  ├─ llm.py                   # OpenAI 兼容客户端，可选
│  ├─ agent.py                 # 对话状态机与路由
│  └─ web.py                   # Flask API 与错误处理
├─ templates/index.html        # 单页应用骨架 + 内联 SVG
├─ static/app.js, styles.css   # 前端交互与样式
├─ kb/*.md                     # 7 篇虚构制度/FAQ
├─ tests/test_service_desk.py  # 20 项 unittest
├─ docs/screenshots/           # 真实浏览器验收截图
├─ requirements.txt / .env.example
└─ data/                       # 运行期 SQLite（首次启动自动创建）
```

## 5. 可选的大模型接入

默认离线模式不需要模型，也没有任何外发请求。想体验 DeepSeek/Qwen/Ollama 时，在项目目录把 `.env.example` 复制为 `.env` 并取消对应行注释，然后**重启**演示。配置只从进程环境或项目 `.env` 读取，密钥不会写入 SQLite，也不会通过 `/api/config` 返回。

| 供应商 | 需要设置的项 |
|---|---|
| DeepSeek | `DEEPSEEK_API_KEY`；可选 `LLM_MODEL=deepseek-chat` |
| 通义千问 DashScope | `DASHSCOPE_API_KEY`；也可显式 `LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`、`LLM_MODEL=qwen-plus` |
| 本机 Ollama | `LLM_BASE_URL=http://127.0.0.1:11434/v1`、`LLM_MODEL=qwen2.5:7b`（本地端点不需要 Key） |

启用条件：未设置 `LLM_DISABLED=1`、有合法 base URL/model、存在 Key 或端点为 localhost。在线时：

- 意图规则不确定 → 让 LLM 输出 `{"intent":"..."}`；不合法或异常仍当未知。
- 已召回的片段作为**唯一上下文**交给模型；若模型返回无 `[n]` 引用、引用编号越界或 `INSUFFICIENT_EVIDENCE`，回退为抽取式原文回答，不信任模型自由发挥。
- 报修摘要可由模型压缩，但槽位抽取/确认/落库是确定性代码；摘要异常回退模板。
- **验证范围说明**：本机当前无外网、无 API Key，本次端到端验收是离线模式；在线调用分支仅按兼容协议实现，未使用真实第三方账号做联网验证。断网/超时会自动回退，不影响演示。

## 6. API 速查

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/api/health`、`/api/config` | 健康检查 / 公开运行配置（不含密钥） |
| POST | `/api/conversations` | 新建会话并取得欢迎消息 |
| GET | `/api/conversations/<id>` | 会话消息与右侧面板状态 |
| POST | `/api/conversations/<id>/messages` | 发送消息：`{message, client_message_id?}`；相同 client id 幂等 |
| GET | `/api/tickets` | 工单列表（含种子与新工单） |
| PATCH | `/api/tickets/<ticket_no>` | 更新状态：待受理→处理中→已解决→已关闭 |
| GET | `/api/handoffs` | 人工队列与结构化摘要 |
| POST | `/api/handoffs/<no>/accept`、`/close` | 一键接手 / 标记解决并释放原会话 |
| GET | `/api/logs?limit=80`、`/api/stats` | 运行日志、指标、侧边栏计数 |
| GET | `/api/kb` | 本地知识库文档及章节 |

## 7. 测试与验收

在项目目录运行：

```powershell
..\..\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

最近一次结果：**20 项通过**（Python unittest，独立临时 SQLite，不污染演示库），覆盖脱敏、意图/槽位、RAG 引用/低置信、可选 LLM 的引用校验与回退、确认前不写、取消不写、幂等、槽位中切换意图、账号只读、投诉高优先级、连续未解决自动转人工、人工接手/解决、日志与状态流转。

另外使用无头 Chrome 做了真实浏览器回归：加载页面、点击建议卡得到带引用回答；报修建单→工单中心开始处理；投诉→人工队列一键接手；日志、知识库；390px 移动端无横向溢出。控制台异常为 0，相关截图见 `docs/screenshots/`。

## 8. 已知边界与改进方向

- 这是**单机演示作品**：没有登录/角色鉴权，不要直接暴露到公网或当作真实客服生产系统；管理端操作仅用于本地体验。
- 离线回答是“检索 + 抽取式引用”，无法处理复杂跨文档推理；拒答依赖阈值和规则，换领域需重新配置。真实上线应使用向量/混合检索、评测集与人工标注 bad case 持续评估。
- 规则脱敏有召回上限（例如未带标签的自由文本、图片/文件中的信息）；真实场景需要专门 DLP 和最小化收集。
- 不依赖 LangChain/FastAPI/Dify 也能运行本实现；它们是可以继续演进的方向，简历中已按“熟悉/了解”区分实际使用与了解程度。
