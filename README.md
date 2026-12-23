# AI 应用开发作品集

两个可本地运行、可复现实验的 AI 应用项目：一个偏 **LLM / RAG 应用工程**，一个偏 **PyTorch 目标检测**。

> 仓库只包含项目代码、合成数据、演示截图与模型权重，不包含个人简历、联系方式、虚拟环境或运行缓存。

| 项目 | 关键词 | 快速体验 |
|---|---|---|
| [企服台 · 企业 IT 服务台智能助手](projects/ai-service-desk/) | Python · Flask · SQLite · RAG · BM25 · 多轮槽位 · 人工交接 | 默认离线启动网页，无需 API Key |
| [基于 YOLOv12 的工业裂纹缺陷检测原型](projects/crack-detector/) | PyTorch · YOLOv12n · Ultralytics · OpenCV · 迁移微调 | 已带微调权重与合成测试集，运行即可出图 |

## 1. 企业 IT 服务台智能助手

![企业 IT 服务台：带引用的制度问答](projects/ai-service-desk/docs/screenshots/service-desk-rag.png)

**解决的问题**：员工咨询 IT 制度、设备报修、工单进度、账号状态时，助手按受控流程处理，而不是让大模型自由发挥。

- **RAG 引用与拒答**：7 篇本地制度 → 39 个片段 → BM25 打分 + 实词覆盖率置信度 → 带 `[1]` 引用；相关度低于阈值明确拒答，不硬编。
- **多轮报修闭环**：分轮抽取员工号、部门、设备编号、故障现象、发生时间、紧急程度；用户确认后才写 SQLite 工单，同一请求 ID 重试不重复建单。
- **真实工具与人工交接**：工单创建/进度查询/账号只读查询；投诉高优先级、主动要求或连续 3 轮未解决自动生成移交摘要，进入人工队列。
- **安全与可观测性**：入库与送模型前脱敏；每轮记录意图、路由、置信度、引用和耗时；提供工单中心、人工队列和日志看板。
- **可选的模型接入**：默认离线抽取式回答；可通过 `.env` 接入 DeepSeek、Qwen 或本机 Ollama 的 OpenAI 兼容接口，模型回答需通过引用校验，否则回退离线。
- **验证**：20 项 unittest 通过；真实无头 Chrome 回归覆盖 RAG、报修建单、工单流转、投诉转人工与手机布局。

截图（报修槽位确认）：

![报修信息确认](projects/ai-service-desk/docs/screenshots/service-desk-repair-confirm.png)

更详细的演示路线、架构、API 与边界见 [项目 README](projects/ai-service-desk/README.md)。

## 2. 基于 YOLOv12 的工业裂纹缺陷检测原型

![裂纹检测结果预览](projects/crack-detector/docs/prediction-gallery.jpg)

**解决的问题**：输入表面图片，输出裂纹的检测框、类别和置信度，演示完整的目标检测工程流程。

- **合成数据**：程序生成 5 类材质背景、主裂纹与分支，共 240 张 640×640 图片 / 207 个框，按 160/40/40 划分，含无缺陷负样本；固定随机种子可复现。
- **模型微调**：Ultralytics YOLOv12n + 官方预训练权重，单类别 `crack` 迁移微调；CPU、输入 320、batch 16、AdamW、余弦学习率、16 epochs。
- **独立测试**：合成测试集 40 张（35 正 / 5 负），mAP@0.5 **0.995**、mAP@0.5:0.95 **0.934**；conf=0.25 工作点 Precision **1.000**、Recall **0.971**。
- **推理与可视化**：单张/文件夹批量预测，输出高对比框叠加图、逐图坐标/置信度/耗时 JSON；核心推理约 18 ms/张（CPU）。
- **重要边界**：上述是**同分布合成测试集**的结果，不是真实工厂数据，不代表真实产线准确率；真实应用需经授权的现场数据重新训练并评估。
- **验证**：6 项 unittest 通过，涵盖数据格式、确定性、绘制与成品权重推理。

更详细的指标、模型卡、复现命令与已知边界见 [项目 README](projects/crack-detector/README.md)。

## 3. 快速开始（Windows）

要求 Python 3.10+（验证环境为 3.10.11）。在仓库根目录执行一次：

```powershell
git clone https://github.com/ww007-rome/git.git
cd git
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

安装后可以直接双击：

- `一键启动-IT服务台.bat`：启动网页服务，浏览器打开 <http://127.0.0.1:7860>；黑色窗口保持打开，`Ctrl+C` 停止。
- `一键运行-裂纹检测.bat`：对 40 张合成测试图批量检测，结果在 `projects\crack-detector\artifacts\predictions\`。

也可以命令行运行：

```powershell
# IT 服务台
cd projects\ai-service-desk
..\..\.venv\Scripts\python.exe -X utf8 app.py --port 7860 --open

# 裂纹检测
cd ..\crack-detector
..\..\.venv\Scripts\python.exe -X utf8 predict.py --source data\crack_yolo\images\test --imgsz 320 --conf 0.25
```

只运行服务台时不用安装 PyTorch：执行 `.\.venv\Scripts\python.exe -m pip install -r projects\ai-service-desk\requirements.txt` 即可。macOS/Linux 的对应命令见各项目 README。

## 4. 仓库结构与测试

```text
.
├─ README.md
├─ requirements.txt               # 两项目完整依赖
├─ THIRD_PARTY_NOTICES.md
├─ 一键启动-IT服务台.bat
├─ 一键运行-裂纹检测.bat
└─ projects/
   ├─ ai-service-desk/
   │  ├─ app.py / service_desk/   # Flask 入口与后端模块
   │  ├─ kb/                      # 本地制度知识库
   │  ├─ templates/ static/       # 无构建依赖的前端
   │  ├─ tests/                   # 20 项 unittest
   │  └─ docs/screenshots/        # 界面截图
   └─ crack-detector/
      ├─ generate_data.py         # 合成数据 + YOLO 标注
      ├─ train.py / evaluate.py / predict.py
      ├─ offline_support.py / run_pipeline.ps1
      ├─ data/crack_yolo/         # 已生成合成数据集
      ├─ weights/                 # 预训练权重 + 微调权重
      ├─ artifacts/evaluation_test.json
      ├─ docs/prediction-gallery.jpg
      └─ tests/                   # 6 项 unittest
```

在仓库根目录验证：

```powershell
cd projects\ai-service-desk
..\..\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
cd ..\crack-detector
..\..\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

## 5. 范围声明

- 两个项目均为**本地演示 / 学习原型**；服务台没有生产级登录鉴权，裂纹检测没有真实产线验证，不应直接当生产系统。
- 服务台默认离线可运行；在线大模型适配分支按 OpenAI 兼容协议实现，但真实第三方账号/密钥需自行配置。
- 裂纹检测数据是程序生成的合成图，指标仅用于验证训练—评估—推理链路的可复现性。
- 第三方组件与权重的许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
