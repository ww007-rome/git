# Third-party notices

本仓库是学习与作品集项目，自写代码不附统一许可证；以下第三方组件/权重仍归其原作者所有，使用和再分发时请遵守各自条款。

| 组件 | 用途 | 许可 / 项目地址 |
|---|---|---|
| Flask | 企业 IT 服务台 Web 后端 | BSD-3-Clause · <https://flask.palletsprojects.com/> |
| PyTorch | 裂纹检测训练/推理 | BSD-3-Clause · <https://pytorch.org/> |
| Ultralytics / YOLOv12n | 目标检测模型与训练框架 | AGPL-3.0（或有商业许可选项）· <https://github.com/ultralytics/ultralytics> |
| OpenCV | 图像处理、标注框可视化 | Apache-2.0 · <https://opencv.org/> |
| NumPy | 数值计算 | BSD-3-Clause · <https://numpy.org/> |

`projects/crack-detector/weights/yolo12n_pretrained.pt` 是官方 YOLOv12n 预训练权重副本，供离线复现训练；`crack_yolo12n_best.pt` 是在合成数据上微调得到的权重。来源：<https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo12n.pt>，SHA-256：`419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6`。若计划商业使用或公开分发，请先确认 Ultralytics 的许可要求。

`projects/ai-service-desk/.env.example` 中只有占位符，不包含任何真实 API Key；仓库不提交 `.env` 或运行期数据库。
