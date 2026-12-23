# 基于 YOLOv12 的工业裂纹缺陷检测原型

一个完整可复现的 PyTorch + YOLOv12n 目标检测课程项目：**程序化合成裂纹数据 → YOLO 标注 → 官方预训练权重迁移微调 → 独立合成测试集评估 → 单张/批量推理可视化**。随项目交付已微调的权重 `weights/crack_yolo12n_best.pt`，拿到即可推理，无需重新训练。

![六张合成测试样本的模型预测结果](docs/prediction-gallery.jpg)

> **先说边界**：本项目的数据是程序生成的合成图，不是真实工业现场数据，没有使用任何企业专有图像。下述高分只说明训练、验证、推理与可视化流程可运行，不代表真实产线、公开基准或跨场景泛化性能。简历也按“合成数据原型”表述并注明范围。

## 1. 立即运行已训练模型

克隆仓库后，先在仓库根目录创建 `.venv` 并安装依赖（PyTorch、Ultralytics、OpenCV 等，首次安装体积较大）：

```powershell
# 在仓库根目录执行一次
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r projects\crack-detector\requirements.txt

# 运行已训练模型
cd projects\crack-detector
..\..\.venv\Scripts\python.exe -X utf8 predict.py --source data\crack_yolo\images\test --imgsz 320 --conf 0.25
```

macOS / Linux：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r projects/crack-detector/requirements.txt
cd projects/crack-detector
python -X utf8 predict.py --source data/crack_yolo/images/test --imgsz 320 --conf 0.25
```

Windows 也可以在仓库根目录双击 `一键运行-裂纹检测.bat`（需先完成上面的依赖安装）。它会对测试文件夹批量推理，完成后停在 `Press any key to continue` 等待查看。

输出：

- `artifacts/predictions/*_pred.jpg`：40 张带定位框、`crack` 与置信度的叠加图；
- `artifacts/predictions/summary.json`：逐图检测框 `xyxy/xywh/center`、置信度、推理耗时与汇总；
- 实测：40 张测试图（35 张含裂纹、5 张无缺陷）中检出 34 张裂纹图、共 34 个框；漏检 1 个正样本，无误报。`summary.json` 中单张调用平均模型耗时约 40–45 ms（随机器和运行波动，含逐次调用开销）。

只推理一张图并指定输出：

```powershell
..\..\.venv\Scripts\python.exe -X utf8 predict.py `
  --source data\crack_yolo\images\test\test_0004.jpg `
  --output artifacts\predictions_single --conf 0.25
```

预览图由 `make_gallery.py` 从预测结果自动拼成。框色为高对比亮蓝（BGR `(255,170,24)`）：深色描边、亮色内框、四角强调、深色底白字标签，兼容浅色陶瓷、灰色混凝土和深色屏幕。

## 2. 数据集：代码生成的 240 张合成图

运行 `generate_data.py` 不读取任何外部图片。它模拟 5 类背景和裂纹形态，自动输出 YOLO 检测标签。

| 划分 | 图像数 | 有裂纹 | 无缺陷负样本 | 裂纹框 |
|---|---:|---:|---:|---:|
| train | 160 | 139 | 21 | 139 |
| val | 40 | 33 | 7 | 33 |
| test | 40 | 35 | 5 | 35 |
| 合计 | **240** | 207 | 33 | **207** |

每个有裂纹的样本包含一个主裂纹实例（可带分支）；总计 207 个框以 `dataset_meta.json` 为准。

合成细节：

- **5 种材质**：拉丝金属（横向细纹、反光带）、喷漆金属（橘纹、色差）、混凝土（粗颗粒、孔隙）、陶瓷（平滑浅色、微污点）、深色屏幕/塑料（暗底、柔和反光、浅色亮裂纹）。
- **裂纹形态**：随机主走向、折线抖动、变宽度/端部收细、1–4 条分支、断裂碎屑；亮背景用深色裂纹，深色背景用亮色裂纹，并加轻微断面亮边。
- **无缺陷负样本**：约 12% 随机为无裂纹图，标签文件为空，用于观察误报；测试集有 5 张这种图。
- **可复现**：各 split 固定随机种子（202601/202602/202603）。`dataset.yaml` + `images/<split>/*.jpg` + `labels/<split>/*.txt` 为标准 YOLO 格式，类别只有一个 `0: crack`，坐标归一化到 `[0,1]`。`dataset_meta.json` 记录每张图的材质、是否有裂纹、标注框像素范围与种子。

重新生成（会覆盖 `data/crack_yolo`，输出约 20 MB）：

```powershell
..\..\.venv\Scripts\python.exe -X utf8 generate_data.py --overwrite
```

## 3. 模型与训练

### 3.1 实际使用的配置

| 项目 | 配置 |
|---|---|
| 模型 | Ultralytics `YOLOv12n` 检测模型；微调前 2,568,243 参数，约 6.5 GFLOPs |
| 初始化 | 官方 `yolo12n.pt` 预训练权重 → 单类别迁移微调；替代权重保存在 `weights/yolo12n_pretrained.pt` |
| 输入 / batch | 320×320 / 16 |
| 设备 | CPU（本机 12 代 Intel Core i9-12900H，PyTorch 2.8.0+cpu） |
| 优化器 / 学习率 | 显式 **AdamW**，`lr0=2e-4`，余弦退火 `cos_lr=True`，warmup 1 epoch |
| 数据增强 | Ultralytics 在线增强：随机水平翻转、HSV 色彩扰动、平移缩放等；合成图布局已统一，`mosaic=0.0` 以稳定小数据微调 |
| 轮数 / 选模 | **16 epochs**（约 204 秒 CPU）；按验证集指标保存 `best.pt`，最优验证 mAP@0.5=0.995、mAP@0.5:0.95≈0.940 |
| 权重 | 最终 `weights/crack_yolo12n_best.pt` 为 **5.22 MB** 的推理权重 |

官方预训练权重来源（下载到本项目内，没有写入用户目录）：

```text
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo12n.pt
SHA-256 419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6
```

> 官方预训练权重与 Ultralytics 代码受其各自开源/许可条款约束，本项目仅作学习与演示。

### 3.2 复现训练、评估、推理

```powershell
# 一条命令：必要时生成数据 -> 训练 -> 复制 best 到 weights -> 评估测试集 -> 批量推理
.\run_pipeline.ps1 -RegenerateData
```

也可以分步：

```powershell
..\..\.venv\Scripts\python.exe -X utf8 generate_data.py --overwrite
..\..\.venv\Scripts\python.exe -u -X utf8 train.py --epochs 16 --imgsz 320 --batch 16 --name train_finetune_lr2e4
Copy-Item artifacts\runs\train_finetune_lr2e4\weights\best.pt weights\crack_yolo12n_best.pt -Force
..\..\.venv\Scripts\python.exe -X utf8 evaluate.py --weights weights\crack_yolo12n_best.pt --split test
..\..\.venv\Scripts\python.exe -X utf8 predict.py --source data\crack_yolo\images\test --imgsz 320 --conf 0.25
..\..\.venv\Scripts\python.exe -X utf8 make_gallery.py
```

训练全程不访问外网：`offline_support.py` 在导入 Ultralytics 前把配置、Matplotlib 与 Torch 缓存目录指向项目内，并用 Windows 自带字体替代 Ultralytics 默认尝试从 GitHub 下载的 Arial 字体。预训练权重已提前保存在项目内。若训练被安全沙箱拦截，请在普通终端运行；这是 Windows 多进程管道限制，不是代码问题。

## 4. 实测结果：独立合成测试集（40 张、35 个裂纹框）

数据划分后测试集**没有用于训练、选模或调参**；评估只读取一次最优权重。指标由 `artifacts/evaluation_test.json` 记录，可由 `evaluate.py` 重跑。

| 指标 | 数值 | 说明 |
|---|---:|---|
| mAP@0.5 | **0.995** | IoU=0.5 时各类别 AP 平均；单类别 `crack` |
| mAP@0.75 | **0.995** | IoU=0.75 |
| mAP@0.5:0.95 | **0.934** | 0.5 到 0.95 多个 IoU 阈值平均，更能反映定位质量 |
| Precision @ conf 0.25 | **1.000** | 部署演示工作点（IoU=0.7）：无错误框 |
| Recall @ conf 0.25 | **0.971** | 35 个真实框中检出 34 个 |
| F1 @ conf 0.25 | **0.986** | 工作点综合指标 |
| 单张预处理 / 推理 / 后处理 | 0.22 / **17.97** / 0.32 ms | `evaluate.py` 的 CPU 指标，batch=8；不含 Python/命令行启动开销 |
| 参数 / 权重 | 约 257 万 / **5.22 MB** | 单类别检测头；推理权重已剥离优化器 |

说明：

- mAP 按惯例在低置信阈值（0.001）下扫描整条 P-R 曲线计算；`operating_point` 单独在 `conf=0.25` 下报告 Precision/Recall/F1，不能把低阈值下的大量候选当成部署点。
- `predict.py` 逐张调用还会包含每张的模型调用框架开销，所以 CLI 汇总平均约 41–43 ms/张、整体约 2–2.6 秒；重复评测的推理核心耗时以表格的 18 ms 为准。
- 40 张测试图检出 34 张有裂纹（共 34 个框），漏掉 1 个真实裂纹样例；5 张无缺陷负样本均未输出框。
- 指标是在**高度同分布的合成测试集**上的结果，背景、裂纹绘制方式、线条宽度都与训练集来源相同。**不能外推到真实工业产线**，也不能与公开数据集上的 YOLOv12mAP 直接对比。

运行 `evaluate.py` 后会生成测试评估图表（P-R 曲线、混淆矩阵、验证 batch 预测等）到 `artifacts/runs/evaluation/`，这些生成物不需要提交 Git。

## 5. 目录结构

```text
crack-detector/
├─ generate_data.py            # 合成图 + 分支裂纹 + YOLO 标注 + 元数据
├─ train.py                    # Ultralytics YOLOv12n 迁移微调
├─ evaluate.py                 # 独立测试集 mAP + conf=0.25 工作点指标 → JSON
├─ predict.py                  # 单张/文件夹推理、高对比框、JSON 摘要
├─ make_gallery.py             # 预测结果预览拼图
├─ offline_support.py          # 项目内缓存 + 本地字体，避免训练因联网字体卡住
├─ run_pipeline.ps1            # 训练/评估/推理一键流水线
├─ weights/
│  ├─ yolo12n_pretrained.pt    # 官方预训练初始权重（约 5.34 MB）
│  └─ crack_yolo12n_best.pt    # 已微调交付权重（5.22 MB）
├─ data/crack_yolo/
│  ├─ images/{train,val,test}/*.jpg    # 160 + 40 + 40 张 640×640
│  ├─ labels/{train,val,test}/*.txt    # 归一化 YOLO 标签（负样本为空）
│  ├─ dataset.yaml / dataset_meta.json
├─ artifacts/evaluation_test.json      # 已提交的测试指标报告
├─ artifacts/predictions/              # 运行 predict.py 后生成，不提交 Git
├─ artifacts/runs/                     # 运行训练/评估后生成，不提交 Git
├─ docs/prediction-gallery.jpg         # README 预览
├─ tests/test_pipeline.py              # 6 项 unittest
└─ requirements.txt
```

仓库保留最终权重 `weights/crack_yolo12n_best.pt` 与官方预训练初始权重 `weights/yolo12n_pretrained.pt`，数据生成结果也已提交，克隆后即可直接推理或重新微调。研发中曾尝试从零训练，但在小规模合成数据上收敛慢且不稳定，因此最终采用官方预训练权重微调。所有指标仅针对合成数据，不应表述为真实工业现场性能。

## 6. 环境与验证

已在以下环境验证：

```text
Python 3.10.11
torch 2.8.0+cpu, torchvision 0.23.0+cpu
ultralytics 8.3.202
opencv-python 4.12.0
numpy 2.2.6
```

`requirements.txt` 列出依赖。`offline_support.py` 会把 `.ultralytics/`、`.matplotlib/`、`.torch-cache/` 等运行时缓存放在项目目录，并在画图时使用本机字体，避免离线环境因尝试下载字体而卡住（代码优先使用 Windows 字体；其他系统有 matplotlib 自带字体回退）。

测试：

```powershell
..\..\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

已验证：**6 项通过**，覆盖 YOLO 目录与归一化框范围、生成确定性、IoU、边缘框绘制、成品权重单图推理、评估报告一致性。

## 7. 改进方向（也适合作为面试延伸问题）

1. 用经授权的真实裂纹数据（不同材质、光照、油污、反光、划痕干扰）做标注与分层划分，报告按材质/裂纹宽度分组的指标；当前分数不代表能直接上产线。
2. 明确业务工作点：漏检成本高时优先保留高 Recall（降低 `--conf`），误报成本高时提高阈值；还可做 TTA、模型集成。
3. 真实亚像素细裂纹可尝试更高输入分辨率、切片推理（SAHI）、分割辅助监督或异常检测混入无监督样本；当前合成裂纹有意画得较粗（约 3.2–6.2 px/640），比真实发丝裂纹容易。
4. 加入 ONNX/TensorRT 导出与 CPU 延迟基准、重复实验多种子均值±方差、失败案例可视化与数据版本管理；这些不属于本次已验证范围。
