"""使用 Ultralytics YOLOv12n 在本地 CPU 上训练单类别裂纹检测器。

默认从项目内 weights/yolo12n_pretrained.pt 进行迁移微调。该文件是官方 YOLOv12n
预训练权重，只保存在项目文件夹内。合成数据仅用于流程演示，请勿把合成集指标
当作真实现场性能。

用法（在项目目录）：
    ..\..\.venv\Scripts\python.exe -X utf8 train.py --epochs 30 --imgsz 416 --batch 8
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from offline_support import PROJECT_DIR, configure_environment


configure_environment()


def resolve_dataset_yaml(dataset_dir: Path, runtime_dir: Path) -> Path:
    source = dataset_dir / "dataset.yaml"
    if not source.exists():
        raise FileNotFoundError(f"找不到数据集配置 {source}，请先运行 generate_data.py。")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    target = runtime_dir / "dataset.resolved.yaml"
    root = dataset_dir.resolve().as_posix()
    lines = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("path:"):
            lines.append(f"path: {root}")
        else:
            lines.append(line)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv12n 工业裂纹检测训练（合成数据演示）")
    parser.add_argument("--data", default=str(PROJECT_DIR / "data" / "crack_yolo"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="Windows 本地演示默认 0，避免多进程问题")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--mosaic", type=float, default=0.0, help="合成数据背景较单一，默认关闭 mosaic 加速收敛")
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.0002, help="微调初始学习率，预训练权重通常用较小值")
    parser.add_argument("--model", default=str(PROJECT_DIR / "weights" / "yolo12n_pretrained.pt"), help="预训练权重路径")
    parser.add_argument("--name", default="train_finetune_lr2e4")
    parser.add_argument("--project", default=str(PROJECT_DIR / "artifacts" / "runs"))
    parser.add_argument("--resume", action="store_true", help="从上次的 last.pt 恢复")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    # 环境变量与离线字体替换必须在导入 ultralytics 之前就绪。
    from offline_support import load_yolo

    YOLO = load_yolo()

    dataset_yaml = resolve_dataset_yaml(Path(args.data), PROJECT_DIR / "artifacts")
    run_dir = Path(args.project) / args.name
    last_weight = run_dir / "weights" / "last.pt"
    started = time.perf_counter()
    if args.resume:
        if not last_weight.exists():
            raise FileNotFoundError(f"无法续训，未找到 {last_weight}")
        model = YOLO(str(last_weight))
        print(f"从 {last_weight} 恢复训练")
    else:
        if not Path(args.model).exists():
            raise FileNotFoundError(f"找不到预训练权重 {args.model}；可先用 Python 下载官方 yolo12n.pt 到 weights 目录。")
        model = YOLO(args.model)
        print(f"加载预训练权重 {args.model}")
        print(f"模型参数量 {sum(p.numel() for p in model.model.parameters()):,}；将在单类别缺陷数据上进行迁移微调。")
    print(f"数据集：{dataset_yaml}")
    print(f"输出目录：{run_dir}")
    model.train(
        data=str(dataset_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        cos_lr=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        mosaic=args.mosaic,
        warmup_epochs=args.warmup_epochs,
        amp=False,
        cache=False,
        plots=True,
        verbose=True,
    )
    elapsed = time.perf_counter() - started
    print(f"训练结束，用时 {elapsed / 60:.1f} 分钟。")
    print(f"最优权重：{run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
