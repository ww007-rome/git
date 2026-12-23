"""在独立测试划分上评估模型，并保存可追溯的 JSON 报告。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from offline_support import PROJECT_DIR, load_yolo
from train import resolve_dataset_yaml


DEFAULT_WEIGHTS = PROJECT_DIR / "weights" / "crack_yolo12n_best.pt"


def evaluate_model(
    weights: Path,
    dataset_dir: Path,
    *,
    imgsz: int = 320,
    split: str = "test",
    batch: int = 8,
    device: str = "cpu",
    name: str = "test_eval",
) -> dict:
    weights = Path(weights).resolve()
    if not weights.exists():
        raise FileNotFoundError(f"找不到模型权重：{weights}")
    dataset_dir = Path(dataset_dir).resolve()
    runtime_yaml = resolve_dataset_yaml(dataset_dir, PROJECT_DIR / "artifacts")
    YOLO = load_yolo()
    model = YOLO(str(weights))
    results = model.val(
        data=str(runtime_yaml), split=split, imgsz=imgsz, batch=batch,
        device=device, workers=0, project=str(PROJECT_DIR / "artifacts" / "runs" / "evaluation"),
        name=name, exist_ok=True, plots=True, verbose=False,
        conf=0.001, iou=0.7, max_det=300,
    )
    raw = {key: round(float(value), 6) for key, value in results.results_dict.items() if isinstance(value, (int, float))}
    box = results.box
    # mAP 按 Ultralytics 惯例在 conf=0.001 下扫描全部置信度点。
    # Precision/Recall 则另在演示实际使用的 conf=0.25 工作点评估，避免把极低阈值下
    # 的大量低置信候选误当成部署时的精确率。
    operating_conf = 0.25
    operating_results = model.val(
        data=str(runtime_yaml), split=split, imgsz=imgsz, batch=batch,
        device=device, workers=0, project=str(PROJECT_DIR / "artifacts" / "runs" / "evaluation"),
        name=f"{name}_conf25", exist_ok=True, plots=False, verbose=False,
        conf=operating_conf, iou=0.7, max_det=300,
    )
    operating_raw = {
        key: round(float(value), 6)
        for key, value in operating_results.results_dict.items()
        if isinstance(value, (int, float))
    }
    op_precision = operating_raw.get("metrics/precision(B)")
    op_recall = operating_raw.get("metrics/recall(B)")
    op_f1 = (
        round(2 * op_precision * op_recall / (op_precision + op_recall), 6)
        if op_precision and op_recall else 0.0
    )
    per_class = []
    for index, class_name in results.names.items():
        try:
            p, r, ap50, ap = box.class_result(int(index))
            per_class.append(
                {"class_id": int(index), "class_name": str(class_name),
                 "precision": round(float(p), 6), "recall": round(float(r), 6),
                 "map50": round(float(ap50), 6), "map50_95": round(float(ap), 6)}
            )
        except Exception as exc:  # 某些 Ultralytics 版本对空类别抛异常
            per_class.append({"class_id": int(index), "class_name": str(class_name), "note": type(exc).__name__})
    dataset_meta = {}
    meta_path = dataset_dir / "dataset_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        stats = meta.get("splits", {}).get(split, {})
        dataset_meta = {key: stats.get(key) for key in ("count", "with_crack", "negative_images", "cracks", "materials")}
    report = {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "synthetic_only": True,
        "notice": "合成数据流程验证指标，不代表真实工业现场、公开基准或生产泛化性能。",
        "weights": str(weights),
        "weights_name": weights.name,
        "weights_mb": round(weights.stat().st_size / 1024 / 1024, 2),
        "dataset": str(dataset_dir),
        "split": split,
        "dataset_stats": dataset_meta,
        "imgsz": imgsz,
        "conf_for_map": 0.001,
        "iou_for_map": 0.7,
        "metrics": {
            "map50": raw.get("metrics/mAP50(B)"),
            "map75": round(float(getattr(box, "map75", 0.0)), 6),
            "map50_95": raw.get("metrics/mAP50-95(B)"),
            "fitness": raw.get("fitness"),
        },
        "operating_point": {
            "confidence_threshold": operating_conf,
            "iou_threshold": 0.7,
            "precision": op_precision,
            "recall": op_recall,
            "f1": op_f1,
            "map50": operating_raw.get("metrics/mAP50(B)"),
            "map50_95": operating_raw.get("metrics/mAP50-95(B)"),
            "note": "conf=0.25 工作点的 Precision/Recall；实际阈值可按业务漏检/误报成本调整。",
        },
        "per_class": per_class,
        "speed_ms_per_image": {key: round(float(value), 3) for key, value in results.speed.items()},
        "environment": {
            "python": ".".join(str(part) for part in __import__("sys").version_info[:3]),
            "torch": torch.__version__,
            "ultralytics": __import__("ultralytics").__version__,
            "device": device,
        },
        "results_dir": str(Path(results.save_dir).resolve()),
    }
    output = PROJECT_DIR / "artifacts" / f"evaluation_{split}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 YOLOv12n 裂纹检测器")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--data", default=str(PROJECT_DIR / "data" / "crack_yolo"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--split", default="test", choices=["val", "test", "train"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="test_eval")
    args = parser.parse_args()
    report = evaluate_model(
        Path(args.weights), Path(args.data), imgsz=args.imgsz, split=args.split,
        batch=args.batch, device=args.device, name=args.name,
    )
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print("报告：", PROJECT_DIR / "artifacts" / f"evaluation_{args.split}.json")


if __name__ == "__main__":
    main()
