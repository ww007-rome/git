"""裂纹检测推理：单张图片或文件夹，输出带框可视化图和 JSON 摘要。

用法（在项目目录）：
    ..\..\.venv\Scripts\python.exe -X utf8 predict.py --source data/crack_yolo/images/test
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from offline_support import PROJECT_DIR, load_yolo


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_WEIGHTS = PROJECT_DIR / "weights" / "crack_yolo12n_best.pt"
BOX_COLOR = (255, 170, 24)  # BGR：RGB(24,170,255)，高对比的亮蓝色框
SHADOW_COLOR = (26, 19, 12)


def calculate_iou(box: np.ndarray, other: np.ndarray) -> float:
    xx1 = max(float(box[0]), float(other[0]))
    yy1 = max(float(box[1]), float(other[1]))
    xx2 = min(float(box[2]), float(other[2]))
    yy2 = min(float(box[3]), float(other[3]))
    intersection = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = max(0.0, float(other[2] - other[0])) * max(0.0, float(other[3] - other[1]))
    return intersection / max(area_a + area_b - intersection, 1e-9)


def draw_detections(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """在原图上画高对比度裂纹框、类别与置信度。"""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        x1, y1, x2, y2 = [int(round(value)) for value in detection["bbox_xyxy"]]
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        # 深色外描边 + 亮色内框：在深色屏幕、灰色金属与浅色陶瓷上都清晰可辨。
        cv2.rectangle(canvas, (x1, y1), (x2, y2), SHADOW_COLOR, 6, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2, cv2.LINE_AA)
        # 四角加粗，增强细长目标的定位可读性。
        arm = max(10, min(20, int(min(x2 - x1, y2 - y1) * 0.25 + 7)))
        for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(canvas, (cx, cy), (cx + dx * arm, cy), BOX_COLOR, 4, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy * arm), BOX_COLOR, 4, cv2.LINE_AA)
        text = f"{detection['class_name']}  {detection['confidence']:.2f}"
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 0.58
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
        pad = 7
        label_x1 = max(0, min(width - text_w - 2 * pad - 1, x1))
        label_y1 = y1 - text_h - 2 * pad
        if label_y1 < 2:
            label_y1 = min(height - text_h - 2 * pad - 2, y1 + 3)
        label_x2 = label_x1 + text_w + 2 * pad
        label_y2 = label_y1 + text_h + 2 * pad
        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), (18, 26, 43), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), BOX_COLOR, 1, cv2.LINE_AA)
        cv2.putText(canvas, text, (label_x1 + pad, label_y2 - pad - baseline + 1), font, scale, (245, 249, 255), thickness, cv2.LINE_AA)
    return canvas


def collect_images(source: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"输入路径不存在：{source}")
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"不支持的图片格式：{source.suffix}")
        return [source]
    return sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def predict_source(
    weights: Path,
    source: Path,
    output: Path,
    *,
    imgsz: int = 320,
    conf: float = 0.25,
    iou: float = 0.5,
    device: str = "cpu",
    save_labels: bool = False,
) -> dict:
    weights = Path(weights).resolve()
    source = Path(source).resolve()
    output = Path(output).resolve()
    if not weights.exists():
        raise FileNotFoundError(f"找不到模型权重 {weights}。请检查 weights 目录或先运行训练。")
    images = collect_images(source)
    if not images:
        raise FileNotFoundError(f"输入目录没有支持的图片：{source}")
    if source.is_dir() and output == source:
        raise ValueError("输出目录不能与输入图片目录相同")
    output.mkdir(parents=True, exist_ok=True)

    YOLO = load_yolo()
    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in model.names.items()}
    records = []
    total_detections = 0
    started = time.perf_counter()
    for index, image_path in enumerate(images, start=1):
        results = model.predict(
            source=str(image_path), imgsz=imgsz, conf=conf, iou=iou,
            device=device, verbose=False, save=False,
        )
        result = results[0]
        raw = result.orig_img
        height, width = raw.shape[:2]
        detections = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confidences = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for box_coords, score, class_id in zip(xyxy, confidences, classes):
                x1, y1, x2, y2 = [float(value) for value in box_coords]
                detections.append(
                    {
                        "class_id": int(class_id),
                        "class_name": names.get(int(class_id), "crack"),
                        "confidence": round(float(score), 4),
                        "bbox_xyxy": [round(value, 2) for value in (x1, y1, x2, y2)],
                        "bbox_xywh": [round(value, 2) for value in (x1, y1, x2 - x1, y2 - y1)],
                        "center_xy": [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)],
                        "area_ratio": round((x2 - x1) * (y2 - y1) / max(width * height, 1), 5),
                    }
                )
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        annotated = draw_detections(raw, detections)
        target = output / f"{image_path.stem}_pred.jpg"
        cv2.imwrite(str(target), annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if save_labels:
            lines = []
            for item in detections:
                x1, y1, x2, y2 = item["bbox_xyxy"]
                lines.append(
                    f"{item['class_id']} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                    f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f} {item['confidence']:.4f}"
                )
            (output / f"{image_path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        records.append(
            {
                "source": image_path.name,
                "output": target.name,
                "width": width,
                "height": height,
                "detection_count": len(detections),
                "detections": detections,
                "inference_ms": round(float(result.speed.get("inference", 0.0)), 2),
            }
        )
        total_detections += len(detections)
        if len(images) > 8 and (index % 10 == 0 or index == len(images)):
            print(f"  已处理 {index}/{len(images)} 张", flush=True)
    elapsed = time.perf_counter() - started
    summary = {
        "model": weights.name,
        "device": device,
        "imgsz": imgsz,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "source": str(source),
        "output_dir": str(output),
        "total_images": len(images),
        "images_with_cracks": sum(1 for record in records if record["detection_count"]),
        "total_detections": total_detections,
        "average_inference_ms": round(sum(r["inference_ms"] for r in records) / len(records), 2),
        "wall_time_seconds": round(elapsed, 2),
        "notice": "模型在合成数据上训练，仅用于工程流程演示；不代表真实工业现场性能。",
        "images": records,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="裂纹检测推理与可视化")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", required=True, help="单张图片或图片文件夹")
    parser.add_argument("--output", default=str(PROJECT_DIR / "artifacts" / "predictions"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-labels", action="store_true")
    args = parser.parse_args()
    summary = predict_source(
        Path(args.weights), Path(args.source), Path(args.output),
        imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device,
        save_labels=args.save_labels,
    )
    print(f"完成 {summary['total_images']} 张推理：{summary['images_with_cracks']} 张检出裂纹，"
          f"共 {summary['total_detections']} 个框，平均 model inference {summary['average_inference_ms']} ms/张。")
    print("可视化结果与 summary.json：", summary["output_dir"])


if __name__ == "__main__":
    main()
