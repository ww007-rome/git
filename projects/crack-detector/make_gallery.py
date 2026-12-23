"""把测试集预测结果拼成一张 3×2 预览图，便于 README/面试演示快速查看。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parent
MATERIAL_LABELS = {
    "brushed_metal": "拉丝金属",
    "painted_metal": "喷漆金属",
    "concrete": "混凝土",
    "ceramic": "陶瓷",
    "dark_screen": "深色屏幕",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default=str(PROJECT / "artifacts" / "predictions"))
    parser.add_argument("--output", default=str(PROJECT / "docs" / "prediction-gallery.jpg"))
    args = parser.parse_args()
    predictions = Path(args.predictions)
    summary = json.loads((predictions / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((PROJECT / "data" / "crack_yolo" / "dataset_meta.json").read_text(encoding="utf-8"))
    material_by_name = {item["name"]: item["material"] for item in meta["splits"]["test"]["samples"]}
    records = [record for record in summary["images"] if record["detection_count"] > 0]
    chosen: list[dict] = []
    used: set[str] = set()
    # 每种材质先选一张置信度最高的检出图（深色屏幕只在确有检出时出现）。
    for material in ("brushed_metal", "painted_metal", "concrete", "ceramic", "dark_screen"):
        candidates = [r for r in records if material_by_name.get(Path(r["source"]).stem) == material]
        if candidates:
            best = max(candidates, key=lambda r: r["detections"][0]["confidence"])
            chosen.append(best)
            used.add(best["source"])
    # 不足 6 张则用其余最高置信度预测结果补足。
    for record in sorted(records, key=lambda r: r["detections"][0]["confidence"], reverse=True):
        if len(chosen) >= 6:
            break
        if record["source"] not in used:
            chosen.append(record)
            used.add(record["source"])
    if not chosen:
        raise RuntimeError("没有可用的预测结果")
    tiles = []
    for record in chosen[:6]:
        image = cv2.imread(str(predictions / record["output"]))
        material = MATERIAL_LABELS.get(material_by_name.get(Path(record["source"]).stem, ""), "合成材质")
        # 左下角加小标签（OpenCV 默认字体只支持 ASCII；这里用英文材质 key）。
        raw_material = material_by_name.get(Path(record["source"]).stem, "synthetic")
        cv2.rectangle(image, (0, 608), (300, 640), (20, 26, 43), -1)
        cv2.putText(image, raw_material.replace("_", " "), (12, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (241, 247, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(image, (440, 440), interpolation=cv2.INTER_AREA))
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), grid, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("已生成预测预览：", output.resolve())
    for record in chosen[:6]:
        print(" ", record["source"], "confidence", record["detections"][0]["confidence"])


if __name__ == "__main__":
    main()
