"""裂纹检测项目测试：数据生成、标注格式、可视化、权重推理与报告一致性。

在项目目录运行：
    ..\..\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from generate_data import generate_dataset  # noqa: E402
from predict import calculate_iou, draw_detections, predict_source  # noqa: E402


def local_temp(prefix: str) -> tempfile.TemporaryDirectory:
    """在当前项目内创建临时目录，既便于清理，也不依赖系统临时目录权限。"""
    artifacts = PROJECT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=artifacts)


class SyntheticDataTests(unittest.TestCase):
    def test_generated_yolo_layout_and_normalized_boxes(self) -> None:
        with local_temp("crack-data-test-") as tmp:
            out = Path(tmp) / "crack_yolo"
            meta = generate_dataset(out, {"train": 4, "val": 2, "test": 2})
            self.assertEqual(meta["total"], 8)
            self.assertEqual(meta["image_size"], 640)
            for split in ("train", "val", "test"):
                image_dir = out / "images" / split
                label_dir = out / "labels" / split
                self.assertEqual(len(list(image_dir.glob("*.jpg"))), len(list(label_dir.glob("*.txt"))))
            boxes = 0
            for label_file in (out / "labels").rglob("*.txt"):
                for line in label_file.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    self.assertEqual(len(parts), 5)
                    self.assertEqual(parts[0], "0")
                    values = [float(v) for v in parts[1:]]
                    self.assertTrue(all(0.0 <= v <= 1.0 for v in values), (label_file, values))
                    self.assertGreater(values[2], 0.0)
                    self.assertGreater(values[3], 0.0)
                    boxes += 1
            self.assertEqual(boxes, meta["total_cracks"])
            sample = cv2.imread(str(next((out / "images" / "train").glob("*.jpg"))))
            self.assertEqual(sample.shape, (640, 640, 3))

    def test_generation_is_deterministic(self) -> None:
        with local_temp("crack-data-det-") as tmp:
            first = Path(tmp) / "a" / "crack_yolo"
            second = Path(tmp) / "b" / "crack_yolo"
            generate_dataset(first, {"train": 2, "val": 1, "test": 1})
            generate_dataset(second, {"train": 2, "val": 1, "test": 1})
            for split in ("train", "val", "test"):
                for label in (first / "labels" / split).glob("*.txt"):
                    other = second / "labels" / split / label.name
                    self.assertEqual(label.read_text(encoding="utf-8"), other.read_text(encoding="utf-8"))
            # 同一随机种子生成的图像像素也一致。
            name = "train_0001.jpg"
            self.assertTrue(np.array_equal(cv2.imread(str(first / "images" / "train" / name)), cv2.imread(str(second / "images" / "train" / name))))


class VisualizationTests(unittest.TestCase):
    def test_iou(self) -> None:
        self.assertAlmostEqual(calculate_iou(np.array([0, 0, 10, 10]), np.array([0, 0, 10, 10])), 1.0)
        self.assertEqual(calculate_iou(np.array([0, 0, 10, 10]), np.array([20, 20, 30, 30])), 0.0)
        self.assertAlmostEqual(calculate_iou(np.array([0, 0, 10, 10]), np.array([5, 0, 15, 10])), 50 / 150)

    def test_draw_detections_handles_canvas_edges(self) -> None:
        blank = np.full((240, 240, 3), 235, dtype=np.uint8)
        detections = [
            {"bbox_xyxy": [0, 0, 90, 45], "confidence": 0.93, "class_name": "crack"},
            {"bbox_xyxy": [170, 190, 239, 239], "confidence": 0.75, "class_name": "crack"},
        ]
        annotated = draw_detections(blank, detections)
        self.assertEqual(annotated.shape, blank.shape)
        self.assertFalse(np.array_equal(annotated, blank))
        # 框不会跑出画布；低置信度仍能在排序后绘制，且不崩溃。
        darker = np.count_nonzero(annotated[:, :, 0] < 210)
        self.assertGreater(darker, 100)
        self.assertEqual(draw_detections(blank, []).tolist(), blank.tolist())


@unittest.skipUnless((PROJECT / "weights" / "crack_yolo12n_best.pt").exists(), "尚未生成交付权重")
class DeliveredArtifactTests(unittest.TestCase):
    def test_checkpoint_exists_and_runs_single_image_prediction(self) -> None:
        weights = PROJECT / "weights" / "crack_yolo12n_best.pt"
        self.assertGreater(weights.stat().st_size, 1_000_000)
        source = sorted((PROJECT / "data" / "crack_yolo" / "images" / "test").glob("*.jpg"))[0]
        with local_temp("crack-pred-test-") as tmp:
            summary = predict_source(weights, source, Path(tmp), imgsz=320, conf=0.25)
            self.assertEqual(summary["total_images"], 1)
            self.assertEqual(len(list(Path(tmp).glob("*_pred.jpg"))), 1)
            self.assertTrue((Path(tmp) / "summary.json").exists())
            self.assertEqual(len(summary["images"]), 1)
            self.assertIn("合成数据", summary["notice"])
            record = summary["images"][0]
            for detection in record["detections"]:
                self.assertEqual(detection["class_name"], "crack")
                self.assertGreaterEqual(detection["confidence"], 0.25)

    def test_evaluation_report_is_consistent(self) -> None:
        report_path = PROJECT / "artifacts" / "evaluation_test.json"
        if not report_path.exists():
            self.skipTest("尚未运行 evaluate.py")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(report["synthetic_only"])
        self.assertEqual(report["split"], "test")
        self.assertEqual(report["dataset_stats"]["count"], 40)
        for name in ("map50", "map75", "map50_95", "fitness"):
            value = report["metrics"][name]
            self.assertIsInstance(value, (int, float))
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertLessEqual(report["metrics"]["map50_95"], report["metrics"]["map50"] + 1e-9)
        self.assertEqual(report["operating_point"]["confidence_threshold"], 0.25)
        for name in ("precision", "recall", "f1"):
            value = report["operating_point"][name]
            self.assertIsInstance(value, (int, float))
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
