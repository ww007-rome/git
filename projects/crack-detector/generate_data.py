"""生成可复现的合成裂纹数据集（YOLO 检测格式）。

这不是工业现场数据，也不是公开基准。它用于在无外网、无真实私域图像的情况下，
让本项目的标注、训练、验证、推理与可视化流程可以真实跑通。若用于任何实际决策，
请用经过授权、经人工复核的现场图像重新训练和评估。

用法（在项目目录）：
    ..\..\.venv\Scripts\python.exe -X utf8 generate_data.py --overwrite
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = ["crack"]
IMAGE_SIZE = 640
DEFAULT_COUNTS = {"train": 160, "val": 40, "test": 40}
SPLIT_SEEDS = {"train": 202601, "val": 202602, "test": 202603}


def _gaussian_field(rng: np.random.Generator, sigma: float) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, (IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
    if sigma > 0:
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    std = float(noise.std()) or 1.0
    return noise / std


def _overlay_color(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """mask: float [0,1], color: RGB（OpenCV 图像内部按 BGR 存储）。"""
    bgr = np.array([color[2], color[1], color[0]], dtype=np.float32)
    alpha = np.clip(mask, 0.0, 1.0)[..., None]
    return img.astype(np.float32) * (1.0 - alpha) + bgr * alpha


def _make_background(rng: np.random.Generator) -> tuple[np.ndarray, str, bool]:
    """返回 (RGB float 图像, 材质名, 是否为深色背景)。"""
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    nx, ny = (xx - IMAGE_SIZE / 2) / (IMAGE_SIZE / 2), (yy - IMAGE_SIZE / 2) / (IMAGE_SIZE / 2)
    kinds = ["brushed_metal", "painted_metal", "concrete", "ceramic", "dark_screen"]
    weights = [0.29, 0.21, 0.22, 0.17, 0.11]
    kind = rng.choice(kinds, p=weights)
    angle = rng.uniform(0, math.tau)
    gradient = rng.uniform(-16, 16) * (nx * math.cos(angle) + ny * math.sin(angle))
    vignette = rng.uniform(4, 12) * (nx * nx + ny * ny - 0.55)
    coarse = _gaussian_field(rng, rng.uniform(14, 28))
    medium = _gaussian_field(rng, rng.uniform(2.0, 5.0))
    fine = _gaussian_field(rng, rng.uniform(0.35, 0.8))

    if kind == "brushed_metal":
        base = rng.uniform(142, 188)
        tint = np.array([rng.uniform(-3, 2), rng.uniform(-1, 2), rng.uniform(0, 5)])
        lum = base + gradient + vignette + coarse * 5 + medium * 2.2 + fine * 1.4
        streak = cv2.GaussianBlur(rng.normal(0, 1, (IMAGE_SIZE, 1)).astype(np.float32), (1, 0), 1.0)
        streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=48, sigmaY=0.6)
        lum += streak * rng.uniform(4, 9)
        img = np.stack([lum + tint[0], lum + tint[1], lum + tint[2]], axis=-1)
        # 极细的平行机加工纹理，不产生裂纹标签。
        for _ in range(int(rng.integers(8, 18))):
            y0 = int(rng.integers(0, IMAGE_SIZE))
            x0 = int(rng.integers(-100, IMAGE_SIZE))
            x1 = x0 + int(rng.integers(90, 520))
            c = int(np.clip(lum[y0, int(np.clip(x0 + 5, 0, IMAGE_SIZE - 1))] + rng.normal(5, 2), 0, 255))
            cv2.line(img, (x0, y0), (x1, y0 + int(rng.integers(-2, 3))), (c, c, c), 1, cv2.LINE_AA)
    elif kind == "painted_metal":
        base = rng.uniform(152, 202)
        hue = rng.choice(["gray", "bluegray", "warm"])
        tint = {"gray": [0, 0, 0], "bluegray": [-4, 1, 7], "warm": [5, 2, -4]}[hue]
        peel = _gaussian_field(rng, 1.4) * 2.5 + fine * 1.3
        lum = base + gradient + vignette + coarse * 4.5 + medium * 2 + peel
        img = np.stack([lum + tint[0], lum + tint[1], lum + tint[2]], axis=-1)
        # 少量浅色颗粒与轻微污点，模拟烤漆表面。
        spots = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
        for _ in range(int(rng.integers(70, 180))):
            x, y = int(rng.integers(0, IMAGE_SIZE)), int(rng.integers(0, IMAGE_SIZE))
            cv2.circle(spots, (x, y), int(rng.integers(1, 3)), float(rng.uniform(0.08, 0.3)), -1, cv2.LINE_AA)
        img += spots[..., None] * rng.choice([-1, 1]) * 20
    elif kind == "concrete":
        base = rng.uniform(126, 163)
        tint = np.array([rng.uniform(-2, 5), rng.uniform(-2, 2), rng.uniform(-9, -2)])
        lum = base + gradient * 0.8 + vignette + coarse * 12 + medium * 5 + fine * 3.1
        img = np.stack([lum + tint[0], lum + tint[1], lum + tint[2]], axis=-1)
        pores = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
        for _ in range(int(rng.integers(55, 120))):
            x, y = int(rng.integers(0, IMAGE_SIZE)), int(rng.integers(0, IMAGE_SIZE))
            cv2.circle(pores, (x, y), int(rng.integers(1, 4)), 255, -1, cv2.LINE_AA)
        img -= cv2.GaussianBlur(pores.astype(np.float32), (0, 0), 0.45)[..., None] * rng.uniform(0.14, 0.34)
    elif kind == "ceramic":
        base = rng.uniform(190, 227)
        tint = rng.choice([np.array([4, 2, -5]), np.array([-1, 3, 6]), np.array([2, 2, 2])])
        lum = base + gradient * 0.55 + vignette + coarse * 2.8 + medium * 1.1 + fine * 1.1
        img = np.stack([lum + tint[0], lum + tint[1], lum + tint[2]], axis=-1)
        speck = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
        for _ in range(int(rng.integers(30, 90))):
            x, y = int(rng.integers(0, IMAGE_SIZE)), int(rng.integers(0, IMAGE_SIZE))
            cv2.circle(speck, (x, y), int(rng.integers(1, 3)), float(rng.uniform(0.08, 0.23)), -1, cv2.LINE_AA)
        img -= speck[..., None] * 28
    else:  # dark_screen / black polymer
        base = rng.uniform(22, 48)
        tint = np.array([rng.uniform(-2, 2), rng.uniform(0, 4), rng.uniform(4, 12)])
        lum = base + gradient * 0.55 + coarse * 2.4 + medium * 1.3 + fine * 0.8
        # 柔和反光，不添加标签。
        reflection = rng.uniform(8, 23) * np.exp(-((nx * 0.85 + ny * 0.3 + rng.uniform(-0.6, 0.6)) ** 2) / rng.uniform(0.03, 0.11))
        lum += reflection
        img = np.stack([lum + tint[0], lum + tint[1], lum + tint[2]], axis=-1)
    return img.astype(np.float32), str(kind), kind == "dark_screen"


def _crack_mask(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """在 2× 画布上画主裂纹与分支，再抗锯齿缩回 640，返回软掩膜和最宽笔画。"""
    scale = 2
    canvas = np.zeros((IMAGE_SIZE * scale, IMAGE_SIZE * scale), dtype=np.uint8)
    margin = 56
    center = np.array([rng.uniform(200, 440), rng.uniform(200, 440)], dtype=np.float32)
    base_angle = rng.uniform(0, math.tau)
    total_length = rng.uniform(170, 430)
    segments = int(rng.integers(4, 10))
    direction = base_angle
    points = [center.copy()]
    for index in range(1, segments):
        direction += rng.normal(0, 0.31)
        step = total_length / (segments - 1) * rng.uniform(0.65, 1.35)
        candidate = points[-1] + np.array([math.cos(direction), math.sin(direction)]) * step
        # 出界时转向内侧，而不是裁掉轨迹。
        if not (margin <= candidate[0] <= IMAGE_SIZE - margin and margin <= candidate[1] <= IMAGE_SIZE - margin):
            direction = base_angle + math.pi + rng.normal(0, 0.45)
            candidate = points[-1] + np.array([math.cos(direction), math.sin(direction)]) * step * 0.8
        candidate[0] = np.clip(candidate[0], margin, IMAGE_SIZE - margin)
        candidate[1] = np.clip(candidate[1], margin, IMAGE_SIZE - margin)
        if np.linalg.norm(candidate - points[-1]) > 6:
            points.append(candidate)
    # 面向课程演示的清晰裂纹；比真实亚像素发丝裂纹更粗，训练更易收敛。
    base_width = rng.uniform(3.2, 6.2)
    max_width = base_width

    def draw_polyline(points_: list[np.ndarray], width: float, strength: int = 255) -> None:
        for idx, (start, end) in enumerate(zip(points_, points_[1:])):
            phase = idx / max(1, len(points_) - 1)
            taper = 0.58 + 0.42 * math.sin(math.pi * phase)
            local_width = max(1.0, width * taper * rng.uniform(0.82, 1.12))
            p1 = tuple(int(round(float(v) * scale)) for v in start)
            p2 = tuple(int(round(float(v) * scale)) for v in end)
            thickness = max(1, int(round(local_width * scale)))
            cv2.line(canvas, p1, p2, strength, thickness, cv2.LINE_AA)
            # 轻微抖动的小偏移，避免看起来像尺规画的直线。
            if rng.random() < 0.42:
                jitter = rng.normal(0, 0.8, 2)
                q1 = (p1[0] + int(jitter[0]), p1[1] + int(jitter[1]))
                q2 = (p2[0] + int(jitter[0]), p2[1] + int(jitter[1]))
                cv2.line(canvas, q1, q2, int(strength * 0.55), max(1, thickness - 1), cv2.LINE_AA)

    draw_polyline(points, base_width)
    # 2–4 条不规则分支，主裂纹看起来更像真实脆性开裂。
    for _ in range(int(rng.integers(1, 5))):
        if len(points) < 3:
            break
        anchor_index = int(rng.integers(1, len(points) - 1))
        anchor = points[anchor_index]
        branch_angle = base_angle + rng.choice([-1, 1]) * rng.uniform(0.38, 1.12)
        branch_points = [anchor]
        for _segment in range(int(rng.integers(1, 4))):
            branch_angle += rng.normal(0, 0.22)
            step = rng.uniform(14, 44)
            nxt = branch_points[-1] + np.array([math.cos(branch_angle), math.sin(branch_angle)]) * step
            nxt[0] = np.clip(nxt[0], 25, IMAGE_SIZE - 25)
            nxt[1] = np.clip(nxt[1], 25, IMAGE_SIZE - 25)
            if np.linalg.norm(nxt - branch_points[-1]) > 5:
                branch_points.append(nxt)
        if len(branch_points) >= 2:
            draw_polyline(branch_points, base_width * rng.uniform(0.45, 0.76), 230)
    mask = cv2.resize(canvas, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mask = np.clip(cv2.GaussianBlur(mask, (0, 0), 0.42) * 1.08, 0.0, 1.0)
    return mask, max_width


def render_sample(rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[float, float, float, float]], dict]:
    background, material, dark = _make_background(rng)
    # 约 12% 为无缺陷负样本，用来观察误报；返回空标签。
    has_crack = rng.random() > 0.12
    meta = {"material": material, "has_crack": has_crack}
    if not has_crack:
        return np.clip(background, 0, 255).astype(np.uint8), [], meta
    mask, max_width = _crack_mask(rng)
    # 深色表面使用灰白裂纹，亮表面使用深色裂纹；边缘加很轻的亮边模拟断面。
    if dark:
        crack_color = (int(rng.integers(220, 250)), int(rng.integers(225, 250)), int(rng.integers(228, 253)))
    else:
        shade = int(rng.integers(4, 26))
        crack_color = (shade + int(rng.integers(0, 8)), shade + int(rng.integers(0, 7)), shade + int(rng.integers(0, 8)))
        if rng.random() < 0.5:
            rim = cv2.warpAffine(mask, np.float32([[1, 0, 1.2], [0, 1, 1.1]]), (IMAGE_SIZE, IMAGE_SIZE))
            background = background * (1 - 0.23 * rim[..., None]) + 246 * 0.23 * rim[..., None]
    # 裂纹内部有轻微明暗变化，而不是一块纯色。
    variation = np.clip(0.78 + 0.22 * _gaussian_field(rng, 2.0), 0.55, 1.0)
    alpha = np.clip(mask * (0.94 + rng.uniform(0, 0.06)) * variation, 0.0, 1.0)
    composited = _overlay_color(background, alpha, crack_color)
    # 裂纹边缘少量微碎屑增强真实感。
    debris = (rng.random((IMAGE_SIZE, IMAGE_SIZE)) < 0.0011).astype(np.float32)
    debris = cv2.GaussianBlur(debris, (0, 0), 0.55) * 2.2
    near = cv2.dilate((mask > 0.1).astype(np.uint8), np.ones((9, 9), np.uint8))
    composited = composited * (1 - 0.18 * debris[..., None] * near[..., None])
    composited = np.clip(composited, 0, 255).astype(np.uint8)
    ys, xs = np.where(mask > 0.05)
    pad = 3
    x1 = int(max(0, xs.min() - pad))
    y1 = int(max(0, ys.min() - pad))
    x2 = int(min(IMAGE_SIZE - 1, xs.max() + pad))
    y2 = int(min(IMAGE_SIZE - 1, ys.max() + pad))
    # YOLO 格式：class xc yc w h（均为归一化值）。
    bbox = ((x1 + x2) / 2 / IMAGE_SIZE, (y1 + y2) / 2 / IMAGE_SIZE, (x2 - x1 + 1) / IMAGE_SIZE, (y2 - y1 + 1) / IMAGE_SIZE)
    meta.update({"bbox_xyxy": [x1, y1, x2, y2], "max_stroke_px": round(max_width, 2)})
    return composited, [bbox], meta


def generate_dataset(
    out_dir: Path,
    counts: dict[str, int] | None = None,
    *,
    overwrite: bool = False,
    image_size: int = IMAGE_SIZE,
) -> dict:
    if image_size != IMAGE_SIZE:
        raise ValueError(f"当前生成器固定输出 {IMAGE_SIZE}×{IMAGE_SIZE}")
    counts = counts or DEFAULT_COUNTS
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and overwrite:
        # 只允许清理本项目数据目录下的 crack_yolo，防止误删其它文件。
        if out_dir.name != "crack_yolo" or out_dir.parent.name != "data":
            raise ValueError("出于安全考虑，只覆盖 data/crack_yolo 目录")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_meta = {"image_size": image_size, "class_names": CLASS_NAMES, "splits": {}, "total": 0, "total_cracks": 0}
    for split, count in counts.items():
        seed = SPLIT_SEEDS.get(split, 202699) + sum(ord(c) for c in split)
        rng = np.random.default_rng(seed)
        image_dir = out_dir / "images" / split
        label_dir = out_dir / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        samples = []
        for index in range(count):
            image, boxes, meta = render_sample(rng)
            name = f"{split}_{index + 1:04d}"
            cv2.imwrite(str(image_dir / f"{name}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            lines = ["0 " + " ".join(f"{value:.6f}" for value in box) for box in boxes]
            (label_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            samples.append({"name": name, "boxes": len(boxes), **meta})
        all_meta["splits"][split] = {
            "count": count,
            "with_crack": sum(1 for s in samples if s["has_crack"]),
            "negative_images": sum(1 for s in samples if not s["has_crack"]),
            "cracks": sum(s["boxes"] for s in samples),
            "seed": seed,
            "materials": {m: sum(1 for s in samples if s["material"] == m) for m in sorted({s["material"] for s in samples})},
            "samples": samples,
        }
        all_meta["total"] += count
        all_meta["total_cracks"] += sum(s["boxes"] for s in samples)
    yaml_text = "\n".join([
        "# 自动生成；train.py 会把 path 解析成当前机器的绝对路径。",
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: crack",
        "",
    ])
    (out_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (out_dir / "dataset_meta.json").write_text(json.dumps(all_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="生成合成裂纹数据集（YOLO 格式）")
    parser.add_argument("--out", default=str(Path(__file__).parent / "data" / "crack_yolo"))
    parser.add_argument("--train", type=int, default=DEFAULT_COUNTS["train"])
    parser.add_argument("--val", type=int, default=DEFAULT_COUNTS["val"])
    parser.add_argument("--test", type=int, default=DEFAULT_COUNTS["test"])
    parser.add_argument("--overwrite", action="store_true", help="重新生成并覆盖 data/crack_yolo")
    args = parser.parse_args()
    meta = generate_dataset(Path(args.out), {"train": args.train, "val": args.val, "test": args.test}, overwrite=args.overwrite)
    print(f"已生成 {meta['total']} 张 640×640 合成图像，其中 {meta['total_cracks']} 个裂纹框。")
    for split, data in meta["splits"].items():
        print(f"  {split}: {data['count']} 张，正样本 {data['with_crack']}，无缺陷负样本 {data['negative_images']}，材质 {data['materials']}")
    print("输出：", Path(args.out).resolve())


if __name__ == "__main__":
    main()
