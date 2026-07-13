from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import cv2
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_YAML = PROJECT_ROOT / "datasets" / "qr" / "data.yaml"
DEFAULT_TRAIN_PROJECT = PROJECT_ROOT / "datasets" / "qr" / "result"
DEFAULT_PREDICT_SOURCE = PROJECT_ROOT / "datasets" / "qr" / "test"
DEFAULT_PREDICT_OUTPUT = PROJECT_ROOT / "output"
DEFAULT_CLASSES = ["qrcode"]
MIN_RECOMMENDED_TRAIN_IMAGES = 50
DEFAULT_CONFIDENCE = 0.05  # 当前随仓库提供的演示模型置信度偏低；重训后建议调至 0.25。


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="训练 YOLO 检测二维码，并将检测到的二维码区域裁剪输出"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    init_parser = subparsers.add_parser(
        "init", help="初始化可直接训练的数据集目录与配置"
    )
    init_parser.add_argument(
        "--dataset-root",
        type=str,
        default="datasets/qr",
        help="数据集根目录，默认 datasets/qr",
    )
    init_parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖已有 data.yaml",
    )

    train_parser = subparsers.add_parser("train", help="训练二维码检测模型")
    train_parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA_YAML),
        help="数据集配置 YAML 路径，默认 datasets/qr/data.yaml",
    )
    train_parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="预训练权重路径，默认 yolov8n.pt",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=80,
        help="训练轮数",
    )
    train_parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="训练输入尺寸",
    )
    train_parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="batch size",
    )
    train_parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="设备号，GPU 用 0/1，CPU 用 cpu",
    )
    train_parser.add_argument(
        "--project",
        type=str,
        default=str(DEFAULT_TRAIN_PROJECT),
        help="训练结果输出目录，默认 datasets/qr/result",
    )
    train_parser.add_argument(
        "--name",
        type=str,
        default="exp",
        help="本次实验名称",
    )
    train_parser.add_argument("--patience", type=int, default=30, help="早停等待轮数")
    train_parser.add_argument("--workers", type=int, default=4, help="数据加载进程数")
    train_parser.add_argument("--seed", type=int, default=0, help="随机种子")

    check_parser = subparsers.add_parser("check", help="检查数据集、标注和数据量")
    check_parser.add_argument(
        "--data", type=str, default=str(DEFAULT_DATA_YAML), help="数据集 YAML 路径"
    )

    test_parser = subparsers.add_parser(
        "test", help="使用训练好的 best.pt 检测图片中的二维码并裁剪输出"
    )
    test_parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="权重路径；不指定时自动选择 result 下最新的 best.pt",
    )
    test_parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_PREDICT_SOURCE),
        help="输入图片或图片目录，默认 datasets/qr/test",
    )
    test_parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_PREDICT_OUTPUT),
        help="结果输出目录，默认 output",
    )
    test_parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="最小置信度阈值",
    )
    test_parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU 阈值",
    )
    test_parser.add_argument(
        "--all-boxes",
        action="store_false",
        dest="top1",
        help="输出所有达到置信度阈值的框；默认每张图片只输出最高置信度框",
    )
    test_parser.set_defaults(top1=True)

    predict_parser = subparsers.add_parser(
        "predict", help="检测图片中的二维码并裁剪输出（兼容旧命令）"
    )
    predict_parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="权重路径；不指定时自动选择 result 下最新的 best.pt",
    )
    predict_parser.add_argument(
        "--source",
        type=str,
        default=str(DEFAULT_PREDICT_SOURCE),
        help="输入图片或图片目录，默认 datasets/qr/test",
    )
    predict_parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_PREDICT_OUTPUT),
        help="结果输出目录，默认 output",
    )
    predict_parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="最小置信度阈值",
    )
    predict_parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU 阈值",
    )
    predict_parser.add_argument(
        "--all-boxes",
        action="store_false",
        dest="top1",
        help="输出所有达到置信度阈值的框；默认每张图片只输出最高置信度框",
    )
    predict_parser.set_defaults(top1=True)

    return parser.parse_args()


def write_default_data_yaml(data_yaml: Path, train_rel: str = "images/train", val_rel: str = "images/val") -> None:
    data_yaml.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# YOLO 数据配置\n"
        f"path: {data_yaml.parent.as_posix()}\n"
        f"train: {train_rel}\n"
        f"val: {val_rel}\n"
        f"names: {DEFAULT_CLASSES}\n"
    )
    data_yaml.write_text(content, encoding="utf-8")


def labelme_json_to_yolo_lines(
    json_path: Path, classes: Sequence[str] = DEFAULT_CLASSES
) -> List[str]:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_width = float(payload["imageWidth"])
    image_height = float(payload["imageHeight"])
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"LabelMe 图片尺寸无效: {json_path}")
    class_lookup = {name.casefold(): index for index, name in enumerate(classes)}
    yolo_lines: List[str] = []

    for shape in payload.get("shapes", []):
        label = str(shape.get("label", "")).strip().casefold()
        if label not in class_lookup:
            raise ValueError(
                f"未知标签 {shape.get('label')!r}: {json_path}；允许值: {list(classes)}"
            )
        shape_type = str(shape.get("shape_type", "polygon")).strip().casefold()
        points = shape.get("points", [])
        if shape_type == "rectangle":
            if len(points) < 2:
                raise ValueError(f"矩形标注点少于 2 个: {json_path}")
        elif shape_type == "polygon":
            if len(points) < 3:
                raise ValueError(f"多边形标注点少于 3 个: {json_path}")
        elif len(points) < 2:
            raise ValueError(f"标注点少于 2 个: {json_path}")

        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        left = max(0.0, min(xs))
        right = min(image_width, max(xs))
        top = max(0.0, min(ys))
        bottom = min(image_height, max(ys))

        box_width = right - left
        box_height = bottom - top
        if box_width <= 0 or box_height <= 0:
            continue

        center_x = (left + right) / 2.0 / image_width
        center_y = (top + bottom) / 2.0 / image_height
        norm_width = box_width / image_width
        norm_height = box_height / image_height
        yolo_lines.append(
            f"{class_lookup[label]} {center_x:.6f} {center_y:.6f} "
            f"{norm_width:.6f} {norm_height:.6f}"
        )

    return yolo_lines


def ensure_yolo_label_for_image(image_path: Path, labels_dir: Path) -> None:
    txt_path = labels_dir / f"{image_path.stem}.txt"
    json_path = labels_dir / f"{image_path.stem}.json"
    if txt_path.exists() and (
        not json_path.exists() or txt_path.stat().st_mtime >= json_path.stat().st_mtime
    ):
        return
    if not json_path.exists():
        raise FileNotFoundError(f"缺少标注文件: {txt_path} 或 {json_path}")

    lines = labelme_json_to_yolo_lines(json_path)
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def prepare_split_labels(images_dir: Path, labels_dir: Path, split_name: str) -> None:
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"缺少目录: {images_dir} 或 {labels_dir}")

    image_files = [
        p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_files:
        raise ValueError(f"{split_name} 集没有图片: {images_dir}")

    for image_path in image_files:
        ensure_yolo_label_for_image(image_path, labels_dir)
        normalize_single_class_yolo_label(
            labels_dir / f"{image_path.stem}.txt", len(DEFAULT_CLASSES)
        )

    print(f"{split_name} 集标注准备完成，共处理 {len(image_files)} 张图片。")


def init_project(args: argparse.Namespace) -> None:
    dataset_root = (PROJECT_ROOT / args.dataset_root).resolve()
    images_train = dataset_root / "images" / "train"
    images_val = dataset_root / "images" / "val"
    labels_train = dataset_root / "labels" / "train"
    labels_val = dataset_root / "labels" / "val"
    images_test = dataset_root / "test"
    data_yaml = dataset_root / "data.yaml"

    for p in [images_train, images_val, labels_train, labels_val, images_test, DEFAULT_PREDICT_OUTPUT]:
        p.mkdir(parents=True, exist_ok=True)

    if args.force or not data_yaml.exists():
        write_default_data_yaml(data_yaml)

    print("初始化完成，请将数据放入以下目录:")
    print(f"- 训练图片: {images_train}")
    print(f"- 训练标注: {labels_train}")
    print(f"- 验证图片: {images_val}")
    print(f"- 验证标注: {labels_val}")
    print(f"- 测试图片: {images_test}")
    print(f"- 数据配置: {data_yaml}")
    print("\n标注需为 YOLO txt 格式：class x_center y_center width height（归一化坐标）")


def find_dataset_root_from_data_yaml(data_yaml: Path) -> Path:
    if data_yaml.is_dir():
        return data_yaml
    return data_yaml.parent


def validate_yolo_label(label_file: Path, class_count: int) -> int:
    instance_count = 0
    for line_number, raw_line in enumerate(
        label_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_file}:{line_number} 应包含 5 个字段")
        try:
            class_id = int(fields[0])
            coords = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{label_file}:{line_number} 包含非数字字段") from exc
        if not 0 <= class_id < class_count:
            raise ValueError(f"{label_file}:{line_number} 类别编号越界: {class_id}")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in coords):
            raise ValueError(f"{label_file}:{line_number} 坐标必须是 [0, 1] 内的有限数")
        if coords[2] <= 0 or coords[3] <= 0:
            raise ValueError(f"{label_file}:{line_number} 框的宽高必须大于 0")
        instance_count += 1
    return instance_count


def normalize_single_class_yolo_label(label_file: Path, class_count: int) -> bool:
    if class_count != 1:
        return False

    normalized_lines: List[str] = []
    changed = False
    for line_number, raw_line in enumerate(
        label_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_file}:{line_number} 应包含 5 个字段")
        try:
            class_id = int(fields[0])
            coords = [float(value) for value in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{label_file}:{line_number} 包含非数字字段") from exc

        if class_id == 1:
            class_id = 0
            changed = True
        elif class_id != 0:
            raise ValueError(f"{label_file}:{line_number} 类别编号越界: {class_id}")

        normalized_lines.append(
            f"{class_id} {coords[0]:.6f} {coords[1]:.6f} {coords[2]:.6f} {coords[3]:.6f}"
        )

    if changed:
        label_file.write_text(
            "\n".join(normalized_lines) + ("\n" if normalized_lines else ""),
            encoding="utf-8",
        )
    return changed


def validate_split(
    images_dir: Path, labels_dir: Path, split_name: str
) -> tuple[int, int, int]:
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"缺少目录: {images_dir} 或 {labels_dir}")

    image_files = [
        p
        for p in images_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_files:
        raise ValueError(f"{split_name} 集没有图片: {images_dir}")

    missing_labels = []
    instance_count = 0
    negative_count = 0
    for img in image_files:
        label_file = labels_dir / f"{img.stem}.txt"
        if not label_file.exists():
            missing_labels.append(img.name)
            continue
        current_instances = validate_yolo_label(label_file, len(DEFAULT_CLASSES))
        instance_count += current_instances
        negative_count += int(current_instances == 0)

    if missing_labels:
        preview = ", ".join(missing_labels[:5])
        raise ValueError(
            f"{split_name} 集有图片缺少可用的 YOLO 标注（示例最多5个）: {preview}"
        )
    return len(image_files), instance_count, negative_count


def validate_dataset_layout(data_yaml_path: Path) -> dict[str, tuple[int, int, int]]:
    dataset_root = find_dataset_root_from_data_yaml(data_yaml_path)

    train_images = dataset_root / "images" / "train"
    train_labels = dataset_root / "labels" / "train"
    val_images = dataset_root / "images" / "val"
    val_labels = dataset_root / "labels" / "val"

    stats = {
        "train": validate_split(train_images, train_labels, "train"),
        "val": validate_split(val_images, val_labels, "val"),
    }

    for split, (images, instances, negatives) in stats.items():
        print(f"{split}: {images} 张图片，{instances} 个目标，{negatives} 张负样本")
    if stats["train"][0] < MIN_RECOMMENDED_TRAIN_IMAGES:
        print(
            f"警告: 训练集只有 {stats['train'][0]} 张图片，建议至少 "
            f"{MIN_RECOMMENDED_TRAIN_IMAGES} 张，并覆盖不同场景、距离和光照。"
        )
    if stats["train"][2] == 0:
        print("提示: 训练集中没有负样本，建议加入不含二维码的图片以减少误检。")
    print("数据集检查通过。")
    return stats


def prepare_dataset_for_training(data_yaml_path: Path) -> None:
    dataset_root = find_dataset_root_from_data_yaml(data_yaml_path)
    prepare_split_labels(dataset_root / "images" / "train", dataset_root / "labels" / "train", "train")
    prepare_split_labels(dataset_root / "images" / "val", dataset_root / "labels" / "val", "val")


def train_model(args: argparse.Namespace) -> None:
    data_yaml_path = Path(args.data)
    if not data_yaml_path.exists():
        raise FileNotFoundError(
            f"未找到数据配置: {data_yaml_path}\n"
            f"请先执行: python main.py init"
        )

    prepare_dataset_for_training(data_yaml_path)
    validate_dataset_layout(data_yaml_path)

    model = YOLO(args.weights)
    result = model.train(
        data=str(data_yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=args.patience,
        workers=args.workers,
        seed=args.seed,
    )

    save_dir = Path(result.save_dir)
    print(f"训练完成，结果目录: {save_dir}")
    print(f"最佳权重: {save_dir / 'weights' / 'best.pt'}")


def find_latest_best_weight(project_dir: Path) -> Path:
    candidates = sorted(
        (p for p in project_dir.rglob("best.pt") if p.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    raise FileNotFoundError(f"未在 {project_dir} 中找到训练好的 best.pt")


def list_images(source: Path) -> List[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS:
        return [source]

    if source.is_dir():
        return [
            p
            for p in source.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

    raise FileNotFoundError(f"输入源不存在或不是支持的图片类型: {source}")


def clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    return x1, y1, x2, y2


def select_detection_indices(
    scores: Sequence[float], threshold: float, top1: bool
) -> List[int]:
    """返回要保留的检测框索引；top1 模式不受展示阈值限制。"""
    if not scores:
        return []
    if top1:
        return [max(range(len(scores)), key=lambda index: scores[index])]
    return [index for index, score in enumerate(scores) if score >= threshold]


def save_qr_crops(
    image_path: Path,
    boxes_xyxy: Iterable[Iterable[float]],
    output_dir: Path,
    scores: Optional[Iterable[float]] = None,
) -> int:
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"跳过无法读取的图片: {image_path}")
        return 0

    h, w = image.shape[:2]
    output_dir.mkdir(parents=True, exist_ok=True)

    boxes = list(boxes_xyxy)
    confs = list(scores) if scores is not None else [None] * len(boxes)
    saved = 0

    for idx, (box, conf) in enumerate(zip(boxes, confs), start=1):
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, w, h)

        if x2 <= x1 or y2 <= y1:
            continue

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        conf_text = f"_{conf:.2f}" if conf is not None else ""
        save_path = output_dir / f"{image_path.stem}_qr_{idx}{conf_text}.png"
        cv2.imwrite(str(save_path), crop)
        saved += 1

    return saved


def predict_and_crop(args: argparse.Namespace) -> None:
    weights_path = (
        Path(args.weights) if args.weights else find_latest_best_weight(DEFAULT_TRAIN_PROJECT)
    )
    if not weights_path.exists():
        raise FileNotFoundError(
            f"未找到权重文件: {weights_path}\n"
            f"请先训练模型，或用 --weights 指定已有权重"
        )
    print(f"使用权重: {weights_path}")

    model = YOLO(str(weights_path))
    source = Path(args.source)
    output = Path(args.output)
    images = list_images(source)
    annotated_dir = output / "annotated"
    crops_dir = output / "crops"

    if not images:
        print("未找到可处理的图片")
        return

    annotated_count = 0
    total_saved = 0
    low_confidence_count = 0
    for image_path in images:
        inference_conf = 0.001 if args.top1 else args.conf
        results = model.predict(
            source=str(image_path),
            conf=inference_conf,
            iou=args.iou,
            verbose=False,
        )
        result = results[0]

        boxes = result.boxes
        if boxes is not None and len(boxes):
            scores = boxes.conf.cpu().tolist() if boxes.conf is not None else []
            keep = select_detection_indices(scores, args.conf, args.top1)
            result.boxes = boxes[keep] if keep else None
            if keep and scores[keep[0]] < args.conf:
                low_confidence_count += 1

        if source.is_dir():
            relative_dir = image_path.relative_to(source).parent
        else:
            relative_dir = Path()

        annotated_path = annotated_dir / relative_dir / image_path.name
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_path), result.plot())
        annotated_count += 1

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue

        image_crop_dir = crops_dir / relative_dir / image_path.stem
        current_saved = save_qr_crops(
            image_path=image_path,
            boxes_xyxy=boxes.xyxy.cpu().numpy(),
            output_dir=image_crop_dir,
            scores=boxes.conf.cpu().numpy() if boxes.conf is not None else None,
        )
        total_saved += current_saved

    print(f"处理完成，共识别图片 {annotated_count} 张，输出检测图 {annotated_count} 张，裁剪图 {total_saved} 张")
    if low_confidence_count:
        print(
            f"注意: {low_confidence_count} 张图片输出的是低于 {args.conf:.2f} 的最高置信度候选框，"
            "请人工确认；无二维码图片可能产生误检。"
        )


def main() -> None:
    args = parse_args()
    if args.mode == "init":
        init_project(args)
    elif args.mode == "train":
        train_model(args)
    elif args.mode == "check":
        data_yaml_path = Path(args.data)
        prepare_dataset_for_training(data_yaml_path)
        validate_dataset_layout(data_yaml_path)
    elif args.mode == "test":
        predict_and_crop(args)
    elif args.mode == "predict":
        predict_and_crop(args)
    else:
        raise ValueError(f"不支持的模式: {args.mode}")


if __name__ == "__main__":
    main()
