"""
Grad-CAM 对YOLOv8消融模型的可视化脚本
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def setup_safe_globals():
    """
    兼容 PyTorch 2.1+ 的安全反序列化设置，避免加载权重时报错。
    """
    try:
        import importlib
        import sys
        from ultralytics.nn.tasks import DetectionModel  # noqa
        from ultralytics.nn.modules import (  # noqa
            C1,
            C2,
            C3,
            C3Ghost,
            C3TR,
            C3x,
            CBAM,
            CGBlock,
            Classify,
            Concat,
            Conv,
            ConvTranspose,
            Detect,
            DWConv,
            DWConvTranspose2d,
            Ensemble,
            Focus,
            GhostBottleneck,
            GhostConv,
            Segment,
            SPP,
            SPPF,
        )
        import ultralytics.nn.modules as modules_pkg
        import torch
        import torch.nn as nn
        import torch.serialization
        from torch.nn.modules import container as nn_container, activation, batchnorm, conv, dropout, linear, pooling

        safe_classes = [
            DetectionModel,
            C1,
            C2,
            C3,
            C3Ghost,
            C3TR,
            C3x,
            CBAM,
            CGBlock,
            Classify,
            Concat,
            Conv,
            ConvTranspose,
            Detect,
            DWConv,
            DWConvTranspose2d,
            Ensemble,
            Focus,
            GhostBottleneck,
            GhostConv,
            Segment,
            SPP,
            SPPF,
            nn.Sequential,
            nn.ModuleList,
            nn.ModuleDict,
            nn_container.Sequential,
            conv.Conv2d,
            conv.ConvTranspose2d,
            pooling.MaxPool2d,
            pooling.AvgPool2d,
            activation.ReLU,
            activation.SiLU,
            activation.LeakyReLU,
            batchnorm.BatchNorm2d,
            dropout.Dropout,
            linear.Linear,
        ]
        # 兼容旧模型引用的虚拟子模块，如 ultralytics.nn.modules.conv
        sys.modules.setdefault("ultralytics.nn.modules.conv", modules_pkg)
        sys.modules.setdefault("ultralytics.nn.modules.block", modules_pkg)
        sys.modules.setdefault("ultralytics.nn.modules.head", modules_pkg)

        if hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals(safe_classes)
        else:  # pragma: no cover
            import builtins

            builtins._torch_safe_globals = safe_classes

        # 强制 weights_only=False，兼容 PyTorch 2.6 默认行为
        original_load = torch.load

        def safe_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = safe_load
    except Exception as exc:  # pragma: no cover - 仅用于兼容性兜底
        print(f"[WARN] 无法设置安全反序列化：{exc}")


def letterbox_image(
    image: np.ndarray, new_shape: int = 640, color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    复制 Ultralytics 的 LetterBox 逻辑，记录 padding 方便还原。
    返回 letterbox 之后的图片以及 (left, right, top, bottom) padding。
    """
    shape = image.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))

    if new_unpad != shape[::-1]:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    letterboxed = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return letterboxed, (left, right, top, bottom)


def preprocess_image(
    image_path: Path, img_size: int, device: torch.device
) -> Tuple[torch.Tensor, np.ndarray, Tuple[int, int, int, int]]:
    """
    读取图片 -> LetterBox -> 转 tensor
    """
    original = cv2.imread(str(image_path))
    if original is None:
        raise FileNotFoundError(f"无法读取图片：{image_path}")

    letterboxed, pad = letterbox_image(original.copy(), new_shape=img_size)
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    rgb = np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
    # 创建 tensor 并确保可以求导
    # 使用 clone().detach() 确保创建一个新的普通 tensor，而不是推理 tensor
    tensor = torch.from_numpy(rgb).unsqueeze(0).to(device).float()
    # 通过 clone().detach() 创建一个全新的 tensor，避免推理模式标记
    tensor = tensor.clone().detach().requires_grad_(True)
    return tensor, original, pad


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-6)
    return cam


def overlay_heatmap(
    original_bgr: np.ndarray, cam: np.ndarray, pad: Tuple[int, int, int, int], alpha: float = 0.4
) -> np.ndarray:
    """
    将 CAM 图映射回原图尺寸并叠加。
    """
    img_h, img_w = cam.shape
    left, right, top, bottom = pad
    h_end = img_h - bottom if bottom > 0 else img_h
    w_end = img_w - right if right > 0 else img_w
    cropped = cam[top:h_end, left:w_end]
    resized = cv2.resize(cropped, (original_bgr.shape[1], original_bgr.shape[0]))
    heatmap = cv2.applyColorMap((resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_bgr, 1 - alpha, heatmap, alpha, 0)
    return overlay


def draw_boxes(
    image: np.ndarray,
    boxes,
    names: Dict[int, str],
    conf_threshold: float = 0.25,
    line_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    在图片上绘制检测框和标签。
    
    Args:
        image: BGR格式的图片
        boxes: YOLO Results对象的boxes属性
        names: 类别名称字典
        conf_threshold: 置信度阈值
        line_thickness: 线条粗细
        font_scale: 字体大小
    
    Returns:
        绘制了锚框的图片
    """
    if boxes is None or len(boxes) == 0:
        return image
    
    result_img = image.copy()
    
    # 为每个类别生成颜色
    def get_color(class_id: int) -> Tuple[int, int, int]:
        """为类别生成固定颜色"""
        np.random.seed(class_id)
        color = tuple(int(c) for c in np.random.randint(0, 255, 3))
        np.random.seed()  # 重置随机种子
        return color
    
    for box in boxes:
        # 获取框的坐标和置信度
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        
        if conf < conf_threshold:
            continue
        
        # 获取类别名称
        if isinstance(names, list):
            class_name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
        else:
            class_name = names.get(cls_id, f"class_{cls_id}")
        
        # 获取框的坐标 (xyxy格式)
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # 获取颜色
        color = get_color(cls_id)
        
        # 绘制矩形框
        cv2.rectangle(result_img, (x1, y1), (x2, y2), color, line_thickness)
        
        # 准备标签文本
        label = f"{class_name} {conf:.2f}"
        
        # 计算文本大小
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, line_thickness
        )
        
        # 绘制标签背景
        label_y = max(y1, text_height + 10)
        cv2.rectangle(
            result_img,
            (x1, label_y - text_height - 5),
            (x1 + text_width, label_y + baseline),
            color,
            -1,
        )
        
        # 绘制标签文本
        cv2.putText(
            result_img,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            line_thickness,
            cv2.LINE_AA,
        )
    
    return result_img


class GradCAMAnalyzer:
    def __init__(self, weight_path: Path, device: torch.device):
        self.weight_path = weight_path
        self.device = device
        self.yolo = YOLO(str(weight_path))
        self.detector = self.yolo.model.to(device)
        # 创建一个独立的 YOLO 实例用于检测，避免影响主模型状态
        self.yolo_detector = YOLO(str(weight_path))
        # 对于 Grad-CAM，我们需要模型可以计算梯度
        # 但保持 eval 模式以确保 BatchNorm 等层的行为正确
        self.detector.eval()
        # 确保所有参数都可以求导（虽然我们不会更新它们）
        for param in self.detector.parameters():
            param.requires_grad = True
        # 确保模型的所有模块都可以计算梯度
        for module in self.detector.modules():
            if hasattr(module, 'requires_grad'):
                module.requires_grad = True
        self.names = self.yolo.names if hasattr(self.yolo, "names") else self.detector.names
        self.nc = len(self.names) if isinstance(self.names, list) else len(self.names.keys())
    
    def get_detections(self, image_path: Path, conf: float = 0.25, iou: float = 0.45):
        """
        使用YOLO模型获取检测结果。
        
        Args:
            image_path: 图片路径
            conf: 置信度阈值
            iou: NMS IoU阈值
        
        Returns:
            YOLO Results对象，包含检测框信息
        """
        # 使用独立的 YOLO 实例进行预测，避免影响主模型状态
        # 这样可以确保 self.detector 的状态不会被改变
        results = self.yolo_detector.predict(
            source=str(image_path),
            conf=conf,
            iou=iou,
            device=self.device,
            verbose=False,
        )
        return results[0] if results else None

    def run(self, image_tensor: torch.Tensor) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        对单张图片计算 Grad-CAM。
        返回 CAM (np.ndarray) 和包含得分/类别的元信息。
        """
        # 清除所有之前的梯度
        self.detector.zero_grad(set_to_none=True)
        
        # 确保输入 tensor 是全新的，可以参与 autograd
        # 使用 clone().detach() 创建一个全新的 tensor，避免推理模式标记
        # 如果 tensor 已经在正确的设备上，就不需要移动
        if image_tensor.device != self.device:
            image_tensor = image_tensor.to(self.device)
        image_tensor = image_tensor.clone().detach().requires_grad_(True)
        
        # 确保模型在 eval 模式（用于正确的 BatchNorm 等行为）
        # 但允许梯度计算
        self.detector.eval()
        
        # 使用 torch.set_grad_enabled(True) 确保全局梯度启用
        # 这比 torch.enable_grad() 更彻底
        # set_grad_enabled(True) 会自动禁用 inference_mode
        # 同时使用 torch.enable_grad() 作为额外保障
        with torch.enable_grad(), torch.set_grad_enabled(True):
            # 前向传播 - 确保输入 tensor 需要梯度
            preds, feature_maps = self.detector(image_tensor)
            
            if isinstance(feature_maps, tuple):
                feature_maps = list(feature_maps)

            # 确保特征图可以保留梯度
            # 注意：如果特征图是推理张量，我们无法直接修复它们
            # 但通过确保输入和模型状态正确，特征图应该需要梯度
            processed_feature_maps = []
            for fmap in feature_maps:
                # 如果特征图不需要梯度，说明前向传播有问题
                # 在这种情况下，我们无法进行 Grad-CAM
                if not fmap.requires_grad:
                    # 尝试从输入重新计算（但这可能不工作）
                    # 或者跳过这个特征图
                    continue
                # 确保保留梯度以便后续计算
                fmap.retain_grad()
                processed_feature_maps.append(fmap)
            feature_maps = processed_feature_maps
            
            if not feature_maps:
                raise RuntimeError("所有特征图都不需要梯度，无法进行 Grad-CAM。请检查模型状态。")

            cls_scores = preds[:, 4:, :]
            num_points = cls_scores.shape[-1]
            flat_scores = cls_scores.reshape(cls_scores.shape[0], -1)
            max_scores, max_indices = flat_scores.max(dim=1)
            target_score = max_scores.sum()
            target_score.backward(retain_graph=False)

        cams = []
        for fmap in feature_maps:
            if fmap.grad is None:
                continue
            weights = fmap.grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * fmap).sum(dim=1, keepdim=True))
            cam = torch.nn.functional.interpolate(
                cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
            )
            cam = cam[0, 0].detach().cpu().numpy()
            cams.append(normalize_cam(cam))

        if not cams:
            raise RuntimeError("未能从特征图中获得梯度，无法生成 Grad-CAM。")

        aggregated = normalize_cam(np.mean(cams, axis=0))

        flat_index = int(max_indices[0].item())
        class_id = flat_index // num_points
        meta = {
            "score": float(max_scores[0].item()),
            "class_id": class_id,
            "class_name": self.names[class_id] if isinstance(self.names, list) else self.names.get(class_id, str(class_id)),
        }
        return aggregated, meta


def collect_models(model_root: Path) -> List[Tuple[str, Path]]:
    entries: List[Tuple[str, Path]] = []
    for subdir in sorted(model_root.iterdir()):
        if not subdir.is_dir():
            continue
        weight = subdir / "weights" / "best.pt"
        if weight.exists():

            entries.append((subdir.name, weight))
    return entries


def collect_images(image_dir: Path) -> List[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in image_dir.iterdir() if p.suffix.lower() in suffixes])


def save_summary(records: List[Dict], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="对消融实验模型执行 Grad-CAM 可视化")
    parser.add_argument("--model-root", type=str, default="mx", help="存放各模型权重的根目录")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="逗号分隔的权重路径列表。如果提供，则忽略 model-root 自动扫描",
    )
    parser.add_argument("--image-dir", type=str, default="dataset/5ge", help="需要分析的图片目录")
    parser.add_argument("--output-dir", type=str, default="grad_cam_outputs", help="Grad-CAM 结果输出目录")
    parser.add_argument("--imgsz", type=int, default=640, help="推理分辨率")
    parser.add_argument("--alpha", type=float, default=0.4, help="热力图叠加透明度")
    parser.add_argument("--device", type=str, default=None, help="PyTorch 设备（默认自动检测）")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU阈值")
    parser.add_argument("--no-draw-boxes", action="store_true", help="不在热力图上绘制检测框（默认会绘制）")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_safe_globals()

    model_root = Path(args.model_root)
    image_dir = Path(args.image_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    models: List[Tuple[str, Path]] = []
    if args.weights:
        for raw_path in args.weights.split(","):
            path = Path(raw_path.strip())
            if not path.exists():
                raise FileNotFoundError(f"未找到权重文件：{path}")
            # 推断模型名称：优先使用上上级目录名（通常是模型名），否则用文件名
            if path.parent.name == "weights":
                model_name = path.parent.parent.name
            else:
                model_name = path.stem
            models.append((model_name, path))
    else:
        models = collect_models(model_root)
    if not models:
        raise FileNotFoundError(f"在 {model_root} 下未找到任何模型权重 (*/weights/best.pt)")

    images = collect_images(image_dir)
    if not images:
        raise FileNotFoundError(f"在 {image_dir} 下未找到任何图片")

    summary_records: List[Dict] = []

    for model_name, weight_path in models:
        print(f"[INFO] 处理模型：{model_name} ({weight_path})")
        analyzer = GradCAMAnalyzer(weight_path, device)
        model_out_dir = output_root / model_name
        model_out_dir.mkdir(parents=True, exist_ok=True)

        for image_path in images:
            print(f"  - 图片 {image_path.name}")
            tensor, original_bgr, pad = preprocess_image(image_path, args.imgsz, device)
            cam, meta = analyzer.run(tensor)
            overlay = overlay_heatmap(original_bgr, cam, pad, alpha=args.alpha)
            
            # 在热力图上绘制检测框
            if not args.no_draw_boxes:
                detection_results = analyzer.get_detections(image_path, conf=args.conf, iou=args.iou)
                if detection_results and detection_results.boxes is not None and len(detection_results.boxes) > 0:
                    overlay = draw_boxes(overlay, detection_results.boxes, analyzer.names, conf_threshold=args.conf)
                    num_detections = len(detection_results.boxes)
                    print(f"    检测到 {num_detections} 个目标")

            save_path = model_out_dir / f"{image_path.stem}_cam.jpg"
            cv2.imwrite(str(save_path), overlay)

            summary_records.append(
                {
                    "model": model_name,
                    "weight": str(weight_path),
                    "image": str(image_path),
                    "cam": str(save_path),
                    "score": meta["score"],
                    "class_id": meta["class_id"],
                    "class_name": meta["class_name"],
                }
            )

    summary_path = output_root / "grad_cam_summary.json"
    save_summary(summary_records, summary_path)
    print(f"[DONE] 结果已保存到 {output_root}")


if __name__ == "__main__":
    main()

