"""
Grad-CAM 对YOLOv8消融模型的可视化脚本（仅热图，无检测框）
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


class GradCAMAnalyzer:
    def __init__(self, weight_path: Path, device: torch.device):
        self.weight_path = weight_path
        self.device = device
        self.yolo = YOLO(str(weight_path))
        self.detector = self.yolo.model.to(device)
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
    parser = argparse.ArgumentParser(description="对消融实验模型执行 Grad-CAM 可视化（仅热图，无检测框）")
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

            save_path = model_out_dir / f"{image_path.stem}_cam.jpg"
            cv2.imwrite(str(save_path), overlay)
            print(f"    已保存热力图到 {save_path.name}")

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
