"""
使用 mx/yolov8n-cc 模型对 dataset/5ge 中的图片进行推理并绘制锚框
"""

import os
import sys
from pathlib import Path
import torch
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

def setup_safe_globals():
    """设置PyTorch 2.6+安全反序列化"""
    try:
        # 添加ultralytics相关类
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.yolo.utils import IterableSimpleNamespace
        from ultralytics.nn.modules import (
            C1, C2, C3, C3TR, SPP, SPPF, Bottleneck, BottleneckCSP, C2f, C3Ghost, C3x,
            Classify, Concat, Conv, ConvTranspose, Detect, DWConv, DWConvTranspose2d,
            Ensemble, Focus, GhostBottleneck, GhostConv, Segment, CGBlock, CBAM
        )
        
        # 添加torch相关类
        import torch.nn as nn
        import torch.optim as optim
        import torch.optim.lr_scheduler as lrs
        
        # 收集所有需要的类
        safe_classes = [
            DetectionModel, IterableSimpleNamespace,
            nn.Sequential, nn.ModuleList, nn.ModuleDict,
            nn.Conv2d, nn.Conv1d, nn.ConvTranspose2d, nn.ConvTranspose1d,
            nn.BatchNorm2d, nn.BatchNorm1d, nn.BatchNorm3d,
            nn.ReLU, nn.SiLU, nn.PReLU, nn.GELU, nn.LeakyReLU,
            nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool1d, nn.AdaptiveMaxPool2d,
            nn.Linear, nn.Sigmoid, nn.Tanh, nn.Softmax,
            nn.MaxPool2d, nn.MaxPool1d, nn.AvgPool2d, nn.AvgPool1d,
            nn.Upsample, nn.UpsamplingNearest2d, nn.UpsamplingBilinear2d,
            nn.Dropout, nn.Dropout2d, nn.Dropout3d,
            nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d,
            nn.Embedding, nn.LSTM, nn.GRU, nn.RNN,
            optim.SGD, optim.Adam, optim.AdamW, optim.RMSprop,
            lrs.StepLR, lrs.CosineAnnealingLR, lrs.LinearLR, lrs.ExponentialLR,
            # 添加所有ultralytics.nn.modules中的类
            C1, C2, C3, C3TR, SPP, SPPF, Bottleneck, BottleneckCSP, C2f, C3Ghost, C3x,
            Classify, Concat, Conv, ConvTranspose, Detect, DWConv, DWConvTranspose2d,
            Ensemble, Focus, GhostBottleneck, GhostConv, Segment, CGBlock, CBAM
        ]
        
        # 添加常用的torch.nn.modules子模块中的类
        try:
            from torch.nn.modules import conv, pooling, activation, batchnorm, container, linear, dropout, upsampling, normalization
            safe_classes.extend([
                conv.Conv1d, conv.Conv2d, conv.Conv3d, conv.ConvTranspose1d, conv.ConvTranspose2d, conv.ConvTranspose3d,
                pooling.MaxPool1d, pooling.MaxPool2d, pooling.MaxPool3d, pooling.AvgPool1d, pooling.AvgPool2d, pooling.AvgPool3d,
                pooling.AdaptiveAvgPool1d, pooling.AdaptiveAvgPool2d, pooling.AdaptiveAvgPool3d,
                pooling.AdaptiveMaxPool1d, pooling.AdaptiveMaxPool2d, pooling.AdaptiveMaxPool3d,
                activation.ReLU, activation.SiLU, activation.PReLU, activation.GELU, activation.LeakyReLU, activation.Tanh, activation.Sigmoid,
                batchnorm.BatchNorm1d, batchnorm.BatchNorm2d, batchnorm.BatchNorm3d,
                container.Sequential, container.ModuleList, container.ModuleDict,
                linear.Linear,
                dropout.Dropout, dropout.Dropout2d, dropout.Dropout3d,
                upsampling.Upsample, upsampling.UpsamplingNearest2d, upsampling.UpsamplingBilinear2d,
                normalization.LayerNorm, normalization.GroupNorm, normalization.InstanceNorm2d, normalization.InstanceNorm3d
            ])
        except ImportError:
            pass
        
        # 尝试使用新的API或兼容性方法
        try:
            import importlib
            torch_serialization = None
            try:
                torch_serialization = importlib.import_module('torch.serialization')
            except (ImportError, ModuleNotFoundError):
                try:
                    torch_serialization = eval('torch.serialization')
                except (NameError, AttributeError):
                    torch_serialization = None
            
            if torch_serialization is not None and hasattr(torch_serialization, 'add_safe_globals'):
                torch_serialization.add_safe_globals(safe_classes)
                print("✅ PyTorch安全反序列化设置完成")
            else:
                import builtins
                if not hasattr(builtins, '_torch_safe_globals'):
                    builtins._torch_safe_globals = safe_classes
                print("✅ 使用替代方法设置安全类")
        except (ImportError, AttributeError, Exception) as api_error:
            print(f"⚠️ 安全反序列化API设置失败: {api_error}")
            import builtins
            if not hasattr(builtins, '_torch_safe_globals'):
                builtins._torch_safe_globals = safe_classes
            print("✅ 已设置备用安全类")
    except Exception as e:
        print(f"⚠️ 安全反序列化设置失败: {e}")
    
    # 修复旧权重中的模块引用问题
    try:
        import importlib
        import sys
        
        # 创建伪模块映射，兼容旧权重中的模块引用
        modules_pkg = sys.modules.get('ultralytics.nn.modules', None)
        if modules_pkg is None:
            import ultralytics.nn.modules as modules_pkg
        
        # 映射旧模块名到当前模块
        old_module_names = ['conv', 'block', 'head']
        for old_name in old_module_names:
            fake_module_name = f'ultralytics.nn.modules.{old_name}'
            if fake_module_name not in sys.modules:
                sys.modules[fake_module_name] = modules_pkg
    except Exception as e:
        print(f"⚠️ 模块映射设置失败: {e}")
    
    # 禁用weights_only模式
    try:
        original_load = torch.load
        def safe_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_load(*args, **kwargs)
        torch.load = safe_load
    except Exception as e2:
        print(f"⚠️ 无法禁用weights_only: {e2}")

def main():
    """主函数"""
    print("=" * 60)
    print("使用 yolov8n-cc 模型对 dataset/5ge 图片进行推理")
    print("=" * 60)
    
    # 设置安全反序列化
    setup_safe_globals()
    
    # 配置路径
    MODEL_PATH = PROJECT_ROOT / "mx" / "yolov8n-cc" / "weights" / "best.pt"
    IMAGE_DIR = PROJECT_ROOT / "dataset" / "5ge"
    OUTPUT_DIR = PROJECT_ROOT / "predictions_5ge"
    
    # 检查路径
    if not MODEL_PATH.exists():
        print(f"❌ 模型文件不存在: {MODEL_PATH}")
        return
    
    if not IMAGE_DIR.exists():
        print(f"❌ 图片目录不存在: {IMAGE_DIR}")
        return
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 设备检测
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device = '0'
        print(f"🖥️ 检测到 {torch.cuda.device_count()} 个GPU，使用GPU: {device}")
    else:
        device = 'cpu'
        print("🖥️ 未检测到可用GPU，使用CPU")
    
    print(f"📁 模型路径: {MODEL_PATH}")
    print(f"📁 图片目录: {IMAGE_DIR}")
    print(f"📁 输出目录: {OUTPUT_DIR}")
    print()
    
    # 加载模型
    print("🔄 加载模型...")
    try:
        from ultralytics import YOLO
        model = YOLO(str(MODEL_PATH))
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 获取所有图片
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(IMAGE_DIR.glob(f'*{ext}')))
        image_files.extend(list(IMAGE_DIR.glob(f'*{ext.upper()}')))
    
    if not image_files:
        print(f"⚠️ 在 {IMAGE_DIR} 中未找到图片文件")
        return
    
    print(f"📸 找到 {len(image_files)} 张图片")
    print()
    
    # 对每张图片进行推理
    print("🚀 开始推理...")
    print("-" * 60)
    
    for i, img_path in enumerate(sorted(image_files), 1):
        print(f"[{i}/{len(image_files)}] 处理: {img_path.name}")
        
        try:
            # 使用YOLO的predict方法，会自动绘制锚框并保存
            results = model.predict(
                source=str(img_path),
                save=True,
                project=str(OUTPUT_DIR.parent),  # 项目目录
                name=OUTPUT_DIR.name,  # 子目录名
                conf=0.25,  # 置信度阈值
                iou=0.45,   # NMS IoU阈值
                device=device,
                hide_labels=False,  # 显示标签
                hide_conf=False,    # 显示置信度
            )
            
            # 打印检测结果
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    num_detections = len(result.boxes)
                    print(f"  ✅ 检测到 {num_detections} 个目标")
                    
                    # 显示每个检测结果
                    for j, box in enumerate(result.boxes, 1):
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        class_name = result.names[cls_id] if cls_id < len(result.names) else f"class_{cls_id}"
                        print(f"    [{j}] {class_name}: {conf:.2f}")
                else:
                    print("  ⚠️ 未检测到目标")
            else:
                print("  ⚠️ 未检测到目标")
                
        except Exception as e:
            print(f"  ❌ 处理失败: {e}")
            import traceback
            traceback.print_exc()
        
        print()
    
    print("=" * 60)
    print("✅ 推理完成！")
    print(f"📁 结果保存在: {OUTPUT_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()

