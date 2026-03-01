"""
YOLOv8 消融实验脚本（C2f-CG + CBAM，无损失函数权重改动）
测试数据集：corn pest
评估指标：F1, mAP50, mAP50-95, 推理速度, precision, recall, 各种loss
训练轮数：200轮
输出：每轮评估指标的表格记录
"""

import os
import sys
import time
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
from ultralytics import YOLO
import warnings

warnings.filterwarnings('ignore')
os.environ['USE_WIOU_V3'] = '0'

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
            C1,
            C2,
            C3,
            C3TR,
            SPP,
            SPPF,
            Bottleneck,
            BottleneckCSP,
            C2f,
            C3Ghost,
            C3x,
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
            CGBlock,
            CBAM,
        )

        # 添加torch相关类
        import torch.nn as nn
        import torch.optim as optim
        import torch.optim.lr_scheduler as lrs

        # 收集所有需要的类
        safe_classes = [
            DetectionModel,
            IterableSimpleNamespace,
            nn.Sequential,
            nn.ModuleList,
            nn.ModuleDict,
            nn.Conv2d,
            nn.Conv1d,
            nn.ConvTranspose2d,
            nn.ConvTranspose1d,
            nn.BatchNorm2d,
            nn.BatchNorm1d,
            nn.BatchNorm3d,
            nn.ReLU,
            nn.SiLU,
            nn.PReLU,
            nn.GELU,
            nn.LeakyReLU,
            nn.AdaptiveAvgPool2d,
            nn.AdaptiveAvgPool1d,
            nn.AdaptiveMaxPool2d,
            nn.Linear,
            nn.Sigmoid,
            nn.Tanh,
            nn.Softmax,
            nn.MaxPool2d,
            nn.MaxPool1d,
            nn.AvgPool2d,
            nn.AvgPool1d,
            nn.Upsample,
            nn.UpsamplingNearest2d,
            nn.UpsamplingBilinear2d,
            nn.Dropout,
            nn.Dropout2d,
            nn.Dropout3d,
            nn.LayerNorm,
            nn.GroupNorm,
            nn.InstanceNorm2d,
            nn.Embedding,
            nn.LSTM,
            nn.GRU,
            nn.RNN,
            optim.SGD,
            optim.Adam,
            optim.AdamW,
            optim.RMSprop,
            lrs.StepLR,
            lrs.CosineAnnealingLR,
            lrs.LinearLR,
            lrs.ExponentialLR,
            # 添加所有ultralytics.nn.modules中的类
            C1,
            C2,
            C3,
            C3TR,
            SPP,
            SPPF,
            Bottleneck,
            BottleneckCSP,
            C2f,
            C3Ghost,
            C3x,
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
            CGBlock,
            CBAM,
        ]

        # 添加常用的torch.nn.modules子模块中的类
        try:
            from torch.nn.modules import (
                conv,
                pooling,
                activation,
                batchnorm,
                container,
                linear,
                dropout,
                upsampling,
                normalization,
            )

            safe_classes.extend(
                [
                    conv.Conv1d,
                    conv.Conv2d,
                    conv.Conv3d,
                    conv.ConvTranspose1d,
                    conv.ConvTranspose2d,
                    conv.ConvTranspose3d,
                    pooling.MaxPool1d,
                    pooling.MaxPool2d,
                    pooling.MaxPool3d,
                    pooling.AvgPool1d,
                    pooling.AvgPool2d,
                    pooling.AvgPool3d,
                    pooling.AdaptiveAvgPool1d,
                    pooling.AdaptiveAvgPool2d,
                    pooling.AdaptiveAvgPool3d,
                    pooling.AdaptiveMaxPool1d,
                    pooling.AdaptiveMaxPool2d,
                    pooling.AdaptiveMaxPool3d,
                    activation.ReLU,
                    activation.SiLU,
                    activation.PReLU,
                    activation.GELU,
                    activation.LeakyReLU,
                    activation.Tanh,
                    activation.Sigmoid,
                    batchnorm.BatchNorm1d,
                    batchnorm.BatchNorm2d,
                    batchnorm.BatchNorm3d,
                    container.Sequential,
                    container.ModuleList,
                    container.ModuleDict,
                    linear.Linear,
                    dropout.Dropout,
                    dropout.Dropout2d,
                    dropout.Dropout3d,
                    upsampling.Upsample,
                    upsampling.UpsamplingNearest2d,
                    upsampling.UpsamplingBilinear2d,
                    normalization.LayerNorm,
                    normalization.GroupNorm,
                    normalization.InstanceNorm1d,
                    normalization.InstanceNorm2d,
                    normalization.InstanceNorm3d,
                ]
            )
        except ImportError:
            pass

        # 尝试使用新的API或兼容性方法
        try:
            # 完全避免使用torch对象，使用importlib动态导入
            torch_serialization = None
            try:
                # 尝试导入torch.serialization模块
                import importlib

                torch_serialization = importlib.import_module('torch.serialization')
            except (ImportError, ModuleNotFoundError):
                # 如果直接导入失败，尝试通过eval动态获取
                try:
                    torch_serialization = eval('torch.serialization')
                except (NameError, AttributeError):
                    torch_serialization = None

            if torch_serialization is not None and hasattr(torch_serialization, 'add_safe_globals'):
                # 新版本PyTorch的API
                torch_serialization.add_safe_globals(safe_classes)
                print("✅ PyTorch安全反序列化设置完成")
                print(f"📊 已添加 {len(safe_classes)} 个安全类")
            else:
                # 如果API不存在，使用替代方法
                print("⚠️ add_safe_globals API不可用，使用替代方法")
                # 设置全局变量供torch.load使用
                import builtins

                if not hasattr(builtins, '_torch_safe_globals'):
                    builtins._torch_safe_globals = safe_classes
                print("✅ 使用替代方法设置安全类")
                print(f"📊 已添加 {len(safe_classes)} 个安全类")
        except (ImportError, AttributeError, Exception) as api_error:
            print(f"⚠️ 安全反序列化API设置失败: {api_error}")
            print("📝 将使用默认的torch.load行为")
            # 设置全局变量作为备用方案
            import builtins

            if not hasattr(builtins, '_torch_safe_globals'):
                builtins._torch_safe_globals = safe_classes
            print("✅ 已设置备用安全类")
    except Exception as e:
        print(f"⚠️ 安全反序列化设置失败: {e}")
        # 如果设置失败，尝试禁用weights_only
        try:
            import torch

            original_load = torch.load

            def safe_load(*args, **kwargs):
                kwargs['weights_only'] = False
                return original_load(*args, **kwargs)

            torch.load = safe_load
            print("✅ 已禁用weights_only模式")
        except Exception as e2:
            print(f"❌ 无法禁用weights_only: {e2}")


def fix_data_yaml(data_yaml_path):
    """自动修复data.yaml中的路径问题"""
    try:
        import yaml

        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # 获取数据集根目录
        dataset_root = data_yaml_path.parent

        # 修复路径
        if 'path' in data:
            data['path'] = str(dataset_root)

        # 修复train/val路径
        for split in ['train', 'val']:
            if split in data:
                old_path = data[split]
                # 处理相对路径
                if not os.path.isabs(old_path):
                    new_path = dataset_root / old_path
                    if new_path.exists():
                        data[split] = str(new_path)
                    else:
                        # 尝试其他可能的路径组合
                        alt_paths = [
                            dataset_root / f"{split}/images",
                            dataset_root / f"images/{split}",
                            dataset_root / split,
                        ]
                        for alt_path in alt_paths:
                            if alt_path.exists():
                                data[split] = str(alt_path)
                                break

        # 写回文件
        with open(data_yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

        print(f"✅ 已修复data.yaml路径: {data_yaml_path}")
        return True
    except Exception as e:
        print(f"⚠️ 修复data.yaml失败: {e}")
        return False


def calculate_f1_score(precision, recall):
    """计算F1分数"""
    if precision is None or recall is None:
        return None
    try:
        p = float(precision)
        r = float(recall)
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)
    except (ValueError, TypeError):
        return None


def calculate_fps(model, test_images, device='cpu'):
    """计算推理速度(FPS)"""
    try:
        times = []

        # 预热
        for _ in range(3):
            if test_images:
                _ = model(test_images[0])

        # 测试推理时间
        for img in test_images[:10]:  # 测试10张图片
            start_time = time.time()
            _ = model(img)
            end_time = time.time()
            times.append(end_time - start_time)

        if times:
            avg_time = np.mean(times)
            fps = 1.0 / avg_time if avg_time > 0 else 0
            return fps
        return 0
    except Exception as e:
        print(f"⚠️ FPS计算失败: {e}")
        return 0


def read_results_csv(results_dir):
    """读取results.csv文件"""
    csv_path = results_dir / 'results.csv'
    if not csv_path.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        print(f"⚠️ 读取results.csv失败: {e}")
        return pd.DataFrame()


def main():
    """主函数"""
    print("🚀 开始YOLOv8消融实验 (C2f-CG + CBAM，无损失权重改动)")
    print('=' * 60)

    # 设置安全反序列化
    setup_safe_globals()

    # 配置参数
    MODEL_YAML = PROJECT_ROOT / 'ultralytics/models/v8/yolov8n-all-improved.yaml'
    DATA_YAML = PROJECT_ROOT / 'dataset/corn pest/data.yaml'
    EPOCHS = 150

    # 设备检测
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        DEVICE = '0'
        print(f"🖥️ 检测到 {torch.cuda.device_count()} 个GPU，使用GPU: {DEVICE}")
    else:
        DEVICE = 'cpu'
        print('🖥️ 未检测到可用GPU，使用CPU')

    print(f'📁 模型配置: {MODEL_YAML}')
    print(f'📁 数据集配置: {DATA_YAML}')
    print(f'🖥️ 设备: {DEVICE}')
    print(f'🔄 训练轮数: {EPOCHS}')
    print()
    print('🛡️ 优化配置 (增强数据增强，提升评估指标):')
    print('  - 数据增强: 强化增强配置')
    print('    * HSV增强: s=0.7, v=0.4 (提升颜色鲁棒性)')
    print('    * 几何变换: degrees=10°, translate=0.2, scale=0.9, shear=10°')
    print('    * 透视变换: 启用 (perspective=0.0001)')
    print('    * Mixup增强: 0.1 (提升泛化能力)')
    print('  - 学习率: 0.003 → 0.01 (余弦衰减，配合增强数据增强)')
    print('  - Batch Size: 16')
    print('  - Dropout: 0.0 (移除)')
    print('  - Mosaic关闭: epoch 10 (提前关闭，后期训练更稳定)')
    print()

    # 检查文件存在性
    if not MODEL_YAML.exists():
        print(f'❌ 模型配置文件不存在: {MODEL_YAML}')
        return

    if not DATA_YAML.exists():
        print(f'❌ 数据集配置文件不存在: {DATA_YAML}')
        return

    # 修复data.yaml路径
    fix_data_yaml(DATA_YAML)

    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = PROJECT_ROOT / 'results' / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'📂 输出目录: {out_dir}')
    print()

    # 加载模型
    print('🔄 加载模型...')
    try:
        model = YOLO(MODEL_YAML.as_posix())
        print('✅ 模型加载成功')
    except Exception as e:
        print(f'❌ 模型加载失败: {e}')
        return

    # 开始训练
    print('🚀 开始训练...')
    start_time = time.time()

    try:
        train_results = model.train(
            data=DATA_YAML.as_posix(),
            epochs=EPOCHS,
            imgsz=640,
            batch=16,
            device=DEVICE,
            workers=4,
            project=str(out_dir),
            name='train',
            exist_ok=True,
            plots=True,
            val=True,
            save=True,
            save_period=10,
            cache=False,
            patience=0,
            cos_lr=True,
            close_mosaic=10,    # Mosaic提前关闭（从15降到10，后期更稳定训练）
            dropout=0.0,
            # 学习率配置（优化学习率策略）
            lr0=0.01,           # 初始学习率提升（从0.003提升到0.01，配合数据增强）
            lrf=0.1,            # 最终学习率比例保持
            momentum=0.937,     # 动量保持
            weight_decay=0.0005, # 权重衰减保持
            warmup_epochs=10.0,  # 预热轮数保持
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            # 数据增强（增强版配置，提升模型泛化能力）
            hsv_h=0.015,        # 色调增强（保持较小值，避免过度失真）
            hsv_s=0.7,          # 饱和度增强（从0.3提升到0.7）
            hsv_v=0.4,          # 明度增强（从0.2提升到0.4）
            degrees=10.0,       # 旋转角度增强（从5.0提升到10.0）
            translate=0.2,      # 平移增强（从0.1提升到0.2）
            scale=0.9,          # 缩放增强（从0.5提升到0.9，增加尺度变化范围）
            shear=10.0,         # 剪切增强（从0.3度提升到10.0度）
            perspective=0.0001, # 启用透视变换（从0.0提升到0.0001，轻微透视）
            flipud=0.0,         # 垂直翻转保持关闭（对于目标检测可能不适用）
            fliplr=0.5,         # 水平翻转保持
            mosaic=1.0,         # Mosaic增强保持启用
            mixup=0.1,          # 启用Mixup增强（从0.0提升到0.1，轻微混合）
            copy_paste=0.0,     # Copy-paste保持关闭（可能引入噪声）
            # 其他
            optimizer='SGD',
            verbose=True,
            seed=42,
            deterministic=True,
            single_cls=False,
            rect=False,
            resume=False,
            overlap_mask=True,
            mask_ratio=4,
            save_json=True,
            save_hybrid=False,
            conf=None,
            iou=0.7,
            max_det=300,
            half=False,
            dnn=False,
        )

        print('✅ 训练完成')
    except Exception as e:
        print(f'❌ 训练失败: {e}')
        return

    # 读取训练结果
    train_dir = out_dir / 'train'
    df = read_results_csv(train_dir)

    if df.empty:
        print('⚠️ 未找到训练结果文件')
        return

    print(f'📊 读取到 {len(df)} 轮训练数据')

    # 标准化列名
    col_map = {}
    for c in df.columns:
        std = ' '.join(str(c).strip().split())
        col_map[c] = std
    df.rename(columns=col_map, inplace=True)

    # 调试：显示所有列名
    print(f'📋 原始列名: {list(df.columns)}')

    # 强制创建F1和FPS列，确保它们一定存在
    df['metrics/F1'] = np.nan
    df['metrics/FPS'] = 0.0
    print('✅ 已创建F1和FPS列')

    # 计算F1分数
    cand_p = ['metrics/precision(B)', 'metrics/precision', 'precision', 'metrics/precision (B)']
    cand_r = ['metrics/recall(B)', 'metrics/recall', 'recall', 'metrics/recall (B)']
    p_col = next((c for c in cand_p if c in df.columns), None)
    r_col = next((c for c in cand_r if c in df.columns), None)

    print(f'🔍 找到precision列: {p_col}')
    print(f'🔍 找到recall列: {r_col}')

    if p_col is not None and r_col is not None:
        try:
            with np.errstate(divide='ignore', invalid='ignore'):
                p = pd.to_numeric(df[p_col], errors='coerce').values
                r = pd.to_numeric(df[r_col], errors='coerce').values
                f1_series = (2 * p * r) / (p + r + 1e-12)
            df['metrics/F1'] = f1_series
            print('✅ F1分数计算完成')
            print(f'📊 F1分数范围: {f1_series.min():.4f} - {f1_series.max():.4f}')
        except Exception as e:
            print(f'⚠️ F1计算失败: {e}')
            df['metrics/F1'] = np.nan
    else:
        print('⚠️ 未找到precision/recall列，F1分数保持NaN')

    # 计算推理速度
    print('🔄 计算推理速度...')
    try:
        # 加载最佳模型进行推理速度测试
        best_model_path = train_dir / 'weights' / 'best.pt'
        print(f'🔍 查找最佳模型: {best_model_path}')

        if best_model_path.exists():
            print('✅ 找到最佳模型，开始FPS测试')
            test_model = YOLO(best_model_path.as_posix())

            # 准备测试图片
            test_images = []
            test_dir = PROJECT_ROOT / 'dataset/corn pest/val/images'
            print(f'🔍 查找测试图片目录: {test_dir}')

            if test_dir.exists():
                img_files = list(test_dir.glob('*.jpg'))[:10]
                print(f'📸 找到 {len(img_files)} 张测试图片')
                for img_file in img_files:
                    test_images.append(str(img_file))

            if test_images:
                fps = calculate_fps(test_model, test_images, DEVICE)
                df['metrics/FPS'] = fps
                print(f'✅ 推理速度计算完成: {fps:.2f} FPS')
            else:
                df['metrics/FPS'] = 0
                print('⚠️ 未找到测试图片，FPS保持0')
        else:
            df['metrics/FPS'] = 0
            print('⚠️ 未找到最佳模型，FPS保持0')
    except Exception as e:
        df['metrics/FPS'] = 0
        print(f'⚠️ 推理速度计算失败: {e}')
        import traceback

        traceback.print_exc()

    # 确保epoch列存在
    if 'epoch' not in df.columns:
        df.insert(0, 'epoch', np.arange(len(df)))

    # 保存结果
    csv_out_path = train_dir / 'results.csv'

    # 调试：显示最终列名
    print(f'📋 最终列名: {list(df.columns)}')
    print(f'📊 数据形状: {df.shape}')

    # 检查F1和FPS列是否存在
    if 'metrics/F1' in df.columns:
        print(f"✅ F1列存在，值范围: {df['metrics/F1'].min():.4f} - {df['metrics/F1'].max():.4f}")
    else:
        print('❌ F1列不存在')

    if 'metrics/FPS' in df.columns:
        print(f"✅ FPS列存在，值: {df['metrics/FPS'].iloc[0]:.2f}")
    else:
        print('❌ FPS列不存在')

    df.to_csv(csv_out_path, index=False)
    df.to_csv(train_dir / 'results_f1_fps.csv', index=False)

    print(f'✅ 结果已保存到: {csv_out_path}')
    print(f"📄 备份保存到: {train_dir / 'results_f1_fps.csv'}")

    # 显示关键指标
    print('\n📊 关键评估指标:')
    print('=' * 60)

    key_columns = [
        'epoch',
        'metrics/F1',
        'metrics/mAP50(B)',
        'metrics/mAP50-95(B)',
        'metrics/FPS',
        'metrics/precision(B)',
        'metrics/recall(B)',
        'train/box_loss',
        'train/cls_loss',
        'train/dfl_loss',
        'val/box_loss',
        'val/cls_loss',
        'val/dfl_loss',
    ]

    available_columns = [col for col in key_columns if col in df.columns]

    if available_columns:
        print('前5轮结果:')
        print(df[available_columns].head().to_string(index=False, float_format='%.4f'))

        if len(df) > 10:
            print('\n后5轮结果:')
            print(df[available_columns].tail().to_string(index=False, float_format='%.4f'))

        print('\n最佳结果:')
        if 'metrics/mAP50(B)' in df.columns:
            best_idx = df['metrics/mAP50(B)'].idxmax()
            print(f"最佳mAP50: {df.loc[best_idx, 'metrics/mAP50(B)']:.4f} (第{df.loc[best_idx, 'epoch']}轮)")

        if 'metrics/F1' in df.columns:
            best_f1_idx = df['metrics/F1'].idxmax()
            print(f"最佳F1: {df.loc[best_f1_idx, 'metrics/F1']:.4f} (第{df.loc[best_f1_idx, 'epoch']}轮)")

        if 'metrics/FPS' in df.columns:
            fps_val = df['metrics/FPS'].iloc[-1] if not df['metrics/FPS'].isna().all() else 0
            print(f'推理速度: {fps_val:.2f} FPS')

    # 训练时间统计
    end_time = time.time()
    total_time = end_time - start_time
    print(f"\n⏱️ 总训练时间: {total_time/3600:.2f} 小时")
    print(f'📁 结果保存在: {out_dir}')

    print('\n🎉 消融实验完成!')


if __name__ == '__main__':
    main()


