#!/usr/bin/env python3
"""测试 Orion 项目导入和注册"""
import sys
import traceback

print("=" * 60)
print("Orion 导入测试")
print("=" * 60)

# 测试 1: 基础导入
print("\n[测试 1] 基础模块导入...")
try:
    from mmcv.models import backbones
    print("  ✓ backbones 导入成功")
except Exception as e:
    print(f"  ✗ backbones 导入失败: {e}")
    traceback.print_exc()

try:
    from mmcv.models.builder import LOSSES
    print("  ✓ LOSSES 导入成功")
except Exception as e:
    print(f"  ✗ LOSSES 导入失败: {e}")
    traceback.print_exc()

# 测试 2: 检查 PlanMapBoundLoss 注册
print("\n[测试 2] 检查 PlanMapBoundLoss 注册...")
try:
    from mmcv.models.builder import LOSSES
    losses = LOSSES._module_dict
    print(f"  总共注册了 {len(losses)} 个 loss")

    if 'PlanMapBoundLoss' in losses:
        print("  ✓ PlanMapBoundLoss 已注册")
        print(f"    类: {losses['PlanMapBoundLoss']}")
    else:
        print("  ✗ PlanMapBoundLoss 未注册")

    print(f"\n  已注册的 losses:")
    for name in sorted(losses.keys()):
        print(f"    - {name}")
except Exception as e:
    print(f"  ✗ 检查失败: {e}")
    traceback.print_exc()

# 测试 3: 循环导入测试
print("\n[测试 3] 循环导入测试...")
try:
    # 尝试导入可能导致循环的模块
    from mmcv.models.detectors.orion import OrionDetector
    print("  ✓ OrionDetector 导入成功")
except Exception as e:
    print(f"  ✗ OrionDetector 导入失败: {e}")
    traceback.print_exc()

try:
    from mmcv.utils.misc import load_model
    print("  ✓ load_model 导入成功")
except Exception as e:
    print(f"  ✗ load_model 导入失败: {e}")
    traceback.print_exc()

# 测试 4: resnet/vga 检查
print("\n[测试 4] 检查 resnet.py 和 vgg.py 是否存在...")
import os
resnet_path = "mmcv/models/backbones/resnet.py"
vgg_path = "mmcv/models/backbones/vgg.py"

if os.path.exists(resnet_path):
    print(f"  ✓ {resnet_path} 存在")
else:
    print(f"  ✗ {resnet_path} 不存在")

if os.path.exists(vgg_path):
    print(f"  ✓ {vgg_path} 存在")
else:
    print(f"  ✗ {vgg_path} 不存在")

# 测试 5: 检查文件是否被其他地方导入
print("\n[测试 5] 检查 resnet/vga 是否被导入...")
try:
    from mmcv.models.backbones import resnet
    print("  ✓ resnet 模块可导入")
except Exception as e:
    print(f"  ✗ resnet 模块导入失败: {e}")

try:
    from mmcv.models.backbones import vgg
    print("  ✓ vgg 模块可导入")
except Exception as e:
    print(f"  ✗ vgg 模块导入失败: {e}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
