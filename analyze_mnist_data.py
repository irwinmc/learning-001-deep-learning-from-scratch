# coding: utf-8
"""
分析MNIST数据集中x变量的类型、大小和内容
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dataset.mnist import load_mnist

print("=" * 60)
print("MNIST数据集 x 变量详细分析")
print("=" * 60)

# 加载MNIST数据
print("正在加载MNIST数据...")
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)

# 分析测试集 x_test (这就是代码中的 x)
x = x_test
t = t_test

print("\n1. 基本信息:")
print("-" * 30)
print(f"变量类型: {type(x)}")
print(f"数据类型: {x.dtype}")
print(f"数组形状: {x.shape}")
print(f"数组维度: {x.ndim}")
print(f"样本数量: {len(x)}")

print("\n2. 内存使用:")
print("-" * 30)
print(f"每个元素字节数: {x.itemsize}")
print(f"总字节数: {x.nbytes:,}")
print(f"总大小: {x.nbytes / (1024*1024):.2f} MB")

print("\n3. 数值范围:")
print("-" * 30)
print(f"最小值: {np.min(x):.6f}")
print(f"最大值: {np.max(x):.6f}")
print(f"平均值: {np.mean(x):.6f}")
print(f"标准差: {np.std(x):.6f}")

print("\n4. 数据结构详解:")
print("-" * 30)
print(f"x.shape = {x.shape} 表示:")
print(f"  - 第一维 {x.shape[0]}: 测试样本数量")
print(f"  - 第二维 {x.shape[1]}: 每个样本的特征数 (28×28像素)")
print(f"  - 每个样本是一个长度为784的向量")
print(f"  - 原始28×28图像被展平为784维向量")

print("\n5. 单个样本分析:")
print("-" * 30)
sample_idx = 0
single_sample = x[sample_idx]
print(f"x[{sample_idx}] 的信息:")
print(f"  类型: {type(single_sample)}")
print(f"  形状: {single_sample.shape}")
print(f"  数据类型: {single_sample.dtype}")
print(f"  对应标签: {t[sample_idx]}")

print(f"\n前10个像素值: {single_sample[:10]}")
print(f"后10个像素值: {single_sample[-10:]}")

print("\n6. 数据预处理说明:")
print("-" * 30)
print("load_mnist(normalize=True, flatten=True, one_hot_label=False) 的效果:")
print("  - normalize=True: 像素值从 [0,255] 标准化到 [0,1]")
print("  - flatten=True: 28×28图像展平为784维向量")
print("  - one_hot_label=False: 标签保持整数形式 (0-9)")

print("\n7. 内存占用计算:")
print("-" * 30)
print("详细计算:")
print(f"  样本数: {x.shape[0]}")
print(f"  每样本特征数: {x.shape[1]}")
print(f"  数据类型: {x.dtype} ({x.itemsize} 字节/元素)")
print(f"  总内存 = {x.shape[0]} × {x.shape[1]} × {x.itemsize} = {x.nbytes:,} 字节")
print(f"  转换为MB = {x.nbytes:,} ÷ 1,048,576 = {x.nbytes/1048576:.2f} MB")

print("\n8. 与原始图像的关系:")
print("-" * 30)
print("原始MNIST图像:")
print("  - 格式: 28×28像素的灰度图像")
print("  - 像素值: 0-255 (黑到白)")
print("  - 存储: 每个图像784个像素值")
print()
print("处理后的x数组:")
print("  - 格式: 784维向量")
print("  - 像素值: 0.0-1.0 (标准化后)")
print("  - 存储: 每行是一个展平的图像")

print("\n9. 批处理中的使用:")
print("-" * 30)
print("在批处理中:")
print(f"  - x[0:100] 形状: {x[0:100].shape} (100个样本的批次)")
print(f"  - x[0] 形状: {x[0].shape} (单个样本)")
print("  - 批处理一次处理多行，单样本处理一次处理一行")

print("\n10. 实际示例:")
print("-" * 30)
print("查看第一个样本的部分数据:")
sample = x[0].reshape(28, 28)  # 重塑为28×28查看
print("原始28×28图像的左上角5×5区域:")
print(sample[:5, :5])
print(f"对应的展平向量前25个元素:")
print(x[0][:25])

print("\n" + "=" * 60)
print("总结:")
print(f"x 是一个 {x.shape} 的 NumPy 数组")
print(f"包含 {len(x):,} 个MNIST测试图像")
print(f"每个图像是784维的标准化像素向量")
print(f"总内存占用约 {x.nbytes/1048576:.1f} MB")
print("=" * 60)