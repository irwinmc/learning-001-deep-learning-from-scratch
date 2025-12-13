# coding: utf-8
"""
批处理 vs 单样本处理的详细对比分析
展示两种处理方式在代码实现、性能和内存使用上的区别
"""

import numpy as np
import time
import matplotlib.pyplot as plt

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 80)
print("批处理 vs 单样本处理 - 详细对比分析")
print("=" * 80)

# ==================== 1. 数据形状对比 ====================
print("\n1. 数据形状对比:")
print("-" * 40)

# 模拟MNIST数据
batch_size = 100
single_sample = np.random.randn(784)  # 单个样本
batch_samples = np.random.randn(batch_size, 784)  # 批量样本

print(f"单样本处理:")
print(f"  输入形状: {single_sample.shape}")
print(f"  处理方式: 逐个样本循环")

print(f"\n批处理:")
print(f"  输入形状: {batch_samples.shape}")
print(f"  处理方式: 一次处理整个批次")

# ==================== 2. 矩阵运算对比 ====================
print("\n2. 矩阵运算对比:")
print("-" * 40)

# 模拟网络权重
W1 = np.random.randn(784, 50)
b1 = np.random.randn(50)

print("单样本处理的矩阵运算:")
print(f"  x.shape: {single_sample.shape} = (784,)")
print(f"  W1.shape: {W1.shape} = (784, 50)")
print(f"  运算: np.dot(x, W1) + b1")
print(f"  结果形状: (50,)")

print("\n批处理的矩阵运算:")
print(f"  x_batch.shape: {batch_samples.shape} = (100, 784)")
print(f"  W1.shape: {W1.shape} = (784, 50)")
print(f"  运算: np.dot(x_batch, W1) + b1")
print(f"  结果形状: (100, 50)")

# ==================== 3. 循环结构对比 ====================
print("\n3. 循环结构对比:")
print("-" * 40)

print("单样本处理的循环:")
print("""
for i in range(len(x)):                    # 遍历每个样本
    y = predict(network, x[i])             # 单个预测 (784,) -> (10,)
    p = np.argmax(y)                       # 标量结果
    if p == t[i]:                          # 逐个比较
        accuracy_cnt += 1
""")

print("批处理的循环:")
print("""
for i in range(0, len(x), batch_size):    # 按批次遍历
    x_batch = x[i:i+batch_size]            # 提取批次 (100, 784)
    y_batch = predict(network, x_batch)    # 批量预测 (100, 784) -> (100, 10)
    p = np.argmax(y_batch, axis=1)         # 向量结果 (100,)
    accuracy_cnt += np.sum(p == t[i:i+batch_size])  # 向量化比较
""")

# ==================== 4. 性能测试 ====================
print("\n4. 性能测试:")
print("-" * 40)

# 创建测试数据
test_samples = 1000
x_test = np.random.randn(test_samples, 784)
W1 = np.random.randn(784, 50)
W2 = np.random.randn(50, 100)
W3 = np.random.randn(100, 10)
b1, b2, b3 = np.random.randn(50), np.random.randn(100), np.random.randn(10)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def softmax(x):
    if x.ndim == 2:
        x = x - np.max(x, axis=1, keepdims=True)
        return np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)
    else:
        x = x - np.max(x)
        return np.exp(x) / np.sum(np.exp(x))

# 单样本处理
def single_sample_processing():
    results = []
    for i in range(test_samples):
        x = x_test[i]
        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        z2 = sigmoid(a2)
        a3 = np.dot(z2, W3) + b3
        y = softmax(a3)
        results.append(y)
    return np.array(results)

# 批处理
def batch_processing():
    a1 = np.dot(x_test, W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, W3) + b3
    y = softmax(a3)
    return y

# 性能测试
print("正在进行性能测试...")

# 单样本处理时间
start_time = time.time()
single_results = single_sample_processing()
single_time = time.time() - start_time

# 批处理时间
start_time = time.time()
batch_results = batch_processing()
batch_time = time.time() - start_time

print(f"单样本处理时间: {single_time:.4f} 秒")
print(f"批处理时间: {batch_time:.4f} 秒")
print(f"速度提升: {single_time/batch_time:.2f}x")

# 验证结果一致性
difference = np.max(np.abs(single_results - batch_results))
print(f"结果差异 (最大绝对误差): {difference:.2e}")

# ==================== 5. 内存使用对比 ====================
print("\n5. 内存使用对比:")
print("-" * 40)

single_memory = single_sample.nbytes + (50 + 100 + 10) * 8  # 中间结果
batch_memory = batch_samples.nbytes + (batch_size * (50 + 100 + 10)) * 8

print(f"单样本内存使用: ~{single_memory/1024:.1f} KB")
print(f"批处理内存使用: ~{batch_memory/1024:.1f} KB")
print(f"内存比例: {batch_memory/single_memory:.1f}x")

# ==================== 6. 可视化对比 ====================
print("\n6. 生成可视化对比图...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('批处理 vs 单样本处理对比', fontsize=16, fontweight='bold')

# 6.1 处理时间对比
ax = axes[0, 0]
methods = ['单样本处理', '批处理']
times = [single_time, batch_time]
colors = ['red', 'green']
bars = ax.bar(methods, times, color=colors, alpha=0.7)
ax.set_ylabel('处理时间 (秒)')
ax.set_title('处理时间对比')
for bar, time_val in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{time_val:.4f}s', ha='center', va='bottom')

# 6.2 数据流对比
ax = axes[0, 1]
ax.text(0.1, 0.8, '单样本处理流程:', fontsize=12, fontweight='bold', transform=ax.transAxes)
ax.text(0.1, 0.7, '(784,) → (50,) → (100,) → (10,)', fontsize=10, transform=ax.transAxes)
ax.text(0.1, 0.6, '循环1000次', fontsize=10, color='red', transform=ax.transAxes)

ax.text(0.1, 0.4, '批处理流程:', fontsize=12, fontweight='bold', transform=ax.transAxes)
ax.text(0.1, 0.3, '(1000,784) → (1000,50) → (1000,100) → (1000,10)', fontsize=10, transform=ax.transAxes)
ax.text(0.1, 0.2, '一次性处理', fontsize=10, color='green', transform=ax.transAxes)
ax.set_title('数据流对比')
ax.axis('off')

# 6.3 不同批次大小的性能
ax = axes[1, 0]
batch_sizes = [1, 10, 50, 100, 200, 500]
processing_times = []

for bs in batch_sizes:
    start_time = time.time()
    for i in range(0, test_samples, bs):
        end_idx = min(i + bs, test_samples)
        x_batch = x_test[i:end_idx]
        a1 = np.dot(x_batch, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        z2 = sigmoid(a2)
        a3 = np.dot(z2, W3) + b3
        y = softmax(a3)
    processing_times.append(time.time() - start_time)

ax.plot(batch_sizes, processing_times, 'bo-', linewidth=2, markersize=6)
ax.set_xlabel('批次大小')
ax.set_ylabel('处理时间 (秒)')
ax.set_title('不同批次大小的性能')
ax.grid(True, alpha=0.3)

# 6.4 优缺点对比
ax = axes[1, 1]
ax.text(0.05, 0.9, '单样本处理', fontsize=14, fontweight='bold', color='red', transform=ax.transAxes)
ax.text(0.05, 0.8, '优点:', fontsize=12, fontweight='bold', transform=ax.transAxes)
ax.text(0.05, 0.75, '• 内存使用少', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.7, '• 实现简单', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.65, '• 适合在线推理', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.6, '缺点:', fontsize=12, fontweight='bold', transform=ax.transAxes)
ax.text(0.05, 0.55, '• 计算效率低', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.5, '• 无法充分利用硬件', fontsize=10, transform=ax.transAxes)

ax.text(0.05, 0.4, '批处理', fontsize=14, fontweight='bold', color='green', transform=ax.transAxes)
ax.text(0.05, 0.3, '优点:', fontsize=12, fontweight='bold', transform=ax.transAxes)
ax.text(0.05, 0.25, '• 计算效率高', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.2, '• 充分利用向量化', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.15, '• 适合大规模处理', fontsize=10, transform=ax.transAxes)
ax.text(0.05, 0.1, '缺点:', fontsize=12, fontweight='bold', transform=ax.transAxes)
ax.text(0.05, 0.05, '• 内存使用多', fontsize=10, transform=ax.transAxes)
ax.set_title('优缺点对比')
ax.axis('off')

plt.tight_layout()
plt.show()

# ==================== 7. 总结 ====================
print("\n7. 总结:")
print("-" * 40)
print("关键区别:")
print("1. 数据处理方式:")
print("   - 单样本: 逐个处理，循环10000次")
print("   - 批处理: 分批处理，循环100次(批次大小100)")
print()
print("2. 矩阵运算:")
print("   - 单样本: (784,) × (784,50) = (50,)")
print("   - 批处理: (100,784) × (784,50) = (100,50)")
print()
print("3. 性能差异:")
print(f"   - 批处理比单样本快 {single_time/batch_time:.1f} 倍")
print("   - 主要原因: NumPy向量化计算、减少Python循环开销")
print()
print("4. 内存使用:")
print(f"   - 批处理使用约 {batch_memory/single_memory:.1f} 倍内存")
print("   - 但换来显著的性能提升")
print()
print("5. 适用场景:")
print("   - 单样本: 实时推理、内存受限环境")
print("   - 批处理: 离线处理、大规模数据、训练阶段")
print("=" * 80)