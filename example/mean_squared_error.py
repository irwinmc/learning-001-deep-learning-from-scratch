# coding: utf-8
"""
均方误差函数可视化
绘制均方误差函数 MSE = (y_true - y_pred)^2，展示其在机器学习中的特性
"""

import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 假设真实值为 y_true = 0.5
y_true = 0.5

# 生成预测值范围
# 在区间 [-1, 2] 之间，生成 1000 个等间距的数，并把它们存到 y_pred 这个 NumPy 数组里
y_pred = np.linspace(-1, 2, 1000)

# 计算均方误差 MSE = (y_true - y_pred)^2
mse = (y_true - y_pred) ** 2

# 创建图形，宽12英寸，高8英寸
plt.figure(figsize=(12, 8))

# 创建子图
# 把整个画布分成2行×2列，当前激活的是第1个子图（左上角）
# [ 1 | 2 ]
# [ 3 | 4 ]
plt.subplot(2, 2, 1)

# 绘制基本的均方误差函数
# y_pred: x轴，预测值的连续取值（通常来自 np.linspace）
# mse: y轴，对应每个预测值的均方误差
# b-: b=blue, -=实线
# linewidth=2: 线条粗细
# label=... 图例文字
plt.plot(y_pred, mse, 'b-', linewidth=2, label=f'MSE = (y_true - y_pred)²\n(y_true = {y_true})')
plt.axvline(x=y_true, color='r', linestyle='--', alpha=0.7, label=f'真实值 = {y_true}')
plt.axhline(y=0, color='k', linewidth=0.5)
plt.xlabel('预测值 (y_pred)')
plt.ylabel('均方误差 (MSE)')
plt.title('均方误差函数')
plt.grid(True, alpha=0.3)
plt.legend()

# 标注最小值点
plt.annotate(f'最小值点\n(y_pred={y_true}, MSE=0)', 
             xy=(y_true, 0), xytext=(y_true+0.3, 0.2),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=10, color='red')

plt.subplot(2, 2, 2)
# 比较不同真实值的MSE函数
y_true_values = [0, 0.5, 1.0]
colors = ['red', 'blue', 'green']

for i, yt in enumerate(y_true_values):
    mse_i = (yt - y_pred) ** 2
    plt.plot(y_pred, mse_i, color=colors[i], linewidth=2, label=f'y_true = {yt}')
    plt.axvline(x=yt, color=colors[i], linestyle='--', alpha=0.5)

plt.xlabel('预测值 (y_pred)')
plt.ylabel('均方误差 (MSE)')
plt.title('不同真实值的MSE函数')
plt.grid(True, alpha=0.3)
plt.legend()
plt.ylim(0, 2)

plt.subplot(2, 2, 3)
# MSE的导数（梯度）
y_true = 0.5
gradient = 2 * (y_pred - y_true)  # MSE对y_pred的导数

plt.plot(y_pred, gradient, 'purple', linewidth=2, label='MSE梯度 = 2(y_pred - y_true)')
plt.axhline(y=0, color='k', linewidth=0.5)
plt.axvline(x=y_true, color='r', linestyle='--', alpha=0.7, label=f'真实值 = {y_true}')
plt.xlabel('预测值 (y_pred)')
plt.ylabel('梯度值')
plt.title('MSE函数的梯度')
plt.grid(True, alpha=0.3)
plt.legend()

# 标注梯度为0的点
plt.annotate('梯度=0\n(最优点)', 
             xy=(y_true, 0), xytext=(y_true+0.3, 0.5),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=10, color='red')

plt.subplot(2, 2, 4)
# 3D可视化：多个样本的MSE
y_true_samples = np.array([0.2, 0.5, 0.8])  # 3个样本的真实值
y_pred_range = np.linspace(0, 1, 100)

# 计算总MSE（所有样本的平均）
total_mse = []
for pred in y_pred_range:
    mse_sum = np.mean((y_true_samples - pred) ** 2)
    total_mse.append(mse_sum)

plt.plot(y_pred_range, total_mse, 'orange', linewidth=3, 
         label='总MSE (3个样本的平均)')

# 找到最小MSE点
min_idx = np.argmin(total_mse)
optimal_pred = y_pred_range[min_idx]
min_mse = total_mse[min_idx]

plt.axvline(x=optimal_pred, color='r', linestyle='--', alpha=0.7)
plt.scatter([optimal_pred], [min_mse], color='red', s=100, zorder=5)

plt.xlabel('预测值 (y_pred)')
plt.ylabel('平均MSE')
plt.title('多样本MSE函数')
plt.grid(True, alpha=0.3)
plt.legend()

plt.annotate(f'最优预测值\n≈{optimal_pred:.3f}', 
             xy=(optimal_pred, min_mse), xytext=(optimal_pred+0.1, min_mse+0.05),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=10, color='red')

plt.tight_layout()
plt.show()

print("均方误差函数特点:")
print("1. 函数形状为抛物线，具有唯一的全局最小值")
print("2. 当预测值等于真实值时，MSE = 0（最小值）")
print("3. 误差随着预测值偏离真实值而二次增长")
print("4. 梯度在最优点为0，便于梯度下降优化")
print("5. 对异常值敏感（因为误差被平方放大）")
print(f"6. 多样本情况下，最优预测值约为真实值的平均值: {np.mean(y_true_samples):.3f}")