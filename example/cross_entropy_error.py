# coding: utf-8
"""
交叉熵误差函数可视化
绘制自然对数函数 y = ln(x)，这是交叉熵误差函数的核心组成部分
"""

import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体支持（如果需要）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 生成x值，避免x=0（因为log(0)未定义）
# 在机器学习中，通常关注0到1之间的概率值
x = np.linspace(0.01, 1.0, 1000)

# 计算y=ln(x)（自然对数）
# 这是交叉熵误差函数 -ln(x) 的基础
y = np.log(x)

# 绘制图像
plt.figure(figsize=(10, 6))

# 绘制 ln(x) 函数
plt.plot(x, y, 'b-', linewidth=2, label='y = ln(x)')

# 绘制 -ln(x) 函数（交叉熵误差的实际形式）
plt.plot(x, -y, 'r-', linewidth=2, label='y = -ln(x) (交叉熵误差)')

# 添加网格和坐标轴
plt.grid(True, alpha=0.3)

# Axis Horizontal Line y=0的水平参考线
plt.axhline(y=0, color='k', linewidth=0.5)
# Axis Vertical Line x=1的垂直参考线
plt.axvline(x=1, color='k', linewidth=0.5, linestyle='--', alpha=0.5)

# 设置标签和标题
plt.xlabel('x (预测概率)', fontsize=12)
plt.ylabel('y (误差值)', fontsize=12)
plt.title('交叉熵误差函数: y = -ln(x)', fontsize=14)

# 图例生成函数，legend 专指“解释符号含义的说明区域” “Because every great data story deserves a legend.”
plt.legend(fontsize=11)

# 设置坐标轴范围，确保显示完整的函数图像
plt.xlim(0, 1.0)
plt.ylim(-5, 5)

# 添加重要点的标注
plt.annotate('当x=1时，-ln(x)=0\n(预测完全正确)', 
             xy=(1, 0), xytext=(0.7, 2),
             arrowprops=dict(arrowstyle='->', color='green'),
             fontsize=10, color='green')

plt.annotate('当x接近0时，-ln(x)趋向无穷大\n(预测完全错误)', 
             xy=(0.05, -np.log(0.05)), xytext=(0.3, 3),
             arrowprops=dict(arrowstyle='->', color='red'),
             fontsize=10, color='red')

# 只要图里有文字（标签/标题/图例），就加一句 plt.tight_layout()
plt.tight_layout()
plt.show()

print("交叉熵误差函数特点:")
print("1. 当预测概率接近1时（预测正确），误差接近0")
print("2. 当预测概率接近0时（预测错误），误差急剧增大")
print("3. 这种特性使得模型更关注错误的预测，有利于训练")

