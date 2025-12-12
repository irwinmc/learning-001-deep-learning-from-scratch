import numpy as np
import matplotlib.pyplot as plt

# 设置中文显示（避免标题/标签中文乱码，Windows系统可用）
plt.rcParams['font.sans-serif'] = ['SimSong']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题

# 1. 数据准备（保持原逻辑，步长0.1保证曲线平滑）
x = np.arange(0, 6, 0.1)
y1 = np.sin(x)
y2 = np.cos(x)

# 2. 创建画布（指定高清分辨率，dpi越高越清晰）
plt.figure(figsize=(8, 5), dpi=150)  # figsize：宽8英寸、高5英寸；dpi：150（默认100）

# 3. 绘制曲线（自定义颜色，支持颜色名/十六进制码）
plt.plot(x, y1, label='sin(x)', color='#FF6B6B', linewidth=2.5)  # 珊瑚红，线宽2.5
plt.plot(x, y2, label='cos(x)', color='#4ECDC4', linewidth=2.5, linestyle='--')  # 青绿色，虚线，线宽2.5

# 4. 添加网格（虚线网格，半透明，不遮挡曲线）
plt.grid(True, linestyle=':', alpha=0.7, color='gray', linewidth=0.8)  # alpha：透明度（0-1

# 5. 图表标注优化（字体放大，更易读）
plt.xlabel('x 轴（弧度）', fontsize=12)
plt.ylabel('y 轴（函数值）', fontsize=12)
plt.title('正弦函数 sin(x) 与余弦函数 cos(x) 图像', fontsize=14, pad=15)  # pad：标题与图表的间距

# 6. 图例优化（指定位置，加边框，字体放大）
plt.legend(loc='upper right', fontsize=11, frameon=True, edgecolor='black', facecolor='white')

# 7. 调整布局（避免标签/图例被截断）
plt.tight_layout()

plt.show()