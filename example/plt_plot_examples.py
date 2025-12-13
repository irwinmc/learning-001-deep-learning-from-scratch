# coding: utf-8
"""
matplotlib.pyplot.plot() 各种用法示例大全
涵盖线条样式、颜色、标记、图例等各种绘图选项
"""

import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 生成示例数据
x = np.linspace(0, 10, 100)
y1 = np.sin(x)
y2 = np.cos(x)
y3 = np.sin(x) * np.exp(-x/10)
y4 = np.random.randn(20)
x_scatter = np.linspace(0, 10, 20)

# 创建大图，包含多个子图
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('matplotlib.pyplot.plot() 用法大全', fontsize=16, fontweight='bold')

# ==================== 1. 基本线条样式 ====================
ax = axes[0, 0]
ax.plot(x, y1, '-', label='实线 "-"')
ax.plot(x, y2, '--', label='虚线 "--"')
ax.plot(x, y1*0.5, '-.', label='点划线 "-."')
ax.plot(x, y2*0.5, ':', label='点线 ":"')
ax.set_title('1. 线条样式')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 2. 颜色设置 ====================
ax = axes[0, 1]
ax.plot(x, y1, 'r-', label='红色 "r"')
ax.plot(x, y2, 'g--', label='绿色 "g"')
ax.plot(x, y1*0.5, 'b-.', label='蓝色 "b"')
ax.plot(x, y2*0.5, 'm:', label='洋红 "m"')
ax.plot(x, y1*0.3, 'c-', label='青色 "c"')
ax.plot(x, y2*0.3, 'y-', label='黄色 "y"')
ax.plot(x, y1*0.1, 'k-', label='黑色 "k"')
ax.set_title('2. 基本颜色')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 3. 标记样式 ====================
ax = axes[0, 2]
markers = ['o', 's', '^', 'v', '<', '>', 'D', 'p', '*', 'h']
marker_names = ['圆圈', '方形', '上三角', '下三角', '左三角', '右三角', '菱形', '五角形', '星形', '六边形']

for i, (marker, name) in enumerate(zip(markers[:5], marker_names[:5])):
    y_offset = i * 0.3
    ax.plot(x_scatter, y4[:20] + y_offset, marker=marker, linestyle='-', 
            markersize=6, label=f'{name} "{marker}"')

ax.set_title('3. 标记样式')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 4. 线宽和标记大小 ====================
ax = axes[1, 0]
ax.plot(x, y1, linewidth=1, label='线宽=1')
ax.plot(x, y2, linewidth=3, label='线宽=3')
ax.plot(x, y1*0.5, linewidth=5, label='线宽=5')
ax.plot(x_scatter, y4[:20]*0.3, 'o-', markersize=3, label='标记大小=3')
ax.plot(x_scatter, y4[:20]*0.3 + 0.5, 's-', markersize=8, label='标记大小=8')
ax.set_title('4. 线宽和标记大小')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 5. 透明度 ====================
ax = axes[1, 1]
ax.plot(x, y1, alpha=1.0, linewidth=5, label='不透明 α=1.0')
ax.plot(x, y2, alpha=0.7, linewidth=5, label='半透明 α=0.7')
ax.plot(x, y1*0.5, alpha=0.4, linewidth=5, label='透明 α=0.4')
ax.plot(x, y2*0.5, alpha=0.1, linewidth=5, label='很透明 α=0.1')
ax.set_title('5. 透明度设置')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 6. 组合样式 ====================
ax = axes[1, 2]
ax.plot(x, y1, 'ro-', markersize=4, linewidth=2, label='红色圆点实线')
ax.plot(x, y2, 'gs--', markersize=6, linewidth=2, label='绿色方块虚线')
ax.plot(x, y1*0.5, 'b^-.', markersize=5, linewidth=2, label='蓝色三角点划线')
ax.plot(x, y2*0.5, 'mp:', markersize=7, linewidth=2, label='洋红五角点线')
ax.set_title('6. 组合样式')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 7. 颜色的高级用法 ====================
ax = axes[2, 0]
# 使用十六进制颜色
ax.plot(x, y1, color='#FF5733', linewidth=3, label='十六进制 #FF5733')
# 使用RGB元组
ax.plot(x, y2, color=(0.2, 0.8, 0.2), linewidth=3, label='RGB (0.2, 0.8, 0.2)')
# 使用颜色名称
ax.plot(x, y1*0.5, color='orange', linewidth=3, label='颜色名称 orange')
# 使用灰度
ax.plot(x, y2*0.5, color='0.5', linewidth=3, label='灰度 0.5')
ax.set_title('7. 高级颜色设置')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 8. 填充和阴影 ====================
ax = axes[2, 1]
ax.plot(x, y1, 'b-', linewidth=2, label='sin(x)')
ax.plot(x, y2, 'r-', linewidth=2, label='cos(x)')
# 填充区域
ax.fill_between(x, y1, y2, alpha=0.3, color='gray', label='填充区域')
ax.fill_between(x, 0, y1, where=(y1 > 0), alpha=0.3, color='blue', label='正值区域')
ax.fill_between(x, 0, y1, where=(y1 < 0), alpha=0.3, color='red', label='负值区域')
ax.set_title('8. 填充和阴影')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 9. 特殊效果 ====================
ax = axes[2, 2]
# 渐变效果
for i in range(10):
    alpha = 0.1 + i * 0.1
    offset = i * 0.05
    ax.plot(x, y3 + offset, color='purple', alpha=alpha, linewidth=2)

ax.plot(x, y3, 'k-', linewidth=3, label='主曲线')
ax.set_title('9. 渐变效果')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==================== 单独展示：所有标记样式 ====================
plt.figure(figsize=(12, 8))

# 所有可用的标记样式
all_markers = ['.', ',', 'o', 'v', '^', '<', '>', '1', '2', '3', '4', 
               's', 'p', '*', 'h', 'H', '+', 'x', 'D', 'd', '|', '_']
marker_names = ['点', '像素', '圆圈', '下三角', '上三角', '左三角', '右三角', 
                '下T', '上T', '左T', '右T', '方形', '五角形', '星形', 
                '六边形1', '六边形2', '加号', 'x', '菱形', '细菱形', '竖线', '横线']

# 创建网格显示所有标记
rows = 4
cols = 6
for i, (marker, name) in enumerate(zip(all_markers, marker_names)):
    if i >= rows * cols:
        break
    
    row = i // cols
    col = i % cols
    
    x_pos = col * 2
    y_pos = (rows - row - 1) * 2
    
    plt.plot(x_pos, y_pos, marker=marker, markersize=15, color='blue')
    plt.text(x_pos, y_pos - 0.3, f'"{marker}"\n{name}', 
             ha='center', va='top', fontsize=10)

plt.xlim(-1, cols * 2)
plt.ylim(-1, rows * 2)
plt.title('所有可用的标记样式', fontsize=16, fontweight='bold')
plt.axis('off')
plt.tight_layout()
plt.show()

# ==================== 常用参数总结 ====================
print("=" * 60)
print("plt.plot() 常用参数总结:")
print("=" * 60)
print("基本用法: plt.plot(x, y, [format_string], **kwargs)")
print()
print("格式字符串组合:")
print("  颜色 + 标记 + 线型，如: 'ro-' (红色圆点实线)")
print()
print("主要参数:")
print("  color/c:      颜色 ('r', 'blue', '#FF5733', (0.1,0.2,0.5))")
print("  linestyle/ls: 线型 ('-', '--', '-.', ':')")
print("  linewidth/lw: 线宽 (数字)")
print("  marker:       标记 ('o', 's', '^', 'v', etc.)")
print("  markersize/ms: 标记大小 (数字)")
print("  alpha:        透明度 (0-1)")
print("  label:        图例标签 (字符串)")
print()
print("颜色简写:")
print("  'r'=红, 'g'=绿, 'b'=蓝, 'c'=青, 'm'=洋红, 'y'=黄, 'k'=黑, 'w'=白")
print()
print("线型简写:")
print("  '-'=实线, '--'=虚线, '-.'=点划线, ':'=点线")
print("=" * 60)