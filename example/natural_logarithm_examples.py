# coding: utf-8
"""
自然对数 ln(x) 的用法和公式示例
涵盖导数、复利极限、机器学习应用等各个方面
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建大图，包含多个子图
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle('自然对数 ln(x) 的数学应用与公式', fontsize=16, fontweight='bold')

# ==================== 1. 基本自然对数函数 ====================
ax = axes[0, 0]
x = np.linspace(0.01, 10, 1000)
y = np.log(x)

ax.plot(x, y, 'b-', linewidth=2, label='y = ln(x)')
ax.axhline(y=0, color='k', linewidth=0.5)
ax.axvline(x=1, color='r', linestyle='--', alpha=0.7)
ax.axvline(x=np.e, color='g', linestyle='--', alpha=0.7)

# 标注重要点
ax.plot(1, 0, 'ro', markersize=8)
ax.plot(np.e, 1, 'go', markersize=8)

ax.annotate('ln(1) = 0', xy=(1, 0), xytext=(2, -1),
            arrowprops=dict(arrowstyle='->', color='red'))
ax.annotate(f'ln(e) = 1\n(e ≈ {np.e:.3f})', xy=(np.e, 1), xytext=(4, 1.5),
            arrowprops=dict(arrowstyle='->', color='green'))

ax.set_title('1. 基本自然对数函数')
ax.set_xlabel('x')
ax.set_ylabel('ln(x)')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 6)
ax.set_ylim(-3, 2)

# ==================== 2. 自然对数的导数 ====================
ax = axes[0, 1]
x = np.linspace(0.1, 5, 1000)
y = np.log(x)
dy_dx = 1/x  # ln(x)的导数是1/x

ax.plot(x, y, 'b-', linewidth=2, label='f(x) = ln(x)')
ax.plot(x, dy_dx, 'r-', linewidth=2, label="f'(x) = 1/x")

# 在x=1处画切线
x_tangent = 1
y_tangent = np.log(x_tangent)
slope = 1/x_tangent
x_line = np.linspace(0.5, 2, 100)
y_line = slope * (x_line - x_tangent) + y_tangent
ax.plot(x_line, y_line, 'g--', linewidth=2, label='x=1处的切线')

ax.plot(x_tangent, y_tangent, 'ko', markersize=8)
ax.annotate(f'切点(1, 0)\n斜率 = 1', xy=(1, 0), xytext=(2, 0.5),
            arrowprops=dict(arrowstyle='->', color='black'))

ax.set_title('2. 自然对数的导数')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0.5, 4)
ax.set_ylim(-1, 2)

# ==================== 3. 复利极限：(1+1/n)^n → e ====================
ax = axes[0, 2]
n_values = np.logspace(0, 4, 100)  # 从1到10000
compound_interest = (1 + 1/n_values) ** n_values

ax.semilogx(n_values, compound_interest, 'b-', linewidth=2, 
            label='(1 + 1/n)^n')
ax.axhline(y=np.e, color='r', linestyle='--', linewidth=2, 
           label=f'e ≈ {np.e:.6f}')

# 标注一些特殊点
special_n = [1, 10, 100, 1000, 10000]
for n in special_n:
    value = (1 + 1/n) ** n
    ax.plot(n, value, 'ro', markersize=6)
    if n <= 100:
        ax.annotate(f'n={n}\n{value:.4f}', xy=(n, value), 
                   xytext=(n*2, value+0.1),
                   arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))

ax.set_title('3. 复利极限公式')
ax.set_xlabel('n (复利次数)')
ax.set_ylabel('(1 + 1/n)^n')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 4. 自然指数函数 e^x ====================
ax = axes[1, 0]
x = np.linspace(-2, 3, 1000)
y_exp = np.exp(x)
y_ln = np.log(x[x > 0])

ax.plot(x, y_exp, 'b-', linewidth=2, label='y = e^x')
ax.plot(x[x > 0], y_ln, 'r-', linewidth=2, label='y = ln(x)')
ax.plot(x, x, 'g--', linewidth=1, alpha=0.7, label='y = x (对称轴)')

# 标注互为反函数
ax.plot(1, np.e, 'ko', markersize=8)
ax.plot(np.e, 1, 'ko', markersize=8)
ax.annotate('(1, e)', xy=(1, np.e), xytext=(1.5, 4))
ax.annotate('(e, 1)', xy=(np.e, 1), xytext=(3.5, 1.5))

ax.set_title('4. e^x 与 ln(x) 互为反函数')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(-1, 4)
ax.set_ylim(-1, 5)

# ==================== 5. 对数的运算法则 ====================
ax = axes[1, 1]
x = np.linspace(0.1, 5, 1000)

# 展示对数运算法则
ax.plot(x, np.log(x), 'b-', linewidth=2, label='ln(x)')
ax.plot(x, np.log(2*x), 'r-', linewidth=2, label='ln(2x) = ln(2) + ln(x)')
ax.plot(x, np.log(x**2), 'g-', linewidth=2, label='ln(x²) = 2ln(x)')
ax.plot(x, np.log(x) - np.log(2), 'orange', linewidth=2, label='ln(x/2) = ln(x) - ln(2)')

# 添加常数线
ax.axhline(y=np.log(2), color='purple', linestyle=':', alpha=0.7, label='ln(2)')

ax.set_title('5. 对数运算法则')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 6. 连续复利计算 ====================
ax = axes[1, 2]
t = np.linspace(0, 10, 1000)
r = 0.05  # 5%年利率
P0 = 1000  # 初始本金

# 不同复利频率
frequencies = [1, 2, 4, 12, 365, np.inf]
labels = ['年复利', '半年复利', '季度复利', '月复利', '日复利', '连续复利']
colors = ['red', 'orange', 'yellow', 'green', 'blue', 'purple']

for i, (n, label, color) in enumerate(zip(frequencies, labels, colors)):
    if n == np.inf:
        # 连续复利: A = P₀ * e^(rt)
        A = P0 * np.exp(r * t)
    else:
        # 离散复利: A = P₀ * (1 + r/n)^(nt)
        A = P0 * (1 + r/n) ** (n * t)
    
    ax.plot(t, A, color=color, linewidth=2, label=label)

ax.set_title('6. 连续复利 vs 离散复利')
ax.set_xlabel('时间 (年)')
ax.set_ylabel('金额')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 7. 机器学习中的对数似然 ====================
ax = axes[2, 0]
# 模拟二分类的对数似然
p = np.linspace(0.01, 0.99, 1000)
log_likelihood_pos = np.log(p)      # 正样本的对数似然
log_likelihood_neg = np.log(1 - p)  # 负样本的对数似然

ax.plot(p, log_likelihood_pos, 'b-', linewidth=2, label='ln(p) - 正样本')
ax.plot(p, log_likelihood_neg, 'r-', linewidth=2, label='ln(1-p) - 负样本')
ax.plot(p, log_likelihood_pos + log_likelihood_neg, 'g-', linewidth=2, 
        label='总对数似然')

ax.axvline(x=0.5, color='k', linestyle='--', alpha=0.7)
ax.set_title('7. 机器学习中的对数似然')
ax.set_xlabel('预测概率 p')
ax.set_ylabel('对数似然')
ax.legend()
ax.grid(True, alpha=0.3)

# ==================== 8. 信息论中的信息量 ====================
ax = axes[2, 1]
p = np.linspace(0.01, 1, 1000)
information = -np.log2(p)  # 信息量 I(x) = -log₂(p)
information_nat = -np.log(p)  # 自然单位的信息量

ax.plot(p, information, 'b-', linewidth=2, label='I(x) = -log₂(p) (比特)')
ax.plot(p, information_nat, 'r-', linewidth=2, label='I(x) = -ln(p) (奈特)')

# 标注一些特殊点
special_probs = [1, 0.5, 0.25, 0.125]
for prob in special_probs:
    if prob > 0:
        info_bits = -np.log2(prob)
        ax.plot(prob, info_bits, 'bo', markersize=6)
        ax.annotate(f'p={prob}\n{info_bits:.1f} bits', 
                   xy=(prob, info_bits), xytext=(prob+0.1, info_bits+0.5),
                   arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7))

ax.set_title('8. 信息论中的信息量')
ax.set_xlabel('概率 p')
ax.set_ylabel('信息量')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1)
ax.set_ylim(0, 8)

# ==================== 9. 正态分布的概率密度函数 ====================
ax = axes[2, 2]
x = np.linspace(-4, 4, 1000)
mu, sigma = 0, 1

# 正态分布PDF: f(x) = (1/σ√(2π)) * exp(-½((x-μ)/σ)²)
pdf = (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mu)/sigma)**2)
log_pdf = np.log(pdf)

ax.plot(x, pdf, 'b-', linewidth=2, label='正态分布 PDF')
ax.plot(x, log_pdf, 'r-', linewidth=2, label='ln(PDF)')

# 标注最大值点
ax.axvline(x=mu, color='k', linestyle='--', alpha=0.7)
ax.plot(mu, 1/(sigma * np.sqrt(2 * np.pi)), 'bo', markersize=8)
ax.plot(mu, np.log(1/(sigma * np.sqrt(2 * np.pi))), 'ro', markersize=8)

ax.set_title('9. 正态分布与对数概率')
ax.set_xlabel('x')
ax.set_ylabel('概率密度')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==================== 数学公式总结 ====================
print("=" * 80)
print("自然对数 ln(x) 的重要公式和性质")
print("=" * 80)
print()
print("1. 基本定义:")
print("   ln(x) = ∫(1 to x) 1/t dt")
print("   ln(e) = 1, 其中 e ≈ 2.71828...")
print()
print("2. 重要极限:")
print("   lim(n→∞) (1 + 1/n)^n = e")
print("   lim(x→0) (1 + x)^(1/x) = e")
print()
print("3. 导数和积分:")
print("   d/dx[ln(x)] = 1/x")
print("   ∫ 1/x dx = ln|x| + C")
print()
print("4. 运算法则:")
print("   ln(ab) = ln(a) + ln(b)")
print("   ln(a/b) = ln(a) - ln(b)")
print("   ln(a^n) = n·ln(a)")
print("   ln(1) = 0")
print()
print("5. 复利公式:")
print("   离散复利: A = P(1 + r/n)^(nt)")
print("   连续复利: A = Pe^(rt)")
print()
print("6. 机器学习应用:")
print("   交叉熵损失: L = -∑ y_i ln(p_i)")
print("   对数似然: ℓ(θ) = ∑ ln(P(x_i|θ))")
print("   信息量: I(x) = -ln(P(x))")
print()
print("7. 概率分布:")
print("   正态分布: f(x) = (1/σ√(2π)) exp(-½((x-μ)/σ)²)")
print("   对数正态分布: f(x) = (1/xσ√(2π)) exp(-½((ln(x)-μ)/σ)²)")
print()
print("8. 数值计算:")
print(f"   e = {np.e:.10f}")
print(f"   ln(2) = {np.log(2):.10f}")
print(f"   ln(10) = {np.log(10):.10f}")
print("=" * 80)

# ==================== 实际应用示例 ====================
print("\n实际应用示例:")
print("-" * 40)

# 复利计算示例
principal = 10000
rate = 0.06
time = 10

discrete_compound = principal * (1 + rate)**time
continuous_compound = principal * np.exp(rate * time)

print(f"投资示例:")
print(f"  本金: ${principal:,}")
print(f"  年利率: {rate*100}%")
print(f"  时间: {time}年")
print(f"  年复利结果: ${discrete_compound:,.2f}")
print(f"  连续复利结果: ${continuous_compound:,.2f}")
print(f"  差额: ${continuous_compound - discrete_compound:,.2f}")

# 信息量计算示例
print(f"\n信息量示例:")
events = [("抛硬币正面", 0.5), ("掷骰子得6", 1/6), ("中彩票", 1e-7)]
for event, prob in events:
    info_bits = -np.log2(prob)
    info_nats = -np.log(prob)
    print(f"  {event}: {info_bits:.2f} 比特, {info_nats:.2f} 奈特")