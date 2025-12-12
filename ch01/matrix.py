import numpy as np


def sigmoid(x):
    """Sigmoid激活函数: f(x) = 1/(1+e^(-x))"""
    return 1 / (1 + np.exp(-x))


def softmax(x):
    """Softmax激活函数: 将输入转换为概率分布"""
    # 为了数值稳定性，减去最大值
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


def identity_function(x):
    """恒等函数: 直接返回输入值"""
    return x


def init_network():
    """初始化3层神经网络的权重和偏置参数"""
    network = {}
    # 第1层: 输入维度2, 输出维度3
    network['W1'] = np.array([[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])  # 权重矩阵(2x3)
    network['b1'] = np.array([0.1, 0.2, 0.3])  # 偏置向量(3,)

    # 第2层: 输入维度3, 输出维度2
    network['W2'] = np.array([[0.1, 0.4], [0.2, 0.5], [0.3, 0.6]])  # 权重矩阵(3x2)
    network['b2'] = np.array([0.1, 0.2])  # 偏置向量(2,)

    # 第3层(输出层): 输入维度2, 输出维度2
    network['W3'] = np.array([[0.1, 0.3], [0.2, 0.4]])  # 权重矩阵(2x2)
    network['b3'] = np.array([0.1, 0.2])  # 偏置向量(2,)

    return network


def forward(network, x):
    """前向传播计算函数"""
    # 提取各层权重和偏置参数
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    # 第1层前向计算
    a1 = np.dot(x, W1) + b1  # 线性变换: a1 = x*W1 + b1
    z1 = sigmoid(a1)  # 激活函数: z1 = sigmoid(a1)

    # 第2层前向计算
    a2 = np.dot(z1, W2) + b2  # 线性变换: a2 = z1*W2 + b2
    z2 = sigmoid(a2)  # 激活函数: z2 = sigmoid(a2)

    # 第3层(输出层)前向计算
    a3 = np.dot(z2, W3) + b3  # 线性变换: a3 = z2*W3 + b3
    y = identity_function(a3)  # 输出层: y = a3 (恒等函数)

    return y


# 创建网络并测试
network = init_network()  # 初始化网络参数
x = np.array([1.0, 0.5])  # 输入样本
y = forward(network, x)  # 前向传播计算
print(y)  # 打印输出结果
