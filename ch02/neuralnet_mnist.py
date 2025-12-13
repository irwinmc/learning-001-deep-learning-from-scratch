# coding: utf-8
"""
MNIST手写数字识别神经网络推理演示
使用预训练的三层神经网络对MNIST测试集进行分类，并计算准确率

神经网络就是一堆“加权求和 + 激活函数”的叠加，隐藏层提取特征，输出层算概率，经过训练后的权重能让输入的图片映射到正确数字。

network 的整体结构：
network = {
    'W1': np.ndarray,  # 输入层 -> 隐藏层1的权重矩阵
    'b1': np.ndarray,  # 隐藏层1的偏置向量
    'W2': np.ndarray,  # 隐藏层1 -> 隐藏层2的权重矩阵
    'b2': np.ndarray,  # 隐藏层2的偏置向量
    'W3': np.ndarray,  # 隐藏层2 -> 输出层的权重矩阵
    'b3': np.ndarray   # 输出层的偏置向量
}

输入层 784 -> 隐藏层1 50 -> 隐藏层2 100 -> 输出层 10
"""

import sys, os
# 添加项目根目录到Python路径，以便导入自定义模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pickle
from dataset.mnist import load_mnist
from common.functions import sigmoid, softmax


def get_data():
    """
    加载MNIST测试数据
    
    Returns
    -------
    tuple
        (测试图像数据, 测试标签数据)
    """
    # 加载MNIST数据集
    # normalize=True: 将像素值标准化到0-1范围
    # flatten=True: 将28x28图像展平为784维向量
    # one_hot_label=False: 标签保持为整数形式(0-9)，不转换为one-hot编码
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)
    return x_test, t_test


def init_network():
    """
    初始化神经网络，加载预训练的权重和偏置参数
    
    Returns
    -------
    dict
        包含网络参数的字典 {'W1', 'b1', 'W2', 'b2', 'W3', 'b3'}
    """
    # 获取当前脚本所在目录，确保能找到sample_weight.pkl文件
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pkl_path = os.path.join(current_dir, "sample_weight.pkl")
    
    # 加载预训练的网络参数
    with open(pkl_path, 'rb') as f:
        network = pickle.load(f)
    return network


def predict(network, x):
    """
    神经网络前向传播预测函数
    
    网络结构: 784 -> 50 -> 100 -> 10
    激活函数: sigmoid (隐藏层), softmax (输出层)
    
    Parameters
    ----------
    network : dict
        包含网络参数的字典
    x : numpy.ndarray
        输入图像数据 (784维向量)
        
    Returns
    -------
    numpy.ndarray
        输出概率分布 (10维向量，对应0-9数字的概率)
    """
    # 提取网络参数
    W1, W2, W3 = network['W1'], network['W2'], network['W3']  # 权重矩阵
    b1, b2, b3 = network['b1'], network['b2'], network['b3']  # 偏置向量

    # 第一层: 输入层 -> 隐藏层1 (784 -> 50)
    a1 = np.dot(x, W1) + b1  # 线性变换: 加权求和 + 偏置
    z1 = sigmoid(a1)         # 激活函数: sigmoid

    # 第二层: 隐藏层1 -> 隐藏层2 (50 -> 100)
    a2 = np.dot(z1, W2) + b2  # 线性变换
    z2 = sigmoid(a2)          # 激活函数: sigmoid

    # 第三层: 隐藏层2 -> 输出层 (100 -> 10)
    a3 = np.dot(z2, W3) + b3  # 线性变换
    y = softmax(a3)           # 激活函数: softmax (输出概率分布)

    return y


# ==================== 主程序 ====================

# 加载测试数据和预训练网络
print("正在加载MNIST测试数据...")
x, t = get_data()
print(f"测试样本数量: {len(x)}")

print("正在加载预训练网络...")
network = init_network()
print("网络加载完成")

# 测试网络准确率
print("开始测试网络准确率...")
accuracy_cnt = 0  # 正确预测的样本数量

# `len(x)` 是样本数量
for i in range(len(x)):
    # 对单个样本进行预测
    y = predict(network, x[i])
    
    # 获取概率最高的类别作为预测结果
    p = np.argmax(y)  # 获取概率最高的元素的索引（预测的数字）
    
    # 检查预测是否正确
    if p == t[i]:     # 如果预测结果等于真实标签
        accuracy_cnt += 1
    
    # 显示进度（每1000个样本显示一次）
    if (i + 1) % 1000 == 0:
        print(f"已处理: {i + 1}/{len(x)} 样本")

# 计算并显示最终准确率
accuracy = float(accuracy_cnt) / len(x)
print(f"\n测试完成!")
print(f"正确预测: {accuracy_cnt}/{len(x)}")
print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")