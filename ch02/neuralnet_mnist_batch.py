# coding: utf-8
"""
MNIST手写数字识别 - 批处理版本
使用批处理(batch processing)提高神经网络推理的计算效率
相比逐个处理样本，批处理能够充分利用NumPy的向量化计算优势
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
    # 加载MNIST数据集，使用与单样本版本相同的预处理参数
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
    
    with open(pkl_path, 'rb') as f:
        network = pickle.load(f)
    return network


def predict(network, x):
    """
    神经网络批处理预测函数
    
    关键改进：支持批处理输入，一次处理多个样本
    输入形状：(batch_size, 784) 而不是单个样本的 (784,)
    
    Parameters
    ----------
    network : dict
        包含网络参数的字典
    x : numpy.ndarray
        批量输入数据，形状为 (batch_size, 784)
        
    Returns
    -------
    numpy.ndarray
        批量输出概率分布，形状为 (batch_size, 10)
    """
    # 提取网络参数
    w1, w2, w3 = network['W1'], network['W2'], network['W3']  # 权重矩阵
    b1, b2, b3 = network['b1'], network['b2'], network['b3']  # 偏置向量

    # 第一层: 输入层 -> 隐藏层1 (batch_size, 784) -> (batch_size, 50)
    a1 = np.dot(x, w1) + b1  # 矩阵乘法：(batch_size, 784) × (784, 50) = (batch_size, 50)
    z1 = sigmoid(a1)         # 激活函数应用到整个批次

    # 第二层: 隐藏层1 -> 隐藏层2 (batch_size, 50) -> (batch_size, 100)
    a2 = np.dot(z1, w2) + b2  # 矩阵乘法：(batch_size, 50) × (50, 100) = (batch_size, 100)
    z2 = sigmoid(a2)          # 激活函数应用到整个批次

    # 第三层: 隐藏层2 -> 输出层 (batch_size, 100) -> (batch_size, 10)
    a3 = np.dot(z2, w3) + b3  # 矩阵乘法：(batch_size, 100) × (100, 10) = (batch_size, 10)
    y = softmax(a3)           # softmax应用到整个批次，每行独立归一化

    return y


# ==================== 主程序：批处理推理 ====================

# 加载测试数据和预训练网络
print("正在加载MNIST测试数据...")
x, t = get_data()
print(f"测试样本数量: {len(x)}")

print("正在加载预训练网络...")
network = init_network()
print("网络加载完成")

# 批处理设置
batch_size = 100  # 批次大小：每次处理100个样本
print(f"批处理大小: {batch_size}")

accuracy_cnt = 0  # 正确预测的样本总数

print("开始批处理推理...")

# 批处理循环：将所有测试样本分批处理
for i in range(0, len(x), batch_size):
    """
    len(x): 总样本数(60000)
    batch_size: 每批大小(100)
    range(0, 60000, 100) → i = 0, 100, 200, ..., 59900
    """

    # 提取当前批次的数据
    x_batch = x[i:i+batch_size]  # 形状: (batch_size, 784)
    
    # 批量预测：一次处理整个批次
    y_batch = predict(network, x_batch)  # 形状: (batch_size, 10)
    
    # 获取每个样本的预测结果
    # axis=1 表示沿着第二个维度(类别维度)找最大值的索引
    p = np.argmax(y_batch, axis=1)  # 形状: (batch_size,)
    
    # 计算当前批次的正确预测数量
    # 使用向量化比较，避免循环
    batch_correct = np.sum(p == t[i:i+batch_size])
    accuracy_cnt += batch_correct
    
    # 显示进度
    current_batch = (i // batch_size) + 1
    total_batches = (len(x) + batch_size - 1) // batch_size
    if current_batch % 10 == 0 or current_batch == total_batches:
        print(f"已处理批次: {current_batch}/{total_batches} "
              f"(样本: {min(i+batch_size, len(x))}/{len(x)})")

# 计算并显示最终准确率
accuracy = float(accuracy_cnt) / len(x)
print(f"\n批处理推理完成!")
print(f"正确预测: {accuracy_cnt}/{len(x)}")
print(f"准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")

# ==================== 性能对比说明 ====================
print(f"\n批处理优势:")
print(f"1. 向量化计算: 利用NumPy的高效矩阵运算")
print(f"2. 内存访问优化: 减少内存分配和释放次数")
print(f"3. 并行计算: 现代CPU/GPU能并行处理批次数据")
print(f"4. 减少Python循环开销: 用NumPy的C实现替代Python循环")
print(f"5. 批次大小 {batch_size} 在内存使用和计算效率间取得平衡")