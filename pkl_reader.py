# coding: utf-8
"""
Pickle文件读取器
用于分析和显示神经网络权重文件的内容结构
"""

import pickle
import numpy as np

# 加载pickle文件 - 这是一个二进制文件，包含预训练的神经网络参数
# 'rb' 表示以二进制读取模式打开文件
with open('ch02/sample_weight.pkl', 'rb') as f:
    data = pickle.load(f)  # 反序列化pickle文件，将二进制数据转换为Python对象

print('文件类型:', type(data))
print('文件内容结构:')
print('=' * 50)

# 检查数据是否为字典类型（通常神经网络权重以字典形式存储）
if isinstance(data, dict):
    print('字典键:', list(data.keys()))
    print('=' * 50)
    
    # 遍历字典中的每个键值对（每个参数）
    for key, value in data.items():
        print(f'参数名: {key}')
        print(f'  类型: {type(value)}')
        
        # 获取数组的形状信息（如果是NumPy数组）
        shape = getattr(value, "shape", "N/A")
        print(f'  形状: {shape}')
        
        # 如果是NumPy数组，显示更多信息
        if hasattr(value, 'dtype'):
            print(f'  数据类型: {value.dtype}')
            
        # 对于1维或2维数组，显示数值范围（避免处理过大的数组）
        if hasattr(value, 'shape') and len(value.shape) <= 2:
            min_val = np.min(value)  # 最小值
            max_val = np.max(value)  # 最大值
            print(f'  数值范围: [{min_val:.4f}, {max_val:.4f}]')
            
            # 根据参数名解释其作用
            if key.startswith('W'):
                layer_info = f"权重矩阵 - 连接层间的神经元"
                if shape != "N/A":
                    layer_info += f" (从{shape[0]}个神经元到{shape[1]}个神经元)"
                print(f'  作用: {layer_info}')
            elif key.startswith('b'):
                layer_info = f"偏置向量 - 为神经元添加偏置项"
                if shape != "N/A":
                    layer_info += f" ({shape[0]}个神经元)"
                print(f'  作用: {layer_info}')
        
        print('-' * 30)
        
else:
    # 如果不是字典类型，直接显示数据内容
    print('数据内容:', data)

print('\n网络结构推断:')
print('输入层: 784个神经元 (28×28像素的MNIST图像)')
print('隐藏层1: 50个神经元')  
print('隐藏层2: 100个神经元')
print('输出层: 10个神经元 (0-9数字分类)')