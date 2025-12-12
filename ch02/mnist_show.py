# coding: utf-8
"""
MNIST数据集图像显示示例
演示如何加载MNIST数据集并显示其中的手写数字图像
"""

import sys, os
# 添加项目根目录到Python路径，以便导入dataset模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dataset.mnist import load_mnist
from PIL import Image


def img_show(img):
    """
    显示图像
    
    Parameters
    ----------
    img : numpy.ndarray
        要显示的图像数组
    """
    # 将NumPy数组转换为PIL图像对象并显示
    pil_img = Image.fromarray(np.uint8(img))
    pil_img.show()


# 加载MNIST数据集
# flatten=True: 将28x28的图像展平为784维的一维数组
# normalize=False: 保持原始像素值(0-255)，不进行标准化
(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=False)

# 获取训练集中的第一个样本
img = x_train[0]    # 第一张图像的像素数据
label = t_train[0]  # 第一张图像对应的标签(数字)

print("图像标签(数字):", label)

# 显示展平后的图像形状
print("展平后的图像形状:", img.shape)  # 应该是(784,)

# 将一维数组重新塑形为28x28的二维图像
img = img.reshape(28, 28)
print("重塑后的图像形状:", img.shape)  # 应该是(28, 28)

# 显示图像
img_show(img)