# coding: utf-8
"""
MNIST数据集下载和加载工具
提供MNIST手写数字数据集的下载、预处理和加载功能
"""

try:
    import urllib.request
    import ssl
except ImportError:
    raise ImportError('You should use Python 3.x')


def _create_ssl_context():
    """
    创建SSL上下文，优先使用默认验证，失败时使用未验证上下文
    这比全局禁用SSL验证更安全
    """
    try:
        # 尝试使用默认的SSL上下文
        return ssl.create_default_context()
    except Exception:
        # 如果默认上下文失败，创建未验证的上下文（仅用于MNIST下载）
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context

        
import os.path
import gzip
import pickle
import os
import numpy as np

# MNIST数据集下载地址
# url_base = 'http://yann.lecun.com/exdb/mnist/'  # 原始地址
url_base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'  # 镜像站点

# MNIST数据集文件名映射
key_file = {
    'train_img': 'train-images-idx3-ubyte.gz',      # 训练图像
    'train_label': 'train-labels-idx1-ubyte.gz',    # 训练标签
    'test_img': 't10k-images-idx3-ubyte.gz',        # 测试图像
    'test_label': 't10k-labels-idx1-ubyte.gz'       # 测试标签
}

# 数据集存储目录和文件路径
dataset_dir = os.path.dirname(os.path.abspath(__file__))
save_file = dataset_dir + "/mnist.pkl"

# 数据集基本信息
train_num = 60000      # 训练样本数量
test_num = 10000       # 测试样本数量
img_dim = (1, 28, 28)  # 图像维度 (通道数, 高度, 宽度)
img_size = 784         # 图像像素总数 (28*28)


def _download(file_name):
    """
    下载单个MNIST数据文件
    
    Parameters
    ----------
    file_name : str
        要下载的文件名
    """
    file_path = dataset_dir + "/" + file_name

    # 如果文件已存在，跳过下载
    if os.path.exists(file_path):
        return

    print("Downloading " + file_name + " ... ")
    # 设置请求头，模拟浏览器访问
    headers = {"User-Agent": "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:47.0) Gecko/20100101 Firefox/47.0"}
    request = urllib.request.Request(url_base + file_name, headers=headers)
    
    # 使用SSL上下文进行安全下载
    ssl_context = _create_ssl_context()
    response = urllib.request.urlopen(request, context=ssl_context).read()
    
    # 保存下载的文件
    with open(file_path, mode='wb') as f:
        f.write(response)
    print("Done")


def download_mnist():
    """
    下载所有MNIST数据集文件
    """
    for v in key_file.values():
        _download(v)

def _load_label(file_name):
    """
    加载MNIST标签文件并转换为NumPy数组
    
    Parameters
    ----------
    file_name : str
        标签文件名
        
    Returns
    -------
    numpy.ndarray
        标签数组
    """
    file_path = dataset_dir + "/" + file_name

    print("Converting " + file_name + " to NumPy Array ...")
    with gzip.open(file_path, 'rb') as f:
        # 跳过前8个字节的文件头，读取标签数据
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    print("Done")

    return labels


def _load_img(file_name):
    """
    加载MNIST图像文件并转换为NumPy数组
    
    Parameters
    ----------
    file_name : str
        图像文件名
        
    Returns
    -------
    numpy.ndarray
        图像数据数组，形状为 (样本数, 784)
    """
    file_path = dataset_dir + "/" + file_name

    print("Converting " + file_name + " to NumPy Array ...")
    with gzip.open(file_path, 'rb') as f:
        # 跳过前16个字节的文件头，读取图像数据
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    # 将数据重塑为 (样本数, 784) 的形状
    data = data.reshape(-1, img_size)
    print("Done")

    return data

def _convert_numpy():
    """
    将下载的MNIST文件转换为NumPy数组格式
    
    Returns
    -------
    dict
        包含训练和测试数据的字典
    """
    dataset = {}
    dataset['train_img'] = _load_img(key_file['train_img'])
    dataset['train_label'] = _load_label(key_file['train_label'])
    dataset['test_img'] = _load_img(key_file['test_img'])
    dataset['test_label'] = _load_label(key_file['test_label'])

    return dataset


def init_mnist():
    """
    初始化MNIST数据集：下载文件并创建pickle文件
    """
    download_mnist()
    dataset = _convert_numpy()
    print("Creating pickle file ...")
    with open(save_file, 'wb') as f:
        pickle.dump(dataset, f, -1)
    print("Done!")


def _change_one_hot_label(X):
    """
    将标签转换为one-hot编码格式
    
    Parameters
    ----------
    X : numpy.ndarray
        原始标签数组
        
    Returns
    -------
    numpy.ndarray
        one-hot编码的标签数组，形状为 (样本数, 10)
    """
    T = np.zeros((X.size, 10))
    for idx, row in enumerate(T):
        row[X[idx]] = 1

    return T


def load_mnist(normalize=True, flatten=True, one_hot_label=False):
    """
    加载MNIST数据集
    
    Parameters
    ----------
    normalize : bool, default=True
        是否将图像像素值标准化到0.0~1.0范围
    one_hot_label : bool, default=False
        是否将标签转换为one-hot编码格式
        one-hot编码是类似[0,0,1,0,0,0,0,0,0,0]的数组形式
    flatten : bool, default=True
        是否将图像展平为一维数组
        
    Returns
    -------
    tuple
        ((训练图像, 训练标签), (测试图像, 测试标签))
    """
    # 如果pickle文件不存在，先初始化数据集
    if not os.path.exists(save_file):
        init_mnist()

    # 加载预处理好的数据集
    with open(save_file, 'rb') as f:
        dataset = pickle.load(f)

    # 数据标准化：将像素值从0-255缩放到0.0-1.0
    if normalize:
        for key in ('train_img', 'test_img'):
            dataset[key] = dataset[key].astype(np.float32)
            dataset[key] /= 255.0

    # 标签one-hot编码
    if one_hot_label:
        dataset['train_label'] = _change_one_hot_label(dataset['train_label'])
        dataset['test_label'] = _change_one_hot_label(dataset['test_label'])

    # 如果不需要展平，将图像重塑为 (样本数, 1, 28, 28) 格式
    if not flatten:
        for key in ('train_img', 'test_img'):
            dataset[key] = dataset[key].reshape(-1, 1, 28, 28)

    return (dataset['train_img'], dataset['train_label']), (dataset['test_img'], dataset['test_label'])


if __name__ == '__main__':
    # 直接运行此文件时，初始化MNIST数据集
    init_mnist()