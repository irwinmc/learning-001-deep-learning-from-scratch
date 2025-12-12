import re

from SimpleTokenizerV1 import SimpleTokenizerV1

if __name__ == '__main__':
    # 读取原始文本文件
    with open("the-verdict.txt", "r") as f:
        raw_text = f.read()
    
    # 使用正则表达式按标点符号和空格分割文本
    # 匹配常见标点符号、双破折号和空白字符
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    
    # 过滤掉空字符串和只包含空白字符的元素
    preprocessed = [i for i in preprocessed if i.strip()]
    
    # 创建去重并排序的词汇列表
    all_words = sorted(set(preprocessed))
    
    # 添加特殊标记：文本结束标记和未知词标记
    all_words.extend(["<|endoftext|>", "<|unk|>"])

    # 创建词汇表：将每个词汇映射到唯一的整数ID
    vocab = {token: integer for integer, token in enumerate(all_words)}

    # 初始化分词器
    tokenizer = SimpleTokenizerV1(vocab)
    
    # 测试文本
    text = """
    "It's the last he painted, you know,"
    Mrs. Gisburn said with pardonable pride.
    """
    
    # 将文本编码为整数序列
    ids = tokenizer.encode(text)
    print("编码结果:", ids)
    
    # 将整数序列解码回文本
    print("解码结果:", tokenizer.decode(ids))
