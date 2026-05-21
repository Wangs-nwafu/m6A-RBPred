"""
theme: one_hot
author: melody
data: 2025.2.28
"""

from Bio import SeqIO
import numpy as np
import polars as pl

# 氨基酸字母表和映射
AA = ["A", "R", "N", "D", "C", "E", "Q", "G", "H", "I", "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"]
AA_to_num = {aa: i for i, aa in enumerate(AA)}
num_to_AA = {i: aa for aa, i in AA_to_num.items()}

def encode(protein_sequence, max_len):
    """对蛋白质序列进行 one-hot 编码"""
    # 初始化结果数组，避免动态追加
    onehot_encoded = np.zeros((max_len, len(AA)), dtype=np.int8)
    
    # 处理序列长度
    seq = str(protein_sequence)
    if len(seq) > max_len:
        seq = seq[-max_len:]
    else:
        seq = seq + 'X' * (max_len - len(seq))
    
    # 编码
    for i, aa in enumerate(seq):
        if aa in AA_to_num:
            onehot_encoded[i, AA_to_num[aa]] = 1
    
    return onehot_encoded

def process_file(path, N):
    """处理 FASTA 文件并返回 polars.DataFrame"""
    # 一次性读取所有序列
    seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(path, 'fasta')]
    seq_ids, sequences = zip(*seq_data)

    # 批量计算 one-hot 编码
    all_protein_array = np.array([encode(seq, N) for seq in sequences])
    
    # 将 3D 数组展平为 2D，生成列名
    n_sequences, n_positions, n_aa = all_protein_array.shape
    flat_data = all_protein_array.reshape(n_sequences, n_positions * n_aa)
    column_names = [f"onehot_{pos}_{aa}" for pos in range(N) for aa in AA]
    
    # 创建 polars.DataFrame
    df = pl.DataFrame({
        "seq_id": seq_ids,
        **{col: flat_data[:, i] for i, col in enumerate(column_names)}
    })
    
    return df