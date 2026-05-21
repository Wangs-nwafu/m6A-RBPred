"""
theme: psssa, pss, psa
data: 2025.2.28
author: melody
"""

import numpy as np
from Bio import SeqIO
import polars as pl

# 属性定义
_SecondaryStr = {'1': 'EALMQKRH', '2': 'VIYCWFT', '3': 'GNPSD'}  # Helix, Strand, Coil
_SolventAccessibility = {'1': 'ALFCGIVW', '2': 'RKQEND'}  # Buried, Exposed

# 初始化 HSC 和 BE 映射
HSC = {aa: [1 if str(i+1) == k else 0 for i in range(3)] 
       for k, v in _SecondaryStr.items() for aa in v}
BE = {aa: [1 if str(i+1) == k else 0 for i in range(2)] 
      for k, v in _SolventAccessibility.items() for aa in v}
# 为未定义的氨基酸补充默认值
for aa in 'MPSTHY':
    BE[aa] = [0, 0]

# 创建包含所有标准氨基酸和X的集合
all_amino_acids = set('ACDEFGHIKLMNPQRSTVWYX')

# 填充HSC默认值
for aa in all_amino_acids:
    HSC.setdefault(aa, [0, 0, 0])

# 填充BE默认值
for aa in all_amino_acids:
    BE.setdefault(aa, [0, 0])

def encode(protein_seq, max_len):
    """对蛋白质序列进行 PSSSA 编码"""
    # 初始化结果数组
    psssa_encoded = np.zeros((max_len, 5), dtype=np.int8)  # 5 = 3 (HSC) + 2 (BE)
    
    # 处理序列长度
    seq = str(protein_seq)
    if len(seq) > max_len:
        seq = seq[-max_len:]
    else:
        seq = seq + 'X' * (max_len - len(seq))
    
    # 编码
    for i, aa in enumerate(seq):
        hsc = HSC.get(aa, [0, 0, 0])
        be = BE.get(aa, [0, 0])
        psssa_encoded[i] = hsc + be
    
    return psssa_encoded

def process_psssa(path, N):
    """处理 FASTA 文件并返回 polars.DataFrame"""
    # 一次性读取所有序列
    seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(path, 'fasta')]
    seq_ids, sequences = zip(*seq_data)

    # 批量计算 PSSSA 编码
    psssa_all = np.array([encode(seq, N) for seq in sequences])
    
    # 将 3D 数组展平为 2D，生成列名
    n_sequences, n_positions, n_features = psssa_all.shape
    flat_data = psssa_all.reshape(n_sequences, n_positions * n_features)
    column_names = [f"psssa_{pos}_{feat}" 
                    for pos in range(N) 
                    for feat in ['helix', 'strand', 'coil', 'buried', 'exposed']]
    
    # 创建 polars.DataFrame
    df = pl.DataFrame({
        "seq_id": seq_ids,
        **{col: flat_data[:, i] for i, col in enumerate(column_names)}
    })
    
    return df