#!/usr/bin/env python
"""One-hot encode RNA sequences"""

import Bio.SeqIO as Seq
import numpy as np
import polars as pl

class OneHotEncoder:
    """One-hot encode a string over a given alphabet into an integer matrix"""
    def __init__(self, alphabet):
        self.alphabet = alphabet
        self.table = {symbol: i for i, symbol in enumerate(alphabet)}

    def encode(self, sequence):
        """将序列编码为 one-hot 矩阵"""
        sequence = str(sequence).upper().replace('U', 'T')
        one_hot = np.zeros((len(sequence), len(self.alphabet)), dtype=np.uint8)
        for i, x in enumerate(sequence):
            if x in self.table:
                one_hot[i, self.table[x]] = 1
        return one_hot

class Onehot:
    def __init__(self, infasta=None):
        self.infasta = infasta
        self.alphabet = "ACGT"
        self.encoder = OneHotEncoder(self.alphabet)

    def get_max(self):
        """计算输入文件中序列的最大长度"""
        return max(len(seq.seq) for seq in Seq.parse(self.infasta, 'fasta'))

    def get_onehot(self, N):
        """将序列编码为 one-hot 矩阵并返回序列名称和数据"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量编码序列
        max_len = min(N, self.get_max())  # 使用指定长度或最大长度中的较小值
        data = np.zeros((len(seqs), max_len, len(self.alphabet)), dtype=np.uint8)
        for i, seq in enumerate(seqs):
            one_hot = self.encoder.encode(seq)
            seq_len = len(seq)
            if seq_len < max_len:
                data[i, :seq_len] = one_hot
            else:
                data[i] = one_hot[:max_len]

        # 创建 polars.DataFrame 用于存储序列 ID
        df = pl.DataFrame({"seq_id": seq_ids})
        return df, data

# 示例用法（注释掉）
# onehot = Onehot('test.fasta')
# df, data = onehot.get_onehot(1000)
# df.write_csv('onehot_ids.csv')
# np.save('onehot_data.npy', data)