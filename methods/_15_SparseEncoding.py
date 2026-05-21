#!/usr/bin/env python
"""Sparse encode RNA sequences into a 3D binary matrix"""

import Bio.SeqIO as SeqIO
import numpy as np
import polars as pl

class SparseEncoder:
    def __init__(self):
        self.group_dict = {
            'A': [1, 1, 1],
            'T': [0, 0, 1],
            'C': [1, 0, 0],
            'G': [0, 1, 0]
        }

    def encoding(self, sequence):
        """将序列编码为稀疏矩阵"""
        sequence = str(sequence).upper().replace('U', 'T')
        seq_array = np.array([self.group_dict.get(base, [0, 0, 0]) 
                            for base in sequence], dtype=np.uint8)
        return seq_array

    def get_encoding(self, filepath, N):
        """将序列编码为稀疏矩阵并返回序列名称和数据"""
        seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(filepath, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 预分配编码数组
        encoding_array = np.zeros((len(seqs), N, 3), dtype=np.uint8)
        for i, seq in enumerate(seqs):
            seq_array = self.encoding(seq)
            seq_len = len(seq)
            if seq_len >= N:
                encoding_array[i] = seq_array[:N]
            else:
                encoding_array[i, :seq_len] = seq_array

        # 创建 polars.DataFrame 用于存储序列 ID
        df = pl.DataFrame({"seq_id": seq_ids})
        return df, encoding_array

# 示例用法（注释掉）
# encoder = SparseEncoder()
# df, data = encoder.get_encoding('test.fasta', 1000)
# df.write_csv('sparse_ids.csv')
# np.save('sparse_data.npy', data)