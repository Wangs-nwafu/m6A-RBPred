#!/usr/bin/env python
"""Calculate GC content and related features from RNA sequences"""

import numpy as np
import polars as pl
import Bio.SeqIO as SeqIO

class GCconder:
    def __init__(self, infasta=None):
        self.infasta = infasta

    def GetGC_Content(self, seq):
        """计算序列的整体 GC 含量"""
        seq = str(seq).upper().replace('U', 'T')
        gc_count = seq.count('G') + seq.count('C')
        total = len(seq) + 1e-9  # 避免除零
        return gc_count / total

    def GC1(self, mRNA):
        """计算第 1 位密码子的 GC 含量"""
        mRNA = str(mRNA).upper().replace('U', 'T')
        if len(mRNA) < 3:
            return 0.0
        gc_count = mRNA[0::3].count('C') + mRNA[0::3].count('G')
        return gc_count * 3.0 / len(mRNA)

    def GC2(self, mRNA):
        """计算第 2 位密码子的 GC 含量"""
        mRNA = str(mRNA).upper().replace('U', 'T')
        if len(mRNA) < 3:
            return 0.0
        gc_count = mRNA[1::3].count('C') + mRNA[1::3].count('G')
        return gc_count * 3.0 / len(mRNA)

    def GC3(self, mRNA):
        """计算第 3 位密码子的 GC 含量"""
        mRNA = str(mRNA).upper().replace('U', 'T')
        if len(mRNA) < 3:
            return 0.0
        gc_count = mRNA[2::3].count('C') + mRNA[2::3].count('G')
        return gc_count * 3.0 / len(mRNA)

    def gc_frame_score(self, seq, position):
        """计算指定位置 GC 含量的帧间方差"""
        gc_funcs = [self.GC1, self.GC2, self.GC3]
        gc_func = gc_funcs[position - 1]
        gc1 = gc_func(seq)
        gc2 = gc_func(seq[1:])
        gc3 = gc_func(seq[2:])
        gc_all = [gc1, gc2, gc3]
        return ((gc_all[0] - gc_all[1]) ** 2 + (gc_all[0] - gc_all[2]) ** 2 + 
                (gc_all[1] - gc_all[2]) ** 2) / 2

    def compute_features(self, seq):
        """一次性计算所有 GC 相关特征"""
        seq = str(seq).upper().replace('U', 'T')
        return (
            self.GetGC_Content(seq),
            self.GC1(seq),
            self.GC2(seq),
            self.GC3(seq),
            self.gc_frame_score(seq, 1),
            self.gc_frame_score(seq, 2),
            self.gc_frame_score(seq, 3)
        )

    def get_gc(self):
        """处理 FASTA 文件并返回所有 GC 特征"""
        # 一次性读取所有序列
        seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算特征
        features = [self.compute_features(seq) for seq in seqs]
        gc_total, gc1, gc2, gc3, gc1_fs, gc2_fs, gc3_fs = zip(*features)

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            "GCCoW: GC content of whole sequence": gc_total,
            "GCCo1: GC content of 1st position of codons": gc1,
            "GCCo2: GC content of 2nd position of codons": gc2,
            "GCCo3: GC content of 3rd position of codons": gc3,
            "GCC1V: GCCo1 variance frame score": gc1_fs,
            "GCC2V: GCCo2 variance frame score": gc2_fs,
            "GCC3V: GCCo3 variance frame score": gc3_fs
        })

        return df

    # 保留单一特征方法（可选）
    def get_GC(self):
        """返回整体 GC 含量"""
        return self.get_gc().select(["seq_id", "GCCoW: GC content of whole sequence"])

    def get_GC1(self):
        """返回第 1 位 GC 含量"""
        return self.get_gc().select(["seq_id", "GCCo1: GC content of 1st position of codons"])

    def get_GC2(self):
        """返回第 2 位 GC 含量"""
        return self.get_gc().select(["seq_id", "GCCo2: GC content of 2nd position of codons"])

    def get_GC3(self):
        """返回第 3 位 GC 含量"""
        return self.get_gc().select(["seq_id", "GCCo3: GC content of 3rd position of codons"])

    def get_gc1_frame_score(self):
        """返回第 1 位 GC 帧间方差"""
        return self.get_gc().select(["seq_id", "GCC1V: GCCo1 variance frame score"])

    def get_gc2_frame_score(self):
        """返回第 2 位 GC 帧间方差"""
        return self.get_gc().select(["seq_id", "GCC2V: GCCo2 variance frame score"])

    def get_gc3_frame_score(self):
        """返回第 3 位 GC 帧间方差"""
        return self.get_gc().select(["seq_id", "GCC3V: GCCo3 variance frame score"])

# 示例用法（注释掉）
# gc = GCconder('test.fasta')
# df = gc.get_gc()
# df.write_csv('gc_features.csv')