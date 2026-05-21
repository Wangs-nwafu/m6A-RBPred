#!/usr/bin/env python
"""Calculate stop codon related features from RNA sequences"""

import Bio.SeqIO as SeqO
import polars as pl
import numpy as np
from Bio import Seq

class StopCodonFeatures:
    def __init__(self, infasta=None):
        self.infasta = infasta

    def _stop_codon_num(self, seq):
        """计算序列中终止密码子的数量"""
        translate_prot = str(Seq.translate(seq))
        return translate_prot.count("*")

    def _get_length(self, seq):
        """计算序列的对数长度"""
        return np.log(len(seq) + 1)

    def _stop_codon_frequency(self, seq):
        """计算终止密码子频率"""
        stop_num = self._stop_codon_num(seq)
        transcript_length = self._get_length(seq)
        return stop_num / transcript_length if transcript_length > 0 else 0.0

    def _stop_frame_score(self, seq, use_frequency=False):
        """计算终止密码子数量或频率的帧间方差"""
        func = self._stop_codon_frequency if use_frequency else self._stop_codon_num
        frame1 = func(seq)
        frame2 = func(seq[1:])
        frame3 = func(seq[2:])
        frame_vals = [frame1, frame2, frame3]
        return ((frame_vals[0] - frame_vals[1]) ** 2 + 
                (frame_vals[0] - frame_vals[2]) ** 2 + 
                (frame_vals[1] - frame_vals[2]) ** 2) / 2

    def compute_features(self, seq):
        """一次性计算所有终止密码子特征"""
        return (
            self._stop_codon_num(seq),
            self._stop_codon_frequency(seq),
            self._stop_frame_score(seq, use_frequency=False),
            self._stop_frame_score(seq, use_frequency=True)
        )

    def get_stop(self):
        """处理 FASTA 文件并返回所有终止密码子特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in SeqO.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算特征
        features = [self.compute_features(seq) for seq in seqs]
        stop_num, stop_freq, stop_num_fs, stop_freq_fs = zip(*features)

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            "SCCou: Stop codon count": stop_num,
            "SCFre: Stop codon frequency": stop_freq,
            "SCCFS: Stop codon count frame score": stop_num_fs,
            "SCFFS: Stop codon frequency frame score": stop_freq_fs
        })

        return df

    # 保留单一特征方法（可选）
    def get_stop_codon_num(self):
        """返回终止密码子数量"""
        return self.get_stop().select(["seq_id", "SCCou: Stop codon count"])

    def get_stop_codon_frequency(self):
        """返回终止密码子频率"""
        return self.get_stop().select(["seq_id", "SCFre: Stop codon frequency"])

    def get_stop_num_frame_score(self):
        """返回终止密码子数量的帧间方差"""
        return self.get_stop().select(["seq_id", "SCCFS: Stop codon count frame score"])

    def get_stop_frequency_frame_score(self):
        """返回终止密码子频率的帧间方差"""
        return self.get_stop().select(["seq_id", "SCFFS: Stop codon frequency frame score"])

# 示例用法（注释掉）
# sc = StopCodonFeatures('test.fasta')
# df = sc.get_stop()
# df.write_csv('stop_codon_features.csv')