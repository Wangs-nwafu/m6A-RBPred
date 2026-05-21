#!/usr/bin/env python
"""Calculate Hexamer score for coding potential assessment
Source: https://sourceforge.net/projects/rna-cpat/files/v1.2.2/
Reference: NAR 10(17) 5303-531"""

import Bio.SeqIO as Seq
import polars as pl
import numpy as np
import math
from collections import Counter
from itertools import product

class Hexamercoder:
    def __init__(self, infasta=None, word_size=6, step_size=3, coding_file=None, noncoding_file=None):
        self.infasta = infasta
        self.word_size = word_size
        self.step_size = step_size
        self.coding_file = coding_file
        self.noncoding_file = noncoding_file

    def word_generator(self, seq, frame=0):
        """生成 DNA 序列的 k-mer，基于指定的帧和步长"""
        seq = str(seq).upper().replace('U', 'T')
        for i in range(frame, len(seq) - self.word_size + 1, self.step_size):
            yield seq[i:i + self.word_size]

    def kmer_freq_file(self, fastafile, frame=0):
        """从 FASTA 文件计算 k-mer 频率"""
        count_table = Counter()
        for seq in Seq.parse(fastafile, 'fasta'):
            count_table.update(self.word_generator(seq.seq, frame))
        ret_dict = {kmer: count_table.get(kmer, 0) 
                    for kmer in [''.join(i) for i in product('ACGT', repeat=self.word_size)]}
        return ret_dict

    def kmer_ratio(self, seq, coding, noncoding):
        """计算单条序列的 Hexamer 得分"""
        if len(seq) < self.word_size:
            return 0.0

        sum_log_ratio = 0.0
        frame_count = 0.0
        for kmer in self.word_generator(seq, frame=0):
            if kmer not in coding or kmer not in noncoding:
                continue
            cod_val, noncod_val = coding[kmer], noncoding[kmer]
            if cod_val > 0 and noncod_val > 0:
                sum_log_ratio += math.log(cod_val / noncod_val)
            elif cod_val > 0 and noncod_val == 0:
                sum_log_ratio += 1
            elif cod_val == 0 and noncod_val > 0:
                sum_log_ratio -= 1
            # 如果两者均为 0，则跳过
            frame_count += 1

        return sum_log_ratio / frame_count if frame_count > 0 else -1.0

    def coding_noncoding_potential(self):
        """计算编码和非编码区域的 Hexamer 频率表"""
        cod = self.kmer_freq_file(self.coding_file, frame=0)
        noncod = self.kmer_freq_file(self.noncoding_file, frame=0)

        cod_sum = sum(cod.values()) + 0.000001  # 避免除零
        noncod_sum = sum(noncod.values()) + 0.000001

        coding = {kmer: count / cod_sum for kmer, count in cod.items()}
        noncoding = {kmer: count / noncod_sum for kmer, count in noncod.items()}
        
        return coding, noncoding

    def get_hexamer(self):
        """处理 FASTA 文件并返回 polars.DataFrame"""
        # 提前计算编码和非编码频率表
        coding, noncoding = self.coding_noncoding_potential()

        # 一次性读取所有序列
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算 Hexamer 得分
        hexamer_scores = [self.kmer_ratio(seq, coding, noncoding) for seq in seqs]

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            "TraHS: Hexamer score on transcript": hexamer_scores
        })

        return df

# 示例用法（注释掉）
# coder = Hexamercoder('test.fasta', coding_file='coding.fasta', noncoding_file='noncoding.fasta')
# df = coder.get_hexamer()
# df.write_csv('hexamer_scores.csv')