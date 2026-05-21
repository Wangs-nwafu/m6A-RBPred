#!/usr/bin/env python
"""Calculate Fickett score for coding potential assessment
Source: https://sourceforge.net/projects/rna-cpat/files/v1.2.2/
Reference: NAR 10(17) 5303-531"""

import Bio.SeqIO as Seq
import polars as pl

class Fickettcoder:
    def __init__(self, infasta=None):
        self.infasta = infasta

        # Fickett TESTCODE 数据 (NAR 10(17) 5303-531)
        self.position_prob = {
            'A': [0.94, 0.68, 0.84, 0.93, 0.58, 0.68, 0.45, 0.34, 0.20, 0.22],
            'C': [0.80, 0.70, 0.70, 0.81, 0.66, 0.48, 0.51, 0.33, 0.30, 0.23],
            'G': [0.90, 0.88, 0.74, 0.64, 0.53, 0.48, 0.27, 0.16, 0.08, 0.08],
            'T': [0.97, 0.97, 0.91, 0.68, 0.69, 0.44, 0.54, 0.20, 0.09, 0.09]
        }
        self.position_weight = {'A': 0.26, 'C': 0.18, 'G': 0.31, 'T': 0.33}
        self.position_para = [1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 0.0]

        self.content_prob = {
            'A': [0.28, 0.49, 0.44, 0.55, 0.62, 0.49, 0.67, 0.65, 0.81, 0.21],
            'C': [0.82, 0.64, 0.51, 0.64, 0.59, 0.59, 0.43, 0.44, 0.39, 0.31],
            'G': [0.40, 0.54, 0.47, 0.64, 0.64, 0.73, 0.41, 0.41, 0.33, 0.29],
            'T': [0.28, 0.24, 0.39, 0.40, 0.55, 0.75, 0.56, 0.69, 0.51, 0.58]
        }
        self.content_weight = {'A': 0.11, 'C': 0.12, 'G': 0.15, 'T': 0.14}
        self.content_para = [0.33, 0.31, 0.29, 0.27, 0.25, 0.23, 0.21, 0.17, 0]

    def look_up_position_prob(self, value, base):
        """根据值和碱基查找位置概率"""
        if value < 0:
            return 0.0
        for idx, val in enumerate(self.position_para):
            if value >= val:
                return self.position_prob[base][idx] * self.position_weight[base]
        return 0.0

    def look_up_content_prob(self, value, base):
        """根据值和碱基查找含量概率"""
        if value < 0:
            return 0.0
        for idx, val in enumerate(self.content_para):
            if value >= val:
                return self.content_prob[base][idx] * self.content_weight[base]
        return 0.0

    def fickett_value(self, dna):
        """计算 Fickett 得分，输入为 DNA 序列"""
        dna = str(dna).upper().replace('U', 'T')  # 提前处理序列
        if len(dna) < 2:
            return 0.0

        # 计算含量 (Composition)
        total_base = len(dna)
        contents = {
            'A': dna.count('A') / total_base,
            'C': dna.count('C') / total_base,
            'G': dna.count('G') / total_base,
            'T': dna.count('T') / total_base
        }

        # 计算位置 (Position)
        phase_counts = [
            {'A': 0, 'C': 0, 'G': 0, 'T': 0},
            {'A': 0, 'C': 0, 'G': 0, 'T': 0},
            {'A': 0, 'C': 0, 'G': 0, 'T': 0}
        ]
        for i, base in enumerate(dna):
            phase_counts[i % 3][base] += 1

        positions = {
            base: max(phase_counts[0][base], phase_counts[1][base], phase_counts[2][base]) / 
                  (min(phase_counts[0][base], phase_counts[1][base], phase_counts[2][base]) + 1.0)
            for base in 'ACGT'
        }

        # 计算 Fickett 得分
        fickett_score = sum(self.look_up_content_prob(contents[base], base) for base in 'ACGT') + \
                        sum(self.look_up_position_prob(positions[base], base) for base in 'ACGT')

        return fickett_score

    def get_fickett(self):
        """处理 FASTA 文件并返回 polars.DataFrame"""
        # 一次性读取所有序列
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]

        # 批量计算 Fickett 得分
        fickett_scores = [self.fickett_value(seq) for _, seq in seq_data]

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": [seq_id for seq_id, _ in seq_data],
            "FickS: Fickett score": fickett_scores
        })

        return df

# 示例用法（注释掉）
# coder = Fickettcoder('test.fasta')
# df = coder.get_fickett()
# df.write_csv('fickett_scores.csv')