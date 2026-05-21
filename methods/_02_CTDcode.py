#!/usr/bin/env python
import Bio.SeqIO as Seq
import numpy as np
import polars as pl

class CTDcoder:
    """Generates CTD counts for a fasta file"""
    def __init__(self, infasta):
        self.infasta = infasta

    def CTD(self, seq):
        """计算单条序列的 CTD 特征"""
        seq = str(seq).upper().replace('U', 'T')  # 提前处理序列
        n = float(len(seq))

        # Composition: A, T, G, C 的比例
        counts = {'A': 0, 'T': 0, 'G': 0, 'C': 0}
        for base in seq:
            if base in counts:
                counts[base] += 1
        comp = {base: counts[base] / n for base in counts}

        # Transition: 两核苷酸之间的转换
        transitions = {'AT': 0, 'AG': 0, 'AC': 0, 'TG': 0, 'TC': 0, 'GC': 0}
        for i in range(len(seq) - 1):
            pair = seq[i:i+2]
            if pair in transitions:
                transitions[pair] += 1
            elif pair[::-1] in transitions:  # 检查反向对（如 TA -> AT）
                transitions[pair[::-1]] += 1
        trans = {key: val / (n - 1) for key, val in transitions.items()} if n > 1 else transitions

        # Distribution: A, T, G, C 的分布位置
        dist = {}
        for base in 'ATGC':
            positions = [i + 1 for i, b in enumerate(seq) if b == base]
            num = counts[base]
            dist[base] = [0.0] * 5 if num == 0 else [
                positions[0] / n if num >= 1 else 0.0,
                positions[int(round(num / 4.0)) - 1] / n if num >= 4 else 0.0,
                positions[int(round(num / 2.0)) - 1] / n if num >= 2 else 0.0,
                positions[int(round(num * 3 / 4.0)) - 1] / n if num >= 4 else 0.0,
                positions[-1] / n if num >= 1 else 0.0
            ]

        # 返回所有特征
        return (
            comp['A'], comp['T'], comp['G'], comp['C'],
            trans['AT'], trans['AG'], trans['AC'], trans['TG'], trans['TC'], trans['GC'],
            dist['A'][0], dist['A'][1], dist['A'][2], dist['A'][3], dist['A'][4],
            dist['T'][0], dist['T'][1], dist['T'][2], dist['T'][3], dist['T'][4],
            dist['G'][0], dist['G'][1], dist['G'][2], dist['G'][3], dist['G'][4],
            dist['C'][0], dist['C'][1], dist['C'][2], dist['C'][3], dist['C'][4]
        )

    def get_ctd(self):
        """处理 FASTA 文件并返回 polars.DataFrame"""
        # 定义特征名称
        feaname = [
            'ComRA: Composition of A', 'ComRT: Composition of T', 'ComRG: Composition of G', 'ComRC: Composition of C',
            'TraAT: Transition between A and T', 'TraAG: Transition between A and G', 'TraAC: Transition between A and C',
            'TraTG: Transition between T and G', 'TraTC: Transition between T and C', 'TraGC: Transition between G and C',
            'DPRA0: Distribution of 0.00A', 'DPRA1: Distribution of 0.25A', 'DPRA2: Distribution of 0.50A',
            'DPRA3: Distribution of 0.75A', 'DPRA4: Distribution of 1.00A',
            'DPRT0: Distribution of 0.00T', 'DPRT1: Distribution of 0.25T', 'DPRT2: Distribution of 0.50T',
            'DPRT3: Distribution of 0.75T', 'DPRT4: Distribution of 1.00T',
            'DPRG0: Distribution of 0.00G', 'DPRG1: Distribution of 0.25G', 'DPRG2: Distribution of 0.50G',
            'DPRG3: Distribution of 0.75G', 'DPRG4: Distribution of 1.00G',
            'DPRC0: Distribution of 0.00C', 'DPRC1: Distribution of 0.25C', 'DPRC2: Distribution of 0.50C',
            'DPRC3: Distribution of 0.75C', 'DPRC4: Distribution of 1.00C'
        ]

        # 一次性读取所有序列
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]

        # 批量计算特征
        features = [self.CTD(seq) for _, seq in seq_data]

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": [seq_id for seq_id, _ in seq_data],
            **{feaname[i]: [f[i] for f in features] for i in range(len(feaname))}
        })

        return df

# 示例用法（注释掉）
# textPath = 'RPI1807_rna_seq.fa'
# ctd = CTDcoder(textPath).get_ctd()
# ctd.write_csv('ctd_features.csv')