#!/usr/bin/env python
"""Calculate CTD features for RNA sequences with binary or ternary encoding"""

import numpy as np
import polars as pl
from Bio import SeqIO
import Methods_all_16_methods as Methods_all_16_methods

class CTDcoderBase:
    """Base class for CTD feature calculation"""
    def __init__(self, infasta, ACGT_encode):
        self.infasta = infasta
        self.ACGT_encode = ACGT_encode

    def _encode_sequence(self, seq, encode):
        """将序列根据给定编码转换为数值序列"""
        seq = str(seq).upper().replace('U', 'T')
        return seq.replace('A', encode[0]).replace('C', encode[1]).replace('G', encode[2]).replace('T', encode[3])

    def _calculate_ctd(self, seq, encode, classes):
        """计算 CTD 特征（通用方法）"""
        seq_encoded = self._encode_sequence(seq, encode)
        n = float(len(seq_encoded))

        # Composition
        counts = [seq_encoded.count(str(i)) for i in range(len(classes))]
        comp = [count / n for count in counts]

        # Transition
        trans = []
        for i in range(len(classes)):
            for j in range(i + 1, len(classes)):
                trans.append((seq_encoded.count(f'{i}{j}') + seq_encoded.count(f'{j}{i}')) / (n - 1) if n > 1 else 0.0)

        # Distribution
        dist = []
        for cls in range(len(classes)):
            positions = [i + 1 for i, c in enumerate(seq_encoded) if c == str(cls)]
            num = counts[cls]
            dist.extend([0.0] * 5 if num == 0 else [
                positions[0] / n if num >= 1 else 0.0,
                positions[int(round(num / 4.0)) - 1] / n if num >= 4 else 0.0,
                positions[int(round(num / 2.0)) - 1] / n if num >= 2 else 0.0,
                positions[int(round(num * 3 / 4.0)) - 1] / n if num >= 4 else 0.0,
                positions[-1] / n if num >= 1 else 0.0
            ])

        return comp + trans + dist

class CTDcoder(CTDcoderBase):
    """Binary CTD feature calculator (0/1 encoding)"""
    def __init__(self, infasta, ACGT_encode):
        super().__init__(infasta, ACGT_encode)
        self.classes = ['0', '1']
        self.dictname = {
            '0010': 'Strong H-Bond donors', '0110': 'Linear free energy', '0101': 'Molar refractivity',
            '1000': 'Lipoaffinity index', '0100': 'Gas-hexadecane PC', '0011': 'NH- count',
            '0001': 'Primary or secondary nitrogens'
        }
        self.dictname_sh = {
            '0010': 'SHD', '0110': 'MLF', '0101': 'MRe', '1000': 'LFI', '0100': 'HPC',
            '0011': 'CNH', '0001': 'PSN'
        }
        self.SEQ_sh = ['CA', 'CB', 'AB', 'A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1', 'B2', 'B3', 'B4']
        self.SEQ = {
            'CA': ' composition of A', 'CB': ' composition of B', 'AB': ' transition between A and B',
            'A0': ' distribution of 0.00A', 'A1': ' distribution of 0.25A', 'A2': ' distribution of 0.50A',
            'A3': ' distribution of 0.75A', 'A4': ' distribution of 1.00A', 'B0': ' distribution of 0.00B',
            'B1': ' distribution of 0.25B', 'B2': ' distribution of 0.50B', 'B3': ' distribution of 0.75B',
            'B4': ' distribution of 1.00B'
        }

    def get_ctd(self):
        """计算二分类 CTD 特征"""
        seq_data = [(seq.id, seq.seq) for seq in SeqIO.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        feaname = [f"{self.dictname_sh[encode]}{j}: {self.dictname[encode]}{self.SEQ[j]}" 
                   for encode in self.ACGT_encode for j in self.SEQ_sh]
        feature = np.array([self._calculate_ctd(seq, encode, self.classes) 
                           for seq in seqs for encode in self.ACGT_encode]).reshape(len(seq_ids), len(self.ACGT_encode) * 13)

        df = pl.DataFrame({
            "seq_id": seq_ids,
            **{feaname[i]: feature[:, i] for i in range(len(feaname))}
        })
        new_feaname = [col for col in feaname if col in Methods_all_16_methods.list_new_featrures]
        return df.select(["seq_id"] + new_feaname)

class CTDcoder_3class(CTDcoderBase):
    """Ternary CTD feature calculator (0/1/2 encoding)"""
    def __init__(self, infasta, ACGT_encode):
        super().__init__(infasta, ACGT_encode)
        self.classes = ['0', '1', '2']
        self.dictname = {
            '1020': 'Lipoaffinity index_3', '0102': 'Gas-hexadecane PC_3', '1200': 'Strong H-Bond acceptors_3',
            '0120': 'Potential Hydrogen Bonds_3', '1002': 'Sum of path lengths starting from oxygens_3',
            '0021': 'Topological polar surface area_3'
        }
        self.dictname_sh = {
            '1020': 'LFI', '0102': 'HPC', '1200': 'SHA', '0120': 'PHB', '1002': 'SLF', '0021': 'TPS'
        }
        self.SEQ_sh = ['CA', 'CB', 'CC', 'AB', 'AC', 'BC', 'A0', 'A1', 'A2', 'A3', 'A4', 
                       'B0', 'B1', 'B2', 'B3', 'B4', 'C0', 'C1', 'C2', 'C3', 'C4']
        self.SEQ = {
            'CA': ' composition of A', 'CB': ' composition of B', 'CC': ' composition of C',
            'AB': ' transition between A and B', 'AC': ' transition between A and C',
            'BC': ' transition between B and C', 'A0': ' distribution of 0.00A',
            'A1': ' distribution of 0.25A', 'A2': ' distribution of 0.50A', 'A3': ' distribution of 0.75A',
            'A4': ' distribution of 1.00A', 'B0': ' distribution of 0.00B', 'B1': ' distribution of 0.25B',
            'B2': ' distribution of 0.50B', 'B3': ' distribution of 0.75B', 'B4': ' distribution of 1.00B',
            'C0': ' distribution of 0.00C', 'C1': ' distribution of 0.25C', 'C2': ' distribution of 0.50C',
            'C3': ' distribution of 0.75C', 'C4': ' distribution of 1.00C'
        }

    def get_ctd(self):
        """计算三分类 CTD 特征"""
        seq_data = [(seq.id, seq.seq) for seq in SeqIO.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        feaname = [f"{self.dictname_sh[encode]}{j}: {self.dictname[encode]}{self.SEQ[j]}" 
                   for encode in self.ACGT_encode for j in self.SEQ_sh]
        feature = np.array([self._calculate_ctd(seq, encode, self.classes) 
                           for seq in seqs for encode in self.ACGT_encode]).reshape(len(seq_ids), len(self.ACGT_encode) * 21)

        df = pl.DataFrame({
            "seq_id": seq_ids,
            **{feaname[i]: feature[:, i] for i in range(len(feaname))}
        })
        new_feaname = [col for col in feaname if col in Methods_all_16_methods.list_new_featrures]
        return df.select(["seq_id"] + new_feaname)

# 示例用法（注释掉）
if __name__ == "__main__":
    textPath = 'RPI1807_rna_seq.fa'
    ACGT_encode_3 = ['0102']
    Partition_3 = CTDcoder_3class(textPath, ACGT_encode_3).get_ctd()
    Partition_3.write_csv('Partition.csv')