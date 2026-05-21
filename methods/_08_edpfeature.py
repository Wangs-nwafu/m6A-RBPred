#!/usr/bin/env python
"""Calculate Entropy Density Profile (EDP) features from RNA sequences"""

import Bio.SeqIO as Seq
import polars as pl
import numpy as np
from itertools import product

class EDPcoder:
    def __init__(self, infasta=None):
        self.infasta = infasta
        self._AA_list = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']
        self._DNA = ['A', 'C', 'G', 'T']
        self._codon_to_aa = {
            'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L', 'CTT': 'L', 'CTA': 'L', 'CTC': 'L', 'CTG': 'L',
            'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M', 'GTA': 'V', 'GTC': 'V', 'GTG': 'V', 'GTT': 'V',
            'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E', 'TCA': 'S', 'TCC': 'S', 'TCG': 'S', 'TCT': 'S',
            'CCA': 'P', 'CCC': 'P', 'CCG': 'P', 'CCT': 'P', 'ACA': 'T', 'ACG': 'T', 'ACT': 'T', 'ACC': 'T',
            'GCA': 'A', 'GCC': 'A', 'GCG': 'A', 'GCT': 'A', 'TAT': 'Y', 'TAC': 'Y', 'CAT': 'H', 'CAC': 'H',
            'CAA': 'Q', 'CAG': 'Q', 'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K', 'TGT': 'C', 'TGC': 'C',
            'TGG': 'W', 'CGA': 'R', 'CGC': 'R', 'CGG': 'R', 'CGT': 'R', 'AGT': 'S', 'AGC': 'S', 'AGA': 'R',
            'AGG': 'R', 'GGA': 'G', 'GGC': 'G', 'GGG': 'G', 'GGT': 'G', 'TAA': 'J', 'TAG': 'J', 'TGA': 'J'
        }

    def GetORF_UTR(self, seq):
        """提取最长 ORF 和 UTR"""
        seq = str(seq).upper().replace('U', 'T')
        STP = {0: [0], 1: [1], 2: [2]}
        AAnum = len(seq) // 3

        # 寻找终止密码子位置
        for i in range(3):
            for j in range(AAnum):
                codon = seq[i + 3 * j:i + 3 * (j + 1)]
                if codon in ['TAG', 'TAA', 'TGA']:
                    STP[i].append(i + 3 * j)

        # 寻找 ORF
        ORF = {}
        for i in range(3):
            for j in range(1, len(STP[i])):
                for k in range((STP[i][j] - STP[i][j - 1]) // 3):
                    start = STP[i][j - 1] + 3 * k
                    if seq[start:start + 3] == 'ATG':
                        ORF[start] = STP[i][j] + 3
                        break
            codonNum = (len(seq) - STP[i][-1]) // 3
            for k in range(codonNum):
                start = STP[i][-1] + 3 * k
                if seq[start:start + 3] == 'ATG':
                    ORF[start] = len(seq)
                    break

        if not ORF:
            return '', '', '', 0, 0
        start = min(ORF.keys())
        end = ORF[start]
        ORF_seq = seq[start:end]
        UTR5 = seq[:start] if start > 0 else ''
        UTR3 = seq[end:] if end < len(seq) else ''
        return ORF_seq, UTR5, UTR3, start, end

    def GetEDP(self, seq):
        """计算序列的 EDP 特征"""
        seq = str(seq).upper().replace('U', 'T')
        Codon = {aa: 1e-9 for aa in self._AA_list}
        sum_codon = 1e-9 * 20

        if len(seq) >= 3:
            num = len(seq) // 3
            for i in range(num):
                codon = seq[i * 3:(i + 1) * 3]
                aa = self._codon_to_aa.get(codon, 'Z')
                if aa != 'J':  # 跳过终止密码子
                    Codon[aa] += 1.0
                    sum_codon += 1.0

        H = -sum(v / sum_codon * np.log2(v / sum_codon) for v in Codon.values())
        return [Codon[aa] / sum_codon / H if H > 0 else 0.0 for aa in self._AA_list]

    def compute_features(self, seq):
        """一次性计算所有特征"""
        ORF, UTR5, UTR3, start, end = self.GetORF_UTR(seq)
        transcript_len = len(seq)
        orf_edp = self.GetEDP(ORF) if len(ORF) >= 6 else [0.0] * 20
        trans_edp = self.GetEDP(seq) if transcript_len >= 6 else [0.0] * 20
        return (orf_edp, trans_edp, transcript_len, len(UTR5), len(UTR3))

    def getEDP_orf(self):
        """返回 ORF 的 EDP 特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)
        features = [self.compute_features(seq) for seq in seqs]
        orf_edp = [f[0] for f in features]

        coname = [f"ORFE{aa}: Entropy density {aa} on ORF" for aa in self._AA_list]
        return pl.DataFrame({
            "seq_id": seq_ids,
            **{coname[i]: [row[i] for row in orf_edp] for i in range(len(coname))}
        })

    def getEDP(self):
        """返回全序列的 EDP 特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)
        features = [self.compute_features(seq) for seq in seqs]
        trans_edp = [f[1] for f in features]

        coname = [f"TraE{aa}: Entropy density {aa} on transcript" for aa in self._AA_list]
        return pl.DataFrame({
            "seq_id": seq_ids,
            **{coname[i]: [row[i] for row in trans_edp] for i in range(len(coname))}
        })

    def get_tran_len(self):
        """返回转录本长度"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)
        features = [self.compute_features(seq) for seq in seqs]
        trans_len = [f[2] for f in features]

        return pl.DataFrame({
            "seq_id": seq_ids,
            "TrLen: Transcript length": trans_len
        })

    def getUTR_len(self):
        """返回 UTR 长度"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)
        features = [self.compute_features(seq) for seq in seqs]
        utr5_len = [f[3] for f in features]
        utr3_len = [f[4] for f in features]

        return pl.DataFrame({
            "seq_id": seq_ids,
            "L5UTR: Length of 5 untranslated region": utr5_len,
            "L3UTR: Length of 3 untranslated region": utr3_len
        })

    def getUTR_cov(self):
        """返回 UTR 覆盖率"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)
        features = [self.compute_features(seq) for seq in seqs]
        trans_len = [f[2] for f in features]
        utr5_len = [f[3] for f in features]
        utr3_len = [f[4] for f in features]
        utr5_cov = [u5 / tl if tl > 0 else 0.0 for u5, tl in zip(utr5_len, trans_len)]
        utr3_cov = [u3 / tl if tl > 0 else 0.0 for u3, tl in zip(utr3_len, trans_len)]

        return pl.DataFrame({
            "seq_id": seq_ids,
            "C5UTR: Coverage of 5 untranslated region": utr5_cov,
            "C3UTR: Coverage of 3 untranslated region": utr3_cov
        })

# 示例用法（注释掉）
# coder = EDPcoder('test.fasta')
# df = coder.getEDP_orf()
# df.write_csv('edp_orf.csv')