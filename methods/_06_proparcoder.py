#!/usr/bin/env python
"""Extract ORF from RNA sequences and compute protein parameters"""

import re
from Bio.Seq import Seq
from Bio.SeqUtils import ProtParam
import Bio.SeqIO as SeqIO
import polars as pl
import numpy as np

class ExtractORF:
    """Extract the most probable ORF from a DNA/RNA sequence
    Source: Modified from CPAT 1.2.1 (https://sourceforge.net/projects/rna-cpat/files/v1.2.1/)
    """
    def __init__(self, seq):
        self.seq = str(seq).upper().replace('U', 'T')  # 提前处理序列
        self.result = (0, 0, 0, 0)  # (integrity, start, end, length)
        self.longest = 0

    def codons(self, frame):
        """生成指定帧的密码子及其位置"""
        start_coord = frame
        while start_coord + 3 <= len(self.seq):
            yield (self.seq[start_coord:start_coord + 3], start_coord)
            start_coord += 3

    def longest_orf_in_seq(self, frame_number, start_codons, stop_codons):
        """在指定帧中寻找最长 ORF"""
        codon_posi = self.codons(frame_number)
        for codon, index in codon_posi:
            if codon in start_codons and codon not in stop_codons:
                ORF_start = index
                end = False
                while True:
                    try:
                        codon, index = next(codon_posi)
                    except StopIteration:
                        end = True
                        integrity = -1
                    if codon in stop_codons:
                        integrity = 1
                        end = True
                    if end:
                        ORF_end = index + 3
                        ORF_Length = ORF_end - ORF_start
                        if ORF_Length > self.longest or (ORF_Length == self.longest and ORF_start < self.result[1]):
                            self.longest = ORF_Length
                            self.result = (integrity, ORF_start, ORF_end, ORF_Length)
                        break

    def longest_ORF(self, start=['ATG'], stop=['TAA', 'TAG', 'TGA']):
        """返回最长 ORF 的长度、完整性和序列"""
        for frame in range(3):
            self.longest_orf_in_seq(frame, start, stop)
        orf_seq = self.seq[self.result[1]:self.result[2]]
        return self.result[3], self.result[0], orf_seq

class ProtPar:
    """Calculate protein parameters from translated RNA sequences"""
    def __init__(self, infasta=None):
        self.infasta = infasta

    def mRNA_translate(self, mRNA):
        """翻译 RNA 序列为蛋白质序列"""
        return str(Seq(mRNA).translate())

    def protein_param(self, seqprot):
        """计算蛋白质参数"""
        # 移除模糊氨基酸 (X, B, Z, J) 和终止符 (*)
        seq_clean = re.sub(r'[XBZJ*]', '', seqprot)
        if not seq_clean:
            return 0.0, 0.0, 0.0, 0.0  # 空序列返回默认值
        protparam_obj = ProtParam.ProteinAnalysis(seq_clean)
        return (
            protparam_obj.instability_index(),
            protparam_obj.isoelectric_point(),
            protparam_obj.gravy(),
            protparam_obj.molecular_weight()
        )

    def param(self, seq):
        """从 RNA 序列提取 ORF 并计算蛋白质参数"""
        CDS_size, CDS_integrity, seqCDS = ExtractORF(seq).longest_ORF()
        seqprot = self.mRNA_translate(seqCDS)
        # 处理终止符
        if '*' in seqprot:
            nPos = seqprot.index('*')
            if nPos != len(seqprot) - 1:
                seqprot = seqprot[:nPos + 1]  # 保留第一个终止符之前的序列
        pep_len = len(seqprot.rstrip('*'))
        if pep_len == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        Instability, PI, Gravy, Mw = self.protein_param(seqprot)
        pI_Mw = np.log10((Mw / PI) + 1) if PI > 0 else 0.0
        return Instability, PI, Gravy, Mw, pI_Mw

    def get_protper(self):
        """处理 FASTA 文件并返回所有蛋白质参数"""
        # 一次性读取所有序列
        seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算参数
        params = [self.param(seq) for seq in seqs]
        Instability, PI, Gravy, Mw, pI_Mw = zip(*params)

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            "ProII: Pseudo protein instability index": Instability,
            "ProPI: Pseudo protein isoelectric point": PI,
            "ProAH: Pseudo protein average hydropathy": Gravy,
            "ProMW: Pseudo protein molecular weight": Mw,
            "PPMFS: Pseudo protein PI-MW frame score": pI_Mw
        })

        return df

    # 保留单个参数方法（可选）
    def get_Instab(self):
        """返回不稳定性指数"""
        return self.get_protper().select(["seq_id", "ProII: Pseudo protein instability index"])

    def get_PI(self):
        """返回等电点"""
        return self.get_protper().select(["seq_id", "ProPI: Pseudo protein isoelectric point"])

    def get_Grav(self):
        """返回平均疏水性"""
        return self.get_protper().select(["seq_id", "ProAH: Pseudo protein average hydropathy"])

    def get_MW(self):
        """返回分子量"""
        return self.get_protper().select(["seq_id", "ProMW: Pseudo protein molecular weight"])

# 示例用法（注释掉）
# prot = ProtPar('test.fasta')
# df = prot.get_protper()
# df.write_csv('protein_params.csv')