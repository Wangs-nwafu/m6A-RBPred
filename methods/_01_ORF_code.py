#!/usr/bin/env python
import os
import sys
current_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.append(current_dir)
sys.path.append("..")

import Bio.SeqIO as Seq
import numpy as np
import polars as pl

class ORF_count:
    def __init__(self, infasta=None):
        self.infasta = infasta
        self.start_codons = 'ATG'
        self.stop_codons = 'TAG,TAA,TGA'
        self.Coverage = 0

    def extract_feature_from_seq(self, seq, stt, stp):
        """提取序列的特征"""
        stt_coden = stt.strip().split(',')
        stp_coden = stp.strip().split(',')
        mRNA_seq = seq.upper()
        mRNA_size = len(mRNA_seq)
        tmp = ExtractORF(mRNA_seq)
        CDS_size, CDS_integrity, CDS_seq = tmp.longest_ORF(start=stt_coden, stop=stp_coden)
        return mRNA_size, CDS_size, CDS_integrity, CDS_seq

    def compute_orf_features(self, seq):
        """一次性计算所有 ORF 特征，避免重复计算"""
        seq = seq.replace('U', 'T')  # 提前替换 U 为 T
        mRNA_size, CDS_size, CDS_integrity, CDS_seq = self.extract_feature_from_seq(seq, self.start_codons, self.stop_codons)
        coverage = float(CDS_size) / mRNA_size if mRNA_size > 0 else 0
        
        # 计算框架得分
        ORF_length1, _ = self.get_orf(seq, self.start_codons, self.stop_codons)
        ORF_length2, _ = self.get_orf(seq[1:], self.start_codons, self.stop_codons)
        ORF_length3, _ = self.get_orf(seq[2:], self.start_codons, self.stop_codons)
        ORF_len = [len(ORF_length1), len(ORF_length2), len(ORF_length3)]
        frame_score = ((ORF_len[0] - ORF_len[1]) ** 2 + (ORF_len[0] - ORF_len[2]) ** 2 + 
                       (ORF_len[1] - ORF_len[2]) ** 2) / 2
        
        return CDS_size, coverage, CDS_integrity, frame_score

    def get_orf(self, seq, stt, stp):
        """获取 ORF 序列和完整性"""
        stt_coden = stt.strip().split(',')
        stp_coden = stp.strip().split(',')
        mRNA_seq = seq.upper()
        tmp = ExtractORF(mRNA_seq)
        CDS_size, CDS_integrity, CDS_seq = tmp.longest_ORF(start=stt_coden, stop=stp_coden)
        return CDS_seq, CDS_integrity

    def get_ORFcov(self):
        """返回 ORF 覆盖率特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        df_cod = pl.DataFrame({
            "seq_id": [seq_id for seq_id, _ in seq_data],
            "ORFCo: ORF coverage": [self.compute_orf_features(seq)[1] for _, seq in seq_data]
        })
        return df_cod

    def get_ORFleng(self):
        """返回 ORF 长度特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        df_cod = pl.DataFrame({
            "seq_id": [seq_id for seq_id, _ in seq_data],
            "LORFL: Longest ORF length": [self.compute_orf_features(seq)[0] for _, seq in seq_data]
        })
        return df_cod

    def get_ORFinte(self):
        """返回 ORF 完整性特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        df_cod = pl.DataFrame({
            "seq_id": [seq_id for seq_id, _ in seq_data],
            "ORFIn: ORF integrity": [self.compute_orf_features(seq)[2] for _, seq in seq_data]
        })
        return df_cod

    def get_ORF(self):
        """返回所有 ORF 特征"""
        seq_data = [(seq.id, str(seq.seq)) for seq in Seq.parse(self.infasta, 'fasta')]
        features = [self.compute_orf_features(seq) for _, seq in seq_data]
        df_cod = pl.DataFrame({
            "seq_id": [seq_id for seq_id, _ in seq_data],
            "LORFL: Longest ORF length": [f[0] for f in features],
            "ORFCo: ORF coverage": [f[1] for f in features],
            "ORFIn: ORF integrity": [f[2] for f in features],
            "ORFFS: ORF frame score": [f[3] for f in features]
        })
        return df_cod


class ExtractORF:
    def __init__(self, seq):
        self.seq = seq
        self.result = (0, 0, 0, 0)
        self.longest = 0

    def codons(self, frame):
        start_coord = frame
        while start_coord + 3 <= len(self.seq):
            yield (self.seq[start_coord:start_coord + 3], start_coord)
            start_coord += 3

    def longest_orf_in_seq(self, frame_number, start_codon, stop_codon):
        codon_posi = self.codons(frame_number)
        start_codons = start_codon
        stop_codons = stop_codon
        while True:
            try:
                codon, index = next(codon_posi)
            except StopIteration:
                break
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
                        if ORF_Length > self.longest:
                            self.longest = ORF_Length
                            self.result = (integrity, ORF_start, ORF_end, ORF_Length)
                        if ORF_Length == self.longest and ORF_start < self.result[1]:
                            self.result = (integrity, ORF_start, ORF_end, ORF_Length)
                        break

    def longest_ORF(self, start=['ATG'], stop=['TAA', 'TAG', 'TGA']):
        orf_seq = ""
        for frame in range(3):
            self.longest_orf_in_seq(frame, start, stop)
        orf_seq = self.seq[self.result[1]:self.result[2]]
        ORF_integrity = self.result[0]
        ORF_length = self.result[3]
        return ORF_length, ORF_integrity, orf_seq