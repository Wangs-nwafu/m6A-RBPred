
#!/usr/bin/env python
import sys
import argparse
from collections import defaultdict
from itertools import product
import numpy as np
import polars as pl
import Bio.SeqIO as Seq
from tqdm import tqdm
# from my_tqdm import my_tqdm
# from fasta_reader import Reader




list_new_featrures = ['SHDCA: Strong H-Bond donors composition of A','SHDAB: Strong H-Bond donors transition between A and B','SHDA0: Strong H-Bond donors distribution of 0.00A','SHDA1: Strong H-Bond donors distribution of 0.25A','SHDA2: Strong H-Bond donors distribution of 0.50A','SHDA3: Strong H-Bond donors distribution of 0.75A','SHDA4: Strong H-Bond donors distribution of 1.00A','MLFCA: Linear free energy composition of A','MLFCB: Linear free energy composition of B','MLFAB: Linear free energy transition between A and B','MLFA0: Linear free energy distribution of 0.00A','MLFA1: Linear free energy distribution of 0.25A','MLFA2: Linear free energy distribution of 0.50A','MLFA3: Linear free energy distribution of 0.75A','MLFA4: Linear free energy distribution of 1.00A','MLFB0: Linear free energy distribution of 0.00B','MLFB1: Linear free energy distribution of 0.25B','MLFB2: Linear free energy distribution of 0.50B','MLFB3: Linear free energy distribution of 0.75B','MLFB4: Linear free energy distribution of 1.00B','SHAAB: Strong H-Bond acceptors_3 transition between A and B','SHAAC: Strong H-Bond acceptors_3 transition between A and C','PHBAB: Potential Hydrogen Bonds_3 transition between A and B','PHBAC: Potential Hydrogen Bonds_3 transition between A and C','SHD: Strong H-Bond donors0','MLF: Linear free energy0','MLF: Linear free energy1','SHD: Strong H-Bond donors00','SHD: Strong H-Bond donors01','SHD: Strong H-Bond donors10','MLF: Linear free energy00','MLF: Linear free energy01','MLF: Linear free energy10','MLF: Linear free energy11','SHA: Strong H-Bond acceptors_301','SHA: Strong H-Bond acceptors_302','SHA: Strong H-Bond acceptors_310','SHA: Strong H-Bond acceptors_320','PHB: Potential Hydrogen Bonds_301','PHB: Potential Hydrogen Bonds_302','PHB: Potential Hydrogen Bonds_310','PHB: Potential Hydrogen Bonds_320','SHD: Strong H-Bond donors000','SHD: Strong H-Bond donors001','SHD: Strong H-Bond donors010','SHD: Strong H-Bond donors011','SHD: Strong H-Bond donors100','SHD: Strong H-Bond donors101','SHD: Strong H-Bond donors110','MLF: Linear free energy000','MLF: Linear free energy001','MLF: Linear free energy010','MLF: Linear free energy011','MLF: Linear free energy100','MLF: Linear free energy101','MLF: Linear free energy110','MLF: Linear free energy111','SHA: Strong H-Bond acceptors_3001','SHA: Strong H-Bond acceptors_3002','SHA: Strong H-Bond acceptors_3010','SHA: Strong H-Bond acceptors_3011','SHA: Strong H-Bond acceptors_3012','SHA: Strong H-Bond acceptors_3020','SHA: Strong H-Bond acceptors_3021','SHA: Strong H-Bond acceptors_3022','SHA: Strong H-Bond acceptors_3100','SHA: Strong H-Bond acceptors_3101','SHA: Strong H-Bond acceptors_3102','SHA: Strong H-Bond acceptors_3110','SHA: Strong H-Bond acceptors_3120','SHA: Strong H-Bond acceptors_3200','SHA: Strong H-Bond acceptors_3201','SHA: Strong H-Bond acceptors_3202','SHA: Strong H-Bond acceptors_3210','SHA: Strong H-Bond acceptors_3220','PHB: Potential Hydrogen Bonds_3001','PHB: Potential Hydrogen Bonds_3002','PHB: Potential Hydrogen Bonds_3010','PHB: Potential Hydrogen Bonds_3011','PHB: Potential Hydrogen Bonds_3012','PHB: Potential Hydrogen Bonds_3020','PHB: Potential Hydrogen Bonds_3021','PHB: Potential Hydrogen Bonds_3022','PHB: Potential Hydrogen Bonds_3100','PHB: Potential Hydrogen Bonds_3101','PHB: Potential Hydrogen Bonds_3102','PHB: Potential Hydrogen Bonds_3110','PHB: Potential Hydrogen Bonds_3120','PHB: Potential Hydrogen Bonds_3200','PHB: Potential Hydrogen Bonds_3201','PHB: Potential Hydrogen Bonds_3202','PHB: Potential Hydrogen Bonds_3210','PHB: Potential Hydrogen Bonds_3220','CNHCA: NH- count composition of A','CNHCB: NH- count composition of B','CNHAB: NH- count transition between A and B','CNHA0: NH- count distribution of 0.00A','CNHA1: NH- count distribution of 0.25A','CNHA2: NH- count distribution of 0.50A','CNHA3: NH- count distribution of 0.75A','CNHA4: NH- count distribution of 1.00A','CNHB0: NH- count distribution of 0.00B','CNHB1: NH- count distribution of 0.25B','CNHB2: NH- count distribution of 0.50B','CNHB3: NH- count distribution of 0.75B','CNHB4: NH- count distribution of 1.00B','CNH: NH- count0','CNH: NH- count1','CNH: NH- count00','CNH: NH- count01','CNH: NH- count10','CNH: NH- count11','CNH: NH- count000','CNH: NH- count001','CNH: NH- count010','CNH: NH- count011','CNH: NH- count100','CNH: NH- count101','CNH: NH- count110','CNH: NH- count111','MReCA: Molar refractivity composition of A','MReCB: Molar refractivity composition of B','MReAB: Molar refractivity transition between A and B','MReA0: Molar refractivity distribution of 0.00A','MReA1: Molar refractivity distribution of 0.25A','MReA2: Molar refractivity distribution of 0.50A','MReA3: Molar refractivity distribution of 0.75A','MReA4: Molar refractivity distribution of 1.00A','MReB0: Molar refractivity distribution of 0.00B','MReB1: Molar refractivity distribution of 0.25B','MReB2: Molar refractivity distribution of 0.50B','MReB3: Molar refractivity distribution of 0.75B','MReB4: Molar refractivity distribution of 1.00B','MRe: Molar refractivity0','MRe: Molar refractivity1','MRe: Molar refractivity00','MRe: Molar refractivity01','MRe: Molar refractivity10','MRe: Molar refractivity11','MRe: Molar refractivity000','MRe: Molar refractivity001','MRe: Molar refractivity010','MRe: Molar refractivity011','MRe: Molar refractivity100','MRe: Molar refractivity101','MRe: Molar refractivity110','MRe: Molar refractivity111','PSNCA: Primary or secondary nitrogens composition of A','PSNAB: Primary or secondary nitrogens transition between A and B','PSNA0: Primary or secondary nitrogens distribution of 0.00A','PSNA1: Primary or secondary nitrogens distribution of 0.25A','PSNA2: Primary or secondary nitrogens distribution of 0.50A','PSNA3: Primary or secondary nitrogens distribution of 0.75A','PSNA4: Primary or secondary nitrogens distribution of 1.00A','SLFAB: Sum of path lengths starting from oxygens_3 transition between A and B','SLFAC: Sum of path lengths starting from oxygens_3 transition between A and C','TPSAB: Topological polar surface area_3 transition between A and B','TPSAC: Topological polar surface area_3 transition between A and C','PSN: Primary or secondary nitrogens0','PSN: Primary or secondary nitrogens00','PSN: Primary or secondary nitrogens01','PSN: Primary or secondary nitrogens10','SLF: Sum of path lengths starting from oxygens_301','SLF: Sum of path lengths starting from oxygens_302','SLF: Sum of path lengths starting from oxygens_310','SLF: Sum of path lengths starting from oxygens_320','TPS: Topological polar surface area_301','TPS: Topological polar surface area_302','TPS: Topological polar surface area_310','TPS: Topological polar surface area_320','PSN: Primary or secondary nitrogens000','PSN: Primary or secondary nitrogens001','PSN: Primary or secondary nitrogens010','PSN: Primary or secondary nitrogens011','PSN: Primary or secondary nitrogens100','PSN: Primary or secondary nitrogens101','PSN: Primary or secondary nitrogens110','SLF: Sum of path lengths starting from oxygens_3001','SLF: Sum of path lengths starting from oxygens_3002','SLF: Sum of path lengths starting from oxygens_3010','SLF: Sum of path lengths starting from oxygens_3011','SLF: Sum of path lengths starting from oxygens_3012','SLF: Sum of path lengths starting from oxygens_3020','SLF: Sum of path lengths starting from oxygens_3021','SLF: Sum of path lengths starting from oxygens_3022','SLF: Sum of path lengths starting from oxygens_3100','SLF: Sum of path lengths starting from oxygens_3101','SLF: Sum of path lengths starting from oxygens_3102','SLF: Sum of path lengths starting from oxygens_3110','SLF: Sum of path lengths starting from oxygens_3120','SLF: Sum of path lengths starting from oxygens_3200','SLF: Sum of path lengths starting from oxygens_3201','SLF: Sum of path lengths starting from oxygens_3202','SLF: Sum of path lengths starting from oxygens_3210','SLF: Sum of path lengths starting from oxygens_3220','TPS: Topological polar surface area_3001','TPS: Topological polar surface area_3002','TPS: Topological polar surface area_3010','TPS: Topological polar surface area_3011','TPS: Topological polar surface area_3012','TPS: Topological polar surface area_3020','TPS: Topological polar surface area_3021','TPS: Topological polar surface area_3022','TPS: Topological polar surface area_3100','TPS: Topological polar surface area_3101','TPS: Topological polar surface area_3102','TPS: Topological polar surface area_3110','TPS: Topological polar surface area_3120','TPS: Topological polar surface area_3200','TPS: Topological polar surface area_3201','TPS: Topological polar surface area_3202','TPS: Topological polar surface area_3210','TPS: Topological polar surface area_3220','HPCCA: Gas-hexadecane PC composition of A','HPCAB: Gas-hexadecane PC transition between A and B','HPCA0: Gas-hexadecane PC distribution of 0.00A','HPCA1: Gas-hexadecane PC distribution of 0.25A','HPCA2: Gas-hexadecane PC distribution of 0.50A','HPCA3: Gas-hexadecane PC distribution of 0.75A','HPCA4: Gas-hexadecane PC distribution of 1.00A','HPCAB: Gas-hexadecane PC_3 transition between A and B','HPCAC: Gas-hexadecane PC_3 transition between A and C','HPC: Gas-hexadecane PC0','HPC: Gas-hexadecane PC00','HPC: Gas-hexadecane PC01','HPC: Gas-hexadecane PC10','HPC: Gas-hexadecane PC_301','HPC: Gas-hexadecane PC_302','HPC: Gas-hexadecane PC_310','HPC: Gas-hexadecane PC_320','HPC: Gas-hexadecane PC000','HPC: Gas-hexadecane PC001','HPC: Gas-hexadecane PC010','HPC: Gas-hexadecane PC011','HPC: Gas-hexadecane PC100','HPC: Gas-hexadecane PC101','HPC: Gas-hexadecane PC110','HPC: Gas-hexadecane PC_3001','HPC: Gas-hexadecane PC_3002','HPC: Gas-hexadecane PC_3010','HPC: Gas-hexadecane PC_3011','HPC: Gas-hexadecane PC_3012','HPC: Gas-hexadecane PC_3020','HPC: Gas-hexadecane PC_3021','HPC: Gas-hexadecane PC_3022','HPC: Gas-hexadecane PC_3100','HPC: Gas-hexadecane PC_3101','HPC: Gas-hexadecane PC_3102','HPC: Gas-hexadecane PC_3110','HPC: Gas-hexadecane PC_3120','HPC: Gas-hexadecane PC_3200','HPC: Gas-hexadecane PC_3201','HPC: Gas-hexadecane PC_3202','HPC: Gas-hexadecane PC_3210','HPC: Gas-hexadecane PC_3220','LFICA: Lipoaffinity index composition of A','LFIAB: Lipoaffinity index transition between A and B','LFIA0: Lipoaffinity index distribution of 0.00A','LFIA1: Lipoaffinity index distribution of 0.25A','LFIA2: Lipoaffinity index distribution of 0.50A','LFIA3: Lipoaffinity index distribution of 0.75A','LFIA4: Lipoaffinity index distribution of 1.00A','LFIAB: Lipoaffinity index_3 transition between A and B','LFIAC: Lipoaffinity index_3 transition between A and C','LFI: Lipoaffinity index0','LFI: Lipoaffinity index00','LFI: Lipoaffinity index01','LFI: Lipoaffinity index10','LFI: Lipoaffinity index_301','LFI: Lipoaffinity index_302','LFI: Lipoaffinity index_310','LFI: Lipoaffinity index_320','LFI: Lipoaffinity index000','LFI: Lipoaffinity index001','LFI: Lipoaffinity index010','LFI: Lipoaffinity index011','LFI: Lipoaffinity index100','LFI: Lipoaffinity index101','LFI: Lipoaffinity index110','LFI: Lipoaffinity index_3001','LFI: Lipoaffinity index_3002','LFI: Lipoaffinity index_3010','LFI: Lipoaffinity index_3011','LFI: Lipoaffinity index_3012','LFI: Lipoaffinity index_3020','LFI: Lipoaffinity index_3021','LFI: Lipoaffinity index_3022','LFI: Lipoaffinity index_3100','LFI: Lipoaffinity index_3101','LFI: Lipoaffinity index_3102','LFI: Lipoaffinity index_3110','LFI: Lipoaffinity index_3120','LFI: Lipoaffinity index_3200','LFI: Lipoaffinity index_3201','LFI: Lipoaffinity index_3202','LFI: Lipoaffinity index_3210','LFI: Lipoaffinity index_3220']

#############################################################################
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 12 11:16:50 2016

@author: jessime

A couple of functions for autodetecting if code is being run in the notebook.
The appropriate tqdm progressbar will be returned.
"""


class BasicCounter:
    """Generates overlapping k-mer counts for a FASTA file using ACGT encoding."""
    def __init__(self, infasta=None, k=6, binary=True, mean=False, std=False, leave=True, silent=False, label=False):
        self.infasta = infasta
        self.k = k
        self.binary = binary
        self.mean = mean if not isinstance(mean, str) else np.load(mean)
        self.std = std if not isinstance(std, str) else np.load(std)
        self.leave = leave
        self.silent = silent
        self.label = label
        self.kmers = [''.join(i) for i in product('AGTC', repeat=k)]
        self.map = {k: i for k, i in zip(self.kmers, range(4 ** k))}

    def _progress(self, seqs):
        """返回带进度条的序列迭代器（或无进度条）"""
        if self.silent:
            return seqs
        return tqdm(seqs, desc=f"K-mer (k={self.k})", leave=self.leave)

    def occurrences(self, seq):
        """计算单条序列的 k-mer 计数，按千碱基标准化"""
        counts = np.zeros(4 ** self.k, dtype=np.float32)
        length = len(seq)
        if length < self.k:
            return counts
        increment = 1000 / length
        for c in range(length - self.k + 1):
            kmer = seq[c:c + self.k]
            if kmer in self.map:
                counts[self.map[kmer]] += increment
        return counts

    def center(self, data):
        """按列均值中心化"""
        if self.mean is True:
            self.mean = np.mean(data, axis=0)
        return data - self.mean

    def standardize(self, data):
        """按列标准化（标准差归一化）"""
        if self.std is True:
            self.std = np.std(data, axis=0)
        return data / self.std

    def get_counts(self):
        """生成 k-mer 计数并返回 polars.DataFrame"""
        seq_data = [(seq.id, str(seq.seq).upper().replace('U', 'T')) 
                    for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算 k-mer 计数
        counts = np.array([self.occurrences(seq) for seq in self._progress(seqs)])

        # 均值中心化和标准化（可选）
        if self.mean is not False:
            counts = self.center(counts)
        if self.std is not False:
            counts = self.standardize(counts)

        # 定义列名
        if self.k == 3:
            column_names = [
                'KMAAA: Transcript k-mer AAA content', 'KMAAG: Transcript k-mer AAG content', 
                'KMAAT: Transcript k-mer AAT content', 'KMAAC: Transcript k-mer AAC content', 
                'KMAGA: Transcript k-mer AGA content', 'KMAGG: Transcript k-mer AGG content', 
                'KMAGT: Transcript k-mer AGT content', 'KMAGC: Transcript k-mer AGC content', 
                'KMATA: Transcript k-mer ATA content', 'KMATG: Transcript k-mer ATG content', 
                'KMATT: Transcript k-mer ATT content', 'KMATC: Transcript k-mer ATC content', 
                'KMACA: Transcript k-mer ACA content', 'KMACG: Transcript k-mer ACG content', 
                'KMACT: Transcript k-mer ACT content', 'KMACC: Transcript k-mer ACC content', 
                'KMGAA: Transcript k-mer GAA content', 'KMGAG: Transcript k-mer GAG content', 
                'KMGAT: Transcript k-mer GAT content', 'KMGAC: Transcript k-mer GAC content', 
                'KMGGA: Transcript k-mer GGA content', 'KMGGG: Transcript k-mer GGG content', 
                'KMGGT: Transcript k-mer GGT content', 'KMGGC: Transcript k-mer GGC content', 
                'KMGTA: Transcript k-mer GTA content', 'KMGTG: Transcript k-mer GTG content', 
                'KMGTT: Transcript k-mer GTT content', 'KMGTC: Transcript k-mer GTC content', 
                'KMGCA: Transcript k-mer GCA content', 'KMGCG: Transcript k-mer GCG content', 
                'KMGCT: Transcript k-mer GCT content', 'KMGCC: Transcript k-mer GCC content', 
                'KMTAA: Transcript k-mer TAA content', 'KMTAG: Transcript k-mer TAG content', 
                'KMTAT: Transcript k-mer TAT content', 'KMTAC: Transcript k-mer TAC content', 
                'KMTGA: Transcript k-mer TGA content', 'KMTGG: Transcript k-mer TGG content', 
                'KMTGT: Transcript k-mer TGT content', 'KMTGC: Transcript k-mer TGC content', 
                'KMTTA: Transcript k-mer TTA content', 'KMTTG: Transcript k-mer TTG content', 
                'KMTTT: Transcript k-mer TTT content', 'KMTTC: Transcript k-mer TTC content', 
                'KMTCA: Transcript k-mer TCA content', 'KMTCG: Transcript k-mer TCG content', 
                'KMTCT: Transcript k-mer TCT content', 'KMTCC: Transcript k-mer TCC content', 
                'KMCAA: Transcript k-mer CAA content', 'KMCAG: Transcript k-mer CAG content', 
                'KMCAT: Transcript k-mer CAT content', 'KMCAC: Transcript k-mer CAC content', 
                'KMCGA: Transcript k-mer CGA content', 'KMCGG: Transcript k-mer CGG content', 
                'KMCGT: Transcript k-mer CGT content', 'KMCGC: Transcript k-mer CGC content', 
                'KMCTA: Transcript k-mer CTA content', 'KMCTG: Transcript k-mer CTG content', 
                'KMCTT: Transcript k-mer CTT content', 'KMCTC: Transcript k-mer CTC content', 
                'KMCCA: Transcript k-mer CCA content', 'KMCCG: Transcript k-mer CCG content', 
                'KMCCT: Transcript k-mer CCT content', 'KMCCC: Transcript k-mer CCC content'
            ]
        else:
            column_names = self.kmers

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            **{column_names[i]: counts[:, i] for i in range(len(column_names))}
        })
        return df

class BasicCounter_2:
    """Generates overlapping k-mer counts with binary encoding (0/1)."""
    def __init__(self, infasta=None, k=6, binary=True, mean=False, std=False, 
                 leave=True, silent=False, label=False, encode=None):
        self.infasta = infasta
        self.k = k
        self.binary = binary
        self.mean = mean if not isinstance(mean, str) else np.load(mean)
        self.std = std if not isinstance(std, str) else np.load(std)
        self.leave = leave
        self.silent = silent
        self.label = label
        self.encode = encode or ['0000']  # 默认编码
        self.kmers = [''.join(i) for i in product('01', repeat=k)]
        self.map = {k: i for k, i in zip(self.kmers, range(2 ** k))}

    def _progress(self, seqs):
        """返回带进度条的序列迭代器（或无进度条）"""
        if self.silent:
            return seqs
        return tqdm(seqs, desc=f"K-mer (k={self.k}, encode={self.encode})", leave=self.leave)

    def occurrences(self, seq, encode):
        """计算单条序列的 k-mer 计数（二进制编码），按千碱基标准化"""
        counts = np.zeros(2 ** self.k, dtype=np.float32)
        seq01 = seq.replace('A', encode[0]).replace('C', encode[1]).replace('G', encode[2]).replace('T', encode[3])
        length = len(seq01)
        if length < self.k:
            return counts
        increment = 1000 / length
        for c in range(length - self.k + 1):
            kmer = seq01[c:c + self.k]
            if kmer in self.map:
                counts[self.map[kmer]] += increment
        return counts

    def center(self, data):
        """按列均值中心化"""
        if self.mean is True:
            self.mean = np.mean(data, axis=0)
        return data - self.mean

    def standardize(self, data):
        """按列标准化（标准差归一化）"""
        if self.std is True:
            self.std = np.std(data, axis=0)
        return data / self.std

    def get_counts(self):
        """生成 k-mer 计数并返回 polars.DataFrame（二进制编码）"""
        seq_data = [(seq.id, str(seq.seq).upper().replace('U', 'T')) 
                    for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算 k-mer 计数
        counts = np.array([self.occurrences(seq, encode) 
                          for encode in self.encode 
                          for seq in self._progress(seqs)]).reshape(len(seqs), len(self.encode) * 2 ** self.k)

        # 均值中心化和标准化（可选）
        if self.mean is not False:
            counts = self.center(counts)
        if self.std is not False:
            counts = self.standardize(counts)

        # 定义列名
        dictname = {
            '0010': 'Strong H-Bond donors', '0110': 'Linear free energy', '0101': 'Molar refractivity',
            '1000': 'Lipoaffinity index', '0100': 'Gas-hexadecane PC', '0011': 'NH- count',
            '0001': 'Primary or secondary nitrogens'
        }
        dictname_sh = {
            '0010': 'SHD', '0110': 'MLF', '0101': 'MRe', '1000': 'LFI', '0100': 'HPC', 
            '0011': 'CNH', '0001': 'PSN'
        }
        column_names = [f"{dictname_sh[encode]}: {dictname[encode]}{kmer}" 
                        for encode in self.encode for kmer in self.kmers]

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            **{column_names[i]: counts[:, i] for i in range(len(column_names))}
        })

        # 筛选特征（仅保留 list_new_featrures 中的列）
        new_feaname = [col for col in column_names if col in list_new_featrures]
        return df.select(["seq_id"] + new_feaname)

class BasicCounter_3:
    """Generates overlapping k-mer counts with ternary encoding (0/1/2)."""
    def __init__(self, infasta=None, k=6, binary=True, mean=False, std=False, 
                 leave=True, silent=False, label=False, encode=None):
        self.infasta = infasta
        self.k = k
        self.binary = binary
        self.mean = mean if not isinstance(mean, str) else np.load(mean)
        self.std = std if not isinstance(std, str) else np.load(std)
        self.leave = leave
        self.silent = silent
        self.label = label
        self.encode = encode or ['0000']  # 默认编码
        self.kmers = [''.join(i) for i in product('012', repeat=k)]
        self.map = {k: i for k, i in zip(self.kmers, range(3 ** k))}

    def _progress(self, seqs):
        """返回带进度条的序列迭代器（或无进度条）"""
        if self.silent:
            return seqs
        return tqdm(seqs, desc=f"K-mer (k={self.k}, encode={self.encode})", leave=self.leave)

    def occurrences(self, seq, encode):
        """计算单条序列的 k-mer 计数（三进制编码），按千碱基标准化"""
        counts = np.zeros(3 ** self.k, dtype=np.float32)
        seq012 = seq.replace('A', encode[0]).replace('C', encode[1]).replace('G', encode[2]).replace('T', encode[3])
        length = len(seq012)
        if length < self.k:
            return counts
        increment = 1000 / length
        for c in range(length - self.k + 1):
            kmer = seq012[c:c + self.k]
            if kmer in self.map:
                counts[self.map[kmer]] += increment
        return counts

    def center(self, data):
        """按列均值中心化"""
        if self.mean is True:
            self.mean = np.mean(data, axis=0)
        return data - self.mean

    def standardize(self, data):
        """按列标准化（标准差归一化）"""
        if self.std is True:
            self.std = np.std(data, axis=0)
        return data / self.std

    def get_counts(self):
        """生成 k-mer 计数并返回 polars.DataFrame（三进制编码）"""
        seq_data = [(seq.id, str(seq.seq).upper().replace('U', 'T')) 
                    for seq in Seq.parse(self.infasta, 'fasta')]
        seq_ids, seqs = zip(*seq_data)

        # 批量计算 k-mer 计数
        counts = np.array([self.occurrences(seq, encode) 
                          for encode in self.encode 
                          for seq in self._progress(seqs)]).reshape(len(seqs), len(self.encode) * 3 ** self.k)

        # 均值中心化和标准化（可选）
        if self.mean is not False:
            counts = self.center(counts)
        if self.std is not False:
            counts = self.standardize(counts)

        # 定义列名
        dictname = {
            '1020': 'Lipoaffinity index_3', '0102': 'Gas-hexadecane PC_3', 
            '1200': 'Strong H-Bond acceptors_3', '0120': 'Potential Hydrogen Bonds_3',
            '1002': 'Sum of path lengths starting from oxygens_3', '0021': 'Topological polar surface area_3'
        }
        dictname_sh = {
            '1020': 'LFI', '0102': 'HPC', '1200': 'SHA', '0120': 'PHB', '1002': 'SLF', '0021': 'TPS'
        }
        column_names = [f"{dictname_sh[encode]}: {dictname[encode]}{kmer}" 
                        for encode in self.encode for kmer in self.kmers]

        # 创建 polars.DataFrame
        df = pl.DataFrame({
            "seq_id": seq_ids,
            **{column_names[i]: counts[:, i] for i in range(len(column_names))}
        })

        # 筛选特征（仅保留 list_new_featrures 中的列）
        new_feaname = [col for col in column_names if col in list_new_featrures]
        return df.select(["seq_id"] + new_feaname)

# 示例用法（注释掉）
# counter = BasicCounter('test.fasta', k=3)
# df = counter.get_counts()
# df.write_csv('kmer_counts.csv')