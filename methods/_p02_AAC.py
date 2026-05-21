# -*- coding: utf-8 -*-
"""
theme: one_hot
author: xiaweiqi
data: 2020.11.03
"""

from Bio import SeqIO
import polars as pl

# 氨基酸字母表
AALetter = ["A", "R", "N", "D", "C", "E", "Q", "G", "H", "I", "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"]

def calculate_aa_composition(protein_sequence):
    """计算氨基酸组成比例"""
    length = len(protein_sequence)
    if length == 0:  # 防止除零错误
        return {aa: 0.0 for aa in AALetter}
    return {aa: round(protein_sequence.count(aa) / length * 100, 3) for aa in AALetter}

def process_fasta(filepath):
    """处理 FASTA 文件并返回 polars.DataFrame"""
    # 一次性读取所有序列
    seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(filepath, 'fasta')]
    seq_ids, sequences = zip(*seq_data)

    # 批量计算氨基酸组成
    results = [calculate_aa_composition(seq) for seq in sequences]
    
    # 构造列名
    aa_columns = [f"Amino acid {aa}" for aa in AALetter]
    
    # 创建 polars.DataFrame
    data_dict = {"seq_id": seq_ids}
    for aa, col_name in zip(AALetter, aa_columns):
        data_dict[col_name] = [r[aa] for r in results]
    
    df_cod = pl.DataFrame(data_dict)
    
    return df_cod