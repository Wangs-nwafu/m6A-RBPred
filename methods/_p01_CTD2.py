#!/usr/bin/env python
# coding: utf-8

import string
import math
import copy
import numpy as np
from Bio import SeqIO
import polars as pl

# 氨基酸字母表
AALetter = ["A", "R", "N", "D", "C", "E", "Q", "G", "H", "I", "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"]

# 属性定义
_Hydrophobicity = {'1': 'RKEDQN', '2': 'GASTPHY', '3': 'CLVIMFW'}  # Polar, Neutral, Hydrophobic
_NormalizedVDWV = {'1': 'GASTPD', '2': 'NVEQIL', '3': 'MHKFRYW'}  # (0-2.78), (2.95-4.0), (4.03-8.08)
_Polarity = {'1': 'LIFWCMVY', '2': 'CPNVEQIL', '3': 'KMHFRYW'}  # (4.9-6.2), (8.0-9.2), (10.4-13.0)
_Charge = {'1': 'KR', '2': 'ANCQGHILMFPSTWYV', '3': 'DE'}  # Positive, Neutral, Negative
_SecondaryStr = {'1': 'EALMQKRH', '2': 'VIYCWFT', '3': 'GNPSD'}  # Helix, Strand, Coil
_SolventAccessibility = {'1': 'ALFCGIVW', '2': 'RKQEND', '3': 'MPSTHY'}  # Buried, Exposed, Intermediate
_Polarizability = {'1': 'GASDT', '2': 'CPNVEQIL', '3': 'KMHFRYW'}  # (0-0.108), (0.128-0.186), (0.219-0.409)
_SurfaceTension = {'1': 'GQDNAHR', '2': 'KTSEC', '3': 'ILMFPWYV'}  # 表面张力分组

_AATProperty = (_Hydrophobicity, _NormalizedVDWV, _Polarity, _Charge, _SecondaryStr, 
                _SolventAccessibility, _Polarizability, _SurfaceTension)

_AATPropertyName = ('_Hydrophobicity', '_vdW volume', '_Polarity', '_Electric charge', 
                    '_Secondary structure', '_Solvent accessibility', '_Polarizability', '_Surface tension')

# 特征名称映射
featurename_dict = {
    "_Composition of alanine": "_AACoA: Composition of alanine",
    "_Composition of cysteine": "_AACoC: Composition of cysteine",
    "_Composition of aspartic acid": "_AACoD: Composition of aspartic acid",
    "_Composition of glutamic acid": "_AACoE: Composition of glutamic acid",
    "_Composition of phenylalanine": "_AACoF: Composition of phenylalanine",
    "_Composition of glycine": "_AACoG: Composition of glycine",
    "_Composition of histidine": "_AACoH: Composition of histidine",
    "_Composition of isoleucine": "_AACoI: Composition of isoleucine",
    "_Composition of lysine": "_AACoK: Composition of lysine",
    "_Composition of leucine": "_AACoL: Composition of leucine",
    "_Composition of methionine": "_AACoM: Composition of methionine",
    "_Composition of asparagine": "_AACoN: Composition of asparagine",
    "_Composition of proline": "_AACoP: Composition of proline",
    "_Composition of glutamine": "_AACoQ: Composition of glutamine",
    "_Composition of arginine": "_AACoR: Composition of arginine",
    "_Composition of serine": "_AACoS: Composition of serine",
    "_Composition of threonine": "_AACoT: Composition of threonine",
    "_Composition of valine": "_AACoV: Composition of valine",
    "_Composition of tryptophan": "_AACoW: Composition of tryptophan",
    "_Composition of tyrosine": "_AACoY: Composition of tyrosine",
    "_Electric charge composition of A": "_CagCA: Electric charge composition of A",
    "_Electric charge composition of B": "_CagCB: Electric charge composition of B",
    "_Electric charge composition of C": "_CagCC: Electric charge composition of C",
    "_Electric charge transition between A and B": "_CgTAB: Electric charge transition between A and B",
    "_Electric charge transition between A and C": "_CgTAC: Electric charge transition between A and C",
    "_Electric charge transition between B and C": "_CgTBC: Electric charge transition between B and C",
    "_Electric charge distribution of 0.00A": "_CgDA0: Electric charge distribution of 0.00A",
    "_Electric charge distribution of 0.25A": "_CgDA1: Electric charge distribution of 0.25A",
    "_Electric charge distribution of 0.50A": "_CgDA2: Electric charge distribution of 0.50A",
    "_Electric charge distribution of 0.75A": "_CgDA3: Electric charge distribution of 0.75A",
    "_Electric charge distribution of 1.00A": "_CgDA4: Electric charge distribution of 1.00A",
    "_Electric charge distribution of 0.00B": "_CgDB0: Electric charge distribution of 0.00B",
    "_Electric charge distribution of 0.25B": "_CgDB1: Electric charge distribution of 0.25B",
    "_Electric charge distribution of 0.50B": "_CgDB2: Electric charge distribution of 0.50B",
    "_Electric charge distribution of 0.75B": "_CgDB3: Electric charge distribution of 0.75B",
    "_Electric charge distribution of 1.00B": "_CgDB4: Electric charge distribution of 1.00B",
    "_Electric charge distribution of 0.00C": "_CgDC0: Electric charge distribution of 0.00C",
    "_Electric charge distribution of 0.25C": "_CgDC1: Electric charge distribution of 0.25C",
    "_Electric charge distribution of 0.50C": "_CgDC2: Electric charge distribution of 0.50C",
    "_Electric charge distribution of 0.75C": "_CgDC3: Electric charge distribution of 0.75C",
    "_Electric charge distribution of 1.00C": "_CgDC4: Electric charge distribution of 1.00C",
    "_Hydrophobicity composition of A": "_HydCA: Hydrophobicity composition of A",
    "_Hydrophobicity composition of B": "_HydCB: Hydrophobicity composition of B",
    "_Hydrophobicity composition of C": "_HydCC: Hydrophobicity composition of C",
    "_Hydrophobicity transition between A and B": "_HyTAB: Hydrophobicity transition between A and B",
    "_Hydrophobicity transition between A and C": "_HyTAC: Hydrophobicity transition between A and C",
    "_Hydrophobicity transition between B and C": "_HyTBC: Hydrophobicity transition between B and C",
    "_Hydrophobicity distribution of 0.00A": "_HyDA0: Hydrophobicity distribution of 0.00A",
    "_Hydrophobicity distribution of 0.25A": "_HyDA1: Hydrophobicity distribution of 0.25A",
    "_Hydrophobicity distribution of 0.50A": "_HyDA2: Hydrophobicity distribution of 0.50A",
    "_Hydrophobicity distribution of 0.75A": "_HyDA3: Hydrophobicity distribution of 0.75A",
    "_Hydrophobicity distribution of 1.00A": "_HyDA4: Hydrophobicity distribution of 1.00A",
    "_Hydrophobicity distribution of 0.00B": "_HyDB0: Hydrophobicity distribution of 0.00B",
    "_Hydrophobicity distribution of 0.25B": "_HyDB1: Hydrophobicity distribution of 0.25B",
    "_Hydrophobicity distribution of 0.50B": "_HyDB2: Hydrophobicity distribution of 0.50B",
    "_Hydrophobicity distribution of 0.75B": "_HyDB3: Hydrophobicity distribution of 0.75B",
    "_Hydrophobicity distribution of 1.00B": "_HyDB4: Hydrophobicity distribution of 1.00B",
    "_Hydrophobicity distribution of 0.00C": "_HyDC0: Hydrophobicity distribution of 0.00C",
    "_Hydrophobicity distribution of 0.25C": "_HyDC1: Hydrophobicity distribution of 0.25C",
    "_Hydrophobicity distribution of 0.50C": "_HyDC2: Hydrophobicity distribution of 0.50C",
    "_Hydrophobicity distribution of 0.75C": "_HyDC3: Hydrophobicity distribution of 0.75C",
    "_Hydrophobicity distribution of 1.00C": "_HyDC4: Hydrophobicity distribution of 1.00C",
    "_Polarity composition of A": "_PorCA: Polarity composition of A",
    "_Polarity composition of B": "_PorCB: Polarity composition of B",
    "_Polarity composition of C": "_PorCC: Polarity composition of C",
    "_Polarity transition between A and B": "_PrTAB: Polarity transition between A and B",
    "_Polarity transition between A and C": "_PrTAC: Polarity transition between A and C",
    "_Polarity transition between B and C": "_PrTBC: Polarity transition between B and C",
    "_Polarity distribution of 0.00A": "_PrDA0: Polarity distribution of 0.00A",
    "_Polarity distribution of 0.25A": "_PrDA1: Polarity distribution of 0.25A",
    "_Polarity distribution of 0.50A": "_PrDA2: Polarity distribution of 0.50A",
    "_Polarity distribution of 0.75A": "_PrDA3: Polarity distribution of 0.75A",
    "_Polarity distribution of 1.00A": "_PrDA4: Polarity distribution of 1.00A",
    "_Polarity distribution of 0.00B": "_PrDB0: Polarity distribution of 0.00B",
    "_Polarity distribution of 0.25B": "_PrDB1: Polarity distribution of 0.25B",
    "_Polarity distribution of 0.50B": "_PrDB2: Polarity distribution of 0.50B",
    "_Polarity distribution of 0.75B": "_PrDB3: Polarity distribution of 0.75B",
    "_Polarity distribution of 1.00B": "_PrDB4: Polarity distribution of 1.00B",
    "_Polarity distribution of 0.00C": "_PrDC0: Polarity distribution of 0.00C",
    "_Polarity distribution of 0.25C": "_PrDC1: Polarity distribution of 0.25C",
    "_Polarity distribution of 0.50C": "_PrDC2: Polarity distribution of 0.50C",
    "_Polarity distribution of 0.75C": "_PrDC3: Polarity distribution of 0.75C",
    "_Polarity distribution of 1.00C": "_PrDC4: Polarity distribution of 1.00C",
    "_Polarizability composition of A": "_PozCA: Polarizability composition of A",
    "_Polarizability composition of B": "_PozCB: Polarizability composition of B",
    "_Polarizability composition of C": "_PozCC: Polarizability composition of C",
    "_Polarizability transition between A and B": "_PzTAB: Polarizability transition between A and B",
    "_Polarizability transition between A and C": "_PzTAC: Polarizability transition between A and C",
    "_Polarizability transition between B and C": "_PzTBC: Polarizability transition between B and C",
    "_Polarizability distribution of 0.00A": "_PzDA0: Polarizability distribution of 0.00A",
    "_Polarizability distribution of 0.25A": "_PzDA1: Polarizability distribution of 0.25A",
    "_Polarizability distribution of 0.50A": "_PzDA2: Polarizability distribution of 0.50A",
    "_Polarizability distribution of 0.75A": "_PzDA3: Polarizability distribution of 0.75A",
    "_Polarizability distribution of 1.00A": "_PzDA4: Polarizability distribution of 1.00A",
    "_Polarizability distribution of 0.00B": "_PzDB0: Polarizability distribution of 0.00B",
    "_Polarizability distribution of 0.25B": "_PzDB1: Polarizability distribution of 0.25B",
    "_Polarizability distribution of 0.50B": "_PzDB2: Polarizability distribution of 0.50B",
    "_Polarizability distribution of 0.75B": "_PzDB3: Polarizability distribution of 0.75B",
    "_Polarizability distribution of 1.00B": "_PzDB4: Polarizability distribution of 1.00B",
    "_Polarizability distribution of 0.00C": "_PzDC0: Polarizability distribution of 0.00C",
    "_Polarizability distribution of 0.25C": "_PzDC1: Polarizability distribution of 0.25C",
    "_Polarizability distribution of 0.50C": "_PzDC2: Polarizability distribution of 0.50C",
    "_Polarizability distribution of 0.75C": "_PzDC3: Polarizability distribution of 0.75C",
    "_Polarizability distribution of 1.00C": "_PzDC4: Polarizability distribution of 1.00C",
    "_Solvent accessibility composition of A": "_SoACA: Solvent accessibility composition of A",
    "_Solvent accessibility composition of B": "_SoACB: Solvent accessibility composition of B",
    "_Solvent accessibility composition of C": "_SoACC: Solvent accessibility composition of C",
    "_Solvent accessibility transition between A and B": "_SATAB: Solvent accessibility transition between A and B",
    "_Solvent accessibility transition between A and C": "_SATAC: Solvent accessibility transition between A and C",
    "_Solvent accessibility transition between B and C": "_SATBC: Solvent accessibility transition between B and C",
    "_Solvent accessibility distribution of 0.00A": "_SADA0: Solvent accessibility distribution of 0.00A",
    "_Solvent accessibility distribution of 0.25A": "_SADA1: Solvent accessibility distribution of 0.25A",
    "_Solvent accessibility distribution of 0.50A": "_SADA2: Solvent accessibility distribution of 0.50A",
    "_Solvent accessibility distribution of 0.75A": "_SADA3: Solvent accessibility distribution of 0.75A",
    "_Solvent accessibility distribution of 1.00A": "_SADA4: Solvent accessibility distribution of 1.00A",
    "_Solvent accessibility distribution of 0.00B": "_SADB0: Solvent accessibility distribution of 0.00B",
    "_Solvent accessibility distribution of 0.25B": "_SADB1: Solvent accessibility distribution of 0.25B",
    "_Solvent accessibility distribution of 0.50B": "_SADB2: Solvent accessibility distribution of 0.50B",
    "_Solvent accessibility distribution of 0.75B": "_SADB3: Solvent accessibility distribution of 0.75B",
    "_Solvent accessibility distribution of 1.00B": "_SADB4: Solvent accessibility distribution of 1.00B",
    "_Solvent accessibility distribution of 0.00C": "_SADC0: Solvent accessibility distribution of 0.00C",
    "_Solvent accessibility distribution of 0.25C": "_SADC1: Solvent accessibility distribution of 0.25C",
    "_Solvent accessibility distribution of 0.50C": "_SADC2: Solvent accessibility distribution of 0.50C",
    "_Solvent accessibility distribution of 0.75C": "_SADC3: Solvent accessibility distribution of 0.75C",
    "_Solvent accessibility distribution of 1.00C": "_SADC4: Solvent accessibility distribution of 1.00C",
    "_Surface tension composition of A": "_SfTCA: Surface tension composition of A",
    "_Surface tension composition of B": "_SfTCB: Surface tension composition of B",
    "_Surface tension composition of C": "_SfTCC: Surface tension composition of C",
    "_Surface tension transition between A and B": "_STTAB: Surface tension transition between A and B",
    "_Surface tension transition between A and C": "_STTAC: Surface tension transition between A and C",
    "_Surface tension transition between B and C": "_STTBC: Surface tension transition between B and C",
    "_Surface tension distribution of 0.00A": "_STDA0: Surface tension distribution of 0.00A",
    "_Surface tension distribution of 0.25A": "_STDA1: Surface tension distribution of 0.25A",
    "_Surface tension distribution of 0.50A": "_STDA2: Surface tension distribution of 0.50A",
    "_Surface tension distribution of 0.75A": "_STDA3: Surface tension distribution of 0.75A",
    "_Surface tension distribution of 1.00A": "_STDA4: Surface tension distribution of 1.00A",
    "_Surface tension distribution of 0.00B": "_STDB0: Surface tension distribution of 0.00B",
    "_Surface tension distribution of 0.25B": "_STDB1: Surface tension distribution of 0.25B",
    "_Surface tension distribution of 0.50B": "_STDB2: Surface tension distribution of 0.50B",
    "_Surface tension distribution of 0.75B": "_STDB3: Surface tension distribution of 0.75B",
    "_Surface tension distribution of 1.00B": "_STDB4: Surface tension distribution of 1.00B",
    "_Surface tension distribution of 0.00C": "_STDC0: Surface tension distribution of 0.00C",
    "_Surface tension distribution of 0.25C": "_STDC1: Surface tension distribution of 0.25C",
    "_Surface tension distribution of 0.50C": "_STDC2: Surface tension distribution of 0.50C",
    "_Surface tension distribution of 0.75C": "_STDC3: Surface tension distribution of 0.75C",
    "_Surface tension distribution of 1.00C": "_STDC4: Surface tension distribution of 1.00C",
    "_vdW volume composition of A": "_vdWCA: vdW volume composition of A",
    "_vdW volume composition of B": "_vdWCB: vdW volume composition of B",
    "_vdW volume composition of C": "_vdWCC: vdW volume composition of C",
    "_vdW volume transition between A and B": "_vWTAB: vdW volume transition between A and B",
    "_vdW volume transition between A and C": "_vWTAC: vdW volume transition between A and C",
    "_vdW volume transition between B and C": "_vWTBC: vdW volume transition between B and C",
    "_vdW volume distribution of 0.00A": "_vWDA0: vdW volume distribution of 0.00A",
    "_vdW volume distribution of 0.25A": "_vWDA1: vdW volume distribution of 0.25A",
    "_vdW volume distribution of 0.50A": "_vWDA2: vdW volume distribution of 0.50A",
    "_vdW volume distribution of 0.75A": "_vWDA3: vdW volume distribution of 0.75A",
    "_vdW volume distribution of 1.00A": "_vWDA4: vdW volume distribution of 1.00A",
    "_vdW volume distribution of 0.00B": "_vWDB0: vdW volume distribution of 0.00B",
    "_vdW volume distribution of 0.25B": "_vWDB1: vdW volume distribution of 0.25B",
    "_vdW volume distribution of 0.50B": "_vWDB2: vdW volume distribution of 0.50B",
    "_vdW volume distribution of 0.75B": "_vWDB3: vdW volume distribution of 0.75B",
    "_vdW volume distribution of 1.00B": "_vWDB4: vdW volume distribution of 1.00B",
    "_vdW volume distribution of 0.00C": "_vWDC0: vdW volume distribution of 0.00C",
    "_vdW volume distribution of 0.25C": "_vWDC1: vdW volume distribution of 0.25C",
    "_vdW volume distribution of 0.50C": "_vWDC2: vdW volume distribution of 0.50C",
    "_vdW volume distribution of 0.75C": "_vWDC3: vdW volume distribution of 0.75C",
    "_vdW volume distribution of 1.00C": "_vWDC4: vdW volume distribution of 1.00C",
    "_Secondary structure composition of A": "_SSCCA: Secondary structure composition of A",
    "_Secondary structure composition of B": "_SSCCB: Secondary structure composition of B",
    "_Secondary structure composition of C": "_SSCCC: Secondary structure composition of C",
    "_Secondary structure transition between A and B": "_SSTAB: Secondary structure transition between A and B",
    "_Secondary structure transition between A and C": "_SSTAC: Secondary structure transition between A and C",
    "_Secondary structure transition between B and C": "_SSTBC: Secondary structure transition between B and C",
    "_Secondary structure distribution of 0.00A": "_SSDA0: Secondary structure distribution of 0.00A",
    "_Secondary structure distribution of 0.25A": "_SSDA1: Secondary structure distribution of 0.25A",
    "_Secondary structure distribution of 0.50A": "_SSDA2: Secondary structure distribution of 0.50A",
    "_Secondary structure distribution of 0.75A": "_SSDA3: Secondary structure distribution of 0.75A",
    "_Secondary structure distribution of 1.00A": "_SSDA4: Secondary structure distribution of 1.00A",
    "_Secondary structure distribution of 0.00B": "_SSDB0: Secondary structure distribution of 0.00B",
    "_Secondary structure distribution of 0.25B": "_SSDB1: Secondary structure distribution of 0.25B",
    "_Secondary structure distribution of 0.50B": "_SSDB2: Secondary structure distribution of 0.50B",
    "_Secondary structure distribution of 0.75B": "_SSDB3: Secondary structure distribution of 0.75B",
    "_Secondary structure distribution of 1.00B": "_SSDB4: Secondary structure distribution of 1.00B",
    "_Secondary structure distribution of 0.00C": "_SSDC0: Secondary structure distribution of 0.00C",
    "_Secondary structure distribution of 0.25C": "_SSDC1: Secondary structure distribution of 0.25C",
    "_Secondary structure distribution of 0.50C": "_SSDC2: Secondary structure distribution of 0.50C",
    "_Secondary structure distribution of 0.75C": "_SSDC3: Secondary structure distribution of 0.75C",
    "_Secondary structure distribution of 1.00C": "_SSDC4: Secondary structure distribution of 1.00C"
}

def calculateAA(protein_sequence, aa_letter):
    """计算氨基酸组成"""
    n = len(aa_letter)
    result = {featurename_dict[f"_Composition of {aa.lower()}"]: round(protein_sequence.count(aa) / n * 100, 3) 
              for aa in aa_letter}
    return result

def string_to_num(protein_sequence, aa_property):
    """将蛋白质序列转换为数字表示（1, 2, 3）"""
    seq = str(protein_sequence)
    for group, aas in aa_property.items():
        for aa in aas:
            seq = seq.replace(aa, group)
    return seq

def calculate_composition(protein_sequence, aa_property, aap_name):
    """计算组成特征"""
    t_seq = string_to_num(protein_sequence, aa_property)
    num = len(t_seq)
    return {
        featurename_dict[f"{aap_name} composition of A"]: round(t_seq.count('1') / num, 3) if num > 0 else 0,
        featurename_dict[f"{aap_name} composition of B"]: round(t_seq.count('2') / num, 3) if num > 0 else 0,
        featurename_dict[f"{aap_name} composition of C"]: round(t_seq.count('3') / num, 3) if num > 0 else 0
    }

def calculate_transition(protein_sequence, aa_property, aap_name):
    """计算转移特征"""
    t_seq = string_to_num(protein_sequence, aa_property)
    num = len(t_seq)
    return {
        featurename_dict[f"{aap_name} transition between A and B"]: round((t_seq.count('12') + t_seq.count('21')) / (num - 1), 3) if num > 1 else 0,
        featurename_dict[f"{aap_name} transition between A and C"]: round((t_seq.count('13') + t_seq.count('31')) / (num - 1), 3) if num > 1 else 0,
        featurename_dict[f"{aap_name} transition between B and C"]: round((t_seq.count('23') + t_seq.count('32')) / (num - 1), 3) if num > 1 else 0
    }

def calculate_distribution(protein_sequence, aa_property, aap_name):
    """计算分布特征"""
    t_seq = string_to_num(protein_sequence, aa_property)
    num = len(t_seq)
    result = {}
    for group in ('1', '2', '3'):
        group_count = t_seq.count(group)
        positions = [i + 1 for i, char in enumerate(t_seq) if char == group]
        group_name = {'1': 'A', '2': 'B', '3': 'C'}[group]
        if not positions:
            result.update({featurename_dict[f"{aap_name} distribution of {p}{group_name}"]: 0 
                           for p in ["0.00", "0.25", "0.50", "0.75", "1.00"]})
        else:
            result[featurename_dict[f"{aap_name} distribution of 0.00{group_name}"]] = round(positions[0] / num * 100, 3)
            result[featurename_dict[f"{aap_name} distribution of 0.25{group_name}"]] = round(positions[max(0, int(math.floor(group_count * 0.25)) - 1)] / num * 100, 3)
            result[featurename_dict[f"{aap_name} distribution of 0.50{group_name}"]] = round(positions[max(0, int(math.floor(group_count * 0.50)) - 1)] / num * 100, 3)
            result[featurename_dict[f"{aap_name} distribution of 0.75{group_name}"]] = round(positions[max(0, int(math.floor(group_count * 0.75)) - 1)] / num * 100, 3)
            result[featurename_dict[f"{aap_name} distribution of 1.00{group_name}"]] = round(positions[-1] / num * 100, 3)
    return result

def calculate_composition_transition_distribution(protein_sequence, methods_id):
    """根据 methods_id 计算 CTD 特征"""
    result = {}
    properties = {
        1: (_Charge, '_Electric charge'),
        2: (_Hydrophobicity, '_Hydrophobicity'),
        3: (_Polarity, '_Polarity'),
        4: (_Polarizability, '_Polarizability'),
        5: (_SolventAccessibility, '_Solvent accessibility'),
        6: (_SurfaceTension, '_Surface tension'),
        7: (_NormalizedVDWV, '_vdW volume'),
        8: (_SecondaryStr, '_Secondary structure'),
        9: (None, 'AA Composition')
    }
    
    if methods_id in properties and methods_id != 9:
        aa_property, aap_name = properties[methods_id]
        result.update(calculate_composition(protein_sequence, aa_property, aap_name))
        result.update(calculate_transition(protein_sequence, aa_property, aap_name))
        result.update(calculate_distribution(protein_sequence, aa_property, aap_name))
    elif methods_id == 9:
        result.update(calculateAA(protein_sequence, AALetter))
    return result

def process_fasta(filepath, methods_id):
    """处理 FASTA 文件并返回 polars.DataFrame"""
    # 一次性读取所有序列
    seq_data = [(seq.id, str(seq.seq)) for seq in SeqIO.parse(filepath, 'fasta')]
    seq_ids, sequences = zip(*seq_data)

    # 批量计算所有序列的特征
    results = [calculate_composition_transition_distribution(seq, methods_id) for seq in sequences]
    
    # 提取特征名称（假设所有序列的特征名称相同）
    feature_names = list(results[0].keys())
    
    # 创建 polars.DataFrame
    data_dict = {"seq_id": seq_ids}
    for feature in feature_names:
        data_dict[feature] = [r[feature] for r in results]
    
    df_cod = pl.DataFrame(data_dict)
    
    # 如果是 methods_id == 9，调整列名顺序
    if methods_id == 9:
        aa_columns = ["_AACoA: Composition of alanine", "_AACoR: Composition of arginine", 
                      "_AACoN: Composition of asparagine", "_AACoD: Composition of aspartic acid",
                      "_AACoC: Composition of cysteine", "_AACoE: Composition of glutamic acid",
                      "_AACoQ: Composition of glutamine", "_AACoG: Composition of glycine",
                      "_AACoH: Composition of histidine", "_AACoI: Composition of isoleucine",
                      "_AACoL: Composition of leucine", "_AACoK: Composition of lysine",
                      "_AACoM: Composition of methionine", "_AACoF: Composition of phenylalanine",
                      "_AACoP: Composition of proline", "_AACoS: Composition of serine",
                      "_AACoT: Composition of threonine", "_AACoW: Composition of tryptophan",
                      "_AACoY: Composition of tyrosine", "_AACoV: Composition of valine"]
        df_cod = df_cod.select(["seq_id"] + aa_columns)
    
    return df_cod