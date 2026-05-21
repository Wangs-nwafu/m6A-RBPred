import time
import os
import numpy as np
from Bio import SeqIO
import polars as pl

import methods._p01_CTD2 as CTD2
import methods._p02_AAC as AAC
import methods._p03_onehot as one_hot
import methods._p04_PSSSA as PSSSA
import methods._p051_mk_PSSM as PSSM
import methods._p052_simplePSSM as sPSSM

dictMe = {
    'Amino acid composition (1D)': 'p1',
    'Position specific scoring (2D)': 'p4',
    'One-hot encoding (2D)': 'p3',
    "Electric charge based (1D)": "p2_01",
    "Hydrophobicity based (1D)": "p2_02",
    "Polarity based (1D)": "p2_03",
    "Polarizability based (1D)": "p2_04",
    "Solvent accessibility based (1D)": "p2_05",
    "Surface tension based (1D)": "p2_06",
    "Van der waals volume (1D)": "p2_07",
    "Structural CTD based (1D)": "p2_08",
    'Solvent accessibility (2D)': 'p5'
}

def switch_prometh(fun, textPath):
    """根据方法选择返回对应的蛋白质特征，直接使用 polars.DataFrame"""
    if fun == 'p1':
        return AAC.process_fasta(textPath)

    elif fun in ['p2_01', 'p2_02', 'p2_03', 'p2_04', 'p2_05', 'p2_06', 'p2_07', 'p2_08']:
        mode = {'p2_01': 1, 'p2_02': 2, 'p2_03': 3, 'p2_04': 4, 
                'p2_05': 5, 'p2_06': 6, 'p2_07': 7, 'p2_08': 8}[fun]
        return CTD2.process_fasta(textPath, mode)

    elif fun == 'p3':
        return one_hot.process_file(textPath, 1000)

    elif fun == 'p4':
        # PSSM 特征，从预生成的 Protein_pssm.npy 加载
        PSSM_sample = np.load(os.path.join(os.path.dirname(__file__), 'Data/Protein_pssm.npy'))
        seq_ids = [seq.id for seq in SeqIO.parse(textPath, 'fasta')]
        length = len(seq_ids)
        PSSM_sample01 = PSSM_sample[:length, :, :]
        # 展平 3D 数组为 2D
        flat_data = PSSM_sample01.reshape(length, -1)
        # 假设 N=1000（与 one_hot 和 PSSSA 一致），20 个氨基酸
        column_names = [f"pssm_{pos}_{aa}" 
                        for pos in range(1000) 
                        for aa in ["A", "R", "N", "D", "C", "E", "Q", "G", "H", "I", 
                                   "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"]]
        return pl.DataFrame({
            "seq_id": seq_ids,
            **{col: flat_data[:, i] for i, col in enumerate(column_names[:flat_data.shape[1]])}
        })

    elif fun == 'p5':
        return PSSSA.process_psssa(textPath, 1000)

    else:
        raise ValueError(f"Unknown method: {fun}")