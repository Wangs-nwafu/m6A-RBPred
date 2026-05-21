#!/usr/bin/env python
"""Methods dispatcher for RNA feature extraction with polars.DataFrame support"""

import numpy as np
import polars as pl

import methods._01_ORF_code as ORF_code
import methods._02_CTDcode as CTDcode
import methods._03_Fickettcode as Fickettcode
import methods._04_kmer_counts as kmer_counts
import methods._06_proparcoder as proparcoder
import methods._07_GCcounts as GCcounts
import methods._08_edpfeature as edpfeature
import methods._09_StopCodon as StopCodon
import methods._10_onehot as onehot
import methods._15_SparseEncoding as SparseEncod
import methods._18_SStructure as SStructure
import methods._19_CTDcoder_st_ph as CTDcoderstph

import sys
import os
ac_path = os.path.join(os.path.dirname(__file__), 'repDNA')
sys.path.append(ac_path)

import repDNA.ac as RNA_ac
import repDNA.psenac as RNA_psenac
from rpy2.robjects import pandas2ri
import rpy2.robjects as robjects

# 启用 pandas 到 R 的自动转换
pandas2ri.activate()

dictMe = {
    'Open reading frame (1D)': '1',
    'Entropy density of transcript (1D)': '2_1',
    'Global descriptor (1D)': '2_2',
    'K-mer (1D)': '2_3',
    'Codon related (1D)': '3',
    'Pseudo protein related (1D)': '6',
    'Guanine-cytosine related (1D)': '7',
    'Sequence-intrinsic Features:One-hot encoding (2D)': '13',
    'Sparse encoding (2D)': '15',
    'Structure-based Features:One-hot encoding (2D)': '16',
    'Nucleotide related (1D)': '17',
    'Secondary structure (1D)': '18',
    'EIIP based spectrum (1D)': '18_1',
    'Solubility lipoaffinity (1D)': '19_1',
    'Partition coefficient (1D)': '19_101',
    'Polarizability refractivity (1D)': '19_2',
    'Hydrogen bond related (1D)': '19_3',
    'Topological indice (1D)': '19_4',
    'Molecular fingerprint (1D)': '19_5'
}


def switch_meth(fun, textPath):
    if fun == '1':
        ORF = ORF_code.ORF_count(textPath).get_ORF()  # polars.DataFrame
        ORFedp = edpfeature.EDPcoder(textPath).getEDP_orf()  # polars.DataFrame
        hexmerORF = SStructure.makeORFEucDist(textPath)  # polars.DataFrame

        # 检查 hexmerORF 是否有效
        if hexmerORF is None or hexmerORF.is_empty():
            print(f"Warning: makeORFEucDist returned empty result for {textPath}. Returning partial result.")
            return ORF.join(ORFedp, on="seq_id", how="inner")

        # 确保 hexmerORF 包含 seq_id 并进行拼接
        if "seq_id" not in hexmerORF.columns:
            print(f"Warning: hexmerORF missing seq_id column. Attempting to align with ORF seq_id.")
            hexmerORF = hexmerORF.with_columns(pl.Series("seq_id", ORF["seq_id"]))

        T1 = ORF.join(ORFedp, on="seq_id", how="inner")
        T1 = T1.join(hexmerORF, on="seq_id", how="inner")
        return T1

    elif fun == '2_1':
        return edpfeature.EDPcoder(textPath).getEDP()  # polars.DataFrame

    elif fun == '2_2':
        return CTDcode.CTDcoder(textPath).get_ctd()  # polars.DataFrame

    elif fun == '2_3':
        Kmer1 = kmer_counts.BasicCounter(textPath, 1).get_counts()  # polars.DataFrame
        Kmer2 = kmer_counts.BasicCounter(textPath, 2).get_counts()  # polars.DataFrame
        Kmer3 = kmer_counts.BasicCounter(textPath, 3).get_counts()  # polars.DataFrame

        # 拼接，保留 seq_id 并处理列名冲突
        T1 = Kmer1.join(Kmer2, on="seq_id", how="inner", suffix="_k2")
        T1 = T1.join(Kmer3, on="seq_id", how="inner", suffix="_k3")
        return T1
    elif fun == '3':
        Fickett = Fickettcode.Fickettcoder(textPath).get_fickett()  # polars.DataFrame
        StopCod = StopCodon.StopCodonFeatures(textPath).get_stop()  # polars.DataFrame
        return Fickett.join(StopCod, on="seq_id", how="inner")

    elif fun == '6':
        return proparcoder.ProtPar(textPath).get_protper()  # polars.DataFrame

    elif fun == '7':
        return GCcounts.GCconder(textPath).get_gc()  # polars.DataFrame

    elif fun == '13':
        df, data = onehot.Onehot(textPath).get_onehot(1000)  # polars.DataFrame, np.ndarray
        return df, data  # 返回元组，需上层处理 2D 数据

    elif fun == '15':
        df, data = SparseEncod.SparseEncoder().get_encoding(textPath, 1000)  # polars.DataFrame, np.ndarray
        return df, data  # 返回元组，需上层处理 2D 数据

    elif fun == '16':
        df1, rnaresult1 = onehot.Onehot(textPath).get_onehot(1000)  # polars.DataFrame, np.ndarray
        df2, rnaresult2 = SparseEncod.SparseEncoder().get_encoding(textPath, 1000)  # polars.DataFrame, np.ndarray
        rnaresult3 = np.concatenate((rnaresult1, rnaresult2), axis=2)  # 拼接 2D 特征
        return df1, rnaresult3  # 返回元组，需上层处理

    elif fun == '17':
        dac_pl = RNA_ac.rna_dac(textPath, 2)  # 返回 polars.DataFrame
        dcc_pl = RNA_ac.rna_dcc(textPath, 2)  # 返回 polars.DataFrame
        psenac_pl = RNA_psenac.rna_pc_psednc(textPath)  # 返回 polars.DataFrame
        scpsednc_pl = RNA_psenac.rna_SCPseDNC(textPath)  # 返回 polars.DataFrame

        # 检查 seq_id 是否存在
        for df, name in [(dac_pl, "dac"), (dcc_pl, "dcc"), (psenac_pl, "psenac_data"), (scpsednc_pl, "SCPseDNC")]:
            if "seq_id" not in df.columns:
                # print(f"Error: {name} missing 'seq_id' column")
                return None

        # 拼接操作
        T1 = dac_pl.join(dcc_pl, on="seq_id", how="inner")
        T1 = T1.join(psenac_pl, on="seq_id", how="inner")
        T1 = T1.join(scpsednc_pl, on="seq_id", how="inner")
        return T1

    elif fun == '18':
        UTR_len = edpfeature.EDPcoder(textPath).getUTR_len()  # polars.DataFrame
        SStruc = SStructure.extract_SSfeatures(textPath)  # polars.DataFrame
        return SStruc.with_columns(pl.col("seq_id").cast(UTR_len["seq_id"].dtype))

    elif fun == '18_1':
        tran_len = edpfeature.EDPcoder(textPath).get_tran_len()  # polars.DataFrame
        SStruc = SStructure.makeEIIP(textPath)  # polars.DataFrame
        return SStruc.with_columns(pl.col("seq_id").cast(tran_len["seq_id"].dtype))
    elif fun in ['19_1', '19_101', '19_2', '19_3', '19_4', '19_5']:
        if fun == '19_1':
            # 已修复的分支 '19_1'（参考之前的修复）
            Solubility = CTDcoderstph.CTDcoder(textPath, ['1000']).get_ctd()
            Solubility_3 = CTDcoderstph.CTDcoder_3class(textPath, ['1020']).get_ctd()
            
            # print("Solubility columns:", Solubility.columns)
            # print("Solubility_3 columns:", Solubility_3.columns)
            if "seq_id" not in Solubility.columns or "seq_id" not in Solubility_3.columns:
                # print("Error: 'seq_id' missing in Solubility or Solubility_3")
                return None
            
            T1 = Solubility.join(Solubility_3, on="seq_id", how="inner", suffix="_3")
            for i in range(1, 4):
                Kmer_Solubility = kmer_counts.BasicCounter_2(textPath, i, encode=['1000']).get_counts()
                Kmer_Solubility_3 = kmer_counts.BasicCounter_3(textPath, i, encode=['1020']).get_counts()
                
                # print(f"Kmer_Solubility {i} columns:", Kmer_Solubility.columns)
                # print(f"Kmer_Solubility_3 {i} columns:", Kmer_Solubility_3.columns)
                if "seq_id" not in Kmer_Solubility.columns or "seq_id" not in Kmer_Solubility_3.columns:
                    # print(f"Error: 'seq_id' missing in Kmer_Solubility or Kmer_Solubility_3 for k={i}")
                    return None
                
                T1 = T1.join(Kmer_Solubility, on="seq_id", how="inner", suffix=f"_kmer_{i}")
                T1 = T1.join(Kmer_Solubility_3, on="seq_id", how="inner", suffix=f"_kmer_{i}_3")
            
            seq_id_cols = [col for col in T1.columns if col.startswith("seq_id")]
            if len(seq_id_cols) > 1:
                T1 = T1.select([col for col in T1.columns if col == "seq_id" or not col.startswith("seq_id")])
            return T1

        elif fun == '19_101':
            # 已修复的分支 '19_101'（参考之前的修复）
            Partition = CTDcoderstph.CTDcoder(textPath, ['0100']).get_ctd()
            Partition_3 = CTDcoderstph.CTDcoder_3class(textPath, ['0102']).get_ctd()
            
            # print("Partition columns:", Partition.columns)
            # print("Partition_3 columns:", Partition_3.columns)
            if "seq_id" not in Partition.columns or "seq_id" not in Partition_3.columns:
                # print("Error: 'seq_id' missing in Partition or Partition_3")
                return None
            
            T1 = Partition.join(Partition_3, on="seq_id", how="inner", suffix="_3")
            for i in range(1, 4):
                Kmer_Partition = kmer_counts.BasicCounter_2(textPath, i, encode=['0100']).get_counts()
                Kmer_Partition_3 = kmer_counts.BasicCounter_3(textPath, i, encode=['0102']).get_counts()
                
                # print(f"Kmer_Partition {i} columns:", Kmer_Partition.columns)
                # print(f"Kmer_Partition_3 {i} columns:", Kmer_Partition_3.columns)
                if "seq_id" not in Kmer_Partition.columns or "seq_id" not in Kmer_Partition_3.columns:
                    # print(f"Error: 'seq_id' missing in Kmer_Partition or Kmer_Partition_3 for k={i}")
                    return None
                
                T1 = T1.join(Kmer_Partition, on="seq_id", how="inner", suffix=f"_kmer_{i}")
                T1 = T1.join(Kmer_Partition_3, on="seq_id", how="inner", suffix=f"_kmer_{i}_3")
            
            seq_id_cols = [col for col in T1.columns if col.startswith("seq_id")]
            if len(seq_id_cols) > 1:
                T1 = T1.select([col for col in T1.columns if col == "seq_id" or not col.startswith("seq_id")])
            return T1

        elif fun == '19_2':
            T1 = CTDcoderstph.CTDcoder(textPath, ['0101']).get_ctd()
            
            # print("T1 initial columns for '19_2':", T1.columns)
            if "seq_id" not in T1.columns:
                # print("Error: 'seq_id' missing in initial T1 for '19_2'")
                return None
            
            for i in range(1, 4):
                Kmer_Polarizability = kmer_counts.BasicCounter_2(textPath, i, encode=['0101']).get_counts()
                
                # print(f"Kmer_Polarizability {i} columns:", Kmer_Polarizability.columns)
                if "seq_id" not in Kmer_Polarizability.columns:
                    # print(f"Error: 'seq_id' missing in Kmer_Polarizability for k={i}")
                    return None
                
                T1 = T1.join(Kmer_Polarizability, on="seq_id", how="inner", suffix=f"_kmer_{i}")
            
            # 清理重复的 seq_id 列
            seq_id_cols = [col for col in T1.columns if col.startswith("seq_id")]
            if len(seq_id_cols) > 1:
                T1 = T1.select([col for col in T1.columns if col == "seq_id" or not col.startswith("seq_id")])
            
            # print("T1 final columns for '19_2':", T1.columns)
            return T1

        elif fun == '19_3':
            Hydrogen = CTDcoderstph.CTDcoder(textPath, ['0010', '0110']).get_ctd()
            Hydrogen_3 = CTDcoderstph.CTDcoder_3class(textPath, ['1200', '0120']).get_ctd()
            
            # print("Hydrogen columns:", Hydrogen.columns)
            # print("Hydrogen_3 columns:", Hydrogen_3.columns)
            if "seq_id" not in Hydrogen.columns or "seq_id" not in Hydrogen_3.columns:
                print("Error: 'seq_id' missing in Hydrogen or Hydrogen_3")
                return None
            
            T1 = Hydrogen.join(Hydrogen_3, on="seq_id", how="inner", suffix="_3")
            for i in range(1, 4):
                Kmer_Hydrogen = kmer_counts.BasicCounter_2(textPath, i, encode=['0010']).get_counts()
                Kmer_Hydrogen_01 = kmer_counts.BasicCounter_2(textPath, i, encode=['0110']).get_counts()
                Kmer_Hydrogen_3 = kmer_counts.BasicCounter_3(textPath, i, encode=['1200']).get_counts()
                Kmer_Hydrogen_3_1 = kmer_counts.BasicCounter_3(textPath, i, encode=['0120']).get_counts()
                
                # print(f"Kmer_Hydrogen {i} columns:", Kmer_Hydrogen.columns)
                # print(f"Kmer_Hydrogen_01 {i} columns:", Kmer_Hydrogen_01.columns)
                # print(f"Kmer_Hydrogen_3 {i} columns:", Kmer_Hydrogen_3.columns)
                # print(f"Kmer_Hydrogen_3_1 {i} columns:", Kmer_Hydrogen_3_1.columns)
                if "seq_id" not in Kmer_Hydrogen.columns or "seq_id" not in Kmer_Hydrogen_01.columns or \
                "seq_id" not in Kmer_Hydrogen_3.columns or "seq_id" not in Kmer_Hydrogen_3_1.columns:
                    print(f"Error: 'seq_id' missing in Kmer_Hydrogen or related for k={i}")
                    return None
                
                T1 = T1.join(Kmer_Hydrogen, on="seq_id", how="inner", suffix=f"_kmer_H_{i}")
                T1 = T1.join(Kmer_Hydrogen_01, on="seq_id", how="inner", suffix=f"_kmer_H01_{i}")
                T1 = T1.join(Kmer_Hydrogen_3, on="seq_id", how="inner", suffix=f"_kmer_H3_{i}")
                T1 = T1.join(Kmer_Hydrogen_3_1, on="seq_id", how="inner", suffix=f"_kmer_H3_1_{i}")
            
            # 清理重复的 seq_id 列
            seq_id_cols = [col for col in T1.columns if col.startswith("seq_id")]
            if len(seq_id_cols) > 1:
                T1 = T1.select([col for col in T1.columns if col == "seq_id" or not col.startswith("seq_id")])
            
            # print("T1 final columns for '19_3':", T1.columns)
            return T1

        elif fun == '19_4':
            Topological = CTDcoderstph.CTDcoder(textPath, ['0001']).get_ctd()
            Topological_3 = CTDcoderstph.CTDcoder_3class(textPath, ['1002', '0021']).get_ctd()
            
            # print("Topological columns:", Topological.columns)
            # print("Topological_3 columns:", Topological_3.columns)
            if "seq_id" not in Topological.columns or "seq_id" not in Topological_3.columns:
                # print("Error: 'seq_id' missing in Topological or Topological_3")
                return None
            
            T1 = Topological.join(Topological_3, on="seq_id", how="inner", suffix="_3")
            for i in range(1, 4):
                Kmer_Topological = kmer_counts.BasicCounter_2(textPath, i, encode=['0001']).get_counts()
                Kmer_Topological_3 = kmer_counts.BasicCounter_3(textPath, i, encode=['1002']).get_counts()
                Kmer_Topological_3_1 = kmer_counts.BasicCounter_3(textPath, i, encode=['0021']).get_counts()
                
                # print(f"Kmer_Topological {i} columns:", Kmer_Topological.columns)
                # print(f"Kmer_Topological_3 {i} columns:", Kmer_Topological_3.columns)
                # print(f"Kmer_Topological_3_1 {i} columns:", Kmer_Topological_3_1.columns)
                if "seq_id" not in Kmer_Topological.columns or "seq_id" not in Kmer_Topological_3.columns or \
                "seq_id" not in Kmer_Topological_3_1.columns:
                    print(f"Error: 'seq_id' missing in Kmer_Topological or related for k={i}")
                    return None
                
                T1 = T1.join(Kmer_Topological, on="seq_id", how="inner", suffix=f"_kmer_T_{i}")
                T1 = T1.join(Kmer_Topological_3, on="seq_id", how="inner", suffix=f"_kmer_T3_{i}")
                T1 = T1.join(Kmer_Topological_3_1, on="seq_id", how="inner", suffix=f"_kmer_T3_1_{i}")
            
            # 清理重复的 seq_id 列
            seq_id_cols = [col for col in T1.columns if col.startswith("seq_id")]
            if len(seq_id_cols) > 1:
                T1 = T1.select([col for col in T1.columns if col == "seq_id" or not col.startswith("seq_id")])
            
            # print("T1 final columns for '19_4':", T1.columns)
            return T1

        elif fun == '19_5':
            T1 = CTDcoderstph.CTDcoder(textPath, ['0011']).get_ctd()
            
            # print("T1 initial columns for '19_5':", T1.columns)
            if "seq_id" not in T1.columns:
                # print("Error: 'seq_id' missing in T1 for '19_5'")
                return None
            
            for i in range(1, 4):
                Kmer_Molecular = kmer_counts.BasicCounter_2(textPath, i, encode=['0011']).get_counts()
                
                # print(f"Kmer_Molecular {i} columns:", Kmer_Molecular.columns)
                if "seq_id" not in Kmer_Molecular.columns:
                    # print(f"Error: 'seq_id' missing in Kmer_Molecular for k={i}")
                    return None
                
                T1 = T1.join(Kmer_Molecular, on="seq_id", how="inner", suffix=f"_kmer_{i}")
            
            # 清理重复的 seq_id 列
            seq_id_cols = [col for col in T1.columns if col.startswith("seq_id")]
            if len(seq_id_cols) > 1:
                T1 = T1.select([col for col in T1.columns if col == "seq_id" or not col.startswith("seq_id")])
            
            # print("T1 final columns for '19_5':", T1.columns)
            return T1

    else:
        return None

# 示例用法（注释掉）
# if __name__ == "__main__":
#     textPath = 'example.fasta'
#     result = switch_meth('1', textPath)
#     print(result)
    
# 示例用法
# result = switch_meth('1', './example.fasta')
# print(result)

# new feature ========================================================================

list_new_featrures = ['SHDCA: Strong H-Bond donors composition of A','SHDAB: Strong H-Bond donors transition between A and B','SHDA0: Strong H-Bond donors distribution of 0.00A','SHDA1: Strong H-Bond donors distribution of 0.25A','SHDA2: Strong H-Bond donors distribution of 0.50A','SHDA3: Strong H-Bond donors distribution of 0.75A','SHDA4: Strong H-Bond donors distribution of 1.00A','MLFCA: Linear free energy composition of A','MLFCB: Linear free energy composition of B','MLFAB: Linear free energy transition between A and B','MLFA0: Linear free energy distribution of 0.00A','MLFA1: Linear free energy distribution of 0.25A','MLFA2: Linear free energy distribution of 0.50A','MLFA3: Linear free energy distribution of 0.75A','MLFA4: Linear free energy distribution of 1.00A','MLFB0: Linear free energy distribution of 0.00B','MLFB1: Linear free energy distribution of 0.25B','MLFB2: Linear free energy distribution of 0.50B','MLFB3: Linear free energy distribution of 0.75B','MLFB4: Linear free energy distribution of 1.00B','SHAAB: Strong H-Bond acceptors_3 transition between A and B','SHAAC: Strong H-Bond acceptors_3 transition between A and C','PHBAB: Potential Hydrogen Bonds_3 transition between A and B','PHBAC: Potential Hydrogen Bonds_3 transition between A and C','SHD: Strong H-Bond donors0','MLF: Linear free energy0','MLF: Linear free energy1','SHD: Strong H-Bond donors00','SHD: Strong H-Bond donors01','SHD: Strong H-Bond donors10','MLF: Linear free energy00','MLF: Linear free energy01','MLF: Linear free energy10','MLF: Linear free energy11','SHA: Strong H-Bond acceptors_301','SHA: Strong H-Bond acceptors_302','SHA: Strong H-Bond acceptors_310','SHA: Strong H-Bond acceptors_320','PHB: Potential Hydrogen Bonds_301','PHB: Potential Hydrogen Bonds_302','PHB: Potential Hydrogen Bonds_310','PHB: Potential Hydrogen Bonds_320','SHD: Strong H-Bond donors000','SHD: Strong H-Bond donors001','SHD: Strong H-Bond donors010','SHD: Strong H-Bond donors011','SHD: Strong H-Bond donors100','SHD: Strong H-Bond donors101','SHD: Strong H-Bond donors110','MLF: Linear free energy000','MLF: Linear free energy001','MLF: Linear free energy010','MLF: Linear free energy011','MLF: Linear free energy100','MLF: Linear free energy101','MLF: Linear free energy110','MLF: Linear free energy111','SHA: Strong H-Bond acceptors_3001','SHA: Strong H-Bond acceptors_3002','SHA: Strong H-Bond acceptors_3010','SHA: Strong H-Bond acceptors_3011','SHA: Strong H-Bond acceptors_3012','SHA: Strong H-Bond acceptors_3020','SHA: Strong H-Bond acceptors_3021','SHA: Strong H-Bond acceptors_3022','SHA: Strong H-Bond acceptors_3100','SHA: Strong H-Bond acceptors_3101','SHA: Strong H-Bond acceptors_3102','SHA: Strong H-Bond acceptors_3110','SHA: Strong H-Bond acceptors_3120','SHA: Strong H-Bond acceptors_3200','SHA: Strong H-Bond acceptors_3201','SHA: Strong H-Bond acceptors_3202','SHA: Strong H-Bond acceptors_3210','SHA: Strong H-Bond acceptors_3220','PHB: Potential Hydrogen Bonds_3001','PHB: Potential Hydrogen Bonds_3002','PHB: Potential Hydrogen Bonds_3010','PHB: Potential Hydrogen Bonds_3011','PHB: Potential Hydrogen Bonds_3012','PHB: Potential Hydrogen Bonds_3020','PHB: Potential Hydrogen Bonds_3021','PHB: Potential Hydrogen Bonds_3022','PHB: Potential Hydrogen Bonds_3100','PHB: Potential Hydrogen Bonds_3101','PHB: Potential Hydrogen Bonds_3102','PHB: Potential Hydrogen Bonds_3110','PHB: Potential Hydrogen Bonds_3120','PHB: Potential Hydrogen Bonds_3200','PHB: Potential Hydrogen Bonds_3201','PHB: Potential Hydrogen Bonds_3202','PHB: Potential Hydrogen Bonds_3210','PHB: Potential Hydrogen Bonds_3220','CNHCA: NH- count composition of A','CNHCB: NH- count composition of B','CNHAB: NH- count transition between A and B','CNHA0: NH- count distribution of 0.00A','CNHA1: NH- count distribution of 0.25A','CNHA2: NH- count distribution of 0.50A','CNHA3: NH- count distribution of 0.75A','CNHA4: NH- count distribution of 1.00A','CNHB0: NH- count distribution of 0.00B','CNHB1: NH- count distribution of 0.25B','CNHB2: NH- count distribution of 0.50B','CNHB3: NH- count distribution of 0.75B','CNHB4: NH- count distribution of 1.00B','CNH: NH- count0','CNH: NH- count1','CNH: NH- count00','CNH: NH- count01','CNH: NH- count10','CNH: NH- count11','CNH: NH- count000','CNH: NH- count001','CNH: NH- count010','CNH: NH- count011','CNH: NH- count100','CNH: NH- count101','CNH: NH- count110','CNH: NH- count111','MReCA: Molar refractivity composition of A','MReCB: Molar refractivity composition of B','MReAB: Molar refractivity transition between A and B','MReA0: Molar refractivity distribution of 0.00A','MReA1: Molar refractivity distribution of 0.25A','MReA2: Molar refractivity distribution of 0.50A','MReA3: Molar refractivity distribution of 0.75A','MReA4: Molar refractivity distribution of 1.00A','MReB0: Molar refractivity distribution of 0.00B','MReB1: Molar refractivity distribution of 0.25B','MReB2: Molar refractivity distribution of 0.50B','MReB3: Molar refractivity distribution of 0.75B','MReB4: Molar refractivity distribution of 1.00B','MRe: Molar refractivity0','MRe: Molar refractivity1','MRe: Molar refractivity00','MRe: Molar refractivity01','MRe: Molar refractivity10','MRe: Molar refractivity11','MRe: Molar refractivity000','MRe: Molar refractivity001','MRe: Molar refractivity010','MRe: Molar refractivity011','MRe: Molar refractivity100','MRe: Molar refractivity101','MRe: Molar refractivity110','MRe: Molar refractivity111','PSNCA: Primary or secondary nitrogens composition of A','PSNAB: Primary or secondary nitrogens transition between A and B','PSNA0: Primary or secondary nitrogens distribution of 0.00A','PSNA1: Primary or secondary nitrogens distribution of 0.25A','PSNA2: Primary or secondary nitrogens distribution of 0.50A','PSNA3: Primary or secondary nitrogens distribution of 0.75A','PSNA4: Primary or secondary nitrogens distribution of 1.00A','SLFAB: Sum of path lengths starting from oxygens_3 transition between A and B','SLFAC: Sum of path lengths starting from oxygens_3 transition between A and C','TPSAB: Topological polar surface area_3 transition between A and B','TPSAC: Topological polar surface area_3 transition between A and C','PSN: Primary or secondary nitrogens0','PSN: Primary or secondary nitrogens00','PSN: Primary or secondary nitrogens01','PSN: Primary or secondary nitrogens10','SLF: Sum of path lengths starting from oxygens_301','SLF: Sum of path lengths starting from oxygens_302','SLF: Sum of path lengths starting from oxygens_310','SLF: Sum of path lengths starting from oxygens_320','TPS: Topological polar surface area_301','TPS: Topological polar surface area_302','TPS: Topological polar surface area_310','TPS: Topological polar surface area_320','PSN: Primary or secondary nitrogens000','PSN: Primary or secondary nitrogens001','PSN: Primary or secondary nitrogens010','PSN: Primary or secondary nitrogens011','PSN: Primary or secondary nitrogens100','PSN: Primary or secondary nitrogens101','PSN: Primary or secondary nitrogens110','SLF: Sum of path lengths starting from oxygens_3001','SLF: Sum of path lengths starting from oxygens_3002','SLF: Sum of path lengths starting from oxygens_3010','SLF: Sum of path lengths starting from oxygens_3011','SLF: Sum of path lengths starting from oxygens_3012','SLF: Sum of path lengths starting from oxygens_3020','SLF: Sum of path lengths starting from oxygens_3021','SLF: Sum of path lengths starting from oxygens_3022','SLF: Sum of path lengths starting from oxygens_3100','SLF: Sum of path lengths starting from oxygens_3101','SLF: Sum of path lengths starting from oxygens_3102','SLF: Sum of path lengths starting from oxygens_3110','SLF: Sum of path lengths starting from oxygens_3120','SLF: Sum of path lengths starting from oxygens_3200','SLF: Sum of path lengths starting from oxygens_3201','SLF: Sum of path lengths starting from oxygens_3202','SLF: Sum of path lengths starting from oxygens_3210','SLF: Sum of path lengths starting from oxygens_3220','TPS: Topological polar surface area_3001','TPS: Topological polar surface area_3002','TPS: Topological polar surface area_3010','TPS: Topological polar surface area_3011','TPS: Topological polar surface area_3012','TPS: Topological polar surface area_3020','TPS: Topological polar surface area_3021','TPS: Topological polar surface area_3022','TPS: Topological polar surface area_3100','TPS: Topological polar surface area_3101','TPS: Topological polar surface area_3102','TPS: Topological polar surface area_3110','TPS: Topological polar surface area_3120','TPS: Topological polar surface area_3200','TPS: Topological polar surface area_3201','TPS: Topological polar surface area_3202','TPS: Topological polar surface area_3210','TPS: Topological polar surface area_3220','HPCCA: Gas-hexadecane PC composition of A','HPCAB: Gas-hexadecane PC transition between A and B','HPCA0: Gas-hexadecane PC distribution of 0.00A','HPCA1: Gas-hexadecane PC distribution of 0.25A','HPCA2: Gas-hexadecane PC distribution of 0.50A','HPCA3: Gas-hexadecane PC distribution of 0.75A','HPCA4: Gas-hexadecane PC distribution of 1.00A','HPCAB: Gas-hexadecane PC_3 transition between A and B','HPCAC: Gas-hexadecane PC_3 transition between A and C','HPC: Gas-hexadecane PC0','HPC: Gas-hexadecane PC00','HPC: Gas-hexadecane PC01','HPC: Gas-hexadecane PC10','HPC: Gas-hexadecane PC_301','HPC: Gas-hexadecane PC_302','HPC: Gas-hexadecane PC_310','HPC: Gas-hexadecane PC_320','HPC: Gas-hexadecane PC000','HPC: Gas-hexadecane PC001','HPC: Gas-hexadecane PC010','HPC: Gas-hexadecane PC011','HPC: Gas-hexadecane PC100','HPC: Gas-hexadecane PC101','HPC: Gas-hexadecane PC110','HPC: Gas-hexadecane PC_3001','HPC: Gas-hexadecane PC_3002','HPC: Gas-hexadecane PC_3010','HPC: Gas-hexadecane PC_3011','HPC: Gas-hexadecane PC_3012','HPC: Gas-hexadecane PC_3020','HPC: Gas-hexadecane PC_3021','HPC: Gas-hexadecane PC_3022','HPC: Gas-hexadecane PC_3100','HPC: Gas-hexadecane PC_3101','HPC: Gas-hexadecane PC_3102','HPC: Gas-hexadecane PC_3110','HPC: Gas-hexadecane PC_3120','HPC: Gas-hexadecane PC_3200','HPC: Gas-hexadecane PC_3201','HPC: Gas-hexadecane PC_3202','HPC: Gas-hexadecane PC_3210','HPC: Gas-hexadecane PC_3220','LFICA: Lipoaffinity index composition of A','LFIAB: Lipoaffinity index transition between A and B','LFIA0: Lipoaffinity index distribution of 0.00A','LFIA1: Lipoaffinity index distribution of 0.25A','LFIA2: Lipoaffinity index distribution of 0.50A','LFIA3: Lipoaffinity index distribution of 0.75A','LFIA4: Lipoaffinity index distribution of 1.00A','LFIAB: Lipoaffinity index_3 transition between A and B','LFIAC: Lipoaffinity index_3 transition between A and C','LFI: Lipoaffinity index0','LFI: Lipoaffinity index00','LFI: Lipoaffinity index01','LFI: Lipoaffinity index10','LFI: Lipoaffinity index_301','LFI: Lipoaffinity index_302','LFI: Lipoaffinity index_310','LFI: Lipoaffinity index_320','LFI: Lipoaffinity index000','LFI: Lipoaffinity index001','LFI: Lipoaffinity index010','LFI: Lipoaffinity index011','LFI: Lipoaffinity index100','LFI: Lipoaffinity index101','LFI: Lipoaffinity index110','LFI: Lipoaffinity index_3001','LFI: Lipoaffinity index_3002','LFI: Lipoaffinity index_3010','LFI: Lipoaffinity index_3011','LFI: Lipoaffinity index_3012','LFI: Lipoaffinity index_3020','LFI: Lipoaffinity index_3021','LFI: Lipoaffinity index_3022','LFI: Lipoaffinity index_3100','LFI: Lipoaffinity index_3101','LFI: Lipoaffinity index_3102','LFI: Lipoaffinity index_3110','LFI: Lipoaffinity index_3120','LFI: Lipoaffinity index_3200','LFI: Lipoaffinity index_3201','LFI: Lipoaffinity index_3202','LFI: Lipoaffinity index_3210','LFI: Lipoaffinity index_3220']


