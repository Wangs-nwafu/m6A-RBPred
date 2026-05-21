#!/usr/bin/env Python
# coding=utf-8
import os
import sys
import polars as pl
import numpy as np
import itertools
from Bio import SeqIO as Seq
import argparse as agp
import time

sys.path.append("..")

import methods.Methods_all_16_methods as Methods_all
import methods.proteinMeth as proteinMeth
import methods.MoleculerMeths as MoleculerMeths

def remove_uncorrectchacter(infasta):
    """清理 RNA FASTA 文件，将序列转换为大写，替换 U 为 T，并移除非标准字符"""
    seq_data = [(seq.id, str(seq.seq).upper().replace("U", "T")) for seq in Seq.parse(infasta, 'fasta') if seq.id]
    unwanted_chars = ['B', 'D', 'E', 'F', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'U', 'V', 'W', 'X', 'Y', 'Z']
    
    # 使用列表推导式替换非标准字符
    cleaned_data = {f">{seq_id}": "".join(c for c in seq_str if c not in unwanted_chars) 
                    for seq_id, seq_str in seq_data}
    
    # 写入文件
    with open(infasta, 'w') as A_save:
        for seq_id, seq_str in cleaned_data.items():
            if seq_str:
                A_save.write(f"{seq_id}\n{seq_str}\n")

def remove_uncorrectchacter_protein(infasta):
    """清理蛋白质 FASTA 文件，仅保留原始序列"""
    cleaned_data = {f">{seq.id}": str(seq.seq) for seq in Seq.parse(infasta, 'fasta') if seq.id}
    
    # 写入文件
    with open(infasta, 'w') as A_save:
        for seq_id, seq_str in cleaned_data.items():
            if seq_str:
                A_save.write(f"{seq_id}\n{seq_str}\n")

def press_oneProtein(methodsAs, Afilepath):
    """对蛋白质序列应用编码方法，并返回 Polars DataFrame"""
    if len(methodsAs) == 1:
        # 直接使用返回的 Polars DataFrame
        Aresult = proteinMeth.switch_prometh(proteinMeth.dictMe[methodsAs[0]], Afilepath)
        numeric_cols = [col for col in Aresult.columns if Aresult[col].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)]
        Aresult = Aresult.with_columns([pl.col(col).round(6) for col in numeric_cols])
    else:
        # 第一个方法的编码结果
        Aresult = proteinMeth.switch_prometh(proteinMeth.dictMe[methodsAs[0]], Afilepath)
        numeric_cols = [col for col in Aresult.columns if Aresult[col].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)]
        Aresult = Aresult.with_columns([pl.col(col).round(6) for col in numeric_cols])
        
        # 处理剩余方法，逐个拼接
        for method in methodsAs[1:]:
            result = proteinMeth.switch_prometh(proteinMeth.dictMe[method], Afilepath)
            numeric_cols = [col for col in result.columns if result[col].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)]
            result = result.with_columns([pl.col(col).round(6) for col in numeric_cols])
            # 丢弃 'seq_id' 列，避免重复
            result = result.drop("seq_id")
            # 横向拼接当前方法的 DataFrame
            Aresult = Aresult.hstack(result)
    return Aresult

def press_oneRNA(methodsAs, Afilepath):
    """对 RNA 序列应用编码方法，并返回 Polars DataFrame"""
    if len(methodsAs) == 1:
        # 直接使用返回的 Polars DataFrame
        Aresult = Methods_all.switch_meth(Methods_all.dictMe[methodsAs[0]], Afilepath)
       
        if Aresult is None:
            print(f"Error: switch_meth returned None for method {methodsAs[0]} with file {Afilepath}")
            return None  # 或者抛出异常：raise ValueError("switch_meth failed")
        numeric_cols = [col for col in Aresult.columns if Aresult[col].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)]
        Aresult = Aresult.with_columns([pl.col(col).round(6) for col in numeric_cols])
    else:
        # 第一个方法的编码结果
        Aresult = Methods_all.switch_meth(Methods_all.dictMe[methodsAs[0]], Afilepath)
        if Aresult is None:
            print(f"Error: switch_meth returned None for method {methodsAs[0]} with file {Afilepath}")
            return None  # 或者抛出异常：raise ValueError("switch_meth failed")
        numeric_cols = [col for col in Aresult.columns if Aresult[col].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)]
        Aresult = Aresult.with_columns([pl.col(col).round(6) for col in numeric_cols])
        
        # 处理剩余方法，独立计算每组数值列
        additional_results = []
        for method in methodsAs[1:]:
            result = Methods_all.switch_meth(Methods_all.dictMe[method], Afilepath)
            numeric_cols = [col for col in result.columns if result[col].dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Float32, pl.Float64)]
            result = result.with_columns([pl.col(col).round(6) for col in numeric_cols])
            additional_results.append(result)
        
        # 横向拼接所有结果
        Aresult = Aresult.hstack(additional_results)
    return Aresult

def RNA_protein_coding(Afastapath, Bfastapath, Interfilepath, Resultpath):
    """主函数：处理 RNA 和蛋白质序列，编码特征并保存结果"""
    # 获取所有编码方法
    methodsAs_1D = [m for m in Methods_all.dictMe.keys() if m.endswith("(1D)")]
    methodsBs_1D = [m for m in proteinMeth.dictMe.keys() if m.endswith("(1D)")]
    print("methodsAs_1D:", methodsAs_1D)
    print("methodsBs_1D:", methodsBs_1D)

    # 创建结果目录
    Resultpath = os.path.join(Resultpath, "encoding_features")
    os.makedirs(Resultpath, exist_ok=True)

    # 清理 FASTA 文件
    remove_uncorrectchacter(Afastapath)
    remove_uncorrectchacter_protein(Bfastapath)
    print("remove_uncorrectchacter is right")

    # 读取交互数据
    trainval_seq_data = pl.read_csv(Interfilepath)
    trainval_seq_data01 = trainval_seq_data.with_columns(
        pl.col("A").str.replace(">", ""),
        pl.col("B").str.replace(">", "")
    )
    tranval_A = trainval_seq_data01["A"]
    tranval_B = trainval_seq_data01["B"]

    # 编码蛋白质特征
    Bresult_F_1D = press_oneProtein(methodsBs_1D, Bfastapath)
    # 假设 Bresult_F_1D 的第一列是索引列（例如序列 ID）
    B_fea = pl.DataFrame({"B": tranval_B}).join(
        Bresult_F_1D, left_on="B", right_on=Bresult_F_1D.columns[0], how="left"
    ).fill_null(0)
    B_res = B_fea.select(pl.all().exclude("B")).to_numpy()

    # 保存蛋白质结果
    np.save(os.path.join(Resultpath, "protein_B.npy"), B_res)
    B_fea.write_csv(os.path.join(Resultpath, "protein_B.csv"))
    for n in range(1, 2):
        methodsAs_1Ds = list(itertools.combinations(methodsAs_1D, n))
        for num, methodsAs_1D01 in enumerate(methodsAs_1Ds):
            methodsAs_1D02 = list(methodsAs_1D01)
            print(f"The {num} method is starting! {methodsAs_1D02}")

            Aresult_F_1D = press_oneRNA(methodsAs_1D02, Afastapath)
            if Aresult_F_1D is None:
                print(f"Error: press_oneRNA failed for method {methodsAs_1D02} with file {Afastapath}")
                continue

            # 修改 join 键为 "seq_id"
            A_fea = pl.DataFrame({"A": tranval_A}).join(
                Aresult_F_1D, left_on="A", right_on="seq_id", how="left"
            ).fill_null(0)
            A_res = A_fea.select(pl.all().exclude("A")).to_numpy()

            method_name = methodsAs_1D01[0]
            np.save(os.path.join(Resultpath, f"{method_name}_A.npy"), A_res)
            A_fea.write_csv(os.path.join(Resultpath, f"{method_name}_A.csv"))
            print(f"The {num} method is ending!")
def make_comcod(com_n=None):
    """生成编码方法的组合列表"""
    methods_1Ds = [
        "Open reading frame (1D)", "Entropy density of transcript (1D)", "Global descriptor (1D)",
        "K-mer (1D)", "Codon related (1D)", "Pseudo protein related (1D)", "Guanine-cytosine related (1D)",
        "Nucleotide related (1D)", "Secondary structure (1D)", "EIIP based spectrum (1D)",
        "Solubility lipoaffinity (1D)", "Partition coefficient (1D)", "Polarizability refractivity (1D)",
        "Hydrogen bond related (1D)", "Topological indice (1D)", "Molecular fingerprint (1D)"
    ]
    return [methods_1Ds]  # 原代码中固定为所有方法组合

def mknpy_RNA_pro(combin2, datapath):
    """根据组合列表生成 RNA 和蛋白质的 NumPy 数据"""
    combnpysB = np.load(os.path.join(datapath, "protein_B.npy"))
    combnpysA = np.concatenate(
        [np.load(os.path.join(datapath, f"{method}_A.npy")) for method in combin2],
        axis=1
    )

    np.savetxt(os.path.join(datapath, "RNA_feature.csv"), combnpysA, fmt="%.6f", delimiter=",")
    np.savetxt(os.path.join(datapath, "pro_feature.csv"), combnpysB, fmt="%.6f", delimiter=",")
    time.sleep(5)
    exit()

def feature_combined(datapath, resultpath, com_num=16):
    """组合特征并保存结果"""
    resultpath = resultpath
    os.makedirs(resultpath, exist_ok=True)
    combination_methods = make_comcod(com_num)
    mknpy_RNA_pro(combination_methods[0], datapath)