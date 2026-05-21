#!/usr/bin/env python
"""Calculate structural features (SS, EIIP, ORF) from RNA sequences using LncFinder"""

import os
import polars as pl
import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter

# 启用 pandas 到 R 的自动转换
pandas2ri.activate()

def call_r_function(func_name, fastapath, r_script):
    """通用函数：调用 R 函数并返回 Polars DataFrame"""
    try:
        if not os.path.exists(fastapath):
            raise FileNotFoundError(f"Input FASTA file not found: {fastapath}")

        # 执行 R 脚本并调用函数
        robjects.r(r_script)
        result = robjects.r[func_name](robjects.r['demo_DNA.seq'])
        if result is robjects.NULL:
            print(f"R function {func_name} returned NULL for {fastapath}")
            return None
        
        # 使用 localconverter 确保转换为 pandas DataFrame
        with localconverter(robjects.default_converter + pandas2ri.converter):
            pandas_df = robjects.conversion.rpy2py(result)
        
        # 转换为 polars DataFrame
        return pl.from_pandas(pandas_df)
    except Exception as e:
        print(f"Error in R function {func_name}: {str(e)}")
        return None

def extract_SSfeatures(fastapath):
    """提取二级结构特征"""
    r_script = '''
        library(LncFinder)
        library(seqinr)
        demo_DNA.seq <- seqinr::read.fasta("{fastapath}",as.string = TRUE)
        extract_SSfeatures <- function(demo_DNA.seq) {{
            suppressMessages({{
                Seqs <- LncFinder::run_RNAfold(demo_DNA.seq, RNAfold.path = "RNAfold", parallel.cores = -1)
                result_2 <- LncFinder::extract_features(Seqs, label = NULL, SS.features = TRUE, 
                        format = "SS", frequencies.file = "human", parallel.cores = -1)
                res2 <- as.data.frame(result_2[, c(12:19), drop = FALSE])
                # 显式添加序列名作为列
                res2$seq_id <- names(demo_DNA.seq)
                return(res2)
            }})
        }}
    '''.format(fastapath=fastapath)
    
    result = call_r_function('extract_SSfeatures', fastapath, r_script)
    if result is None or result.is_empty():
        return pl.DataFrame({
            "seq_id": pl.Series([], dtype=pl.Utf8),
            "SLDLD: Structural logarithm distance to lncRNA of acguD": pl.Series([], dtype=pl.Float64),
            "SLDPD: Structural logarithm distance to pcRNA of acguD": pl.Series([], dtype=pl.Float64),
            "SLDRD: Structural logarithm distance acguD ratio": pl.Series([], dtype=pl.Float64),
            "SLDLN: Structural logarithm distance to lncRNA of acguACGU": pl.Series([], dtype=pl.Float64),
            "SLDPN: Structural logarithm distance to pcRNA of acguACGU": pl.Series([], dtype=pl.Float64),
            "SLDRN: Structural logarithm distance acguACGU ratio": pl.Series([], dtype=pl.Float64),
            "SDMFE: Secondary structural minimum free energy": pl.Series([], dtype=pl.Float64),
            "SFPUS: Secondary structural UP frequency paired-unpaired": pl.Series([], dtype=pl.Float64)
        })

    # 重命名列，确保 seq_id 在第一列
    result.columns = [
        "SLDLD: Structural logarithm distance to lncRNA of acguD",
        "SLDPD: Structural logarithm distance to pcRNA of acguD",
        "SLDRD: Structural logarithm distance acguD ratio",
        "SLDLN: Structural logarithm distance to lncRNA of acguACGU",
        "SLDPN: Structural logarithm distance to pcRNA of acguACGU",
        "SLDRN: Structural logarithm distance acguACGU ratio",
        "SDMFE: Secondary structural minimum free energy",
        "SFPUS: Secondary structural UP frequency paired-unpaired",
        "seq_id"  # seq_id 作为最后一列
    ]
    # 调整列顺序，将 seq_id 移到第一列
    return result.select(["seq_id"] + [col for col in result.columns if col != "seq_id"])


def makeEIIP(fastapath):
    """计算 EIIP 特征"""
    # 修正后的 R 脚本
    r_script = '''
        library(LncFinder)
        library(seqinr)
        demo_DNA.seq <- seqinr::read.fasta("{fastapath}")
        makeEIIP <- function(demo_DNA.seq) {{
            result_1 <- compute_EIIP(
                demo_DNA.seq,
                label = NULL,
                spectrum.percent = 0.1,
                quantile.probs = seq(0, 1, 0.25)
            )
            res1 <- as.data.frame(result_1)
            res1$seq_id <- names(demo_DNA.seq)
            return(res1)
        }}
    '''.format(fastapath=fastapath)
    result = call_r_function('makeEIIP', fastapath, r_script)
    if result is None or result.is_empty():
        return pl.DataFrame({
            "seq_id": pl.Series([], dtype=pl.Utf8),
            "EipSP: Electron-ion interaction pseudopotential signal peak": pl.Series([], dtype=pl.Float64),
            "EipAP: Electron-ion interaction pseudopotential average power": pl.Series([], dtype=pl.Float64),
            "EiSNR: Electron-ion interaction pseudopotential signal/noise ratio": pl.Series([], dtype=pl.Float64),
            "EiPS0: Electron-ion interaction pseudopotential spectrum 0": pl.Series([], dtype=pl.Float64),
            "EiPS1: Electron-ion interaction pseudopotential spectrum 0.25": pl.Series([], dtype=pl.Float64),
            "EiPS2: Electron-ion interaction pseudopotential spectrum 0.5": pl.Series([], dtype=pl.Float64),
            "EiPS3: Electron-ion interaction pseudopotential spectrum 0.75": pl.Series([], dtype=pl.Float64),
            "EiPS4: Electron-ion interaction pseudopotential spectrum 1": pl.Series([], dtype=pl.Float64)
        })

    result.columns = [
        "EipSP: Electron-ion interaction pseudopotential signal peak",
        "EipAP: Electron-ion interaction pseudopotential average power",
        "EiSNR: Electron-ion interaction pseudopotential signal/noise ratio",
        "EiPS0: Electron-ion interaction pseudopotential spectrum 0",
        "EiPS1: Electron-ion interaction pseudopotential spectrum 0.25",
        "EiPS2: Electron-ion interaction pseudopotential spectrum 0.5",
        "EiPS3: Electron-ion interaction pseudopotential spectrum 0.75",
        "EiPS4: Electron-ion interaction pseudopotential spectrum 1",
        "seq_id"
    ]
    return result.select(["seq_id"] + [col for col in result.columns if col != "seq_id"])

def makeORFEucDist(fastapath):
    """计算 ORF 特征，与 interaction$A 的 ID 数量一致"""
    cds_path = os.path.abspath('./methods/Data/gencode.v34.pc_transcripts_test.fa')
    lnc_path = os.path.abspath('./methods/Data/gencode.v34.lncRNA_transcripts_test.fa')
    for ref_file in [cds_path, lnc_path]:
        if not os.path.exists(ref_file):
            raise FileNotFoundError(f"Reference file not found: {ref_file}")

    r_script = '''
        library(LncFinder)
        library(seqinr)
        demo_DNA.seq <- seqinr::read.fasta("{fastapath}", as.string = TRUE)
        makeORFEucDist <- function(demo_DNA.seq) {{
            cds.seq <- seqinr::read.fasta("{cds_path}", as.string = TRUE)
            lncRNA.seq <- seqinr::read.fasta("{lnc_path}")
            referFreq <- LncFinder::make_referFreq(
                cds.seq,
                lncRNA.seq,
                k = 6,
                step = 1,
                alphabet = c("a", "c", "g", "t"),
                on.orf = TRUE,
                ignore.illegal = TRUE
            )
            
            EucDis <- LncFinder::compute_EucDistance(
                demo_DNA.seq,
                label = NULL,
                referFreq,
                k = 6,
                step = 1,
                alphabet = c("a", "c", "g", "t"),
                on.ORF = TRUE,
                auto.full = FALSE,
                parallel.cores = -1
            )
            LogDistance <- LncFinder::compute_LogDistance(
                demo_DNA.seq,
                label = NULL,
                referFreq,
                k = 6,
                step = 1,
                alphabet = c("a", "c", "g", "t"),
                on.ORF = TRUE,
                auto.full = FALSE,
                parallel.cores = -1
            )
            hexamerScore <- LncFinder::compute_hexamerScore(
                demo_DNA.seq,
                label = NULL,
                referFreq,
                k = 6,
                step = 1,
                alphabet = c("a", "c", "g", "t"),
                on.ORF = TRUE,
                auto.full = FALSE,
                parallel.cores = -1
            )
            
            # 创建基础数据框
            all_ids <- names(demo_DNA.seq)
            result <- data.frame(seq_id = all_ids, stringsAsFactors = FALSE)
            
            # 使用 seq_id 合并
            result <- merge(result, EucDis, by.x = "seq_id", by.y = "row.names", all.x = TRUE)
            result <- merge(result, LogDistance, by.x = "seq_id", by.y = "row.names", all.x = TRUE)
            result <- merge(result, hexamerScore, by.x = "seq_id", by.y = "row.names", all.x = TRUE)
            
            # 用 0 填充 NA
            for (col in names(result)) {{
                if (is.numeric(result[[col]])) {{
                    result[[col]][is.na(result[[col]])] <- 0
                }}
            }}
            
            return(result)
        }}
    '''.format(fastapath=fastapath, cds_path=cds_path, lnc_path=lnc_path)
    
    result = call_r_function('makeORFEucDist', fastapath, r_script)
    
    if result is None or result.is_empty():
        print(f"makeORFEucDist failed for {fastapath}. Check R output above.")
        return pl.DataFrame({
            "seq_id": pl.Series([], dtype=pl.Utf8),
            "EucDist.LNC_orf": pl.Series([], dtype=pl.Float64),
            "EucDist.PCT_orf": pl.Series([], dtype=pl.Float64),
            "EucDist.Ratio_orf": pl.Series([], dtype=pl.Float64),
            "LogDist.LNC_orf": pl.Series([], dtype=pl.Float64),
            "LogDist.PCT_orf": pl.Series([], dtype=pl.Float64),
            "LogDist.Ratio_orf": pl.Series([], dtype=pl.Float64),
            "Hexamer.Score_orf": pl.Series([], dtype=pl.Float64)
        })
    
    # 重命名列
    result.columns = [
        "seq_id",  # 先保留原始 seq_id
        "EucDist.LNC_orf",
        "EucDist.PCT_orf",
        "EucDist.Ratio_orf",
        "LogDist.LNC_orf",
        "LogDist.PCT_orf",
        "LogDist.Ratio_orf",
        "Hexamer.Score_orf"
    ]
    
    # 调整列顺序
    return result.select(["seq_id"] + [col for col in result.columns if col != "seq_id"])


# 示例调用（根据需要调整）
# if __name__ == "__main__":
#     fastapath = "./test/test.fasta"
#     result_ss = extract_SSfeatures(fastapath)
#     result_eiip = makeEIIP(fastapath)
#     result_orf = makeORFEucDist(fastapath)
#     print("SS Features:", result_ss)
#     print("EIIP Features:", result_eiip)
#     print("ORF Features:", result_orf)