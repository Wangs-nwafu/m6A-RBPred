#!/usr/bin/env Rscript
# ============================================================
# 69个基因组特征提取脚本
# 依赖以下R包（请用户自行安装）：
#   - BiocManager (用于安装Bioconductor包)
#   - GenomicFeatures, rtracklayer, Biostrings, predictiveFeatures
#   - matrixStats, dplyr, magrittr
# ============================================================

# 加载所有必需的包（若缺失会报错，请用户先安装）
library(GenomicFeatures)
library(rtracklayer)
library(Biostrings)
library(predictiveFeatures)
library(matrixStats)
library(dplyr)
library(magrittr)

# 构建TxDb对象（GTF文件路径请根据实际情况修改）
gtf_file <- "./example_data/AT/Araport11_GTF_genes_transposons.Mar202021_new.chr1_5.gtf"
txdb <- makeTxDbFromGFF(gtf_file)

# 特征提取函数
feature_69_extract <- function(bed_file, type, RBP_name) {
  rawPeak <- read.table(bed_file, sep = "\t", header = F, quote = "", stringsAsFactors = F)
  colnames(rawPeak)[1:6] <- c("chr", "start", "end", "gene_id", "score", "strand")
  rawPeak$chr <- paste0("chr", rawPeak$chr)
  
  grg <- GRanges(
    seqnames = rawPeak$chr,
    ranges = IRanges(start = rawPeak$start, end = rawPeak$end),
    strand = rawPeak$strand,
    gene_id = rawPeak$gene_id
  )
  
  gfeatures <- genomeDerivedFeatures(x = grg, transcriptdb = txdb)
  
  drop_cols <- c(
    "log2_dist5prime_exonicFivePrimeUTR",
    "log2_dist5prime_exonicCDS",
    "log2_dist5prime_exonicThreePrimeUTR",
    "log2_dist5prime_exonicTranscripts",
    "log2_dist5prime_intronicTranscripts",
    "log2_dist5prime_exonicGenes"
  )
  gfeatures <- gfeatures[, !(colnames(gfeatures) %in% drop_cols), drop = FALSE]
  
  gfeatures$id <- rawPeak$gene_id
  out_file <- paste0("./example_data/", RBP_name, "_", type, "_69_genome_feature.csv")
  write.table(gfeatures, out_file, row.names = F, col.names = T, sep = ",", quote = F)
}

# 运行提取
feature_69_extract("./example_data/ECT1_mature_677_dataset_all.bed", "mature", "ECT1")
