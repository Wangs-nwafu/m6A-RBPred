# m6A Reader Binding Prediction Framework

本项目包含 m⁶A reader 结合位点预测模型的核心代码与示例数据，主要包括：

- 特征提取
- 特征整合
- XGBoost模型训练与测试
- 新数据预测
- SHAP模型解释

---

# 项目结构

```text
project/
├── environment/
│   ├── feature_encode.yml
│   └── model_test.yml
│
├── 01_feature_extraction/
├── 02_model_training/
├── 03_prediction/
├── 04_interpretation/
├── 05_plot/
│
├── example_data/
└── example_result/
环境配置
1. 特征提取环境
conda env create -f environment/feature_encode.yml
conda activate feature_encode

用于：

Python序列特征提取
R基因组特征提取
2. 模型训练与SHAP分析环境
conda env create -f environment/model_test.yml
conda activate model_test

用于：

XGBoost模型训练
模型预测
SHAP分析
输入数据格式

最终输入模型的数据格式为：

746个特征列 + SampleName + Label + Split

其中：

SampleName：样本名称
Label：标签（0/1）
Split：数据集划分（train / valid / test）

示例文件：

example_data/ECT1_mature_746_dataset.csv
特征提取
1. 提取677个序列特征(提取的RNA特征储存在RNA-pro/encoding_features/RNA_feature.csv中，需要自行添加信息列，特征提取产生的样本结果顺序与原始顺序一致)
	python main.py -a ./example_data/ECT1_501_mature.fasta -b ./example_data/ECT1_protein.fasta -l ./example_data/ECT1_501_mature_interaction.csv -o ./result/
2. 提取69个基因组特征
R script extract_69_genomic_features.R
	feature_69_extract("./example_data/ECT1_mature_677_dataset_all.bed", "mature", "ECT1")
3. 特征合并
Rscript merge_features.R
	feature_69_dataset("./example_data/ECT1_mature_69_genome_feature.csv","./example_data/ECT1_mature_677_dataset.csv","./example_data/ECT1_mature_69_dataset.csv","./example_data/ECT1_mature_746_dataset.csv")
生成最终746维特征数据。

模型训练
4.model_related.ipynb
示例：

valid_define_model(
    rna_feature_file="./example_data/ECT1_mature_746_dataset.csv",
    result_file="./example_result/ECT1_mature_746_dataset_result.csv",
    feature_importance_file="./example_result/ECT1_mature_746_dataset_feature_importance.csv",
    evaluate_score_file="./example_result/ECT1_mature_746_dataset_evaluation.csv",
    model_save_path="./example_result/ECT1_mature_746_dataset_model.json",
    log_param=False
)

训练后会自动生成：

模型文件（json）
scaler文件（pkl）
特征索引文件（npy）
预测结果
特征重要性
模型评估结果



使用保存模型进行预测
示例：

predict_with_saved_model(
    new_data_file="./example_data/ECT1_mature_746_dataset.csv",
    model_path="./example_result/ECT1_mature_746_dataset_model.json",
    scaler_path="./example_result/ECT1_mature_746_dataset_scaler.pkl",
    feature_index_path="./example_result/ECT1_mature_746_dataset_feature_index.npy",
    output_result_file="./example_result/ECT1_mature_746_dataset_prediction.csv",
    has_label=True,
    flag_col=-1,
    target_flag="test",
    header=None
)


SHAP分析
示例：
shap_analysis_with_feature_selection(
    rna_feature_file="./example_data/ECT1_mature_746_dataset.csv",
    model_file="./example_result/ECT1_mature_746_dataset_model.json",
    shap_output_csv_path="./example_result/SHAP_analysis/ECT1_mature_746_shap_values.csv",
    feature_names_file="./ml_feature_746.txt"
)

SHAP分析会自动加载：
scaler文件
特征筛选索引
已训练模型
保证与训练阶段使用相同的数据处理流程。

绘图代码
不同模型比较结果保存在：

./benchmark_result.txt

对应绘图脚本：
result_compare.R