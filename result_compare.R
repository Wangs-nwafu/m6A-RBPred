result <- read.table("benchmark_result.txt", header = T, sep = "\t")
result <- result %>%
  mutate(protein_name = sapply(strsplit(Dataset, "_"), '[', 1)) %>%
  mutate(type = sapply(strsplit(Dataset, "_"), '[', 2)) %>%
  mutate(train_valid = sapply(strsplit(Dataset, "_"), '[', 4)) %>%
  mutate(test = sapply(strsplit(Dataset, "_"), '[', 5))

result[1:9, ]

########################################
#######整体比较三个模型的表现###########
########################################
library(dplyr)
library(ggplot2)
library(tidyr)

######################################################################
############ DeepFusion样本选择方式 不对样本进行分类##################
######################################################################
library(dplyr)
library(tidyr)
library(ggplot2)

plot_data <- result %>%
  filter(train_valid == "all" & test == "all") %>%
  dplyr::select(protein_name, type,
                XGBoost_AUC, m6AReader_AUC, DeepFusion_AUC,
                XGBoost_AUPRC, m6AReader_AUPRC, DeepFusion_AUPRC) %>%
  pivot_longer(
    cols = -c(protein_name, type),
    names_to = c("model", "metric"),
    names_pattern = "(.+)_(AUC|AUPRC)$",
    values_to = "value"
  ) %>%
  # 将模型名称中的 "XGBoost" 改为 "m6A-RBPred"
  mutate(model = recode(model, XGBoost = "m6A-RBPred"))

# 计算均值和标准差
stat_data <- plot_data %>%
  group_by(type, model, metric) %>%
  summarise(
    mean_val = mean(value),
    sd_val = sd(value),
    .groups = 'drop'
  ) %>%
  mutate(
    ymin = mean_val - sd_val,
    ymax = mean_val + sd_val,
    mean_label = sprintf("%.3f", mean_val)
  )

# 蛋白数量 → 形状
n_proteins <- length(unique(plot_data$protein_name))
shape_values <- c(15:19, 21:25)[1:n_proteins]

# 绘图
ggplot() +
  geom_col(
    data = stat_data,
    aes(x = model, y = mean_val, fill = model),
    width = 0.5,
    alpha = 0.7,
    position = position_dodge(0.8)
  ) +
  geom_text(
    data = stat_data,
    aes(x = model, y = mean_val, label = mean_label),
    vjust = 7.5,
    size = 5,
    fontface = "bold",
    color = "black"
  ) +
  geom_errorbar(
    data = stat_data,
    aes(x = model, ymin = ymin, ymax = ymax),
    width = 0.2,
    linewidth = 0.8,
    color = "#333333",
    position = position_dodge(0.8)
  ) +
  geom_jitter(
    data = plot_data,
    aes(x = model, y = value, shape = protein_name),
    width = 0.15,
    height = 0,
    size = 2.5,
    alpha = 0.9
  ) +
  facet_grid(
    rows = vars(metric),
    cols = vars(type),
    scales = "free_y"
  ) +
  # x轴标签：使用 Unicode 上标 6，保持基线对齐
  scale_x_discrete(
    labels = c(
      "m6AReader"   = "m⁶A Reader",
      "m6A-RBPred"  = "m⁶A‑RBPred",   # 新模型名称，6上标
      "DeepFusion"  = "DeepFusion"
    )
  ) +
  # 图例标签：同样使用 Unicode 上标
  scale_fill_manual(
    values = c(
      "m6AReader"   = "#66C2A5",
      "m6A-RBPred"  = "#FC8D62",
      "DeepFusion"  = "#8DA0CB"
    ),
    labels = c(
      "m6AReader"   = "m⁶A Reader",
      "m6A-RBPred"  = "m⁶A‑RBPred",
      "DeepFusion"  = "DeepFusion"
    ),
    name = "模型类型"
  ) +
  scale_shape_manual(values = shape_values, name = "蛋白名称") +
  labs(
    title = "Model Comparison: AUPRC / AUC",
    subtitle = "柱状图：组均值 | 误差棒：标准差 | 散点：单个蛋白表现",
    x = NULL,
    y = "Values",
    caption = ""
  ) +
  theme_bw(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 17, color = "black"),
    plot.subtitle = element_text(hjust = 0.5, color = "gray40", size = 15),
    strip.background = element_rect(fill = "#f0f0f0", color = "gray80", linewidth = 15),
    legend.position = "bottom",
    legend.box = "horizontal",
    legend.title = element_text(face = "bold", size = 15),
    legend.text = element_text(size = 14),
    legend.spacing.y = unit(-4, "pt"),
    legend.box.margin = margin(t = 0, r = 0, b = 0, l = 0),
    axis.text.x = element_text(angle = 0, hjust = 0.5, color = "black", size = 15),
    axis.text.y = element_text(color = "black", size = 15),
    axis.title = element_text(face = "bold", size = 15)
  )