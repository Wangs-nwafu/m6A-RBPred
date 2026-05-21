
feature_69_dataset <- function(feature_69_file,feature_677_file,feature_69_dataset_file,feature_746_dataset_file){
  feature_69 <- read.table(feature_69_file,header = T,sep = ",")
  feature_677_dataset <- read.table(feature_677_file,header = F,sep = ",")
  dataset_infor <- feature_677_dataset[,678:680]
  colnames(dataset_infor) <- c("id","Label","Split")
  feature_69 <- left_join(feature_69,dataset_infor,"id")
  write.table(feature_69,feature_69_dataset_file,row.names = F,quote = F,col.names = F,sep = ",")
  
  ####去掉最后两列
  feature_677_dataset <- feature_677_dataset[,-680]
  feature_677_dataset <- feature_677_dataset[,-679]
  names(feature_677_dataset)[names(feature_677_dataset)=="V678"] <- "id"
  feature_746 <- left_join(feature_677_dataset,feature_69,"id")
  ###调整顺序，最后三列为id,Label,Split
  feature_746_infor <- feature_746[,c("id","Label","Split")]
  feature_746_feature <- feature_746 %>%
    mutate(id = NULL,
           Label = NULL,
           Split = NULL)
  feature_746_dataset <- cbind(feature_746_feature,feature_746_infor)
  write.table(feature_746_dataset,feature_746_dataset_file,row.names = F,quote = F,col.names = F,sep = ",")
}

feature_69_dataset("./example_data/ECT1_mature_69_genome_feature.csv","./example_data/ECT1_mature_677_dataset.csv","./example_data/ECT1_mature_69_dataset.csv","./example_data/ECT1_mature_746_dataset.csv")
