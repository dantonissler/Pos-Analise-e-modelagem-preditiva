library(readr); library(caret); library(dplyr)
reg <- read_csv("data/synthetic_regression.csv")
cls <- read_csv("data/synthetic_classification.csv")
set.seed(42)
idx_reg <- createDataPartition(reg$y, p = 0.8, list = FALSE)
reg_train <- reg[idx_reg, ]; reg_test <- reg[-idx_reg, ]
idx_cls <- createDataPartition(cls$target, p = 0.8, list = FALSE)
cls_train <- cls[idx_cls, ]; cls_test <- cls[-idx_cls, ]
preproc_reg <- preProcess(reg_train %>% select(-y), method = c("center", "scale"))
preproc_cls <- preProcess(cls_train %>% select(-target), method = c("center", "scale"))
saveRDS(list(train=reg_train,test=reg_test,preproc=preproc_reg),"reg_prepared.rds")
saveRDS(list(train=cls_train,test=cls_test,preproc=preproc_cls),"cls_prepared.rds")
