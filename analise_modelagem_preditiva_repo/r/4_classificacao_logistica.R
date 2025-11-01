library(caret); library(pROC); prep <- readRDS("cls_prepared.rds")
fit <- train(target ~ ., data = prep$train, method="glm", family="binomial",
             trControl=trainControl(method="cv", number=5, classProbs=TRUE, summaryFunction=twoClassSummary),
             metric="ROC")
prob <- predict(fit, prep$test, type="prob")[,2]; pred <- ifelse(prob>0.5,1,0)
cm <- confusionMatrix(factor(pred,levels=c(0,1)), factor(prep$test$target,levels=c(0,1)), positive="1")
rocobj <- roc(prep$test$target, prob); print(cm); print(auc(rocobj))
