library(readr); library(glmnet); library(Metrics)
prep <- readRDS("reg_prepared.rds"); Xtr <- as.matrix(prep$train[, c('x1','x2','x3')]); ytr <- prep$train$y
Xte <- as.matrix(prep$test[, c('x1','x2','x3')]); yte <- prep$test$y
ols <- lm(ytr ~ Xtr); pred_ols <- as.numeric(cbind(1,Xte) %*% coef(ols))
cv_lasso <- cv.glmnet(Xtr, ytr, alpha=1, nfolds=5); pred_lasso <- as.numeric(predict(cv_lasso, s="lambda.min", newx=Xte))
cat(sprintf("OLS RMSE=%.3f | Lasso RMSE=%.3f\n", rmse(yte, pred_ols), rmse(yte, pred_lasso)))
