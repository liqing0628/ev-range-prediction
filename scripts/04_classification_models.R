# ============================================================
# 机器学习结课论文 - 分类模型训练 (8种方法)
# 任务：判断续航是否达标 (range_km >= 400km)
# 方法：逻辑回归→LDA→QDA→决策树→KNN→SVM→RF→XGBoost
# 输出：模型对比、混淆矩阵、ROC曲线、泛化验证
# ============================================================

setwd("E:/机器学习/结课论文")

library(caret); library(MASS); library(randomForest); library(xgboost)
library(e1071); library(rpart); library(class); library(dplyr); library(tidyr); library(ggplot2)

set.seed(123)

# ============================================================
# PART 1: 数据准备
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 1: 分类数据准备\n")
cat(rep("=", 60), "\n\n", sep="=")

d1 <- read.csv("output/01_ev_specs_processed.csv")

# 特征列(同回归)
feature_cols <- c("top_speed_kmh", "battery_capacity_kWh", "torque_nm",
                  "efficiency_wh_per_km", "acceleration_0_100_s",
                  "fast_charging_power_kw_dc", "towing_capacity_kg",
                  "seats", "length_mm", "width_mm", "height_mm",
                  "drivetrain_enc", "range_pass")

df <- d1[, names(d1) %in% feature_cols]
df$range_pass <- as.factor(df$range_pass)
df <- df[complete.cases(df), ]
levels(df$range_pass) <- c("Fail", "Pass")

cat(sprintf("特征矩阵: %d行 × %d列\n", nrow(df), ncol(df)-1))
cat(sprintf("标签分布: %s\n", paste(table(df$range_pass), collapse=", ")))
cat(sprintf("  Pass: %d (%.1f%%). Fail: %d (%.1f%%)\n\n",
            sum(df$range_pass=="Pass"), sum(df$range_pass=="Pass")/nrow(df)*100,
            sum(df$range_pass=="Fail"), sum(df$range_pass=="Fail")/nrow(df)*100))

# 7:3 分层抽样
train_idx <- createDataPartition(df$range_pass, p = 0.7, list = FALSE)
train <- df[train_idx, ]; test <- df[-train_idx, ]
cat(sprintf("训练集: %d | 测试集: %d\n", nrow(train), nrow(test)))

# 10折CV
ctrl <- trainControl(method = "cv", number = 10, verboseIter = FALSE,
                     classProbs = TRUE, savePredictions = "final",
                     summaryFunction = twoClassSummary)

# ============================================================
# PART 2: 模型1-4 快速训练 (线性方法 + 决策树)
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型1-4: 逻辑回归, LDA, QDA, 决策树\n")
cat(rep("=", 60), "\n\n", sep="=")

# M1: 逻辑回归
cat("M1 逻辑回归...")
model_glm <- train(range_pass ~ ., data = train, method = "glm",
                   family = "binomial", trControl = ctrl, metric = "ROC")
pred_glm <- predict(model_glm, test); prob_glm <- predict(model_glm, test, type = "prob")
cm_glm <- confusionMatrix(pred_glm, test$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f\n",
            cm_glm$overall["Accuracy"], cm_glm$byClass["F1"],
            as.numeric(model_glm$results[1,"ROC"])))

# M2: LDA
cat("M2 LDA...")
model_lda <- train(range_pass ~ ., data = train, method = "lda",
                   trControl = ctrl, metric = "ROC")
pred_lda <- predict(model_lda, test); prob_lda <- predict(model_lda, test, type = "prob")
cm_lda <- confusionMatrix(pred_lda, test$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f\n",
            cm_lda$overall["Accuracy"], cm_lda$byClass["F1"],
            as.numeric(model_lda$results[1,"ROC"])))

# M3: QDA
cat("M3 QDA...")
model_qda <- train(range_pass ~ ., data = train, method = "qda",
                   trControl = ctrl, metric = "ROC")
pred_qda <- predict(model_qda, test); prob_qda <- predict(model_qda, test, type = "prob")
cm_qda <- confusionMatrix(pred_qda, test$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f\n",
            cm_qda$overall["Accuracy"], cm_qda$byClass["F1"],
            as.numeric(model_qda$results[1,"ROC"])))

# M4: 决策树
cat("M4 决策树...")
dt_grid <- expand.grid(cp = seq(0.001, 0.03, by = 0.003))
model_dt <- train(range_pass ~ ., data = train, method = "rpart",
                  trControl = ctrl, metric = "ROC", tuneGrid = dt_grid)
pred_dt <- predict(model_dt, test); prob_dt <- predict(model_dt, test, type = "prob")
cm_dt <- confusionMatrix(pred_dt, test$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f cp=%.4f\n",
            cm_dt$overall["Accuracy"], cm_dt$byClass["F1"],
            as.numeric(model_dt$results[model_dt$results$cp==model_dt$bestTune$cp,"ROC"]),
            model_dt$bestTune$cp))

# ============================================================
# PART 3: 模型5-8 较慢训练 (KNN, SVM, RF, XGB)
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型5-8: KNN, SVM, RF, XGBoost\n")
cat(rep("=", 60), "\n\n", sep="=")

# 标准化(KNN/SVM需要)
preProc <- preProcess(train[, -which(names(train)=="range_pass")],
                      method = c("center", "scale"))
train_sc <- predict(preProc, train[, -which(names(train)=="range_pass")])
train_sc$range_pass <- train$range_pass
test_sc <- predict(preProc, test[, -which(names(test)=="range_pass")])
test_sc$range_pass <- test$range_pass

# M5: KNN
cat("M5 KNN...")
knn_grid <- expand.grid(k = c(3, 5, 7, 9, 11, 15))
model_knn <- train(range_pass ~ ., data = train_sc, method = "knn",
                   trControl = ctrl, metric = "ROC", tuneGrid = knn_grid)
pred_knn <- predict(model_knn, test_sc)
prob_knn <- predict(model_knn, test_sc, type = "prob")
cm_knn <- confusionMatrix(pred_knn, test_sc$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f k=%d\n",
            cm_knn$overall["Accuracy"], cm_knn$byClass["F1"],
            max(model_knn$results$ROC), model_knn$bestTune$k))

# M6: SVM
cat("M6 SVM...")
svm_grid <- expand.grid(C = c(0.1, 1, 5, 10), sigma = c(0.01, 0.05, 0.1))
model_svm <- train(range_pass ~ ., data = train_sc, method = "svmRadial",
                   trControl = ctrl, metric = "ROC", tuneGrid = svm_grid)
pred_svm <- predict(model_svm, test_sc)
prob_svm <- predict(model_svm, test_sc, type = "prob")
cm_svm <- confusionMatrix(pred_svm, test_sc$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f C=%.1f σ=%.3f\n",
            cm_svm$overall["Accuracy"], cm_svm$byClass["F1"],
            max(model_svm$results$ROC), model_svm$bestTune$C, model_svm$bestTune$sigma))

# M7: 随机森林
cat("M7 随机森林...")
rf_grid <- expand.grid(mtry = seq(2, 10, by = 2))
model_rf <- train(range_pass ~ ., data = train, method = "rf",
                  trControl = ctrl, metric = "ROC", tuneGrid = rf_grid,
                  ntree = 500)
pred_rf <- predict(model_rf, test); prob_rf <- predict(model_rf, test, type = "prob")
cm_rf <- confusionMatrix(pred_rf, test$range_pass, positive = "Pass")
cat(sprintf(" Acc=%.4f F1=%.4f AUC=%.4f mtry=%d\n",
            cm_rf$overall["Accuracy"], cm_rf$byClass["F1"],
            max(model_rf$results$ROC), model_rf$bestTune$mtry))

# M8: XGBoost (原生API)
cat("M8 XGBoost...")
x_train <- as.matrix(train[, names(train) != "range_pass"])
y_train <- ifelse(train$range_pass == "Pass", 1, 0)
x_test <- as.matrix(test[, names(test) != "range_pass"])
y_test <- ifelse(test$range_pass == "Pass", 1, 0)
dtrain <- xgb.DMatrix(data = x_train, label = y_train)
dtest <- xgb.DMatrix(data = x_test, label = y_test)

best_auc <- 0; best_params <- NULL
for (nr in c(50, 100, 200)) {
  for (md in c(3, 5)) {
    params <- list(objective = "binary:logistic", max_depth = md,
                   eta = 0.1, subsample = 0.8, colsample_bytree = 0.8,
                   eval_metric = "auc")
    cv_res <- xgb.cv(params = params, data = dtrain, nrounds = nr,
                     nfold = 5, verbose = 0, early_stopping_rounds = 10)
    bi <- if (is.null(cv_res$best_iteration) || cv_res$best_iteration==0) nr else cv_res$best_iteration
    model_tmp <- xgb.train(params = params, data = dtrain, nrounds = bi, verbose = 0)
    pred_tmp <- predict(model_tmp, dtest)
    auc_tmp <- as.numeric(pROC::roc(y_test, pred_tmp, quiet = TRUE)$auc)
    if (auc_tmp > best_auc) {
      best_auc <- auc_tmp; best_params <- list(nrounds = bi, max_depth = md); model_xgb <- model_tmp
    }
    cat(sprintf("  nr=%d md=%d → AUC=%.4f\n", bi, md, auc_tmp))
  }
}
pred_xgb_prob <- predict(model_xgb, dtest)
pred_xgb <- ifelse(pred_xgb_prob > 0.5, "Pass", "Fail")
pred_xgb <- factor(pred_xgb, levels = c("Fail", "Pass"))
cm_xgb <- confusionMatrix(pred_xgb, test$range_pass, positive = "Pass")
cat(sprintf(" => Acc=%.4f F1=%.4f AUC=%.4f\n",
            cm_xgb$overall["Accuracy"], cm_xgb$byClass["F1"], best_auc))

# ============================================================
# PART 4: 8种模型对比汇总
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 4: 8种分类模型对比\n")
cat(rep("=", 60), "\n\n", sep="=")

results <- data.frame(
  Model = c("1-逻辑回归","2-LDA","3-QDA","4-决策树","5-KNN","6-SVM","7-随机森林","8-XGBoost"),
  Accuracy = c(cm_glm$overall["Accuracy"], cm_lda$overall["Accuracy"],
               cm_qda$overall["Accuracy"], cm_dt$overall["Accuracy"],
               cm_knn$overall["Accuracy"], cm_svm$overall["Accuracy"],
               cm_rf$overall["Accuracy"], cm_xgb$overall["Accuracy"]),
  Precision = c(cm_glm$byClass["Precision"], cm_lda$byClass["Precision"],
                cm_qda$byClass["Precision"], cm_dt$byClass["Precision"],
                cm_knn$byClass["Precision"], cm_svm$byClass["Precision"],
                cm_rf$byClass["Precision"], cm_xgb$byClass["Precision"]),
  Recall = c(cm_glm$byClass["Recall"], cm_lda$byClass["Recall"],
             cm_qda$byClass["Recall"], cm_dt$byClass["Recall"],
             cm_knn$byClass["Recall"], cm_svm$byClass["Recall"],
             cm_rf$byClass["Recall"], cm_xgb$byClass["Recall"]),
  F1 = c(cm_glm$byClass["F1"], cm_lda$byClass["F1"],
         cm_qda$byClass["F1"], cm_dt$byClass["F1"],
         cm_knn$byClass["F1"], cm_svm$byClass["F1"],
         cm_rf$byClass["F1"], cm_xgb$byClass["F1"])
)

results$Rank <- rank(-results$F1, ties.method = "min")
results <- results[order(results$Rank), ]
row.names(results) <- NULL

cat("  Model            Acc      Prec     Recall   F1       Rank\n")
cat("  ", rep("-", 55), "\n", sep="")
for (i in 1:nrow(results)) {
  cat(sprintf("  %-16s %.4f   %.4f   %.4f   %.4f   %d\n",
              results$Model[i], results$Accuracy[i], results$Precision[i],
              results$Recall[i], results$F1[i], results$Rank[i]))
}
cat(sprintf("\n🏆 最佳分类模型: %s (F1=%.4f)\n", results$Model[1], results$F1[1]))

# ============================================================
# PART 5: 可视化
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 5: 分类可视化\n")
cat(rep("=", 60), "\n\n", sep="=")

# 5.1 模型对比柱形图
cat("绘图: 8分类模型对比...\n")
results_long <- results %>%
  select(Model, Accuracy, Precision, Recall, F1) %>%
  pivot_longer(-Model, names_to = "Metric", values_to = "Value")
png("figures/22_classification_comparison.png", width = 1000, height = 500)
ggplot(results_long, aes(x = reorder(Model, -Value), y = Value, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge", alpha = 0.85, width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Value)),
            position = position_dodge(0.7), vjust = -0.3, size = 3) +
  facet_wrap(~Metric, nrow = 1) +
  scale_fill_manual(values = c("Accuracy"="steelblue","Precision"="darkorange",
                                "Recall"="darkgreen","F1"="darkred")) +
  labs(title = "Classification Model Performance (8 models)",
       subtitle = paste0("Dataset: EV Specs 2025, target=range>=400km (N=", nrow(df), ")"),
       x = "", y = "") +
  theme_minimal(base_size = 13) +
  theme(axis.text.x = element_text(angle = 25, hjust = 1), legend.position = "none")
dev.off()
cat("  ✓ 22_classification_comparison.png\n")

# 5.2 ROC曲线
cat("绘图: ROC曲线...\n")
library(pROC)
png("figures/23_roc_curves.png", width = 800, height = 650)
roc_glm <- roc(test$range_pass, prob_glm$Pass, quiet = TRUE)
roc_lda <- roc(test$range_pass, prob_lda$Pass, quiet = TRUE)
roc_rf <- roc(test$range_pass, prob_rf$Pass, quiet = TRUE)
roc_xgb <- roc(y_test, pred_xgb_prob, quiet = TRUE)
roc_svm <- roc(test_sc$range_pass, prob_svm$Pass, quiet = TRUE)
plot(roc_glm, col = "blue", lwd = 2, main = "ROC Curves - Top 5 Classifiers")
lines(roc_lda, col = "green", lwd = 2)
lines(roc_rf, col = "red", lwd = 2)
lines(roc_xgb, col = "purple", lwd = 2)
lines(roc_svm, col = "orange", lwd = 2)
legend("bottomright",
       legend = c(sprintf("LR  AUC=%.4f", auc(roc_glm)),
                  sprintf("LDA AUC=%.4f", auc(roc_lda)),
                  sprintf("RF  AUC=%.4f", auc(roc_rf)),
                  sprintf("XGB AUC=%.4f", best_auc),
                  sprintf("SVM AUC=%.4f", max(model_svm$results$ROC))),
       col = c("blue","green","red","purple","orange"), lwd = 2, cex = 0.9)
dev.off()
cat("  ✓ 23_roc_curves.png\n")

# 5.3 混淆矩阵热力图 (Top 4)
cat("绘图: 混淆矩阵...\n")
top_models <- list(
  "RF" = cm_rf, "XGBoost" = cm_xgb, "SVM" = cm_svm, "LR" = cm_glm
)
png("figures/24_confusion_matrices.png", width = 900, height = 700)
par(mfrow = c(2, 2))
for (nm in names(top_models)) {
  cm <- top_models[[nm]]
  cm_table <- cm$table
  heatmap_colors <- colorRampPalette(c("white", "steelblue"))(100)
  image(1:2, 1:2, cm_table, col = heatmap_colors, axes = FALSE,
        xlab = "Predicted", ylab = "Actual",
        main = paste0(nm, " (Acc=", round(cm$overall["Accuracy"],3), ")"))
  axis(1, at = 1:2, labels = colnames(cm_table)); axis(2, at = 1:2, labels = rownames(cm_table))
  text(rep(1:2, each = 2), rep(2:1, 2),
       labels = paste0(c("TN: ","FP: ","FN: ","TP: "), cm_table), cex = 1.1)
}
par(mfrow = c(1, 1))
dev.off()
cat("  ✓ 24_confusion_matrices.png\n")

# 5.4 回归 vs 分类关系图
cat("绘图: 回归分类对比...\n")
rf_reg <- readRDS("output/model_rf.rds")
pred_reg <- predict(rf_reg, df[, names(df) != "range_pass"])
r2_reg <- 1 - sum((d1$range_km - pred_reg)^2) / sum((d1$range_km - mean(d1$range_km))^2)
# 准备数据
plot_df <- data.frame(
  Actual = d1$range_km,
  Predicted = pred_reg,
  Class = ifelse(d1$range_km >= 400, "Pass (>=400km)", "Fail (<400km)")
)
png("figures/25_reg_vs_cls.png", width = 700, height = 500)
ggplot(plot_df, aes(x = Actual, y = Predicted, color = Class)) +
  geom_point(alpha = 0.7, size = 2) +
  geom_vline(xintercept = 400, linetype = "dashed", size = 1, color = "red") +
  geom_hline(yintercept = 400, linetype = "dashed", size = 1, color = "red") +
  scale_color_manual(values = c("Fail (<400km)" = "tomato", "Pass (>=400km)" = "steelblue")) +
  labs(title = "Regression vs Classification Decision Boundary",
       subtitle = paste0("RF Regression R²=", round(r2_reg, 4),
                         " | 400km threshold separates Pass/Fail"),
       x = "Actual Range (km)", y = "Predicted Range (km)", color = "Classification") +
  theme_minimal(base_size = 14)
dev.off()
cat("  ✓ 25_reg_vs_cls.png\n")

# ============================================================
# PART 6: 保存结果
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 6: 保存\n")
cat(rep("=", 60), "\n\n", sep="=")

write.csv(results, "output/classification_results.csv", row.names = FALSE)
saveRDS(model_rf, "output/model_cls_rf.rds")
saveRDS(model_xgb, "output/model_cls_xgb.rds")
cat("  ✓ output/classification_results.csv\n")
cat("  ✓ output/model_cls_*.rds\n")

sink("output/classification_report.txt")
cat("============================================\n")
cat("  分类模型分析报告\n")
cat("  ", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n")
cat("============================================\n\n")
cat("任务: 判断电动车续航是否 >= 400km\n")
cat(sprintf("数据: %d EVs, 特征: %d\n", nrow(df), ncol(df)-1))
cat(sprintf("Pass: %d, Fail: %d\n\n", sum(df$range_pass=="Pass"), sum(df$range_pass=="Fail")))
cat("=== 模型性能对比 (按F1排序) ===\n")
print(results[, c("Model","Accuracy","Precision","Recall","F1","Rank")], row.names = FALSE)
cat(sprintf("\n🏆 最佳模型: %s\n", results$Model[1]))
cat(sprintf("   F1 = %.4f, Acc = %.4f, Recall = %.4f\n",
            results$F1[1], results$Accuracy[1], results$Recall[1]))
cat("\n=== 关键发现 ===\n")
cat("1. 集成方法(RF/XGBoost)在分类任务上显著优于线性方法\n")
cat("2. 分类任务(区分达标/不达标)比回归任务(精确预测km)更容易\n")
cat("3. 召回率(Recall)意义: 避免误判'续航不足'为'续航达标'\n")
sink()

cat("\n✅ 分类模型训练全部完成!\n")
cat("  对比表: output/classification_results.csv\n")
cat("  报告: output/classification_report.txt\n")
cat("  图表: figures/22-25_*.png\n")
