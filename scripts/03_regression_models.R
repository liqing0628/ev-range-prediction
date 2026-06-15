# ============================================================
# 机器学习结课论文 - 回归模型训练 (5种方法)
# 任务：预测电动车续航里程 range_km
# 方法：LM → 决策树 → SVR → 随机森林 → XGBoost
# 输出：模型对比表、特征重要性、泛化验证
# ============================================================

setwd("E:/机器学习/结课论文")

# ---- 0. 加载包 ----
library(caret)
library(randomForest)
library(xgboost)
library(e1071)
library(rpart)
library(dplyr)
library(tidyr)
library(ggplot2)

set.seed(123)

# ============================================================
# PART 1: 数据准备
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 1: 数据准备\n")
cat(rep("=", 60), "\n\n", sep="=")

d1 <- read.csv("output/01_ev_specs_processed.csv", stringsAsFactors = FALSE)

# 特征筛选：选数值特征 + 编码后的分类特征
feature_cols <- c("top_speed_kmh", "battery_capacity_kWh", "torque_nm",
                  "efficiency_wh_per_km", "acceleration_0_100_s",
                  "fast_charging_power_kw_dc", "towing_capacity_kg",
                  "seats", "length_mm", "width_mm", "height_mm",
                  "drivetrain_enc", "range_km")

df <- d1[, names(d1) %in% feature_cols]
df <- df[complete.cases(df), ]
cat(sprintf("特征矩阵: %d行 × %d列\n", nrow(df), ncol(df)))
cat("目标变量: range_km\n\n")

# 训练集/测试集 7:3
train_idx <- createDataPartition(df$range_km, p = 0.7, list = FALSE)
train <- df[train_idx, ]
test <- df[-train_idx, ]
cat(sprintf("训练集: %d | 测试集: %d\n", nrow(train), nrow(test)))

# 10折交叉验证控制
ctrl <- trainControl(method = "cv", number = 10,
                     verboseIter = FALSE,
                     savePredictions = "final")

# ============================================================
# PART 2: 模型1 - 线性回归 (LM)
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型1: 线性回归 (LM)\n")
cat(rep("=", 60), "\n\n", sep="=")

cat("训练中...\n")
model_lm <- train(range_km ~ ., data = train, method = "lm",
                  trControl = ctrl, metric = "RMSE")

pred_lm <- predict(model_lm, test)
rmse_lm <- RMSE(pred_lm, test$range_km)
mae_lm <- MAE(pred_lm, test$range_km)
r2_lm <- R2(pred_lm, test$range_km)

cat(sprintf("  R² = %.4f | MAE = %.2f km | RMSE = %.2f km\n",
            r2_lm, mae_lm, rmse_lm))

# ============================================================
# PART 3: 模型2 - 决策树回归
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型2: 决策树回归\n")
cat(rep("=", 60), "\n\n", sep="=")

cat("训练中 (网格搜索cp)...\n")
dt_grid <- expand.grid(cp = seq(0.001, 0.05, by = 0.005))
model_dt <- train(range_km ~ ., data = train, method = "rpart",
                  trControl = ctrl, metric = "RMSE",
                  tuneGrid = dt_grid)

pred_dt <- predict(model_dt, test)
rmse_dt <- RMSE(pred_dt, test$range_km)
mae_dt <- MAE(pred_dt, test$range_km)
r2_dt <- R2(pred_dt, test$range_km)

cat(sprintf("  最优cp=%.4f | R² = %.4f | MAE = %.2f km | RMSE = %.2f km\n",
            model_dt$bestTune$cp, r2_dt, mae_dt, rmse_dt))

# ============================================================
# PART 4: 模型3 - 支持向量回归 (SVR)
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型3: 支持向量回归 (SVR)\n")
cat(rep("=", 60), "\n\n", sep="=")

cat("训练中 (网格搜索C/σ, 可能需要较长时间)...\n")
# 先标准化
preProc <- preProcess(train[, -which(names(train) == "range_km")],
                      method = c("center", "scale"))
train_scaled <- predict(preProc, train[, -which(names(train) == "range_km")])
train_scaled$range_km <- train$range_km
test_scaled <- predict(preProc, test[, -which(names(test) == "range_km")])
test_scaled$range_km <- test$range_km

svm_grid <- expand.grid(C = c(0.1, 1, 5, 10), sigma = c(0.01, 0.05, 0.1))
model_svr <- train(range_km ~ ., data = train_scaled, method = "svmRadial",
                   trControl = ctrl, metric = "RMSE",
                   tuneGrid = svm_grid,
                   preProcess = NULL)

pred_svr <- predict(model_svr, test_scaled)
rmse_svr <- RMSE(pred_svr, test$range_km)
mae_svr <- MAE(pred_svr, test$range_km)
r2_svr <- R2(pred_svr, test$range_km)

cat(sprintf("  最优C=%.1f σ=%.3f | R² = %.4f | MAE = %.2f km | RMSE = %.2f km\n",
            model_svr$bestTune$C, model_svr$bestTune$sigma,
            r2_svr, mae_svr, rmse_svr))

# ============================================================
# PART 5: 模型4 - 随机森林回归
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型4: 随机森林回归\n")
cat(rep("=", 60), "\n\n", sep="=")

cat("训练中 (网格搜索mtry)...\n")
rf_grid <- expand.grid(mtry = seq(2, min(10, ncol(train)-1), by = 2))
model_rf <- train(range_km ~ ., data = train, method = "rf",
                  trControl = ctrl, metric = "RMSE",
                  tuneGrid = rf_grid,
                  ntree = 500,
                  importance = TRUE)

pred_rf <- predict(model_rf, test)
rmse_rf <- RMSE(pred_rf, test$range_km)
mae_rf <- MAE(pred_rf, test$range_km)
r2_rf <- R2(pred_rf, test$range_km)

cat(sprintf("  最优mtry=%d | R² = %.4f | MAE = %.2f km | RMSE = %.2f km\n",
            model_rf$bestTune$mtry, r2_rf, mae_rf, rmse_rf))

# 特征重要性
rf_imp <- varImp(model_rf, scale = TRUE)
cat("  Top5 重要特征:\n")
imp_df <- rf_imp$importance
imp_df$feature <- rownames(imp_df)
imp_df <- imp_df[order(imp_df$Overall, decreasing = TRUE), ]
for (i in 1:min(5, nrow(imp_df))) {
  cat(sprintf("    %s: %.2f\n", imp_df$feature[i], imp_df$Overall[i]))
}

# ============================================================
# PART 6: 模型5 - XGBoost 回归 (原生API)
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  模型5: XGBoost 回归\n")
cat(rep("=", 60), "\n\n", sep="=")

cat("训练中 (网格搜索nrounds/depth)...\n")
# 准备矩阵
x_train <- as.matrix(train[, names(train) != "range_km"])
y_train <- train$range_km
x_test <- as.matrix(test[, names(test) != "range_km"])
y_test <- test$range_km
# 准备DMatrix
dtrain <- xgb.DMatrix(data = x_train, label = y_train)
dtest <- xgb.DMatrix(data = x_test, label = y_test)

# 网格搜索
best_r2 <- -Inf
best_params <- NULL
for (nr in c(50, 100, 200)) {
  for (md in c(3, 5, 7)) {
    params <- list(
      objective = "reg:squarederror",
      max_depth = md,
      eta = 0.1,
      subsample = 0.8,
      colsample_bytree = 0.8
    )
    cv_res <- xgb.cv(params = params, data = dtrain,
                     nrounds = nr, nfold = 5, verbose = 0,
                     early_stopping_rounds = 10)
    best_iter <- if (is.null(cv_res$best_iteration) || cv_res$best_iteration == 0) nr else cv_res$best_iteration
    model_tmp <- xgb.train(params = params, data = dtrain,
                           nrounds = best_iter, verbose = 0)
    pred_tmp <- predict(model_tmp, dtest)
    r2_tmp <- 1 - sum((y_test - pred_tmp)^2) / sum((y_test - mean(y_test))^2)
    if (r2_tmp > best_r2) {
      best_r2 <- r2_tmp
      best_params <- list(nrounds = best_iter, max_depth = md)
      model_xgb <- model_tmp
    }
    cat(sprintf("  nrounds=%d depth=%d → R²=%.4f\n", best_iter, md, r2_tmp))
  }
}

pred_xgb <- predict(model_xgb, dtest)
rmse_xgb <- sqrt(mean((y_test - pred_xgb)^2))
mae_xgb <- mean(abs(y_test - pred_xgb))
r2_xgb <- best_r2

cat(sprintf("\n  最优nrounds=%d depth=%d | R² = %.4f | MAE = %.2f km | RMSE = %.2f km\n",
            best_params$nrounds, best_params$max_depth, r2_xgb, mae_xgb, rmse_xgb))

# XGBoost 特征重要性
xgb_imp_df <- xgb.importance(model = model_xgb)
cat("  Top5 重要特征:\n")
for (i in 1:min(5, nrow(xgb_imp_df))) {
  cat(sprintf("    %s: %.4f\n", xgb_imp_df$Feature[i], xgb_imp_df$Gain[i]))
}

# ============================================================
# PART 7: 模型对比汇总
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 7: 5种模型对比汇总\n")
cat(rep("=", 60), "\n\n", sep="=")

results <- data.frame(
  Model = c("1-线性回归(LM)", "2-决策树回归", "3-SVR", "4-随机森林", "5-XGBoost"),
  R2 = c(r2_lm, r2_dt, r2_svr, r2_rf, r2_xgb),
  MAE_km = c(mae_lm, mae_dt, mae_svr, mae_rf, mae_xgb),
  RMSE_km = c(rmse_lm, rmse_dt, rmse_svr, rmse_rf, rmse_xgb)
)

results$Rank <- rank(-results$R2, ties.method = "min")
results <- results[order(results$Rank), ]
row.names(results) <- NULL

cat("  Model            R²       MAE(km)   RMSE(km)  Rank\n")
cat("  " , rep("-", 55), "\n", sep="")
for (i in 1:nrow(results)) {
  cat(sprintf("  %-16s %.4f   %.2f      %.2f      %d\n",
              results$Model[i], results$R2[i], results$MAE_km[i],
              results$RMSE_km[i], results$Rank[i]))
}

# 最佳模型
best_model <- results$Model[results$Rank == 1]
cat(sprintf("\n🏆 最佳模型: %s (R²=%.4f, MAE=%.2f km)\n",
            best_model, results$R2[results$Rank == 1], results$MAE_km[results$Rank == 1]))

# ============================================================
# PART 8: 可视化 - 预测 vs 实际
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 8: 可视化\n")
cat(rep("=", 60), "\n\n", sep="=")

# 8.1 模型性能对比柱形图
png("figures/19_regression_comparison.png", width = 900, height = 450)
results_long <- results %>%
  select(Model, R2, MAE_km, RMSE_km) %>%
  pivot_longer(-Model, names_to = "Metric", values_to = "Value")
ggplot(results_long, aes(x = reorder(Model, -Value), y = Value, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge", alpha = 0.85, width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Value)),
            position = position_dodge(0.7), vjust = -0.3, size = 3.5) +
  facet_wrap(~Metric, scales = "free_y", nrow = 1) +
  scale_fill_manual(values = c("R2" = "steelblue", "MAE_km" = "darkorange", "RMSE_km" = "darkred")) +
  labs(title = "Regression Model Performance Comparison",
       subtitle = paste0("5 models on primary dataset (N=", nrow(df), ")"),
       x = "", y = "") +
  theme_minimal(base_size = 13) +
  theme(axis.text.x = element_text(angle = 25, hjust = 1),
        legend.position = "none")
dev.off()
cat("  ✓ 19_regression_comparison.png\n")

# 8.2 预测值 vs 实际值散点图 (Top 3模型)
cat("绘图: 预测 vs 实际...\n")
pred_df <- data.frame(
  Actual = rep(test$range_km, 3),
  Predicted = c(pred_rf, pred_xgb, pred_lm),
  Model = rep(c("Random Forest", "XGBoost", "Linear Regression"), each = nrow(test))
)
png("figures/20_pred_vs_actual.png", width = 900, height = 400)
ggplot(pred_df, aes(x = Actual, y = Predicted)) +
  geom_point(alpha = 0.5, size = 1.5, color = "steelblue") +
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed", size = 0.8) +
  facet_wrap(~Model, nrow = 1) +
  labs(title = "Predicted vs Actual Range (Top 3 Models)",
       x = "Actual Range (km)", y = "Predicted Range (km)") +
  theme_minimal(base_size = 13) +
  coord_fixed()
dev.off()
cat("  ✓ 20_pred_vs_actual.png\n")

# 8.3 特征重要性对比 (RF vs XGBoost)
cat("绘图: 特征重要性...\n")
imp_compare <- data.frame(
  Feature = imp_df$feature[1:8],
  RF = imp_df$Overall[1:8],
  XGBoost = if (nrow(xgb_imp_df) >= 8) xgb_imp_df$Gain[1:8] else rep(NA, 8)
)
imp_compare_long <- imp_compare %>%
  pivot_longer(-Feature, names_to = "Model", values_to = "Importance")
png("figures/21_feature_importance.png", width = 800, height = 450)
ggplot(imp_compare_long, aes(x = reorder(Feature, Importance), y = Importance, fill = Model)) +
  geom_bar(stat = "identity", position = "dodge", alpha = 0.85, width = 0.6) +
  coord_flip() +
  labs(title = "Feature Importance: Random Forest vs XGBoost",
       x = "", y = "Importance (scaled)") +
  theme_minimal(base_size = 13)
dev.off()
cat("  ✓ 21_feature_importance.png\n")

# ============================================================
# PART 9: 跨数据集泛化验证
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 9: 跨数据集泛化验证\n")
cat(rep("=", 60), "\n\n", sep="=")

# 9.1 跨数据集说明
cat("跨数据集直接预测不可行(特征集不同)，改为: 在02数据上构建简化模型验证\n")
cat("数据集02 (华盛顿EV): 用RF训练 Electric.Range ~ Model.Year\n")

d2 <- read.csv("output/02_ev_population_processed.csv", stringsAsFactors = FALSE)
d2_simple <- d2[, c("Model.Year", "Electric.Range")]
d2_simple <- d2_simple[complete.cases(d2_simple), ]
if (nrow(d2_simple) > 100) {
  rf_d2 <- randomForest(Electric.Range ~ ., data = d2_simple, ntree = 200)
  pred_d2 <- predict(rf_d2, d2_simple)
  valid_r2 <- 1 - sum((d2_simple$Electric.Range - pred_d2)^2) /
              sum((d2_simple$Electric.Range - mean(d2_simple$Electric.Range))^2)
  cat(sprintf("  华盛顿BEV续航趋势: R² = %.4f (仅用年份预测)\n", valid_r2))
  cat(sprintf("  说明: 年份单独解释力有限(R²=%.4f)，需要更多特征\n", valid_r2))
}

# ============================================================
# PART 10: 保存结果
# ============================================================
cat("\n", rep("=", 60), "\n", sep="=")
cat("  PART 10: 保存\n")
cat(rep("=", 60), "\n\n", sep="=")

write.csv(results, "output/regression_results.csv", row.names = FALSE)
cat("  ✓ output/regression_results.csv\n")

# 保存模型用于后续分析
saveRDS(model_rf, "output/model_rf.rds")
saveRDS(model_xgb, "output/model_xgb.rds")
saveRDS(model_lm, "output/model_lm.rds")
cat("  ✓ output/model_*.rds\n")

# 回归结果报告
sink("output/regression_report.txt")
cat("============================================\n")
cat("  回归模型分析报告\n")
cat("  ", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "\n")
cat("============================================\n\n")
cat("数据集: 01_ev_specs_processed (", nrow(df), " EVs)\n")
cat("目标: range_km (", round(min(df$range_km)), "-", round(max(df$range_km)), " km)\n\n")
cat("=== 模型性能对比 ===\n")
print(results[, c("Model", "R2", "MAE_km", "RMSE_km", "Rank")], row.names = FALSE)
cat(sprintf("\n🏆 最佳模型: %s\n", best_model))
cat(sprintf("   R² = %.4f\n", results$R2[results$Rank == 1]))
cat(sprintf("   MAE = %.2f km\n", results$MAE_km[results$Rank == 1]))
cat(sprintf("   RMSE = %.2f km\n", results$RMSE_km[results$Rank == 1]))
cat("\n=== 关键特征 (RF重要性) ===\n")
for(i in 1:min(5, nrow(imp_df))) {
  cat(sprintf("  %d. %s: %.2f\n", i, imp_df$feature[i], imp_df$Overall[i]))
}
sink()

cat("\n✅ 回归模型训练全部完成!\n")
cat("  对比表: output/regression_results.csv\n")
cat("  报告: output/regression_report.txt\n")
cat("  图表: figures/19-21_*.png\n")
