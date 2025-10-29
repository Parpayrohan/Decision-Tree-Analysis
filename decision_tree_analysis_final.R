# 🔰 Decision Tree & Random Forest Analysis in R
# Author: Rohan
# Ready-to-run version (with plots fixed)

# ===============================
# 1️⃣ Install & Load Libraries
# ===============================
packages <- c("rpart", "rpart.plot", "randomForest", "caret", "ggplot2", "vip")
install.packages(setdiff(packages, rownames(installed.packages())), dependencies = TRUE)

library(rpart)
library(rpart.plot)
library(randomForest)
library(caret)
library(ggplot2)
library(vip)

# ===============================
# 2️⃣ Create Sample Dataset
# ===============================
set.seed(42)
data <- data.frame(
  Age = sample(20:60, 150, replace = TRUE),
  Income = sample(30000:100000, 150, replace = TRUE),
  Gender = sample(c("Male", "Female"), 150, replace = TRUE),
  Purchased = sample(c("Yes", "No"), 150, replace = TRUE)
)

data$Purchased <- as.factor(data$Purchased)
data$Gender <- as.factor(data$Gender)

# ===============================
# 3️⃣ EDA (Income Distribution)
# ===============================
print("📊 Plotting Income Distribution by Purchase Decision...")
ggplot(data, aes(x = Income, fill = Purchased)) +
  geom_density(alpha = 0.6) +
  labs(title = "Income Distribution by Purchase Decision", x = "Income", y = "Density")

# ===============================
# 4️⃣ Split Data into Train/Test
# ===============================
set.seed(42)
trainIndex <- createDataPartition(data$Purchased, p = 0.7, list = FALSE)
train <- data[trainIndex, ]
test <- data[-trainIndex, ]

# ===============================
# 5️⃣ Decision Tree Model
# ===============================
print("🌳 Building Decision Tree Model...")
tree_model <- rpart(Purchased ~ Age + Income + Gender, data = train, method = "class")
rpart.plot(tree_model, type = 3, extra = 101, fallen.leaves = TRUE, main = "Decision Tree - Purchase Prediction")

tree_pred <- predict(tree_model, test, type = "class")
tree_conf <- confusionMatrix(tree_pred, test$Purchased)

cat("\n🌳 Decision Tree Accuracy:\n")
print(tree_conf$overall['Accuracy'])

# ===============================
# 6️⃣ Random Forest Model
# ===============================
print("🌲 Building Random Forest Model...")
rf_model <- randomForest(Purchased ~ Age + Income + Gender, data = train, ntree = 100, mtry = 2, importance = TRUE)
rf_pred <- predict(rf_model, test)
rf_conf <- confusionMatrix(rf_pred, test$Purchased)

cat("\n🌲 Random Forest Accuracy:\n")
print(rf_conf$overall['Accuracy'])

# ===============================
# 7️⃣ Feature Importance (RF)
# ===============================
print("📈 Plotting Feature Importance...")
vip(rf_model, num_features = 3, bar = TRUE)

# ===============================
# 8️⃣ Final Summary
# ===============================
cat("\n✅ MODEL COMPARISON SUMMARY ✅\n")
cat("Decision Tree Accuracy: ", round(tree_conf$overall['Accuracy'] * 100, 2), "%\n")
cat("Random Forest Accuracy: ", round(rf_conf$overall['Accuracy'] * 100, 2), "%\n")

if (rf_conf$overall['Accuracy'] > tree_conf$overall['Accuracy']) {
  cat("👉 Random Forest performed better!\n")
} else {
  cat("👉 Decision Tree performed better!\n")
}

# ===============================
# 9️⃣ Save Models (Optional)
# ===============================
saveRDS(tree_model, "decision_tree_model.rds")
saveRDS(rf_model, "random_forest_model.rds")

cat("\n🎯 Analysis complete! Check the 'Plots' tab for graphs.\n")
