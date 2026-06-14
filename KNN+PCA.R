packages <- c("caret", "class", "factoextra", "kknn", "ggplot2")
for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg)
    library(pkg, character.only = TRUE)
  }
}

data <- read.csv("C:/Users/Kafka/Documents/Analisis-KNN-PCA-main/ObesityDataSet_raw_and_data.csv")

str(data)

cat("\n=== Distribusi Kelas Obesitas ===\n")
print(table(data$NObeyesdad))

target <- as.factor(data$NObeyesdad)

data[] <- lapply(data, function(x) {
  if (is.character(x)) as.factor(x) else x
})

dummy   <- dummyVars(" ~ .", data = data[, -17])
x       <- as.data.frame(predict(dummy, newdata = data[, -17]))

preproc  <- preProcess(x, method = c("center", "scale"))
x_scaled <- predict(preproc, x)

set.seed(123)
trainIndex <- createDataPartition(target, p = 0.8, list = FALSE)

x_train <- x_scaled[trainIndex, ]
x_test  <- x_scaled[-trainIndex, ]
y_train <- target[trainIndex]
y_test  <- target[-trainIndex]

cat("\nJumlah data latih :", nrow(x_train))
cat("\nJumlah data uji   :", nrow(x_test), "\n")

zero_var_cols <- which(apply(x_train, 2, var) == 0)

if (length(zero_var_cols) > 0) {
  cat("Kolom konstan yang dihapus:", names(zero_var_cols), "\n")
  x_train <- x_train[, -zero_var_cols]
  x_test  <- x_test[, -zero_var_cols]   
}

pca_model <- prcomp(x_train, center = TRUE, scale. = TRUE)

cat("\n=== Proporsi Keragaman PCA ===\n")
summary(pca_model)

var_exp <- cumsum(pca_model$sdev^2 / sum(pca_model$sdev^2))
num_pc  <- which(var_exp >= 0.90)[1]
cat("\nJumlah PC yang dipilih (kumulatif >= 90%) =", num_pc, "\n")
cat("Keragaman yang dijelaskan               =",
    round(var_exp[num_pc] * 100, 2), "%\n")
fviz_eig(
  pca_model,
  addlabels = TRUE,
  ylim      = c(0, 50),
  main      = "Scree Plot - Proporsi Keragaman Setiap PC"
)

cat("\n=== Menampilkan Biplot ===\n")

fviz_pca_biplot(
  pca_model,
  label      = "var",         
  habillage  = y_train,        
  addEllipses = TRUE,         
  ellipse.level = 0.95,       
  col.var    = "black",       
  alpha.ind  = 0.4,          
  repel      = TRUE,           
  title      = "Biplot PCA - Klasifikasi Tingkat Obesitas"
) +
  theme_minimal() +
  labs(color = "Tingkat Obesitas", fill = "Tingkat Obesitas")
fviz_pca_var(
  pca_model,
  col.var = "contrib",         
  gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
  repel   = TRUE,
  title   = "Loading Plot - Kontribusi Variabel pada PC"
)

cat("\n=== Kontribusi Variabel pada PC1 dan PC2 ===\n")
loading_pc1 <- sort(abs(pca_model$rotation[, 1]), decreasing = TRUE)
loading_pc2 <- sort(abs(pca_model$rotation[, 2]), decreasing = TRUE)
cat("\nTop 5 variabel PC1:\n"); print(head(loading_pc1, 5))
cat("\nTop 5 variabel PC2:\n"); print(head(loading_pc2, 5))

train_pca <- as.data.frame(predict(pca_model, x_train)[, 1:num_pc])
test_pca  <- as.data.frame(predict(pca_model, x_test) [, 1:num_pc])

train_data <- train_pca
train_data$kelas <- y_train

cat("\n=== Mencari K Terbaik (K = 1, 3, 5, ..., 15) ===\n")

k_values <- seq(1, 15, 2)
acc      <- c()

for (k in k_values) {
  model_k <- kknn(
    kelas ~ .,
    train = train_data,
    test  = test_pca,
    k     = k
  )
  pred_k <- fitted(model_k)
  acc    <- c(acc, mean(pred_k == y_test))
}

result_k <- data.frame(K = k_values, Accuracy = round(acc * 100, 2))
print(result_k)

best_k <- result_k$K[which(result_k$Accuracy == max(result_k$Accuracy))]
best_k <- max(best_k) 
cat("\nK terbaik =", best_k,
    "| Accuracy =", max(result_k$Accuracy), "%\n")

ggplot(result_k, aes(x = K, y = Accuracy)) +
  geom_line(color = "steelblue", linewidth = 1) +
  geom_point(color = "steelblue", size = 3) +
  geom_point(
    data   = result_k[result_k$K == best_k, ],
    color  = "red", size = 5, shape = 8
  ) +
  labs(
    title    = "Akurasi KNN + PCA berdasarkan Nilai K",
    subtitle = paste("K terbaik =", best_k),
    x        = "Nilai K",
    y        = "Akurasi (%)"
  ) +
  theme_minimal()

cat("\n=== Model Final KNN (K =", best_k, ") ===\n")

model_final <- kknn(
  kelas ~ .,
  train = train_data,
  test  = test_pca,
  k     = best_k
)

pred_final <- fitted(model_final)

cm <- confusionMatrix(as.factor(pred_final), as.factor(y_test))
print(cm)

cat("\n=== Ringkasan Performa Model ===\n")
cat("Accuracy  :", round(cm$overall["Accuracy"] * 100, 2), "%\n")
cat("Kappa     :", round(cm$overall["Kappa"], 4), "\n")

