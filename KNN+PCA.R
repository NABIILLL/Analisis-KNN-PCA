# ============================================================
#  Klasifikasi Tingkat Obesitas
#  Metode: KNN + PCA + Analisis Biplot
#  Dataset: ObesityDataSet_raw_and_data.csv
# ============================================================

# ------------------------------------------------------------
# 1. INSTALL & LOAD LIBRARY
# ------------------------------------------------------------
packages <- c("caret", "class", "factoextra", "kknn", "ggplot2")
for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg)
    library(pkg, character.only = TRUE)
  }
}

# ------------------------------------------------------------
# 2. MEMBACA DATA
# ------------------------------------------------------------
data <- read.csv("C:/Users/Kafka/Documents/Analisis-KNN-PCA-main/ObesityDataSet_raw_and_data.csv")

# Melihat struktur data
str(data)

# Distribusi kelas target
cat("\n=== Distribusi Kelas Obesitas ===\n")
print(table(data$NObeyesdad))

# ------------------------------------------------------------
# 3. PRA-PEMROSESAN DATA
# ------------------------------------------------------------
# Menyimpan variabel target
target <- as.factor(data$NObeyesdad)

# Mengubah variabel kategorik menjadi factor
data[] <- lapply(data, function(x) {
  if (is.character(x)) as.factor(x) else x
})

# One Hot Encoding (kecuali kolom target ke-17)
dummy   <- dummyVars(" ~ .", data = data[, -17])
x       <- as.data.frame(predict(dummy, newdata = data[, -17]))

# Standarisasi (center + scale)
preproc  <- preProcess(x, method = c("center", "scale"))
x_scaled <- predict(preproc, x)

# ------------------------------------------------------------
# 4. PEMBAGIAN DATA (80% TRAIN / 20% TEST)
# ------------------------------------------------------------
set.seed(123)
trainIndex <- createDataPartition(target, p = 0.8, list = FALSE)

x_train <- x_scaled[trainIndex, ]
x_test  <- x_scaled[-trainIndex, ]
y_train <- target[trainIndex]
y_test  <- target[-trainIndex]

cat("\nJumlah data latih :", nrow(x_train))
cat("\nJumlah data uji   :", nrow(x_test), "\n")

# ------------------------------------------------------------
# 5. PCA (Principal Component Analysis)
# ------------------------------------------------------------

# Hapus kolom konstan (variance = 0) sebelum PCA
zero_var_cols <- which(apply(x_train, 2, var) == 0)

if (length(zero_var_cols) > 0) {
  cat("Kolom konstan yang dihapus:", names(zero_var_cols), "\n")
  x_train <- x_train[, -zero_var_cols]
  x_test  <- x_test[, -zero_var_cols]   # hapus kolom yang sama di test
}

pca_model <- prcomp(x_train, center = TRUE, scale. = TRUE)

# Ringkasan proporsi keragaman
cat("\n=== Proporsi Keragaman PCA ===\n")
summary(pca_model)

# Menentukan jumlah PC yang menjelaskan >= 90% keragaman
var_exp <- cumsum(pca_model$sdev^2 / sum(pca_model$sdev^2))
num_pc  <- which(var_exp >= 0.90)[1]
cat("\nJumlah PC yang dipilih (kumulatif >= 90%) =", num_pc, "\n")
cat("Keragaman yang dijelaskan               =",
    round(var_exp[num_pc] * 100, 2), "%\n")

# Scree Plot
fviz_eig(
  pca_model,
  addlabels = TRUE,
  ylim      = c(0, 50),
  main      = "Scree Plot - Proporsi Keragaman Setiap PC"
)

# ------------------------------------------------------------
# 6. ANALISIS BIPLOT
# ------------------------------------------------------------
cat("\n=== Menampilkan Biplot ===\n")

# Biplot PC1 vs PC2 dengan warna per kelas obesitas
fviz_pca_biplot(
  pca_model,
  label      = "var",          # tampilkan nama variabel
  habillage  = y_train,        # warnai titik berdasarkan kelas
  addEllipses = TRUE,          # tambah elips per kelas
  ellipse.level = 0.95,        # confidence level 95%
  col.var    = "black",        # warna panah variabel
  alpha.ind  = 0.4,            # transparansi titik observasi
  repel      = TRUE,           # hindari label bertumpuk
  title      = "Biplot PCA - Klasifikasi Tingkat Obesitas"
) +
  theme_minimal() +
  labs(color = "Tingkat Obesitas", fill = "Tingkat Obesitas")

# Biplot variabel saja (loading plot) untuk melihat kontribusi variabel
fviz_pca_var(
  pca_model,
  col.var = "contrib",         # warnai berdasarkan kontribusi
  gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
  repel   = TRUE,
  title   = "Loading Plot - Kontribusi Variabel pada PC"
)

# Kontribusi variabel pada PC1 dan PC2
cat("\n=== Kontribusi Variabel pada PC1 dan PC2 ===\n")
loading_pc1 <- sort(abs(pca_model$rotation[, 1]), decreasing = TRUE)
loading_pc2 <- sort(abs(pca_model$rotation[, 2]), decreasing = TRUE)
cat("\nTop 5 variabel PC1:\n"); print(head(loading_pc1, 5))
cat("\nTop 5 variabel PC2:\n"); print(head(loading_pc2, 5))

# ------------------------------------------------------------
# 7. TRANSFORMASI DATA KE RUANG PCA
# ------------------------------------------------------------
train_pca <- as.data.frame(predict(pca_model, x_train)[, 1:num_pc])
test_pca  <- as.data.frame(predict(pca_model, x_test) [, 1:num_pc])

train_data <- train_pca
train_data$kelas <- y_train

# ------------------------------------------------------------
# 8. PEMILIHAN K TERBAIK
# ------------------------------------------------------------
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

# K terbaik
# Kalau ada seri (accuracy sama), pilih K yang lebih besar
best_k <- result_k$K[which(result_k$Accuracy == max(result_k$Accuracy))]
best_k <- max(best_k)  # ambil K terbesar di antara yang akurasinya sama
cat("\nK terbaik =", best_k,
    "| Accuracy =", max(result_k$Accuracy), "%\n")

# Plot akurasi vs K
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

# ------------------------------------------------------------
# 9. MODEL FINAL KNN DENGAN K TERBAIK
# ------------------------------------------------------------
cat("\n=== Model Final KNN (K =", best_k, ") ===\n")

model_final <- kknn(
  kelas ~ .,
  train = train_data,
  test  = test_pca,
  k     = best_k
)

pred_final <- fitted(model_final)

# Confusion Matrix
cm <- confusionMatrix(as.factor(pred_final), as.factor(y_test))
print(cm)

# Ringkasan performa
cat("\n=== Ringkasan Performa Model ===\n")
cat("Accuracy  :", round(cm$overall["Accuracy"] * 100, 2), "%\n")
cat("Kappa     :", round(cm$overall["Kappa"], 4), "\n")

