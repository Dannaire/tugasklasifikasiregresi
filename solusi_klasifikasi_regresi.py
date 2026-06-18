# =============================================================================
# SOLUSI LENGKAP TUGAS MACHINE LEARNING
# Klasifikasi dan Regresi dengan MLP & CNN 1D
# Dataset: Kebugaran Militer (Klasifikasi) & Lama Bertugas (Regresi)
#
# Optimized for Google Colab / Jupyter Notebook
# Library: TensorFlow/Keras, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn
# =============================================================================

# =============================================================================
# BAGIAN 0: INSTALASI DAN IMPORT LIBRARY
# =============================================================================

# Jika menggunakan Google Colab, uncomment baris berikut:
# !pip install tensorflow scikit-learn pandas numpy matplotlib seaborn

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# Scikit-Learn
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    classification_report, mean_squared_error,
    mean_absolute_error, r2_score
)

# TensorFlow / Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.optimizers import Adam

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
warnings.filterwarnings('ignore')

# Konfigurasi tampilan
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 120)
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 70)
print("   SOLUSI TUGAS MACHINE LEARNING: KLASIFIKASI & REGRESI MILITER")
print("=" * 70)
print(f"TensorFlow Version : {tf.__version__}")
print(f"NumPy Version      : {np.__version__}")
print(f"Pandas Version     : {pd.__version__}")
print(f"Random Seed        : {SEED}")
print("=" * 70)


# =============================================================================
# BAGIAN 1: PEMUATAN DAN EKSPLORASI DATA
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 1: PEMUATAN DAN EKSPLORASI DATA")
print("=" * 70)

# ─── 1.1 Konfigurasi Path ────────────────────────────────────────────────────
# Sesuaikan path di bawah ini dengan lokasi dataset Anda.
# Jika menggunakan Google Colab, upload file zip terlebih dahulu dan gunakan:
#   from google.colab import files
#   uploaded = files.upload()
#   !unzip "dataset (1).zip" -d dataset/
# Lalu ubah BASE_PATH menjadi 'dataset/'

BASE_PATH = 'dataset/'   # Ubah sesuai lokasi Anda

PATH_KLASIFIKASI = os.path.join(BASE_PATH, 'dataset_kebugaran_militer (1).csv')
PATH_REGRESI     = os.path.join(BASE_PATH, 'dataset_regresi_militer (1).csv')

# Coba muat dari path, jika tidak ada gunakan nama file tanpa spasi
if not os.path.exists(PATH_KLASIFIKASI):
    PATH_KLASIFIKASI = os.path.join(BASE_PATH, 'dataset_kebugaran_militer.csv')
if not os.path.exists(PATH_REGRESI):
    PATH_REGRESI = os.path.join(BASE_PATH, 'dataset_regresi_militer.csv')

# ─── 1.2 Muat Dataset Klasifikasi ────────────────────────────────────────────
print("\n>>> [1.2] Memuat Dataset Klasifikasi (Kebugaran Militer)...")
df_klasifikasi = pd.read_csv(PATH_KLASIFIKASI)

print(f"\n  Dimensi Dataset    : {df_klasifikasi.shape}")
print(f"  Kolom              : {list(df_klasifikasi.columns)}")
print(f"\n  5 Baris Pertama:")
print(df_klasifikasi.head())
print(f"\n  Statistik Deskriptif:")
print(df_klasifikasi.describe())
print(f"\n  Info Tipe Data:")
df_klasifikasi.info()
print(f"\n  Jumlah Nilai Kosong per Kolom:")
print(df_klasifikasi.isnull().sum())
print(f"\n  Distribusi Label Target:")
print(df_klasifikasi['Kelayakan_Bertugas'].value_counts())
print(f"  Proporsi Kelas:")
print(df_klasifikasi['Kelayakan_Bertugas'].value_counts(normalize=True).round(4))

# ─── 1.3 Muat Dataset Regresi ─────────────────────────────────────────────────
print("\n>>> [1.3] Memuat Dataset Regresi (Lama Bertugas Militer)...")
df_regresi = pd.read_csv(PATH_REGRESI)

print(f"\n  Dimensi Dataset    : {df_regresi.shape}")
print(f"  Kolom              : {list(df_regresi.columns)}")
print(f"\n  5 Baris Pertama:")
print(df_regresi.head())
print(f"\n  Statistik Deskriptif:")
print(df_regresi.describe())
print(f"\n  Info Tipe Data:")
df_regresi.info()
print(f"\n  Jumlah Nilai Kosong per Kolom:")
print(df_regresi.isnull().sum())
print(f"\n  Statistik Target 'Lama_Bertugas' (tahun):")
print(f"    Min  : {df_regresi['Lama_Bertugas'].min():.2f} tahun")
print(f"    Max  : {df_regresi['Lama_Bertugas'].max():.2f} tahun")
print(f"    Mean : {df_regresi['Lama_Bertugas'].mean():.2f} tahun")
print(f"    Std  : {df_regresi['Lama_Bertugas'].std():.2f} tahun")


# ─── 1.4 Visualisasi Eksplorasi Data ──────────────────────────────────────────
print("\n>>> [1.4] Membuat Visualisasi Eksplorasi Data...")

fig = plt.figure(figsize=(20, 16))
fig.suptitle('Eksplorasi Data - Dataset Militer', fontsize=16, fontweight='bold')

FITUR_COLS = ['Usia', 'Tinggi_Badan', 'Berat_Badan', 'BMI',
              'Push_Up', 'Sit_Up', 'Lari_2KM', 'Denyut_Jantung', 'VO2Max']

# Plot 1: Distribusi Label Klasifikasi
ax1 = fig.add_subplot(3, 4, 1)
counts = df_klasifikasi['Kelayakan_Bertugas'].value_counts()
ax1.pie(counts, labels=counts.index, autopct='%1.1f%%',
        colors=['#2ecc71', '#e74c3c'], startangle=90)
ax1.set_title('Distribusi Label Klasifikasi')

# Plot 2: Distribusi Target Regresi
ax2 = fig.add_subplot(3, 4, 2)
ax2.hist(df_regresi['Lama_Bertugas'], bins=20, color='#3498db',
         edgecolor='white', alpha=0.85)
ax2.set_title('Distribusi Lama Bertugas (tahun)')
ax2.set_xlabel('Tahun')
ax2.set_ylabel('Frekuensi')

# Plot 3-6: Distribusi beberapa fitur di klasifikasi (per kelas)
for idx, fitur in enumerate(['BMI', 'Push_Up', 'Lari_2KM', 'VO2Max']):
    ax = fig.add_subplot(3, 4, idx + 3)
    for label, color in [('Layak', '#2ecc71'), ('Tidak Layak', '#e74c3c')]:
        subset = df_klasifikasi[df_klasifikasi['Kelayakan_Bertugas'] == label][fitur]
        ax.hist(subset, bins=20, alpha=0.6, label=label, color=color,
                edgecolor='white')
    ax.set_title(f'Distribusi {fitur}')
    ax.set_xlabel(fitur)
    ax.legend(fontsize=8)

# Plot 7: Heatmap Korelasi Klasifikasi
ax7 = fig.add_subplot(3, 2, 5)
corr_k = df_klasifikasi[FITUR_COLS].corr()
sns.heatmap(corr_k, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax7,
            annot_kws={'size': 7}, linewidths=0.5)
ax7.set_title('Korelasi Fitur - Dataset Klasifikasi')
ax7.tick_params(axis='x', rotation=45, labelsize=7)
ax7.tick_params(axis='y', rotation=0, labelsize=7)

# Plot 8: Heatmap Korelasi Regresi
ax8 = fig.add_subplot(3, 2, 6)
corr_r = df_regresi[FITUR_COLS + ['Lama_Bertugas']].corr()
sns.heatmap(corr_r, annot=True, fmt='.2f', cmap='RdYlGn', ax=ax8,
            annot_kws={'size': 7}, linewidths=0.5)
ax8.set_title('Korelasi Fitur - Dataset Regresi')
ax8.tick_params(axis='x', rotation=45, labelsize=7)
ax8.tick_params(axis='y', rotation=0, labelsize=7)

plt.tight_layout()
plt.savefig('01_eksplorasi_data.png', dpi=150, bbox_inches='tight')
plt.show()
print("  [✓] Visualisasi eksplorasi disimpan: 01_eksplorasi_data.png")


# =============================================================================
# BAGIAN 2: PREPROCESSING DATA
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 2: PREPROCESSING DATA")
print("=" * 70)

FITUR_COLS = ['Usia', 'Tinggi_Badan', 'Berat_Badan', 'BMI',
              'Push_Up', 'Sit_Up', 'Lari_2KM', 'Denyut_Jantung', 'VO2Max']
TARGET_KLASIFIKASI = 'Kelayakan_Bertugas'
TARGET_REGRESI     = 'Lama_Bertugas'

# ─── 2.1 Preprocessing Klasifikasi ───────────────────────────────────────────
print("\n>>> [2.1] Preprocessing Dataset Klasifikasi...")

X_klas = df_klasifikasi[FITUR_COLS].values
y_klas_raw = df_klasifikasi[TARGET_KLASIFIKASI].values

# Label Encoding: "Layak" = 1, "Tidak Layak" = 0
le = LabelEncoder()
y_klas = le.fit_transform(y_klas_raw)
# Pastikan mapping: Layak=1, Tidak Layak=0
print(f"\n  Mapping LabelEncoder : {dict(zip(le.classes_, le.transform(le.classes_)))}")
print(f"  Distribusi setelah encoding: 0={np.sum(y_klas==0)}, 1={np.sum(y_klas==1)}")

# Stratified Train-Test Split (80:20)
X_klas_train, X_klas_test, y_klas_train, y_klas_test = train_test_split(
    X_klas, y_klas, test_size=0.2, random_state=SEED, stratify=y_klas
)
print(f"\n  Train Size : {X_klas_train.shape[0]} sampel")
print(f"  Test Size  : {X_klas_test.shape[0]} sampel")
print(f"  Distribusi Train - 0: {np.sum(y_klas_train==0)}, 1: {np.sum(y_klas_train==1)}")
print(f"  Distribusi Test  - 0: {np.sum(y_klas_test==0)}, 1: {np.sum(y_klas_test==1)}")

# StandardScaler - fit pada data train, transform keduanya
scaler_klas = StandardScaler()
X_klas_train_scaled = scaler_klas.fit_transform(X_klas_train)
X_klas_test_scaled  = scaler_klas.transform(X_klas_test)

print(f"\n  Sebelum Scaling (contoh fitur 0) - Mean: {X_klas_train[:,0].mean():.2f}, Std: {X_klas_train[:,0].std():.2f}")
print(f"  Sesudah Scaling (contoh fitur 0) - Mean: {X_klas_train_scaled[:,0].mean():.4f}, Std: {X_klas_train_scaled[:,0].std():.4f}")

# Reshape untuk CNN 1D: (n, 9) -> (n, 9, 1)
X_klas_train_cnn = X_klas_train_scaled.reshape(-1, 9, 1)
X_klas_test_cnn  = X_klas_test_scaled.reshape(-1, 9, 1)
print(f"\n  Shape MLP  - Train: {X_klas_train_scaled.shape}, Test: {X_klas_test_scaled.shape}")
print(f"  Shape CNN  - Train: {X_klas_train_cnn.shape}, Test: {X_klas_test_cnn.shape}")

# ─── 2.2 Preprocessing Regresi ────────────────────────────────────────────────
print("\n>>> [2.2] Preprocessing Dataset Regresi...")

X_reg = df_regresi[FITUR_COLS].values
y_reg = df_regresi[TARGET_REGRESI].values.astype(np.float32)

print(f"\n  Rentang Target: {y_reg.min():.2f} - {y_reg.max():.2f} tahun")

# Train-Test Split (80:20) - tidak perlu stratify untuk regresi
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=SEED
)
print(f"\n  Train Size : {X_reg_train.shape[0]} sampel")
print(f"  Test Size  : {X_reg_test.shape[0]} sampel")

# StandardScaler hanya untuk fitur X (bukan y pada regresi)
scaler_reg = StandardScaler()
X_reg_train_scaled = scaler_reg.fit_transform(X_reg_train)
X_reg_test_scaled  = scaler_reg.transform(X_reg_test)

# Reshape untuk CNN 1D
X_reg_train_cnn = X_reg_train_scaled.reshape(-1, 9, 1)
X_reg_test_cnn  = X_reg_test_scaled.reshape(-1, 9, 1)
print(f"\n  Shape MLP  - Train: {X_reg_train_scaled.shape}, Test: {X_reg_test_scaled.shape}")
print(f"  Shape CNN  - Train: {X_reg_train_cnn.shape}, Test: {X_reg_test_cnn.shape}")

print("\n  [✓] Preprocessing selesai untuk semua dataset.")


# =============================================================================
# BAGIAN 3: FUNGSI UTILITAS (TRAINING, EVALUASI, VISUALISASI)
# =============================================================================

def plot_training_history(history, title, filename):
    """Plot loss dan metric selama training."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2, color='#e74c3c')
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2,
                 color='#3498db', linestyle='--')
    axes[0].set_title('Loss per Epoch')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Metric (accuracy atau mae)
    metric_keys = [k for k in history.history.keys() if k not in ['loss', 'val_loss']]
    if metric_keys:
        m_key = metric_keys[0]
        axes[1].plot(history.history[m_key], label=f'Train {m_key}',
                     linewidth=2, color='#2ecc71')
        val_key = f'val_{m_key}'
        if val_key in history.history:
            axes[1].plot(history.history[val_key], label=f'Val {m_key}',
                         linewidth=2, color='#f39c12', linestyle='--')
        axes[1].set_title(f'{m_key.upper()} per Epoch')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel(m_key)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  [✓] Grafik disimpan: {filename}")


def evaluate_classification(model, X_test, y_test, model_name, le_obj=None):
    """Evaluasi lengkap untuk model klasifikasi."""
    y_pred_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='binary')
    cm  = confusion_matrix(y_test, y_pred)

    labels = le_obj.classes_ if le_obj else ['Tidak Layak (0)', 'Layak (1)']

    print(f"\n  {'─'*50}")
    print(f"  HASIL EVALUASI: {model_name}")
    print(f"  {'─'*50}")
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  {cm}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=labels))

    return {'name': model_name, 'accuracy': acc, 'f1': f1, 'cm': cm,
            'y_pred': y_pred, 'y_prob': y_pred_prob}


def evaluate_regression(model, X_test, y_test, model_name):
    """Evaluasi lengkap untuk model regresi."""
    y_pred = model.predict(X_test, verbose=0).flatten()

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print(f"\n  {'─'*50}")
    print(f"  HASIL EVALUASI: {model_name}")
    print(f"  {'─'*50}")
    print(f"  MSE   : {mse:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAE   : {mae:.4f}")
    print(f"  R²    : {r2:.4f}")

    return {'name': model_name, 'mse': mse, 'rmse': rmse,
            'mae': mae, 'r2': r2, 'y_pred': y_pred}


def plot_confusion_matrix(cm, labels, title, filename):
    """Plot confusion matrix yang indah."""
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                linewidths=1, linecolor='white',
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title(title, fontsize=13, fontweight='bold', pad=15)
    plt.ylabel('Label Aktual', fontsize=11)
    plt.xlabel('Label Prediksi', fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  [✓] Confusion Matrix disimpan: {filename}")


def plot_regression_scatter(y_true, y_pred, model_name, filename):
    """Plot scatter prediksi vs aktual untuk regresi."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Analisis Prediksi - {model_name}', fontsize=13, fontweight='bold')

    # Scatter plot
    axes[0].scatter(y_true, y_pred, alpha=0.5, color='#3498db', s=50)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
                 label='Garis Ideal (y=x)')
    axes[0].set_xlabel('Nilai Aktual (tahun)', fontsize=11)
    axes[0].set_ylabel('Nilai Prediksi (tahun)', fontsize=11)
    axes[0].set_title('Prediksi vs Aktual')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Residual plot
    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, color='#e74c3c', s=50)
    axes[1].axhline(0, color='black', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel('Nilai Prediksi (tahun)', fontsize=11)
    axes[1].set_ylabel('Residual (Aktual - Prediksi)', fontsize=11)
    axes[1].set_title('Plot Residual')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  [✓] Plot regresi disimpan: {filename}")


# Callback standar yang digunakan di semua training
def get_callbacks(patience_es=15, patience_lr=7):
    """Mengembalikan list callback: EarlyStopping dan ReduceLROnPlateau."""
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss', patience=patience_es,
        restore_best_weights=True, verbose=0
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=patience_lr,
        min_lr=1e-6, verbose=0
    )
    return [early_stop, reduce_lr]


# =============================================================================
# BAGIAN 4 (TUGAS A): MODEL KLASIFIKASI
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 4 (TUGAS A): MODEL KLASIFIKASI")
print("=" * 70)

# ─── 4.1 Model 1: MLP Klasifikasi ─────────────────────────────────────────────
print("\n>>> [4.1] Arsitektur Model 1: MLP Klasifikasi")

def build_mlp_klasifikasi(input_dim=9, l2_reg=1e-4):
    """
    MLP untuk Klasifikasi Biner.

    Arsitektur:
      Input(9) → Dense(128, ReLU) → Dropout(0.3) →
      Dense(64, ReLU) → Dropout(0.3) →
      Dense(32, ReLU) →
      Dense(1, Sigmoid)
    Loss: Binary Cross-Entropy
    """
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(128, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_1'),
        layers.BatchNormalization(name='bn_1'),
        layers.Dropout(0.3, name='dropout_1'),

        layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_2'),
        layers.BatchNormalization(name='bn_2'),
        layers.Dropout(0.3, name='dropout_2'),

        layers.Dense(32, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_3'),

        layers.Dense(1, activation='sigmoid', name='output')  # Output: probabilitas
    ], name='MLP_Klasifikasi')

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

mlp_klas = build_mlp_klasifikasi()
mlp_klas.summary()

print("\n>>> Training Model 1 (MLP Klasifikasi)...")
history_mlp_klas = mlp_klas.fit(
    X_klas_train_scaled, y_klas_train,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    callbacks=get_callbacks(),
    verbose=0
)
print(f"  [✓] Training selesai. Total epoch: {len(history_mlp_klas.history['loss'])}")

plot_training_history(history_mlp_klas,
                      'Kurva Training - MLP Klasifikasi',
                      '02_history_mlp_klas.png')

result_mlp_klas = evaluate_classification(
    mlp_klas, X_klas_test_scaled, y_klas_test,
    'MLP Klasifikasi', le
)
plot_confusion_matrix(
    result_mlp_klas['cm'],
    ['Tidak Layak (0)', 'Layak (1)'],
    'Confusion Matrix - MLP Klasifikasi',
    '03_cm_mlp_klas.png'
)

# ─── 4.2 Model 2: CNN 1D Klasifikasi ──────────────────────────────────────────
print("\n>>> [4.2] Arsitektur Model 2: CNN 1D Klasifikasi")

def build_cnn1d_klasifikasi(input_shape=(9, 1), l2_reg=1e-4):
    """
    CNN 1D untuk Klasifikasi Biner.

    Arsitektur:
      Input(9,1) → Conv1D(64,3,ReLU) → BatchNorm → MaxPool(2) →
      Conv1D(128,3,ReLU) → BatchNorm → GlobalAvgPool →
      Dense(64, ReLU) → Dropout(0.4) →
      Dense(1, Sigmoid)
    Loss: Binary Cross-Entropy
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        # Blok Konvolusi 1
        layers.Conv1D(filters=64, kernel_size=3, padding='same',
                      activation='relu',
                      kernel_regularizer=regularizers.l2(l2_reg),
                      name='conv1d_1'),
        layers.BatchNormalization(name='bn_c1'),
        layers.MaxPooling1D(pool_size=2, padding='same', name='maxpool_1'),

        # Blok Konvolusi 2
        layers.Conv1D(filters=128, kernel_size=3, padding='same',
                      activation='relu',
                      kernel_regularizer=regularizers.l2(l2_reg),
                      name='conv1d_2'),
        layers.BatchNormalization(name='bn_c2'),

        # Global Average Pooling menggantikan Flatten + Dense ekstra
        layers.GlobalAveragePooling1D(name='gap'),

        layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_1'),
        layers.Dropout(0.4, name='dropout_1'),

        layers.Dense(1, activation='sigmoid', name='output')
    ], name='CNN1D_Klasifikasi')

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

cnn_klas = build_cnn1d_klasifikasi()
cnn_klas.summary()

print("\n>>> Training Model 2 (CNN 1D Klasifikasi)...")
history_cnn_klas = cnn_klas.fit(
    X_klas_train_cnn, y_klas_train,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    callbacks=get_callbacks(),
    verbose=0
)
print(f"  [✓] Training selesai. Total epoch: {len(history_cnn_klas.history['loss'])}")

plot_training_history(history_cnn_klas,
                      'Kurva Training - CNN 1D Klasifikasi',
                      '04_history_cnn_klas.png')

result_cnn_klas = evaluate_classification(
    cnn_klas, X_klas_test_cnn, y_klas_test,
    'CNN 1D Klasifikasi', le
)
plot_confusion_matrix(
    result_cnn_klas['cm'],
    ['Tidak Layak (0)', 'Layak (1)'],
    'Confusion Matrix - CNN 1D Klasifikasi',
    '05_cm_cnn_klas.png'
)


# =============================================================================
# BAGIAN 5 (TUGAS B): MODEL REGRESI
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 5 (TUGAS B): MODEL REGRESI")
print("=" * 70)

# ─── 5.1 Model 3: MLP Regresi ─────────────────────────────────────────────────
print("\n>>> [5.1] Arsitektur Model 3: MLP Regresi")

def build_mlp_regresi(input_dim=9, l2_reg=1e-4):
    """
    MLP untuk Regresi.

    Arsitektur:
      Input(9) → Dense(128, ReLU) → Dropout(0.2) →
      Dense(64, ReLU) → Dropout(0.2) →
      Dense(32, ReLU) →
      Dense(1, Linear)  ← KUNCI: TANPA AKTIVASI (linear output)
    Loss: MAE (Mean Absolute Error)
    """
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(128, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_1'),
        layers.BatchNormalization(name='bn_1'),
        layers.Dropout(0.2, name='dropout_1'),

        layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_2'),
        layers.BatchNormalization(name='bn_2'),
        layers.Dropout(0.2, name='dropout_2'),

        layers.Dense(32, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_3'),

        # Output Layer: 1 neuron, TANPA fungsi aktivasi (linear)
        # Karena nilai target Lama_Bertugas bisa berupa bilangan riil apapun
        layers.Dense(1, activation='linear', name='output')
    ], name='MLP_Regresi')

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='mae',          # Mean Absolute Error
        metrics=['mae']
    )
    return model

mlp_reg = build_mlp_regresi()
mlp_reg.summary()

print("\n>>> Training Model 3 (MLP Regresi)...")
history_mlp_reg = mlp_reg.fit(
    X_reg_train_scaled, y_reg_train,
    validation_split=0.2,
    epochs=300,
    batch_size=16,
    callbacks=get_callbacks(patience_es=20, patience_lr=10),
    verbose=0
)
print(f"  [✓] Training selesai. Total epoch: {len(history_mlp_reg.history['loss'])}")

plot_training_history(history_mlp_reg,
                      'Kurva Training - MLP Regresi',
                      '06_history_mlp_reg.png')

result_mlp_reg = evaluate_regression(
    mlp_reg, X_reg_test_scaled, y_reg_test, 'MLP Regresi'
)
plot_regression_scatter(
    y_reg_test, result_mlp_reg['y_pred'],
    'MLP Regresi', '07_scatter_mlp_reg.png'
)

# ─── 5.2 Model 4: CNN 1D Regresi ──────────────────────────────────────────────
print("\n>>> [5.2] Arsitektur Model 4: CNN 1D Regresi")

def build_cnn1d_regresi(input_shape=(9, 1), l2_reg=1e-4):
    """
    CNN 1D untuk Regresi.

    Arsitektur:
      Input(9,1) → Conv1D(64,3,ReLU) → BatchNorm → MaxPool(2) →
      Conv1D(128,3,ReLU) → BatchNorm → GlobalAvgPool →
      Dense(64, ReLU) → Dropout(0.3) →
      Dense(1, Linear)  ← KUNCI: TANPA AKTIVASI
    Loss: MAE
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),

        layers.Conv1D(filters=64, kernel_size=3, padding='same',
                      activation='relu',
                      kernel_regularizer=regularizers.l2(l2_reg),
                      name='conv1d_1'),
        layers.BatchNormalization(name='bn_c1'),
        layers.MaxPooling1D(pool_size=2, padding='same', name='maxpool_1'),

        layers.Conv1D(filters=128, kernel_size=3, padding='same',
                      activation='relu',
                      kernel_regularizer=regularizers.l2(l2_reg),
                      name='conv1d_2'),
        layers.BatchNormalization(name='bn_c2'),

        layers.GlobalAveragePooling1D(name='gap'),

        layers.Dense(64, activation='relu',
                     kernel_regularizer=regularizers.l2(l2_reg),
                     name='dense_1'),
        layers.Dropout(0.3, name='dropout_1'),

        # Output Layer: linear (tidak ada batas rentang output)
        layers.Dense(1, activation='linear', name='output')
    ], name='CNN1D_Regresi')

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='mae',
        metrics=['mae']
    )
    return model

cnn_reg = build_cnn1d_regresi()
cnn_reg.summary()

print("\n>>> Training Model 4 (CNN 1D Regresi)...")
history_cnn_reg = cnn_reg.fit(
    X_reg_train_cnn, y_reg_train,
    validation_split=0.2,
    epochs=300,
    batch_size=16,
    callbacks=get_callbacks(patience_es=20, patience_lr=10),
    verbose=0
)
print(f"  [✓] Training selesai. Total epoch: {len(history_cnn_reg.history['loss'])}")

plot_training_history(history_cnn_reg,
                      'Kurva Training - CNN 1D Regresi',
                      '08_history_cnn_reg.png')

result_cnn_reg = evaluate_regression(
    cnn_reg, X_reg_test_cnn, y_reg_test, 'CNN 1D Regresi'
)
plot_regression_scatter(
    y_reg_test, result_cnn_reg['y_pred'],
    'CNN 1D Regresi', '09_scatter_cnn_reg.png'
)


# =============================================================================
# BAGIAN 6: EKSPERIMEN LANJUTAN
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 6: EKSPERIMEN LANJUTAN")
print("=" * 70)

# ─── 6.1 PERTANYAAN 6: Regresi dengan Binary Cross-Entropy (DEMONSTRASI KEGAGALAN)
print("\n>>> [6.1] EKSPERIMEN KEGAGALAN: Regresi dengan Binary Cross-Entropy")
print("  PERINGATAN: Eksperimen ini SENGAJA dirancang untuk GAGAL!")
print("  Tujuan: Membuktikan secara empiris bahwa BCE tidak cocok untuk regresi.")

def build_mlp_regresi_bce():
    """
    Model regresi yang secara KELIRU menggunakan Binary Cross-Entropy.
    Ini adalah eksperimen demonstrasi KEGAGALAN.
    """
    model = models.Sequential([
        layers.Input(shape=(9,)),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        # KESALAHAN 1: Menggunakan sigmoid pada output regresi
        layers.Dense(1, activation='sigmoid')
    ], name='MLP_Regresi_BCE_SALAH')

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        # KESALAHAN 2: Menggunakan BCE sebagai loss untuk regresi
        loss='binary_crossentropy',
        metrics=['mae']
    )
    return model

model_bce_salah = build_mlp_regresi_bce()

print("\n  Melatih model regresi SALAH dengan BCE...")
print("  (Perhatikan loss NaN atau nilai yang tidak wajar)")

try:
    history_bce = model_bce_salah.fit(
        X_reg_train_scaled, y_reg_train,
        validation_split=0.2,
        epochs=30,
        batch_size=16,
        verbose=1
    )
    # Periksa apakah loss mengandung NaN
    losses = history_bce.history['loss']
    nan_epochs = [i for i, v in enumerate(losses) if np.isnan(v) or np.isinf(v)]
    if nan_epochs:
        print(f"\n  [✗] NaN/Inf Loss terdeteksi pada epoch: {nan_epochs}")
        print(f"  KONFIRMASI: Binary Cross-Entropy GAGAL untuk regresi!")
    else:
        print(f"\n  Loss akhir: {losses[-1]:.6f}")
        y_pred_bce = model_bce_salah.predict(X_reg_test_scaled, verbose=0).flatten()
        print(f"\n  Analisis Output Sigmoid (seharusnya prediksi tahun):")
        print(f"  - Rentang prediksi: [{y_pred_bce.min():.4f}, {y_pred_bce.max():.4f}]")
        print(f"  - Rentang target aktual: [{y_reg_test.min():.2f}, {y_reg_test.max():.2f}]")
        print(f"  - MAE vs target asli: {mean_absolute_error(y_reg_test, y_pred_bce):.4f}")
        print(f"\n  KESIMPULAN: Sigmoid membatasi output ke [0,1], sedangkan target")
        print(f"  regresi berkisar {y_reg_test.min():.1f}-{y_reg_test.max():.1f} tahun.")
        print(f"  BCE loss tidak dapat mengoptimasi regresi dengan benar!")

except Exception as e:
    print(f"\n  [✗] Error saat training: {e}")
    print(f"  KONFIRMASI: Binary Cross-Entropy TIDAK dapat digunakan untuk regresi!")

# Visualisasi perbandingan
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Eksperimen Kegagalan: BCE pada Regresi', fontsize=13, fontweight='bold')

# Loss curve model benar vs salah
axes[0].plot(history_mlp_reg.history['loss'],
             label='MLP Regresi BENAR (MAE loss)', color='#2ecc71', linewidth=2)
axes[0].set_title('Loss MLP Regresi yang BENAR')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MAE Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Distribusi target vs [0,1] constraint
axes[1].hist(y_reg_test, bins=20, alpha=0.7, color='#3498db',
             label=f'Target Aktual [{y_reg_test.min():.1f}-{y_reg_test.max():.1f}]',
             edgecolor='white')
axes[1].axvspan(0, 1, alpha=0.3, color='red', label='Rentang Sigmoid [0,1]')
axes[1].set_title('Masalah: Rentang Sigmoid vs Target Regresi')
axes[1].set_xlabel('Nilai (tahun)')
axes[1].set_ylabel('Frekuensi')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('10_eksperimen_bce_gagal.png', dpi=150, bbox_inches='tight')
plt.show()
print("  [✓] Visualisasi kegagalan BCE disimpan: 10_eksperimen_bce_gagal.png")


# ─── 6.2 PERTANYAAN 8: K-Fold Cross Validation ────────────────────────────────
print("\n>>> [6.2] EKSPERIMEN: 5-Fold Cross Validation (Klasifikasi MLP)")

N_FOLDS = 5
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

cv_accuracies  = []
cv_f1_scores   = []
cv_val_losses  = []

print(f"\n  Memulai {N_FOLDS}-Fold Cross Validation pada Dataset Klasifikasi...")
print(f"  {'─'*60}")

# Data lengkap untuk CV (sebelum split awal)
X_klas_scaled_all = StandardScaler().fit_transform(X_klas)

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_klas_scaled_all, y_klas)):
    X_fold_train, X_fold_val = X_klas_scaled_all[train_idx], X_klas_scaled_all[val_idx]
    y_fold_train, y_fold_val = y_klas[train_idx], y_klas[val_idx]

    # Bangun model baru setiap fold
    fold_model = build_mlp_klasifikasi()

    # Training
    fold_history = fold_model.fit(
        X_fold_train, y_fold_train,
        validation_data=(X_fold_val, y_fold_val),
        epochs=150,
        batch_size=32,
        callbacks=get_callbacks(patience_es=10, patience_lr=5),
        verbose=0
    )

    # Evaluasi fold
    y_fold_pred_prob = fold_model.predict(X_fold_val, verbose=0).flatten()
    y_fold_pred = (y_fold_pred_prob >= 0.5).astype(int)
    fold_acc = accuracy_score(y_fold_val, y_fold_pred)
    fold_f1  = f1_score(y_fold_val, y_fold_pred, average='binary')
    best_val_loss = min(fold_history.history['val_loss'])

    cv_accuracies.append(fold_acc)
    cv_f1_scores.append(fold_f1)
    cv_val_losses.append(best_val_loss)

    print(f"  Fold {fold_idx+1}/{N_FOLDS} | Accuracy: {fold_acc:.4f} | "
          f"F1: {fold_f1:.4f} | Best Val Loss: {best_val_loss:.4f} | "
          f"Epoch: {len(fold_history.history['loss'])}")

print(f"\n  {'─'*60}")
print(f"  RINGKASAN {N_FOLDS}-FOLD CROSS VALIDATION:")
print(f"  {'─'*60}")
print(f"  Accuracy  - Mean: {np.mean(cv_accuracies):.4f} ± {np.std(cv_accuracies):.4f}")
print(f"  F1-Score  - Mean: {np.mean(cv_f1_scores):.4f} ± {np.std(cv_f1_scores):.4f}")
print(f"  Val Loss  - Mean: {np.mean(cv_val_losses):.4f} ± {np.std(cv_val_losses):.4f}")
print(f"\n  PERBANDINGAN: Single Split vs K-Fold Cross Validation")
print(f"  {'─'*60}")
print(f"  MLP Single Split     Accuracy: {result_mlp_klas['accuracy']:.4f} | F1: {result_mlp_klas['f1']:.4f}")
print(f"  MLP 5-Fold CV        Accuracy: {np.mean(cv_accuracies):.4f} ± {np.std(cv_accuracies):.4f}")
print(f"                       F1-Score: {np.mean(cv_f1_scores):.4f} ± {np.std(cv_f1_scores):.4f}")

# Visualisasi K-Fold
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(f'{N_FOLDS}-Fold Cross Validation Results - MLP Klasifikasi',
             fontsize=13, fontweight='bold')

fold_labels = [f'Fold {i+1}' for i in range(N_FOLDS)]

axes[0].bar(fold_labels, cv_accuracies, color='#3498db', edgecolor='white', alpha=0.85)
axes[0].axhline(np.mean(cv_accuracies), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(cv_accuracies):.4f}')
axes[0].set_title('Accuracy per Fold')
axes[0].set_ylabel('Accuracy')
axes[0].set_ylim(0.5, 1.05)
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis='y')

axes[1].bar(fold_labels, cv_f1_scores, color='#2ecc71', edgecolor='white', alpha=0.85)
axes[1].axhline(np.mean(cv_f1_scores), color='red', linestyle='--', linewidth=2,
                label=f'Mean: {np.mean(cv_f1_scores):.4f}')
axes[1].set_title('F1-Score per Fold')
axes[1].set_ylabel('F1-Score')
axes[1].set_ylim(0.5, 1.05)
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

# Boxplot comparison
comparison_data = [cv_accuracies, [result_mlp_klas['accuracy']]]
axes[2].boxplot(comparison_data, labels=['5-Fold CV', 'Single Split'],
                patch_artist=True,
                boxprops=dict(facecolor='#3498db', alpha=0.7),
                medianprops=dict(color='red', linewidth=2))
axes[2].set_title('Perbandingan Variabilitas Estimasi')
axes[2].set_ylabel('Accuracy')
axes[2].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('11_kfold_cv.png', dpi=150, bbox_inches='tight')
plt.show()
print("  [✓] Visualisasi K-Fold disimpan: 11_kfold_cv.png")


# =============================================================================
# BAGIAN 7: RINGKASAN DAN PERBANDINGAN SEMUA MODEL
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 7: RINGKASAN PERBANDINGAN SEMUA MODEL")
print("=" * 70)

# ─── 7.1 Ringkasan Klasifikasi ────────────────────────────────────────────────
print("\n>>> [7.1] PERBANDINGAN MODEL KLASIFIKASI")
print(f"\n  {'Model':<25} {'Accuracy':>10} {'F1-Score':>10} {'TP':>6} {'TN':>6} {'FP':>6} {'FN':>6}")
print(f"  {'─'*70}")

for res in [result_mlp_klas, result_cnn_klas]:
    cm = res['cm']
    # Assuming 0=Tidak Layak, 1=Layak
    # cm[actual][predicted]: cm[0][0]=TN, cm[0][1]=FP, cm[1][0]=FN, cm[1][1]=TP
    tn, fp, fn, tp = cm.ravel()
    print(f"  {res['name']:<25} {res['accuracy']:>10.4f} {res['f1']:>10.4f} "
          f"{tp:>6} {tn:>6} {fp:>6} {fn:>6}")

# ─── 7.2 Ringkasan Regresi ────────────────────────────────────────────────────
print(f"\n>>> [7.2] PERBANDINGAN MODEL REGRESI")
print(f"\n  {'Model':<25} {'MSE':>10} {'RMSE':>10} {'MAE':>10} {'R²':>10}")
print(f"  {'─'*70}")

for res in [result_mlp_reg, result_cnn_reg]:
    print(f"  {res['name']:<25} {res['mse']:>10.4f} {res['rmse']:>10.4f} "
          f"{res['mae']:>10.4f} {res['r2']:>10.4f}")

# ─── 7.3 Visualisasi Ringkasan ────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Ringkasan Perbandingan Semua Model', fontsize=15, fontweight='bold')

models_klas = ['MLP\nKlasifikasi', 'CNN 1D\nKlasifikasi']
colors_klas = ['#3498db', '#e74c3c']

# Accuracy
acc_vals = [result_mlp_klas['accuracy'], result_cnn_klas['accuracy']]
bars = axes[0, 0].bar(models_klas, acc_vals, color=colors_klas, edgecolor='white',
                       width=0.5, alpha=0.85)
for bar, val in zip(bars, acc_vals):
    axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
axes[0, 0].set_title('Accuracy - Klasifikasi', fontweight='bold')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].set_ylim(0, 1.1)
axes[0, 0].grid(True, alpha=0.3, axis='y')

# F1-Score
f1_vals = [result_mlp_klas['f1'], result_cnn_klas['f1']]
bars = axes[0, 1].bar(models_klas, f1_vals, color=colors_klas, edgecolor='white',
                       width=0.5, alpha=0.85)
for bar, val in zip(bars, f1_vals):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
axes[0, 1].set_title('F1-Score - Klasifikasi', fontweight='bold')
axes[0, 1].set_ylabel('F1-Score')
axes[0, 1].set_ylim(0, 1.1)
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Confusion matrices side by side
for ax_idx, (res, ax) in enumerate([(result_mlp_klas, axes[0, 2]),
                                     (result_cnn_klas, axes[0, 2])]):
    pass  # handled separately

# Confusion Matrix MLP
sns.heatmap(result_mlp_klas['cm'], annot=True, fmt='d', cmap='Blues',
            xticklabels=['Tidak Layak', 'Layak'],
            yticklabels=['Tidak Layak', 'Layak'],
            ax=axes[0, 2], linewidths=1, linecolor='white',
            annot_kws={'size': 12, 'weight': 'bold'})
axes[0, 2].set_title('CM - MLP Klasifikasi', fontweight='bold')
axes[0, 2].set_ylabel('Aktual')
axes[0, 2].set_xlabel('Prediksi')

models_reg = ['MLP\nRegresi', 'CNN 1D\nRegresi']
colors_reg = ['#2ecc71', '#f39c12']

# MSE
mse_vals = [result_mlp_reg['mse'], result_cnn_reg['mse']]
bars = axes[1, 0].bar(models_reg, mse_vals, color=colors_reg, edgecolor='white',
                       width=0.5, alpha=0.85)
for bar, val in zip(bars, mse_vals):
    axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
axes[1, 0].set_title('MSE - Regresi (Lebih Kecil = Lebih Baik)', fontweight='bold')
axes[1, 0].set_ylabel('MSE')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# R² Score
r2_vals = [result_mlp_reg['r2'], result_cnn_reg['r2']]
bars = axes[1, 1].bar(models_reg, r2_vals, color=colors_reg, edgecolor='white',
                       width=0.5, alpha=0.85)
for bar, val in zip(bars, r2_vals):
    axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
axes[1, 1].set_title('R² Score - Regresi (Lebih Besar = Lebih Baik)', fontweight='bold')
axes[1, 1].set_ylabel('R²')
axes[1, 1].set_ylim(0, 1.1)
axes[1, 1].grid(True, alpha=0.3, axis='y')

# Scatter regresi terbaik
best_reg = result_mlp_reg if result_mlp_reg['r2'] >= result_cnn_reg['r2'] else result_cnn_reg
axes[1, 2].scatter(y_reg_test, best_reg['y_pred'], alpha=0.5,
                   color='#9b59b6', s=60)
min_v = min(y_reg_test.min(), best_reg['y_pred'].min())
max_v = max(y_reg_test.max(), best_reg['y_pred'].max())
axes[1, 2].plot([min_v, max_v], [min_v, max_v], 'r--', linewidth=2)
axes[1, 2].set_title(f'Prediksi vs Aktual\n({best_reg["name"]})', fontweight='bold')
axes[1, 2].set_xlabel('Aktual (tahun)')
axes[1, 2].set_ylabel('Prediksi (tahun)')
axes[1, 2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('12_ringkasan_semua_model.png', dpi=150, bbox_inches='tight')
plt.show()
print("  [✓] Visualisasi ringkasan disimpan: 12_ringkasan_semua_model.png")


# =============================================================================
# BAGIAN 8: DEMO PREDIKSI INDIVIDUAL
# =============================================================================

print("\n" + "=" * 70)
print("  BAGIAN 8: DEMO PREDIKSI INDIVIDUAL")
print("=" * 70)

print("\n>>> [8.1] Prediksi Kelayakan Bertugas (Klasifikasi)")
# Sampel data baru: tentara muda, sehat
sample_layak = np.array([[25, 175, 70, 22.9, 60, 55, 9.5, 65, 5.2]])
sample_tidak_layak = np.array([[40, 170, 110, 38.1, 10, 8, 18.5, 112, 1.3]])

for nama, sample in [("Tentara Sehat (prediksi Layak)", sample_layak),
                     ("Tentara Tidak Fit (prediksi Tidak Layak)", sample_tidak_layak)]:
    sample_scaled = scaler_klas.transform(sample)
    prob = mlp_klas.predict(sample_scaled, verbose=0)[0][0]
    pred_label = le.inverse_transform([int(prob >= 0.5)])[0]
    print(f"\n  Sampel: {nama}")
    print(f"  Fitur: {sample[0]}")
    print(f"  Probabilitas (Layak) : {prob:.4f}")
    print(f"  Prediksi             : {pred_label} ({'Layak' if prob >= 0.5 else 'Tidak Layak'})")

print("\n>>> [8.2] Prediksi Lama Bertugas (Regresi)")
sample_muda = np.array([[20, 180, 72, 22.2, 65, 60, 8.5, 62, 5.5]])
sample_tua  = np.array([[43, 174, 96, 31.7, 20, 25, 14.0, 92, 2.2]])

for nama, sample in [("Tentara Muda & Fit (prediksi >20 thn)", sample_muda),
                     ("Tentara Tua & Kurang Fit (prediksi <10 thn)", sample_tua)]:
    sample_scaled = scaler_reg.transform(sample)
    pred_years = mlp_reg.predict(sample_scaled, verbose=0)[0][0]
    print(f"\n  Sampel: {nama}")
    print(f"  Fitur: {sample[0]}")
    print(f"  Prediksi Lama Bertugas : {pred_years:.2f} tahun")


# =============================================================================
# BAGIAN 9: CETAK RINGKASAN AKHIR
# =============================================================================

print("\n" + "=" * 70)
print("  RINGKASAN AKHIR EKSPERIMEN")
print("=" * 70)

print(f"""
┌─────────────────────────────────────────────────────────────────┐
│              TUGAS A: KLASIFIKASI KEBUGARAN MILITER             │
├─────────────────────────────┬─────────────┬─────────────────────┤
│ Model                       │ Accuracy    │ F1-Score            │
├─────────────────────────────┼─────────────┼─────────────────────┤
│ MLP Klasifikasi             │ {result_mlp_klas['accuracy']:.4f}      │ {result_mlp_klas['f1']:.4f}              │
│ CNN 1D Klasifikasi          │ {result_cnn_klas['accuracy']:.4f}      │ {result_cnn_klas['f1']:.4f}              │
│ MLP 5-Fold CV (Mean±Std)    │ {np.mean(cv_accuracies):.4f}±{np.std(cv_accuracies):.4f} │ {np.mean(cv_f1_scores):.4f}±{np.std(cv_f1_scores):.4f}     │
└─────────────────────────────┴─────────────┴─────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                TUGAS B: REGRESI LAMA BERTUGAS                   │
├─────────────────────────────┬──────────┬──────────┬────────────┤
│ Model                       │  MSE     │  MAE     │  R²        │
├─────────────────────────────┼──────────┼──────────┼────────────┤
│ MLP Regresi                 │ {result_mlp_reg['mse']:8.4f} │ {result_mlp_reg['mae']:8.4f} │ {result_mlp_reg['r2']:10.4f} │
│ CNN 1D Regresi              │ {result_cnn_reg['mse']:8.4f} │ {result_cnn_reg['mae']:8.4f} │ {result_cnn_reg['r2']:10.4f} │
└─────────────────────────────┴──────────┴──────────┴────────────┘
""")

print("\n[✓] SEMUA EKSPERIMEN SELESAI!")
print("[✓] File visualisasi yang dihasilkan:")
files_generated = [
    "01_eksplorasi_data.png",
    "02_history_mlp_klas.png",
    "03_cm_mlp_klas.png",
    "04_history_cnn_klas.png",
    "05_cm_cnn_klas.png",
    "06_history_mlp_reg.png",
    "07_scatter_mlp_reg.png",
    "08_history_cnn_reg.png",
    "09_scatter_cnn_reg.png",
    "10_eksperimen_bce_gagal.png",
    "11_kfold_cv.png",
    "12_ringkasan_semua_model.png",
]
for f in files_generated:
    print(f"     - {f}")

print("\n" + "=" * 70)
print("   KODE SELESAI - Lanjutkan dengan Laporan Akademik")
print("=" * 70)
