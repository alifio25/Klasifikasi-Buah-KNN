"""
Klasifikasi Citra Buah dengan KNN + Euclidean Distance
Alur mengikuti jurnal RIGGS Vol.4 No.3 (2025), versi Python:
Dataset -> Pre-processing -> Ekstraksi ciri -> Histogram & normalisasi -> KNN -> Evaluasi

Kebutuhan: pip install opencv-python numpy scikit-learn matplotlib

Cara pakai:
python klasifikasi_buah_knn.py                      # latih + evaluasi
python klasifikasi_buah_knn.py --predict gambar.jpg  # prediksi satu gambar
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, accuracy_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# ======================= KONFIGURASI (sesuaikan) =======================
DATASET_DIR = Path("fruits-360_100x100")      # folder hasil unduhan Fruits-360
TRAIN_DIR = DATASET_DIR / "Training"
TEST_DIR = DATASET_DIR / "Test"
# 10 jenis buah (kata kunci nama folder). Semua folder yang namanya memuat
# kata kunci digabung jadi satu kelas. Cek nama folder asli di dataset Anda.
CLASS_KEYWORDS = ["apple", "banana", "orange", "strawberry", "kiwi",
                    "lemon", "grape", "pear", "mango", "tomato"]
MAX_PER_CLASS = 300          # batasi jumlah gambar per kelas agar cepat
IMG_SIZE = (100, 100)        # ukuran asli Fruits-360 (jurnal memakai 500x500)
K_CANDIDATES = [1, 3, 5, 7, 9]
# ======================================================================


# ---------- 1. Pre-processing ----------
def preprocess(img_bgr):
    """Resize -> grayscale -> noise reduction -> binarisasi (mask objek)."""
    img = cv2.resize(img_bgr, IMG_SIZE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    # Latar putih -> objek lebih gelap, jadi pakai THRESH_BINARY_INV + Otsu
    _, mask = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return img, denoised, mask


# ---------- 2. Ekstraksi ciri (warna + bentuk) + histogram ternormalisasi ----------
def extract_features(img_bgr):
    img, gray, mask = preprocess(img_bgr)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = mask > 0
    if m.sum() < 10:                       # jaga-jaga jika mask kosong
        m = np.ones_like(m, dtype=bool)
        mask = m.astype(np.uint8) * 255

    # Warna: histogram Hue 16 bin (hanya piksel objek), dinormalisasi jumlah = 1
    hue_hist = cv2.calcHist([hsv], [0], mask, [16], [0, 180]).flatten()
    hue_hist /= hue_hist.sum() + 1e-8
    # Histogram keabuan objek 16 bin, dinormalisasi (padanan "normalisasi histogram" jurnal)
    gray_hist = cv2.calcHist([gray], [0], mask, [16], [0, 256]).flatten()
    gray_hist /= gray_hist.sum() + 1e-8
    # Statistik Saturation & Value
    sv_stats = [hsv[..., 1][m].mean() / 255, hsv[..., 1][m].std() / 255,
                hsv[..., 2][m].mean() / 255, hsv[..., 2][m].std() / 255]

    # Bentuk: dari kontur terbesar pada citra biner
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    x, y, w, h = cv2.boundingRect(c)
    shape = [area / (IMG_SIZE[0] * IMG_SIZE[1]),            # rasio luas
            w / (h + 1e-8),                                # aspect ratio
             4 * np.pi * area / (peri ** 2 + 1e-8),         # circularity
             area / (w * h + 1e-8)]                         # extent
    return np.concatenate([hue_hist, gray_hist, sv_stats, shape]).astype(np.float32)


# ---------- 3. Memuat dataset ----------
def load_split(split_dir):
    X, y = [], []
    for label in CLASS_KEYWORDS:
        folders = [d for d in sorted(split_dir.iterdir())
                    if d.is_dir() and label in d.name.lower()]
        files = [f for d in folders for f in sorted(d.glob("*.jpg"))][:MAX_PER_CLASS]
        for f in files:
            img = cv2.imread(str(f))
            if img is not None:
                X.append(extract_features(img))
                y.append(label)
        print(f"  {split_dir.name}/{label}: {len(files)} gambar")
    return np.array(X), np.array(y)


# ---------- 4. KNN + Euclidean ----------
def make_knn(k):
    # metric="euclidean" = jarak Euclidean, sesuai judul jurnal
    return KNeighborsClassifier(n_neighbors=k, metric="euclidean")


def main():
    print("Memuat data latih...")
    X_train, y_train = load_split(TRAIN_DIR)
    print("Memuat data uji...")
    X_test, y_test = load_split(TEST_DIR)

    scaler = StandardScaler().fit(X_train)       # skala fitur seragam (penting untuk Euclidean)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    # Pilih k terbaik dengan cross-validation pada data latih (bukan data uji)
    cv_scores = {k: cross_val_score(make_knn(k), X_train_s, y_train, cv=5).mean()
                for k in K_CANDIDATES}
    for k, s in cv_scores.items():
        print(f"k={k}: akurasi CV = {s:.4f}")
    best_k = max(cv_scores, key=cv_scores.get)
    print(f"\nk terbaik = {best_k}")

    # Evaluasi akhir pada data uji
    knn = make_knn(best_k).fit(X_train_s, y_train)
    y_pred = knn.predict(X_test_s)
    print(f"Akurasi data uji: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, xticks_rotation=45)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Confusion matrix disimpan: confusion_matrix.png")
    return scaler, knn


def predict_one(path):
    scaler, knn = main_cached()
    img = cv2.imread(path)
    feat = scaler.transform([extract_features(img)])
    print(f"Prediksi: {knn.predict(feat)[0]}")


def main_cached():
    return main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", help="path gambar untuk diprediksi")
    args = ap.parse_args()
    if args.predict:
        predict_one(args.predict)
    else:
        main()