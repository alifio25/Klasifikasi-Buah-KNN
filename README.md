# Metodologi dan Alur Kerja Klasifikasi
- **Dataset:** Fruits-360 dengan 10 kelas buah. Jurnal juga memakai 10 jenis buah dari Kaggle dengan latar putih.
- **Pre-processing:** resize, grayscale, median filter (noise reduction), lalu binarisasi Otsu untuk memisahkan objek dari latar.
- **Ekstraksi ciri:** histogram Hue, statistik Saturation dan Value, serta bentuk (rasio luas, aspect ratio, circularity, extent).
- **Histogram dan normalisasi:** histogram keabuan objek dinormalisasi sehingga jumlahnya 1.
- **Klasifikasi:** KNN dengan metric="euclidean", nilai k dipilih lewat cross-validation.
- **Evaluasi:** akurasi, classification report, dan confusion matrix yang disimpan sebagai confusion_matrix.png.

Source Data set: https://github.com/fruits-360/fruits-360-100x100
