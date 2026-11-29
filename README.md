# Klasifikasi Cacat Sel Surya pada Citra Electroluminescence

**Workshop ASLABKOM 2026 — Decoding Deep Learning: From Neurons to Predictions**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/USERNAME/NAMA-REPO/blob/main/Praktek_peserta.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Data License](https://img.shields.io/badge/Data-CC%20BY--NC--SA%204.0-lightgrey)

---

## Daftar Isi

1. [Ringkasan](#1-ringkasan)
2. [Ruang Lingkup dan Batasan](#2-ruang-lingkup-dan-batasan)
3. [Dataset](#3-dataset)
4. [Metodologi](#4-metodologi)
5. [Arsitektur Model](#5-arsitektur-model)
6. [Evaluasi](#6-evaluasi)
7. [Eksperimen Terkontrol](#7-eksperimen-terkontrol)
8. [Panduan Menjalankan](#8-panduan-menjalankan)
9. [Struktur Repositori](#9-struktur-repositori)
10. [Hasil Praktikum](#10-hasil-praktikum)
11. [Referensi dan Lisensi](#11-referensi-dan-lisensi)

---

## 1. Ringkasan

Repositori ini memuat notebook praktikum yang dikerjakan pada Workshop ASLABKOM 2026 (Aslabkom ITPLN, 29 November 2026) dengan pemateri Ir. Pristian Dwi Putra, ST., MT.

Tujuan praktikum adalah membangun model *convolutional neural network* (CNN) yang mengklasifikasikan citra electroluminescence (EL) satu sel surya ke dalam dua kelas, **Sehat** dan **Cacat**, serta menganalisis jenis kesalahan yang dihasilkan model.

| Aspek | Keterangan |
|---|---|
| Tugas | Klasifikasi biner citra |
| Data | ELPV, 2.624 citra satu sel (300 × 300 piksel, grayscale) |
| Model | CNN sederhana, 170.946 parameter |
| Kerangka kerja | TensorFlow / Keras |
| Fokus analisis | Cacat lolos, alarm palsu, dan pengaruh ambang keputusan |
| Level | Pemula |

### Kompetensi yang dilatih

- Menyusun dan menjelaskan arsitektur neural network (Conv2D, Pooling, Dense, ReLU, Softmax)
- Melatih model dan membaca kurva loss dan akurasi
- Mengevaluasi model dengan confusion matrix, recall, dan tingkat alarm palsu, bukan hanya akurasi
- Merancang dan menafsirkan eksperimen dengan satu perubahan konfigurasi
- Menyatakan keterbatasan hasil secara jujur

---

## 2. Ruang Lingkup dan Batasan

- Model ini adalah **prototipe edukasi**, bukan alat inspeksi operasional.
- Cirata hanya menjadi konteks cerita dan dokumentasi lapangan dari pemateri. Data latih berasal dari **ELPV** dan tidak dinyatakan sebagai data Cirata.
- Citra EL berbeda dari foto ponsel maupun citra termal drone. Satu citra mewakili **satu sel**, bukan satu modul atau satu pembangkit.
- Pengambilan citra EL di lapangan tidak dibahas dalam praktikum ini.
- Data 20% (525 citra) berfungsi sebagai **data evaluasi/validasi workshop**. Karena hasilnya dipantau berulang selama training dan eksperimen, data ini **bukan test set akhir yang independen**.
- Penggunaan di lokasi lain memerlukan data lokasi tersebut, test set independen, dan analisis kesalahan tambahan.

---

## 3. Dataset

**ELPV** (Electroluminescence PhotoVoltaic) memuat 2.624 citra sel surya dengan anotasi kemungkinan cacat pada empat tingkat: 0, 1/3, 2/3, dan 1.

Untuk tugas dua kelas, notebook menerapkan aturan penyederhanaan label:

| Anotasi dataset | Label |
|:-:|:-:|
| < 0,5 (0 dan 1/3) | Sehat (0) |
| ≥ 0,5 (2/3 dan 1) | Cacat (1) |

Catatan interpretasi:

- Kelas Sehat memuat anotasi 1/3, sehingga bukan jaminan sel bebas dari seluruh masalah.
- Nilai anotasi bukan persentase luas kerusakan dan bukan klaim kehilangan daya.
- Ambang pembentukan label (0,5) berbeda fungsi dari ambang keputusan pada skor model (Bagian 6).

---

## 4. Metodologi

### 4.1 Alur kerja

```mermaid
flowchart LR
    A[0. Setup] --> B[1. Build]
    B --> C[2. Train]
    C --> D[3. Predict]
    D --> E[4. Eksperimen]
    E --> F[5. Refleksi]
    F --> G[6. Simpan]
    G --> H[7. Diskusi]
```

| Tahap | Waktu (WIB) | Keluaran | Checkpoint |
|---|:-:|---|:-:|
| 0. Setup | 10.31 – 10.41 | Pustaka dan dataset siap digunakan | C0 |
| 1. Build | 10.41 – 11.08 | Data terproses, model tersusun | C1 |
| 2. Train | 11.08 – 11.30 | Riwayat loss dan akurasi | C2 |
| 3. Predict | 11.30 – 12.03 | Evaluasi cacat lolos dan alarm palsu | C3 |
| 4. Eksperimen | 12.03 – 12.28 | Hipotesis dibandingkan dengan hasil | – |
| 5. Refleksi | 12.28 – 12.36 | Satu kesimpulan dan satu keterbatasan | – |
| 6. Simpan | 12.36 – 12.46 | Model, konfigurasi, dan notebook tersimpan | – |
| 7. Diskusi | 12.46 – 13.01 | Perbandingan tebakan manual dan model | – |

### 4.2 Praproses data

| Parameter | Nilai |
|---|---|
| Ukuran citra | 64 × 64 piksel (hasil resize dari 300 × 300) |
| Normalisasi | Nilai piksel dibagi 255 (skala 0–1) |
| Pembagian data | 80% latih / 20% evaluasi, *stratified* |
| Jumlah data | 2.099 latih, 525 evaluasi |
| Random state | 42 |

### 4.3 Konfigurasi training

| Parameter | Nilai |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Metrik | Accuracy |
| Epoch | 10 |
| Batch size | 32 |
| Seed | 42 |

---

## 5. Arsitektur Model

```text
Input (64 × 64 × 1)
 ├─ Conv2D(16, 3×3, ReLU) → MaxPooling2D
 ├─ Conv2D(32, 3×3, ReLU) → MaxPooling2D
 ├─ Conv2D(64, 3×3, ReLU) → MaxPooling2D
 ├─ Flatten
 ├─ Dense(64, ReLU)
 └─ Dense(2, Softmax)  →  skor [Sehat, Cacat]
```

| Layer | Output | Parameter |
|---|:-:|--:|
| Conv2D (16 filter) | 62 × 62 × 16 | 160 |
| MaxPooling2D | 31 × 31 × 16 | 0 |
| Conv2D (32 filter) | 29 × 29 × 32 | 4.640 |
| MaxPooling2D | 14 × 14 × 32 | 0 |
| Conv2D (64 filter) | 12 × 12 × 64 | 18.496 |
| MaxPooling2D | 6 × 6 × 64 | 0 |
| Flatten | 2.304 | 0 |
| Dense (64 neuron) | 64 | 147.520 |
| Dense (2 neuron) | 2 | 130 |
| **Total** | | **170.946** |

Parameter pada layer Dense pertama dihitung sebagai `2.304 × 64 + 64 = 147.520` (weight ditambah bias). Nilai-nilai inilah yang dipelajari model selama training; jumlah neuron, fungsi aktivasi, dan jumlah epoch merupakan pilihan konfigurasi.

---

## 6. Evaluasi

### 6.1 Metrik

Kelas positif didefinisikan sebagai **Cacat**. Prediksi Cacat diberikan bila `skor_cacat ≥ ambang`.

|  | Prediksi Sehat | Prediksi Cacat |
|---|:-:|:-:|
| **Aktual Sehat** | True Negative | False Positive (alarm palsu) |
| **Aktual Cacat** | False Negative (cacat lolos) | True Positive (cacat tertangkap) |

| Metrik | Definisi |
|---|---|
| Akurasi | (TP + TN) / total data |
| Recall | TP / (TP + FN) |
| Tingkat alarm palsu | FP / (FP + TN) |
| Precision | TP / (TP + FP) |

### 6.2 Pembanding dasar

Notebook membandingkan model dengan *baseline* yang selalu memprediksi **Sehat**. Selisih akurasi terhadap baseline ini dipakai untuk menunjukkan bahwa akurasi saja tidak cukup menilai kemampuan model menemukan sel cacat; recall dan jumlah cacat lolos harus dibaca bersamaan.

### 6.3 Pengaruh ambang keputusan

Skor model yang sama dievaluasi pada tiga ambang (0,3; 0,5; 0,7) tanpa training ulang.

| Ambang | Kecenderungan umum |
|:-:|---|
| 0,3 | Cacat lolos berkurang, alarm palsu bertambah |
| 0,5 | Titik acuan (default) |
| 0,7 | Alarm palsu berkurang, cacat lolos bertambah |

Kecenderungan di atas bersifat umum. Nilai aktual bergantung pada hasil eksekusi masing-masing.

---

## 7. Eksperimen Terkontrol

Setiap peserta memilih satu kartu konfigurasi (berdasarkan digit terakhir NIM) dan mencatat hipotesis sebelum menjalankannya.

| Kartu | Ukuran | Epoch | Data latih | Ambang | Variabel yang diuji |
|:-:|:-:|:-:|:-:|:-:|---|
| 0 | 64 | 10 | 100% | 0,5 | Pembanding |
| 1 | 32 | 10 | 100% | 0,5 | Resolusi lebih rendah |
| 2 | 96 | 10 | 100% | 0,5 | Resolusi lebih tinggi |
| 3 | 64 | 3 | 100% | 0,5 | Epoch lebih sedikit |
| 4 | 64 | 20 | 100% | 0,5 | Epoch lebih banyak |
| 5 | 64 | 10 | 25% | 0,5 | Data latih 25% |
| 6 | 64 | 10 | 50% | 0,5 | Data latih 50% |
| 7 | 64 | 10 | 100% | 0,3 | Ambang lebih rendah |
| 8 | 64 | 10 | 100% | 0,7 | Ambang lebih tinggi |
| 9 | 64 | 25 | 25% | 0,5 | Data sedikit dan epoch banyak |

Ketentuan protokol:

- Kartu 0, 7, dan 8 memakai model utama dan skor yang sama tanpa training ulang; hanya ambang yang berbeda.
- Kartu lainnya dilatih dari awal dengan seed 42. Subset data dipilih secara *stratified*.
- Kartu 1 dan 2 turut mengubah jumlah parameter Dense karena adanya `Flatten`, sehingga efeknya bukan semata resolusi.
- Kartu 9 mengubah dua variabel sekaligus sehingga tidak mengisolasi satu penyebab.
- Satu hasil tidak cukup untuk menyimpulkan bahwa suatu konfigurasi selalu lebih baik.

---

## 8. Panduan Menjalankan

### Google Colab (disarankan)

1. Buka tautan **Open in Colab** di bagian atas halaman.
2. Pilih runtime **CPU**. GPU tidak diperlukan.
3. Jalankan sel secara berurutan dengan `Shift + Enter`.
4. Ganti setiap `ISI_DI_SINI` dengan nilai yang diminta pada petunjuk sel.

### Lingkungan lokal

```bash
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install tensorflow numpy matplotlib pillow scikit-learn jupyter
pip install elpv-dataset==1.0.0.post1

jupyter notebook Praktek_peserta.ipynb
```

### Prasyarat

| Komponen | Keterangan |
|---|---|
| Python | 3.10 atau lebih baru |
| Pustaka | TensorFlow, NumPy, Matplotlib, Pillow, scikit-learn, elpv-dataset 1.0.0.post1 |
| Perangkat keras | CPU memadai |

Notebook ini dibagikan **tanpa output tersimpan**. Seluruh angka yang tampil berasal dari eksekusi pengguna.

---

## 9. Struktur Repositori

```text
.
├── Praktek_peserta.ipynb          Notebook praktikum
├── model_panel_surya.keras        Model utama (dihasilkan Sel 6.1)
├── konfigurasi_panel_surya.json   Konfigurasi inferensi (dihasilkan Sel 6.1)
└── README.md
```

Berkas `model_panel_surya.keras` dan `konfigurasi_panel_surya.json` dihasilkan setelah Sel 6.1 dijalankan. Berkas konfigurasi mencatat ukuran input, normalisasi, urutan label, ambang keputusan, dan versi perangkat lunak. Ambang keputusan tidak tersimpan di dalam berkas `.keras`.

---

## 10. Hasil Praktikum

Bagian ini diisi setelah notebook dijalankan. Hasil dapat berbeda antar peserta dan antar runtime.

**Kartu eksperimen:** _(isi)_

| Metrik | Nilai |
|---|:-:|
| Akurasi model | _(isi)_ |
| Akurasi baseline (selalu Sehat) | _(isi)_ |
| Cacat tertangkap (recall) | _(isi)_ |
| Cacat lolos | _(isi)_ |
| Alarm palsu | _(isi)_ |

| Item | Catatan |
|---|---|
| Hipotesis awal | _(isi)_ |
| Hasil aktual | _(isi)_ |
| Kesimpulan | _(isi)_ |
| Keterbatasan | _(isi)_ |

---

## 11. Referensi dan Lisensi

**Dataset**

- Buerhop-Lutz, C. et al. (2018). *A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery.* European PV Solar Energy Conference and Exhibition (EU PVSEC).
- Deitsch, S. et al. (2019). *Automatic classification of defective photovoltaic module cells in electroluminescence images.* Solar Energy, 185.

Citra dataset berlisensi **CC BY-NC-SA 4.0** dan digunakan untuk keperluan edukasi non-komersial.

**Penyelenggara dan kontributor**

| Peran | Nama |
|---|---|
| Penyelenggara | Aslabkom ITPLN |
| Pemateri | Ir. Pristian Dwi Putra, ST., MT. |
| Peserta | Ummu Zhahirah Fadhilah ([@ummuzhahirahf](https://github.com/ummuzhahirahf)) |

Kerangka materi praktikum berasal dari Workshop ASLABKOM 2026. Isian, hasil, dan catatan pada repositori ini merupakan pekerjaan peserta.
