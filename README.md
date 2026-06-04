# Tempeh Fermentation Classification (Few-Shot Learning)

Proyek ini bertujuan untuk mengklasifikasikan tahap fermentasi tempe (Day-0, Day-1, Day-2) menggunakan pendekatan **Few-Shot Learning**. Fokus utama proyek ini adalah menangani tantangan visual yang subtil dalam membedakan fase fermentasi yang sangat mirip, terutama antara Day-1 dan Day-2.

## 📂 Struktur Folder
```text
.
├── data/               # Dataset tempe (Day-0, Day-1, Day-2)
├── models/             # Folder penyimpanan model weights (.pth)
│   └── tempeh_resnet50_best.pth
├── scripts/            # Script untuk evaluasi dan testing
│   ├── test.py         # Test akurasi keseluruhan (3-Way)
│   └── test_day1_vs_day2.py  # Analisis mendalam khusus Day-1 vs Day-2
├── data_loader.py      # Pengaturan dataset, split 80/20, & augmentasi
├── main.py             # Script utama untuk training
├── model.py            # Arsitektur Prototypical Network + ResNet50
├── sampler.py          # Episodic Batch Sampler untuk Few-Shot
└── README.md           # Dokumentasi proyek
```

## 🚀 Metodologi
1.  **Backbone**: ResNet-50 (Pre-trained on ImageNet).
2.  **Architecture**: **Prototypical Networks**, yang menghitung rata-rata fitur (*prototype*) tiap kelas dan mengklasifikasikan berdasarkan kemiripan.
3.  **Distance Metric**: **Cosine Similarity** dengan learnable temperature scaling.
4.  **Loss Function**: Gabungan antara **Cross-Entropy Loss** (dengan Label Smoothing 0.1) dan **Triplet Margin Loss** (margin 0.3) untuk pemisahan fitur yang lebih tegas.
5.  **Resolution**: **320x320** (dioptimalkan untuk performa visual dan batasan VRAM 6GB).

## 📊 Hasil Evaluasi Terakhir (Data Test 20%)
*   **Overall Accuracy (3-Way)**: **92.00%**
*   **Binary Accuracy (Day-1 vs Day-2)**: **86.30%**
    *   Recall Day-1: 83%
    *   Recall Day-2: 90% (Peningkatan signifikan dalam mengenali Day-2 yang mirip Day-1).

## 🛠️ Cara Penggunaan

### 1. Persiapan
Pastikan folder `data/` memiliki struktur:
`data/Day-0/`, `data/Day-1/`, `data/Day-2/`.

### 2. Training
Jalankan perintah berikut untuk melatih model dari awal (Output otomatis tersimpan di `models/`):
```bash
python main.py
```

### 3. Evaluasi
Untuk menjalankan evaluasi, pastikan Anda berada di root directory proyek.

**Test Akurasi Keseluruhan (3-Way):**
```bash
$env:PYTHONPATH='.'; python scripts/test.py
```

**Test Spesifik Day-1 vs Day-2:**
```bash
$env:PYTHONPATH='.'; python scripts/test_day1_vs_day2.py
```

## 📝 Future Work
*   Penggunaan resolusi gambar yang lebih tinggi (misal 448x448) pada perangkat dengan VRAM > 8GB.
*   Eksperimen dengan arsitektur Vision Transformer (ViT).
*   Implementasi Knowledge Distillation untuk deployment di perangkat mobile.
