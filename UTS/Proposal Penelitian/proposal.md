# PROPOSAL PENELITIAN

## KLASIFIKASI TINGKAT KEMATANGAN TANDAN BUAH SEGAR KELAPA SAWIT MENGGUNAKAN MODEL *HYBRID* EFFICIENTNET-B0 DAN *CONDITIONAL ORDINAL REGRESSION FOR NEURAL NETWORKS* (CORN)

**Paulenta Silvania Silitonga** · NPM 23081010208
Program Studi Informatika, Fakultas Ilmu Komputer
Universitas Pembangunan Nasional "Veteran" Jawa Timur
Mata Kuliah Riset Informatika · 2026

---

## Daftar Isi

- [BAB I Pendahuluan](#bab-i-pendahuluan)
  - [1.1 Latar Belakang](#11-latar-belakang)
  - [1.2 Rumusan Masalah](#12-rumusan-masalah)
  - [1.3 Tujuan Penelitian](#13-tujuan-penelitian)
  - [1.4 Manfaat Penelitian](#14-manfaat-penelitian)
  - [1.5 Batasan Masalah](#15-batasan-masalah)
- [BAB II Tinjauan Pustaka](#bab-ii-tinjauan-pustaka)
  - [2.1 Penelitian Terdahulu](#21-penelitian-terdahulu)
  - [2.2 Landasan Teori](#22-landasan-teori)
- [BAB III Metodologi Penelitian](#bab-iii-metodologi-penelitian)
- [Daftar Pustaka](#daftar-pustaka)

---

# BAB I PENDAHULUAN

## 1.1 Latar Belakang

Indonesia merupakan produsen minyak sawit terbesar di dunia [1]. Mutu minyak sawit mentah (*crude palm oil*, CPO) yang dihasilkan sangat dipengaruhi oleh tingkat kematangan tandan buah segar (TBS) saat dipanen. TBS yang matang memiliki kandungan minyak maksimal dengan kadar asam lemak bebas yang masih dapat diterima, dan penilaiannya didasarkan pada warna buah serta jumlah brondolan [2]. Di lapangan, penilaian kematangan masih banyak dilakukan secara visual oleh petugas sortasi, sehingga hasilnya dipengaruhi pencahayaan, kemiripan antartingkat yang berdekatan, dan subjektivitas petugas [3].

Penelitian berbasis pengolahan citra telah mencapai akurasi yang tinggi, tetapi kesalahannya terpusat pada tingkat kematangan yang bersebelahan. Madadum dkk. memperoleh akurasi 95,6% menggunakan YOLOv8n-cls pada empat kelas kematangan, dengan kesalahan terbanyak di antara tingkat yang bersebelahan [4]. Yunita dkk. menggabungkan EfficientNet-B3 dan Swin Transformer dengan akurasi 97,16%, namun kelas *Underripe* masih sering tertukar dengan kelas tetangganya [5]. Pola serupa juga dilaporkan pada buah lain yang matang secara bertahap, dan pendekatan regresi ordinal disarankan untuk menanganinya [6]. Kedua penelitian TBS tersebut memperlakukan tingkat kematangan sebagai kelas nominal, sehingga kesalahan satu tingkat dan kesalahan beberapa tingkat dinilai sama berat.

Wu dkk. telah menerapkan pendekatan ordinal berbasis CORAL pada dataset TBS lima kelas. Namun, penelitian tersebut menggunakan dua *backbone* InceptionV3 paralel dengan 26,74 juta parameter, menyarankan *backbone* yang lebih kecil untuk perangkat terbatas, dan belum mengevaluasi model dengan metrik ordinal [7]. Pada kasus *grading* kacang tanah, Tuna dan Güher menemukan bahwa CORN merupakan fungsi kerugian ordinal yang paling stabil di seluruh ekstraktor fitur yang diuji, dan EfficientNet-B0 memiliki parameter paling sedikit dengan inferensi CPU tercepat [8]. CORN memodelkan klasifikasi ordinal sebagai rangkaian tugas biner bersyarat, sehingga prediksinya konsisten secara urutan tanpa batasan *weight-sharing* seperti CORAL [9].

Berdasarkan uraian tersebut, penelitian ini menggabungkan EfficientNet-B0 [10] sebagai ekstraktor fitur berkebutuhan komputasi rendah dengan CORN sebagai lapisan keluaran ordinal untuk mengklasifikasikan lima tingkat kematangan TBS. Ketidakseimbangan kelas ditangani dengan *weighted random sampler*, pelatihan dilakukan dengan *fine-tuning* dua tahap, dan kinerja model dibandingkan dengan baseline softmax menggunakan metrik klasifikasi dan metrik ordinal.

## 1.2 Rumusan Masalah

1. Bagaimana mengimplementasikan model EfficientNet-B0 dengan regresi ordinal CORN untuk klasifikasi tingkat kematangan TBS kelapa sawit?
2. Bagaimana kinerja model EfficientNet-B0 dengan CORN berdasarkan metrik akurasi, macro-F1, *Mean Absolute Error* (MAE), dan *Quadratic Weighted Kappa* (QWK) dibandingkan dengan baseline softmax?
3. Bagaimana pola kesalahan klasifikasi model terhadap tingkat kematangan TBS yang bersifat ordinal?

## 1.3 Tujuan Penelitian

1. Mengimplementasikan model EfficientNet-B0 dengan regresi ordinal CORN untuk klasifikasi lima tingkat kematangan TBS kelapa sawit.
2. Mengukur kinerja model menggunakan akurasi, macro-F1, MAE, dan QWK, serta membandingkannya dengan baseline softmax pada pengaturan yang sama.
3. Menganalisis jarak kesalahan antartingkat dan kestabilan hasil model antar *seed*.

## 1.4 Manfaat Penelitian

1. **Bagi keilmuan**, penelitian ini memberikan perbandingan terkontrol antara pendekatan ordinal (CORN) dan nominal (softmax) pada klasifikasi kematangan TBS menggunakan metrik ordinal.
2. **Bagi penelitian selanjutnya**, hasil penelitian dapat menjadi acuan pembanding pada dataset yang sama.
3. **Bagi industri kelapa sawit**, model ringan yang dihasilkan berpotensi dikembangkan sebagai alat bantu sortasi TBS yang lebih objektif.

## 1.5 Batasan Masalah

1. Data yang digunakan adalah dataset publik citra TBS dari Kalimantan Tengah [11], tanpa pengambilan data sendiri.
2. Kelas kematangan terdiri atas lima kelas berurutan sesuai dataset: *Immature*, *Partially Ripe*, *Fully Ripe*, *Overripe*, dan *Decayed*.
3. Tugas yang dikerjakan adalah klasifikasi citra RGB dengan satu TBS per citra, tanpa deteksi atau segmentasi objek.
4. Pembagian data mengikuti pembagian bawaan dataset.
5. Model utama adalah EfficientNet-B0 dengan CORN; softmax hanya digunakan sebagai skenario pembanding.
6. *Hyperparameter* ditetapkan di awal tanpa proses optimasi.
7. Hasil dilaporkan sebagai rata-rata ± simpangan baku dari tiga *seed*.

---

# BAB II TINJAUAN PUSTAKA

## 2.1 Penelitian Terdahulu

Wu dkk. [7] mengusulkan CMF-Net, yaitu dua cabang InceptionV3 pada ruang warna LAB dengan *gated fusion*, BiFPN, *attention*, dan supervisi ordinal CORAL. Model diuji pada dataset publik lima kelas kematangan sawit dan memperoleh akurasi validasi 94,66% dengan 26,74 juta parameter, tetapi belum dievaluasi dengan metrik ordinal.

Tuna dan Güher [8] membandingkan lima ekstraktor fitur dengan tiga fungsi kerugian, yaitu *cross-entropy*, CORAL, dan CORN, pada 2.286 citra kacang tanah tiga kelas. CORN merupakan fungsi kerugian ordinal yang paling stabil di seluruh ekstraktor fitur, sedangkan EfficientNet-B0 memiliki 4,0 juta parameter dengan inferensi CPU tercepat.

Sheng dkk. [16] menerapkan EfficientNet-B0 dua cabang pada 3.662 citra retina APTOS 2019 dengan lima tingkat keparahan yang tidak seimbang. Cabang *class-balanced* menggunakan *weighted random sampler*, sedangkan cabang lain menggunakan *loss* ordinal berbasis jarak antartingkat. Model memperoleh QWK 0,8960 dan macro-F1 0,6832 (rata-rata tiga *seed*).

Madadum dkk. [4] dan Yunita dkk. [5] mengklasifikasikan kematangan TBS secara nominal dengan akurasi tinggi, tetapi kesalahan keduanya terpusat pada tingkat yang bersebelahan.

**Tabel 2.1 Perbandingan Penelitian Terdahulu**

| No. | Peneliti & Tahun | Arsitektur / Metode | Dataset & Kondisi | Hasil Utama |
|---|---|---|---|---|
| 1 | Wu dkk. (2026) [7] | CMF-Net: dua cabang InceptionV3 (LAB), *gated fusion*, BiFPN, *attention*, CORAL | Dataset publik, 5 kelas kematangan sawit | Akurasi validasi 94,66%; 26,74 juta parameter; belum dievaluasi dengan metrik ordinal |
| 2 | Tuna & Güher (2026) [8] | 5 ekstraktor fitur × *cross-entropy*, CORAL, CORN | 2.286 citra kacang tanah, 3 kelas ordinal | CORN paling stabil; EfficientNet-B0 4,0 juta parameter, inferensi CPU tercepat |
| 3 | Sheng dkk. (2026) [16] | EfficientNet-B0 dua cabang, *weighted random sampler*, *loss* ordinal berbasis jarak | 3.662 citra retina APTOS 2019, 5 tingkat, tidak seimbang | QWK 0,8960; macro-F1 0,6832 (rata-rata 3 *seed*) |
| 4 | Penelitian ini | EfficientNet-B0 + CORN, *weighted random sampler*, augmentasi *on-the-fly*, *fine-tuning* dua tahap | Dataset publik TBS, 5 kelas ordinal, tidak seimbang | – |

## 2.2 Landasan Teori

### 2.2.1 Tingkat Kematangan TBS

Tingkat kematangan TBS ditentukan dari warna buah dan jumlah brondolan [2]. Dataset yang digunakan membagi kematangan menjadi lima kelas berurutan [11].

| Peringkat | Kelas | Ciri visual |
|---|---|---|
| 1 | *Immature* | Hitam keunguan, belum ada brondolan |
| 2 | *Partially Ripe* | Hitam kejinggaan, sedikit brondolan |
| 3 | *Fully Ripe* | Merah kejinggaan |
| 4 | *Overripe* | Jingga, sebagian besar buah lepas |
| 5 | *Decayed* | Rusak atau busuk |

### 2.2.2 Citra Digital

Citra RGB direpresentasikan sebagai tensor berukuran tinggi × lebar × 3 kanal warna (merah, hijau, biru), dengan nilai piksel 0–255 pada setiap kanal. Pada klasifikasi kematangan TBS, informasi warna pada ketiga kanal merupakan ciri utama.

### 2.2.3 Convolutional Neural Network (CNN)

CNN mempelajari pola citra melalui lapisan konvolusi, yaitu kernel kecil yang digeser di atas citra untuk menghasilkan peta fitur. Komponen pendukungnya meliputi fungsi aktivasi, *batch normalization*, *pooling*, dan lapisan terhubung penuh. Lapisan awal mendeteksi tepi dan warna, sedangkan lapisan yang lebih dalam mendeteksi pola yang lebih abstrak.

### 2.2.4 EfficientNet-B0

EfficientNet memperbesar kedalaman, lebar, dan resolusi jaringan secara bersamaan melalui *compound scaling* [10]. EfficientNet-B0 merupakan model dasar dengan masukan 224 × 224 piksel. Model ini terdiri atas konvolusi awal 3 × 3, 16 blok MBConv dalam 7 tahap, konvolusi 1 × 1, dan *global average pooling* yang menghasilkan vektor fitur berukuran 1.280.

Setiap blok MBConv terdiri atas lima bagian:
- konvolusi ekspansi 1 × 1;
- *depthwise convolution*;
- *squeeze-and-excitation*;
- konvolusi proyeksi 1 × 1;
- koneksi pintas apabila ukuran masukan dan keluaran sama.

### 2.2.5 Transfer Learning dan Fine-Tuning Dua Tahap

*Transfer learning* memanfaatkan bobot hasil pelatihan pada ImageNet sebagai titik awal. Kumar dkk. [18] menunjukkan bahwa *fine-tuning* langsung pada seluruh lapisan dapat mendistorsi fitur *pretrained*. Pendekatan *linear probing then fine-tuning* mengatasi hal ini: kepala klasifikasi dilatih terlebih dahulu dengan *backbone* dibekukan, kemudian seluruh lapisan dilatih dengan *learning rate* yang lebih kecil. Anhar dkk. [19] menerapkan *transfer learning* dua tahap pada EfficientNet-B0 untuk klasifikasi kematangan pisang.

### 2.2.6 Klasifikasi Ordinal dan CORN

Klasifikasi ordinal menangani kelas yang memiliki urutan. Softmax memperlakukan kelas sebagai nominal, sehingga semua kesalahan dianggap sama berat. CORAL dan CORN memecah K kelas menjadi K − 1 tugas biner. CORAL menggunakan satu vektor bobot bersama untuk semua tugas, sedangkan CORN melatih tugas ke-k hanya pada sampel yang peringkatnya lebih tinggi dari k − 1. Peluang kumulatif CORN kemudian dihitung dengan aturan rantai [9]:

```
f_k = σ(z_k) = 1 / (1 + e^(−z_k))
P(y > r_k) = f_1 × f_2 × … × f_k
ŷ = 1 + Σ_{k=1}^{K−1} 1[ P(y > r_k) > 0,5 ]
```

Karena setiap f_k bernilai 0–1, peluang kumulatif selalu menurun, sehingga urutan prediksi konsisten. Fungsi kerugian CORN adalah *binary cross-entropy* pada subset bersyarat setiap tugas, dirata-ratakan terhadap total ukuran subset.

### 2.2.7 Penanganan Ketidakseimbangan Kelas

Ketidakseimbangan kelas membuat model cenderung bias ke kelas mayoritas [12]. *Oversampling* merupakan metode yang paling unggul pada CNN dan tidak menyebabkan *overfitting* [13]. *Weighted random sampler* memberi setiap sampel bobot yang berbanding terbalik dengan jumlah sampel di kelasnya [14], lalu mengambil sampel dengan pengembalian, sehingga setiap kelas berpeluang sama untuk terambil [15]:

```
w_i = 1 / N_{y_i}
P(kelas k) = (N_k × 1/N_k) / Σ_j (N_j × 1/N_j) = 1/K
```

### 2.2.8 Augmentasi Data

Augmentasi data menambah variasi data latih tanpa menambah data baru, sehingga membantu mengurangi *overfitting* [17]. Augmentasi *on-the-fly* diterapkan secara acak setiap kali citra diambil, sehingga jumlah berkas tidak bertambah.

### 2.2.9 Metrik Evaluasi

| Metrik | Definisi | Kegunaan |
|---|---|---|
| Akurasi | Jumlah prediksi benar / jumlah citra | Gambaran umum |
| *Precision* dan *recall* | Ketepatan dan kelengkapan prediksi per kelas | Kinerja tiap kelas |
| Macro-F1 | Rata-rata F1 setiap kelas dengan bobot sama | Kelas kecil tetap terhitung |
| MAE | Rata-rata \|y − ŷ\| | Jarak kesalahan antartingkat |
| QWK | Kesepakatan dengan penalti kuadratik | Kesalahan berjauhan dihukum lebih berat |
| *Confusion matrix* | Tabel kelas asli × kelas prediksi | Pola, jarak, dan arah kesalahan |

```
MAE = (1/N) Σ |y_i − ŷ_i|
κ_w = 1 − (Σ w_ij O_ij) / (Σ w_ij E_ij),   w_ij = (i − j)² / (K − 1)²
```

Metrik untuk klasifikasi ordinal mengacu pada pustaka dlordinal [20].

---

# BAB III METODOLOGI PENELITIAN

## 3.1 Alur Penelitian

```
1. Pengumpulan data
2. Eksplorasi dan pembersihan dataset
3. Pembagian dataset
4. Penanganan ketidakseimbangan kelas (data latih)
5. Augmentasi data latih (on-the-fly)
6. Preprocessing data
7. Perancangan model (arsitektur, fungsi kerugian, pelatihan dua tahap)
8. Implementasi model
9. Evaluasi model
```

Tahap 4 dan 5 hanya diterapkan pada data latih. Keluaran setiap tahap menjadi masukan tahap berikutnya.

## 3.2 Pengumpulan Data

Data yang digunakan adalah dataset publik *An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading* [11]. Dataset ini berisi citra RGB berukuran 256 × 256 piksel yang dikumpulkan di Kalimantan Tengah dan dibagi ke dalam lima kelas kematangan berurutan.

## 3.3 Eksplorasi dan Pembersihan Dataset

Pembersihan dilakukan dalam dua langkah:
1. Menghapus salinan berkas yang namanya berakhiran `(1)`.
2. Menghapus duplikat persis yang terdeteksi melalui hash MD5.

Setelah pembersihan diperoleh 4.728 citra. Jumlah citra per kelas tidak seimbang, dengan rasio ketidakseimbangan 1.489 / 411 = 3,62.

## 3.4 Pembagian Dataset

Pembagian data mengikuti pembagian bawaan dataset, mendekati 70 : 15 : 15.

**Tabel 3.1 Pembagian Dataset**

| Kelas | Latih | Validasi | Uji | Jumlah |
|---|---|---|---|---|
| *Immature* | 530 | 113 | 115 | 758 |
| *Partially Ripe* | 982 | 210 | 213 | 1.405 |
| *Fully Ripe* | 1.042 | 222 | 225 | 1.489 |
| *Overripe* | 465 | 98 | 102 | 665 |
| *Decayed* | 287 | 61 | 63 | 411 |
| **Jumlah** | **3.306** | **704** | **718** | **4.728** |

Fungsi setiap subset:
- **Data latih:** memperbarui bobot model.
- **Data validasi:** *early stopping* dan pemilihan model terbaik.
- **Data uji:** hanya digunakan sekali pada evaluasi akhir.

## 3.5 Penanganan Ketidakseimbangan Kelas

Data latih diambil menggunakan *weighted random sampler*. Setiap citra diberi bobot 1 / jumlah citra di kelasnya, lalu diambil dengan pengembalian sebanyak 3.306 kali per *epoch*. Karena total bobot setiap kelas sama dengan 1, peluang setiap kelas terambil menjadi 20%.

**Tabel 3.2 Bobot Weighted Random Sampler**

| Kelas | Citra latih | Bobot per citra | Proporsi asli | Proporsi setelah *sampling* |
|---|---|---|---|---|
| *Immature* | 530 | 0,001887 | 16,0% | 20% |
| *Partially Ripe* | 982 | 0,001018 | 29,7% | 20% |
| *Fully Ripe* | 1.042 | 0,000960 | 31,5% | 20% |
| *Overripe* | 465 | 0,002151 | 14,1% | 20% |
| *Decayed* | 287 | 0,003484 | 8,7% | 20% |

Data validasi dan data uji tetap menggunakan distribusi aslinya.

## 3.6 Augmentasi Data Latih

Augmentasi diterapkan *on-the-fly* hanya pada data latih.

**Tabel 3.3 Parameter Augmentasi**

| Teknik | Parameter | Alasan |
|---|---|---|
| *Random resized crop* | Luas 80–100%, keluaran 224 × 224 | Variasi jarak pengambilan tanpa banyak memotong tandan |
| *Flip* horizontal | p = 0,5 | Kematangan tidak bergantung arah |
| *Flip* vertikal | p = 0,5 | Kematangan tidak bergantung arah |
| Rotasi acak | 0–360° | Variasi sudut pandang |
| *Brightness* | ±15% | Variasi pencahayaan |
| *Contrast* | ±15% | Variasi kontras |
| Saturasi | ±5% | Variasi intensitas warna, dibatasi sangat kecil |
| *Hue* | Tidak diubah | Warna adalah ciri utama kematangan |
| *Gaussian blur* | Kernel 5, σ 0,1–2,0, p = 0,2 | Variasi ketajaman citra |

## 3.7 Preprocessing Data

**Data latih:** citra yang sudah berukuran 224 × 224 dari *random resized crop* diproses dalam dua langkah:
1. Dikonversi ke tensor, sehingga nilai piksel 0–255 menjadi 0–1.
2. Dinormalisasi dengan rerata (0,485; 0,456; 0,406) dan simpangan baku (0,229; 0,224; 0,225) ImageNet.

**Data validasi dan uji:** citra diproses dalam tiga langkah:
1. Diubah ukurannya dari 256 × 256 menjadi 224 × 224 piksel.
2. Dikonversi ke tensor.
3. Dinormalisasi dengan nilai yang sama.

## 3.8 Perancangan Model

### 3.8.1 Arsitektur

```
Citra 224 × 224 × 3
  └─ EfficientNet-B0 pretrained ImageNet (Torchvision IMAGENET1K_V1)
       └─ Global Average Pooling → vektor fitur 1.280
            └─ Dropout 0,2 → Linear 1.280 → 4 logit   (CORN, model utama)
                          → Linear 1.280 → 5 logit   (softmax, baseline)
```

Lapisan klasifikasi asli EfficientNet-B0 untuk 1.000 kelas diganti dengan kepala klasifikasi baru. Pada CORN, keempat logit diubah menjadi peluang bersyarat dengan sigmoid, lalu dikalikan berantai menjadi peluang kumulatif. Peringkat prediksi adalah 1 ditambah jumlah peluang kumulatif yang bernilai di atas 0,5.

### 3.8.2 Fungsi Kerugian

- **CORN:** *binary cross-entropy* pada subset bersyarat setiap tugas, dirata-ratakan terhadap total ukuran subset [9].
- **Baseline:** *cross-entropy* pada keluaran softmax lima kelas.

### 3.8.3 Pelatihan Dua Tahap

**Tabel 3.4 Pengaturan Pelatihan**

| Pengaturan | Tahap I | Tahap II |
|---|---|---|
| Bagian yang dilatih | Kepala klasifikasi (*backbone* dibekukan, *batch normalization* mode evaluasi) | Seluruh lapisan |
| *Learning rate* | 1 × 10⁻³ | 1 × 10⁻⁴ |
| *Epoch* | 5 | Maksimal 30 |
| *Early stopping* | – | *Patience* 7, berdasarkan macro-F1 validasi |
| *Optimizer* | AdamW, *weight decay* 1 × 10⁻⁴ | AdamW, *weight decay* 1 × 10⁻⁴ |
| *Batch size* | 32 | 32 |
| Presisi | *Mixed precision* (float16) | *Mixed precision* (float16) |

Pelatihan dibagi menjadi dua tahap karena kepala klasifikasi yang baru dipasang masih berbobot acak. Tahap I menstabilkan kepala klasifikasi tanpa mengubah fitur *pretrained* [18]. Tahap II menyesuaikan seluruh lapisan dengan citra TBS menggunakan *learning rate* sepuluh kali lebih kecil. Nilai *learning rate* mengikuti Anhar dkk. [19].

Model terbaik dipilih berdasarkan macro-F1 validasi tertinggi pada kedua tahap. Apabila nilainya sama, dipilih model dengan MAE validasi terkecil. Seluruh proses diulang dengan *seed* 42, 123, dan 2024.

## 3.9 Implementasi Model

Model diimplementasikan dengan bahasa Python menggunakan pustaka PyTorch dan Torchvision di Google Colab dengan GPU. Metrik evaluasi dihitung menggunakan scikit-learn. Bobot model terbaik setiap *seed* disimpan dalam berkas `.pt`.

## 3.10 Skenario Pengujian

**Tabel 3.5 Skenario Pengujian**

| Kode | Lapisan keluaran dan fungsi kerugian | Strategi pelatihan | Pembagian data | *Seed* |
|---|---|---|---|---|
| E1 | Softmax + *cross-entropy* (baseline) | *Fine-tuning* dua tahap | Bawaan | 42, 123, 2024 |
| E2 | CORN (model utama) | *Fine-tuning* dua tahap | Bawaan | 42, 123, 2024 |

Kedua skenario menggunakan data, *weighted random sampler*, augmentasi, dan *hyperparameter* yang sama, sehingga perbedaan hasil hanya berasal dari lapisan keluaran dan fungsi kerugian. Data uji tidak digunakan dalam pemilihan model.

## 3.11 Evaluasi Model

Evaluasi dilakukan pada 718 citra uji untuk setiap *seed*. Hasilnya dilaporkan sebagai rata-rata ± simpangan baku.

- **Metrik utama:** macro-F1 dan MAE.
- **Metrik pendukung:** akurasi, QWK, *recall* per kelas, persentase kesalahan ≥ 2 tingkat, dan porsi kesalahan satu tingkat.
- **Analisis pola kesalahan:** distribusi selisih tingkat (0–4) dan pasangan kelas yang tertukar pada *confusion matrix*.

---

# DAFTAR PUSTAKA

[1] USDA Foreign Agricultural Service, "Oilseeds: World Markets and Trade," Washington, DC, Oct. 2026.

[2] M. Shiddiq *et al.*, "Multispectral imaging and deep learning for oil palm fruit bunch ripeness detection," *Bulletin of Electrical Engineering and Informatics*, vol. 13, no. 6, pp. 4168–4181, Dec. 2024, doi: [10.11591/eei.v13i6.8120](https://doi.org/10.11591/eei.v13i6.8120).

[3] M. Y. M. A. Mansour, K. D. Dambul, and C. K. Yeep, "A review of non-destructive ripeness classification techniques for oil palm fresh fruit bunches," *Journal of Oil Palm Research*, vol. 35, no. 4, pp. 543–554, 2023, doi: [10.21894/jopr.2022.0063](https://doi.org/10.21894/jopr.2022.0063).

[4] H. Madadum, F. E. Nasir, and K. Haruehansapong, "Lightweight deep learning with intra-class half-mixing and geometric augmentation for imbalanced oil palm fresh fruit bunch ripeness classification," *AgriEngineering*, vol. 8, no. 7, Jul. 2026, doi: [10.3390/agriengineering8070296](https://doi.org/10.3390/agriengineering8070296).

[5] F. Yunita, U. Usman, and N. Sawitri, "Optimization of the EfficientNet-Swin Transformer hybrid model with dynamic attention and multi-task learning for accurate palm fruit classification," *International Journal of Intelligent Engineering and Systems*, vol. 19, no. 1, pp. 146–163, Jan. 2026, doi: [10.22266/ijies2026.0131.10](https://doi.org/10.22266/ijies2026.0131.10).

[6] S. Li, S. Guo, N. Yang, L. Sun, S. Zhang, and F. Li, "A task-specific architecture with multi-scale attention and shape-aware loss for strawberry phenophase recognition in complex fields," *Frontiers in Plant Science*, vol. 17, 2026, doi: [10.3389/fpls.2026.1888504](https://doi.org/10.3389/fpls.2026.1888504).

[7] J. Wu, X. Liu, J. Song, K. Zhang, and Y. Zhao, "Oil palm fruit maturity classification algorithm based on LAB dual-branch feature fusion," *Applied Sciences*, vol. 16, no. 14, Jul. 2026, doi: [10.3390/app16147292](https://doi.org/10.3390/app16147292).

[8] H. Tuna and A. B. Güher, "Robust peanut size grading via scale-augmented ordinal classification and morphological feature fusion," *Applied Sciences*, vol. 16, no. 19, Oct. 2026, doi: [10.3390/app16199897](https://doi.org/10.3390/app16199897).

[9] X. Shi, W. Cao, and S. Raschka, "Deep neural networks for rank-consistent ordinal regression based on conditional probabilities," *Pattern Analysis and Applications*, vol. 26, no. 3, pp. 941–955, Aug. 2023, doi: [10.1007/s10044-023-01181-9](https://doi.org/10.1007/s10044-023-01181-9).

[10] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. 36th Int. Conf. Machine Learning (ICML)*, 2019, pp. 6105–6114.

[11] Kamal, I. M. Mochammad, S. Nurahmi, L. Natawijaya, A. Kalili, and Muhammad, "An ordinal dataset for ripeness level classification in oil palm fruit quality grading," Mendeley Data, 2024, doi: [10.17632/424y96m6sw.1](https://doi.org/10.17632/424y96m6sw.1).

[12] J. M. Johnson and T. M. Khoshgoftaar, "Survey on deep learning with class imbalance," *Journal of Big Data*, vol. 6, art. 27, 2019, doi: [10.1186/s40537-019-0192-5](https://doi.org/10.1186/s40537-019-0192-5).

[13] M. Buda, A. Maki, and M. A. Mazurowski, "A systematic study of the class imbalance problem in convolutional neural networks," *Neural Networks*, vol. 106, pp. 249–259, 2018.

[14] R. Li *et al.*, "Method for the classification of tea diseases via weighted sampling and hierarchical classification learning," *International Journal of Agricultural and Biological Engineering*, vol. 17, no. 3, pp. 211–221, 2024, doi: [10.25165/j.ijabe.20241703.8236](https://doi.org/10.25165/j.ijabe.20241703.8236).

[15] A. Prahutama, Suparti, I. T. Utami, M. H. Mudafiq, and R. F. Ceballos, "Conditional ordinal regression based on chain rule probability in Swin Transformer for improved ordinal image classification," *MethodsX*, vol. 17, art. 104200, 2026, doi: [10.1016/j.mex.2026.104200](https://doi.org/10.1016/j.mex.2026.104200).

[16] Q. Sheng, Q. Dong, S. Wu, and W. Liang, "ORDER-DR: External validation of severity grading and referable-risk stratification from fundus images," *Frontiers in Endocrinology*, vol. 17, p. 1923216, 2026, doi: [10.3389/fendo.2026.1923216](https://doi.org/10.3389/fendo.2026.1923216).

[17] K. Alomar, H. I. Aysel, and X. Cai, "Data augmentation in classification and segmentation: A survey and new strategies," *Journal of Imaging*, vol. 9, no. 2, art. 46, 2023, doi: [10.3390/jimaging9020046](https://doi.org/10.3390/jimaging9020046).

[18] A. Kumar, A. Raghunathan, R. Jones, T. Ma, and P. Liang, "Fine-tuning can distort pretrained features and underperform out-of-distribution," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2022.

[19] A. Anhar, F. Wajidi, and C. Nur Insani, "Two-stage transfer learning with EfficientNetB0 for four-class banana ripeness classification," *Edumatic: Jurnal Pendidikan Informatika*, vol. 10, no. 2, pp. 300–309, 2026, doi: [10.29408/edumatic.v10i2.34588](https://doi.org/10.29408/edumatic.v10i2.34588).

[20] F. Bérchez-Moreno *et al.*, "dlordinal: A Python package for deep ordinal classification," *Neurocomputing*, art. 129305, 2025, doi: [10.1016/j.neucom.2024.129305](https://doi.org/10.1016/j.neucom.2024.129305).
