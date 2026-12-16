# Dataset Riset: Kematangan TBS Kelapa Sawit

Dataset berisi **4.728 citra unik** tandan buah segar (TBS) kelapa sawit dalam **5 kelas kematangan berurutan (ordinal)**. Analisis data menemukan bahwa **47% citra berada dalam kelompok foto yang bocor lintas split** pada pembagian bawaan, sehingga penelitian ini memakai **split berbasis kelompok foto per tandan/sesi** sebagai split utama.

> **Sumber dataset:** An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading (https://data.mendeley.com/datasets/424y96m6sw/1)
> Deskripsi dataset (4.728 citra, 5 tahap Immature–Decayed) sama dengan dataset yang dipakai pada penelitian CFO-RetinaNet, tetapi sumber resminya perlu dikonfirmasi.

---

## 1. Struktur folder asli

```
Dataset_asli/
├── Images/
│   ├── 0Immature/        (758 file)
│   ├── 1PartiallyRipe/   (1.406 file)
│   ├── 2FullyRipe/       (1.499 file)
│   ├── 3OverRipe/        (666 file)
│   └── 4Decayed/         (411 file)
└── Train_val_test_split/
    ├── Training.txt      (3.306 nama file)
    ├── Validation.txt    (704 nama file)
    └── Testing.txt       (718 nama file)
```

Total 4.740 file `.jpg`. Sebanyak 12 file bernama `... (1).jpg` adalah **duplikat persis** (MD5 identik dengan file aslinya) dan tidak tercantum di split mana pun, sehingga dikeluarkan. Dataset kerja = **4.728 citra**.

## 2. Distribusi kelas

| Kelas (urutan) | Jumlah | % | Ciri visual utama |
| --- | ---: | ---: | --- |
| 0 Immature | 758 | 16,0 | Brondolan ungu kehitaman; banyak difoto masih di pohon |
| 1 PartiallyRipe | 1.405 | 29,7 | Merah gelap dengan sedikit oranye |
| 2 FullyRipe | 1.489 | 31,5 | Merah-oranye dominan, mulai ada brondolan lepas |
| 3 OverRipe | 665 | 14,1 | Brondolan berkurang, soket kosong dan duri dominan |
| 4 Decayed | 411 | 8,7 | Hampir tanpa buah, duri kering cokelat-krem |
| **Total** | **4.728** | **100** | |

Rasio ketidakseimbangan (terbanyak / tersedikit) = 1.489 / 411 = **3,6** (kategori sedang).

## 3. Properti teknis

| Properti | Nilai |
| --- | --- |
| Ukuran citra | Semua **256 × 256** piksel |
| Mode warna | Semua RGB |
| Format | Semua JPEG |
| File rusak | 0 |
| Ukuran file (median per kelas) | 53–60 KB |

Citra sudah diperkecil dari foto aslinya, sehingga detail halus brondolan sebagian hilang. Karena itu input model **tidak diperkecil lebih jauh** dari 224 × 224.

## 4. Split bawaan pembuat dataset

| Split | Jumlah | % |
| --- | ---: | ---: |
| Training | 3.306 | 69,9 |
| Validation | 704 | 14,9 |
| Testing | 718 | 15,2 |

Split bawaan **stratified per kelas** (proporsi kelas hampir identik di ketiga split), tetapi dibagi **acak per gambar**. Akibatnya foto-foto beruntun dari tandan yang sama tersebar ke Training dan Testing (lihat bagian 6).

## 5. Ringkasan temuan analisis data

|Aspek | Temuan | Tindakan |
| --- | --- | --- |
|Duplikat persis | 12 file "(1)", MD5 identik | Dikeluarkan |
|Properti teknis | Seragam, tidak ada file rusak | Resize ke 224 × 224 |
|Ketidakseimbangan | Rasio 3,6 | Metrik utama macro-F1 |


Rincian metrik dan hasil acuan ada di [`metrik evaluasi/metrik.md`](../metrik%20evaluasi/metrik.md).



## 8. Keterbatasan dataset

- **Tidak ada ID tandan.** Pengelompokan memakai heuristik kemiripan visual dan nomor file, sehingga kebocoran terukur adalah batas bawah.
- **Label tidak diverifikasi ahli.** Beberapa label tampak jelas keliru (mis. `PartiallyRipe921/928/704`, `Immature520–522`).
- **Kelas Decayed** diperlakukan sebagai tahap setelah OverRipe sesuai susunan pembuat dataset, padahal di industri sering dianggap kelas mutu.
- **Bias latar** antar kelas tidak bisa dihilangkan sepenuhnya.
