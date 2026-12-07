# Hasil M4: Evaluasi validasi dan audit kebocoran data

**Kelompok 03 · IF25-40304 Pembelajaran Mesin Multimodal**

**Status:** Evaluasi validasi (`random` vs `grouped`), audit kebocoran latih–validasi, dan prediksi pada bundle test privat dosen (`results/m4/hasil_test_kelompok_03.csv`) telah **selesai**. Dokumen ini merupakan ringkasan protokol dan hasil M4 yang tersinkronisasi dengan artefak di `results/m4/` dan `notebooks/m4/` (PDF protokol pengumpulan mengikuti templat `protokol-m4.docx` sesuai `reports/m4/instruksi.docx`).

## Protokol evaluasi

| Data | Jumlah | Penggunaan |
|---|---:|---|
| `train.csv` | 2.072 | Sumber data latih M2. Filter caption menyisakan 2.052 pasangan untuk pembagian latih dan dev proyeksi. Pada M4, berkas ini hanya dipakai untuk audit, bukan untuk pelatihan ulang. |
| `val.csv` | 275 | Seluruh pasangan menjadi galeri kandidat. Pada tiap pembagian, 55 pasangan dinilai sebagai kueri per arah; 220 pasangan sisanya tetap ada di galeri. |
| Bundle test dosen | 416 galeri, 181 kueri ID | Inferensi satu kali (`teks_ID->gambar`, Top-10 per kueri = 1.810 baris) memakai `SigLIP 2 Base + ProyeksiResidual` (ensemble 3 seed `42, 123, 456`) tanpa pelatihan ulang atau penyetelan. |

Random split memilih 55 `image_id` secara acak tanpa pengulangan. Grouped split memilih kombinasi kategori utuh yang berjumlah tepat 55 pasangan. Gambar dan caption Indonesia serta Inggris dari ID yang sama mengikuti pembagian yang sama. Kedua skema memakai seed `42`, `123`, dan `456`. Setiap skema menghasilkan tiga run dengan galeri yang sama.

Tiga varian yang diuji: **SigLIP 2 Base** (`ViT-B-16-SigLIP2-256`, `webli`), **NLLB-CLIP-SigLIP** (`nllb-clip-base-siglip`, `v1`), dan **SigLIP 2 Base + Proyeksi Residual**. Semua encoder tetap beku. Proyeksi hanya diterapkan pada embedding caption Indonesia. Checkpoint M2 untuk seed `42`, `123`, dan `456` diverifikasi dengan SHA-256 terhadap catatan M3; random dan grouped memakai checkpoint yang sama pada seed yang sama. M0 dan M1 tidak dijalankan pada evaluasi internal ini.

Jawaban benar ditentukan oleh `image_id`. Recall@K adalah proporsi kueri dengan pasangan benar di K teratas. Karena tiap kueri memiliki satu pasangan benar, AP@10 bernilai `1/peringkat` jika pasangan benar masuk 10 teratas, dan nol jika tidak; mAP@10 adalah rata-ratanya. Skor dihitung untuk empat arah pencarian. CSV ringkasan memuat rata-rata dan simpangan baku sampel dari tiga seed; variasi ini bersifat deskriptif karena kueri antarseed dapat beririsan dan varian residual berganti checkpoint antarseed.

## Hasil random versus grouped

Pilot SigLIP 2 Base pada random seed `42` memeriksa alur pencocokan ID, ranking, dan perhitungan metrik. Evaluasi lengkap di Colab menghasilkan **72 kombinasi** (3 varian × 6 split × 4 arah) dan **3.960 baris ranking**. Penghitungan ulang dari ranking cocok dengan metrik per split, ringkasan antar-seed, dan selisih per seed.

Pada pilot, Recall@1 teks Indonesia → gambar adalah **61,82%** (34/55), sedangkan teks Inggris → gambar **70,91%** (39/55). Keduanya hanya mewakili random seed `42`, bukan ringkasan tiga seed di bawah.

Tiap sel skor mengurutkan **Recall@1 / Recall@5 / Recall@10 / mAP@10**, dalam persen dan dirata-ratakan atas tiga seed. Kolom terakhir adalah selisih Recall@1 (*grouped − random*) dalam poin persentase, dihitung sebelum pembulatan. ID = bahasa Indonesia, EN = bahasa Inggris.

| Model | Arah pencarian | Random (%) | Grouped (%) | Selisih R@1 (poin) |
|---|---|---:|---:|---:|
| SigLIP 2 Base | Teks ID → gambar | 55,76 / 81,21 / 86,67 / 65,62 | 57,58 / 82,42 / 90,91 / 68,47 | +1,82 |
| SigLIP 2 Base | Teks EN → gambar | 65,45 / 87,88 / 93,33 / 74,03 | 64,24 / 95,15 / 98,79 / 76,83 | −1,21 |
| SigLIP 2 Base | Gambar → teks ID | 57,58 / 86,06 / 90,91 / 70,00 | 56,97 / 89,70 / 97,58 / 70,67 | −0,61 |
| SigLIP 2 Base | Gambar → teks EN | 60,61 / 89,09 / 93,33 / 72,33 | 69,09 / 94,55 / 98,79 / 80,21 | +8,48 |
| NLLB-CLIP-SigLIP | Teks ID → gambar | 20,61 / 40,00 / 50,91 / 28,41 | 23,64 / 43,03 / 56,97 / 32,00 | +3,03 |
| NLLB-CLIP-SigLIP | Teks EN → gambar | 28,48 / 56,97 / 66,67 / 39,87 | 41,21 / 70,30 / 78,18 / 52,58 | +12,73 |
| NLLB-CLIP-SigLIP | Gambar → teks ID | 21,21 / 46,67 / 53,33 / 31,51 | 25,45 / 55,15 / 60,00 / 36,35 | +4,24 |
| NLLB-CLIP-SigLIP | Gambar → teks EN | 29,09 / 50,30 / 62,42 / 39,14 | 40,61 / 67,88 / 84,24 / 52,24 | +11,52 |
| SigLIP 2 + Proyeksi Residual | Teks ID → gambar | 58,18 / 86,67 / 95,15 / 70,47 | 55,76 / 89,70 / 95,15 / 69,15 | −2,42 |
| SigLIP 2 + Proyeksi Residual | Teks EN → gambar | 65,45 / 87,88 / 93,33 / 74,03 | 64,24 / 95,15 / 98,79 / 76,83 | −1,21 |
| SigLIP 2 + Proyeksi Residual | Gambar → teks ID | 59,39 / 89,70 / 93,94 / 72,36 | 64,85 / 92,73 / 95,15 / 76,20 | +5,45 |
| SigLIP 2 + Proyeksi Residual | Gambar → teks EN | 60,61 / 89,09 / 93,33 / 72,33 | 69,09 / 94,55 / 98,79 / 80,21 | +8,48 |

Pada arah teks Indonesia → gambar, Recall@1 tertinggi diperoleh varian residual pada random (58,18%), tetapi SigLIP 2 Base pada grouped (57,58%). Varian residual tetap menghasilkan Recall@10 sebesar 95,15% pada kedua skema. Hasil arah Inggris sama antara kedua varian SigLIP 2 karena embedding caption Inggris tidak diproyeksikan. Galeri tidak berubah di antara skema, tetapi komposisi kuerinya berubah. Selisih skor tidak membuktikan efek kebocoran atau kemampuan generalisasi ke kategori baru.

**Kategori jarang.** `upacara/ritual` memiliki 2 pasangan dan `transportasi` 4 pasangan dalam validasi. Laporkan jumlah kueri bersama skor per kategori; kategori tanpa kueri pada suatu split diberi `NA`, bukan nol. Kuliner memiliki 106 pasangan, sehingga tidak pernah masuk sebagai kueri grouped dengan batas 55 pasangan, tetapi tetap ada di galeri. Tabel utama yang disarankan untuk laporan: varian, arah, skema, jumlah kueri dan kandidat, serta empat metrik dalam format rata-rata ± simpangan baku; tampilkan selisih antarskema dalam poin persentase.

## Audit latih–validasi dan cek sensitivitas

- Pemeriksaan ulang tidak menemukan ID gambar yang sama atau file gambar identik berdasarkan SHA-256 antara `train.csv` dan `val.csv`.
- Caption yang sama setelah normalisasi muncul pada **12 baris validasi**. Filter M2 membuang **20 baris latih** terkait sebelum pembagian latih/dev.
- Audit historis M2 menandai **13 baris validasi** sebagai risiko tinggi dan **24** untuk ditinjau. Di antara pasangan yang ditandai, `svl_141004060` (latih) dan `svl_143496781` (validasi) memiliki jarak hash perseptual minimum 0 walau file tidak identik. Pasangan ini lolos filter caption historis. Temuan kemiripan gambar berasal dari audit M2 yang tersimpan, bukan pemindaian perseptual baru di M4.
- M2 memakai skor `val.csv` untuk memilih encoder yang diberi proyeksi. Hasil internal M4 pada validasi yang sama tidak independen dari keputusan tersebut dan tidak dapat diklaim bebas kebocoran.

Cek sensitivitas menghitung ulang Recall@1 teks Indonesia → gambar tanpa kueri dari 13 baris berisiko tinggi, **tanpa mengubah galeri atau melatih ulang model**. Jumlah kueri yang dikeluarkan per seed (`42`, `123`, `456`) adalah 3/3/4 pada random dan 6/3/5 pada grouped.

| Model | Random: utama → sensitivitas | Grouped: utama → sensitivitas |
|---|---:|---:|
| SigLIP 2 Base | 55,76% → 56,07% | 57,58% → 59,48% |
| NLLB-CLIP-SigLIP | 20,61% → 20,63% | 23,64% → 24,48% |
| SigLIP 2 + Proyeksi Residual | 58,18% → 59,28% | 55,76% → 56,92% |

Arah selisih random–grouped tidak berubah untuk ketiga model dalam cek ini. Karena kueri yang dinilai berubah, hasilnya bukan estimasi langsung pengaruh kebocoran. Angka utama tetap berasal dari seluruh 55 kueri per split.

## Prediksi test set privat (`hasil_test_kelompok_03.csv`)

Prediksi resmi untuk bundle test privat dosen dihasilkan memakai model final M2–M3: **SigLIP 2 Base** (`ViT-B-16-SigLIP2-256`, `webli`, beku) + **`ProyeksiResidual`** teks Indonesia (ensemble rata-rata skor kosinus tiga seed `42`, `123`, `456`), tanpa pelatihan ulang, pemilihan model, atau penyetelan apa pun menggunakan data test.

- **Cakupan bundle test:** **416 gambar galeri** (`galeri-test.csv`, SHA-256 `a120c5ac...68fac`) dan **181 kueri bahasa Indonesia** (`kueri-test.csv`, arah `teks_ID->gambar`, SHA-256 `85af6235...d6f92`).
- **Berkas pengajuan:** [`results/m4/hasil_test_kelompok_03.csv`](../../results/m4/hasil_test_kelompok_03.csv) memuat **1.810 baris** (181 kueri × Top-10 peringkat terurut deterministik, kolom `arah,query_id,rank,hasil_id`, tanpa duplikat `hasil_id` per kueri, SHA-256 `575de2c7...90a71e4`). Ringkasan Top-1 untuk verifikasi kewajaran format tersedia di [`results/m4/ringkasan_top1_test_m4.csv`](../../results/m4/ringkasan_top1_test_m4.csv).
- **Catatan transparansi checkpoint (`metadata_test_m4.json`):** Inferensi test dijalankan di CPU lokal dengan mereproduksi bobot `ProyeksiResidual` (seed `42`, `123`, `456`) secara deterministik dari `train.csv` bersih sesuai protokol M2 (`checkpoint_source: "reproduced_from_train_m2_protocol"`), karena arsip `.pt` biner dari Google Drive tidak disimpan di repositori git. Karena direproduksi ulang di lingkungan CPU lokal (`torch 2.14.1+cpu`), SHA-256 berkas `.pt` berbeda dari hash `.pt` Google Drive pada M3/evaluasi validasi M4 (`matches_official_m2_sha256: false` pada ketiga seed). Notebook [`m4_prediksi_test.ipynb`](../../notebooks/m4/m4_prediksi_test.ipynb) mendukung kedua jalur: memuat arsip `.pt` resmi dari Google Drive (dengan verifikasi SHA-256) maupun reproduksi deterministik di CPU.

## Artefak dan reproduksi

- **Sumber angka validasi:** `ringkasan_per_skema.csv`, `metrik_per_split.csv`, `metrik_per_kategori.csv`, `delta_grouped_minus_random_pp.csv`, dan `ranking_top10.csv` di [`results/m4/evaluasi_lengkap_m4_20261203T075603Z_a4731d82/`](../../results/m4/evaluasi_lengkap_m4_20261203T075603Z_a4731d82/), serta pilot seed `42` di [`results/m4/pilot_siglip2_random_s42_20261203T070355Z_f5e2877b/`](../../results/m4/pilot_siglip2_random_s42_20261203T070355Z_f5e2877b/).
- **Manifest split validasi:** [`results/m4/split_val_m4.csv`](../../results/m4/split_val_m4.csv) dan [`results/m4/ringkasan_split_val_m4.csv`](../../results/m4/ringkasan_split_val_m4.csv).
- **Sumber audit kemiripan:** [`results/m2/audit_leakage_ringkasan.md`](../../results/m2/audit_leakage_ringkasan.md), [`results/m2/leakage_filter.csv`](../../results/m2/leakage_filter.csv), dan [`results/m2/pasangan_mirip.csv`](../../results/m2/pasangan_mirip.csv).
- **Notebook reproduksi:** [`m4_evaluasi_siglip2.ipynb`](../../notebooks/m4/m4_evaluasi_siglip2.ipynb) (pilot random seed `42`), [`m4_evaluasi_full.ipynb`](../../notebooks/m4/m4_evaluasi_full.ipynb) (evaluasi lengkap 3 varian × 6 split × 4 arah, termasuk generator manifest split deterministik), dan [`m4_prediksi_test.ipynb`](../../notebooks/m4/m4_prediksi_test.ipynb) (inferensi test set privat). Bundel dataset dan checkpoint `.pt` tidak disertakan dalam git; seluruh notebook mendukung eksekusi di Google Colab maupun CPU lokal.
- **Pengajuan test resmi:** [`results/m4/hasil_test_kelompok_03.csv`](../../results/m4/hasil_test_kelompok_03.csv) dan [`results/m4/metadata_test_m4.json`](../../results/m4/metadata_test_m4.json).

**Atribusi data:** SEA-VL Indonesian subset (`KORIKA-AI/sea-vl_crowdsourcing_id`, diturunkan dari `SEACrowd/sea-vl_crowdsourcing`, Cahyawijaya dkk., ACL 2025), lisensi **CC BY-SA 4.0** (<https://creativecommons.org/licenses/by-sa/4.0/>). Model `NLLB-CLIP-SigLIP` berlisensi **CC-BY-NC-4.0**. Lihat [`ATTRIBUTION.md`](../../ATTRIBUTION.md).
