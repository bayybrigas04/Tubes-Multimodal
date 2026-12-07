# Tubes Multimodal — Kelompok 03 (Titut Encoder)

Pencarian lintas modal gambar ↔ teks pada data budaya Indonesia (*IF25-40304 Pembelajaran Mesin Multimodal*, Ganjil 2026/2027, Institut Teknologi Sumatera). Dataset yang digunakan adalah bundel mahasiswa **SEA-VL Indonesian subset** dengan caption bahasa Indonesia dan Inggris. Seluruh encoder pra-latih dibekukan (*frozen*), tidak ada data tambahan di luar bundel, dan *test set* privat tidak diakses sebelum dibuka dosen pada Pertemuan 13–14.

## Dataset dan atribusi

Data berasal dari **SEA-VL Indonesian subset** (`KORIKA-AI/sea-vl_crowdsourcing_id`, diturunkan dari `SEACrowd/sea-vl_crowdsourcing`), lisensi **CC BY-SA 4.0** (<https://creativecommons.org/licenses/by-sa/4.0/>). Rujukan: Cahyawijaya dkk. (2025), *Crowdsource, Crawl, or Generate? Creating SEA-VL, a Multicultural Vision-Language Dataset for Southeast Asia*, ACL. Kewajiban lisensi data, modifikasi bundel, dan lisensi encoder pra-latih (termasuk `NLLB-CLIP-SigLIP` berlisensi **CC-BY-NC-4.0**) dijelaskan di [`ATTRIBUTION.md`](ATTRIBUTION.md).

## Struktur repositori

```text
├── ATTRIBUTION.md                 # Kewajiban lisensi CC BY-SA 4.0 & lisensi model pra-latih
├── Proyek_Akhir_TOR.pdf           # Term of Reference resmi mata kuliah
├── requirements.txt               # Dependensi Python (CPU memadai)
├── data/                          # README.txt (berkas CSV & images/ bundel di-gitignore)
├── notebooks/
│   ├── m1/m1_baseline.ipynb       # M1: baseline CLIP + multilingual (output tersimpan)
│   ├── m2/m2_perbandingan.ipynb   # M2: perbandingan 5 varian & ablation (output tersimpan)
│   ├── m2/m2_audit_leakage.ipynb  # M2: audit leakage & ablation filter 10 seed (output tersimpan)
│   ├── m3/m3_uji_kasus_sulit.ipynb# M3: uji 10 kasus sulit, kontrol, & demo query (output tersimpan)
│   ├── m4/m4_evaluasi_siglip2.ipynb # M4: pilot evaluasi SigLIP 2 Base (random seed 42)
│   ├── m4/m4_evaluasi_full.ipynb  # M4: evaluasi lengkap random vs grouped + generator split
│   └── m4/m4_prediksi_test.ipynb  # M4: inferensi test set privat (ensemble 3 seed)
├── reports/
│   ├── m0/                        # Proposal M0 & Pernyataan Integritas (tidak ada notebook M0)
│   ├── m1/                        # laporan-m1.pdf, instruksi.docx, catatan perbaikan
│   ├── m2/                        # Slide/laporan M2 & instruksi.docx
│   ├── m3/                        # laporan-m3.pdf, Pernyataan Etika dan Limitasi.pdf, instruksi.docx
│   └── m4/                        # hasil_m4.md & instruksi.docx
└── results/
    ├── m1/                        # Tabel Recall@K/mAP@10, sensitivitas overlap, language gap, 10 contoh query
    ├── m2/                        # Tabel perbandingan, ablation, CI, biaya, & hasil audit leakage
    ├── m3/                        # hasil_kandidat.csv & metadata.json (seed 42, 123, 456) + draf M3
    └── m4/                        # Manifest split, hasil pilot & evaluasi lengkap, prediksi test & metadata
```

## Progres milestone (M0–M4)

| Milestone | Ketentuan ringkas dari TOR | Status terverifikasi di repositori |
| --- | --- | --- |
| **M0 — Proposal dan reproduksi baseline** | Proposal 1 halaman, angka InfoNCE/Recall@1 lembar kerja P09, pembagian peran, dan pernyataan integritas. | **Selesai (tanpa notebook M0):** [`M0_Proposal_T03.pdf`](reports/m0/M0_Proposal_T03.pdf) dan [`M0_Pernyataan Integritas_T03.pdf`](reports/m0/M0_Pernyataan%20Integritas_T03.pdf). Proposal mencatat reproduksi demonstrasi sintetis 6 pasangan (seed `42`, CPU): InfoNCE `10,6138 → 0,1618` dan Recall@1 `1/6 → 6/6` (**bukan** metrik SEA-VL), serta rencana pendekatan **(a)** ganti encoder multibahasa + **(c)** proyeksi kecil di atas representasi beku. |
| **M1 — Baseline pencarian lintas modal** | Pipeline gambar–teks, Recall@1/5/10 dan mAP@10 empat arah pada `val.csv`, serta 10 contoh query Indonesia termasuk kegagalan. | **Selesai:** [`laporan-m1.pdf`](reports/m1/laporan-m1.pdf), [`m1_baseline.ipynb`](notebooks/m1/m1_baseline.ipynb) (dengan output eksekusi tersimpan), dan artefak CSV/JSON di [`results/m1/`](results/m1/). Ringkasan angka dan 10 contoh query ada di bawah. |
| **M2 — Strategi penyejajaran/fusi** | Bandingkan ≥2 varian terhadap baseline M1, laporkan ablation, audit kebocoran, dan biaya komputasi. | **Selesai:** [`M2-Perbandingan Strategi Penyejajaran dan Fusi.pdf`](reports/m2/M2-Perbandingan%20Strategi%20Penyejajaran%20dan%20Fusi.pdf), [`m2_perbandingan.ipynb`](notebooks/m2/m2_perbandingan.ipynb) (output tersimpan), [`m2_audit_leakage.ipynb`](notebooks/m2/m2_audit_leakage.ipynb) (output tersimpan), serta seluruh tabel perbandingan & audit di [`results/m2/`](results/m2/). |
| **M3 — Kasus sulit, etika, dan atribusi** | Uji kasus sulit (≥5 gambar), analisis *dual-encoder*, pernyataan etika maks. 1 halaman, dan atribusi CC BY-SA 4.0. | **Selesai:** [`laporan-m3.pdf`](reports/m3/laporan-m3.pdf), [`Pernyataan Etika dan Limitasi.pdf`](reports/m3/Pernyataan%20Etika%20dan%20Limitasi.pdf) (1 halaman), [`m3_uji_kasus_sulit.ipynb`](notebooks/m3/m3_uji_kasus_sulit.ipynb) (output & plot tersimpan), serta hasil 3 seed (`42, 123, 456`) dan draf tersinkronisasi di [`results/m3/`](results/m3/). |
| **M4 — Protokol evaluasi dan test privat** | Protokol evaluasi, perbandingan random vs grouped split, audit leakage akhir, dan satu pengajuan prediksi test privat. | **Evaluasi validasi dan prediksi test selesai:** [`hasil_m4.md`](reports/m4/hasil_m4.md), tiga notebook di [`notebooks/m4/`](notebooks/m4/), evaluasi lengkap & manifest split di [`results/m4/`](results/m4/), serta pengajuan test [`hasil_test_kelompok_03.csv`](results/m4/hasil_test_kelompok_03.csv) dan [`metadata_test_m4.json`](results/m4/metadata_test_m4.json). *(Catatan: 3 notebook M4 belum menyimpan output sel di dalam berkas `.ipynb`, namun seluruh tabel keluaran nyata tersimpan dan terverifikasi di `results/m4/`.)* |

## Data dan pembagian kerja

Bundel mahasiswa SEA-VL Indonesia berisi `train.csv` (**2.072** baris), `val.csv` (**275** baris), dan **2.347** berkas gambar dalam `images/`. Kolom utama: `image_id`, `file`, `caption_id`, `caption_en`, `native_lang`, `loc`, `category`. Berkas CSV dan gambar bundel tidak dilacak di git (`.gitignore`); [`data/README.txt`](data/README.txt) mendokumentasikan strukturnya. Untuk eksekusi lokal, salin isi bundel sehingga `train.csv`, `val.csv`, dan `images/` berada langsung di folder `data/`.

Peran kelompok terkunci sejak proposal M0:

| # | Peran | Penanggung jawab | NIM |
| ---: | --- | --- | --- |
| 1 | Data dan Etika Data | Ahmad Ali Mukti | 123140155 |
| 2 | Baseline dan Pipeline | Bayu Brigas Novaldi | 123140072 |
| 3 | Eksperimen Penyejajaran/Fusi | Anisah Octa Rohila | 123140137 |
| 4 | Evaluasi dan Uji Kasus Sulit | Aryasatya Widyatna Akbar | 123140164 |
| 5 | Integrasi dan Koordinasi | Jesika Filosovi Br P-A | 123140044 |

## M1: baseline pencarian lintas modal

[`notebooks/m1/m1_baseline.ipynb`](notebooks/m1/m1_baseline.ipynb) memuat `val.csv` dan `train.csv` (`train.csv` hanya dipakai untuk mengecek irisan caption, **bukan** pelatihan). Mengikuti skrip acuan pada [`Proyek_Akhir_TOR.pdf`](Proyek_Akhir_TOR.pdf) Bagian 7.2, tiga kelompok embedding 512-dimensi ternormalisasi L2 dihitung dari encoder beku pada seed **`42`**:

- **Gambar:** `sentence-transformers/clip-ViT-B-32` (`batch_size=32`).
- **Caption Indonesia:** `sentence-transformers/clip-ViT-B-32-multilingual-v1` (`batch_size=64`).
- **Caption Inggris:** `sentence-transformers/clip-ViT-B-32` (`batch_size=64`).

### Hasil pada split validasi (`val.csv`, N = 275, seed 42)

Terverifikasi langsung dari [`results/m1/tabel_recall_val.csv`](results/m1/tabel_recall_val.csv), [`results/m1/language_gap.json`](results/m1/language_gap.json), dan output sel [`m1_baseline.ipynb`](notebooks/m1/m1_baseline.ipynb). Pembanding acak Recall@1 untuk 275 kandidat adalah `1/275 ≈ 0,0036`.

| Arah pencarian | Recall@1 | Recall@5 | Recall@10 | mAP@10 |
| --- | ---: | ---: | ---: | ---: |
| Gambar → teks Indonesia | 0,2145 | 0,3745 | 0,5055 | 0,2930 |
| Gambar → teks Inggris | 0,4473 | 0,7127 | 0,8327 | 0,5594 |
| Teks Indonesia → gambar | 0,1964 | 0,4182 | 0,5055 | 0,2830 |
| Teks Inggris → gambar | 0,3818 | 0,6727 | 0,7709 | 0,5073 |

- ***Language gap* Recall@1 (Inggris − Indonesia):** **0,2327** (23,27 poin persentase) pada gambar → teks dan **0,1855** (18,55 poin persentase) pada teks → gambar.
- **Sensitivitas irisan caption ([`tabel_recall_val_tanpa_overlap.csv`](results/m1/tabel_recall_val_tanpa_overlap.csv)):** setelah membuang 12 baris `val.csv` yang caption ternormalisasinya muncul di `train.csv` (tersisa `N = 263`), Recall@1 bergeser kecil ke `0,2129` (G→ID), `0,4487` (G→EN), `0,1977` (ID→G), dan `0,3916` (EN→G).

### Sepuluh contoh query Indonesia → gambar (`results/m1/contoh_query_id.csv`)

Sumber lengkap: [`results/m1/contoh_query_id.csv`](results/m1/contoh_query_id.csv) (dipilih dengan seed `42`, memaksa minimal 2 gagal; teks panjang ditampilkan ringkas).

| No. | Query (ringkas) | Gambar benar | Top-1 prediksi | Benar? | Peringkat benar |
| ---: | --- | --- | --- | :---: | ---: |
| 1 | Kota Tua Jakarta / Oud Batavia | `svl_143496710.jpg` | `svl_144425430.jpg` | Tidak | 18 |
| 2 | Bakso: bola daging, kuah, mi atau sayuran | `svl_144425048.jpg` | `svl_144424955.jpg` | Tidak | 13 |
| 3 | halaman di tengah Fort Marlborough | `svl_140084276.jpg` | `svl_140084276.jpg` | Ya | 1 |
| 4 | Bedug sebagai bukti akulturasi dan penanda waktu sholat | `svl_140084842.jpg` | `svl_140084783.jpg` | Tidak | 40 |
| 5 | Kemeja batik dengan pola, warna, dan simbol | `svl_143496870.jpg` | `svl_140084373.jpg` | Tidak | 20 |
| 6 | Martabak keju dengan susu kental manis | `svl_142113138.jpg` | `svl_147562476.jpg` | Tidak | 148 |
| 7 | Dewi Shinta pada tari Kecak di Pura Uluwatu | `svl_141004111.jpg` | `svl_141004074.jpg` | Tidak | 97 |
| 8 | Pemeran Buto Cakil berfoto dengan 2 penari Manipuren | `svl_140084705.jpg` | `svl_140084701.jpg` | Tidak | 19 |
| 9 | Aneka gorengan dengan sambal dan serundeng | `svl_147525876.jpg` | `svl_144425061.jpg` | Tidak | 49 |
| 10 | Rempeyek atau peyek kacang | `svl_147525769.jpg` | `svl_144923822.jpg` | Tidak | 80 |

## M2: perbandingan model dan audit kebocoran

### Hasil utama (`notebooks/m2/m2_perbandingan.ipynb` & `results/m2/tabel_perbandingan.csv`)

Evaluasi memakai 275 pasangan `val.csv`. Encoder pra-latih dibekukan; varian `+ proyeksi` melatih `ProyeksiResidual` (`L2(x + W(x) + b)`) khusus pada embedding teks Indonesia menggunakan `train.csv` tersaring caption (**2.052** baris; ~15% grup caption untuk dev *early stopping*, InfoNCE `T = 0,07`, Adam `lr = 1e-3`, `weight_decay = 1e-4`). Nilai `±` adalah **rerata ± simpangan baku populasi tiga seed (`42, 123, 456`)**. ID = teks Indonesia, G = gambar.

| Varian | R@1 ID→G | R@10 ID→G | mAP@10 ID→G | R@1 G→ID | Gap T→G (EN−ID) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline M1 (`B0`) | 0,1964 | 0,5055 | 0,2830 | 0,2145 | 0,1855 |
| SigLIP 2 Base (`E1`) | 0,4982 | 0,8545 | 0,6122 | 0,5527 | 0,0909 |
| NLLB-CLIP-SigLIP (`E2`) | 0,1964 | 0,4582 | 0,2642 | 0,2218 | 0,0836 |
| Baseline + proyeksi (`B0+P`) | 0,2848 ± 0,0181 | 0,7018 | 0,4126 | 0,3176 ± 0,0249 | 0,0970 |
| SigLIP 2 + proyeksi (`E1+P`) | **0,5685 ± 0,0045** | **0,9236** | **0,6861** | **0,5733 ± 0,0062** | **0,0206** |

- **Ablation ([`ablation.csv`](results/m2/ablation.csv), [`bootstrap_ci_lengkap.csv`](results/m2/bootstrap_ci_lengkap.csv)):** Pada ID→G, mengganti encoder ke SigLIP 2 Base menaikkan R@1 sebesar **+0,3018** (CI 95% `[+0,2364, +0,3673]`); proyeksi residual di atas SigLIP 2 memberi tambahan rerata **+0,0703** (seed 42: `+0,0691`, CI `[+0,0036, +0,1382]`) dan menutup ±77% sisa *language gap* `E1` (`0,0909 → 0,0206`). Pada arah G→ID, efek murni proyeksi pada seed 42 (`+0,0182`, CI `[-0,0400, +0,0727]`) mencakup nol. `NLLB-CLIP-SigLIP` tidak meningkatkan R@1 ID→G (`0,1964`); gap kecilnya semu karena R@1 EN→G ikut turun (`0,3818 → 0,2800`).
- **Biaya komputasi ([`biaya_komputasi.csv`](results/m2/biaya_komputasi.csv), [`waktu_log.json`](results/m2/waktu_log.json)):** Encode validasi di CPU: **235,3 dtk** (Baseline), **415,8 dtk** (SigLIP 2), **933,1 dtk** (NLLB-CLIP). Pelatihan proyeksi di CPU hanya **2,8 dtk/seed** (`262.656` parameter, Baseline) dan **3,2 dtk/seed** (`590.592` parameter, SigLIP 2) di luar waktu encode `train.csv` (`527,2 dtk` Baseline; `2.375,9 dtk` SigLIP 2).

### Audit kebocoran (`notebooks/m2/m2_audit_leakage.ipynb` & `results/m2/`)

[`m2_audit_leakage.ipynb`](notebooks/m2/m2_audit_leakage.ipynb) dan artefak audit di [`results/m2/`](results/m2/) ([`audit_leakage_ringkasan.md`](results/m2/audit_leakage_ringkasan.md), [`leakage_filter.csv`](results/m2/leakage_filter.csv), [`audit_sensitivitas_encoder.csv`](results/m2/audit_sensitivitas_encoder.csv), [`audit_ablation_filter.csv`](results/m2/audit_ablation_filter.csv), [`audit_efek_filter.csv`](results/m2/audit_efek_filter.csv), [`audit_uji_seed.csv`](results/m2/audit_uji_seed.csv)) memeriksa caption persis/mirip serta gambar *near-duplicate* lintas train–val:

- Dari **2.072 train** dan **275 val**, audit menandai **21 train pasti bocor** (20 dari irisan caption seperti filter utama + 1 gambar *near-duplicate* `svl_141004060` ↔ `svl_143496781` dengan hamming hash `0` dan cosine CLIP `0,954` meski MD5 berbeda); pada `val` terdapat **13 pasti bocor**, **24 perlu ditinjau**, dan **238 bersih** (`val bersih` = 262 baris).
- R@1 val penuh ketiga encoder beku identik dengan `m2_perbandingan.ipynb`; pada val bersih, seluruh perubahan berada di dalam CI 95% val penuh.
- Pada ablation 10 seed di CPU, melatih proyeksi **tanpa filter** menggelembungkan R@1 G→ID sebesar 1,9–3,0 poin pada val penuh (hilang pada val bersih), membuktikan filter train wajib dipakai. Dengan filter caption (2.052 train), R@1 ID→G 10 seed adalah **0,2749 ± 0,0149** (`B0+P`) dan **0,5629 ± 0,0063** (`E1+P`); dengan filter audit (2.051 train) menjadi **0,5556 ± 0,0087** (`E1+P`).
- **Batas interpretasi:** evaluasi "val bersih" membuang 13 baris dari kueri sekaligus galeri; uji antar-kondisi di [`audit_uji_seed.csv`](results/m2/audit_uji_seed.csv) memakai uji *t* Welch pada seed yang sama; dan kontaminasi korpus pra-latih WebLI/CLIP tidak dapat diaudit dari dalam proyek.

## M3: uji kasus sulit, analisis dual-encoder, dan etika

Pengujian M3 dijalankan memakai [`notebooks/m3/m3_uji_kasus_sulit.ipynb`](notebooks/m3/m3_uji_kasus_sulit.ipynb) dan dilaporkan pada [`reports/m3/laporan-m3.pdf`](reports/m3/laporan-m3.pdf) serta [`reports/m3/Pernyataan Etika dan Limitasi.pdf`](reports/m3/Pernyataan%20Etika%20dan%20Limitasi.pdf) (maksimal 1 halaman). Sepuluh gambar `val.csv` — seluruhnya berstatus **`bersih`** pada [`results/m2/leakage_filter.csv`](results/m2/leakage_filter.csv) — diuji dengan sistem terbaik M2 (`SigLIP 2 Base + ProyeksiResidual`) pada tiga seed (`42, 123, 456`) ditambah pembanding *zero-shot* tanpa proyeksi. Probabilitas dinormalisasi dengan *softmax* bertemperatur `T = 0,07` **hanya pada pasangan dua teks** per gambar (`S/P` = persentase sesuai/pengecoh; bukan keyakinan terkalibrasi galeri; seri dihitung gagal).

| Seed proyeksi | Artefak CSV & metadata | Kasus utama A | Kasus tambahan B | Kontrol A & B |
| ---: | --- | ---: | ---: | ---: |
| 42 | [`m3_seed42_20261125T122156Z_464e7b8e/`](results/m3/m3_seed42_20261125T122156Z_464e7b8e/) | 5/5 | 5/5 | 10/10 |
| 123 | [`m3_seed123_20261125T123801Z_72c5b540/`](results/m3/m3_seed123_20261125T123801Z_72c5b540/) | 5/5 | 5/5 | 10/10 |
| 456 | [`m3_seed456_20261125T123801Z_e9899fa4/`](results/m3/m3_seed456_20261125T123801Z_e9899fa4/) | 5/5 | 5/5 | 10/10 |

### Pasangan sulit (Kelompok A utama TOR & Kelompok B tambahan)

| Kasus · fokus | `image_id` | Teks sesuai (S) | Teks pengecoh (P) | Seed 42 S/P (%) | Seed 123 S/P (%) | Seed 456 S/P (%) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| A1 · negasi | `svl_142112996` | Tiang bendera tanpa bendera. | Tiang bendera dengan bendera. | 60,06/39,94 | 57,96/42,04 | 59,81/40,19 |
| A2 · pose | `svl_140084661` | Tiga penari berbaju kuning duduk. | Tiga penari berbaju kuning berdiri. | 59,93/40,07 | 61,24/38,76 | 61,35/38,65 |
| A3 · warna | `svl_140084668` | Penari berbaju putih berdiri. | Penari berbaju kuning berdiri. | 62,20/37,80 | 62,70/37,30 | 65,30/34,70 |
| A4 · spasial | `svl_141004074` | Pedang di kiri foto, perisai di kanan foto. | Pedang di kanan foto, perisai di kiri foto. | 53,08/46,92 | 52,76/47,24 | 54,11/45,89 |
| A5 · benda budaya | `svl_140084373` | Kemeja batik di atas meja. | Taplak batik menutupi meja. | 76,94/23,06 | 74,12/25,88 | 75,24/24,76 |
| B1 · alat makan | `svl_140084155` | Bakmi di piring dengan sumpit hitam. | Bakmi di piring dengan sendok hijau. | 58,90/41,10 | 62,03/37,97 | 60,21/39,79 |
| B2 · alat makan | `svl_140084156` | Bakmi di piring dengan sendok hijau. | Bakmi di piring dengan sumpit hitam. | 57,94/42,06 | 58,01/41,99 | 59,88/40,12 |
| B3 · benda tarian | `svl_140084408` | Tiga penari mengangkat selendang jingga. | Tiga penari mengangkat payung jingga. | 58,93/41,07 | 60,50/39,50 | 56,65/43,35 |
| B4 · arsitektur | `svl_143496795` | Stupa Borobudur berbentuk lonceng. | Menara Prambanan berujung runcing. | 87,04/12,96 | 83,69/16,31 | 82,62/17,38 |
| B5 · arsitektur | `svl_144425377` | Menara Prambanan berujung runcing. | Stupa Borobudur berbentuk lonceng. | 62,76/37,24 | 65,46/34,54 | 79,01/20,99 |

### Temuan utama M3 (objek tunggal vs relasi & uji galeri terbuka)

- **Kontrol objek tunggal vs kasus sulit (seed 42):** Rerata margin kosinus $\Delta\cos$ kontrol mencapai **0,2360** (rerata $P(S) = 94{,}17\%$, min $80{,}65\%$), sekitar **5,5× lebih lebar** dibanding kasus sulit ($\Delta\cos = 0{,}0427$, rerata $P(S) = 63{,}78\%$). Pada `SigLIP 2 Base` *zero-shot*, $\Delta\cos$ kontrol `0,0968` vs kasus sulit `0,0286`: proyeksi residual kuat menyelaraskan kata benda utama, tetapi hanya menggeser tipis relasi/negasi.
- **Kerapuhan spasial & negasi:** Kasus relasi spasial **A4** (kata 100% identik, posisi kiri–kanan ditukar) nyaris setara tebakan acak: **53,08% / 52,76% / 54,11%** ($\Delta\cos = 0{,}0086$ pada seed 42; *zero-shot* `51,27%`), dibanding kontrol A4 pada foto yang sama (`93,32%`, $\Delta\cos = 0{,}1846$). Uji eksplorasi negasi kuliner (`svl_140083990`, *"Nasi padang dengan perkedel."* vs *"tanpa perkedel."*) menyempit ke **52,11% vs 47,89%** ($\Delta\cos = 0{,}0059$).
- **Kegagalan Top-1 pada galeri terbuka (275 gambar):** Saat kueri A5 (*"Kemeja batik di atas meja."*, seed 42) diujikan ke seluruh `val.csv`, gambar target `svl_140084373` turun ke **peringkat ke-3** ($\cos = 0{,}3347$, prob. galeri `12,89%`), dikalahkan dua foto kemeja batik lain tanpa meja (`svl_143496870`, $\cos = 0{,}3751$; `svl_143496874`, $\cos = 0{,}3453$).
- **Rujukan detail:** Lihat [`reports/m3/laporan-m3.pdf`](reports/m3/laporan-m3.pdf), [`reports/m3/Pernyataan Etika dan Limitasi.pdf`](reports/m3/Pernyataan%20Etika%20dan%20Limitasi.pdf), dan [`results/m3/draf_hasil_analisis_etika_m3.md`](results/m3/draf_hasil_analisis_etika_m3.md).

## M4: protokol evaluasi, random vs grouped split, dan prediksi test privat

### Evaluasi validasi internal (`val.csv`, random vs grouped)

Pada tiap split, **55 kueri per arah** dinilai terhadap **275 kandidat galeri yang sama** (`val.csv`). *Random split* memilih 55 `image_id` acak; *grouped split* memilih kombinasi kategori utuh berjumlah tepat 55 pasangan. Kedua skema memakai seed `42`, `123`, dan `456` (manifest: [`results/m4/split_val_m4.csv`](results/m4/split_val_m4.csv), ringkasan kategori: [`results/m4/ringkasan_split_val_m4.csv`](results/m4/ringkasan_split_val_m4.csv)).

Tiga varian diuji tanpa pelatihan ulang: **SigLIP 2 Base**, **NLLB-CLIP-SigLIP**, dan **SigLIP 2 Base + ProyeksiResidual** (memakai checkpoint M2 yang sama terverifikasi SHA-256 dengan M3 pada tiap seed). Total: **72 baris metrik** dan **3.960 baris ranking** pada [`results/m4/evaluasi_lengkap_m4_20261203T075603Z_a4731d82/`](results/m4/evaluasi_lengkap_m4_20261203T075603Z_a4731d82/).

Ringkasan **Recall@1 teks Indonesia → gambar** (rerata 3 seed; selisih dihitung sebelum pembulatan):

| Varian | Random | Grouped | Grouped − random |
| --- | ---: | ---: | ---: |
| SigLIP 2 Base | 55,76% | 57,58% | +1,82 poin persentase |
| NLLB-CLIP-SigLIP | 20,61% | 23,64% | +3,03 poin persentase |
| SigLIP 2 + Proyeksi Residual | 58,18% | 55,76% | −2,42 poin persentase |

- Selisih antar-skema mencerminkan perubahan komposisi kueri (`kuliner` 106 sampel tidak pernah masuk sebagai kueri *grouped* dengan batas 55, tetapi tetap di galeri), bukan bukti kebocoran atau generalisasi ke kategori baru. Kategori tanpa kueri diberi `NA`, bukan nol.
- Tabel lengkap keempat arah, hasil pilot random seed `42` ([`pilot_siglip2_random_s42_20261203T070355Z_f5e2877b/`](results/m4/pilot_siglip2_random_s42_20261203T070355Z_f5e2877b/)), audit latih–validasi, serta cek sensitivitas tanpa 13 kueri berisiko tinggi (tanpa mengubah galeri) terdokumentasi lengkap di [`reports/m4/hasil_m4.md`](reports/m4/hasil_m4.md).

### Prediksi test set privat (`results/m4/hasil_test_kelompok_03.csv`)

- **Model final:** `SigLIP 2 Base` (`ViT-B-16-SigLIP2-256`, `webli`, beku) + `ProyeksiResidual` teks Indonesia (ensemble rata-rata skor kosinus 3 seed `42, 123, 456`), tanpa pelatihan ulang atau penyetelan menggunakan data test.
- **Berkas pengajuan:** [`results/m4/hasil_test_kelompok_03.csv`](results/m4/hasil_test_kelompok_03.csv) (**1.810 baris** = 181 kueri `teks_ID->gambar` × Top-10 dari 416 gambar galeri test), disertai [`results/m4/ringkasan_top1_test_m4.csv`](results/m4/ringkasan_top1_test_m4.csv) dan [`results/m4/metadata_test_m4.json`](results/m4/metadata_test_m4.json) (SHA-256 input & output terverifikasi).
- **Catatan checkpoint:** Run pengajuan dijalankan di CPU lokal dengan mereproduksi bobot `ProyeksiResidual` secara deterministik dari `train.csv` bersih sesuai protokol M2 (`checkpoint_source: "reproduced_from_train_m2_protocol"`), sehingga SHA-256 `.pt` lokal berbeda dari arsip `.pt` biner Google Drive (`matches_official_m2_sha256: false`). [`notebooks/m4/m4_prediksi_test.ipynb`](notebooks/m4/m4_prediksi_test.ipynb) mendukung kedua jalur (arsip `.pt` resmi Drive maupun reproduksi deterministik di CPU).

## Cara menjalankan ulang (Lokal CPU & Google Colab)

Seluruh notebook di [`notebooks/`](notebooks/) dirancang agar berjalan di **Google Colab** (memuat bundel/checkpoint dari Google Drive) maupun **lokal berbasis CPU** (mendeteksi akar repo secara otomatis dari folder root maupun subdirektori `notebooks/m*/`):

1. **Siapkan lingkungan lokal (Python 3.10+):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Siapkan data lokal:** letakkan `train.csv`, `val.csv`, dan folder `images/` dari bundel mahasiswa LMS di `data/` (dan untuk M4 test, letakkan `galeri-test.csv`, `kueri-test.csv`, serta `images/` di `bundle-test/`).
3. **Jalankan notebook sesuai milestone:**
   - **M1:** [`notebooks/m1/m1_baseline.ipynb`](notebooks/m1/m1_baseline.ipynb) (seed `42`) → menghasilkan metrik dan 10 contoh query di `results/m1/`.
   - **M2:** [`notebooks/m2/m2_perbandingan.ipynb`](notebooks/m2/m2_perbandingan.ipynb) (seed `42, 123, 456`) dan [`notebooks/m2/m2_audit_leakage.ipynb`](notebooks/m2/m2_audit_leakage.ipynb) (10 seed di CPU) → membaca/menulis ke `results/m2/`.
   - **M3:** [`notebooks/m3/m3_uji_kasus_sulit.ipynb`](notebooks/m3/m3_uji_kasus_sulit.ipynb) (seed `42, 123, 456`) → memuat checkpoint M2 bila ada atau melatih ulang `ProyeksiResidual` deterministik di CPU; menyimpan ke `results/m3/`.
   - **M4:** [`notebooks/m4/m4_evaluasi_siglip2.ipynb`](notebooks/m4/m4_evaluasi_siglip2.ipynb) (pilot seed `42`), [`notebooks/m4/m4_evaluasi_full.ipynb`](notebooks/m4/m4_evaluasi_full.ipynb) (evaluasi lengkap 6 split + generator `split_val_m4.csv`), dan [`notebooks/m4/m4_prediksi_test.ipynb`](notebooks/m4/m4_prediksi_test.ipynb) (prediksi test privat 181 kueri × Top-10) → menyimpan ke `results/m4/`.
