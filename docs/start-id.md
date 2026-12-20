# Mulai menggunakan TabRivet

Kita akan mengenali jenis bunga dan merekomendasikan buku. Siapkan Git,
Rust 1.90 atau yang lebih baru, dan Cargo. Pelatihan di CPU menggunakan
Rust. Data contoh sudah tersedia di repositori.

## 1. Periksa data

```sh
{{#include ../design/start.txt:check}}
```

Pastikan ada 90 baris untuk pelatihan dan 30 baris untuk validasi. Model
menggunakan empat ukuran bunga untuk membedakan tiga spesies iris.
Simpan 30 baris data uji untuk evaluasi akhir.

Untuk data yang lebih besar, [gunakan penyimpanan eksternal](config.md#use-an-external-drive).
Isi `TABRIVET_DATA_ROOT` dengan jalur absolut ke folder yang sudah ada.
Periksa dengan `cargo xtask data-root`. Di berkas YAML, tulis `"@data/bike/train.csv"`.

## 2. Jeda dan lanjutkan pelatihan

```sh
{{#include ../design/start.txt:train}}
```

Perintah pertama berhenti setelah tujuh pembaruan bobot. Perintah `resume`
memulihkan bobot dan urutan baris, lalu melanjutkan pelatihan. Jangan
mengubah berkas CSV selama jeda. Gunakan folder baru untuk setiap percobaan.

## 3. Evaluasi model dan simpan prediksi

```sh
{{#include ../design/start.txt:score}}
```

`best.safetensors` menyimpan model dengan `log_loss` terendah pada data
validasi. Nilai ini memberi penalti lebih besar jika model sangat yakin
tetapi salah. `accuracy` menunjukkan proporsi prediksi yang benar.
Semakin tinggi nilainya, semakin baik. Di
`runs/flowers/predictions.csv`, setiap baris berisi kelas hasil prediksi
dan tiga probabilitas. Urutannya sama dengan data masukan.

Di `confusion_matrix`, baris menunjukkan spesies sebenarnya dan kolom
menunjukkan prediksi. Angka di luar diagonal utama menghitung kesalahan.
`top2.csv` memuat dua spesies yang paling mungkin untuk setiap bunga.
Lihat `k = 2` pada `top_k_accuracy` untuk mengetahui seberapa sering
jawaban yang benar termasuk dalam dua pilihan itu.
[Coba juga dengan 26 huruf](classification.md#shortlist-three-letters).

[Coba tiga tebakan untuk satu angka tulisan tangan](ensemble-review.md#shortlist-three-digits).
Untuk gambar 414 pada data validasi, tambah jumlah pilihan dalam daftar dari dua menjadi tiga.
Angka mana yang muncul? Apakah peluang kedua pilihan pertama berubah?

[Sarankan tiga rubrik berita](class-session.md#follow-one-reader).
Untuk pengunjung 13 pada data validasi, bandingkan **Seed 42**, **Seed 7**, dan **Seed 123** dengan **Mean**.
Rubrik mana yang baru muncul setelah Anda menghitung rata-rata tiga peluang untuk tiap rubrik?
Apakah pembaca memilih rubrik itu?

[Ukur waktu yang diperlukan untuk menyarankan tiga rubrik yang sama](class-speed.md#time-the-same-list).
Pada **MSNBC · Mean**, pilih **Dense · 512**, lalu bagi nilai **Rows/s** dengan nilai **Calls/s**.
Mengapa hasilnya kurang dari 512?

[Gunakan satu daftar untuk beberapa pembaca](row-groups.md#compare-the-batches).
Dengan **MSNBC** dan **CSR**, bandingkan nilai **Retained bytes** untuk **Whole file** dan **32**.
Mengapa **Grouped** bisa memakai lebih banyak memori saat ukuran batch kecil?

### Tiga prediksi dari satu kali pelatihan

```sh
{{#include ../design/start.txt:shared}}
```

Di `runs/petals`, bandingkan `probability_2` untuk bunga pertama pada data
validasi. `first.csv` menunjukkan peluang bunga itu tergolong virginica
menurut anggota 0. `mean.csv` berisi [rata-rata ketiga anggota](ensemble.md#train-three-members-together).

Buka `widths.svg`. [Temukan dua kesalahan](groups.md#two-missed-flowers)
pada bunga dengan lebar mahkota 1,5 dan 1,6 cm. Berapa banyak bunga di setiap kelompok?

Jalankan `cargo notebooks petals`. Di [pelajaran 38](shared-ensemble.md#try-two-flowers),
ubah `row` dari `1` menjadi `13`. Ketiga anggota salah menebak jenis bunga.
Apakah rata-rata probabilitas mereka memberi jawaban yang benar?
[Bandingkan ukuran model](shared-ensemble.md#compare-file-size-and-ram) untuk Digits:
398.880 → 142.680 bita. Apakah log loss ↓ pada data uji naik atau turun?

Pada data mobil, [bandingkan satu jaringan dengan tiga jaringan yang berbagi bobot](tuning.md#compare-one-network-with-three-shared-members).
Pilih **42 + 7**, lalu **All three**. Untuk tiap pilihan, model mana yang
memiliki rata-rata log loss ↓ lebih rendah pada data validasi?
Seberapa besar pengaruh seed **123** pada hasilnya?

### Sesuaikan probabilitas klasifikasi

Gunakan `calibration.csv` untuk [mengalibrasi probabilitas](classification.md#adjust-the-probabilities)
model pengenal huruf. Tingkat keyakinan berubah, tetapi urutan kelas tetap.
Bandingkan **log loss ↓** sebelum dan sesudah kalibrasi pada `test.csv`
yang disisihkan khusus untuk pengujian. Makin kecil nilainya, makin baik.

```sh
{{#include ../design/start.txt:probabilities}}
```

Buka `runs/probabilities/before.svg` dan `after.svg`, lalu bandingkan keyakinan rata-rata (lingkaran) dengan akurasi (wajik) pada setiap kelompok. [Pelajari grafik reliabilitas](classification.md#plot-reliability).

[Bandingkan dua angka tulisan tangan](shared-temperature.md#try-the-same-guess-twice).
Gunakan seed **42** lalu pilih **Fitted**. Model membaca angka **9** pada
baris 6 dan 10. Baris mana yang sebenarnya berisi angka **5**? Mengapa
log loss pada baris itu naik saat model makin yakin?
Jalankan `cargo notebooks prism` dan buka `digit.svg`. Pada [baris 679](shared-temperature.md#can-the-first-two-guesses-both-gain-probability),
peluang angka 4 dan 5 sama-sama naik. Peluang angka mana yang paling banyak turun?

[Bandingkan dua ukuran batch](shared-scratch.md#try-two-batch-sizes).
Di **Spambase**, pilih **Heap requests** lalu ubah **Dense · 1** menjadi
**Dense · 32**. Mengapa **Reuse** hanya memerlukan 439 permintaan
alokasi memori untuk 425 pesan?

[Ukur waktu pemrosesan pesan yang sama](shared-speed.md#compare-one-call-with-a-batch).
Tetap gunakan **Scaled · full** dan **Dense · 32**.
Bandingkan **Rows/s** dan **Calls/s**.
Mengapa jumlah baris per panggilan rata-rata kurang dari 32?
Berapa banyak pesan dalam panggilan terakhir?

[Coba lebar tetap](residual-speed.md#compare-the-two-builds).
Untuk **Spambase**, pilih **Scaled · top 1** dan **Rows · 32**.
Bandingkan **Warm call** dan **p99**.
Apakah **Fixed** unggul dalam kedua metrik waktu di keenam putaran?

[Telusuri kunci pembeli dan produk](shared-categories.md#compare-the-input-buffers).
Biarkan **Mean** dan **Direct · 1** terpilih. Kurangi jumlah kelompok hash dari **256** menjadi **128**.
Mengapa **Dense scratch** sekarang hanya perlu satu kali alokasi memori per panggilan?

## 4. Rekomendasikan buku dengan YAML

```yaml
{{#include ../examples/shelf/recommend.yaml}}
```

`target` menunjukkan tingkat relevansi, `group` mengidentifikasi kunjungan,
dan `categorical` berisi nama kolom kategori. Urutkan baris berdasarkan ID
kunjungan. Jangan pisahkan satu kunjungan ke dalam beberapa set data.

```sh
{{#include ../design/start.txt:books}}
```

`runs/books/books.csv` berisi dua judul untuk setiap pembaca. `vectors.csv`
menyimpan 16 angka yang mewakili setiap kandidat. Untuk memprediksi
nilai numerik, coba `examples/mpg/regression.yaml`.

```sh
{{#include ../design/start.txt:bookmarks}}
```

Di [pelajaran 34](rank-map.md#move-the-second-bookmark), kedua daftar diawali
dengan buku yang disukai pembaca. Saat buku lain yang disukainya naik
dari posisi kelima ke posisi kedua, **MAP@5 ↑** naik dari **0,70 menjadi
1,00** dan MRR@5 tetap 1. Pada langkah 2, coba `second = 3`. Apa yang
terjadi pada MAP@3?

Dalam `cargo notebooks regression`, **RMSE ↓** mengukur galat dalam mil
per galon. Galat besar mendapat bobot lebih tinggi. Semakin rendah
RMSE, semakin baik. [Lihat hasil dan grafik](evaluation.md).

Bandingkan TabRivet, XGBoost, dan scikit-learn di [Bench Atlas](bench-atlas.md).
Pilih **Bike Sharing**, lalu **Warm p95**. Berapa lama waktu yang dibutuhkan
untuk satu permintaan berisi 64 baris? Periksa juga galat prediksi dan penggunaan memori puncak.

Di [IEEE-CIS](bench-atlas.md#how-many-frauds-can-reviewers-catch), bandingkan
**Frauds found** dan **ROC-AUC**. Apakah riwayat transaksi membantu jika
Anda hanya bisa memeriksa 1% transaksi?

Di [Olist](bench-atlas.md#which-orders-will-arrive-late), model mana yang
memiliki nilai **Average precision** tertinggi? Apakah model itu juga
menemukan paling banyak keterlambatan jika Anda hanya memeriksa 96 pesanan?
Berapa banyak lagi pengiriman terlambat yang tercatat setelah menunggu
[empat minggu](bench-atlas.md#what-if-we-wait-four-weeks)?
[Label mana](bench-atlas.md#which-labels-changed-the-winner) yang mengubah pemenang pada Route?
Saat [angka dikodekan dengan fungsi ramp](bench-atlas.md#do-ramps-help-on-olist), model mana yang menemukan 16 pesanan yang terlambat tiba?

Di [Concrete](bench-atlas.md#what-if-you-train-again), pilih **Seed 123**.
Versi XGBoost mana yang RMSE-nya lebih rendah? Bandingkan dengan **Ramps 32**.
Untuk [campuran baru](bench-atlas.md#do-ramps-still-help-with-extra-features),
apakah model dengan galat validasi terendah juga unggul pada data uji?

```sh
{{#include ../design/start.txt:analyze}}
```

Buka [peta korelasi](analysis.md) di `runs/cars.svg`. Mobil yang lebih
berat cenderung menempuh jarak lebih pendek per galon bahan bakar
(**r = −0,89**). Dua mobil tidak memiliki data daya mesin, jadi sel
yang melibatkan daya mesin hanya mencakup 278 mobil.

Buka `runs/calendar.svg` untuk melihat [data penyewaan sepeda](analysis.md#plot-category-shift).
Sebanyak 92 dari 547 hari pelatihan dan seluruh 92 hari validasi jatuh
pada bulan Juli hingga September. Angka **83,18%** mengukur perubahan
distribusi hari per bulan, bukan galat prediksi.

Jika bobot dan daya mesin dari mobil yang sama diacak bersama, RMSE naik
rata-rata 5,30 mpg pada 58 mobil validasi dalam 10 kali pengacakan.
RMSE yang lebih rendah lebih baik. Ini mengukur ketergantungan model pada
fitur tersebut, bukan hubungan sebab-akibat.
[Acak input terkait secara bersamaan](embeddings.md#shuffle-related-inputs-together).

```sh
{{#include ../design/start.txt:shuffle}}
```

Pada [validasi Microsoft Web](msweb.md#when-a-shuffle-helps), mengacak teks menaikkan NDCG@10 ↑ rata-rata sebesar 0,00045, sehingga kenaikan loss pemeringkatan yang dilaporkan bernilai negatif.

Sebagai langkah berikutnya, jalankan `cargo playbook --peer-votes` agar setiap pengunjung referensi membagi satu suara di antara area lain yang mereka lihat. Menggantikan confidence rata-rata dengan metode ini menaikkan NDCG@10 ↑ dari 0,54914 menjadi 0,56576 pada [validasi Microsoft Web](msweb.md#when-a-shuffle-helps) (seed 42). [Resep suara sejawat](peer-votes.md).

Coba aturan ini saja dengan `cargo xtask peer-links --archive`. Dengan [sepuluh tautan per area](peer-votes.md#how-many-links-do-you-need), graf hanya memerlukan 15% ruang penyimpanan semula dan menemukan 2.622 kunjungan tersembunyi, dibandingkan dengan 2.625 sebelumnya.

Jalankan `cargo xtask sparse-inputs --archive` dan [bandingkan dua format input di CPU](sparse-inputs.md#follow-one-visitor)
untuk pengunjung yang sama dalam data validasi MSNBC: matriks padat dan
matriks jarang yang dikompresi per baris (CSR). Dengan ukuran batch
8.192 dan satu thread,
median penggunaan RAM puncak ↓ untuk keseluruhan proses turun dari
10,33 menjadi 7,24 MiB. Prediksi tetap sama.

Jalankan `cargo xtask embedding-reuse --archive` dan [gunakan kembali embedding asli yang belum dinormalisasi](embedding-reuse.md#keep-the-original-vector)
agar data cukup melewati lapisan tersembunyi sekali. Untuk 37.053
pengunjung yang sama dengan pengaturan CSR di atas, median waktu total ↓
untuk menghasilkan embedding dan prediksi turun dari 21,91 menjadi
14,40 ms. Prediksi tetap sama.

Jalankan `cargo notebooks shuffle`. Berkas dimulai pada bulan Januari. Bisakah
satu hari di bulan Juli masuk dalam 32 hari pertama yang terpilih?
[Acak 1, 4, atau 18 batch](packing.md#which-days-can-meet). Hanya blok berisi 18 batch
yang mencapai Juli. Rata-rata devians Poisson pada data validasi ↓ juga paling rendah untuk blok ini.

Dalam [eksperimen MSNBC](suffix.md#follow-five-clicks), pilih pengunjung 91 dan kedalaman 5.
Urutan klik berakhir di `misc`. Dalam satu-satunya contoh pelatihan dengan
urutan lengkap yang sama, klik berikutnya juga di `misc`.
Naikkan kekuatan dari 1 ke 100. Prediksi teratas berubah dari `misc`
(83,92%) menjadi `local` (58,74%), sesuai dengan klik berikutnya pada data
validasi. [Frekuensi urutan yang lebih pendek](clicks.md#fit-and-reuse-history-counts)
bisa lebih berpengaruh daripada satu contoh. Di sini hasilnya lebih baik,
tetapi tidak selalu demikian.

Jalankan `cargo notebooks similar` dan [telusuri satu huruf di pelajaran 19](letter-neighbors.md#follow-a-letter).
Baris 9 pada data validasi memuat huruf D. Baris terdekat pada data latih
memuat H jika memakai masukan yang sudah distandardisasi dan D jika memakai
embedding yang dipelajari model. Coba baris 12: kali ini, masukanlah yang
menghasilkan huruf yang tepat.

Jalankan `cargo notebooks digits` dan [telusuri satu digit di pelajaran 20](digit-votes.md#follow-a-digit). Minta tiga contoh latih memberikan suara. Pada baris validasi 205, menggabungkan suara mengubah 8 yang salah menjadi 1 yang benar; pada baris 337, 2 yang benar menjadi 1 yang salah. Bandingkan kedua baris, lalu bandingkan 48 dan 769 pencarian: apakah log loss ↓ (lebih rendah lebih baik) berubah meskipun keduanya menghasilkan 760 jawaban benar?

Jalankan `cargo xtask compact-index --archive` dan [lihat dua huruf bertukar posisi](compact-index.md#when-two-letters-swap). Pada baris 1169 data validasi Letters, pembulatan dengan `--index-precision int8` mengubah suara ketiga sehingga prediksi berubah dari E (benar) menjadi S (salah).

Jalankan `cargo notebooks links` dan [ubah jumlah tautan per produk di pelajaran 15](graph-sweep.md).
Dengan 128 produk dan satu suara per pembeli, recall@50 ↑ tertinggi pada data validasi
dicapai dengan 50 tautan (70,84%). Sebelum pemeringkatan ulang, NDCG@10 ↑ tertinggi
dicapai dengan 5 tautan (0,3180). Untuk keduanya, makin tinggi makin baik.

Jalankan `cargo notebooks trolley`. Jika Anda mencari di antara 128 produk yang disertakan lalu menyaring lima hasil teratas, tidak ada saran yang tersisa untuk pembeli 0. Jika pencarian dibatasi pada 102 produk yang memenuhi syarat, pembeli 0 mendapat lima saran. Produk mana yang naik dari peringkat kelima ke keempat saat menggunakan Int8? [Coba pelajaran 39](dense-filter.md#try-the-search-in-rust).
Pada langkah 7, Anda hanya menyimpan nilai selain nol dan nomor kolomnya. Skornya tetap sama. [Apakah cara ini selalu menghemat memori?](csr-cosine.md#when-does-csr-save-space)

Jalankan `cargo xtask repeats --archive` dan [bandingkan prediksi pembelian pertama](repeats.md).
Dengan 2.877 produk dan bonus pembelian ulang 1, sepuluh saran teratas
berhasil memprediksi 28 pembelian pertama. Jika setiap posisi ketiga diisi
produk yang belum pernah dibeli pelanggan, jumlahnya naik menjadi 297.
Untuk 128 produk, jalankan `cargo notebooks repeats` dan [coba aturan
yang sama dengan RankNet](repeats.md#let-ranknet-fill-the-shelf). Jumlah
pembelian pertama yang berhasil diprediksi dalam sepuluh saran naik dari 366 menjadi 463.

Jalankan `cargo run --example history` untuk [melihat riwayat belanja pelanggan 0](retail.md#follow-one-shopper-across-windows).
Dalam 30 hari sebelum 1 Agustus, pelanggan ini membeli 10 dari 21 produk dalam riwayatnya.
Berapa produk yang terhitung jika kamu menambahkan `-- --within-days 8`?

[Minta tiga baris riwayat belanja](retail.md#look-up-one-shopper) per 1 Oktober.
Mengapa `1,3976,,` muncul di antara dua salinan daftar belanja pelanggan 0?

```sh
{{#include ../design/start.txt:counts}}
```

Tambahkan `--products 128` untuk [membaca riwayat pembelian saja](retail.md#work-from-events-alone).
Apakah CSV yang dihasilkan tetap sama tanpa nama produk?
Sekarang tambahkan `--max-events 79149`. [Baris data ke berapa yang melebihi batas?](purchase-csv.md#try-eight-receipts)

Coba `--all-shoppers` pada [contoh delapan struk](purchase-csv.md#export-every-earlier-buyer).
Mengapa nomor baris pelanggan 8 berubah dari hari ke-2 ke hari ke-5?

[Buat satu daftar untuk setiap permintaan](live-profiles.md#move-the-date).
Ganti `--before 304` dengan `--before 365`. Mengapa produk 116 kini
menempati urutan pertama untuk pelanggan 3976? Coba hari ke-372.
Apa bedanya `no_candidates` dan `no_profile`?

```sh
{{#include ../design/start.txt:live}}
```

[Telusuri kata-kata dalam profil pelanggan 9](inverted-cosine.md#follow-one-word).
Dari semua produk yang bisa direkomendasikan, hanya 36 yang namanya
mengandung kata dari profil tersebut. Mengapa keset (ID 0) menempati
peringkat ke-37 dengan skor nol? Coba ganti parameternya dengan `--explain 22`.

```sh
{{#include ../design/start.txt:postings}}
```

[Pertahankan hanya skor positif](live-profiles.md#stop-at-the-last-positive-score).
Mengapa pelanggan 598 mendapatkan `no_positive`, bukan `no_profile`?

[Ubah lebar blok](inverted-cosine.md#reuse-32-product-sums) dari 32
menjadi 1. Mengapa keset tetap di peringkat 37 meski jumlah akses
ke daftar naik dari 104 menjadi 3.120?

Jalankan `cargo notebooks buckets` dan [bandingkan dua produk](hash-buckets.md#follow-two-products)
di pelajaran 31. Dengan 256 kelompok, kedua kunci pelanggan 203 masuk
ke kelompok 159. Pilih **Hash 1,024**. Produk mana yang lebih mungkin
dibeli lagi? Apakah pohon keputusan XGBoost memberi jawaban yang sama?

Jalankan `cargo xtask decay --archive` dan [beri bobot lebih besar pada pembelian terbaru](decay.md#compare-the-same-buyers).
Dalam pengujian Oktober–November dengan 2.877 produk, untuk 38 pelanggan
jumlah prediksi pembelian pertama yang tepat di 10 saran teratas naik dari
nol menjadi setidaknya satu. Pilih **Over 30 days ago**: 36 di antaranya
terakhir berbelanja lebih dari 30 hari lalu. Mengapa NDCG@10 ↑ turun?

Coba [delapan produk yang tersedia](features.md#recommend-only-available-products).
Saran pertama untuk pelanggan 0 adalah tas bekal. Hapus `4` dari daftar
`--within`, lalu jalankan lagi contohnya. Produk apa yang masuk tiga besar?

[Bandingkan kemiripan kosinus dengan BM25](buyer-bm25.md#who-gets-a-match).
Pertahankan 2.877 produk, **All** dan **First-time**. Pilih **Top 20**.
Tiap metode berhasil memprediksi produk yang baru pertama kali dibeli oleh
617 pembeli. Untuk berapa pembeli kedua metode sama-sama tepat?

Jalankan `cargo notebooks snap`. Untuk [pelanggan 2738](buyer-bm25.md#follow-shopper-2738),
ubah **Top 4** menjadi **Top 5**. Metode mana yang menyarankan permainan kartu?

Coba [contoh tiga pelanggan dan satu piring yang tidak muncul di daftar](sparse-reports.md#try-three-shoppers).
Mengapa recall ↑ naik dua kali lipat dari **16,7% menjadi 33,3%**
padahal skor saran ketiga adalah **−1**?

```sh
{{#include ../design/start.txt:sparse_reports}}
```

[Bandingkan waktu pembuatan laporan](sparse-reports.md#how-long-does-a-report-take).
Pertahankan 2.877 produk dan **Full**. Ubah **Discovery** menjadi **Ranking**.
Pelanggan mana yang memiliki 300.039 skor yang bisa dilewati CSR?

Jalankan `cargo xtask hybrid-age --archive` dan [ubah hanya pencarian teks](hybrid-age.md#change-one-search).
Untuk 2.877 produk, pilih **Text** dan **Recall@50** ↑.
Saat pembelian terbaru diberi bobot lebih besar hanya pada pencarian teks, nilai recall naik dari 30,35% menjadi 31,23%.
Apakah nilainya juga naik saat kamu beralih ke 128 produk?

Jalankan `cargo notebooks diversity` dan amati jam merah di
[pelajaran 18](diversity.md#move-the-red-clock). Dengan penalti kemiripan
teks sebesar 8, jam itu bergeser dari posisi 2 ke 5 untuk satu pelanggan.
Di seluruh rak validasi, rata-rata tumpang tindih teks ↓ turun dari
0,1195 menjadi 0,1012. Produk dalam satu rak jadi lebih beragam, tetapi
akurasi peringkat sedikit turun: NDCG@10 ↑ pada data validasi turun
dari 0,5131 menjadi 0,5071.

## 5. Periksa interval prediksi

Model memperkirakan jumlah cincin pada cangkang abalon. Gunakan
`calibration.csv` untuk menentukan lebar interval dan `test.csv` untuk
mengukur cakupannya. Sisihkan kedua berkas selama pelatihan dan pemilihan model.

```sh
{{#include ../design/start.txt:intervals}}
```

Di `runs/rings/regions.csv`, `lower` dan `upper` adalah batas bawah dan
atas. `coverage` menunjukkan proporsi nilai sebenarnya yang berada di dalam
interval. Target 90% berlaku secara rata-rata, bukan untuk setiap cangkang.
Untuk menyesuaikan lebar interval dengan ciri setiap cangkang, gabungkan
[dua model kuantil](calibration.md#vary-the-width-by-row) dengan `--upper-model`.

Jalankan `cargo notebooks robust` untuk [uji ketahanan pada pelajaran 17](robust.md).
Dalam uji buatan ini, setiap hitungan cincin ke-20 pada data pelatihan dikalikan sepuluh (122 label).
Bandingkan RMSE validasi rata-rata dari tiga seed pada 453 cangkang yang sama dan tidak diubah: pelatihan MSE menghasilkan 4,32 cincin, sedangkan Huber δ=0,25 menghasilkan 2,09 cincin; RMSE ↓ lebih rendah lebih baik.
Pada label asli, MSE yang menang.

Dengan perubahan label yang sama dan Huber δ=0,25, [penskalaan robust](scaling.md) menurunkan RMSE validasi rata-rata dari 2,086 menjadi 2,017 cincin. Periksa dengan `cargo xtask robust --scaling --archive`.

Sekarang, alih-alih menetapkan nilai δ, tambahkan `huber_cutoff: 1.0` di bawah `training` untuk [menetapkan ambang Huber pada satu cincin](scaling.md#hold-the-cutoff-at-one-ring). Dengan data jumlah cincin yang sama setelah diubah, RMSE validasi rata-rata (makin rendah makin baik) turun dari 2,058 cincin dengan penskalaan standar menjadi 2,017 dengan penskalaan robust. Penskalaan robust unggul pada ketiga seed.

Jalankan `cargo notebooks classification` untuk melihat kesalahan per spesies.
Di [notebook Rust](notebooks.md), Anda juga dapat [membandingkan pengaturan](tuning.md)
dengan nilai awal acak yang sama tanpa menggunakan data uji.

## 6. Periksa prediksi di Rust dan hasil tolok ukur

```sh
{{#include ../design/start.txt:signals}}
```

[Telusuri pembacaan meter listrik di pelajaran 23](energy.md#follow-a-reading).
Bandingkan `t=1011` dan `t=1017` pada data validasi. Konsumsi terukur
turun dari 870 Wh menjadi 110 Wh. Setiap prediksi dibuat
pada `t-6`. Makin kecil galat prediksi ↓, makin baik.

[Bandingkan dua jendela waktu di pelajaran 24](motion.md#follow-a-window).
Ubah `row = 173` menjadi `row = 0`. Orang yang sama berdiri di kedua
jendela, tetapi model salah mengenali posturnya sebagai duduk pada
baris 173. Makin tinggi akurasi ↑, makin baik.

Siapa yang muncul di kedua set data? Lihat pratinjau dari `group-folds`.
Pada fold 0, 1.078 jendela waktu dari tiga orang disisihkan untuk validasi.
Semua 4.884 jendela waktu untuk pelatihan berasal dari 14 orang lainnya.
[Bandingkan pembagian berdasarkan orang dengan pembagian baris secara acak](folds.md).

Di [`audit-labels`](time-folds.md#which-labels-are-missing), ubah
`--test-start 20` menjadi `--test-start 21`. Pesanan mana yang membuat
persentase keterlambatan yang tercatat saat validasi naik dari 0% ke 50%?

Dalam `time-folds`, prediksi untuk pukul 16.30 dibuat pada pukul 15.30.
[Kurangi kedua jeda menjadi empat baris](time-folds.md#move-the-clock).
Hasil pengukuran terakhir untuk memilih model baru tersedia pada pukul
15.40, terlambat sepuluh menit.

Kembalikan kedua jeda ke lima baris lalu jalankan `backtest`.
Bandingkan `pooled` dan `equal_fold` dalam [laporan lima minggu](time-folds.md#fit-and-score-all-five-weeks).
Mengapa RMSE ↓ berubah dari 90,03 menjadi 89,60 Wh, sedangkan MAE ↓ tetap 48,58 Wh?

Jalankan [`score-folds`](time-folds.md#rescore-the-saved-forecasts)
dengan CSV asli. Mengapa evaluasi dimulai dari baris ke-7.630?
Sebanyak 7.629 pengukuran sebelumnya merupakan data historis.
Pastikan `rows` hanya menghitung 5.040 prediksi.

[Cari baris data ke-2.017 dalam berkas ekspor](score-folds.md#match-a-prediction-to-a-reading).
Beralihlah dari **Expanding** ke **Rolling**. Mengapa prediksi berubah
padahal hasil pengukuran tetap 640 Wh?

[Periksa hasil uji Online Retail di atlas tolok ukur](atlas-ranking.md#online-retail).
Data uji memuat 428.928 kandidat yang dikelompokkan menurut pembeli.
Dari 3.351 kelompok, hanya 1.521 yang berisi produk yang dibeli dan
ikut dihitung dalam NDCG@10 ↑. Makin tinggi nilainya, makin baik.

## 7. Berapa banyak pesan yang bisa Anda periksa?

```sh
{{#include ../design/start.txt:review}}
```

Untuk kedua pelajaran, gunakan hanya data validasi dengan seed 42.
Pada [pelajaran 25](spam.md#choose-a-review-budget), periksa 10% dari
875 pesan Spambase. Dari 87 pesan terpilih, 86 adalah spam (presisi ↑).
Namun, itu hanya 25,83% dari seluruh 333 pesan spam (recall ↑).
Atur `review_percent = 20` untuk menemukan 173 dari 333 pesan spam.

Pada [pelajaran 26](bank.md#follow-the-calls), akurasi ↑ model pada
data Bank mencapai 88,93% tanpa sekali pun memprediksi `yes`. Padahal,
tercatat 912 pembukaan deposito dalam 8.238 panggilan berikutnya. Ubah
`parts = 3` menjadi `parts = 2`, lalu bandingkan jumlah pembukaan deposito
yang diprediksi dengan jumlah sebenarnya.

[Bandingkan satu daftar dengan lima daftar](groups.md#one-queue-or-five).
Saat memeriksa 10% kontak teratas, daftar per hari menemukan 109 nasabah
yang membuka deposito, sedangkan daftar gabungan menemukan 107. Mana yang
menemukan lebih banyak jika batasnya 50%?

Pada [perbandingan waktu baca CSV](analysis.md#compare-the-same-csv-twice),
pilih **Bank · Grouped**. Apakah **Reuse** selesai lebih cepat pada
putaran 1 dan 4? Jalankan `cargo xtask csv-speed --archive` untuk melihat
keenam pasang hasil pengukuran.

Sekarang hitung rata-rata probabilitas dari tiga model yang dilatih secara terpisah dengan Spambase.

```sh
{{#include ../design/start.txt:inbox}}
```

Buka `runs/inbox/budgets.svg`. Saat memeriksa 10% teratas dari [satu daftar](ensemble-review.md#where-did-20-places-go),
kamu menemukan 86 pesan spam dari 87 pesan. Mengapa hanya 67 pesan yang
diperiksa jika kamu memilih 10% teratas dari tiap-tiap kelompok di antara 81 kelompok?

## 8. Restoran mana yang dibandingkan RankNet?

```sh
{{#include ../design/start.txt:preferences}}
```

Dengan seed 42, pembaruan pertama menggunakan penilaian pelanggan `U1010`.
Delapan restoran membentuk 28 pasangan. RankNet melewati 11 pasangan
dengan nilai yang sama dan menggunakan 17 perbandingan dalam satu
pembaruan.

Pasangan pertama `[71, 74]` menunjukkan nomor baris data, mulai dari nol.
Baris 71 (nilai 1) mengalahkan baris 74 (nilai 0). Di
[pelajaran 05](rank-pairs.md#follow-one-update), coba ubah nilai `update`
menjadi 72 untuk melihat blok yang hanya berisi delapan pelanggan.

Jalankan `cargo xtask rank-weighting --archive` dan [coba kedua metode pada pasangan yang sama](rank-weighting.md#try-the-same-pairs).
Memberi bobot lebih besar pada pertukaran posisi di bagian atas daftar
tidak selalu memperbaiki urutan. Pada Online Retail, Swap terpilih
saat validasi, tetapi rata-rata NDCG@10 ↑ pada data uji untuk tiga seed
turun sedikit dari 0,45724 (Uniform) menjadi 0,45666 (Swap).
Makin tinggi nilainya, makin baik.

### Kapan sebaiknya pelatihan dihentikan?

```sh
{{#include ../design/start.txt:stopping}}
```

Di `runs/diner-stopping/report.json`, cari seed 123 pada kedua pengaturan.
`best_epoch` menunjukkan epoch yang dipilih. `completed_epochs` juga
menghitung epoch saat menunggu skor membaik. Dengan `min_delta: 0.01`,
pelatihan berhenti setelah 6 epoch, bukan 16. Pada data validasi,
**NDCG@10 ↑** turun dari 0,8821 menjadi 0,8573. Makin tinggi, makin baik.
[Bagaimana hasilnya untuk pelanggan baru?](stopping.md#did-shorter-training-help)

Perintah kedua [membaca riwayat contoh](stopping.md#replay-a-saved-run)
tanpa melatih ulang model. Dengan `patience: 0`, kita perlu skor epoch
ke-17. Riwayat berhenti di epoch ke-16, jadi muncul `insufficient_history`.

### Berapa kali model akan dilatih?

```sh
{{#include ../design/start.txt:search}}
```

Pratinjau ini tidak melatih model. Dengan seed pencarian `2026`, konfigurasi
nomor **1, 3, 6, dan 8** terpilih dari 12 pilihan. Setiap konfigurasi memakai
tiga seed pelatihan yang sama, jadi `fits` menunjukkan **12** kali pelatihan,
bukan 36. [Apa yang terlewat jika hanya mencoba empat konfigurasi?](tuning.md#what-did-four-trials-miss)

Coba [selesaikan pencarian dalam dua sesi](tuning.md#finish-a-search-in-stages):

```sh
{{#include ../design/start.txt:recovery}}
```

Perintah pertama berhenti sementara setelah melatih enam model. Periksa
`next_trial: 6` dan `next_seed: 42`. Perintah kedua memverifikasi keenam
model itu, melatih enam model lainnya, lalu memilih konfigurasi **6**.
Cari `recovery: "reused"` pada hasil konfigurasi 1 dan 3.

[Bandingkan waktu dan penggunaan memori](tuning.md#how-much-work-does-recovery-save).
Melanjutkan pencarian menghemat waktu dengan median **2,93 detik** dibandingkan
mengulang dari awal. Mengapa enam model yang tersimpan hanya memakai 30 dari 88 epoch?

[Perluas pencarian menjadi enam konfigurasi](tuning.md#grow-a-completed-search).
Kedua belas model disalin ke folder baru. Hanya konfigurasi 4 dan 10 yang
perlu dilatih. Mana yang mengalahkan pemenang sebelumnya?

```sh
{{#include ../design/start.txt:extend}}
```

[Bandingkan kedua pemenang](tuning.md#is-it-faster-to-extend-the-search).
Memperluas pencarian butuh **1,72 detik**, sedangkan melatih ulang semua
model butuh **4,19 detik**. Konfigurasi 10 unggul secara rata-rata.
Mana yang mengurutkan restoran lebih baik dengan seed 42?

Gunakan ketiga model dari konfigurasi 10 untuk memberi skor pada tiap
restoran, lalu [urutkan restoran berdasarkan skor rata-rata](ensemble.md#rank-the-mean-score).

```sh
{{#include ../design/start.txt:rankmean}}
```

Pada data validasi, NDCG@10 ↑ daftar gabungan mencapai **0,8687**,
sedangkan rata-rata NDCG@10 ketiga model adalah **0,8658**. Makin tinggi,
makin baik. Restoran mana yang menempati urutan pertama untuk pelanggan
`U1004` di `runs/diner-six/top3.csv`?

[Gunakan kembali satu sesi Rust](ensemble.md#serve-one-diner-at-a-time)
untuk 28 pelanggan. Bandingkan 84 rekomendasi dengan isi berkas CSV.
Restoran mana saja yang mendapat skor sama untuk `U1004`?

```sh
{{#include ../design/start.txt:rankserve}}
```

[Bandingkan tiga model yang sama dengan `k=10`](ensemble-session.md#compare-one-request).
Pilih **Restaurants · Rows**. Setelah model dimuat, waktu per kueri
turun dari 6,63 menjadi 5,76 µs. Beralihlah ke **Peak RAM**. Metode
mana yang memakai lebih sedikit memori dalam keenam putaran?
Untuk kedua ukuran ini, makin rendah makin baik.

### Rekomendasikan tiga restoran untuk setiap pelanggan

Latih model, lalu [urutkan daftar restoran tiap pelanggan secara terpisah](ranking.md#serve-one-list-at-a-time).

```sh
cargo tabrivet train examples/restaurants/ranking.yaml --run runs/dining
cargo run --no-default-features --example rank_session -- runs/dining/best.safetensors
```

Perhatikan hasil pertama untuk `U1004`. Restoran `135106` menempati
peringkat pertama meski berada di urutan kedelapan dalam daftar masukan
(`index = 7`). Jika skornya sama, baris yang muncul lebih awal di daftar
masukan didahulukan.

Sekarang [tambahkan ID restoran](rank-inputs.md#try-two-restaurant-models)
dengan `venue.yaml`. Bandingkan baris pertama dan terakhir dari kedua
hasil. Jumlah kanal masukan naik dari 38 menjadi 169, tetapi tiap sesi
tetap menyediakan buffer 224 byte di Mac 64 bit.

## 9. Produk mana yang masuk sepuluh besar?

```sh
{{#include ../design/start.txt:shoppers}}
```

[Pelajaran 27](shoppers.md#follow-the-purchase): Online Retail (validasi,
seed 42). Bandingkan peringkat setelah menambahkan suara dari maksimal
200 pembeli dengan selera serupa: pembeli 1754, produk 115 (gelas teh),
17 → 9; pembeli 1512, produk 53 (tas bekal), 10 → 12.

Hanya peringkat 1–10 yang dihitung. Makin tinggi NDCG@10 ↑, makin baik.
Coba beralih dari `Gain` ke `Loss` di penampil atau ubah `shopper`,
`product`, dan `k` pada langkah 2. Hanya tampilan suara yang berubah.

## 10. Pada frekuensi berapa bunyi paling keras?

Jalankan `cargo notebooks airfoil`. Pada [sapuan frekuensi ke-15](airfoil.md#follow-a-sweep)
dalam data validasi, kurva mana yang mencapai puncak pada 4.000 Hz
seperti hasil pengukuran, `Raw` atau `Logged`? Pada langkah 5 di
[pelajaran 28](notebooks.md), atur `sweep = 12` dan jalankan ulang
sel itu saja. Prediksi mana yang lebih dekat dengan hasil pengukuran pada 200 Hz?

Jalankan `cargo notebooks ramps` dan [telusuri pengukuran 500 Hz pada data Airfoil](piecewise.md)
di pelajaran 32. Dalam `examples/airfoil/ramp5.yaml`, `piecewise_bins`
mengubah frekuensi menjadi lima nilai yang masing-masing naik dari 0 ke 1.
Pada langkah 4, coba `i = 3` (400 Hz). Nilai mana yang berubah?

Uji batasnya pada langkah 5. Di bawah frekuensi terendah
dalam data latih, kelima nilai tetap 0. Di atas frekuensi tertinggi, semuanya
tetap 1. Jika frekuensi tidak tersedia (`None` di `examples/piecewise.rs`),
kelimanya juga 0, tetapi penanda
data hilang berubah dari 0 menjadi 1. Bandingkan RMSE ↓ validasi dalam dB:
makin kecil, makin baik.

Jalankan `cargo notebooks ensemble` dan [bandingkan tiga prediksi](ensemble.md)
pada langkah 3 di pelajaran 33. Ubah nilai `row` dari `1` menjadi `17`, lalu
jalankan kembali sel itu. Mana yang lebih dekat dengan hasil pengukuran
mikrofon pada baris 17 (110,515 dB): prediksi dengan seed 42 atau rata-rata
ketiga prediksi? Makin kecil galat absolutnya, makin baik.

## 11. Robot bergabung dengan band. Beritanya masuk rubrik apa?

Jalankan `cargo notebooks headlines`. Semua 16 judul berita di [pelajaran 29](notebooks.md)
adalah rekaan. [Coba ubah judulnya](headlines.md#rewrite-the-headline):
hapus `on stage` dari `Robot joins band on stage`. Kata apa yang hilang
dari daftar kata yang dikenali model? Topik apa yang menyalip `entertainment`?

Cek tebakanmu: `stage` hilang dan `technology` naik ke posisi teratas.

## 12. Dua pendapat tentang sup. Bisakah model membedakannya?

Jalankan `cargo notebooks reviews`. Di [pelajaran 30](notebooks.md),
[coba dua ulasan restoran rekaan](reviews.md#try-a-review):
`Delightful soup` dan `Disappointing soup`. Jika hanya melihat kata,
model memberi keduanya peluang yang sama untuk dinilai positif (**50,37%**)
karena tak satu pun katanya dikenali. Setelah kamu menambahkan kelompok
tiga karakter berurutan, ulasan mana yang peluangnya lebih tinggi? Mengapa?

Cek tebakanmu: `Delightful soup` unggul dengan **94,01%** berbanding **3,14%**.
Rangkaian `del`, `eli`, dan `lig` pada `Delightful` juga ada pada `delights`
di data latih.

```sh
{{#include ../design/start.txt:bundle}}
```

[Periksa model yang disimpan](bundles.md). Model ini memakai **84 kata** dan
**349 kelompok tiga karakter**. Dalam `labels`, `positive` ada di urutan kedua.
Buka `runs/soup.csv` dan periksa dua nilai pertama di kolom `p_positive`.

[Coba tiga pesan](messages.md#try-three-messages) dalam satu sesi Rust.
Pesan pertama muncul lagi di akhir. Apakah nilai `p_positive` untuk
pesan pertama dan ketiga sama?

```sh
{{#include ../design/start.txt:messages}}
```

Ya, keduanya **94,01%**. Nilai untuk pesan kedua **3,14%**.

[Dapatkan probabilitas dan vektor sekaligus](text-pair.md#read-the-two-scores).
Bandingkan `embedding_0` dan `embedding_1` di `runs/soup-vectors.csv`.
Skor mana yang lebih tinggi untuk ulasan kedua?

```sh
{{#include ../design/start.txt:withvector}}
```

Skor `embedding_0` lebih tinggi: **1,71** untuk kelas negatif dan
**−1,71** untuk kelas positif. [Bandingkan satu dan dua panggilan](text-pair.md#compare-one-message).
Pada judul berita bulan Juni, satu panggilan dengan ReLU 32 menghemat
**37,25%** waktu per pesan setelah pemanasan.

```sh
{{#include ../design/start.txt:groups}}
```

Buka `runs/focus.svg` lalu [bandingkan enam ulasan berdasarkan topik](groups.md#six-reviews).
Model berhasil mengelompokkan keempat ulasan `dish` dengan benar,
tetapi hanya satu dari dua ulasan `mixed`. Kelompok mana yang memiliki
**log loss ↓** lebih tinggi?

**Judul berita mana yang muncul lebih dulu?**

[Lakukan pencarian di enam judul berita rekaan dengan BM25](story-search.md#try-three-queries).
Buka `runs/harbor.csv`. Saat Anda mencari `Ferry`, mengapa angka 2 muncul
sebelum 4 di kolom `index`? Mengapa tidak ada baris untuk `Orchard`?

```sh
{{#include ../design/start.txt:story}}
```

Kedua judul tentang kapal feri mendapat skor **1,112357**. Jika skornya
sama, baris yang lebih awal di katalog didahulukan. Tidak ada judul yang
memuat `Orchard`, jadi `empty_lists` bernilai **1**.

[Bandingkan dua daftar berita nyata](story-search.md#follow-one-query).
Untuk kueri 0 pada bulan Juni, kedua metode menemukan dua judul tentang
peristiwa yang sama di antara lima hasil pertama. Metode mana yang
menemukan dua lagi jika Anda menampilkan sepuluh hasil?

[Ikuti judul 14936 di tiga mesin pencari BM25](story-engines.md#follow-one-title).
Mengapa judul ini naik dari peringkat kesepuluh ke peringkat kesembilan?
Hanya pustaka `bm25` yang memberinya skor lebih tinggi daripada judul 3859.
Di dua mesin lainnya, skornya sama sehingga ID yang lebih kecil muncul lebih dahulu.

[Coba batas 3 MiB untuk katalog Unique](story-build.md#choose-a-limit).
Indeks BM25 muat. Mengapa TF-IDF perlu 395.272 bita lagi untuk judul yang sama?

[Simpan indeks dan ulangi pencarian](story-search.md#save-the-index-for-later).
`text query` membaca indeks sebagai pengganti katalog. Bandingkan
`runs/reopened.csv` dengan `runs/harbor.csv`. Keempat hasilnya seharusnya
sama, termasuk skor dan urutan judul yang skornya sama.

```sh
{{#include ../design/start.txt:savedstory}}
{{#include ../design/start.txt:harbor}}
```

Pada langkah 5 di [pelajaran 37](story-search.md#try-three-queries), ganti
`Ferry` dengan `Harbor lighthouse`. Lewati baris 0 dan 2 karena Anda sudah
membaca kedua berita itu. Coba tebak, dua judul mana yang akan muncul paling atas?

Sekarang [cari hanya di baris 1, 3, dan 4](story-search.md#search-only-available-titles).
Di `runs/available.csv`, judul mana yang menempati urutan kedua?

```sh
{{#include ../design/start.txt:within}}
```

## 13. Berapa lama lonceng berbunyi?

Bayangkan sebuah lonceng berbunyi selama 6, 6, 2, dan 10 detik.
Masukannya selalu sama. Jika hanya boleh memilih satu durasi untuk
keempatnya, berapa detik yang Anda pilih?

```sh
{{#include ../design/start.txt:bells}}
```

Bandingkan kedua berkas `seconds.csv`. Tanpa bobot, kami mendapat
**6 detik**. Dengan `training.weight_column: share`, keempat baris
masuk dalam satu batch. Bobot dua baris pertama nol. Bobot bunyi
10 detik tiga kali bobot bunyi 2 detik. Durasi optimalnya
**(2 + 3 × 10) / 4 = 8 detik**.

Mengapa **RMSE ↓** naik dari 3 menjadi sekitar 3,61 detik?
Validasi memberi bobot yang sama pada 3 dan 9 detik.
[Coba ubah bobotnya](row-weights.md#change-one-weight). Dalam `skip.yaml`,
dua baris pertama membentuk batch tersendiri. Seharusnya ada satu
batch yang dilewati dan satu pembaruan.

Dalam [pelajaran 35](weighted-evaluation.md#count-the-listeners), kedua
prediksi tetap sama. Jika tiap rekaman mendapat satu suara, **RMSE ↓**
untuk prediksi 8 detik adalah 3,606 detik. Satu orang mendengarkan
rekaman 3 detik dan tiga orang mendengarkan rekaman 9 detik. Jika tiap
pendengar mendapat satu suara, RMSE turun menjadi 2,646 detik. Coba
`--prediction short`. Mengapa kedua cara itu menghasilkan RMSE 3 detik
untuk prediksi 6 detik?

```sh
{{#include ../design/start.txt:listeners}}
```

Dalam [pelajaran 36](cross-validation.md#nine-trips-two-stops), papan
selalu menunjukkan waktu tunggu bus 4 menit. Di Market, perkiraan
meleset 1 menit setiap kali kita menunggu, sebanyak delapan kali.
Di Hill, kita menunggu sekali dan perkiraan meleset 7 menit.
**RMSE ↓** gabungan 2,517 menit, sedangkan rata-rata RMSE kedua halte
4 menit. Jika bobot kedua halte disamakan sebelum menghitung akar
kuadrat, hasilnya 5 menit. `--equal-groups stop` menghitung jumlah
perjalanan di tiap halte. Ubah selisih di Hill menjadi 1 menit dalam
latihan interaktif. Apakah ketiga hasilnya sama?

```sh
{{#include ../design/start.txt:stops}}
```

Jalankan `cargo xtask sections --archive --by-section` dan [bandingkan dua rubrik berita](sections.md#follow-one-section).
Dalam data latih, pada klik kelima **29.826** pengunjung berada di `frontpage`
dan **401** di `bbs`. Jika tiap rubrik mendapat bobot total yang sama,
apakah **log loss ↓** pada klik keenam turun di kedua kelompok?

[Interval dan kelas](calibration.md) · [Contoh lain](recipes.md) · [Konfigurasi](config.md) · [Bahasa](languages.md)
