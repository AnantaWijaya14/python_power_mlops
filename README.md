# Prediksi Harga Rumah Ames

Proyek ini melatih model prediksi harga jual rumah, mencatat eksperimen di MLflow, dan menyajikan model lewat FastAPI. Prometheus mengumpulkan metrik API dan estimasi harga untuk dashboard Grafana. Sumber data berasal dari folder `house-prices-advanced-regression-techniques/` yang disertakan di workspace. [Kompetisi Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

Lihat [hasil demo end-to-end](#hasil-demo-end-to-end) untuk tangkapan layar MLflow, FastAPI, Prometheus, dan Grafana. Panduan lengkap tersedia di [dokumentasi PDF](docs/dokumentasi-prediksi-harga-rumah-ames.pdf).

## Implementasi assignment

| Bagian | Implementasi |
| --- | --- |
| Kode modular | `src/data/` memuat dan menyiapkan data, `src/models/` membangun model, melatih, dan memprediksi secara batch, `src/utils/` menangani konfigurasi dan log. |
| MLflow | Eksperimen `house-prices-ames` menyimpan parameter model, hash SHA-256 dataset, metrik holdout dan baseline, skema fitur, serta bundle model `model/house_price.joblib`. |
| Logging dan monitoring | Log JSON merekam pemuatan data, preprocessing, training, prediksi HTTP, dan statistik proses. Prometheus mengambil metrik di `/metrics` dan Grafana menampilkannya di dashboard Ames House Prices. |
| FastAPI | `src/api/` menyediakan prediksi bertipe, validasi input dan output, health check, serta respons error dengan `X-Request-ID`. |
| Docker | `Dockerfile` menyediakan target image untuk FastAPI, MLflow, trainer, Prometheus, dan Grafana. Konfigurasi scrape dan dashboard disertakan di image masing-masing. |
| EDA dan pengujian | [Notebook](notebooks/01_eda_and_experiments.ipynb) berisi distribusi target, nilai kosong, korelasi, dan hasil eksperimen. `tests/` memeriksa preprocessing, validasi, serving, dan metrik. |

## Menjalankan dengan Docker Compose

Jalankan perintah ini dari root proyek dengan Docker Engine aktif.

Gunakan [`.env.example`](.env.example) sebagai template untuk port host dan kata sandi Grafana. Salin template jika `.env` belum ada. Docker Compose membaca `.env` secara otomatis dan memakai nilai default untuk pengaturan yang belum diisi.

```bash
test -f .env || cp .env.example .env
```

```bash
docker compose up --build -d --wait
docker compose ps --all
```

MLflow berjalan lebih dulu. Setelah MLflow sehat, `trainer` menjalankan training sekali dan keluar dengan kode `0`. API membaca model dari volume `models` dalam mode baca. Prometheus mulai melakukan scrape setelah API siap, dan Grafana memakai Prometheus sebagai sumber data. Volume `tracking`, `models`, `monitoring`, dan `grafana` bertahan saat stack dihentikan dengan `docker compose down`. [Referensi Docker Compose](https://docs.docker.com/reference/compose-file/services/#depends_on)

| Layanan | Alamat |
| --- | --- |
| Dokumentasi Swagger | [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| MLflow | [127.0.0.1:5001](http://127.0.0.1:5001) |
| Prometheus | [127.0.0.1:9090](http://127.0.0.1:9090) |
| Status scrape | [127.0.0.1:9090/targets](http://127.0.0.1:9090/targets) |
| Dashboard Grafana | [127.0.0.1:3000/d/ames-house-prices/ames-house-prices](http://127.0.0.1:3000/d/ames-house-prices/ames-house-prices) |

Atur `HOUSE_PRICE_API_PORT`, `HOUSE_PRICE_MLFLOW_PORT`, `HOUSE_PRICE_PROMETHEUS_PORT`, atau `HOUSE_PRICE_GRAFANA_PORT` di `.env` untuk mengganti port host. Untuk melatih ulang model pada stack yang sedang berjalan, jalankan `docker compose build trainer`, `docker compose run --rm trainer`, lalu `docker compose restart api` setelah training sukses.

### Dependensi image Docker

Target `serving` memasang dependensi inferensi dari `requirements-serving.txt`. Target `trainer` memakai dependensi tersebut dan menambahkan klien `mlflow-skinny` dari `requirements-trainer.txt`. Target `tracking` memasang MLflow lengkap untuk server dan UI. Image berbasis `python:3.12-slim-bookworm` berbagi layer dependensi inferensi. [Dokumentasi multi-stage Docker](https://docs.docker.com/build/building/multi-stage/), [MLflow Skinny](https://github.com/mlflow/mlflow/blob/master/libs/skinny/README_SKINNY.md)

BuildKit menyimpan unduhan pip dalam cache build. Instalasi memakai wheel dan melewati kompilasi bytecode. Dockerfile menghapus suite tes bawaan NumPy, pandas, SciPy, dan scikit-learn dalam layer instalasi. Jalankan `docker compose images` untuk melihat ukuran image lokal. [Optimasi build cache Docker](https://docs.docker.com/build/cache/optimize/)

Pengukuran lokal pada Docker Desktop ARM64 menggunakan `docker image inspect`.

| Image | Sebelum | Sesudah | Pengurangan |
| --- | ---: | ---: | ---: |
| FastAPI | 514 MB | 384 MB | 25,4% |
| Trainer | 963 MB | 436 MB | 54,7% |
| MLflow | 962 MB | 751 MB | 22,0% |

### Prediksi HTTP

```bash
curl -i http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"OverallQual":7,"GrLivArea":1710,"YearBuilt":2003,"Neighborhood":"CollgCr","GarageCars":2}'
```

Empat fitur wajib adalah `OverallQual`, `GrLivArea` dalam kaki persegi, `YearBuilt`, dan `Neighborhood`. Isi fitur opsional dengan nama kolom Kaggle jika tersedia. Nilai opsional yang kosong atau `null` mengikuti preprocessing model. Payload menerima fitur properti dan menolak kolom `Id`, `SalePrice`, atau kolom lain di luar skema.

| Endpoint | Hasil |
| --- | --- |
| `POST /predict` | `200` dengan `sale_price` dalam USD, `currency`, dan `model_run_id`. `422` untuk input invalid, `503` bila model belum tersedia, dan `500` untuk kegagalan internal. |
| `GET /healthz` | `200` selama proses API hidup. |
| `GET /readyz` | `200` dengan ID run jika model siap, atau `503` jika model gagal dimuat. |
| `GET /metrics` | Kesiapan model, counter status request, histogram durasi dan estimasi harga, penggunaan CPU kumulatif, serta memori RSS proses. |

### Mengamati layanan

```bash
docker compose logs trainer
docker compose logs -f api
curl -fsS http://127.0.0.1:8000/metrics
```

Cari `prediction_request` di log API untuk menemukan status HTTP, durasi, `request_id`, dan run MLflow yang melayani request. Event `system_metrics` tercatat setiap kali metrik API dibaca. Di Prometheus, gunakan `up{job="house-price-api"}` untuk status scrape dan `sum by (status) (increase(house_price_http_requests_total{route="/predict"}[5m]))` untuk menghitung request prediksi berdasarkan status. Untuk persentil ke-95 latensi dalam detik, gunakan `histogram_quantile(0.95, sum by (le) (rate(house_price_http_request_duration_seconds_bucket{route="/predict"}[5m])))`. [Konfigurasi Prometheus](https://prometheus.io/docs/prometheus/latest/configuration/configuration/)

### Dashboard Grafana Ames House Prices

Grafana mengimpor dashboard dan sumber data Prometheus saat container mulai. Buka dashboard di port `3000`. Login awal memakai pengguna `admin` dan kata sandi default `admin`. Untuk memilih kata sandi awal, isi `HOUSE_PRICE_GRAFANA_ADMIN_PASSWORD` di `.env` sebelum Grafana membuat akun admin pertama kali. Jika akun admin sudah dibuat, gunakan kata sandi yang tersimpan dan ubah melalui Grafana setelah login. [Provisioning Grafana](https://grafana.com/docs/grafana/latest/administration/provisioning/)

| Panel | Cara membacanya |
| --- | --- |
| Kesiapan model | Model sudah dimuat dan API berhasil di-scrape. |
| Prediksi berhasil dan payload ditolak | Estimasi jumlah respons `200` dan `422` dalam lima menit. Grafik traffic juga menampilkan `500` dan `503`. |
| Latensi P50 dan P95 | Median dan persentil ke-95 waktu respons endpoint `POST /predict`. |
| Distribusi estimasi harga jual | Jumlah prediksi berhasil dalam lima rentang USD pada periode yang dipilih. |
| Tren estimasi harga jual | Perkiraan median dan persentil ke-90 dari harga yang dikembalikan API. Metrik validasi harga aktual seperti RMSE, MAE, dan R² tersedia di MLflow. |
| CPU dan memori | Pemakaian CPU proses FastAPI relatif terhadap satu inti dan memori RSS proses. |

Untuk melihat datanya, kirim beberapa request dari Swagger atau gunakan contoh `curl` di atas. Untuk melihat panel penolakan, ubah `OverallQual` menjadi `11`. Tunggu satu atau dua interval scrape, sekitar 15–30 detik. Harga yang tercatat merupakan agregat respons sukses. Konfigurasi dashboard berada di [`config/grafana/dashboards/house-prices.json`](config/grafana/dashboards/house-prices.json).

## Menjalankan secara lokal

Gunakan Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
mkdir -p artifacts

MLFLOW_DISABLE_TELEMETRY=true mlflow server --host 127.0.0.1 --port 5001 --workers 1 \
  --backend-store-uri sqlite:///artifacts/mlflow.db \
  --artifacts-destination ./artifacts/mlflow
```

Di terminal lain, aktifkan `.venv`. Jalankan satu stack saja pada port default yang sama atau atur port dan `MLFLOW_TRACKING_URI` sesuai kebutuhan.

```bash
source .venv/bin/activate
python -m src.models.trainer
python -m src.models.predict
python -m pytest -q
uvicorn src.api.main:app --port 8000 --no-access-log
```

Prediksi batch menghasilkan `artifacts/submission.csv` dengan 1.459 baris dan kolom `Id,SalePrice` sesuai urutan `test.csv`. Secara lokal, konfigurasi model dan pembagian data ada di [config/settings.yaml](config/settings.yaml). Gunakan `HOUSE_PRICE_DATA_DIR`, `HOUSE_PRICE_MODEL_PATH`, `HOUSE_PRICE_LOG_LEVEL`, atau `MLFLOW_TRACKING_URI` untuk mengganti nilai default tanpa mengedit YAML. Buka notebook dengan VS Code atau PyCharm dan pilih interpreter `.venv`.

## Hasil evaluasi holdout

Data `train.csv` dibagi menjadi 1.168 baris training dan 292 baris validasi dengan seed `42`. Sebanyak 79 fitur dipakai dengan mengeluarkan `Id` dan target. Pipeline mengisi nilai numerik yang kosong dengan median dan menerapkan one-hot encoding pada fitur kategorikal. Histogram Gradient Boosting mempelajari `log1p(SalePrice)` dan mengembalikan harga dalam USD.

| Model | RMSE (USD) | MAE (USD) | R² | Log RMSE |
| --- | ---: | ---: | ---: | ---: |
| Median harga training | 88.667,17 | 59.568,25 | -0,0250 | 0,4323 |
| Histogram Gradient Boosting | 27.822,89 | 15.674,51 | 0,8991 | 0,1354 |

Metrik di atas berasal dari bagian validasi. Setelah evaluasi, trainer melatih ulang pipeline pada semua 1.460 baris berlabel dan menyimpan bundle yang sama untuk FastAPI dan prediksi batch. `test.csv` hanya digunakan untuk membuat submission Kaggle. [Panduan tracking MLflow](https://mlflow.org/docs/latest/ml/tracking/tracking-api/)

## Hasil demo end-to-end

### MLflow · Pelacakan eksperimen

#### Riwayat training

![Enam run training pada eksperimen house-prices-ames di MLflow](docs/Screenshot%202026-12-14%20at%2022.51.44.png)

Eksperimen `house-prices-ames` menampilkan enam run. Setiap baris mewakili satu eksekusi training yang bisa dibuka untuk meninjau parameter dan metriknya.

#### Hasil evaluasi model

![Metrik validasi dan parameter run hist-gradient-boosting](docs/Screenshot%202026-12-14%20at%2022.51.47.png)

Pada run `hist-gradient-boosting`, MAE menunjukkan harga prediksi meleset rata-rata sekitar USD 15.675 pada data validasi. RMSE model sekitar USD 27.823, lebih rendah dari RMSE baseline sekitar USD 88.667. Parameter seperti `learning_rate` dan `max_iter` tersimpan bersama hasil evaluasi.

### FastAPI · Prediksi melalui Swagger UI

#### Status layanan dan kesiapan model

![Dokumentasi endpoint GET /healthz dan GET /readyz](docs/Screenshot%202026-12-14%20at%2017.37.17.png)

`GET /healthz` memeriksa apakah API berjalan. `GET /readyz` memeriksa apakah model sudah dimuat dan siap menerima prediksi. Gunakan **Try it out → Execute** untuk melihat respons aktual.

#### Input prediksi

![Contoh payload JSON pada POST /predict](docs/Screenshot%202026-12-14%20at%2017.37.32.png)

Contoh JSON mengisi luas hunian di atas permukaan tanah dalam kaki persegi (`GrLivArea`), kode kawasan (`Neighborhood`), skor kualitas keseluruhan (`OverallQual`), dan tahun pembangunan (`YearBuilt`).

#### Output dan kode respons

![Contoh respons sukses dan error untuk POST /predict](docs/Screenshot%202026-12-14%20at%2017.37.40.png)

Contoh respons `200` menunjukkan format hasil prediksi dan `model_run_id` yang menghubungkan prediksi dengan run MLflow. Angka `1` di **Example Value** adalah nilai contoh Swagger. Status `422`, `500`, dan `503` mendokumentasikan respons untuk input yang ditolak, kesalahan internal, dan model yang belum tersedia.

#### Skema data

![Daftar skema request, respons prediksi, dan respons error di Swagger](docs/Screenshot%202026-12-14%20at%2017.38.01.png)

`HouseFeatures` menjelaskan format input. `PredictionResponse` menjelaskan format hasil prediksi, sedangkan `ErrorResponse` dan `ValidationIssue` menjelaskan format pesan kesalahan dan detail validasi.

### Prometheus · Metrik request prediksi

#### Jumlah request saat query dijalankan

![Tabel Prometheus dengan satu respons 200 dan nol respons 422, 500, serta 503](docs/Screenshot%202026-12-14%20at%2018.13.23.png)

Untuk `POST /predict`, counter pada target `api:8000` menunjukkan satu respons sukses (`200`). Counter untuk `422`, `500`, dan `503` masih bernilai nol pada saat query dijalankan.

#### Perubahan counter dari waktu ke waktu

![Grafik Prometheus dengan kenaikan counter respons HTTP 200](docs/Screenshot%202026-12-14%20at%2022.51.22.png)

Pada pengujian berikutnya, garis hijau naik setiap kali jumlah kumulatif respons `200` bertambah. Grafik ini membantu melihat kapan request prediksi berhasil tercatat.

### Grafana · Dashboard Ames House Prices

![Dashboard Grafana yang menampilkan kesiapan model, jumlah prediksi, latensi, distribusi harga, CPU, dan memori](docs/Screenshot%202026-12-14%20at%2022.51.05.png)

Model berstatus **Siap**. Untuk lima menit terakhir, dashboard memperkirakan **8 prediksi berhasil**, **0 payload ditolak**, dan latensi **P95 sekitar 1,97 detik**. P95 memperkirakan batas waktu respons untuk 95% request pada jendela tersebut.

Panel distribusi menunjukkan sekitar **7 estimasi di rentang USD 200.000–300.000** untuk periode dashboard **15 menit**. Panel tren merangkum harga yang diprediksi API, sedangkan grafik CPU dan memori menunjukkan penggunaan sumber daya proses FastAPI.

## Berkas pengumpulan

Sertakan kode, konfigurasi, dataset Kaggle, notebook, tes, README, isi `docs/`, dan `.env.example`. Simpan `.env` untuk penggunaan lokal karena file ini dapat berisi kata sandi Grafana. Folder `.venv/`, `artifacts/`, dan cache dapat dibuat ulang dengan langkah setup dan training di atas.
