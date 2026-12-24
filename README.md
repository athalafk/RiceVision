# RiceVision

RiceVision mengklasifikasikan citra dua sisi satu butir beras ke dalam delapan kelas GrainSet. Proyek Pengolahan Citra Digital ini menguji kontribusi fitur warna dan gradien, serta pengaruh bilateral filter dan CLAHE terhadap Linear SVM dan ConvNeXt V2 Atto.

**Demo lokal** menggunakan tujuh SVM terlatih tanpa memerlukan GPU, dataset lengkap, atau akun Google. Pilih satu dari delapan contoh atau unggah PNG/JPEG berlatar hitam. Tab **Eksperimen** memuat metrik dan confusion matrix untuk seluruh 11 konfigurasi.

## Menjalankan aplikasi

Gunakan Python 3.11 64-bit. Di Windows, jalankan `Jalankan_RiceVision.bat` atau gunakan PowerShell dari direktori proyek.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe smoke_test.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8531
```

Di Linux, gunakan perintah berikut.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8531
```

Buka [RiceVision di localhost](http://127.0.0.1:8531). Alternatif dengan Docker pada x86-64, jalankan `docker compose up --build`. Image Docker memasang PyTorch CPU dan menyertakan checkpoint CNN yang ada di folder `models/` saat build.

## Mencoba demo

1. Mulai dengan E7. Bandingkan dengan E4 untuk melihat pengaruh bilateral filter dan CLAHE pada kombinasi HSV dan HOG. Nilai tertinggi dari delapan *decision score* menentukan prediksi SVM.
2. Ubah **Tampilan citra** untuk melihat perubahan RMS Contrast, Entropy, Sobel Gradient, SSIM, histogram HSV, dan HOG. Prediksi selalu memakai preprocessing sesuai konfigurasi model.
3. Unduh hasil analisis untuk memperoleh lima PNG, dua CSV fitur, dan satu JSON. Unggahan dibatasi hingga 8 MB dan 12 megapiksel.
4. Di tab **Eksperimen**, bandingkan baris NOR dan kolom SD untuk E9 dan E11. Dari 2.000 sampel normal, masing-masing model memprediksi 15 dan 44 sebagai berkecambah.

## Eksperimen dan hasil

GrainSet Rice v3 memiliki 30.962 entri pada pembagian resmi yang digunakan di sini. Sebanyak 24.767 entri digunakan untuk pelatihan, 3.095 untuk validasi, dan 3.100 untuk pengujian. Seluruh eksperimen menggunakan seed 42.

| ID | Model dan fitur | Preprocessing sesuai urutan ID |
| --- | --- | --- |
| E1–E3 | Linear SVM dengan histogram BGR, histogram HSV, atau HOG | Citra asli |
| E4–E7 | Linear SVM dengan HSV + HOG | Asli, bilateral, CLAHE, bilateral lalu CLAHE |
| E8–E11 | ConvNeXt V2 Atto dengan RGB | Asli, bilateral, CLAHE, bilateral lalu CLAHE |

| Konfigurasi | Validation Macro F1 | Test Accuracy | Test Macro F1 |
| --- | ---: | ---: | ---: |
| E7 · SVM, bilateral + CLAHE | **89,45%** | 92,10% | 86,47% |
| E9 · ConvNeXt V2 Atto, bilateral | 98,60% | **98,26%** | **96,84%** |
| E11 · ConvNeXt V2 Atto, bilateral + CLAHE | **98,96%** | 97,58% | 96,37% |

E7 dan E11 terpilih berdasarkan Macro F1 validasi tertinggi dalam masing-masing keluarga model. Pada data uji, E9 mencatat Macro F1 tertinggi. Delapan contoh galeri sengaja dipilih dari citra yang dikenali dengan benar oleh E7, E9, dan E11. Gunakan hasil seluruh data uji untuk menilai kinerja model.

## Mereproduksi pelatihan

1. Buka [notebook penelitian](notebooks/RiceVision_GrainSet.ipynb) di Google Colab. GPU disarankan untuk fine-tuning.
2. Unduh [rice.zip](https://figshare.com/ndownloader/files/40734476) dari [GrainSet Rice v3](https://doi.org/10.6084/m9.figshare.22987292.v3). Simpan tanpa ekstraksi di `My Drive/RiceVision/rice.zip`. Notebook mengambil [daftar pembagian resmi](https://github.com/hellodfan/GrainSet/blob/master/datasets/datalist.zip) secara otomatis. Jika perlu, simpan `datalist.zip` di samping `rice.zip`.
3. Jalankan sel secara berurutan. Gunakan direktori kerja pribadi dan hanya muat checkpoint yang Anda buat sendiri. Hasil tersimpan di `My Drive/RiceVision/results/<run_id>/`. Evaluasi mengekspor parameter SVM ke `models/E1.npz` hingga `models/E7.npz`. Arsip `paper_results.zip` berisi hasil penelitian.
4. [metrics.json](metrics.json) menyimpan ringkasan eksperimen asli. Pelatihan ulang tidak mengganti isi tab Eksperimen secara otomatis. Versi pustaka dan perangkat dapat memengaruhi hasil.

### Mengaktifkan ConvNeXt V2 Atto secara lokal

Salin satu atau beberapa file `E8_best.pt`, `E9_best.pt`, `E10_best.pt`, dan `E11_best.pt` dari folder `models/` hasil pelatihan ke folder `models/` proyek. Pertahankan tujuh file SVM. Di lingkungan virtual yang sama, pasang `requirements-cnn.txt` dengan pip dan mulai ulang aplikasi. Di Windows gunakan perintah berikut.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
.\.venv\Scripts\python.exe smoke_test.py
```

Dengan keempat checkpoint dan PyTorch CPU, aplikasi menawarkan 11 model dan membuka E11 secara default. Hanya muat file model tepercaya. Untuk Docker, lakukan build ulang setelah menambahkan checkpoint.

## Struktur kode dan data

- [app.py](app.py) dan [style.css](style.css) mengatur antarmuka dan ekspor analisis.
- [vision.py](vision.py) menangani validasi citra, preprocessing, ekstraksi fitur, dan inferensi CPU.
- [smoke_test.py](smoke_test.py) menguji pemrosesan citra, skor model, dan konsistensi metrik dengan confusion matrix.
- `models/` berisi parameter numerik SVM hasil eksperimen. File NPZ dibaca tanpa pickle.
- [samples/source.json](samples/source.json) mencatat lokasi asli delapan citra sesuai urutan nomor file.

## Sebelum membagikan perubahan

Simpan dataset lengkap, checkpoint CNN, arsip hasil, konfigurasi server, dan kredensial di luar Git. Bersihkan output notebook setelah menjalankan ulang. Tinjau `git status --short` dan `git diff --cached` sebelum commit. File yang sudah dilacak Git tetap dapat berubah meskipun kemudian ditambahkan ke `.gitignore`.

## Sumber

- L. Fan, [GrainSet Rice v3](https://doi.org/10.6084/m9.figshare.22987292.v3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Delapan PNG contoh berasal dari data uji. Aplikasi mengubah ukuran dan memfilter citra untuk pratinjau dan klasifikasi.
- Fan dkk., [artikel GrainSet](https://doi.org/10.1038/s41597-023-02660-8) dan [repositori GrainSet](https://github.com/hellodfan/GrainSet).
- Woo dkk., [ConvNeXt V2](https://arxiv.org/abs/2301.00808) dan [bobot awal timm](https://huggingface.co/timm/convnextv2_atto.fcmae_ft_in1k).
