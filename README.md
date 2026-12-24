# RiceVision

Aplikasi Streamlit untuk mengklasifikasikan mutu butir beras ke dalam delapan kelas. Pilih citra contoh atau unggah foto untuk melihat prediksi, membandingkan hasil bilateral filter dan CLAHE, serta melihat fitur HSV dan HOG.

## Menjalankan aplikasi

Gunakan Python 3.11. Di Windows, klik dua kali `Jalankan_RiceVision.bat`. Untuk menjalankan lewat terminal, gunakan perintah berikut dari folder proyek.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Eksperimen

[Notebook pelatihan](notebooks/RiceVision_GrainSet.ipynb) membandingkan Linear SVM dan ConvNeXt V2 Atto. Tab **Eksperimen** menampilkan hasil 11 konfigurasi.

Tujuh model SVM siap digunakan. Untuk mengaktifkan ConvNeXt V2 Atto, instal dependensi dari `requirements-cnn.txt`, salin checkpoint `E8_best.pt` hingga `E11_best.pt` ke folder `models/`, lalu mulai ulang aplikasi.

Citra contoh berasal dari [GrainSet Rice v3](https://doi.org/10.6084/m9.figshare.22987292.v3) karya L. Fan ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Aplikasi mengubah ukuran dan memfilter citra untuk analisis.
