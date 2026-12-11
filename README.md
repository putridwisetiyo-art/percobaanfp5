# 🫀 Health Data Analysis (Streamlit)

Dashboard Python dengan isi yang mengikuti output R kelompok, ditambah menu Kesesuaian Model (uji serentak, uji parsial, odds ratio) dan Kinerja & Perbandingan (matriks konfusi dengan evaluasi model, kurva ROC). Menu dipilih melalui dropdown di kanan atas.

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `app.py` | Kode aplikasi Streamlit |
| `heart.csv` | Data penyakit jantung (data mentah) |
| `o2Saturation.csv` | Data saturasi oksigen |
| `hasil_r.xlsx` | Pembagian data latih/uji, importance random forest, dan peluang random forest data uji dari R (`set.seed(123)`) |
| `requirements.txt` | Daftar pustaka Python |

Pembagian data dan hasil random forest diambil dari R karena generator bilangan acak R dan Python berbeda.
Regresi logistik dihitung ulang di Python dan hasilnya sama persis dengan `glm()` di R.

## Menjalankan di laptop
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy
Unggah kelima berkas ke repositori GitHub (langsung di halaman utama, nama berkas tidak boleh berubah),
lalu buat aplikasi di https://share.streamlit.io dengan Main file path `app.py`.
