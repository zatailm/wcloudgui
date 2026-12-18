# Textplora

Aplikasi desktop gratis untuk menganalisis teks: **word cloud, sentimen, topik, kata kunci, ringkasan**, dan **validasi hasil terhadap koding manual**. Berjalan di Windows dan macOS, dalam **bahasa Indonesia** dan **English**. Tanpa akun, tanpa iklan, dan teks Anda diproses di komputer Anda sendiri.

Dibuat untuk peneliti, dosen, dan mahasiswa ilmu sosial yang tidak perlu bisa memrogram.

> English summary at the bottom of this page.

---

## Unduh dan pasang

Unduh installer terbaru di halaman **[Releases](https://github.com/zatailm/wcloudgui/releases)**.

| Sistem | Berkas | Cara memasang |
|---|---|---|
| Windows 10/11 | `Textplora-…-Setup-Windows.exe` | Jalankan berkas, ikuti langkahnya |
| Mac dengan chip Intel | `Textplora-…-macOS-intel.dmg` | Buka berkas, seret Textplora ke folder Applications |
| Mac dengan chip Apple (M1, M2, dan seterusnya) | `Textplora-…-macOS-apple-silicon.dmg` | Sama seperti di atas |

Tidak perlu memasang Python atau perangkat lunak lain. Untuk mengetahui chip Mac Anda: menu Apple → **Tentang Mac Ini** (About This Mac).

### Peringatan keamanan saat pertama dibuka

Installer **belum ditandatangani secara digital** (tanda tangan berbayar). Karena itu Windows dan macOS menampilkan peringatan pada pembukaan pertama. Ini wajar dan tidak berarti berkasnya berbahaya. Pastikan Anda mengunduhnya dari halaman Releases di atas.

**Windows (SmartScreen):** pada layar biru "Windows protected your PC", klik **More info**, lalu **Run anyway**.

**macOS (Gatekeeper):**
1. Buka Textplora dari folder Applications. Jika muncul pesan bahwa aplikasi tidak dapat dibuka, klik **OK** atau **Done**.
2. Buka **Pengaturan Sistem → Privasi & Keamanan** (System Settings → Privacy & Security).
3. Gulir ke bawah sampai tampak keterangan tentang Textplora, lalu klik **Tetap Buka** (Open Anyway) dan konfirmasi.

Di macOS yang lebih lama, klik kanan pada Textplora lalu pilih **Open** biasanya sudah cukup.

---

## Yang bisa dilakukan

- **Membuka berkas:** `txt`, `pdf`, `docx`, `csv`, `xlsx`/`xls`. Untuk tabel, Anda memilih kolom teksnya. Satu berkas bisa juga ditarik ke jendela aplikasi.
- **Word cloud:** warna, font, bentuk (mask), dan stopword bisa diatur.
- **Sentimen**
  - Bahasa Inggris: TextBlob, VADER, Flair.
  - Bahasa Indonesia: leksikon InSet dan model IndoRoBERTa.
  - Semua asumsi (ambang netral, aturan negasi InSet, dan lainnya) bisa diubah di antarmuka, punya nilai bawaan, dapat dikembalikan ke awal, dan **dicantumkan di setiap laporan**, sehingga hasilnya dapat dilaporkan dan direplikasi.
- **Topik dan kata kunci:** LDA dan NMF untuk topik; YAKE, RAKE, dan TF-IDF untuk kata kunci.
- **Ringkasan** teks (LSA).
- **Validasi:** bandingkan label aplikasi dengan koding manual Anda. Menghasilkan akurasi (dengan selang kepercayaan), presisi/recall/F1 per kelas, macro-F1, kappa Cohen, matriks konfusi, dan uji McNemar untuk membandingkan dua mode.
- **Ekspor:** laporan HTML, CSV, dan Excel.
- **Bahasa antarmuka:** English atau Bahasa Indonesia (bar bawah; berlaku setelah aplikasi dibuka kembali).

Pelajari lebih lanjut cara kerja tiap mode lewat menu **About** dan tombol info di dalam aplikasi.

---

## Internet dan privasi

- Teks, berkas, dan hasil analisis **tidak dikirim ke server mana pun**.
- Beberapa fitur memerlukan **unduhan satu kali** (leksikon InSet, model IndoRoBERTa, model Flair, data NLTK). Aplikasi **meminta persetujuan Anda dulu** sebelum mengunduh. Setelah itu fitur tersebut bisa dipakai tanpa internet.
- Mode lain (misalnya VADER dan TextBlob) langsung bisa dipakai.

Rincian lengkap ada di [`PRIVASI.txt`](PRIVASI.txt).

---

## Mengutip

Sebutkan versi yang Anda pakai (tampil di judul jendela dan di setiap laporan). Format APA 7:

> Ilmam, M. A. Z. (2025). *Textplora* (Versi 1.21) [Perangkat lunak]. https://github.com/zatailm/wcloudgui

Setiap laporan Textplora mencantumkan metode, pengaturan, dan keterbatasannya. Sertakan informasi itu pada bagian metode tulisan Anda. Cara mengutip metode dan data yang dipakai ada di [`LISENSI_DAN_KUTIPAN.txt`](LISENSI_DAN_KUTIPAN.txt).

---

## Lisensi

Gratis untuk keperluan pribadi dan pendidikan, dengan lisensi [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Pustaka, leksikon, dan model pihak ketiga tetap tunduk pada lisensinya masing-masing; daftarnya ada di [`LISENSI_DAN_KUTIPAN.txt`](LISENSI_DAN_KUTIPAN.txt).

---

## Menjalankan dari kode sumber

Bagi yang ingin menjalankan atau mengembangkan sendiri (butuh Python 3.12):

```bash
pip install -r requirements.txt
python run_textplora.py
```

Panduan lebih rinci: [`PANDUAN_INSTALASI.txt`](PANDUAN_INSTALASI.txt). Cara membuat installer sendiri: [`packaging/PANDUAN_BUILD.txt`](packaging/PANDUAN_BUILD.txt).

---

## English summary

**Textplora** is a free desktop application for text analysis: word clouds, sentiment (TextBlob, VADER, Flair for English; the InSet lexicon and IndoRoBERTa for Indonesian), topics (LDA, NMF), keywords (YAKE, RAKE, TF-IDF), summaries, and a validation tab that compares the app's labels with your own manual coding (accuracy, F1, Cohen's kappa, McNemar test). Assumptions such as neutral thresholds and negation rules are editable, have defaults, and are disclosed in every report. Reports export to HTML, CSV, and Excel. The interface is available in English and Indonesian.

Installers for Windows and macOS (Intel and Apple Silicon) are on the [Releases](https://github.com/zatailm/wcloudgui/releases) page; no Python installation is needed. The builds are unsigned, so Windows SmartScreen and macOS Gatekeeper show a warning on first launch (see above). Your text is processed locally; optional models and lexicons are downloaded once, after you confirm. Free for personal and educational use under CC BY-NC 4.0.
