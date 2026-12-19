# Textplora

[![DOI WCGen 1.5](https://zenodo.org/badge/937892074.svg)](https://doi.org/10.5281/zenodo.14916874)
![Versi](https://img.shields.io/badge/versi-1.22-blue)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-lightgrey)
![Lisensi](https://img.shields.io/badge/lisensi-GPLv3-green)
![GUI](https://img.shields.io/badge/GUI-PySide6-yellow)

Aplikasi desktop gratis untuk menganalisis teks: **word cloud, sentimen, topik, kata kunci, ringkasan**, dan **validasi hasil terhadap koding manual**. Berjalan di Windows dan macOS, dalam **bahasa Indonesia** dan **English**. Tanpa akun, tanpa iklan, dan teks Anda diproses di komputer Anda sendiri.

Dibuat untuk peneliti, dosen, dan mahasiswa ilmu sosial yang tidak perlu bisa memrogram.

Sebelumnya dikenal sebagai **WCGen** (WordCloud Generator). Textplora adalah kelanjutannya, dengan analisis sentimen, topik, kata kunci, dan validasi.

> English summary at the bottom of this page.

> [!IMPORTANT]
> **Alat eksplorasi dan pembelajaran, bukan mesin penjawab.** Hasilnya adalah perkiraan otomatis yang perlu Anda periksa sendiri. Lihat [untuk apa Textplora](#untuk-apa-textplora) sebelum memakainya.

<p align="center">
  <img src="res/01-awan-kata.png" alt="Awan kata dan tab-tab Textplora" width="860">
  <br>
  <sub>Awan kata dari teks contoh fiktif. Semua tangkapan layar di halaman ini hanya ilustrasi.</sub>
</p>

---

## Untuk apa Textplora?

Textplora adalah **alat eksplorasi dan pembelajaran dengan pemeriksaan bawaan**. Ia membantu Anda menjelajahi kumpulan teks, bukan menjawab pertanyaan penelitian untuk Anda.

> [!TIP]
> **Berguna untuk**
>
> - **Belajar metode.** Ubah ambang, aturan negasi, atau jumlah topik, lalu lihat sendiri bagaimana hasilnya berubah. Cocok untuk kelas metode penelitian dan praktikum.
> - **Penjelajahan awal.** Dari ratusan atau ribuan teks (aduan, komentar, jawaban terbuka kuesioner, transkrip wawancara, ulasan pelanggan), temukan di mana sebaiknya Anda membaca lebih dekat.
> - **Laporan metode yang bisa dikutip.** Setiap laporan mencatat versi, metode, dan pengaturan, sehingga analisisnya dapat dilaporkan dan diulang.
> - **Memeriksa hasil otomatis** terhadap koding manual Anda di tab Validation.
> - **Bekerja tanpa kode.** Tidak perlu memrogram, dan teks Anda tetap di komputer Anda.

> [!WARNING]
> **Bukan untuk**
>
> - Menyimpulkan sesuatu seperti "sentimen publik 70% negatif" lalu mengutipnya tanpa memeriksa sampelnya.
> - Menggantikan pembacaan dan analisis oleh peneliti.
> - Menilai individu.

Semua hasil adalah perkiraan otomatis. Rinciannya ada di bagian [Memahami hasil dan batasannya](#memahami-hasil-dan-batasannya).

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
- **Statistik Awan Kata:** tombol di tab word cloud yang membuka tabel frekuensi kata (peringkat, jumlah, persentase, ukuran relatif), pasangan kata, istilah yang tidak muat di awan, dan ringkasan sebaran. Bisa diekspor ke CSV/Excel.
- **Penyederhanaan kata (teks Indonesia, opsional):** melepas klitik *-nya, -ku, -mu, -lah, -kah, -pun* atau stemming Sastrawi. Bawaannya *tidak aktif*; daftar pengecualian bisa diubah dan pilihan dicatat di setiap laporan. Stemming bisa salah memotong (mis. *pemerintah* menjadi *perintah*), jadi periksa hasilnya.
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

## Tampilan aplikasi

Semua gambar memakai **teks contoh fiktif** ([`contoh/`](contoh/)). Hasilnya hanya ilustrasi cara kerja aplikasi, bukan bukti akurasi.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="res/00-tampilan-awal.png" alt="Tampilan awal setelah teks dimuat">
      <br><b>1. Muat teks.</b> Pilih bahasa, buka file atau tarik ke jendela.
    </td>
    <td width="50%" valign="top">
      <img src="res/03-sentimen.png" alt="Hasil analisis sentimen">
      <br><b>2. Sentimen.</b> Pilih model, lihat jumlah dan contoh kalimat per label.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="res/04-topik.png" alt="Topik dan kata kunci">
      <br><b>3. Topik dan kata kunci.</b> Jelajahi tema yang muncul di teks.
    </td>
    <td width="50%" valign="top">
      <img src="res/05-validasi.png" alt="Tab validasi">
      <br><b>4. Validasi.</b> Bandingkan label aplikasi dengan koding manual Anda.
    </td>
  </tr>
</table>

<details>
<summary><b>Laporan dengan catatan validitas</b> (klik untuk membuka)</summary>
<br>
<p align="center">
  <img src="res/06-laporan.png" alt="Laporan HTML dengan catatan validitas" width="760">
</p>
Setiap laporan mencatat pengaturan yang dipakai dan menyertakan catatan tentang batas validitas hasilnya.
</details>

## Memahami hasil dan batasannya

Semua hasil Textplora adalah **perkiraan otomatis**, bukan kebenaran. Ketepatannya bergantung pada jenis teks, bahasa, dan metode yang dipilih. Beberapa hal yang perlu diingat:

- **Sentimen:** mode berbasis leksikon (InSet, TextBlob, VADER) hanya melihat kata yang ada di kamusnya, sehingga konteks dan sindiran sebagian besar hilang. Mode berbasis model (IndoRoBERTa, Flair) belajar dari teks pelatihannya, sehingga teks formal seperti dokumen kebijakan atau transkrip wawancara bisa terbaca kurang baik dibandingkan komentar dan ulasan. VADER, TextBlob, dan Flair ditujukan untuk bahasa Inggris. Ambang dan rentang netral adalah pilihan, bukan fakta.
- **Topik:** jumlah topik Anda yang menentukan, label topik adalah tafsiran manusia, dan model topik membutuhkan cukup banyak dokumen.
- **Kata kunci dan word cloud:** statistik tentang kata dan seberapa sering muncul, bukan pemahaman makna. Hasilnya sangat dipengaruhi daftar stopword.
- **Ringkasan:** memilih kalimat yang sudah ada dan bisa melewatkan hal penting.

Sebelum hasil dipakai dalam tulisan atau keputusan, periksa sampelnya dengan membaca teksnya sendiri atau bandingkan dengan koding manual Anda di tab **Validation**. Cantumkan versi, metode, dan pengaturan yang tertera pada setiap laporan, dan jangan menggunakan hasil untuk menilai individu. Setiap laporan diakhiri **catatan validitas**, dan tombol **Info** di tiap mode menjelaskan lebih lanjut.

Bagi yang mengumpulkan teks dari media sosial atau sumber lain: perhatikan izin, ketentuan platform, dan data pribadi.

---

## Internet dan privasi

- Teks, berkas, dan hasil analisis **tidak dikirim ke server mana pun**.
- Beberapa fitur memerlukan **unduhan satu kali** (leksikon InSet, model IndoRoBERTa, model Flair, data NLTK). Aplikasi **meminta persetujuan Anda dulu** sebelum mengunduh. Setelah itu fitur tersebut bisa dipakai tanpa internet.
- Mode lain (misalnya VADER dan TextBlob) langsung bisa dipakai.

Rincian lengkap ada di [`PRIVASI.txt`](PRIVASI.txt).

---

## Mengutip

Sebutkan versi yang Anda pakai (tampil di judul jendela dan di setiap laporan). Format APA 7:

> Ilmam, M. A. Z. (2025). *Textplora* (Versi 1.22) [Perangkat lunak]. https://github.com/zatailm/wcloudgui

Versi lama (WCGen 1.5) memiliki DOI tersendiri: [10.5281/zenodo.14916874](https://doi.org/10.5281/zenodo.14916874).

Setiap laporan Textplora mencantumkan metode, pengaturan, dan keterbatasannya. Sertakan informasi itu pada bagian metode tulisan Anda. Cara mengutip metode dan data yang dipakai ada di [`LISENSI_DAN_KUTIPAN.txt`](LISENSI_DAN_KUTIPAN.txt).

---

## Lisensi

Textplora adalah perangkat lunak bebas di bawah [GNU General Public License v3 (GPLv3)](https://www.gnu.org/licenses/gpl-3.0.html); teks lengkapnya ada di [`LICENSE`](LICENSE). Anda boleh memakai, mempelajari, menyalin, dan mengubahnya, termasuk untuk penelitian dan pengajaran. Jika Anda membagikan Textplora atau hasil modifikasinya, lisensinya tetap GPLv3 dan kode sumbernya harus tersedia. Tanpa jaminan apa pun.

Hasil analisis Anda (laporan, grafik, tabel) bebas dipakai dalam tulisan Anda. Mohon kutip Textplora (lihat di atas). Pustaka, leksikon, dan model pihak ketiga tetap tunduk pada lisensinya masing-masing; daftarnya ada di [`LISENSI_DAN_KUTIPAN.txt`](LISENSI_DAN_KUTIPAN.txt).

---

## Berkontribusi

Laporan galat dan usulan fitur sangat diterima lewat [Issues](https://github.com/zatailm/wcloudgui/issues). Anda juga bisa membuat fork dan mengirim Pull Request. Saat melaporkan galat, sertakan versi Textplora dan, jika ada, isi berkas log di `~/.textplora/logs/textplora.log` (folder `.textplora` ada di folder pengguna Anda). Hapus teks pribadi dari log sebelum membagikannya.

## Kontak

Email: inizata@gmail.com. GitHub: [zatailm/wcloudgui](https://github.com/zatailm/wcloudgui).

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

**Textplora** is an exploration and learning tool with built-in checks, not an answer machine. It is a free desktop application for text analysis: word clouds, sentiment (TextBlob, VADER, Flair for English; the InSet lexicon and IndoRoBERTa for Indonesian), topics (LDA, NMF), keywords (YAKE, RAKE, TF-IDF), summaries, and a validation tab that compares the app's labels with your own manual coding (accuracy, F1, Cohen's kappa, McNemar test). Assumptions such as neutral thresholds and negation rules are editable, have defaults, and are disclosed in every report. Reports export to HTML, CSV, and Excel. The interface is available in English and Indonesian.

Installers for Windows and macOS (Intel and Apple Silicon) are on the [Releases](https://github.com/zatailm/wcloudgui/releases) page; no Python installation is needed. The builds are unsigned, so Windows SmartScreen and macOS Gatekeeper show a warning on first launch (see above). Every result is an automatic estimate: each report ends with a validity note, and the Info buttons and the Validation tab help you check results before reporting them. Your text is processed locally; optional models and lexicons are downloaded once, after you confirm. Free software under the GNU General Public License v3 (GPLv3).
