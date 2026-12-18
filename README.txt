Textplora 1.22

Cara menjalankan:
    python run_textplora.py
atau
    python -m textplora        (dari folder ini)

Pemasangan: lihat PANDUAN_INSTALASI.txt (pustaka: requirements.txt).
Lisensi dan cara mengutip: LISENSI_DAN_KUTIPAN.txt. Privasi dan koneksi internet: PRIVASI.txt.

Letakkan icon.ico dan logo.png (jika ada) di folder ini, di samping run_textplora.py.

Isi folder textplora/:
    core.py          log, galat, path dan konstanta
    text.py          satuan analisis, tabel, stopword, statistik teks
    sentiment.py     aturan InSet, skor, leksikon kustom, label Flair, ringkasan sentimen
    reports.py       laporan HTML, ekspor CSV, panel hasil
    downloads.py     status unduhan model
    threads.py       thread latar belakang (berkas, sentimen, topik, word cloud, ringkasan)
    dialogs.py       dialog aturan InSet, pilihan kolom, dialog informasi
    topics_tab.py    tab Topics & Keywords
    infotext.py      teks jendela About dan Info (sentimen, topik, kata kunci), HTML biasa
    validation.py    perhitungan validasi terhadap koding manual (akurasi, F1, kappa, McNemar)
    validation_tab.py tab Validation
    services.py      pengelola thread, cache, tombol, peringatan
    main_window.py   jendela utama
    app.py           titik masuk program

Bahasa antarmuka: pilih English atau Bahasa Indonesia di bar bawah; berlaku setelah program dibuka kembali.
Teks terjemahan ada di textplora/i18n_id.py dan textplora/infotext_id.py.

Untuk membuat installer Windows/macOS: lihat packaging/PANDUAN_BUILD.txt. Uji build: Textplora --selftest.
