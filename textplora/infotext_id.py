"""Teks jendela Tentang dan Info dalam bahasa Indonesia (HTML biasa, agar mudah dibaca dan disunting)"""

PRE = "background-color:#f4f4f4; color:black; padding:8px;"

ABOUT_HTML = """
<html>
<body style="font-family: Arial, sans-serif; padding: 10px;">
<div style="text-align:center">
<img src="{logo_path}" width="100" height="100" alt="Logo Textplora">
<h2>Textplora</h2>
<p><b>Versi:</b> {version}</p>
<p>&copy; 2025 M. Adib Zata Ilmam</p>
</div>
<hr>
<p>Textplora (sebelumnya WCGen) adalah aplikasi desktop untuk menjelajahi teks: awan kata, statistik
teks, sentimen, topik, kata kunci, dan ringkasan, untuk teks berbahasa Inggris dan Indonesia.</p>
<p>Teks diproses di komputer Anda sendiri. Hasilnya adalah alat bantu membaca dan menganalisis, bukan
temuan itu sendiri: bandingkan dengan pengodean Anda sendiri di tab <b>Validasi</b>, dan laporkan
metode serta pengaturan yang tercetak pada setiap laporan.</p>
<hr>
<p><b>Metode</b></p>
<ul>
<li>Sentimen: VADER (Hutto &amp; Gilbert, 2014), TextBlob, Flair (Akbik dkk., 2019), leksikon InSet
(Koto &amp; Rahmaningtyas, 2017), IndoRoBERTa (Wongso, 2023).</li>
<li>Topik: LDA dan NMF (scikit-learn). Kata kunci: TF-IDF, YAKE, RAKE. Ringkasan: LSA (sumy).</li>
<li>Validasi: akurasi, presisi, recall, F1, kappa Cohen, uji McNemar.</li>
</ul>
<p><b>Pustaka utama:</b> PySide6, matplotlib, wordcloud, scikit-learn, NLTK, pandas, PyTorch,
transformers, Flair, vaderSentiment, TextBlob, sumy, YAKE, rake-nltk, Pillow.</p>
<p>Setiap mode memiliki tombol <b>Info</b> yang menjelaskan cara kerja dan keterbatasannya.
Rujukan, lisensi komponen, dan catatan privasi ada di file LISENSI_DAN_KUTIPAN.txt dan PRIVASI.txt
di folder program.</p>
<p><b>Membaca hasil:</b> setiap hasil adalah perkiraan otomatis. Tiap laporan diakhiri catatan validitas; lihat juga tombol Info dan tab Validation.</p>
<hr>
<div style="text-align:center">
<p><b>Repositori GitHub:</b><br>
<a href="https://github.com/zatailm/wcloudgui">https://github.com/zatailm/wcloudgui</a></p>
<p><b>Lisensi:</b> perangkat lunak bebas berlisensi GNU General Public License v3 (GPLv3), tanpa jaminan.<br>
<a href="https://www.gnu.org/licenses/gpl-3.0.html">GNU GPLv3</a> &middot; teks lengkap pada berkas LICENSE</p>
</div>
</body>
</html>
"""

SENTIMENT_INFO_HTML = f"""
<h2>Mode analisis sentimen</h2>
<p>Tidak ada mode yang terbaik untuk semua teks. Setiap mode dibuat untuk jenis teks tertentu dan memiliki
batas yang diketahui. Label adalah saran dari sebuah metode, bukan fakta tentang teks: kodekan sampel
secara manual dan bandingkan lewat tab <b>Validasi</b> sebelum mengandalkan suatu mode.</p>

<h3>Bagaimana label ditentukan</h3>
<table border="1" cellspacing="0" cellpadding="4">
<tr><th>Mode</th><th>Skor</th><th>Label</th></tr>
<tr><td>TextBlob</td><td>polaritas, -1 sampai 1</td><td>positif pada +t ke atas, negatif pada -t ke bawah, selain itu
netral. t adalah <b>Ambang netral</b> (bawaan 0,1, pilihan Textplora).</td></tr>
<tr><td>VADER</td><td>compound, -1 sampai 1</td><td>aturan sama; bawaan t = 0,05, nilai yang disarankan
penulis VADER.</td></tr>
<tr><td>Flair</td><td>keyakinan model</td><td>label dari model sendiri; tanpa ambang netral.</td></tr>
<tr><td>InSet</td><td>jumlah bobot kata dibagi 5 kali banyaknya kata yang cocok, -1 sampai 1</td>
<td>positif di atas +b, negatif di bawah -b; b adalah <b>Rentang netral</b> pada Aturan InSet. Pada bawaan
b = 0, kalimat netral hanya bila jumlah bobotnya tepat nol atau tidak ada kata yang cocok.</td></tr>
<tr><td>IndoRoBERTa</td><td>skor keyakinan model (negatif untuk label negatif, 0 untuk netral)</td>
<td>label dari model sendiri.</td></tr>
</table>
<p>Ambang dan aturan yang Anda ubah dicatat dalam laporan dan tabel ekspor.</p>

<h2>Teks berbahasa Inggris</h2>
<p>TextBlob, VADER, dan Flair hanya membaca <b>bahasa Inggris</b>. Teks tidak diterjemahkan dan tidak
dikirim ke mana pun; bahasa lain ditolak.</p>

<h3>TextBlob</h3>
<p>Metode daftar kata (penganalisis pustaka Pattern): daftar kata kecil, berpusat pada kata sifat dan
kata keterangan, masing-masing dengan polaritas -1 sampai 1; polaritas sebuah teks diturunkan dari kata
berdaftar yang dikandungnya. Metode ini juga memberi skor subjektivitas dari 0 (objektif) sampai 1
(subjektif). Cepat dan mudah ditelusuri. Kata di luar daftar tidak dihitung, konteks dan sarkasme tidak
dipahami, dan hasil untuk teks panjang cenderung mendekati nol.</p>

<h3>VADER</h3>
<p>Daftar kata ditambah aturan, dibuat dan diuji penulisnya pada teks media sosial (Hutto &amp; Gilbert,
2014). Aturannya mencakup tanda baca, huruf kapital, penguat, negasi, dan kata "but". Skor compound
merangkum seluruh teks. Hanya bahasa Inggris; pada dokumen panjang skor compound cenderung mendekati -1
atau 1, jadi baca juga sebaran kalimatnya.</p>

<h3>Flair</h3>
<p>Pengklasifikasi saraf. Model Inggris bawaan (embedding DistilBERT, dilatih pada campuran korpus,
terutama ulasan film dan produk, menurut dokumentasi Flair) memberi salah satu dari dua label, positif
atau negatif, dengan tingkat keyakinan, sehingga tidak ada kelas netral. Textplora menerapkannya pada
<b>seluruh teks sebagai satu unit</b>. Perlu unduhan sekali sekitar 253 MB serta memori dan waktu lebih
banyak daripada metode daftar kata. Model saraf membaca konteks lebih baik daripada daftar kata, tetapi
seberapa cocok dengan teks Anda perlu diperiksa, bukan diasumsikan.</p>

<h2>Teks berbahasa Indonesia</h2>
<p>Kedua mode menilai tiap kalimat secara terpisah. Teks berbahasa Indonesia harus diatur sebagai Bahasa
Teks di tab Data.</p>

<h3>Indonesia (Leksikon InSet)</h3>
<p>Metode daftar kata dengan bobot -5 sampai +5 (Koto &amp; Rahmaningtyas, 2017), dibuat untuk teks
microblog berbahasa Indonesia. Cepat dan dapat ditelusuri: laporan menunjukkan kata mana yang dihitung.
Leksikon ini juga memberi bobot pada kata umum seperti "saya" atau "yang", sehingga kalimat faktual
biasa bisa menjadi positif atau negatif. Konteks dan sarkasme tidak dipahami. Leksikon diunduh sekali
(kurang dari 1 MB) dari repositori penulisnya.</p>
<p>Kata negasi, negasi lunak, kata kontras, kata yang diabaikan, pengalinya, dan rentang netral adalah
<b>heuristik Textplora sendiri</b>, bukan bagian dari InSet. Ubah lewat <b>Aturan InSet</b>; laporan
menyebutkan apakah nilai bawaan dipakai.</p>

<h3>Indonesia (IndoRoBERTa)</h3>
<p>Model bahasa (w11wo/indonesian-roberta-base-sentiment-classifier) yang fine-tuned dari RoBERTa
bahasa Indonesia pada SmSA, kumpulan komentar dan ulasan berbahasa Indonesia. Memberi label positif,
netral, atau negatif dengan tingkat keyakinan, dan membaca konteks lebih baik daripada daftar kata.
Penulisnya melaporkan akurasi 94,4% (macro-F1 92,4%) pada bagian evaluasi SmSA; itu jenis teks yang
berbeda dari milik Anda, jadi periksa pada teks Anda sendiri. Keyakinan bukan akurasi. Pelatihan pada
ulasan tidak menjamin kecocokan dengan dokumen formal atau kosakata khusus. Perlu unduhan sekali sekitar
500 MB; kalimat lebih dari 512 token dipotong.</p>

<h2>Leksikon dan model kustom</h2>
<p>Pada file leksikon, satu entri per baris, kata dan nilainya dipisahkan tab atau spasi. Baris yang
diawali "# " adalah komentar, dan " # ..." setelah entri diabaikan.</p>
<h3>VADER (Leksikon Kustom)</h3>
<p>Entri Anda ditambahkan ke leksikon VADER dan menggantikan entri untuk kata yang sama. Nilai VADER
berkisar kira-kira -4 sampai +4. Baris yang bukan "kata angka" diabaikan.</p>
<pre style="{PRE}">
excellent   2.5
awful      -2.5
</pre>
<h3>TextBlob (Leksikon Kustom)</h3>
<p>Menggantikan daftar bawaan TextBlob. Selain nilai, sebuah kata dapat ditandai sebagai negasi atau
penguat; keduanya bekerja pada kata berikutnya. Jika ada nilai di luar -1 sampai 1, polaritas dibagi
dengan nilai mutlak terbesar, dan laporan mencatatnya.</p>
<pre style="{PRE}">
excellent   1.5
awful      -1.5
not        negation         # membalik kata berikutnya
very       intensifier:1.7  # mengalikan kata berikutnya
</pre>
<h3>Flair (Model Kustom)</h3>
<p>Pengklasifikasi teks Flair yang disimpan sebagai file <b>.pt</b> dan dapat dimuat oleh versi Flair
yang terpasang. Label bernama positive, negative, atau neutral (juga pos, neg, neu, positif, negatif,
netral) dikenali; label lain ditampilkan apa adanya. Model diterapkan pada seluruh teks.</p>
<h3>Cara membaca hasil dengan hati-hati</h3>
<ul>
<li>Label adalah perkiraan otomatis, bukan kebenaran. Ketepatannya bergantung pada jenis teks, bahasa, dan mode.</li>
<li>Mode leksikon (InSet, TextBlob, VADER) hanya melihat kata yang ada di kamusnya; konteks dan sindiran sebagian besar hilang. Mode model (IndoRoBERTa, Flair) belajar dari teks pelatihannya, sehingga teks formal seperti dokumen kebijakan atau transkrip wawancara bisa terbaca kurang baik dibandingkan komentar dan ulasan yang menjadi data pelatihannya.</li>
<li>VADER, TextBlob, dan Flair ditujukan untuk teks bahasa Inggris; InSet dan IndoRoBERTa untuk bahasa Indonesia.</li>
<li>Ambang dan rentang netral adalah pilihan, bukan fakta: mengubahnya mengubah hasil.</li>
<li>Sebelum melaporkan hasil, periksa sampelnya dengan membaca teksnya, atau bandingkan dengan koding manual Anda di tab Validation. Jangan memakai label untuk menilai individu.</li>
</ul>
"""

TOPIC_INFO_HTML = """
<h2>Pemodelan topik</h2>
<p>Pemodelan topik mencari kelompok kata yang cenderung muncul bersama. Kelompok itu adalah pola
statistik dalam teks <i>ini</i>. Bukan kategori yang ada di dunia, dan Textplora tidak menamainya: Anda
membaca kata utama dan kalimat contohnya lalu memutuskan apa, jika ada, arti tiap topik.</p>

<h3>Apa yang dianalisis</h3>
<ul>
<li>Setiap kalimat (atau setiap baris, bila "Satu baris = satu unit" aktif) adalah satu dokumen. Unit
yang sangat pendek memberi sedikit bahan bagi metode ini.</li>
<li>Kata diubah ke huruf kecil; stopword dibuang (daftar NLTK untuk Bahasa Teks, ditambah stopword yang
Anda masukkan di tab Data). Kata <b>tidak</b> dikembalikan ke bentuk dasar, jadi "membaca" dan "dibaca"
dihitung sebagai kata berbeda.</li>
<li>Hanya 1.000 kata yang paling sering muncul yang dipertahankan. Laporan mencantumkan ukuran
kosakata.</li>
</ul>

<h3>Metode</h3>
<p><b>LDA</b> (Blei dkk., 2003): model probabilistik pada jumlah kata. Setiap topik adalah sebaran
atas kata. Pembelajaran daring, 20 putaran.</p>
<p><b>NMF</b> (Lee &amp; Seung, 1999): memfaktorkan matriks TF-IDF menjadi topik dan bobot. Hingga 500
iterasi. Jumlah topik tidak boleh melebihi jumlah unit atau kata.</p>
<p>Tidak ada metode yang lebih baik secara umum; pada teks yang sama keduanya sering memberi topik
berbeda. Membandingkan keduanya bermanfaat. Seed acak ditetapkan (42) dan dicetak, sehingga satu
proses dapat diulang.</p>

<h3>Jumlah topik</h3>
<p>Tidak ada pilihan otomatis. Coba beberapa nilai dan bandingkan seberapa mudah topiknya ditafsirkan
serta koherensinya. Jumlah kecil menghasilkan topik luas; jumlah besar memecahnya dan dapat
menghasilkan topik yang tidak bermakna.</p>

<h3>Membaca hasil</h3>
<ul>
<li><b>Kalimat / Proporsi:</b> sebuah kalimat dihitung pada topik dengan bobot tertinggi. Kalimat tanpa
kata yang dapat dipakai tidak ditempatkan.</li>
<li><b>Bobot kata:</b> bobot kata dalam topik.</li>
<li><b>Koherensi (UMass):</b> skor pada sepuluh kata utama; nilai yang lebih dekat ke nol berarti kata-kata
itu muncul bersama di lebih banyak kalimat. Dihitung pada teks yang sama dan hanya sebagai panduan.
Pakai untuk membandingkan pengaturan pada satu teks, bukan membandingkan antarteks, dan jangan anggap
sebagai bukti bahwa sebuah topik valid.</li>
</ul>
<p>Bila kalimat yang dapat dipakai kurang dari 100, laporan memperingatkan bahwa topiknya bersifat
eksploratif.</p>
<h3>Cara membaca hasil dengan hati-hati</h3>
<ul>
<li>Jumlah topik Anda yang menentukan, dan label topik adalah tafsiran Anda sendiri atas kata dan kalimatnya.</li>
<li>Model topik membutuhkan banyak dokumen; bila sedikit, anggap topiknya eksploratif. Hasil bisa berubah bila pengaturan atau stopword berubah, jadi bandingkan beberapa pengaturan.</li>
<li>Periksa tiap topik dengan membaca kalimat yang masuk ke dalamnya. Jangan memakai hasil ini untuk menilai individu.</li>
</ul>
"""

KEYWORD_INFO_HTML = """
<h2>Ekstraksi kata kunci</h2>
<p>Ketiga metode menjawab pertanyaan yang sedikit berbeda, sehingga daftarnya berbeda dan skornya tidak
dapat saling dibandingkan. Pilih menurut kebutuhan Anda, dan periksa daftarnya terhadap teks.</p>

<h3>TF-IDF</h3>
<p>Setiap kalimat (atau baris) adalah satu dokumen. Skor sebuah kata adalah rerata bobot TF-IDF-nya pada
seluruh kalimat; makin tinggi makin menonjol. Hanya kata tunggal, tanpa stemming, stopword dibuang. Kata
yang muncul di sedikit kalimat mendapat bobot lebih besar, jadi kata yang berulang di banyak kalimat
diturunkan bobotnya: metode ini meranking kata yang menonjol antarkalimat, bukan sekadar yang paling
sering.</p>

<h3>YAKE</h3>
<p>Yet Another Keyword Extractor (Campos dkk., 2020). Tanpa pengawasan dan berbasis satu teks: memakai
letak kata, frekuensi, sebarannya pada kalimat, dan kata-kata di sekitarnya. Frasa hingga dua kata;
bahasanya mengikuti Bahasa Teks. <b>Skor lebih rendah berarti kata kunci lebih relevan.</b></p>

<h3>RAKE</h3>
<p>Rapid Automatic Keyword Extraction (Rose dkk., 2010). Memecah teks pada stopword dan tanda baca lalu
menilai setiap frasa kandidat dengan derajat kata-katanya dibagi frekuensinya. Cenderung menyukai frasa
panjang, dan hasilnya sangat bergantung pada daftar stopword. Skor lebih tinggi berperingkat lebih
tinggi.</p>

<h3>Catatan</h3>
<ul>
<li>Stopword berasal dari daftar NLTK untuk Bahasa Teks ditambah stopword yang Anda masukkan di tab Data.
Tambahkan kata yang sering muncul pada materi Anda tetapi tidak bermakna bagi pertanyaan Anda.</li>
<li>"Kemunculan" dan "Kalimat" menghitung kecocokan persis kata kunci; bentuk berimbuhan tidak
dihitung.</li>
<li>Kata kunci adalah pintu masuk ke teks, bukan ringkasannya. Baca kalimat contohnya.</li>
</ul>
<h3>Cara membaca hasil dengan hati-hati</h3>
<ul>
<li>Metode kata kunci adalah statistik tentang kata dan seberapa sering muncul, bukan pemahaman makna.</li>
<li>Metode yang berbeda memberi daftar yang berbeda, dan pilihan stopword ikut mengubahnya. Periksa daftar terhadap teksnya dan laporkan metode serta pengaturannya.</li>
</ul>
"""

MODE_HINTS = {
    "TextBlob": "Metode daftar kata. Hanya teks berbahasa Inggris.",
    "TextBlob (Custom Lexicon)": "Daftar kata Anda menggantikan milik TextBlob. Muat dulu (format ada di Info). Hanya bahasa Inggris.",
    "VADER": "Daftar kata dengan aturan, dibuat untuk teks media sosial. Hanya teks berbahasa Inggris.",
    "VADER (Custom Lexicon)": "Entri Anda ditambahkan ke leksikon VADER. Muat dulu (format ada di Info). Hanya bahasa Inggris.",
    "Flair": "Model saraf pada seluruh teks. Hanya bahasa Inggris. Unduhan sekali sekitar 253 MB.",
    "Flair (Custom Model)": "Pengklasifikasi Flair buatan Anda (file .pt). Muat dulu. Diterapkan pada seluruh teks.",
    "Indonesia (InSet Lexicon)": "Metode daftar kata untuk teks Indonesia. Aturan dapat diubah di Aturan InSet. Unduhan sekali kurang dari 1 MB.",
    "Indonesia (IndoRoBERTa)": "Model bahasa untuk teks Indonesia. Unduhan sekali sekitar 500 MB.",
}
