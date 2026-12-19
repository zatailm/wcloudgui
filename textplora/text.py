"""Text handling without any interface: units of analysis, tables, stopwords, statistics"""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from .core import logger
from .i18n import tr


def read_lexicon(path):
    """Read (word, value) pairs separated by tabs or spaces; '#' starts a comment."""
    entries = []
    with open(path, "r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("# "):
                continue
            line = re.split(r"\s+#(?:\s|$)", line)[0]
            if "\t" in line:
                parts = [p.strip() for p in line.split("\t") if p.strip()]
            else:
                parts = line.rsplit(None, 1)
            if len(parts) >= 2:
                entries.append((parts[0], parts[1]))
    return entries

def tokenize_words(text):
    """Words without surrounding punctuation"""
    return re.findall(r"\w+(?:[-'\u2019]\w+)*", text.lower())

# Satuan analisis: kalimat (bawaan) atau satu baris/sel = satu satuan (jawaban survei, komentar).
LINE_UNITS = False

ABBREVIATION_END = re.compile(
    r"(?:^|[\s(])(?:(?i:dr|drs|dra|drg|prof|ir|hj|jl|jln|hlm|vol|kec|kab|bpk|sdr|mr|mrs)|[A-Z])\.$")

def set_line_units(enabled):
    global LINE_UNITS
    LINE_UNITS = bool(enabled)

def split_sentences(text):
    """Units of analysis. With line units, every line is one unit. Otherwise split on end
    punctuation, blank lines, or a new line that looks like a new item; a wrapped line
    (next line starting in lowercase, common in PDFs) stays joined."""
    if LINE_UNITS:
        parts = text.splitlines()
    else:
        parts = []
        for part in re.split(r'(?<=[.!?])\s+|\n\s*\n|\n(?=\s*[A-Z0-9\-•"“])', text):
            previous = parts[-1].rstrip() if parts else ""
            if previous and (ABBREVIATION_END.search(previous)
                             or (re.search(r"(?i)(?:^|\s)no\.$", previous) and part.lstrip()[:1].isdigit())):
                parts[-1] = previous + " " + part
            else:
                parts.append(part)
    sentences = (" ".join(p.split()) for p in parts)
    return [s for s in sentences if any(c.isalpha() for c in s)]

# ---------------- Tabel (CSV / Excel): pilih satu kolom teks ----------------
def read_tables(path):
    """{sheet name: DataFrame of strings, header row not yet separated}"""
    import pandas as pd
    options = {"header": None, "dtype": str, "keep_default_na": False}
    if Path(path).suffix.lower() != ".csv":
        return {str(k): v.fillna("") for k, v in pd.read_excel(path, sheet_name=None, **options).items()
                if not v.empty}
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as file:
                first = file.readline()
            # delimiter taken from the first line; none found means a single column
            found = max(",;\t|", key=first.count)
            frame = pd.read_csv(path, sep=found if first.count(found) else "\x1f",
                                encoding=encoding, **options)
            return {"CSV": frame.fillna("")}
        except UnicodeDecodeError:
            continue
    raise ValueError(tr("The CSV file has an unsupported text encoding"))

def table_column(frame, index, has_header):
    """(column name, usable cells, rows skipped because they hold no letters)"""
    values = [str(v) for v in frame.iloc[:, index]]
    name = " ".join(values[0].split()) if has_header and values else ""
    values = values[1:] if has_header else values
    cells = [" ".join(v.split()) for v in values]
    used = [v for v in cells if any(c.isalpha() for c in v)]
    return name or tr('Column {0}').format(index + 1), used, len(cells) - len(used)

def longest_column(frame, has_header):
    """Index of the column with the most text per row"""
    def mean_length(index):
        _, cells, _ = table_column(frame, index, has_header)
        return sum(map(len, cells)) / max(1, len(frame))
    return max(range(frame.shape[1]), key=mean_length)

# ---------------- Bahasa teks ----------------
TEXT_LANGUAGES = {"Indonesian": "id", "English": "en"}

WORD_PATTERN = r"\w+(?:[-'’]\w+)*"  # keeps reduplication such as "undang-undang"

INDONESIAN_STOPWORDS_BASIC = """ada adalah agar akan antara apa atau bagi bahwa banyak beberapa belum bisa
dalam dan dapat dari daripada dengan di dia hanya harus hingga ia ini itu jadi jika juga kami karena ke
kepada ketika kita lagi lain lalu lebih maka masih mereka namun oleh pada para pun saat saja sama sampai
sangat saya sebagai sebuah secara sedang sehingga sejak selain seperti serta setelah suatu sudah tanpa
telah tentang terhadap tersebut tetapi tidak untuk yaitu yakni yang""".split()

INDONESIAN_STOPWORDS_EXTRA = """yg dg dgn utk tdk dll dsb dst tsb sbg krn pd dr sdh blm jg aja nya gak nggak
ga kalo kalau bgt nih sih dong deh kok lah kah pun""".split()

@lru_cache(maxsize=1)
def indonesian_stopwords():
    words = set(INDONESIAN_STOPWORDS_BASIC) | set(INDONESIAN_STOPWORDS_EXTRA)
    try:
        from nltk.corpus import stopwords
        words |= set(stopwords.words("indonesian"))
    except (ImportError, LookupError, OSError) as e:
        logger.warning(f"NLTK Indonesian stopwords not available, using the basic list: {e}")
    return frozenset(words)

CACHED_FUNCTIONS = (indonesian_stopwords,)  # emptied by Clear Cache and when the program closes

# ---------------- Data NLTK: diunduh hanya saat dibutuhkan, dengan konfirmasi ----------------
NLTK_DATA = {"punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab",
             "stopwords": "corpora/stopwords"}

NLTK_TOKENIZER = ("punkt", "punkt_tab")

def missing_nltk(names):
    """Names of the NLTK data packages that are not installed"""
    import nltk
    missing = []
    for name in names:
        try:
            nltk.data.find(NLTK_DATA[name])
        except LookupError:
            missing.append(name)
    return missing

def normalized(text):
    """Lowercase words separated by single spaces, for counting terms and phrases"""
    return " " + " ".join(tokenize_words(text.replace("-", " "))) + " "

def find_term(term, sentences, normalized_sentences):
    """Return (occurrences, number of sentences, first sentence containing the term)"""
    needle = normalized(term)
    if not needle.strip():
        return 0, 0, ""
    occurrences, hits, example = 0, 0, ""
    for sentence, clean in zip(sentences, normalized_sentences):
        count = len(re.findall(f"(?={re.escape(needle)})", clean))
        if count:
            occurrences += count
            hits += 1
            example = example or sentence
    return occurrences, hits, example

def text_statistics(text, stopwords):
    sentences = split_sentences(text)
    words = tokenize_words(text)
    content = [w for w in words if w not in stopwords]
    all_counts, counts = Counter(words), Counter(content)
    total, types = len(words), len(all_counts)

    spread = Counter()
    bigrams = Counter()
    for sentence in sentences:
        tokens = tokenize_words(sentence)
        spread.update(set(tokens))
        bigrams.update(f"{a} {b}" for a, b in zip(tokens, tokens[1:])
                       if a not in stopwords and b not in stopwords)

    hapax = sum(1 for n in all_counts.values() if n == 1)
    metrics = [
        (tr("Characters"), len(text)),
        (tr("Characters (excluding spaces)"), len("".join(text.split()))),
        (tr("Sentences"), len(sentences)),
        (tr("Words (tokens)"), total),
        (tr("Unique words (types)"), types),
        (tr("Type-token ratio"), f"{types / total:.3f}" if total else "0"),
        (tr("Words occurring once (hapax legomena)"), hapax),
        (tr("Words per sentence (mean)"), f"{total / len(sentences):.1f}" if sentences else "0"),
        (tr("Word length (mean characters)"), f"{sum(map(len, words)) / total:.2f}" if total else "0"),
        (tr("Words excluding stopwords"), len(content)),
        (tr("Share of non-stopwords"), f"{100 * len(content) / total:.1f}%" if total else "0%"),
    ]
    word_rows = [(rank, word, n, f"{1000 * n / total:.2f}", spread[word])
                 for rank, (word, n) in enumerate(counts.most_common(), 1)]
    bigram_rows = [(rank, pair, n) for rank, (pair, n) in enumerate(bigrams.most_common(20), 1) if n > 1]
    return metrics, word_rows, bigram_rows

def wordcloud_statistics(counts, shown_sizes, merge_hints=None):
    """Figures for the word cloud on screen.

    counts       {term: count} exactly as the word cloud counted them (stopwords already removed)
    shown_sizes  {term: font size} of the terms drawn in the cloud
    merge_hints  {word: stem} of words that would merge if clitics were removed (or None)
    Returns metrics, rows (all terms), pair rows, left-out rows and merge rows.
    """
    terms = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    total = sum(n for _, n in terms)
    biggest = max(shown_sizes.values()) if shown_sizes else 0
    rows = [(rank, term, n, f"{100 * n / total:.2f}" if total else "0",
             "yes" if term in shown_sizes else "no",
             f"{100 * shown_sizes[term] / biggest:.0f}" if term in shown_sizes and biggest else "")
            for rank, (term, n) in enumerate(terms, 1)]
    shown_total = sum(n for term, n in terms if term in shown_sizes)
    covered, needed = 0, 0
    for _, n in terms:
        covered += n
        needed += 1
        if total and covered >= total / 2:
            break
    once = sum(1 for _, n in terms if n == 1)
    pairs = [(rank, term, n) for rank, (term, n) in enumerate(((t, c) for t, c in terms if " " in t), 1)]
    left_out = [(rank, term, n) for rank, (term, n) in
                enumerate(((t, c) for t, c in terms if t not in shown_sizes), 1)][:20]
    metrics = [
        (tr("Counted units (words and word pairs, stopwords excluded)"), total),
        (tr("Distinct terms"), len(terms)),
        (tr("Terms shown in the cloud"), len(shown_sizes)),
        (tr("Terms left out of the cloud (Max. words limit)"), len(terms) - len(shown_sizes)),
        (tr("Share of counted units covered by the cloud"), f"{100 * shown_total / total:.1f}%" if total else "0%"),
        (tr("Most frequent term"), f"{terms[0][0]} ({terms[0][1]})" if terms else "-"),
        (tr("Share of the 10 most frequent terms"),
         f"{100 * sum(n for _, n in terms[:10]) / total:.1f}%" if total else "0%"),
        (tr("Terms needed to cover half of all counted units"), needed if terms else 0),
        (tr("Terms occurring once"), f"{once} ({100 * once / len(terms):.0f}%)" if terms else "0"),
    ]
    merge_rows = []
    if merge_hints:
        by_lower = Counter()
        for term, n in terms:
            if " " not in term:
                by_lower[term.lower()] += n
        merge_rows = sorted(((word, by_lower[word], stem, by_lower[stem]) for word, stem in merge_hints.items()
                             if word in by_lower and stem in by_lower), key=lambda r: -r[1])
        metrics.append((tr("Terms that would merge if clitics were removed"), len(merge_rows)))
    return metrics, rows, pairs, left_out, merge_rows

KEYWORD_METHODS = {
    "TF-IDF": (tr("Mean TF-IDF"), tr("Each sentence is treated as a document; the score is the term's mean "
               "TF-IDF weight over all sentences (scikit-learn). Higher is more prominent.")),
    "YAKE": (tr("YAKE score (lower = better)"), tr("YAKE (Campos et al., 2020) uses position, frequency and "
             "context within one text; phrases of up to two words. <b>Lower scores are more relevant.</b>")),
    "RAKE": (tr("RAKE score"), tr("RAKE (Rose et al., 2010) splits the text at stopwords and punctuation and "
             "scores phrases by word degree divided by frequency. It tends to favour long phrases.")),
}

def keyword_table(keywords, text, transform=None):
    """transform: applied to each sentence before matching (word simplification); examples stay original"""
    sentences = split_sentences(text)
    clean = [normalized(transform(s) if transform else s) for s in sentences]
    rows = []
    for rank, item in enumerate(keywords, 1):
        occurrences, hits, example = find_term(item["keyword"], sentences, clean)
        rows.append((rank, item["keyword"], f"{item['score']:.4f}", occurrences, hits, example))
    return rows
