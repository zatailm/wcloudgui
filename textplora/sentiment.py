"""Sentiment methods: InSet rules and scoring, custom lexicons, Flair labels, summaries"""

import json
import re
import statistics
import urllib.request
from collections import Counter
from pathlib import Path
from .reports import html_table
from .text import read_lexicon, split_sentences, tokenize_words
from .i18n import tr


# ---------------- Ambang netral VADER dan TextBlob ----------------
# 0.05 is the usual VADER threshold (Hutto & Gilbert, 2014). TextBlob has no standard threshold:
# 0.1 is Textplora's own choice. Both can be changed in the Sentiment tab.
DEFAULT_THRESHOLDS = {"VADER": 0.05, "TextBlob": 0.1}

def threshold_family(mode):
    """'VADER', 'TextBlob', or None for modes without a threshold (Flair, Indonesian modes)"""
    return "VADER" if "VADER" in mode else "TextBlob" if "TextBlob" in mode else None

def polarity_label(score, threshold):
    """Positive at +threshold or above, negative at -threshold or below; threshold 0 means neutral only at 0"""
    if threshold <= 0:
        return "POSITIVE" if score > 0 else "NEGATIVE" if score < 0 else "NEUTRAL"
    return "POSITIVE" if score >= threshold else "NEGATIVE" if score <= -threshold else "NEUTRAL"

def thresholds_from_json(text):
    """Thresholds saved by an earlier session; invalid or missing values fall back to the default"""
    result = dict(DEFAULT_THRESHOLDS)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return result
    if isinstance(data, dict):
        for family in result:
            value = data.get(family)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 0.95:
                result[family] = float(value)
    return result

def threshold_text(threshold):
    if threshold <= 0:
        return tr("positive above 0, negative below 0, neutral only at exactly 0")
    return tr('positive at {0} or above, negative at -{1} or below, otherwise neutral').format(format(threshold, 'g'), format(threshold, 'g'))

def describe_threshold(mode, threshold):
    """Report line: the value and whether it is the default"""
    default = DEFAULT_THRESHOLDS[threshold_family(mode)]
    if abs(threshold - default) < 1e-9:
        return tr('{0} (default)').format(format(threshold, 'g'))
    return tr('{0} (changed by user; default {1})').format(format(threshold, 'g'), format(default, 'g'))

# ---------------- Sentimen bahasa Indonesia (tanpa terjemahan) ----------------
INSET_URL = "https://raw.githubusercontent.com/fajri91/InSet/master/{}.tsv"

INSET_DIR = Path.home() / ".textplora" / "inset"

INDOROBERTA_MODEL = "w11wo/indonesian-roberta-base-sentiment-classifier"

NEGATORS = {"tidak", "tak", "bukan", "belum", "tanpa", "jangan", "nggak", "enggak", "gak", "ga"}

def load_inset():
    """Return {word or phrase: weight}. The files are downloaded once, then reused offline."""
    INSET_DIR.mkdir(parents=True, exist_ok=True)
    collected = {}
    for name in ("positive", "negative"):
        path = INSET_DIR / f"{name}.tsv"
        if not path.exists():
            with urllib.request.urlopen(INSET_URL.format(name), timeout=30) as response:
                data = response.read()
            partial = path.with_suffix(".part")
            partial.write_bytes(data)
            partial.replace(path)
        for word, weight in read_lexicon(path):
            try:
                value = float(weight)
            except ValueError:
                continue  # header row
            collected.setdefault(" ".join(word.lower().split()), []).append(value)
    if not collected:
        raise ValueError(tr('InSet files are empty or unreadable in {0}').format(INSET_DIR))
    # a word listed in both files gets the average of its weights
    return {word: sum(w) / len(w) for word, w in collected.items()}

# Aturan InSet yang dapat diubah pengguna. Nilai bawaan = perilaku versi sebelumnya:
# hanya negator kuat yang aktif; daftar lain kosong sehingga angka pengalinya tidak berpengaruh.
DEFAULT_RULES = {
    "strong": tuple(sorted(NEGATORS)),
    "soft": (),
    "contrast": (),
    "ignored": (),
    "strong_mult": -1.0,
    "soft_mult": -0.5,
    "before_mult": 0.5,
    "after_mult": 1.5,
    "window": 2,
    "neutral_band": 0.0,  # 0 = neutral only when the weights sum to exactly zero
}

RULE_LISTS = {"strong": tr("Strong negators"), "soft": tr("Soft negators"),
              "contrast": tr("Contrast words"), "ignored": tr("Ignored words")}

RULE_NUMBERS = {
    # key: (label, minimum, maximum)
    "strong_mult": (tr("Strong negator multiplier"), -2.0, 0.0),
    "soft_mult": (tr("Soft negator multiplier"), -2.0, 2.0),
    "before_mult": (tr("Weight before a contrast word"), 0.0, 3.0),
    "after_mult": (tr("Weight after a contrast word"), 0.0, 3.0),
    "window": (tr("Negator reach (words)"), 1, 5),
    "neutral_band": (tr("Neutral band (neutral when the score is within this distance of 0)"), 0.0, 1.0),
}

def parse_terms(text):
    """'kurang, agak kurang' -> (terms, invalid entries). Separators: comma or semicolon."""
    terms, invalid = [], []
    for entry in re.split(r"[,;\n]", text):
        entry = entry.strip()
        if not entry:
            continue
        words = tokenize_words(entry)
        # an entry is at most 4 words (as in the lexicon) and holds letters, hyphens or apostrophes
        if not words or len(words) > 4 or re.search(r"[^\w\s'\u2019-]|[\d_]", entry):
            invalid.append(entry)
        elif " ".join(words) not in terms:
            terms.append(" ".join(words))
    return tuple(terms), invalid

def rules_to_json(rules):
    return json.dumps({key: list(value) if key in RULE_LISTS else value for key, value in rules.items()})

def rules_from_json(text):
    """Rules saved by an earlier session. Anything missing or invalid falls back to the default."""
    rules = dict(DEFAULT_RULES)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return rules
    if not isinstance(data, dict):
        return rules
    for key in RULE_LISTS:
        value = data.get(key)
        if isinstance(value, list) and all(isinstance(term, str) for term in value):
            terms, invalid = parse_terms("; ".join(value))
            if not invalid:
                rules[key] = terms
    for key, (_, low, high) in RULE_NUMBERS.items():
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high:
            rules[key] = int(value) if key == "window" else float(value)
    return dict(DEFAULT_RULES) if rule_conflicts(rules) else rules

def rule_conflicts(rules):
    """Terms that appear in more than one list"""
    owners = {}
    for key, label in RULE_LISTS.items():
        for term in rules[key]:
            owners.setdefault(term, []).append(label)
    return [tr("'{0}' is in {1}").format(term, ' and '.join(names)) for term, names in owners.items() if len(names) > 1]

def is_default_rules(rules):
    return all(set(rules.get(k, v)) == set(v) if k in RULE_LISTS else rules.get(k, v) == v
               for k, v in DEFAULT_RULES.items())

def describe_rules(rules):
    """(label, value) rows for the report"""
    rows = [(label, ", ".join(rules[key]) or tr("(none)")) for key, label in RULE_LISTS.items()]
    rows += [(label, f"{rules.get(key, DEFAULT_RULES[key]):g}") for key, (label, _, _) in RULE_NUMBERS.items()]
    return rows

def score_inset(sentence, lexicon, rules=None):
    """Return (label, score in [-1, 1], matched terms).
    Order at each word: a lexicon phrase (2-4 words), a negator, an ignored word,
    a contrast word, a single lexicon word. A negator changes the weight of the next
    matched term that starts within 'window' words."""
    rules = rules or DEFAULT_RULES
    tokens = tokenize_words(sentence)
    user_terms = {term: kind for kind in ("contrast", "ignored", "strong", "soft") for term in rules[kind]}
    found = []  # [shown term, weight, position]
    contrasts = []
    pending = None  # multiplier, words left, tags, soft terms waiting for something to modify
    i = 0

    def phrase(size):
        return " ".join(tokens[i:i + size]) if i + size <= len(tokens) else None

    def add(term, weight):
        nonlocal pending
        if pending:
            weight *= pending["mult"]
            term = pending["tag"] + " " + term
            pending = None
        found.append([term, weight, i])

    def drop_pending():
        """A soft negator that modified nothing counts as an ordinary lexicon word."""
        nonlocal pending
        if pending:
            found.extend([term, lexicon[term], i] for term in pending["soft"] if term in lexicon)
            pending = None

    while i < len(tokens):
        size = next((n for n in (4, 3, 2) if phrase(n) in lexicon), 0)
        if size:
            add(phrase(size), lexicon[phrase(size)])
            i += size
            continue
        size = next((n for n in (4, 3, 2, 1) if phrase(n) in user_terms), 0)
        kind = user_terms[phrase(size)] if size else None
        if kind in ("strong", "soft"):
            term = phrase(size)
            tag = "NEG" if kind == "strong" else "SOFT"
            mult = rules[kind + "_mult"]
            soft = [term] if kind == "soft" else []
            if pending and pending["tag"] != tag:  # e.g. "tidak kurang": both apply
                mult *= pending["mult"]
                soft += pending["soft"]
                tag = pending["tag"] + "+" + tag
            pending = {"mult": mult, "left": rules["window"], "tag": tag, "soft": soft}
            i += size
            continue
        if kind == "contrast":
            drop_pending()
            contrasts.append(i)
            i += size
            continue
        if not kind and tokens[i] in lexicon:
            add(tokens[i], lexicon[tokens[i]])
            i += 1
            continue
        # unmatched or ignored word
        if pending:
            pending["left"] -= 1
            if pending["left"] <= 0:
                drop_pending()
        i += max(size, 1)
    drop_pending()

    if contrasts:
        cut = contrasts[-1]
        # only when there is something to weigh on both sides
        if any(f[2] < cut for f in found) and any(f[2] > cut for f in found):
            for f in found:
                f[1] *= rules["before_mult"] if f[2] < cut else rules["after_mult"]

    total = round(sum(f[1] for f in found), 9)
    score = max(-1.0, min(1.0, total / (5 * len(found)))) if found else 0.0
    band = rules.get("neutral_band", 0.0)
    if band > 0:
        label = "POSITIVE" if score > band else "NEGATIVE" if score < -band else "NEUTRAL"
    else:
        label = "POSITIVE" if total > 0 else "NEGATIVE" if total < 0 else "NEUTRAL"
    return label, score, [f"{term} ({weight:+g})" for term, weight, _ in found]

def summarize_rows(rows):
    total = len(rows)
    counts = Counter(row["label"] for row in rows)
    return {
        "rows": rows,
        "total": total,
        "counts": {k: counts.get(k, 0) for k in ("POSITIVE", "NEUTRAL", "NEGATIVE")},
        "no_match": sum(1 for row in rows if row.get("matched") == ""),
    }

def sentence_distribution(rows):
    """Label counts and score statistics for sentence-level sentiment rows"""
    total = len(rows)
    counts = Counter(row["label"] for row in rows)
    scores = [row["score"] for row in rows]
    table = [(name.title(), counts.get(name, 0), f"{100 * counts.get(name, 0) / total:.1f}%")
             for name in ("POSITIVE", "NEUTRAL", "NEGATIVE")]
    metrics = [
        (tr("Sentences analyzed"), total),
        (tr("Net sentiment (positive share - negative share)"),
         f"{(counts.get('POSITIVE', 0) - counts.get('NEGATIVE', 0)) / total:+.3f}"),
        (tr("Mean sentence score"), f"{statistics.mean(scores):+.3f}"),
        (tr("Median sentence score"), f"{statistics.median(scores):+.3f}"),
        (tr("Standard deviation"), f"{statistics.stdev(scores):.3f}" if total > 1 else "-"),
    ]
    return table, metrics

def extreme_sentences(rows, count=3):
    ordered = sorted(rows, key=lambda row: row["score"])
    negative = [(f"{r['score']:+.3f}", r["sentence"]) for r in ordered[:count] if r["score"] < 0]
    positive = [(f"{r['score']:+.3f}", r["sentence"]) for r in ordered[::-1][:count] if r["score"] > 0]
    return positive, negative

def lexicon_terms(rows, count=10):
    """Words that contributed most to InSet scores: (term, weight, times matched)"""
    seen = Counter()
    for row in rows:
        for term, weight in re.findall(r"(?:^|; )(.+?) \(([+-][\d.]+)\)", row.get("matched", "")):
            seen[(term, float(weight))] += 1
    ranked = sorted(seen.items(), key=lambda item: abs(item[0][1]) * item[1], reverse=True)
    positive = [(t, f"{w:+g}", n) for (t, w), n in ranked if w > 0][:count]
    negative = [(t, f"{w:+g}", n) for (t, w), n in ranked if w < 0][:count]
    return positive, negative

def sentiment_sections(rows):
    table, metrics = sentence_distribution(rows)
    sections = [(tr("Distribution of sentences"), html_table([tr("Label"), tr("Sentences"), tr("Share")], table)
                 + "<br>" + html_table([tr("Measure"), tr("Value")], metrics))]
    positive, negative = extreme_sentences(rows)
    for heading, chosen in ((tr("Most positive sentences"), positive), (tr("Most negative sentences"), negative)):
        if chosen:
            sections.append((heading, html_table([tr("Score"), tr("Sentence")], chosen)))
    return sections

def sentiment_export(rows, rules=None, mode=None, version=None, threshold=None):
    """Columns of the sentence table. Added columns go at the end so existing ones keep their place;
    'mode' and 'app_version' record where the labels came from (used by the Validation tab)."""
    columns = ["no", "sentence", "label_app", "score", "matched_terms", "label_manual"]
    data = [(n, r["sentence"], r["label"], f"{r['score']:.4f}", r.get("matched", ""), "")
            for n, r in enumerate(rows, 1)]
    if rules:  # InSet only
        extra = ("Default" if is_default_rules(rules) else "Modified",
                 "; ".join(f"{label}: {value}" for label, value in describe_rules(rules)))
        columns += ["rules_setting", "rules"]
        data = [row + extra for row in data]
    if mode:
        columns += ["mode", "app_version"]
        data = [row + (mode, version or "") for row in data]
    if threshold is not None:  # VADER and TextBlob only
        columns += ["neutral_threshold"]
        data = [row + (f"{threshold:g}",) for row in data]
    return columns, data

class CustomVaderSentimentIntensityAnalyzer:
    def __init__(self, lexicon_file="vader_lexicon.txt", custom_lexicon_file=None):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.analyzer = SentimentIntensityAnalyzer()
        if custom_lexicon_file:
            self.load_custom_lexicon(custom_lexicon_file)

    def load_custom_lexicon(self, custom_lexicon_file):
        loaded = 0
        for word, measure in read_lexicon(custom_lexicon_file):
            try:
                self.analyzer.lexicon[word.lower()] = float(measure)
                loaded += 1
            except ValueError:
                continue
        if not loaded:
            raise ValueError(tr("No valid 'word value' entries found in the lexicon file"))

    def polarity_scores(self, text):
        return self.analyzer.polarity_scores(text)

class CustomTextBlobSentimentAnalyzer:
    def __init__(self, custom_lexicon_file=None):
        self.lexicon = {}
        self.intensifiers = {}
        self.negations = set()
        if custom_lexicon_file:
            self.load_custom_lexicon(custom_lexicon_file)

    def load_custom_lexicon(self, custom_lexicon_file):
        for word, measure in read_lexicon(custom_lexicon_file):
            word = word.lower()
            try:
                if measure == "negation":
                    self.negations.add(word)
                elif measure.startswith("intensifier:"):
                    self.intensifiers[word] = float(measure.split(":")[1])
                else:
                    self.lexicon[word] = float(measure)
            except ValueError:
                continue
        if not self.lexicon:
            raise ValueError(tr("No valid 'word value' entries found in the lexicon file"))

    def analyze(self, text):
        from textblob import TextBlob
        scores = []
        for sentence in split_sentences(text):
            # tokenize_words keeps "don't" as one word, so it can be listed as a negator
            words = tokenize_words(sentence.replace("\u2019", "'"))
            for i, word in enumerate(words):
                score = self.lexicon.get(word, 0.0)
                if i > 0:
                    previous = words[i - 1]
                    if previous in self.negations or (previous.endswith("n't") and "n't" in self.negations):
                        score *= -1
                    score *= self.intensifiers.get(previous, 1.0)
                if score:
                    scores.append(score)

        # polarity stays within -1..1 also for lexicons on a wider scale such as -5..5
        scale = max(1.0, max((abs(v) for v in self.lexicon.values()), default=1.0))
        polarity = sum(scores) / len(scores) / scale if scores else 0.0
        return {
            'polarity': max(-1.0, min(1.0, polarity)),
            'subjectivity': TextBlob(text).sentiment.subjectivity,
            'processed_words': len(scores),
            'scale': scale
        }

FLAIR_LABELS = {"positive": "POSITIVE", "pos": "POSITIVE", "positif": "POSITIVE",
                "negative": "NEGATIVE", "neg": "NEGATIVE", "negatif": "NEGATIVE",
                "neutral": "NEUTRAL", "neu": "NEUTRAL", "netral": "NEUTRAL"}

def flair_result(value, confidence):
    """The model's own label and confidence; no extra neutral threshold is applied.
    A label that is not a known positive/negative/neutral name is shown as it is."""
    label = FLAIR_LABELS.get(str(value).strip().lower())
    scores = {key: None if label is None else (confidence if label == key else 0.0)
              for key in ("POSITIVE", "NEUTRAL", "NEGATIVE")}
    return {"sentiment_label": label or str(value), "compound_score": confidence,
            "positive_score": scores["POSITIVE"], "neutral_score": scores["NEUTRAL"],
            "negative_score": scores["NEGATIVE"], "unmapped": label is None}
