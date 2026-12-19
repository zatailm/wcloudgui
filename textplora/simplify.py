"""Optional word simplification for Indonesian text, without any interface.

Two optional methods (the default is neither):
  clitics   remove -nya, -ku, -mu, -lah, -kah, -pun from a word, but only when the word that is left
            is itself found in the text (so "petugasnya" becomes "petugas" when "petugas" occurs,
            while "mengaku" and "berlaku" are left alone). A clitic written with a hyphen
            ("buku-nya") is always removed. Words in the exception list are never changed.
  stemming  reduce words to their root with Sastrawi (an optional library; rule-based, so it can over-stem).
"""
import re

from .i18n import tr

MODES = ("none", "clitics", "stemming")
DEFAULT_MODE = "none"
PARTICLES = ("lah", "kah", "pun")
POSSESSIVES = ("nya", "ku", "mu")
CLITIC_LABEL = "-nya, -ku, -mu, -lah, -kah, -pun"
MIN_STEM = 3  # a word is never reduced to fewer letters than this

# Words that must stay as they are. Editable in the interface; the list is recorded in the reports.
DEFAULT_EXCEPTIONS = ("hanya", "tanya", "bertanya", "ditanya", "punya", "bangku", "temu", "bertemu", "ketemu",
                      "pemerintah", "pemerintahan")

WORD = re.compile(r"\w+(?:[-'\u2019]\w+)*")
HYPHEN_CLITIC = re.compile(r"^(?P<stem>\w{2,}(?:-\w+)*)-(?:nya|ku|mu|lah|kah|pun)$")


class SimplifyUnavailable(Exception):
    """The chosen method cannot be used (for example Sastrawi is not installed)"""


def parse_exceptions(text):
    """Words separated by spaces, commas or new lines -> lowercase tuple without duplicates"""
    seen = []
    for word in re.split(r"[\s,;]+", str(text).lower()):
        if word and word not in seen:
            seen.append(word)
    return tuple(seen)


def exceptions_to_json(words):
    import json
    return json.dumps(list(words))


def exceptions_from_json(text):
    """Stored exceptions, or the default list when nothing valid is stored"""
    import json
    try:
        data = json.loads(text)
        if isinstance(data, list) and all(isinstance(w, str) for w in data):
            return parse_exceptions(" ".join(data))
    except (TypeError, ValueError):
        pass
    return tuple(DEFAULT_EXCEPTIONS)


def sastrawi_available():
    try:
        import Sastrawi.Stemmer.StemmerFactory  # noqa: F401
        return True
    except ImportError:
        return False


_STEMMER = []


def _stemmer():
    if not _STEMMER:
        try:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        except ImportError as error:
            raise SimplifyUnavailable(
                tr("Stemming needs the Sastrawi library, which is not installed (pip install PySastrawi).")) from error
        _STEMMER.append(StemmerFactory().create_stemmer())
    return _STEMMER[0]


def strip_clitic(word, vocabulary, exceptions=()):
    """The word without its clitic(s), or the word itself. `word` and `vocabulary` are lowercase."""
    if word in exceptions:
        return word
    match = HYPHEN_CLITIC.match(word)
    if match:  # written as "buku-nya": the hyphen shows it is a clitic
        return match.group("stem")
    candidates = []
    for particle in PARTICLES:  # particle first, then possessive: "dirinyalah" -> "dirinya" -> "diri"
        if word.endswith(particle):
            rest = word[:-len(particle)]
            for possessive in POSSESSIVES:
                if rest.endswith(possessive):
                    candidates.append(rest[:-len(possessive)])
            candidates.append(rest)
    for possessive in POSSESSIVES:
        if word.endswith(possessive):
            candidates.append(word[:-len(possessive)])
    for stem in candidates:
        if len(stem) >= MIN_STEM and stem in vocabulary and stem not in exceptions:
            return stem
    return word


def clitic_map(vocabulary, exceptions=()):
    """{word: stem} for every word of the vocabulary that would lose a clitic"""
    vocabulary = set(vocabulary)
    mapping = {}
    for word in vocabulary:
        stem = strip_clitic(word, vocabulary, exceptions)
        if stem != word:
            mapping[word] = stem
    return mapping


def stem_map(vocabulary, exceptions=()):
    stemmer = _stemmer()
    mapping = {}
    for word in vocabulary:
        if word in exceptions or not word.isalpha():  # numbers, hyphenated and mixed tokens stay as they are
            continue
        stem = stemmer.stem(word)
        if stem and stem != word:
            mapping[word] = stem
    return mapping


class Simplifier:
    """Applies a word mapping to text, keeping the capitals of the part that is kept"""

    def __init__(self, mode=DEFAULT_MODE, exceptions=(), mapping=None):
        self.mode, self.exceptions, self.mapping = mode, tuple(exceptions), mapping or {}

    @property
    def active(self):
        return self.mode != "none" and bool(self.mapping)

    def word(self, token):
        stem = self.mapping.get(token.lower())
        if stem is None:
            return token
        if self.mode == "stemming":
            return stem
        return token[:len(stem)] if len(token) == len(token.lower()) else stem

    def apply(self, text):
        if not self.mapping:
            return text
        return WORD.sub(lambda match: self.word(match.group()), text)


def build_simplifier(text, mode, exceptions=DEFAULT_EXCEPTIONS):
    """A Simplifier for this text. mode: 'none', 'clitics' or 'stemming'."""
    exceptions = tuple(w.lower() for w in exceptions)
    if mode not in ("clitics", "stemming"):
        return Simplifier("none", exceptions)
    vocabulary = {token.lower() for token in WORD.findall(text)}
    mapping = clitic_map(vocabulary, exceptions) if mode == "clitics" else stem_map(vocabulary, exceptions)
    return Simplifier(mode, exceptions, mapping)


def describe(mode, exceptions=DEFAULT_EXCEPTIONS):
    """One line for the reports"""
    if mode == "clitics":
        label = tr("Remove clitics ({0})").format(CLITIC_LABEL)
    elif mode == "stemming":
        label = tr("Stemming (Sastrawi)")
    else:
        return tr("None")
    if tuple(exceptions) == tuple(DEFAULT_EXCEPTIONS):
        listed = tr("default exception list")
    else:
        listed = tr("exception list changed ({0} words)").format(len(exceptions))
    return f"{label}; {listed}"
