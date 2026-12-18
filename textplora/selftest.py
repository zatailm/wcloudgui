"""Start-up check for a packaged build:  Textplora --selftest
Imports every library, runs one tiny job of each kind that needs a data file, and opens the main window
without showing it. The result is printed and also written to ~/.textplora/selftest.txt, because a
windowed program on Windows has no console. The exit code is 0 only when nothing essential failed."""

import importlib
import os
import sys
import traceback
from pathlib import Path
from .core import APP_DIR, APP_VERSION, ICON_PATH, logo_path

LIBRARIES = ["numpy", "pandas", "sklearn", "openpyxl", "xlrd", "matplotlib", "PIL", "psutil", "qasync",
             "wordcloud", "nltk", "textblob", "vaderSentiment.vaderSentiment", "langdetect", "sumy", "yake",
             "rake_nltk", "pypdf", "docx", "torch", "transformers", "flair"]


def _check_wordcloud():
    from wordcloud import WordCloud
    WordCloud(width=120, height=80).generate("good bad good ugly good text cloud words words")


def _check_vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    assert SentimentIntensityAnalyzer().polarity_scores("This is good")["compound"] > 0


def _check_textblob():
    from textblob import TextBlob
    assert TextBlob("This is good").sentiment.polarity > 0


def _check_langdetect():
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
    assert detect("This is a plain English sentence about the weather today") == "en"


def _check_yake():
    import yake
    assert yake.KeywordExtractor(lan="en", n=2, top=3).extract_keywords("Text analysis helps researchers read text")


def _check_topics():
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    docs = ["apple banana fruit", "banana fruit market", "car engine road", "road car traffic"]
    LatentDirichletAllocation(n_components=2, random_state=0).fit(CountVectorizer().fit_transform(docs))


def _check_inset_scoring():
    from .sentiment import DEFAULT_RULES, score_inset
    assert score_inset("tidak bagus", {"bagus": 3}, DEFAULT_RULES) is not None


def _check_window():
    from PySide6.QtWidgets import QApplication
    from .main_window import MainClass
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainClass()
    app.processEvents()
    window.close()


CHECKS = [("word cloud (font data)", _check_wordcloud), ("VADER lexicon", _check_vader),
          ("TextBlob data", _check_textblob), ("language detection profiles", _check_langdetect),
          ("YAKE stopword data", _check_yake), ("topic model (scikit-learn)", _check_topics),
          ("InSet scoring", _check_inset_scoring), ("main window opens", _check_window)]


def run():
    lines, failed = [f"Textplora {APP_VERSION} self-test", f"Program folder: {APP_DIR}",
                     f"Frozen build: {bool(getattr(sys, 'frozen', False))}"], 0
    for name in LIBRARIES:
        try:
            importlib.import_module(name)
            lines.append(f"ok    import {name}")
        except Exception as e:
            failed += 1
            lines.append(f"FAIL  import {name}: {e}")
    for label, check in CHECKS:
        try:
            check()
            lines.append(f"ok    {label}")
        except Exception as e:
            failed += 1
            lines.append(f"FAIL  {label}: {e}")
            lines.append(traceback.format_exc(limit=3))
    for label, path in (("icon", ICON_PATH), ("logo", logo_path)):
        lines.append(f"{'ok   ' if Path(path).exists() else 'warn '} {label} file {path}")
    lines.append("SELFTEST OK" if not failed else f"SELFTEST FAILED ({failed})")
    text = "\n".join(lines)
    print(text, flush=True)
    try:
        out = Path.home() / ".textplora" / "selftest.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    except Exception:
        pass
    code = 1 if failed else 0
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
