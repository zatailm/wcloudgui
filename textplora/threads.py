"""Background threads for loading files, sentiment, topics, word clouds and summaries"""

import os
import re
from PySide6.QtCore import QThread, Signal
from pathlib import Path
from wordcloud import WordCloud
from .core import FileLoadError, logger
from .sentiment import CustomTextBlobSentimentAnalyzer, CustomVaderSentimentIntensityAnalyzer, DEFAULT_RULES, DEFAULT_THRESHOLDS, INDOROBERTA_MODEL, flair_result, load_inset, polarity_label, score_inset, summarize_rows, threshold_family
from .text import read_tables, split_sentences
from .i18n import tr


class IndonesianSentimentThread(QThread):
    sentiment_analyzed = Signal(dict)
    translation_failed = Signal(str)  # same handler as the English thread
    status = Signal(str)
    _lexicon = None
    _model = None

    def __init__(self, text, mode, rules=None):
        super().__init__()
        self.text = text
        self.mode = mode
        self.rules = dict(rules or DEFAULT_RULES)  # copy: later edits do not affect this run

    def run(self):
        try:
            sentences = split_sentences(self.text)
            if not sentences:
                raise ValueError(tr("No sentences found in the text"))
            rows = self._run_inset(sentences) if "InSet" in self.mode else self._run_model(sentences)
            if rows is not None:
                result = summarize_rows(rows)
                if "InSet" in self.mode:
                    result["rules"] = self.rules
                self.sentiment_analyzed.emit(result)
        except Exception as e:
            logger.error(f"Indonesian sentiment error: {e}", exc_info=True)
            self.translation_failed.emit(tr('Analysis failed: {0}').format(e))

    def _run_inset(self, sentences):
        cls = IndonesianSentimentThread
        if cls._lexicon is None:
            cls._lexicon = load_inset()
        self.status.emit(tr("Analyzing sentences..."))
        rows = []
        for sentence in sentences:
            if self.isInterruptionRequested():
                return None
            if len(rows) % 100 == 0:
                self.status.emit(tr('Analyzing sentences {0}/{1}...').format(len(rows), len(sentences)))
            label, score, matched = score_inset(sentence, cls._lexicon, self.rules)
            rows.append({"sentence": sentence, "label": label, "score": score, "matched": "; ".join(matched)})
        return rows

    def _run_model(self, sentences):
        cls = IndonesianSentimentThread
        if cls._model is None:
            logger.info("Loading IndoRoBERTa (first use downloads about 500 MB)...")
            from transformers import pipeline
            cls._model = pipeline("sentiment-analysis", model=INDOROBERTA_MODEL)
        rows = []
        for start in range(0, len(sentences), 16):
            if self.isInterruptionRequested():
                return None
            batch = sentences[start:start + 16]
            self.status.emit(tr('Analyzing sentences {0}/{1}...').format(start, len(sentences)))
            for sentence, output in zip(batch, cls._model(batch, truncation=True, max_length=512)):
                label = output["label"].upper()
                confidence = float(output["score"])
                sign = {"POSITIVE": 1, "NEGATIVE": -1}.get(label, 0)
                rows.append({"sentence": sentence, "label": label, "score": sign * confidence,
                             "confidence": confidence})
            logger.info(f"IndoRoBERTa: {len(rows)}/{len(sentences)} sentences")
        return rows

class FlairModelLoaderThread(QThread):
    model_loaded = Signal(object)
    error_occurred = Signal(str)
    finished = Signal()
    _cached_model = None

    def __init__(self, model_path="sentiment"):
        super().__init__()
        self.model_path = model_path
        self._is_loading = False
        self._interrupt_requested = False

    def run(self):
        try:
            from flair.models import TextClassifier

            if self.isInterruptionRequested():
                return

            self._is_loading = True
            self._interrupt_requested = False

            if FlairModelLoaderThread._cached_model is None:
                try:
                    FlairModelLoaderThread._cached_model = TextClassifier.load(self.model_path)
                except Exception as e:
                    if not self.isInterruptionRequested():
                        self.error_occurred.emit(str(e))
                    return

            if self.isInterruptionRequested():
                return

            self.model_loaded.emit(FlairModelLoaderThread._cached_model)
        except Exception as e:
            if not self.isInterruptionRequested():
                self.error_occurred.emit(str(e))
        finally:
            self._is_loading = False
            self.finished.emit()

    def requestInterruption(self):
        logger.info("FlairModelLoader: Interruption requested")
        self._interrupt_requested = True
        self._is_loading = False
        super().requestInterruption()

class TopicAnalysisThread(QThread):
    """Thread for topic analysis to prevent UI freezing"""
    finished = Signal(list)
    error = Signal(str)
    
    def __init__(self, text, num_topics, method='lda'):
        super().__init__()
        self.text = text
        self.num_topics = num_topics
        self.method = method
        
    def run(self):
        try:
            if self.method == 'lda':
                result = self.parent().analyze_topics_lda(self.text, self.num_topics)
            else:
                result = self.parent().analyze_topics_nmf(self.text, self.num_topics)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

class KeywordExtractionThread(QThread):
    """Thread for keyword extraction to prevent UI freezing"""
    finished = Signal(list)
    error = Signal(str)
    
    def __init__(self, text, method, num_keywords):
        super().__init__()
        self.text = text
        self.method = method
        self.num_keywords = num_keywords
        
    def run(self):
        try:
            result = self.parent().extract_keywords(self.text, self.method, self.num_keywords)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))

class ImportThread(QThread):
    """Dedicated thread for import initialization"""
    finished = Signal()
    
    def __init__(self):
        super().__init__()
        self._is_running = True
        
    def run(self):
        try:
            if not self._is_running:
                return
                
            import matplotlib.pyplot as plt
            if not self._is_running:
                return
                
            import nltk
            if not self._is_running:
                return
                
            from textblob import TextBlob
            if not self._is_running:
                return
                
        except Exception as e:
            logger.error(f"Import error: {e}")
        finally:
            if self._is_running:
                self.finished.emit()

    def stop(self):
        """Metode untuk menghentikan thread dengan aman"""
        self._is_running = False
        self.wait()

class FileLoaderThread(QThread):
    file_loaded = Signal(str, str)
    table_loaded = Signal(str, object)
    file_error = Signal(str)

    def __init__(self, file_path):
        super().__init__()
        self.file_path = file_path

    def run(self):
        try:
            if self.isInterruptionRequested():
                return

            if not os.path.exists(self.file_path):
                raise FileLoadError(tr('File not found: {0}').format(self.file_path))

            if os.path.getsize(self.file_path) > 100 * 1024 * 1024:
                raise FileLoadError(tr("File is larger than 100 MB"))
            self.process_normal_file()

        except Exception as e:
            self.file_error.emit(tr('Error loading {0}: {1}').format(os.path.basename(self.file_path), str(e)))

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF with proper error handling"""
        try:
            import pypdf
            text = ""
            
            try:
                with open(pdf_path, "rb") as file:
                    reader = pypdf.PdfReader(file)
                    if not reader.pages:
                        raise FileLoadError(tr("PDF contains no readable pages"))
                    
                    for page in reader.pages:
                        if self.isInterruptionRequested():
                            return ""
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                return text
                
            except pypdf.PdfReadError as e:
                logger.error(f"PDF read error: {e}")
                raise FileLoadError(tr('Failed to read PDF: {0}').format(e))
            except PermissionError as e:
                logger.error(f"Permission denied: {e}")
                raise FileLoadError(tr("Permission denied accessing PDF file"))
                
        except ImportError as e:
            logger.error(f"PDF processing module not found: {e}")
            raise FileLoadError(tr("PDF processing module not available"))
        except Exception as e:
            logger.error(f"Unexpected error processing PDF: {e}")
            raise FileLoadError(tr('PDF processing failed: {0}').format(e))

    def process_normal_file(self):
        """Process normal sized files with improved error handling"""
        try:
            if self.isInterruptionRequested():
                return

            text_data = ""
            file_ext = Path(self.file_path).suffix.lower()
            
            try:
                if file_ext == ".txt":
                    try:
                        with open(self.file_path, "r", encoding="utf-8") as file:
                            text_data = file.read()
                    except UnicodeDecodeError:
                        # Fallback to different encoding
                        with open(self.file_path, "r", encoding="latin-1") as file:
                            text_data = file.read()
                            
                elif file_ext == ".pdf":
                    text_data = self.extract_text_from_pdf(self.file_path)
                    
                elif file_ext == ".doc":
                    raise FileLoadError(tr("Old .doc format is not supported. Save the file as .docx first."))

                elif file_ext == ".docx":
                    text_data = self.extract_text_from_word(self.file_path)
                    
                elif file_ext in (".csv", ".xlsx", ".xls"):
                    tables = read_tables(self.file_path)
                    if not tables:
                        raise FileLoadError(tr("The table is empty"))
                    self.table_loaded.emit(self.file_path, tables)
                    return
                    
                else:
                    raise FileLoadError(tr('Unsupported file format: {0}').format(file_ext))

            except (PermissionError, OSError) as e:
                logger.error(f"File access error: {e}")
                raise FileLoadError(tr('Cannot access file: {0}').format(e))
            except UnicodeError as e:
                logger.error(f"Text encoding error: {e}")
                raise FileLoadError(tr("File contains invalid text encoding"))

            if self.isInterruptionRequested():
                return

            if not text_data.strip():
                raise FileLoadError(tr("File is empty or contains no extractable text"))

            self.file_loaded.emit(self.file_path, text_data)

        except FileLoadError as e:
            logger.error(f"File load error: {e}")
            self.file_error.emit(str(e))
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            self.file_error.emit(tr('Unexpected error loading file: {0}').format(e))

    def extract_text_from_word(self, word_path):
        try:
            import docx
            doc = docx.Document(word_path)
            if not doc.paragraphs:
                raise FileLoadError(tr("Word document contains no readable text"))
            
            text = ""
            for p in doc.paragraphs:
                if self.isInterruptionRequested():
                    return ""
                if p.text.strip():
                    text += p.text.strip() + "\n"
                    
            for table in doc.tables:
                if self.isInterruptionRequested():
                    return ""
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            text += cell.text.strip() + "\n"
                            
            if not text.strip():
                raise FileLoadError(tr("No readable text found in document"))
                
            text = re.sub(r'[^\S\n]+', ' ', text)
            text = text.replace('\n\n', '\n').strip()
            
            return text
            
        except Exception as e:
            logger.error(f"Word processing failed: {str(e)}")
            raise FileLoadError(tr('Word processing failed: {0}').format(str(e))) from e

class SentimentAnalysisThread(QThread):
    sentiment_analyzed = Signal(dict)
    offline_warning = Signal(str)
    translation_failed = Signal(str)

    def __init__(self, text_data, sentiment_mode, vader_analyzer, flair_classifier, flair_classifier_cuslang, textblob_analyzer=None, neutral_threshold=None):
        super().__init__()
        self.text_data = text_data
        self.sentiment_mode = sentiment_mode
        self.vader_analyzer = vader_analyzer
        self.flair_classifier = flair_classifier
        self.flair_classifier_cuslang = flair_classifier_cuslang
        self.textblob_analyzer = textblob_analyzer
        # VADER and TextBlob only; None for the other modes
        self.neutral_threshold = (neutral_threshold if neutral_threshold is not None
                                  else DEFAULT_THRESHOLDS.get(threshold_family(sentiment_mode)))

    def analyze_textblob(self, text, use_custom=False):
        scale = 1.0
        if use_custom and self.textblob_analyzer:
            analysis = self.textblob_analyzer.analyze(text)
            scale = analysis['scale']
            polarity = analysis['polarity']
            subjectivity = analysis['subjectivity']
        else:
            from textblob import TextBlob
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity

        positive_score = max(polarity, 0.0)
        negative_score = max(-polarity, 0.0)

        return {
            "positive_score": positive_score,
            "negative_score": negative_score,
            "neutral_score": max(0.0, 1.0 - positive_score - negative_score),
            "compound_score": polarity,
            "sentiment_label": polarity_label(polarity, self.neutral_threshold),
            "subjectivity": subjectivity,
            "scale": scale
        }
        
    def sentence_rows(self, text):
        """Per-sentence labels for TextBlob and VADER (Flair works on the whole text)"""
        mode = self.sentiment_mode
        if "Flair" in mode or ("VADER" in mode and not self.vader_analyzer):
            return []
        rows = []
        for sentence in split_sentences(text):
            if self.isInterruptionRequested():
                break
            if "VADER" in mode:
                score = self.vader_analyzer.polarity_scores(sentence)["compound"]
            else:
                score = self.analyze_textblob(sentence, "Custom" in mode)["compound_score"]
            label = polarity_label(score, self.neutral_threshold)
            rows.append({"sentence": sentence, "label": label, "score": score})
        return rows

    def run(self):
        result = {
            "positive_score": 0,
            "neutral_score": 0,
            "negative_score": 0,
            "compound_score": 0,
            "sentiment_label": tr("N/A"),
            "subjectivity": tr("N/A"),
        }

        try:
            text_to_analyze = self.text_data

            if self.sentiment_mode in ["VADER", "Flair", "TextBlob"]:
                try:
                    from langdetect import detect, DetectorFactory
                    DetectorFactory.seed = 0
                    language = detect(self.text_data)
                except Exception as e:
                    logger.error(f"Language detection error: {e}")
                    language = "en"
                if language != "en":
                    self.translation_failed.emit(
                        tr("{0} reads English text only (detected language: {1}).\nFor Indonesian text choose one of the 'Indonesia' modes.").format(self.sentiment_mode, language))
                    return

            if self.sentiment_mode == "TextBlob":
                result.update(self.analyze_textblob(text_to_analyze))
            elif self.sentiment_mode == "TextBlob (Custom Lexicon)":
                result.update(self.analyze_textblob(text_to_analyze, True))

            elif self.sentiment_mode in ("VADER", "VADER (Custom Lexicon)"):
                if not self.vader_analyzer:
                    raise ValueError(tr("VADER is not initialized"))
                sentiment = self.vader_analyzer.polarity_scores(text_to_analyze)
                compound = sentiment["compound"]
                result.update({
                    "positive_score": sentiment["pos"],
                    "negative_score": sentiment["neg"],
                    "neutral_score": sentiment["neu"],
                    "compound_score": compound,
                    "sentiment_label": polarity_label(compound, self.neutral_threshold),
                })

            elif self.sentiment_mode in ("Flair", "Flair (Custom Model)"):
                from flair.data import Sentence
                classifier = (self.flair_classifier if self.sentiment_mode == "Flair"
                              else self.flair_classifier_cuslang)
                if classifier is None:
                    raise ValueError(tr("The Flair model is not loaded"))
                sentence = Sentence(text_to_analyze)
                classifier.predict(sentence)
                if not sentence.labels:
                    raise ValueError(tr("The model produced no label"))
                result.update(flair_result(sentence.labels[0].value, sentence.labels[0].score))

            if self.neutral_threshold is not None:
                result["threshold"] = self.neutral_threshold
            try:
                result["rows"] = self.sentence_rows(text_to_analyze)
            except Exception as e:
                logger.error(f"Sentence-level sentiment failed: {e}")
            self.sentiment_analyzed.emit(result)

        except Exception as e:
            # a failed analysis is an error message, never a result that can be exported
            logger.error(f"Sentiment analysis error: {e}", exc_info=True)
            self.translation_failed.emit(tr('Analysis failed: {0}').format(e))

class WordCloudGeneratorThread(QThread):
    """Thread for generating word clouds"""
    progress = Signal(int)
    finished = Signal(object)
    error = Signal(str)

    def __init__(self, text, wc_params, simplify=None):
        super().__init__()
        self.text = text
        self.wc_params = wc_params
        self.simplify = simplify  # (mode, exceptions) or None

    def run(self):
        try:
            if self.simplify:
                from .simplify import build_simplifier
                self.text = build_simplifier(self.text, *self.simplify).apply(self.text)
            if len(self.text) > 100000:
                chunk_size = 10000
                chunks = []
                start = 0
                while start < len(self.text):
                    end = start + chunk_size
                    while end < len(self.text) and not self.text[end].isspace():
                        end += 1
                    chunks.append(self.text[start:end])
                    start = end
                frequencies = {}
                
                for i, chunk in enumerate(chunks):
                    if self.isInterruptionRequested():
                        return
                        
                    chunk_freqs = MPWordCloud._process_chunk(
                        chunk, self.wc_params.get('stopwords'),
                        self.wc_params.get('regexp'), self.wc_params.get('normalize_plurals', True))
                    
                    for word, freq in chunk_freqs.items():
                        frequencies[word] = frequencies.get(word, 0) + freq
                        
                    progress = int((i + 1) / len(chunks) * 100)
                    self.progress.emit(progress)
                    
                wordcloud = WordCloud(**self.wc_params)
                wordcloud.generate_from_frequencies(frequencies)
            else:
                wordcloud = WordCloud(**self.wc_params)
                wordcloud.generate(self.text)
                frequencies = wordcloud.process_text(self.text)
                self.progress.emit(100)

            wordcloud.counts_ = dict(frequencies)  # what the cloud counted, for the statistics window
            self.finished.emit(wordcloud)
            
        except Exception as e:
            self.error.emit(str(e))

class CustomFileLoaderThread(QThread):
    file_loaded = Signal(object, bool)

    def __init__(self, file_path, file_type):
        super().__init__()
        self.file_path = file_path
        self.file_type = file_type

    def run(self):
        try:
            if self.file_type == "lexicon":
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                self.vader_analyzer = CustomVaderSentimentIntensityAnalyzer(custom_lexicon_file=self.file_path)
                self.file_loaded.emit(self.file_path, True)

            elif self.file_type == "TextBlob (Custom Lexicon)":
                from textblob import TextBlob
                self.textblob_analyzer = CustomTextBlobSentimentAnalyzer(self.file_path)
                self.file_loaded.emit(self.file_path, True)

            elif self.file_type == "model":
                from flair.models import TextClassifier
                from flair.data import Sentence
                try:
                    model = TextClassifier.load(self.file_path)
                    test = Sentence("test")
                    model.predict(test)
                    if not test.labels:
                        raise ValueError(tr("Model is not a valid sentiment classifier"))
                    self.file_loaded.emit(model, True)
                except Exception as e:
                    self.file_loaded.emit(tr('Invalid sentiment model: {0}').format(str(e)), False)

        except Exception as e:
            self.file_loaded.emit(str(e), False)

class MPWordCloud(WordCloud):
    """Thread-enabled WordCloud for large texts"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generator_thread = None
        
    @staticmethod
    def _process_chunk(chunk, stopwords=None, regexp=None, normalize_plurals=True):
        """Static method to process text chunks with stopwords support"""
        temp_wc = WordCloud(stopwords=stopwords, regexp=regexp, normalize_plurals=normalize_plurals)
        return temp_wc.process_text(chunk)

    def generate_threaded(self, text, progress_callback=None, finished_callback=None, error_callback=None,
                          simplify=None):
        """Generate word cloud using threading"""
        wc_params = {
            'width': self.width,
            'height': self.height,
            'background_color': self.background_color,
            'mask': self.mask,
            'max_words': self.max_words,
            'min_font_size': self.min_font_size,
            'font_path': self.font_path,
            'colormap': self.colormap,
            'scale': self.scale,
            'stopwords': self.stopwords,
            'regexp': self.regexp,
            'normalize_plurals': self.normalize_plurals,
        }
        
        self.generator_thread = WordCloudGeneratorThread(text, wc_params, simplify)
        
        if progress_callback:
            self.generator_thread.progress.connect(progress_callback)
        if finished_callback:    
            self.generator_thread.finished.connect(finished_callback)
        if error_callback:
            self.generator_thread.error.connect(error_callback)
            
        self.generator_thread.start()
        return self

class SummarizeThread(QThread):
    summary_ready = Signal(object)
    error_occurred = Signal(str)

    def __init__(self, text, stopwords=None):
        super().__init__()
        self.text = text
        self.stopwords = stopwords

    def run(self):
        try:
            from sumy.models.dom import ObjectDocumentModel, Paragraph, Sentence
            from sumy.nlp.tokenizers import Tokenizer
            from sumy.summarizers.lsa import LsaSummarizer

            tokenizer = Tokenizer("english")
            units = split_sentences(self.text)
            document = ObjectDocumentModel([Paragraph([Sentence(unit, tokenizer) for unit in units])])
            summarizer = LsaSummarizer()
            if self.stopwords:
                summarizer.stop_words = frozenset(self.stopwords)
            summary = summarizer(document, 5)
            original = [str(sentence) for sentence in document.sentences]
            chosen = [(original.index(str(sentence)) + 1, str(sentence)) for sentence in summary]
            self.summary_ready.emit({"sentences": chosen, "total": len(original)})
        except Exception as e:
            self.error_occurred.emit(str(e))
