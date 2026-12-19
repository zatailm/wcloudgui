"""The main window"""

import numpy as np
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import threading
from PIL import Image
from PySide6.QtCore import QEvent, QLocale, QMutex, QSettings, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox, QTabWidget, QTextEdit, QVBoxLayout, QWidget
from datetime import datetime
from functools import cached_property, partial
from html import escape
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from pathlib import Path
from wordcloud import STOPWORDS
from .i18n import LANG, LANGUAGES, save_language, tr
from .core import APP_VERSION, AppConstants, ICON_PATH, is_connected, logger, logo_path
from .dialogs import DialogFactory, InSetRulesDialog, TableColumnDialog, WordListDialog, framed
from .infotext import ABOUT_HTML, MODE_HINTS, SENTIMENT_INFO_HTML
from .downloads import DOWNLOADS, DownloadMonitor, MODE_DOWNLOAD, is_downloaded
from .reports import ReportWindow, ResultPanel, html_table, report_html
from .sentiment import CustomTextBlobSentimentAnalyzer, CustomVaderSentimentIntensityAnalyzer, DEFAULT_RULES, DEFAULT_THRESHOLDS, INDOROBERTA_MODEL, describe_rules, describe_threshold, is_default_rules, lexicon_terms, rules_from_json, rules_to_json, sentiment_export, sentiment_sections, threshold_family, threshold_text, thresholds_from_json
from .services import ButtonStateManager, CacheManager, CustomWarningHandler, LazyLoader, PerformanceMonitor, ResourceManager, ThreadManager, WarningEmitter
from .simplify import CLITIC_LABEL, DEFAULT_EXCEPTIONS, MODES as SIMPLIFY_MODES, build_simplifier, clitic_map, describe as describe_simplify, exceptions_from_json, exceptions_to_json, sastrawi_available
from .text import CACHED_FUNCTIONS, NLTK_TOKENIZER, TEXT_LANGUAGES, WORD_PATTERN, indonesian_stopwords, missing_nltk, set_line_units, split_sentences, text_statistics, wordcloud_statistics
from .threads import CustomFileLoaderThread, FileLoaderThread, FlairModelLoaderThread, ImportThread, IndonesianSentimentThread, MPWordCloud, SentimentAnalysisThread, SummarizeThread
from .topics_tab import TopicAnalysisTab
from .validation_tab import ValidationTab


TEXT_SIZES = {tr("Compact"): 11, tr("Small"): 12, tr("Normal"): 14, tr("Large"): 16}  # point size of the interface font
DEFAULT_TEXT_SIZE = tr("Normal")
TEXT_SIZE_LABELS = {tr("Compact"): tr("Compact"), tr("Small"): tr("Small"), tr("Normal"): tr("Normal"), tr("Large"): tr("Large")}
SUPPORTED_SUFFIXES = (".txt", ".pdf", ".doc", ".docx", ".csv", ".xlsx", ".xls")

CONNECTION_TIP = (tr("Internet: not checked. Click to check. This opens a brief connection to 8.8.8.8 "
                  "(a public DNS server) and sends none of your data."))


class MainClass(QMainWindow):
    simplify_mode = "none"  # word simplification chosen in the Data tab
    simplify_exceptions = tuple(DEFAULT_EXCEPTIONS)
    simplify_active = ("none", tuple(DEFAULT_EXCEPTIONS))  # what the running analysis uses
    wc_stats_window = None
    wc_context = {}
    _simplifier_cache = None

    connection_checked = Signal(bool)

    def __init__(self):
        super().__init__()
        
        self.settings = QSettings("Textplora", "Textplora")  # kept between sessions
        self._shortcuts = []

        # Inisialisasi statusbar dengan indikator koneksi
        self.setup_statusbar()
        
        # Inisialisasi dasar
        self.active_threads = []
        self.threads_mutex = QMutex()
        
        # Gunakan konstanta dari AppConstants
        self.sentiment_mode = AppConstants.SENTIMENT_MODES[0]  # Default ke mode pertama
        self.source_info = {}
        self.nltk_declined = set()
        self.flair_pending_text = None  # text to analyze once Flair has loaded
        self.inset_rules = dict(DEFAULT_RULES)  # berlaku selama aplikasi terbuka
        self.neutral_thresholds = dict(DEFAULT_THRESHOLDS)  # VADER and TextBlob, selama aplikasi terbuka
        
        self.perf_monitor = PerformanceMonitor()
        
        self.resource_manager = ResourceManager()
        self.lazy_loader = LazyLoader()
        
        # Inisialisasi cache manager
        self.cache_manager = CacheManager()
        
        # Daftarkan fungsi-fungsi yang menggunakan lru_cache
        self.register_cached_functions()
        
        # Mulai pemantauan memori
        # no automatic cache clearing; the Clear Cache button remains
        
        self.vectorizer = None  # created on first analysis
        self.tfidf = None
        self.lda_model = None
        self.nmf_model = None
        self.bert_model = None
        
        
        self._init_basic()
        self._setup_lazy_loading()
        
        QThreadPool.globalInstance().setMaxThreadCount(3)
        
        self.text_data = ""
        self.additional_stopwords = set()
        self.custom_color_palettes = {}
        self.flair_classifier = None
        self.flair_classifier_cuslang = None
        self.mask_path = ""
        self.current_figure = None
        self.custom_lexicon_path = None
        self.custom_textblob_lexicon_path = None
        self.textblob_analyzer = None
        self.custom_vader_analyzer = None
        self.last_wordcloud = None
        self.flair_loader_thread = None
        
        self.import_thread = None
        self.active_threads = []
        self.threads_mutex = QMutex()
        
        self.setWindowIcon(QIcon(str(ICON_PATH)))
        self.setup_thread_management()
        self.init_analyzers()
        
        self.progress_states = {
            'keywords': {'color': 'red', 'text': tr('Extracting keywords')},
            'file': {'color': 'blue', 'text': tr('Loading file')},
            'topics': {'color': 'yellow', 'text': tr('Analyzing topics')},
            'model': {'color': 'green', 'text': tr('Loading model')},
            'wordcloud': {'color': 'purple', 'text': tr('Generating word cloud')}
        }
        
        self.initUI()
        self.download_monitor = DownloadMonitor(self)
        self.update_mode_tooltips()
        self.setup_timers()
        self._init_imports()

        self.warning_emitter = WarningEmitter()
        self.warning_handler = CustomWarningHandler(self.warning_emitter)
        self.warning_emitter.token_warning.connect(self.show_token_warning)

        import warnings
        warnings.showwarning = self.warning_handler.handle_warning        

        self.button_manager = ButtonStateManager(self)
        self.load_settings()

    def setup_statusbar(self):
        """Setup statusbar dengan indikator koneksi"""
        statusbar = self.statusBar()
        statusbar.setStyleSheet("""
            QStatusBar {
                border-top: 1px solid #c0c0c0;
                background: transparent;
                color: palette(window-text);
                padding: 2px;
                font-size: 9pt;
            }
            QStatusBar QLabel { color: palette(window-text); }
        """)
        
        # Buat indikator koneksi
        # Textplora does not contact any server by itself to test the connection:
        # the indicator is checked only when the user clicks it.
        self.connection_indicator = QPushButton()
        self.connection_indicator.setFlat(True)
        self.connection_indicator.setFixedSize(20, 20)
        self.connection_indicator.setIcon(QIcon(self.get_connection_icon("unknown")))
        self.connection_indicator.setToolTip(CONNECTION_TIP)
        self.connection_indicator.clicked.connect(self.update_connection_status)
        self.connection_label = QLabel(tr("Internet: not checked (click the dot)"))
        self.connection_label.setToolTip(CONNECTION_TIP)
        self._checking_connection = False
        self.connection_checked.connect(self._show_connection_status)
        
        # Tambahkan widget ke statusbar
        statusbar.addPermanentWidget(self.connection_label)
        statusbar.addPermanentWidget(self.connection_indicator)
        
        # Set pesan default
        statusbar.showMessage(tr("Ready"))
    
    def update_connection_status(self):
        """Periksa koneksi di latar belakang agar antarmuka tidak macet"""
        if self._checking_connection:
            return
        self._checking_connection = True

        def check():
            status = is_connected()
            try:
                self.connection_checked.emit(status)
            except RuntimeError:
                pass  # window already destroyed

        threading.Thread(target=check, daemon=True).start()

    def _show_connection_status(self, connected):
        self._checking_connection = False
        status = "connected" if connected else "disconnected"
        self.connection_indicator.setIcon(QIcon(self.get_connection_icon(status)))
        self.connection_label.setText(tr("Internet: connected") if connected else tr("Internet: no connection"))
        self.connection_indicator.setToolTip(
            (tr("Internet connected") if connected else tr("No internet connection"))
            + tr(" (checked when you clicked). Click to check again."))
    
    def get_connection_icon(self, status):
        """Generate ikon koneksi menggunakan QPainter"""
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.transparent)
        
        try:
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            
            if status == "connected":
                # Gambar ikon koneksi aktif (lingkaran hijau)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#2ecc71"))  # Hijau
                painter.drawEllipse(2, 2, 12, 12)
            elif status == "unknown":
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#95a5a6"))  # Abu-abu: belum diperiksa
                painter.drawEllipse(2, 2, 12, 12)
            else:
                # Gambar ikon tidak terkoneksi (lingkaran merah)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor("#e74c3c"))  # Merah
                painter.drawEllipse(2, 2, 12, 12)
        finally:
            painter.end()
            
        return pixmap


    def _init_basic(self):
        """Initialize basic components"""
        self.text_data = ""
        self.additional_stopwords = set()
        self.custom_color_palettes = {}
        self.setup_thread_management()
        
    def _setup_lazy_loading(self):
        """Configure lazy loading for heavy dependencies"""
        self._vader = None
        self._flair = None
        self._textblob = None
        
    @cached_property
    def vader_analyzer(self):
        """Lazy load VADER analyzer"""
        if not self._vader:
            VaderAnalyzer = self.lazy_loader.load('vaderSentiment.vaderSentiment', 'SentimentIntensityAnalyzer')
            if VaderAnalyzer:
                self._vader = VaderAnalyzer()
        return self._vader


    def _init_imports(self):
        """Pre-initialize heavy imports in background with proper cleanup"""
        if self.import_thread is not None:
            return
            
        self.import_thread = ImportThread()
        self.import_thread.finished.connect(self._cleanup_import_thread)
        self.add_managed_thread(self.import_thread)
        self.import_thread.start()
        
    def _cleanup_import_thread(self):
        """Cleanup import thread when finished"""
        if self.import_thread:
            try:
                self.import_thread.stop()
                self.remove_managed_thread(self.import_thread)
                self.import_thread.deleteLater()
            finally:
                self.import_thread = None

    def add_managed_thread(self, thread):
        """Add thread to managed threads list"""
        self.threads_mutex.lock()
        try:
            self.active_threads.append(thread)
        finally:
            self.threads_mutex.unlock()

    def remove_managed_thread(self, thread):
        """Remove thread from managed threads list"""
        self.threads_mutex.lock()
        try:
            if thread in self.active_threads:
                self.active_threads.remove(thread)
        finally:
            self.threads_mutex.unlock()

    def setup_thread_management(self):
        """Setup thread management and cleanup mechanisms"""
        self.thread_manager = ThreadManager()
        
        # Connect application aboutToQuit signal to thread cleanup
        QApplication.instance().aboutToQuit.connect(self.cleanup_threads)

    def init_analyzers(self):
        """Initialize analyzers with caching"""
        from functools import lru_cache
        
        @lru_cache(maxsize=32)
        def get_vader_analyzer():
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            return SentimentIntensityAnalyzer()
            
        self.vader_analyzer = get_vader_analyzer()
        self.sentiment_mode = "TextBlob"
        
    def set_progress(self, state_key, visible=True, progress=None):
        """Enhanced progress bar control"""
        if not hasattr(self, 'unified_progress_bar'):
            return
            
        state = self.progress_states.get(state_key)
        if not state:
            return

        if visible:
            if state_key == 'file':
                pass
            elif state_key == 'model':
                self.sentiment_button.setEnabled(False)
            elif state_key == 'wordcloud':
                self.generate_wordcloud_button.setEnabled(False)
            elif state_key == 'topics':
                self.topic_tab.analyze_topics_btn.setEnabled(False)
            elif state_key == 'keywords':
                self.topic_tab.extract_keywords_btn.setEnabled(False)
                
            self.unified_progress_bar.setVisible(True)
            self.set_progress_style(state['color'])
            
            if progress is not None:
                self.progress_timer.stop()
                self.unified_progress_bar.setValue(int(progress))
            else:
                if not self.progress_timer.isActive():
                    self.unified_progress_bar.setValue(0)
                    self.progress_timer.start()
        else:
            has_text = bool(self.text_data)
            if state_key == 'file':
                self.load_file_button.setEnabled(True)
            elif state_key == 'model':
                self.sentiment_button.setEnabled(has_text)
            elif state_key == 'wordcloud':
                self.generate_wordcloud_button.setEnabled(has_text)
            elif state_key == 'topics':
                self.topic_tab.analyze_topics_btn.setEnabled(has_text)
            elif state_key == 'keywords':
                self.topic_tab.extract_keywords_btn.setEnabled(has_text)
            
            self.progress_timer.stop()
            self.unified_progress_bar.setValue(0)
            self.unified_progress_bar.setVisible(False)
            
        QApplication.processEvents()

    def set_progress_style(self, color):
        """Set progress bar color and style for indeterminate animation"""
        chunk_color = {
            'red': 'rgba(215, 0, 0, 0.2)',
            'blue': 'rgba(0, 120, 215, 0.2)', 
            'yellow': 'rgba(255, 255, 0, 0.2)',
            'green': 'rgba(0, 215, 0, 0.2)',
            'purple': 'rgba(160, 32, 240, 0.2)'
        }.get(color, 'rgba(0, 120, 215, 0.2)')

        style = f"""
            QProgressBar {{
                border: none;
                background: transparent;
                padding: 0px;
                margin: 0px;
            }}
            
            QProgressBar::chunk {{
                width: 1px;
                background: {chunk_color};
            }}
        """
        self.unified_progress_bar.setStyleSheet(style)

    def setup_timers(self):
        """Setup and optimize timers"""
        self.cleanup_timer = QTimer(self)
        # Jalankan cleanup setiap 30 detik
        self.cleanup_timer.timeout.connect(self.thread_manager.cleanup_finished)
        self.cleanup_timer.start(30000)  # 30 detik
        # STOP is active only while a process or a download is running
        self.stop_timer = QTimer(self)
        self.stop_timer.timeout.connect(self.refresh_stop_button)
        self.stop_timer.start(400)

    def refresh_stop_button(self):
        running = bool(self.thread_manager.active_threads) or bool(self.active_threads) \
            or bool(self.download_monitor.active) or self.unified_progress_bar.isVisible()
        if self.panic_button.isEnabled() != running:
            self.panic_button.setEnabled(running)
        
    def initUI(self):
        self.setWindowTitle(f"Textplora (v{APP_VERSION})")
        self.setMinimumSize(1000, 620)
        self.setAcceptDrops(True)
        self.resize_to_default()
        self.apply_text_size(DEFAULT_TEXT_SIZE)

        layout = QVBoxLayout()
        layout.setContentsMargins(12, 10, 12, 6)
        layout.setSpacing(10)

        # File name and progress bar stay visible above every tab
        self.filename_container = QFrame()
        self.filename_container.setStyleSheet("QFrame { border: 1px solid #c0c0c0; border-radius: 4px; }")
        self.filename_container.setFixedHeight(32)
        filename_layout = QHBoxLayout(self.filename_container)
        filename_layout.setContentsMargins(8, 0, 8, 0)

        self.unified_progress_bar = QProgressBar(self.filename_container)
        self.unified_progress_bar.setRange(0, 100)
        self.unified_progress_bar.setTextVisible(False)
        self.unified_progress_bar.setVisible(False)

        file_caption = QLabel(tr("File:"))
        file_caption.setStyleSheet("QLabel { border: none; font-weight: bold; }")
        filename_layout.addWidget(file_caption)
        self.file_name = QLineEdit()
        self.file_name.setReadOnly(True)
        self.file_name.setFrame(False)
        self.file_name.setPlaceholderText(tr("No file selected"))
        self.file_name.setStyleSheet("QLineEdit { border: none; background: transparent; }")
        filename_layout.addWidget(self.file_name)
        self.file_name.raise_()
        self.filename_container.installEventFilter(self)
        layout.addWidget(self.filename_container)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._create_data_tab(), tr("Data"))
        self.tabs.addTab(self._create_wordcloud_tab(), tr("Word Cloud"))
        self.tabs.addTab(self._create_sentiment_tab(), tr("Sentiment"))
        self.topic_tab = TopicAnalysisTab(parent=self)
        self.tabs.addTab(self.topic_tab, tr("Topics && Keywords"))
        self.validation_tab = ValidationTab(parent=self)
        self.tabs.addTab(self.validation_tab, tr("Validation"))
        layout.addWidget(self.tabs, 1)

        button_layout = QHBoxLayout()
        self.about_button = self._button(tr("About"), self.show_about)
        self.clear_cache_button = self._button(tr("Clear Cache"), self.clear_caches,
                                               tr("Manually clear all cached data to free memory"))
        self.reset_settings_button = self._button(
            tr("Reset Settings"), self.reset_settings,
            tr("Return the InSet rules, neutral thresholds, text size, mode and window size to their defaults."))
        self.text_size_label = QLabel(tr("Text size:"), self)
        self.text_size_combo = QComboBox(self)
        for size_name, size_label in TEXT_SIZE_LABELS.items():
            self.text_size_combo.addItem(size_label, size_name)  # the English name stays the stored value
        self.set_text_size(DEFAULT_TEXT_SIZE)
        self.text_size_combo.setToolTip(tr("Size of the text in the whole program."))
        self.text_size_combo.currentIndexChanged.connect(lambda _index: self.on_text_size_changed(self.text_size_name()))
        self.ui_language_label = QLabel(tr("Language:"), self)
        self.ui_language_combo = QComboBox(self)
        for code, name in LANGUAGES.items():
            self.ui_language_combo.addItem(name, code)
        self.ui_language_combo.setCurrentIndex(max(0, self.ui_language_combo.findData(LANG)))
        self.ui_language_combo.setToolTip(tr("Language of the program. The change applies after a restart."))
        self.ui_language_combo.currentIndexChanged.connect(lambda _index: self.on_ui_language_changed())
        self.panic_button = self._button(tr("STOP"), self.stop_all_processes)
        self.panic_button.setStyleSheet(
            "QPushButton { background-color: #ff6666; color: black; border-radius: 6px; padding: 6px; }"
            "QPushButton:disabled { background-color: #6b6b6b; color: #b5b5b5; }")
        self.panic_button.setToolTip(tr("Stops the running process. Available only while something is running."))
        self.panic_button.setEnabled(False)
        self.quit_button = self._button(tr("Exit"), self.close)
        for button in (self.about_button, self.clear_cache_button, self.reset_settings_button,
                       self.panic_button, self.quit_button):
            button.setMinimumWidth(100)
        button_layout.addWidget(self.about_button)
        button_layout.addWidget(self.clear_cache_button)
        button_layout.addWidget(self.reset_settings_button)
        button_layout.addWidget(self.text_size_label)
        button_layout.addWidget(self.text_size_combo)
        button_layout.addWidget(self.ui_language_label)
        button_layout.addWidget(self.ui_language_combo)
        button_layout.addStretch()
        button_layout.addWidget(self.panic_button)
        button_layout.addWidget(self.quit_button)
        layout.addLayout(button_layout)

        self.progress_timer = QTimer()
        self.progress_timer.timeout.connect(self._update_progress_animation)
        self.progress_timer.setInterval(20)

        QTimer.singleShot(100, self.load_colormaps)
        QTimer.singleShot(100, self.load_matplotlib_fonts)
        self.setup_shortcuts()

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def _button(self, text, slot, tooltip="", enabled=True):
        button = QPushButton(text, self)
        button.clicked.connect(slot)
        button.setToolTip(tooltip)
        button.setEnabled(enabled)
        return button

    def _create_data_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        self.load_file_button = self._button(
            tr("Load Text File"), self.open_file,
            tr("Supports TXT, CSV, XLS/XLSX, PDF and DOCX. Shortcut: Ctrl+O (Cmd+O on Mac). "
            "You can also drag a file onto the window."))
        self.summarize_button = self._button(
            tr("Summarize"), self.summarize_text, tr("Extractive summary (LSA)."), False)
        self.text_stats_button = self._button(
            tr("View Text Statistics"), self.text_analysis_report, enabled=False)
        for button in (self.load_file_button, self.summarize_button, self.text_stats_button):
            row.addWidget(button)
        layout.addLayout(row)

        language_row = QHBoxLayout()
        language_row.addWidget(QLabel(tr("Text Language:"), self))
        self.language_combo = QComboBox(self)
        for name, code in TEXT_LANGUAGES.items():
            self.language_combo.addItem(name, code)
        self.language_combo.setToolTip(
            tr("Language of the loaded text. It sets the stopwords for the word cloud,\n"
            "statistics, topics, keywords and summary. Detected when a file is loaded."))
        language_row.addWidget(self.language_combo, 1)
        self.units_check = QCheckBox(tr("One line = one unit"), self)
        self.units_check.setToolTip(
            tr("Tick for survey answers or comments written one per line.\n"
            "Each line is then analyzed as one unit, whatever its punctuation."))
        self.units_check.toggled.connect(self.set_analysis_units)
        language_row.addWidget(self.units_check)
        layout.addLayout(language_row)

        layout.addWidget(QLabel(tr("Custom stopwords (used by all analyses except sentiment):"), self))
        stopword_row = QHBoxLayout()
        self.stopword_entry = QTextEdit(self)
        self.stopword_entry.setFixedHeight(70)
        self.stopword_entry.setPlaceholderText(tr("Separate words with spaces or new lines (optional)"))
        stopword_row.addWidget(self.stopword_entry)
        self.load_stopwords_btn = self._button(
            tr("Load from file..."), self.load_stopwords_file,
            tr("Read stopwords from a .txt file (separated by spaces or new lines) and add them to the box."))
        self.load_stopwords_btn.setMinimumWidth(130)
        stopword_row.addWidget(self.load_stopwords_btn)
        layout.addLayout(stopword_row)

        simplify_row = QHBoxLayout()
        simplify_row.addWidget(QLabel(tr("Word simplification:"), self))
        self.simplify_combo = QComboBox(self)
        self.simplify_combo.addItem(tr("None"), "none")
        self.simplify_combo.addItem(tr("Remove clitics ({0})").format(CLITIC_LABEL), "clitics")
        self.simplify_combo.addItem(tr("Stemming (Sastrawi)"), "stemming")
        if not sastrawi_available():
            try:
                self.simplify_combo.model().item(2).setEnabled(False)
            except Exception as e:
                logger.warning(f"Could not disable the stemming choice: {e}")
        self.simplify_combo.currentIndexChanged.connect(lambda _index: self.on_simplify_changed())
        simplify_row.addWidget(self.simplify_combo, 1)
        self.simplify_exceptions_button = self._button(
            tr("Exceptions..."), self.edit_simplify_exceptions,
            tr("Words that are never changed. The list is recorded in the reports."), enabled=False)
        simplify_row.addWidget(self.simplify_exceptions_button)
        layout.addLayout(simplify_row)
        self.language_combo.currentIndexChanged.connect(lambda _index: self.update_simplify_controls())
        self.update_simplify_controls()

        self.data_tabs = QTabWidget()
        self.text_preview = QPlainTextEdit(self)
        self.text_preview.setReadOnly(True)
        self.text_preview.setPlaceholderText(
            tr("Load a file to see its content here.\nYou can also drag a file onto this window."))
        self.data_tabs.addTab(self.text_preview, tr("Full Text"))
        self.summary_view = ResultPanel(tr("Press Summarize to create a summary"))
        self.data_tabs.addTab(self.summary_view, tr("Summary"))
        self.stats_view = ResultPanel(tr("Press View Text Statistics to create the report"))
        self.data_tabs.addTab(self.stats_view, tr("Statistics"))
        layout.addWidget(self.data_tabs, 1)
        return page

    def _create_wordcloud_tab(self):
        settings = QWidget()
        grid = QGridLayout(settings)
        grid.setVerticalSpacing(10)

        self.color_theme = QComboBox(self)
        self.color_theme.setToolTip(tr("Color palette of the word cloud."))
        self.custom_palette_button = self._button(tr("Custom"), self.create_custom_palette)
        self.bg_color = QComboBox(self)
        self.bg_color.addItems(["white", "black", "gray", "blue", "red", "yellow"])
        self.custom_bg_color_button = self._button(tr("Custom"), self.select_custom_bg_color)

        self.title_entry = QLineEdit(self)
        self.title_entry.setPlaceholderText(tr("Enter title (optional)"))
        self.title_font_size = QSpinBox(self)
        self.title_font_size.setRange(8, 72)
        self.title_font_size.setValue(14)
        self.title_position = QComboBox(self)
        self.title_position.addItems(["Left", "Center", "Right"])
        self.title_position.setCurrentText("Center")

        self.font_choice = QComboBox(self)
        self.font_choice.addItem("Default")
        # long font names must not widen the whole panel
        self.font_choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.font_choice.setMinimumContentsLength(12)
        self.min_font_size_input = QSpinBox(self)
        self.min_font_size_input.setValue(11)
        self.max_words_input = QSpinBox(self)
        self.max_words_input.setMaximum(10000)
        self.max_words_input.setValue(200)

        self.mask_path_label = QLineEdit(tr("default (rectangle)"), self)
        self.mask_path_label.setReadOnly(True)
        self.mask_path_label.setFrame(False)
        self.mask_path_label.setStyleSheet("QLineEdit { border: none; background: transparent; }")
        self.mask_button = self._button(
            tr("Load Mask"), self.choose_mask, tr("Shape the cloud with an image; white areas stay empty."))
        self.reset_mask_button = self._button(tr("Remove Mask"), self.reset_mask)

        rows = [
            (tr("Color theme:"), self.color_theme, self.custom_palette_button),
            (tr("Background:"), self.bg_color, self.custom_bg_color_button),
            (tr("Title:"), self.title_entry, None),
            (tr("Title size:"), framed(self.title_font_size), None),
            (tr("Title position:"), self.title_position, None),
            (tr("Font:"), self.font_choice, None),
            (tr("Min. font size:"), framed(self.min_font_size_input), None),
            (tr("Max. words:"), framed(self.max_words_input), None),
            (tr("Mask image:"), self.mask_path_label, None),
        ]
        for index, (label, widget, extra) in enumerate(rows):
            grid.addWidget(QLabel(label, self), index, 0)
            grid.addWidget(widget, index, 1, 1, 1 if extra else 2)
            if extra:
                grid.addWidget(extra, index, 2)
        mask_row = QHBoxLayout()
        mask_row.addWidget(self.mask_button)
        mask_row.addWidget(self.reset_mask_button)
        grid.addLayout(mask_row, len(rows), 0, 1, 3)
        grid.setRowStretch(len(rows) + 1, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(settings)
        scroll.setFixedWidth(400)

        preview = QWidget()
        preview_layout = QVBoxLayout(preview)
        self.cloud_figure = Figure(facecolor="white")
        self.cloud_canvas = FigureCanvasQTAgg(self.cloud_figure)
        self.show_cloud_placeholder()
        preview_layout.addWidget(self.cloud_canvas, 1)
        buttons = QHBoxLayout()
        self.generate_wordcloud_button = self._button(
            tr("Generate Word Cloud"), self.generate_wordcloud, enabled=False)
        self.save_wc_button = self._button(tr("Save Word Cloud"), self.save_wordcloud, enabled=False)
        self.wc_stats_button = self._button(
            tr("Word Cloud Statistics"), self.show_wordcloud_statistics,
            tr("Word frequencies and other figures for the word cloud on screen."), enabled=False)
        buttons.addWidget(self.generate_wordcloud_button)
        buttons.addWidget(self.save_wc_button)
        buttons.addWidget(self.wc_stats_button)
        preview_layout.addLayout(buttons)

        page = QWidget()
        layout = QHBoxLayout(page)
        layout.addWidget(scroll)
        layout.addWidget(preview, 1)
        return page

    def _create_sentiment_tab(self):
        page = QWidget()
        grid = QGridLayout(page)
        grid.setVerticalSpacing(12)

        grid.addWidget(QLabel(tr("Analysis Mode:"), self), 0, 0)
        self.sentiment_mode_combo = QComboBox(self)
        # The visible label may differ from the internal mode name (item data)
        for mode in AppConstants.SENTIMENT_MODES:
            label = tr('{0} (English only)').format(mode) if mode in ("TextBlob", "VADER", "Flair") else mode
            self.sentiment_mode_combo.addItem(label, mode)
        self.sentiment_mode_combo.currentIndexChanged.connect(
            lambda _: self.change_sentiment_mode(self.sentiment_mode_combo.currentData()))
        grid.addWidget(self.sentiment_mode_combo, 0, 1)
        self.sentiment_mode_info_button = self._button(tr("Info"), self.show_sentiment_mode_info)
        grid.addWidget(self.sentiment_mode_info_button, 0, 2)

        row = QHBoxLayout()
        self.custom_lexicon_button = self._button(tr("Load Lexicon"), self.load_custom_lexicon, enabled=False)
        self.custom_model_button = self._button(tr("Load Model"), self.load_custom_model, enabled=False)
        row.addWidget(self.custom_lexicon_button)
        row.addWidget(self.custom_model_button)
        self.rules_button = self._button(
            tr("InSet Rules (default)..."), self.edit_inset_rules,
            tr("Negators, contrast words and multipliers used by the InSet mode."), enabled=False)
        row.addWidget(self.rules_button)
        self.threshold_label = QLabel(tr("Neutral threshold:"))
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setRange(0.0, 0.95)
        self.threshold_spin.setEnabled(False)
        self.threshold_spin.valueChanged.connect(self.on_threshold_changed)
        row.addWidget(self.threshold_label)
        self.threshold_spin.setLocale(QLocale(QLocale.English))  # decimal point, as in the reports
        self.threshold_spin.setMinimumWidth(80)
        self.threshold_box = framed(self.threshold_spin)
        row.addWidget(self.threshold_box)
        row.addStretch()
        grid.addLayout(row, 1, 0, 1, 3)

        self.mode_hint = QLabel()
        self.mode_hint.setWordWrap(True)
        grid.addWidget(self.mode_hint, 2, 0, 1, 3)

        self.sentiment_button = self._button(tr("Analyze Sentiment"), self.analyze_sentiment, enabled=False)
        grid.addWidget(self.sentiment_button, 3, 0, 1, 3)
        self.sentiment_results = ResultPanel(tr("Sentiment results appear here"))
        grid.addWidget(self.sentiment_results, 4, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(4, 1)
        self.update_sentiment_controls(AppConstants.SENTIMENT_MODES[0])
        return page

    def clear_data_results(self):
        self.summary_view.clear()
        self.stats_view.clear()
        self.data_tabs.setCurrentIndex(0)

    def clear_sentiment_results(self):
        self.sentiment_results.clear()


    def eventFilter(self, obj, event):
        """Keep the progress bar as large as the file name box"""
        if event.type() == QEvent.Resize and obj is getattr(self, "filename_container", None):
            self.unified_progress_bar.setGeometry(0, 0, obj.width(), obj.height())
        return super().eventFilter(obj, event)

    def show_cloud_placeholder(self):
        self.cloud_figure.clear()
        self.cloud_figure.text(0.5, 0.5, tr("Press 'Generate Word Cloud'\nto see the preview here"),
                               ha="center", va="center", fontsize=13, color="#8a8a8a")

    def clear_wordcloud_view(self):
        self.show_cloud_placeholder()
        self.cloud_canvas.draw_idle()
        self.current_figure = None
        if hasattr(self, "wc_stats_button"):
            self.wc_stats_button.setEnabled(False)

    def load_matplotlib_fonts(self):
        try:
            from matplotlib import font_manager
            self.font_map = {}

            weight_conversion = {
                100: "Thin", 150: "Extra Thin",  200: "Extra Light",  250: "Light Thin",  300: "Light", 350: "Book", 
                400: "Regular",  450: "Text", 500: "Medium", 550: "Demi Medium", 600: "Semi Bold", 650: "Demi Bold", 
                700: "Bold", 750: "Extra Bold Light", 800: "Extra Bold", 850: "Heavy", 900: "Black", 950: "Extra Black", 
                1000: "Ultra Black" 
            }

            for font in font_manager.fontManager.ttflist:
                try:     
                    family = font.family_name if hasattr(font, "family_name") else font.name
                    style = font.style_name.lower() if hasattr(font, "style_name") else font.style.lower()
                    weight = weight_conversion.get(font.weight, str(font.weight))

                    display_parts = [family]
                    if "italic" in style or "oblique" in style:
                        display_parts.append("Italic")
                    elif "normal" not in style:
                        display_parts.append(style.title())

                    if weight != "Regular":
                        display_parts.append(weight)

                    display_name = " ".join(display_parts)
                    if display_name not in self.font_map:
                        self.font_map[display_name] = font.fname

                except Exception:
                    continue

            self.font_choice.clear()
            self.font_choice.addItem("Default")
            self.font_choice.addItems(sorted(self.font_map.keys()))

        except Exception as e:
            QMessageBox.warning(self, "Font Error", f"Failed to load fonts: {str(e)}")
            self.font_choice.addItems(["Arial", "Times New Roman", "Verdana"])

    def load_colormaps(self):
        try:
            import matplotlib.pyplot as plt
            self.color_theme.addItems(plt.colormaps())
        except ImportError as e:
            self.color_theme.clear()
            self.color_theme.addItem("Default")
            QMessageBox.warning(self, "Dependency Error", f"Failed to load color maps: {str(e)}")

    def show_status(self, message):
        self.statusBar().showMessage(message)

    def update_mode_tooltips(self):
        """Tell the user which modes still need a download"""
        for index in range(self.sentiment_mode_combo.count()):
            key = MODE_DOWNLOAD.get(self.sentiment_mode_combo.itemData(index))
            if not key:
                continue
            tip = (tr("Downloaded - works without internet") if is_downloaded(key)
                   else tr('Needs a one-time download ({0})').format(DOWNLOADS[key][2]))
            self.sentiment_mode_combo.setItemData(index, tip, Qt.ToolTipRole)

    def confirm_download(self, key):
        if is_downloaded(key):
            return True
        name, _, size = DOWNLOADS[key]
        answer = QMessageBox.question(
            self, tr("Download Required"),
            tr('The {0} ({1}) must be downloaded once.\nThis can take a long time on a slow connection.\n\nDownload now?').format(name, size),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        return answer == QMessageBox.Yes

    def ensure_nltk(self, names, feature, required=False):
        """Ask before downloading NLTK data. False only if a required package is still missing."""
        missing = missing_nltk(names)
        if not missing:
            return True
        if not required and set(missing) <= self.nltk_declined:
            return True
        consequence = ("" if required else
                       tr("\n\nIf you choose No, a built-in stopword list is used and results can differ."))
        answer = QMessageBox.question(
            self, tr("Download Required"),
            tr('{0} uses NLTK data that is not installed ({1}).\nIt is a small one-time download.{2}\n\nDownload now?').format(feature, ', '.join(missing), consequence),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if answer == QMessageBox.Yes:
            import nltk
            self.show_status(tr("Downloading NLTK data..."))
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                for name in missing:
                    nltk.download(name, quiet=True)
            except Exception as e:
                logger.error(f"NLTK download failed: {e}")
            finally:
                QApplication.restoreOverrideCursor()
            missing = missing_nltk(missing)
            if not missing:
                self.show_status(tr("NLTK data installed"))
                return True
            QMessageBox.warning(self, "Download Failed",
                                "NLTK data could not be downloaded. Check the internet connection.")
        else:
            self.nltk_declined.update(missing)
        return not required

    def edit_inset_rules(self):
        dialog = InSetRulesDialog(self.inset_rules, self)
        if dialog.exec():
            self.inset_rules = dialog.result_rules
            self.update_rules_label()
            self.save_settings()

    def on_threshold_changed(self, value):
        family = threshold_family(self.sentiment_mode)
        if family:
            self.neutral_thresholds[family] = round(value, 2)
            self.save_settings()

    def update_rules_label(self):
        state = "default" if is_default_rules(self.inset_rules) else "modified"
        self.rules_button.setText(tr('InSet Rules ({0})...').format(state))

    def analyze_sentiment(self):
        """Analyze sentiment with button state management"""
        if not self.text_data:
            QMessageBox.critical(self, tr("Error"), tr("No text data available for sentiment analysis.\nPlease load a text file first."))
            return

        if self.sentiment_mode.startswith("Indonesia"):
            if self.text_language != "id":
                QMessageBox.warning(
                    self, "Sentiment Analysis",
                    "Text Language is set to English, but this mode reads Indonesian only.\n"
                    "If the text is Indonesian, change Text Language on the Data tab.")
                return
            key = MODE_DOWNLOAD[self.sentiment_mode]
            if not self.confirm_download(key):
                return
            self.button_manager.disable_other_buttons('sentiment_button')
            self.sentiment_thread = IndonesianSentimentThread(self.text_data, self.sentiment_mode, self.inset_rules)
            self.sentiment_thread.translation_failed.connect(self.handle_translation_failure)
            self.sentiment_thread.sentiment_analyzed.connect(self.on_indonesian_sentiment)
            self.sentiment_thread.status.connect(self.show_status)
            self.thread_manager.add_thread(self.sentiment_thread)
            self.clear_sentiment_results()
            self.set_progress('model')
            self.download_monitor.start(key)
            self.sentiment_thread.start()
            return

        if self.sentiment_mode == "Flair" and not self.flair_classifier:
            if self.text_language != "en":  # do not download a model that would refuse the text
                QMessageBox.warning(self, "Sentiment Analysis",
                                    "Flair reads English text only. Check Text Language on the Data tab.")
                return
            self.load_flair_model()
            return

        if self.sentiment_mode == "Flair (Custom Model)":
            if not self.flair_classifier_cuslang:
                QMessageBox.warning(self, "Model Required", "Please load a custom Flair model first!")
                return

        if self.sentiment_mode == "VADER (Custom Lexicon)" and not self.custom_vader_analyzer:
            QMessageBox.warning(self, "Lexicon Required", "Please load a custom lexicon first!")
            return

        if self.sentiment_mode == "TextBlob (Custom Lexicon)" and not self.textblob_analyzer:
            QMessageBox.warning(self, "Lexicon Required", "Please load a custom lexicon first!")
            return

        self.button_manager.disable_other_buttons('sentiment_button')

        self.sentiment_thread = SentimentAnalysisThread(
            self.text_data, 
            self.sentiment_mode,
            self.custom_vader_analyzer if self.sentiment_mode == "VADER (Custom Lexicon)" else self.vader_analyzer,
            self.flair_classifier,
            self.flair_classifier_cuslang,
            self.textblob_analyzer,
            self.neutral_thresholds.get(threshold_family(self.sentiment_mode))
        )  
        self.sentiment_thread.translation_failed.connect(self.handle_translation_failure)
        self.sentiment_thread.offline_warning.connect(self.handle_offline_warning)
        self.sentiment_thread.sentiment_analyzed.connect(self.on_sentiment_analyzed)

        self.thread_manager.add_thread(self.sentiment_thread)

        self.clear_sentiment_results()
        self.set_progress('model')
        self.sentiment_thread.start()

    def stop_all_processes(self):
        """Enhanced process termination including word cloud generation"""
        if self.download_monitor.active:
            answer = QMessageBox.question(
                self, tr("Stop Download"),
                tr("A download is still running. Stopping it means starting again later.\n\nStop anyway?"),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        self.download_monitor.stop(tr("Stopped"))
        self.flair_pending_text = None
        logger.info("Starting enhanced process termination...")
        self.disable_buttons()

        self.progress_timer.stop()
        self.unified_progress_bar.setValue(0)
        self.unified_progress_bar.setVisible(False)

        QApplication.processEvents()        

        try:
            self.threads_mutex.lock()
            all_threads = self.active_threads.copy()
            self.threads_mutex.unlock()

            stopped_threads = []
            failed_to_stop = []

            if hasattr(self, 'file_loader_thread') and self.file_loader_thread:
                if self.file_loader_thread.isRunning():
                    logger.info("Terminating File Loader thread...")
                    all_threads.append(self.file_loader_thread)

            if hasattr(self, 'sentiment_thread') and self.sentiment_thread:
                if self.sentiment_thread.isRunning():
                    logger.info("Terminating Sentiment Analysis thread...")
                    all_threads.append(self.sentiment_thread)

            if hasattr(self, 'flair_loader_thread') and self.flair_loader_thread:
                if self.flair_loader_thread.isRunning():
                    logger.info("Terminating Flair Model Loader thread...")
                    all_threads.append(self.flair_loader_thread)

            if hasattr(self, 'lexicon_loader_thread') and self.lexicon_loader_thread:
                if self.lexicon_loader_thread.isRunning():
                    logger.info("Terminating Lexicon Loader thread...")
                    all_threads.append(self.lexicon_loader_thread)

            if hasattr(self, 'model_loader_thread') and self.model_loader_thread:
                if self.model_loader_thread.isRunning():
                    logger.info("Terminating Model Loader thread...")
                    all_threads.append(self.model_loader_thread)

            if hasattr(self, 'import_thread') and self.import_thread:
                if self.import_thread.isRunning():
                    logger.info("Terminating Import thread...")
                    self.import_thread.stop()
                    all_threads.append(self.import_thread)

            if hasattr(self, 'topic_tab'):
                if hasattr(self.topic_tab, 'topic_thread') and self.topic_tab.topic_thread:
                    if self.topic_tab.topic_thread.isRunning():
                        logger.info("Terminating Topic Analysis thread...")
                        all_threads.append(self.topic_tab.topic_thread)
                        
                if hasattr(self.topic_tab, 'keyword_thread') and self.topic_tab.keyword_thread:
                    if self.topic_tab.keyword_thread.isRunning():
                        logger.info("Terminating Keyword Extraction thread...")
                        all_threads.append(self.topic_tab.keyword_thread)

            wc = getattr(self, 'current_wordcloud', None)
            if wc is not None and wc.generator_thread and wc.generator_thread.isRunning():
                all_threads.append(wc.generator_thread)

            summarize = getattr(self, 'summarize_thread', None)
            if summarize is not None and summarize.isRunning():
                all_threads.append(summarize)

            all_threads = list(dict.fromkeys(all_threads))

            for thread in all_threads:
                try:
                    if not thread.isRunning():
                        continue
                        
                    logger.info(f"Terminating {type(thread).__name__}...")
                    thread.requestInterruption()
                    
                    if thread.wait(800):
                        logger.info(f"Graceful stop: {type(thread).__name__}")
                        stopped_threads.append(thread)
                    else:
                        logger.info(f"Forcing termination: {type(thread).__name__}")
                        thread.terminate()
                        if thread.wait(500):
                            stopped_threads.append(thread)
                        else:
                            failed_to_stop.append(thread)
                            
                except Exception as e:
                    logger.error(f"Termination error: {str(e)}")
                    failed_to_stop.append(thread)

            self.threads_mutex.lock()
            self.active_threads = [
                t for t in self.active_threads 
                if t not in stopped_threads and t.isRunning()
            ]
            self.threads_mutex.unlock()

            # report = f"""
            # <b>Termination Report:</b>
            # • Total threads: {len(all_threads)}
            # • Successfully stopped: {len(stopped_threads)}
            # • Failed to stop: {len(failed_to_stop)}
            # • Remaining active: {len(self.active_threads)}
            # """
            # QMessageBox.information(self, "Process Report", report)
            report = tr('Threads: {0} • Stopped: {1} • Failed: {2} • Active: {3}').format(len(all_threads), len(stopped_threads), len(failed_to_stop), len(self.active_threads))
            self.statusBar().showMessage(report, 3000)

        except Exception as e:
            logger.error(f"Critical termination error: {str(e)}")
        finally:
            self.progress_timer.stop()
            self.unified_progress_bar.setValue(0)
            self.unified_progress_bar.setVisible(False)      
            self.button_manager.button_states.clear()
            self.sentiment_button.setText(tr("Analyze Sentiment"))
            self.custom_lexicon_button.setText(tr("Load Lexicon"))
            self.custom_model_button.setText(tr("Load Model"))
            self.enable_buttons()
            logger.info("Enhanced termination completed")

    def disable_buttons(self):
        """Disable all buttons during processing"""
        process_buttons = [
            self.generate_wordcloud_button,
            self.sentiment_button, 
            self.custom_lexicon_button,
            self.custom_model_button,
            self.save_wc_button,
            self.wc_stats_button,
            self.text_stats_button,
            self.summarize_button
        ]
        
        if hasattr(self, 'topic_tab'):
            if hasattr(self.topic_tab, 'analyze_topics_btn'):
                process_buttons.append(self.topic_tab.analyze_topics_btn)
            if hasattr(self.topic_tab, 'extract_keywords_btn'):
                process_buttons.append(self.topic_tab.extract_keywords_btn)
                
        for button in process_buttons:
            button.setEnabled(False)
            
        self.load_file_button.setEnabled(True)
        self.panic_button.setEnabled(True)  # refresh_stop_button switches it off again when nothing runs
        
        QApplication.processEvents()


    def enable_buttons(self):
        """Re-enable buttons after processing"""
        has_text = bool(self.text_data)
        
        self.load_file_button.setEnabled(True)
        self.generate_wordcloud_button.setEnabled(has_text)
        self.text_stats_button.setEnabled(has_text)
        self.save_wc_button.setEnabled(has_text)
        self.wc_stats_button.setEnabled(self.last_wordcloud is not None)
        self.sentiment_button.setEnabled(has_text)
        self.summarize_button.setEnabled(has_text)
        
        if hasattr(self, 'topic_tab'):
            if hasattr(self.topic_tab, 'analyze_topics_btn'):
                self.topic_tab.analyze_topics_btn.setEnabled(has_text)
            if hasattr(self.topic_tab, 'extract_keywords_btn'):
                self.topic_tab.extract_keywords_btn.setEnabled(has_text)
        
        if self.sentiment_mode in ["VADER (Custom Lexicon)", "TextBlob (Custom Lexicon)"]:
            self.custom_lexicon_button.setEnabled(True)
            self.custom_model_button.setEnabled(False)
        elif self.sentiment_mode == "Flair (Custom Model)":
            self.custom_lexicon_button.setEnabled(False)  
            self.custom_model_button.setEnabled(True)
        else:
            self.custom_lexicon_button.setEnabled(False)
            self.custom_model_button.setEnabled(False)
            
        QApplication.processEvents()    

    def closeEvent(self, event):
        """Handle application close event with proper cleanup"""
        # Ask for confirmation if there are active threads
        if self.thread_manager.active_threads:
            reply = QMessageBox.question(
                self, 
                tr('Confirm Exit'),
                tr('There are active processes running.\n Are you sure you want to exit?'),
                QMessageBox.Yes | QMessageBox.No, 
                QMessageBox.No
            )
        else:
            reply = QMessageBox.question(
                self,
                tr("Confirm Exit"),
                tr("<b>Are you sure you want to exit?</b><br>"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
        )
            
        if reply == QMessageBox.No:
            event.ignore()
            return
        
        # Proceed with cleanup
        self.cleanup_threads()
        
        self.save_settings()
        
        # Accept the close event
        event.accept()

    def cleanup(self):
        """Enhanced application cleanup"""
        logger.info("Performing application cleanup")
        
        # Hentikan semua thread dengan ThreadManager
        self.thread_manager.stop_all_threads()
        
        # Bersihkan cache
        self.cache_manager.clear_all_caches()
        LazyLoader._cache.clear()
        
        # Bersihkan resource
        self.resource_manager.cleanup()
        
        # Bersihkan CUDA cache jika tersedia
        torch = sys.modules.get("torch")  # only if a model was loaded
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Tutup semua figure matplotlib
        import matplotlib.pyplot as plt
        plt.close('all')
        
        # Bersihkan temporary files
        temp_dir = Path(tempfile.gettempdir()) / "textplora_cache"
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        
        # Proses events yang tersisa
        QApplication.processEvents()

    def show_about(self):
        """Show about dialog using DialogFactory"""
        about_text = (ABOUT_HTML.replace("{logo_path}", str(logo_path.as_uri()))
                      .replace("{version}", APP_VERSION))
        
        dialog = DialogFactory.create_info_dialog(
            self, tr("About Textplora"), about_text, modal=False
        )
        dialog.show()

    # ---------------- Appearance, shortcuts, drag and drop, saved settings ----------------
    def resize_to_default(self):
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1200, screen.width() - 40), min(800, screen.height() - 60))

    def apply_text_size(self, name):
        font = QApplication.font()
        font.setPointSize(TEXT_SIZES.get(name, TEXT_SIZES[DEFAULT_TEXT_SIZE]))
        QApplication.setFont(font)

    def text_size_name(self):
        name = self.text_size_combo.currentData()
        return name if name in TEXT_SIZES else DEFAULT_TEXT_SIZE

    def set_text_size(self, name):
        index = self.text_size_combo.findData(name)
        if index != -1:
            self.text_size_combo.setCurrentIndex(index)

    def on_ui_language_changed(self):
        code = self.ui_language_combo.currentData()
        if code not in LANGUAGES or code == LANG:
            return
        try:
            save_language(code)
        except Exception as e:
            logger.warning(f"Language could not be saved: {e}")
        QMessageBox.information(
            self, "Language / Bahasa",
            "The language changes when Textplora is started again.\n"
            "Bahasa berganti saat Textplora dibuka kembali.")

    def on_text_size_changed(self, name):
        self.apply_text_size(name)
        self.save_settings()

    def setup_shortcuts(self):
        """Ctrl+O (Cmd+O on Mac) opens a file; Ctrl+1 to Ctrl+5 switch tabs"""
        open_key = QShortcut(QKeySequence(QKeySequence.StandardKey.Open), self)
        open_key.activated.connect(self.open_file)
        self._shortcuts.append(open_key)
        for number in range(self.tabs.count()):
            key = QShortcut(QKeySequence(f"Ctrl+{number + 1}"), self)
            key.activated.connect(partial(self.tabs.setCurrentIndex, number))
            self._shortcuts.append(key)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = [url for url in event.mimeData().urls() if url.isLocalFile()]
        if len(urls) != 1:
            QMessageBox.information(self, tr("Load Text File"), tr("Drop one file at a time."))
            return
        path = urls[0].toLocalFile()
        if not path.lower().endswith(SUPPORTED_SUFFIXES):
            QMessageBox.warning(
                self, "Load Text File",
                "This file type is not supported.\nSupported: TXT, CSV, XLS/XLSX, PDF and DOCX.")
            return
        event.acceptProposedAction()
        if not self.load_file_button.isEnabled():
            self.show_status(tr("A process is running: wait for it to finish or press STOP, then drop the file again."))
            return
        self.load_path(path)

    def save_settings(self):
        """Remember the window size, text size, mode, InSet rules and neutral thresholds"""
        try:
            self.settings.setValue("window/geometry", self.saveGeometry())
            self.settings.setValue("view/text_size", self.text_size_name())
            self.settings.setValue("sentiment/mode", self.sentiment_mode)
            self.settings.setValue("sentiment/inset_rules", rules_to_json(self.inset_rules))
            self.settings.setValue("sentiment/thresholds", json.dumps(self.neutral_thresholds))
            self.settings.setValue("text/simplify_mode", self.simplify_mode)
            self.settings.setValue("text/simplify_exceptions", exceptions_to_json(self.simplify_exceptions))
            self.settings.sync()
        except Exception as e:  # saving a preference must never stop the program
            logger.warning(f"Settings could not be saved: {e}")

    def load_settings(self):
        """Restore what save_settings stored. Invalid values fall back to the defaults."""
        try:
            geometry = self.settings.value("window/geometry")
            if geometry:
                self.restoreGeometry(geometry)
            size = str(self.settings.value("view/text_size", DEFAULT_TEXT_SIZE))
            if size in TEXT_SIZES:
                self.text_size_combo.blockSignals(True)
                self.set_text_size(size)
                self.text_size_combo.blockSignals(False)
                self.apply_text_size(size)
            self.inset_rules = rules_from_json(str(self.settings.value("sentiment/inset_rules", "")))
            self.update_rules_label()
            self.neutral_thresholds = thresholds_from_json(str(self.settings.value("sentiment/thresholds", "")))
            self.restore_simplify(str(self.settings.value("text/simplify_mode", "none")),
                                  str(self.settings.value("text/simplify_exceptions", "")))
            mode = str(self.settings.value("sentiment/mode", ""))
            # a custom mode needs a file loaded in this session, so it is never restored
            if mode in AppConstants.SENTIMENT_MODES and "Custom" not in mode:
                index = self.sentiment_mode_combo.findData(mode)
                if index >= 0:
                    self.sentiment_mode_combo.setCurrentIndex(index)
            self.change_sentiment_mode(self.sentiment_mode_combo.currentData())
        except Exception as e:
            logger.warning(f"Settings could not be restored: {e}")

    def restore_simplify(self, mode, exceptions_json):
        """Put the stored word simplification back; unknown values, or stemming without Sastrawi, mean none"""
        if mode not in SIMPLIFY_MODES or (mode == "stemming" and not sastrawi_available()):
            mode = "none"
        self.simplify_exceptions = exceptions_from_json(exceptions_json)
        index = self.simplify_combo.findData(mode)
        self.simplify_combo.blockSignals(True)
        self.simplify_combo.setCurrentIndex(max(0, index))
        self.simplify_combo.blockSignals(False)
        self.simplify_mode = mode
        self.update_simplify_controls()

    def reset_settings(self):
        answer = QMessageBox.question(
            self, tr("Reset Settings"),
            tr("Return the InSet rules, neutral thresholds, word simplification, text size, mode and window size to their defaults?"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self.settings.clear()
        save_language(LANG)  # the language is chosen separately and is not reset
        self.inset_rules = dict(DEFAULT_RULES)
        self.neutral_thresholds = dict(DEFAULT_THRESHOLDS)
        self.restore_simplify("none", "")
        self.update_rules_label()
        self.set_text_size(DEFAULT_TEXT_SIZE)  # applies the size
        self.sentiment_mode_combo.setCurrentIndex(0)
        self.change_sentiment_mode(self.sentiment_mode_combo.currentData())
        self.resize_to_default()
        self.show_status(tr("Settings returned to their defaults"))

    def update_sentiment_controls(self, mode):
        """Show only the controls that belong to the chosen mode, with a one-line description"""
        custom_lexicon = mode in ("VADER (Custom Lexicon)", "TextBlob (Custom Lexicon)")
        self.custom_lexicon_button.setVisible(custom_lexicon)
        self.custom_model_button.setVisible(mode == "Flair (Custom Model)")
        self.rules_button.setVisible("InSet" in mode)
        has_threshold = threshold_family(mode) is not None
        self.threshold_label.setVisible(has_threshold)
        self.threshold_box.setVisible(has_threshold)
        self.mode_hint.setText(MODE_HINTS.get(mode, ""))

    def open_file(self):
        if not self.load_file_button.isEnabled():  # another process is running
            return
        dialog = QFileDialog(self)
        dialog.setWindowTitle(tr("Load Text File"))
        dialog.setNameFilter(tr("Supported Files (*.txt *.pdf *.doc *.docx *.csv *.xlsx *.xls);;All Files (*)"))
        dialog.setOptions(QFileDialog.Options())

        if dialog.exec_():
            file_path = dialog.selectedFiles()[0]
            if file_path:
                self.load_path(file_path)

    def load_path(self, file_path):
        """Load a file chosen in the dialog or dropped onto the window"""
        self.set_progress('file')

        try:
            self.file_loader_thread = FileLoaderThread(file_path)
            self.file_loader_thread.file_loaded.connect(self.on_file_loaded)
            self.file_loader_thread.table_loaded.connect(self.on_table_loaded)
            self.file_loader_thread.file_error.connect(self.handle_file_error)

            self.thread_manager.add_thread(self.file_loader_thread)

            self.file_loader_thread.start()

        except Exception as e:
            self.unified_progress_bar.setVisible(False)
            QMessageBox.critical(self, tr("Error"), tr('Failed to load file: {0}').format(e))

    def handle_file_error(self, error_message):
        self.set_progress('file', False)
        QMessageBox.critical(self, tr("File Load Error"), error_message)
        self._reset_file_state()

    def on_table_loaded(self, file_path, tables):
        self.set_progress('file', False)
        dialog = TableColumnDialog(tables, self)
        if not dialog.exec():
            return
        name, cells, skipped = dialog.selection()
        source = {tr("Text column"): name, tr("Sheet"): dialog.sheet.currentText(),
                  tr("Rows with text"): len(cells), tr("Rows skipped (no letters)"): skipped}
        # a blank line between rows: rows are never merged, in either unit setting
        self.on_file_loaded(file_path, "\n\n".join(cells), source)

    def set_analysis_units(self, by_line):
        set_line_units(by_line)
        self.clear_data_results()
        self.clear_sentiment_results()
        self.topic_tab.set_text(self.text_data)

    def on_file_loaded(self, file_path, text_data, source=None):
        """Handle file loading completion"""
        self.set_progress('file', False)

        try:
            if not text_data.strip():
                raise ValueError(tr("File appears empty after loading"))

            self.text_data = text_data
            self.source_info = source or {}
            self.units_check.setChecked(source is not None)  # tables: one row = one unit
            self.last_wordcloud = None
            self.detect_text_language(text_data)
            self.clear_sentiment_results()
            self.text_preview.setPlainText(text_data[:2_000_000] + (
                tr("\n\n[Display cut at 2,000,000 characters. Analyses use the whole text.]")
                if len(text_data) > 2_000_000 else ""))
            self.clear_data_results()
            self.clear_wordcloud_view()
            self.file_name.setText(os.path.basename(file_path))
            self.topic_tab.set_text(self.text_data)

            self.generate_wordcloud_button.setEnabled(True)
            self.save_wc_button.setEnabled(True)
            self.text_stats_button.setEnabled(True)
            self.summarize_button.setEnabled(True)
            
            self.load_file_button.setEnabled(True)

            self.change_sentiment_mode(self.sentiment_mode)

        except ValueError as e:
            self.handle_file_error(str(e))
            self._reset_file_state()
            
        self.load_file_button.setEnabled(True)

    def _reset_file_state(self):
        self.text_data = ""
        self.last_wordcloud = None
        self.topic_tab.set_text("")
        self.text_preview.clear()
        self.clear_data_results()
        self.clear_sentiment_results()
        self.clear_wordcloud_view()
        self.file_name.setText("")
        self.generate_wordcloud_button.setEnabled(False)
        self.save_wc_button.setEnabled(False)
        self.wc_stats_button.setEnabled(False)
        self.text_stats_button.setEnabled(False)
        self.sentiment_button.setEnabled(False)
        self.summarize_button.setEnabled(False)

    def choose_mask(self):
        options = QFileDialog.Options()
        mask_path, _ = QFileDialog.getOpenFileName(
            self, tr("Select Mask Image"), "", tr("Image Files (*.png *.jpg *.bmp)"), options=options
        )
        if mask_path:
            self.mask_path = mask_path
            self.mask_path_label.setText(f"{mask_path}")

    def reset_mask(self):
        self.mask_path = ""
        self.mask_path_label.setText(tr("default (rectangle)"))

    @property
    def text_language(self):
        return self.language_combo.currentData()

    def detect_text_language(self, text):
        """Preselect the text language; the user can change it."""
        try:
            from langdetect import detect, DetectorFactory
            DetectorFactory.seed = 0
            code = detect(text[:5000])
        except Exception as e:
            logger.warning(f"Language detection error: {e}")
            return
        code = "id" if code == "ms" else code
        index = self.language_combo.findData(code)
        if index >= 0:
            self.language_combo.setCurrentIndex(index)
            self.show_status(tr('Text language detected: {0}').format(self.language_combo.currentText()))
        else:
            self.show_status(tr("Detected language '{0}' is not supported; check Text Language").format(code))

    def refresh_simplify(self):
        """Fix the word simplification for the analysis about to start (simplification is for Indonesian text only)"""
        mode = self.simplify_mode if self.text_language == "id" else "none"
        self.simplify_active = (mode, tuple(self.simplify_exceptions))
        return self.simplify_active

    def simplify_info(self):
        """Entry for the report information; empty when nothing is simplified"""
        mode, exceptions = self.simplify_active
        return {tr("Word simplification"): describe_simplify(mode, exceptions)} if mode != "none" else {}

    def get_simplifier(self, text):
        """The Simplifier for this text and the active choice (kept, because stemming takes a while)"""
        mode, exceptions = self.simplify_active
        key = (hash(text), mode, exceptions)
        if self._simplifier_cache is None or self._simplifier_cache[0] != key:
            self._simplifier_cache = (key, build_simplifier(text, mode, exceptions))
        return self._simplifier_cache[1]

    def simplified(self, text):
        mode = self.simplify_active[0]
        if mode == "none":
            return text
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return self.get_simplifier(text).apply(text)
        finally:
            QApplication.restoreOverrideCursor()

    def simplified_documents(self, text, sentences):
        """The sentences as the vectorizer should see them (examples shown to the user stay original)"""
        if self.simplify_active[0] == "none":
            return sentences
        simplifier = self.get_simplifier(text)
        return [simplifier.apply(sentence) for sentence in sentences]

    def update_simplify_controls(self):
        is_indonesian = self.text_language == "id"
        self.simplify_combo.setEnabled(is_indonesian)
        self.simplify_exceptions_button.setEnabled(is_indonesian and self.simplify_mode != "none")
        self.simplify_combo.setToolTip(
            tr("Merges variants of a word before counting: word cloud, statistics, topics and TF-IDF.\n"
               "Not used for sentiment, YAKE, RAKE or the summary. Indonesian text only.\n"
               "Clitics are removed only when the word left over also occurs in the text.\n"
               "Stemming is rule-based and can change meaning (it needs the Sastrawi library).")
            if is_indonesian else tr("Word simplification is available for Indonesian text only."))

    def on_simplify_changed(self):
        self.simplify_mode = self.simplify_combo.currentData() or "none"
        self.update_simplify_controls()

    def edit_simplify_exceptions(self):
        dialog = WordListDialog(
            tr("Exceptions"),
            tr("Words that word simplification never changes, one per line. "
               "Add words that lose their meaning when shortened. The list is recorded in the reports."),
            self.simplify_exceptions, DEFAULT_EXCEPTIONS, self)
        if dialog.exec():
            self.simplify_exceptions = dialog.words
            self.show_status(tr("Exception list updated ({0} words)").format(len(self.simplify_exceptions)))

    def import_stopwords(self):
        custom_words = self.stopword_entry.toPlainText().strip().lower()
        self.additional_stopwords = {w for w in re.split(r"[\s,;]+", custom_words) if w}
        base = indonesian_stopwords() if self.text_language == "id" else STOPWORDS
        return set(base).union(self.additional_stopwords)

    def report_info(self, **extra):
        """Information needed to repeat an analysis"""
        info = {
            tr("File"): self.file_name.text(),
            tr("Date"): datetime.now().strftime("%Y-%m-%d %H:%M"),
            tr("Software"): f"Textplora {APP_VERSION}",
            tr("Text language"): self.language_combo.currentText(),
            tr("Custom stopwords"): len(self.additional_stopwords),
        }
        info.update(self.source_info)
        info["Analysis unit"] = (tr("One line or row (counted as a sentence in the tables)")
                                 if self.units_check.isChecked() else tr("Sentence"))
        info.update(extra)
        # topic and keyword reports pass "Method"; other reports use NLTK only for Indonesian
        if "Mode" not in extra and ("Method" in extra or tr("Method") in extra or self.text_language == "id") \
                and missing_nltk(("stopwords",)):
            info["Stopword list"] = tr("Built-in list (NLTK stopwords not installed)")
        return info

    def text_analysis_report(self):
        if not self.text_data:
            QMessageBox.critical(self, tr("Error"), tr("Load text file first!"))
            return

        if self.text_language == "id":
            self.ensure_nltk(("stopwords",), tr("Text statistics"))

        try:
            stopwords = self.import_stopwords()
            mode, _exceptions = self.refresh_simplify()
            metrics, word_rows, bigram_rows = text_statistics(self.simplified(self.text_data), stopwords)
            columns = ["rank", "word", "count", "per_1000_words", "sentences"]
            sections = [(tr("Overview"), html_table([tr("Metric"), tr("Value")], metrics))]
            if bigram_rows:
                sections.append((tr("Most frequent word pairs"),
                                 html_table([tr("Rank"), tr("Word pair"), tr("Count")], bigram_rows)))
            sections.append((
                tr('Word frequencies (top {0} of {1}; the CSV has all)').format(min(100, len(word_rows)), len(word_rows)),
                html_table([tr("Rank"), tr("Word"), tr("Count"), tr("Per 1,000 words"), tr("Sentences")], word_rows[:100])))
            html = report_html(
                tr("Text Statistics"),
                self.report_info(**{tr("Stopwords in use"): len(stopwords), **self.simplify_info()}), sections,
                tr("Words are lowercased and stripped of punctuation; hyphenated words count as one. "
                "Frequencies exclude stopwords, and 'per 1,000 words' is relative to all words."),
                [tr("No stemming: inflected forms are counted separately.") if mode == "none"
                 else tr("Word simplification changes which words are counted; check the choice listed above."),
                 tr("The type-token ratio falls as texts get longer, so compare only texts of similar length."),
                 tr("Sentence boundaries are estimated from punctuation and line breaks.")],
                validity=["frequency"])
            self.stats_view.show_report(html, columns, word_rows, "word_frequencies")
            self.data_tabs.setCurrentWidget(self.stats_view)
        except Exception as e:
            logger.error(f"Statistics error: {e}", exc_info=True)
            QMessageBox.critical(self, tr("Error"), tr('Failed to generate text analysis: {0}').format(e))

    def generate_wordcloud(self):
        """Generate word cloud with enhanced thread handling"""
        if not self.text_data:
            QMessageBox.critical(self, tr("Error"), tr("Load text file first!"))
            return

        if self.text_language == "id":
            self.ensure_nltk(("stopwords",), tr("The word cloud"))

        try:
            font_path = None
            selected_font = self.font_choice.currentText()
            if selected_font != "Default":
                font_path = self.font_map.get(selected_font)
                if not font_path or not os.path.exists(font_path):
                    QMessageBox.warning(self, "Font Error", f"Font file not found: {font_path}")
                    return

            mask = None
            if self.mask_path:
                try:
                    mask = np.array(Image.open(self.mask_path))
                except Exception as e:
                    QMessageBox.critical(self, tr("Error"), tr('Failed to load mask image: {0}').format(e))
                    return

            colormap = self.color_theme.currentText()
            if (colormap in self.custom_color_palettes):
                colors = self.custom_color_palettes[colormap]
                colormap = LinearSegmentedColormap.from_list(colormap, colors)

            mem_available, cpu_available = self.perf_monitor.check_resources()
            if mem_available < 500:
                self.cleanup_cache()

            self.last_wordcloud = None
            self.button_manager.disable_other_buttons('generate_wordcloud_button')
            self.set_progress('wordcloud')

            language_options = {}
            if self.text_language == "id":
                language_options = {"regexp": WORD_PATTERN, "normalize_plurals": False}

            self.clear_wordcloud_view()
            mode, exceptions = self.refresh_simplify()
            stopwords = self.import_stopwords()
            self.wc_context = {"mode": mode, "exceptions": exceptions, "stopwords": len(stopwords),
                               "simplify": describe_simplify(mode, exceptions),
                               "language": self.text_language}
            wc = MPWordCloud(
                **language_options,
                width=800, height=400,
                background_color=self.bg_color.currentText(),
                stopwords=stopwords,
                colormap=colormap,
                max_words=self.max_words_input.value(),
                scale=2,  # sharp on high-resolution screens
                min_font_size=self.min_font_size_input.value(),
                mask=mask,
                font_path=font_path
            )
            
            wc.generate_threaded(
                self.text_data,
                progress_callback=lambda p: self.unified_progress_bar.setValue(p),
                finished_callback=lambda wc_obj: self.display_wordcloud(wc_obj),
                error_callback=self.handle_wordcloud_error,
                simplify=(mode, exceptions) if mode != "none" else None
            )

            self.current_wordcloud = wc

        except Exception as e:
            self.handle_wordcloud_error(str(e))

    def show_wordcloud_statistics(self):
        """Figures for the word cloud on screen, in a window of their own"""
        wc = self.last_wordcloud
        counts = getattr(wc, "counts_", None)
        if wc is None or not counts:
            QMessageBox.information(self, tr("Word Cloud Statistics"), tr("Generate the word cloud first."))
            return
        try:
            context = self.wc_context
            sizes = {}
            for item in getattr(wc, "layout_", []):
                (word, _frequency), font_size = item[0], item[1]
                sizes[word] = font_size
            hints = None
            if context.get("mode") == "none" and context.get("language") == "id":
                hints = clitic_map({word.lower() for word in counts if " " not in word},
                                   context.get("exceptions", ()))
            metrics, rows, pairs, left_out, merges = wordcloud_statistics(counts, sizes, hints)
            sections = [(tr("Overview"), html_table([tr("Metric"), tr("Value")], metrics))]
            shown_rows = [(rank, term, n, share, tr(inside), size) for rank, term, n, share, inside, size in rows[:100]]
            sections.append((
                tr('Terms (top {0} of {1}; the CSV has all)').format(len(shown_rows), len(rows)),
                html_table([tr("Rank"), tr("Term"), tr("Count"), tr("Share (%)"), tr("In cloud"),
                            tr("Relative size (%)")], shown_rows)))
            if pairs:
                sections.append((tr("Word pairs counted as one term"),
                                 html_table([tr("Rank"), tr("Word pair"), tr("Count")], pairs[:20])))
            if left_out:
                sections.append((tr("Most frequent terms left out of the cloud"),
                                 html_table([tr("Rank"), tr("Term"), tr("Count")], left_out)))
            if merges:
                sections.append((tr("Words that would merge if clitics were removed"),
                                 html_table([tr("Word"), tr("Count"), tr("Would become"), tr("Count of that word")],
                                            merges[:15])))
            info = self.report_info(**{tr("Stopwords in use"): context.get("stopwords", ""),
                                       tr("Max. words"): wc.max_words,
                                       tr("Word simplification"): context.get("simplify", tr("None"))})
            html = report_html(
                tr("Word Cloud Statistics"), info, sections,
                tr("Counts come from the same step that draws the cloud: words are lowercased, stopwords removed, "
                   "and frequent word pairs may be counted as one term. Relative size compares each term's font "
                   "size with the largest term in the cloud."),
                [tr("Font size shows frequency within this cloud, not importance."),
                 tr("Terms beyond the Max. words limit are counted but not drawn; the largest are listed separately."),
                 tr("If word simplification is on, words are counted after it.")],
                validity=["frequency"])
            if self.wc_stats_window is None:
                self.wc_stats_window = ReportWindow(
                    tr("Word Cloud Statistics"), tr("Generate a word cloud, then press Word Cloud Statistics"), self)
            self.wc_stats_window.show_report(
                html, ["rank", "term", "count", "share_percent", "shown_in_cloud", "relative_size_percent"],
                rows, "wordcloud_frequencies")
        except Exception as e:
            logger.error(f"Word cloud statistics error: {e}", exc_info=True)
            QMessageBox.critical(self, tr("Error"), tr('Failed to create the word cloud statistics: {0}').format(e))

    def display_wordcloud(self, wordcloud):
        """Display generated wordcloud"""
        try:
            self.last_wordcloud = wordcloud
            self.cloud_figure.clear()
            self.cloud_figure.set_facecolor("white")
            axes = self.cloud_figure.add_subplot(111)
            axes.imshow(wordcloud, interpolation="bilinear")
            axes.axis("off")

            title_text = self.title_entry.text().strip()
            if title_text:
                title_options = {"fontsize": self.title_font_size.value()}
                if self.font_choice.currentText() != "Default":
                    title_options = {"fontproperties": FontProperties(
                        fname=self.font_map.get(self.font_choice.currentText()),
                        size=self.title_font_size.value())}
                axes.set_title(title_text, loc=self.title_position.currentText().lower(), **title_options)

            self.cloud_figure.tight_layout()
            self.cloud_canvas.draw_idle()
            self.current_figure = self.cloud_figure

            self.save_wc_button.setEnabled(True)
            self.wc_stats_button.setEnabled(True)
            
        except Exception as e:
            self.handle_wordcloud_error(str(e))
        finally:
            self.button_manager.restore_states()
            self.set_progress('wordcloud', False)

    def handle_wordcloud_error(self, error_msg):
        """Handle word cloud generation errors"""
        self.clear_wordcloud_view()

        QMessageBox.critical(self, tr("Error"), tr('Failed to generate word cloud: {0}').format(error_msg))
        self.button_manager.restore_states()
        self.set_progress('wordcloud', False)

    def save_wordcloud(self):
        """Simpan word cloud yang sedang ditampilkan (tanpa membuat ulang)"""
        if self.last_wordcloud is None:
            QMessageBox.information(self, tr("Save Word Cloud"), tr("Generate a word cloud first."))
            return

        self.button_manager.disable_other_buttons('save_wc_button')
        try:
            save_path, selected_filter = QFileDialog.getSaveFileName(
                self, tr("Save WordCloud"), "", tr("PNG file (*.png);;JPG file (*.jpg)")
            )
            if not save_path:
                return
            if Path(save_path).suffix.lower() not in (".png", ".jpg", ".jpeg"):
                save_path += ".jpg" if "jpg" in selected_filter else ".png"

            try:
                has_title = self.current_figure is not None and any(
                    self.current_figure.axes[0].get_title(loc=loc) for loc in ("left", "center", "right"))
                if has_title:
                    self.current_figure.savefig(save_path, dpi=200, bbox_inches="tight")
                else:
                    self.last_wordcloud.to_file(save_path)
                QMessageBox.information(self, tr("Succeed"), tr("Word cloud saved!"))
            except Exception as e:
                QMessageBox.critical(self, tr("Error"), tr('Failed to save word cloud: {0}').format(e))
        finally:
            self.button_manager.restore_states()

    def create_custom_palette(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("Create Custom Palette"))
        dialog.setFixedSize(400, 150)

        layout = QVBoxLayout()
        color_list = []

        def add_color():
            color = QColorDialog.getColor()
            if color.isValid():
                color_list.append(color.name())
                color_label.setText(", ".join(color_list))

        color_label = QLabel("", self)
        layout.addWidget(color_label)

        add_color_button = QPushButton(tr("Add Color"), self)
        add_color_button.clicked.connect(add_color)
        layout.addWidget(add_color_button)

        save_palette_button = QPushButton(tr("Save Palette"), self)
        save_palette_button.clicked.connect(lambda: self.save_custom_palette(color_list, dialog))
        layout.addWidget(save_palette_button)

        dialog.setLayout(layout)
        dialog.exec()

    def save_custom_palette(self, color_list, dialog):
        if len(color_list) < 2:
            QMessageBox.warning(self, "Palette", "Add at least two colors.")
            return
        palette_name, ok = QInputDialog.getText(self, tr("Save Palette"), tr("Enter palette name:"))
        if ok and palette_name:
            self.custom_color_palettes[palette_name] = color_list
            self.color_theme.addItem(palette_name)
            dialog.accept()

    def select_custom_bg_color(self):
        color = QColorDialog.getColor()
        if color.isValid():
            self.bg_color.addItem(color.name())
            self.bg_color.setCurrentText(color.name())

    def handle_offline_warning(self, msg):
        self.set_progress('model', False)
        self.button_manager.restore_states()
        QMessageBox.warning(self, "Offline Mode", msg)

    def handle_translation_failure(self, error_msg):
        """Handle translation failure gracefully"""
        self.download_monitor.stop(tr("Analysis stopped"))
        self.set_progress('model', False)
        self.button_manager.restore_states()
        QMessageBox.warning(self, "Sentiment Analysis", error_msg)

    def on_indonesian_sentiment(self, result):
        self.download_monitor.stop(tr("Analysis complete"))
        self.set_progress('model', False)
        self.button_manager.restore_states()

        rows = result["rows"]
        sections = sentiment_sections(rows)
        rules = result.get("rules")
        setting = {}
        if rules:
            setting["InSet rules"] = "Default" if is_default_rules(rules) else tr("Modified by user")
        if "InSet" in self.sentiment_mode:
            total = result["total"]
            covered = total - result["no_match"]
            sections.insert(1, (tr("Lexicon coverage"), html_table([tr("Measure"), tr("Value")], [
                (tr("Sentences with at least one lexicon word"), tr('{0} of {1}').format(covered, total)),
                (tr("Sentences with none (counted as neutral)"), result["no_match"])])))
            for heading, chosen in zip((tr("Positive terms that weighed most"), tr("Negative terms that weighed most")),
                                       lexicon_terms(rows)):
                if chosen:
                    sections.append((heading, html_table([tr("Term"), tr("Weight"), tr("Times matched")], chosen)))
            sections.append((tr("Active InSet rules"), html_table([tr("Parameter"), tr("Value")], describe_rules(rules))))
            method = (tr("InSet lexicon (Koto &amp; Rahmaningtyas, 2017). A sentence is positive or negative "
                      "according to the sum of matched weights; its score is that sum divided by 5 times "
                      "the number of matches, limited to -1 and 1. A sentence is neutral when its score "
                      "lies within the neutral band (default 0: the weights sum to exactly zero, or no "
                      "lexicon word is found). The negation, contrast and ignored-word "
                      "rules belong to Textplora, not to InSet; the values used are listed under 'Active "
                      "InSet rules'. NEG and SOFT mark terms changed by a negator. A lexicon phrase takes "
                      "precedence over these rules."))
            limits = [tr("Word matching misses context, sarcasm and many inflected forms."),
                      tr("InSet was built for microblog text and also gives weights to function words "
                      "(for example 'yang' and 'saya'), which affects sentence scores.")]
            if not is_default_rules(rules):
                limits.append(tr("The rules were changed by the user: results are not directly comparable "
                              "with results from the default rules."))
        else:
            low = sum(1 for row in rows if row.get("confidence", 1) < 0.6)
            sections.insert(1, (tr("Model confidence"), html_table([tr("Measure"), tr("Value")], [
                (tr("Mean confidence"), f"{statistics.mean(r['confidence'] for r in rows):.3f}"),
                (tr("Sentences with confidence below 0.60"), low)])))
            method = (tr("Model {0}. Each sentence is classified separately; the score is the model's confidence, negative for negative labels and 0 for neutral.").format(INDOROBERTA_MODEL))
            limits = [tr("The model was trained on comments and reviews (SmSA), not formal documents."),
                      tr("Confidence is not the same as accuracy."),
                      tr("Very long sentences are cut at 512 tokens.")]
        limits.append(tr("Validate against manual coding of a sample before reporting the results."))
        html = report_html(tr("Sentiment Analysis"), self.report_info(Mode=self.sentiment_mode, **setting),
                           sections, method, limits,
                           validity=["inset", "neutral"] if "InSet" in self.sentiment_mode else ["indoroberta"])
        columns, data = sentiment_export(rows, rules, self.sentiment_mode, APP_VERSION)
        self.sentiment_results.show_report(html, columns, data, "sentiment_sentences")

    def on_sentiment_analyzed(self, result):
        self.set_progress('model', False)
        self.button_manager.restore_states()

        mode = self.sentiment_mode
        label = str(result["sentiment_label"])
        score_type = tr(AppConstants.SCORE_TYPES.get(mode, "Score"))
        metrics = [
            (tr("Label"), label),
            *[(name, "-" if result[key] is None else f"{result[key]:.3f}")
              for name, key in ((tr("Positive"), "positive_score"), (tr("Neutral"), "neutral_score"),
                                (tr("Negative"), "negative_score"))],
            (score_type, f"{result['compound_score']:.3f}"),
        ]
        if "TextBlob" in mode and isinstance(result.get("subjectivity"), (int, float)):
            metrics.append((tr("Subjectivity (0 to 1)"), f"{result['subjectivity']:.3f}"))
        sections = [(tr("Whole-document result"), html_table([tr("Measure"), tr("Value")], metrics))]
        threshold = result.get("threshold")
        shown = threshold if threshold is not None else DEFAULT_THRESHOLDS.get(threshold_family(mode), 0.05)

        rows = result.get("rows") or []
        if rows:
            sections.extend(sentiment_sections(rows))

        if "VADER" in mode:
            method = (tr("VADER (Hutto &amp; Gilbert, 2014). Compound score from -1 to 1: ")
                      + threshold_text(shown) + ".")
            limits = [tr("Designed for short social-media text; the compound score of a long document "
                      "tends towards -1 or 1, so read the sentence distribution as well.")]
        elif "TextBlob" in mode:
            method = (tr("Lexicon-based polarity from -1 to 1: ") + threshold_text(shown) + tr(". "
                      "'Positive' and 'Negative' are the two sides of polarity, not proportions of text."))
            limits = [tr("Context and sarcasm are largely ignored.")]
        else:
            method = (tr("Flair text classifier applied to the whole document. The label is the model's "
                      "own and the score is its confidence; no extra neutral threshold is applied."))
            limits = [tr("Long documents are classified as a single unit.")]
        if result.get("unmapped"):
            limits.append(tr("The model's label name is not a known positive, negative or neutral name, "
                          "so it is shown unchanged and the three scores are left empty."))
        if result.get("scale", 1) > 1:
            method += (tr(' The custom lexicon has values beyond -1 to 1, so polarity was divided by {0} (its largest absolute value).').format(format(result['scale'], 'g')))
        if "Custom" in mode:
            method += tr(" A user-supplied lexicon or model is used: cite and describe it separately.")
        extra = {}
        if threshold is not None:
            extra["Neutral threshold"] = describe_threshold(mode, threshold)
            if abs(threshold - DEFAULT_THRESHOLDS[threshold_family(mode)]) >= 1e-9:
                limits.append(tr("The neutral threshold was changed by the user: results are not directly "
                              "comparable with results from the default threshold."))
        limits.append(tr("Validate against manual coding of a sample before reporting the results."))

        html = report_html(tr("Sentiment Analysis"), self.report_info(Mode=mode, **extra), sections, method, limits,
                           validity=["english"] + (["neutral"] if threshold is not None else []))
        if rows:
            columns, data = sentiment_export(rows, mode=mode, version=APP_VERSION, threshold=threshold)
        else:
            columns, data = ["measure", "value"], metrics
        self.sentiment_results.show_report(html, columns, data, "sentiment")


    def change_sentiment_mode(self, mode):
        """Handle sentiment mode changes with proper button states"""
        self.sentiment_mode = mode
        status_text = ""
        has_text = bool(self.text_data.strip())

        self.custom_lexicon_button.setEnabled(False)
        self.custom_model_button.setEnabled(False)
        self.sentiment_button.setEnabled(False)
        self.rules_button.setEnabled("InSet" in mode)
        self.update_sentiment_controls(mode)
        family = threshold_family(mode)
        self.threshold_spin.setEnabled(family is not None)
        if family:
            self.threshold_spin.blockSignals(True)
            self.threshold_spin.setValue(self.neutral_thresholds[family])
            self.threshold_spin.blockSignals(False)
            self.threshold_spin.setToolTip(
                tr('A sentence or text is neutral when its score lies between -threshold and +threshold. Default for {0}: {1}. Recorded in the report.').format(family, format(DEFAULT_THRESHOLDS[family], 'g')))
        else:
            self.threshold_spin.setToolTip(tr("Only used by the VADER and TextBlob modes."))

        if mode == "Flair":
            status_text = tr("Ready") if has_text else tr("Load text first!")
            if has_text and not self.flair_classifier:
                status_text = tr("The model is loaded when you press Analyze")
            self.sentiment_button.setEnabled(has_text)

        elif mode == "Flair (Custom Model)":
            # only the user's own model is needed, not the default Flair model
            self.custom_model_button.setEnabled(True)
            if self.flair_classifier_cuslang:
                status_text = tr("Ready")
                self.sentiment_button.setEnabled(has_text)
            else:
                status_text = tr("Load custom model first!")

        elif mode == "VADER (Custom Lexicon)":
            self.custom_lexicon_button.setEnabled(True)
            status_text = tr("Load custom lexicon first!") if not self.custom_lexicon_path else tr("Ready")
            self.sentiment_button.setEnabled(has_text and bool(self.custom_lexicon_path))
            if not self.custom_lexicon_path:
                QMessageBox.warning(
                    self, "Lexicon Required", 
                    "Please load a custom lexicon before analyzing sentiment."
                )

        elif mode == "TextBlob (Custom Lexicon)":
            self.custom_lexicon_button.setEnabled(True)
            status_text = tr("Load custom lexicon first!") if not self.custom_textblob_lexicon_path else tr("Ready")
            self.sentiment_button.setEnabled(has_text and bool(self.custom_textblob_lexicon_path))
            if not self.custom_textblob_lexicon_path:
                QMessageBox.warning(
                    self, "Lexicon Required", 
                    "Please load a custom lexicon before analyzing sentiment."
                )

        else:
            status_text = tr("Ready") if has_text else tr("Load text first!")
            self.sentiment_button.setEnabled(has_text)

        self.sentiment_button.setToolTip(
            tr('{0} - {1}\nClick to analyze sentiment using {2}').format(mode, status_text, mode)
        )
        self.save_settings()

    def load_custom_lexicon(self):
        options = QFileDialog.Options()
        lexicon_path, _ = QFileDialog.getOpenFileName(
            self, tr("Select Custom Lexicon File"), "", tr("Text Files (*.txt)"), options=options
        )
        if lexicon_path:
            try:
                self.button_manager.disable_other_buttons('custom_lexicon_button')
                self.custom_lexicon_button.setText(tr("Loading Lexicon..."))
                self.custom_lexicon_button.setEnabled(False)
                self.sentiment_button.setEnabled(False)

                self.lexicon_loader_thread = CustomFileLoaderThread(
                    lexicon_path, 
                    "TextBlob (Custom Lexicon)" if self.sentiment_mode == "TextBlob (Custom Lexicon)" else "lexicon"
                )
                self.lexicon_loader_thread.file_loaded.connect(self.on_lexicon_loaded)
                self.thread_manager.add_thread(self.lexicon_loader_thread)
                self.lexicon_loader_thread.start()

            except Exception as e:
                self.button_manager.restore_states()
                self.custom_lexicon_button.setText(tr("Load Lexicon"))
                QMessageBox.critical(self, tr("Error"), tr('Failed to start lexicon loading: {0}').format(str(e)))

    def on_lexicon_loaded(self, result, success):
        self.unified_progress_bar.setVisible(False)
        self.button_manager.restore_states()
        self.custom_lexicon_button.setText(tr("Load Lexicon"))
        
        try:
            if success:
                if self.sentiment_mode == "TextBlob (Custom Lexicon)":
                    self.custom_textblob_lexicon_path = result
                    self.textblob_analyzer = CustomTextBlobSentimentAnalyzer(self.custom_textblob_lexicon_path)
                    QMessageBox.information(self, tr("Success"), tr("Custom TextBlob lexicon loaded!"))
                else:
                    self.custom_lexicon_path = result
                    self.custom_vader_analyzer = CustomVaderSentimentIntensityAnalyzer(custom_lexicon_file=self.custom_lexicon_path)
                    QMessageBox.information(self, tr("Success"), tr("Custom VADER lexicon loaded!"))
                
                has_text = bool(self.text_data.strip())
                self.sentiment_button.setEnabled(has_text)
                
            else:
                raise ValueError(str(result))
                
        except Exception as e:
            if self.sentiment_mode == "TextBlob (Custom Lexicon)":
                self.custom_textblob_lexicon_path = None
                self.textblob_analyzer = None
            else:
                self.custom_lexicon_path = None
                self.custom_vader_analyzer = None
                
            QMessageBox.critical(self, tr("Error"), tr('Failed to load lexicon: {0}').format(str(e)))
            self.sentiment_button.setEnabled(False)

    def load_custom_model(self):
        options = QFileDialog.Options()
        model_path, _ = QFileDialog.getOpenFileName(
            self, tr("Select Custom Model File"), "", tr("Model Files (*.pt)"), options=options
        )
        if model_path:
            try:
                self.button_manager.disable_other_buttons('custom_model_button')
                self.custom_model_button.setText(tr("Loading Model..."))
                self.custom_model_button.setEnabled(False)
                self.sentiment_button.setEnabled(False)

                self.model_loader_thread = CustomFileLoaderThread(model_path, "model")
                self.model_loader_thread.file_loaded.connect(self.on_model_loaded)
                self.thread_manager.add_thread(self.model_loader_thread)
                self.model_loader_thread.start()

            except Exception as e:
                self.button_manager.restore_states()
                self.custom_model_button.setText(tr("Load Model"))
                QMessageBox.critical(self, tr("Error"), tr('Failed to start model loading: {0}').format(str(e)))

    def on_model_loaded(self, result, success):
        """Handle when custom Flair model is loaded"""
        self.unified_progress_bar.setVisible(False)
        self.custom_model_button.setText(tr("Load Model"))
        
        try:
            if success:
                from flair.models import TextClassifier
                from flair.data import Sentence

                if not isinstance(result, TextClassifier):
                    raise ValueError(tr("Invalid model type. Please load a valid Flair TextClassifier model."))

                test_sentence = Sentence("test")
                result.predict(test_sentence)
                
                if not test_sentence.labels:
                    raise ValueError(tr("Model didn't produce any labels"))

                self.flair_classifier_cuslang = result
                QMessageBox.information(self, tr("Success"), tr("Custom model loaded successfully!"))
                
                self.button_manager.restore_states()
                has_text = bool(self.text_data.strip())
                
                if has_text:
                    self.sentiment_button.setEnabled(True)
                    self.summarize_button.setEnabled(True)
                    self.text_stats_button.setEnabled(True)
                    if hasattr(self, 'topic_tab'):
                        if hasattr(self.topic_tab, 'analyze_topics_btn'):
                            self.topic_tab.analyze_topics_btn.setEnabled(True)
                        if hasattr(self.topic_tab, 'extract_keywords_btn'):
                            self.topic_tab.extract_keywords_btn.setEnabled(True)
                
                self.custom_model_button.setEnabled(True)
                
            else:
                raise ValueError(str(result))

        except Exception as e:
            self.flair_classifier_cuslang = None
            QMessageBox.critical(self, tr("Error"), tr('Failed to load custom model: {0}').format(str(e)))
            self.sentiment_button.setEnabled(False)
            self.button_manager.restore_states()
            self.custom_model_button.setEnabled(True)

    def load_flair_model(self):
        if self.flair_loader_thread is not None and self.flair_loader_thread.isRunning():
            return
        if not self.confirm_download("flair"):
            self.show_status(tr("Flair download cancelled"))
            return
        self.flair_pending_text = self.text_data

        try:
            self.button_manager.disable_other_buttons('sentiment_button')
            self.sentiment_button.setText(tr("Loading Flair..."))
            self.sentiment_button.setEnabled(False)
            
            self.flair_loader_thread = FlairModelLoaderThread()
            self.flair_loader_thread.model_loaded.connect(self.on_flair_model_loaded)
            self.flair_loader_thread.error_occurred.connect(self.on_flair_model_error)
            self.flair_loader_thread.finished.connect(self.cleanup_flair_thread)

            self.thread_manager.add_thread(self.flair_loader_thread)
            self.add_managed_thread(self.flair_loader_thread)

            self.flair_loader_thread.start()
            self.download_monitor.start("flair")
            
        except Exception as e:
            self.button_manager.restore_states()
            self.sentiment_button.setText(tr("Analyze Sentiment"))
            QMessageBox.critical(self, tr("Error"), tr('Failed to load Flair: {0}').format(str(e)))

    def on_flair_model_loaded(self, model):
        """Handle when default Flair model is loaded"""
        self.download_monitor.stop(tr("Flair model ready"))
        self.unified_progress_bar.setVisible(False)
        self.button_manager.restore_states()
        self.sentiment_button.setText(tr("Analyze Sentiment"))
        
        if model:
            self.flair_classifier = model
            has_text = bool(self.text_data.strip())
            
            if self.sentiment_mode == "Flair":
                self.sentiment_button.setEnabled(has_text)
            
        else:
            self.sentiment_button.setEnabled(False)
            QMessageBox.critical(self, tr("Error"), tr("Failed to load Flair model"))

    def on_flair_model_error(self, error):
        self.download_monitor.stop(tr("Flair model failed to load"))
        self.unified_progress_bar.setVisible(False)
        self.button_manager.restore_states()
        self.sentiment_button.setText(tr("Analyze Sentiment"))
        QMessageBox.critical(self, tr("Loading Error"), tr('Failed to load Flair model: {0}').format(error))

    def cleanup_flair_thread(self):
        self.progress_timer.stop()
        self.unified_progress_bar.setValue(0)
        self.unified_progress_bar.setVisible(False)
        self.thread_manager.remove_thread(self.flair_loader_thread)
        self.flair_loader_thread = None
        # run the analysis the user asked for, unless the mode or the text changed meanwhile
        pending, self.flair_pending_text = self.flair_pending_text, None
        if (pending is not None and pending is self.text_data
                and self.flair_classifier and self.sentiment_mode == "Flair"):
            self.analyze_sentiment()        

    def show_sentiment_mode_info(self):
        """Show sentiment mode info dialog using DialogFactory"""
        dialog = DialogFactory.create_info_dialog(
            self, tr("Sentiment Analysis Modes"), SENTIMENT_INFO_HTML, modal=False, min_size=(640, 520)
        )
        dialog.show()


    def _update_progress_animation(self):
        """Smooth indeterminate progress animation"""
        if hasattr(self, 'unified_progress_bar') and self.unified_progress_bar.isVisible():
            current = self.unified_progress_bar.value()
            next_value = (current + 2) % 100
            self.unified_progress_bar.setValue(next_value)

    def update_stopwords_for_topic(self, custom_stopwords=None):
        """Initialize and update stopwords with consistent preprocessing"""
        if self.text_language == "id":
            default_stopwords = set(indonesian_stopwords())
        else:
            try:
                from nltk.corpus import stopwords
                default_stopwords = set(stopwords.words('english'))
            except (ImportError, LookupError):
                default_stopwords = STOPWORDS
            
        default_stopwords = {word.lower().strip() for word in default_stopwords}
        
        if custom_stopwords:
            custom_stopwords = {word.lower().strip() for word in custom_stopwords if word.strip()}
            self.stop_words = default_stopwords.union(custom_stopwords)
        else:
            self.stop_words = default_stopwords

        vectorizer_config = {
            'token_pattern': r'(?u)\b[a-zA-Z][a-zA-Z0-9\'-]*[a-zA-Z0-9]\b',
            'stop_words': list(self.stop_words),
            'lowercase': True,
            'strip_accents': 'unicode',
            'max_features': 1000,
            'min_df': 1,
            'max_df': 1.0
        }
        
        from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
        self.vectorizer = CountVectorizer(**vectorizer_config)
        self.tfidf = TfidfVectorizer(**vectorizer_config)

    def _extract_tfidf(self, text, num_keywords):
        """Extract keywords using TF-IDF with consistent preprocessing"""
        if not hasattr(self, 'stop_words'):
            self.update_stopwords_for_topic()
            
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(
            token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z0-9\'-]*[a-zA-Z0-9]\b',
            stop_words=list(self.stop_words),
            lowercase=True,
            strip_accents='unicode',
            min_df=1,
            max_df=1.0
        )
        
        try:
            sentences = split_sentences(text) or [text]
                
            response = vectorizer.fit_transform(self.simplified_documents(text, sentences))
            feature_names = vectorizer.get_feature_names_out()
            
            scores = np.asarray(response.mean(axis=0)).ravel()
            
            pairs = list(zip(scores, feature_names))
            pairs.sort(reverse=True)
            
            return [{'keyword': word, 'score': score} 
                    for score, word in pairs[:num_keywords]]
                    
        except ValueError as e:
            logger.error(f"TF-IDF extraction error: {str(e)}")
            return [{'keyword': tr('Error: No valid keywords found'), 'score': 0.0}]

    def _process_topic_modeling(self, text, num_topics, model_type='lda'):
        """Generic topic modeling processor"""
        try:
            from sklearn.decomposition import LatentDirichletAllocation, NMF
            sentences = split_sentences(text) or [text]

            vectorizer = self.vectorizer if model_type == 'lda' else self.tfidf
            dtm = vectorizer.fit_transform(self.simplified_documents(text, sentences))

            if model_type == 'nmf':
                max_possible_topics = min(dtm.shape[0], dtm.shape[1])
                if num_topics > max_possible_topics:
                    raise ValueError(tr('Number of topics ({0}) cannot exceed {1} for NMF with this dataset').format(num_topics, max_possible_topics))

            num_topics = min(num_topics, max(2, dtm.shape[1] - 1))

            model_class = LatentDirichletAllocation if model_type == 'lda' else NMF
            model_opts = {
                'n_components': num_topics,
                'random_state': 42,
                'max_iter': 20 if model_type == 'lda' else 500
            }
            if model_type == 'nmf':
                model_opts['init'] = 'nndsvd'
                model_opts['tol'] = 1e-4
            else:
                model_opts['learning_method'] = 'online'

            model = model_class(**model_opts)
            weights = model.fit_transform(dtm)

            # sentences without any vocabulary word are not assigned to a topic
            usable = (np.asarray((dtm > 0).sum(axis=1)).ravel() > 0) & (weights.sum(axis=1) > 0)
            totals = weights.sum(axis=1, keepdims=True)
            shares = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)
            dominant = shares.argmax(axis=1)
            present = (dtm > 0).toarray()

            terms = vectorizer.get_feature_names_out()
            topics = []
            for index, component in enumerate(model.components_):
                top = component.argsort()[:-10 - 1:-1]
                # UMass coherence over the top terms
                pairs = [np.log((np.sum(present[:, a] & present[:, b]) + 1) / max(1, present[:, b].sum()))
                         for i, a in enumerate(top) for b in top[:i]]
                members = np.where(usable & (dominant == index))[0]
                example = sentences[members[shares[members, index].argmax()]] if len(members) else ""
                total_weight = component.sum()
                topics.append({
                    'topic': tr('Topic {0}').format(index + 1),
                    'terms': [str(terms[i]) for i in top],
                    'term_weights': [float(component[i] / total_weight) if total_weight else 0.0 for i in top],
                    'sentences': int(len(members)),
                    'share': float(len(members) / max(1, usable.sum())),
                    'coherence': float(np.mean(pairs)) if pairs else 0.0,
                    'example': example,
                    'corpus': (len(sentences), int(usable.sum()), len(terms)),
                })
            return topics

        except Exception as e:
            logger.error(f"{model_type.upper()} Analysis error: {str(e)}")
            raise ValueError(tr('Topic analysis failed: {0}').format(str(e)))

    def analyze_topics_lda(self, text, num_topics=5):
        """LDA topic analysis wrapper"""
        return self._process_topic_modeling(text, num_topics, 'lda')

    def analyze_topics_nmf(self, text, num_topics=5):
        """NMF topic analysis wrapper"""
        return self._process_topic_modeling(text, num_topics, 'nmf')

    def extract_keywords(self, text, method='tfidf', num_keywords=10):
        """Keyword extraction using various methods"""
        if method == 'tfidf':
            return self._extract_tfidf(text, num_keywords)
        elif method == 'yake':
            return self._extract_yake(text, num_keywords)
        elif method == 'rake':
            return self._extract_rake(text, num_keywords)
        else:
            raise ValueError(tr('Unknown keyword extraction method: {0}').format(method))

    def _extract_yake(self, text, num_keywords):
        """YAKE extraction"""
        import yake
        kw_extractor = yake.KeywordExtractor(
            lan=self.text_language,
            n=2,
            windowsSize=2,
            top=num_keywords,
            stopwords=list(self.stop_words) if hasattr(self, 'stop_words') else None
        )
        try:
            keywords = kw_extractor.extract_keywords(text)
            return [{'keyword': kw[0], 'score': kw[1]} for kw in keywords]
        except Exception:
            return [{'keyword': tr('Error: YAKE extraction failed'), 'score': 0.0}]

    def _extract_rake(self, text, num_keywords):
        """RAKE extraction"""
        try:
            import rake_nltk
            rake = rake_nltk.Rake(stopwords=list(self.stop_words) if hasattr(self, 'stop_words') else None)
            rake.extract_keywords_from_text(text)
            keywords = rake.get_ranked_phrases_with_scores()
            keywords.sort(reverse=True)
            return [{'keyword': kw[1], 'score': kw[0]} for kw in keywords[:num_keywords]]
        except Exception:
            return [{'keyword': tr('Error: RAKE extraction failed'), 'score': 0.0}]
    
    def load_stopwords_file(self):
        """Load stopwords from a text file"""
        try:
            options = QFileDialog.Options()
            file_path, _ = QFileDialog.getOpenFileName(
                self, 
                tr("Load Stopwords File"), 
                "", 
                tr("Text Files (*.txt);;All Files (*)"), 
                options=options
            )
            
            if file_path:
                with open(file_path, 'r', encoding='utf-8') as file:
                    stopwords = file.read().strip()
                    current_text = self.stopword_entry.toPlainText().strip()
                    if (current_text):
                        stopwords = current_text + "\n" + stopwords
                    self.stopword_entry.setPlainText(stopwords)
                    QMessageBox.information(self, tr("Success"), tr("Stopwords loaded successfully!"))
                    
        except Exception as e:
            QMessageBox.critical(self, tr("Error"), tr('Failed to load stopwords file: {0}').format(str(e)))

    def show_token_warning(self, tokens):
        """Show non-blocking warning message about detected tokens"""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Information)
        msg.setWindowTitle(tr("Analysis Notification"))
        msg.setWindowModality(Qt.NonModal)
        msg.setTextFormat(Qt.TextFormat.RichText)
        
        message = tr('\n        <b>Inconsistent tokens detected:</b> "{0}"<br><br>\n\n        These tokens were detected by the tokenizer but are not found in your stopwords list.  \n        This is not necessarily an issue, but it may indicate:<br>\n        • Some unimportant words slipping through.<br>\n        • Potential noise in your dataset.<br><br>\n\n        <b>No immediate action is required.</b> However, if you\'d like to refine your stopwords list, you may consider the following:<br>\n        1. Review these tokens.<br>\n        2. Add them to the stopwords list if they are irrelevant.<br>\n        3. Regenerate the analysis for improved results.<br><br>\n\n        <i>You can add them directly via the stopwords entry field.</i>\n        ').format(tokens)

        msg.setText(message)
        msg.setStandardButtons(QMessageBox.Ok)
        
        msg.show()

    def cleanup_cache(self):
        """Clear cached resources when memory is low"""
        try:
            self.cache_manager.clear_all_caches()
        except Exception as e:
            logger.error(f"Cache cleanup error: {e}")

    def summarize_text(self):
        if not self.text_data:
            QMessageBox.critical(self, tr("Error"), tr("No text data available for summarization.\nPlease load a text file first."))
            return

        if not self.ensure_nltk(NLTK_TOKENIZER, tr("Summarize"), required=True):
            return
        if self.text_language == "id":
            self.ensure_nltk(("stopwords",), tr("Summarize"))

        self.summary_view.clear()
        self.disable_buttons()
        self.summarize_thread = SummarizeThread(
            self.text_data, self.import_stopwords() if self.text_language == "id" else None)
        self.summarize_thread.summary_ready.connect(self.show_summary)
        self.summarize_thread.error_occurred.connect(self.handle_summarize_error)
        self.summarize_thread.finished.connect(self.enable_buttons)
        self.thread_manager.add_thread(self.summarize_thread)
        self.summarize_thread.start()

    def show_summary(self, summary):
        chosen, total = summary["sentences"], summary["total"]
        if chosen:
            html = report_html(
                tr("Extractive Summary"),
                self.report_info(**{tr("Sentences selected"): tr('{0} of {1}').format(len(chosen), total)}),
                [(tr("Summary"), "".join(f"<p>{escape(text)}</p>" for _, text in chosen)),
                 (tr("Position in the original text"), html_table([tr("Sentence no."), tr("Sentence")], chosen))],
                tr("Latent Semantic Analysis (sumy) selects up to five existing sentences and keeps "
                "their original order. No sentence is rewritten."),
                [tr("Important points outside the selected sentences are left out."),
                 tr("Check the selected sentences against the full text before quoting them as a summary.")],
                validity=["summary"])
        else:
            html = tr("<p>No summary could be produced for this text.</p>")
        self.summary_view.show_report(html, ["sentence_no", "sentence"], chosen, "summary")
        self.data_tabs.setCurrentWidget(self.summary_view)

    def handle_summarize_error(self, error_msg):
        QMessageBox.critical(self, tr("Error"), tr('Failed to summarize text: {0}').format(error_msg))
        self.enable_buttons()


    def cleanup_threads(self):
        """Clean up all running threads before application exit"""
        logger.info("Cleaning up threads before exit")
        
        # Stop all threads with proper timeout
        self.thread_manager.stop_all_threads(wait_timeout=AppConstants.THREAD_TIMEOUT["SOFT"])
        
        # Log any remaining threads that couldn't be stopped
        if self.thread_manager.active_threads:
            thread_names = [t.objectName() or "unnamed" for t in self.thread_manager.active_threads]
            logger.warning(f"Some threads could not be stopped: {thread_names}")


    def register_cached_functions(self):
        """Mendaftarkan semua fungsi yang menggunakan lru_cache ke cache manager"""
        # Daftarkan metode dengan lru_cache
        for name in dir(self):
            if name.startswith('__'):  # Lewati metode internal
                continue
                
            try:
                attr = getattr(self.__class__, name)
                # Hanya periksa apakah ini adalah cached_property
                if isinstance(attr, cached_property):
                    self.cache_manager.register_cached_property(self, name)
            except (AttributeError, TypeError):
                pass
            
            try:
                # Periksa metode instance yang memiliki cache_clear
                attr = getattr(self, name, None)
                if callable(attr) and hasattr(attr, 'cache_clear'):
                    self.cache_manager.register_cached_function(attr)
            except (AttributeError, TypeError):
                pass
        
        # Daftarkan fungsi global dengan lru_cache (daftar eksplisit: fungsi ini berada di modul lain)
        for func in CACHED_FUNCTIONS:
            self.cache_manager.register_cached_function(func)

    def clear_caches(self):
        """Membersihkan semua cache secara manual"""
        self.cache_manager.clear_all_caches()
        self.statusBar().showMessage(tr("All caches cleared"), 3000)
