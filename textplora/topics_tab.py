"""The Topics & Keywords tab"""

from PySide6.QtWidgets import QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget
from html import escape
from .i18n import tr
from .dialogs import DialogFactory, framed
from .infotext import KEYWORD_INFO_HTML, TOPIC_INFO_HTML
from .reports import ResultPanel, html_table, report_html
from .text import KEYWORD_METHODS, NLTK_TOKENIZER, keyword_table
from .threads import KeywordExtractionThread, TopicAnalysisThread


class TopicAnalysisTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = ""
        self.parent_widget = parent
        self.initUI()
        self.topic_thread = None
        self.keyword_thread = None
        
    def initUI(self):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(1, 1, 1, 1)
        main_layout.setSpacing(5)

        group_layout = QHBoxLayout()
     
        topic_group = QGroupBox(tr("Topic Modeling"))
        topic_layout = QGridLayout()
        topic_layout.setContentsMargins(10, 5, 10, 5)
        topic_layout.setVerticalSpacing(2)
        
        topic_layout.addWidget(QLabel(tr("Method:")), 0, 0)
        self.topic_method = QComboBox()
        self.topic_method.addItems(['LDA', 'NMF'])
        self.topic_method.setToolTip(
            tr("LDA (For discovering topics in large text corpora)\n"
            "NMF (For extracting hidden topics using non-negative features)")
        )
        topic_layout.addWidget(self.topic_method, 0, 1)
        topic_info = QPushButton(tr("Info"))
        topic_info.clicked.connect(lambda: self.show_info("Topic Modeling", TOPIC_INFO_HTML))
        topic_layout.addWidget(topic_info, 0, 2)
        
        topic_layout.addWidget(QLabel(tr("Number of Topics:")), 1, 0)
        self.num_topics = QSpinBox()
        self.num_topics.setRange(1, 20)
        self.num_topics.setValue(5)
        topic_layout.addWidget(framed(self.num_topics), 1, 1)
        
        self.analyze_topics_btn = QPushButton(tr("Analyze Topics"))
        topic_layout.addWidget(self.analyze_topics_btn, 2, 0, 1, 3)
        self.topic_results = ResultPanel(tr("Topics appear here"))
        topic_layout.addWidget(self.topic_results, 3, 0, 1, 3)
        
        topic_group.setLayout(topic_layout)
        group_layout.addWidget(topic_group)

        keyword_group = QGroupBox(tr("Keyword Extraction")) 
        keyword_layout = QGridLayout()
        keyword_layout.setContentsMargins(10, 5, 10, 5)
        keyword_layout.setVerticalSpacing(2)
        
        keyword_layout.addWidget(QLabel(tr("Method:")), 0, 0)
        self.keyword_method = QComboBox()
        self.keyword_method.addItems(['TF-IDF', 'YAKE', 'RAKE'])
        self.keyword_method.setToolTip(
            tr("TF-IDF (For identifying important words based on frequency)\n"
            "RAKE (For extracting keywords from short texts)\n"
            "YAKE (For extracting context-based keywords from documents)")            
        )
        keyword_layout.addWidget(self.keyword_method, 0, 1)
        keyword_info = QPushButton(tr("Info"))
        keyword_info.clicked.connect(lambda: self.show_info("Keyword Extraction", KEYWORD_INFO_HTML))
        keyword_layout.addWidget(keyword_info, 0, 2)
        
        keyword_layout.addWidget(QLabel(tr("Number of Keywords:")), 1, 0)
        self.num_keywords = QSpinBox()
        self.num_keywords.setRange(5, 50)
        self.num_keywords.setValue(10)
        keyword_layout.addWidget(framed(self.num_keywords), 1, 1)
        
        self.extract_keywords_btn = QPushButton(tr("Extract Keywords"))
        keyword_layout.addWidget(self.extract_keywords_btn, 2, 0, 1, 3)
        self.keyword_results = ResultPanel(tr("Keywords appear here"))
        keyword_layout.addWidget(self.keyword_results, 3, 0, 1, 3)
        
        keyword_group.setLayout(keyword_layout)
        group_layout.addWidget(keyword_group)
        
        main_layout.addLayout(group_layout)
        self.setLayout(main_layout)

        self.analyze_topics_btn.setEnabled(False)
        self.extract_keywords_btn.setEnabled(False)
        
        self.analyze_topics_btn.clicked.connect(self.analyze_topics)
        self.extract_keywords_btn.clicked.connect(self.extract_keywords)

    def show_info(self, title, html):
        dialog = DialogFactory.create_info_dialog(self, title, html, modal=False, min_size=(560, 480))
        dialog.show()

    def set_text(self, text):
        self.text = text
        self.topic_results.clear()
        self.keyword_results.clear()
        has_text = bool(text.strip())
        self.analyze_topics_btn.setEnabled(has_text)
        self.extract_keywords_btn.setEnabled(has_text)
        
    def analyze_topics(self):
        if not self.text.strip():
            QMessageBox.warning(self, "Error", "Please load text first!")
            return
            
        if self.parent_widget:
            self.parent_widget.ensure_nltk(("stopwords",), tr("Topic modeling"))

        try:
            if self.parent_widget:
                custom_stopwords = self.parent_widget.import_stopwords()
                self.parent_widget.update_stopwords_for_topic(custom_stopwords)
                self.parent_widget.refresh_simplify()

            method = self.topic_method.currentText()
            num_topics = self.num_topics.value()
            
            self.parent_widget.button_manager.disable_other_buttons('analyze_topics_btn')
            
            if self.parent_widget:
                self.topic_results.clear()
                self.parent_widget.set_progress('topics')
            
            self.topic_thread = TopicAnalysisThread(self.text, num_topics, method.lower())
            self.topic_thread.setParent(self.parent_widget)
            self.topic_thread.finished.connect(self.on_topic_analysis_complete)
            self.topic_thread.error.connect(self.on_analysis_error)
            self.topic_thread.start()
            
        except Exception as e:
            QMessageBox.critical(self, tr("Error"), tr('Topic analysis failed: {0}').format(str(e)))
            self.parent_widget.button_manager.restore_states()
            if self.parent_widget:
                self.parent_widget.set_progress('topics', False)
            
    def extract_keywords(self):
        if not self.text.strip():
            QMessageBox.warning(self, "Error", "Please load text first!")
            return
            
        if self.parent_widget:
            if (self.keyword_method.currentText() == "RAKE" and
                    not self.parent_widget.ensure_nltk(NLTK_TOKENIZER, "RAKE", required=True)):
                return
            self.parent_widget.ensure_nltk(("stopwords",), tr("Keyword extraction"))

        try:
            if self.parent_widget:
                custom_stopwords = self.parent_widget.import_stopwords()
                self.parent_widget.update_stopwords_for_topic(custom_stopwords)
                self.parent_widget.refresh_simplify()

            method = self.keyword_method.currentText().lower().replace('-', '')
            num_keywords = self.num_keywords.value()
            
            self.parent_widget.button_manager.disable_other_buttons('extract_keywords_btn')
            
            if self.parent_widget:
                self.keyword_results.clear()
                self.parent_widget.set_progress('keywords')
            
            self.keyword_thread = KeywordExtractionThread(self.text, method, num_keywords)
            self.keyword_thread.setParent(self.parent_widget)
            self.keyword_thread.finished.connect(self.on_keyword_extraction_complete)
            self.keyword_thread.error.connect(self.on_analysis_error)
            self.keyword_thread.start()
            
        except Exception as e:
            QMessageBox.critical(self, tr("Error"), tr('Keyword extraction failed: {0}').format(str(e)))
            self.parent_widget.button_manager.restore_states()
            if self.parent_widget:
                self.parent_widget.set_progress('keywords', False)

    def on_topic_analysis_complete(self, topics):
        if self.parent_widget:
            self.parent_widget.set_progress('topics', False)
        self.parent_widget.button_manager.restore_states()
        self.show_results_dialog(self.topic_method.currentText(), topics)

    def on_keyword_extraction_complete(self, keywords):
        if self.parent_widget:
            self.parent_widget.set_progress('keywords', False)
        self.parent_widget.button_manager.restore_states()
        self.show_keyword_dialog(self.keyword_method.currentText(), keywords)

    def on_analysis_error(self, error_msg):
        if self.parent_widget:
            self.parent_widget.set_progress('topics', False)
            self.parent_widget.set_progress('keywords', False)
        self.parent_widget.button_manager.restore_states()
        QMessageBox.critical(self, tr("Error"), error_msg)

    def show_results_dialog(self, method, topics):
        total, used, vocabulary = topics[0]["corpus"]
        overview = [(t["topic"], t["sentences"], f"{100 * t['share']:.1f}%", f"{t['coherence']:.2f}",
                     ", ".join(t["terms"][:5])) for t in topics]
        sections = [(tr("Overview"), html_table(
            [tr("Topic"), tr("Sentences"), tr("Share"), tr("Coherence (UMass)"), tr("Leading terms")], overview))]
        rows = []
        for topic in topics:
            body = html_table([tr("Term"), tr("Weight within topic")],
                              [(term, f"{w:.3f}") for term, w in zip(topic["terms"], topic["term_weights"])])
            if topic["example"]:
                body += tr('<p><b>Representative sentence:</b> {0}</p>').format(escape(topic['example']))
            sections.append((topic["topic"], body))
            rows.extend((topic["topic"], rank, term, f"{weight:.5f}", topic["sentences"],
                         f"{topic['coherence']:.3f}")
                        for rank, (term, weight) in enumerate(zip(topic["terms"], topic["term_weights"]), 1))

        limits = [tr("Topic labels are not produced automatically: interpret the terms and sentences yourself."),
                  tr("Results depend on the number of topics and the stopwords; compare several settings.")]
        if used < 100:
            limits.insert(0, f"<b>Only {used} usable sentences.</b> This is very little for topic "
                             "modeling; treat the topics as exploratory.")
        info = self.parent_widget.report_info(**{
            tr("Method"): method, tr("Topics requested"): self.num_topics.value(), tr("Topics fitted"): len(topics),
            tr("Sentences (used / all)"): f"{used} / {total}", tr("Vocabulary size"): vocabulary, tr("Random seed"): 42,
            **self.parent_widget.simplify_info()})
        html = report_html(
            tr('{0} Topic Modeling').format(method), info, sections,
            tr("Each sentence is a document (scikit-learn; LDA on word counts, NMF on TF-IDF). A sentence "
            "belongs to its highest-weighted topic. UMass coherence is computed on the ten leading terms; "
            "higher values (near or above 0) mean the terms occur together more often."),
            limits, validity=["topics"])
        self.topic_results.show_report(
            html, ["topic", "rank", "term", "weight", "sentences", "coherence_umass"], rows, "topics")
        
    def show_keyword_dialog(self, method, keywords):
        if keywords and str(keywords[0]["keyword"]).startswith("Error"):
            self.keyword_results.show_report(
                f"<p>{escape(str(keywords[0]['keyword']))}</p>", [], [], "keywords")
            return
        score_name, description = KEYWORD_METHODS[method]
        uses_simplified = method == "TF-IDF" and self.parent_widget.simplify_active[0] != "none"
        rows = keyword_table(keywords, self.text,
                             self.parent_widget.get_simplifier(self.text).apply if uses_simplified else None)
        short = [(r[0], r[1], r[2], r[3], r[4]) for r in rows]
        sections = [
            (tr("Ranked keywords"), html_table([tr("Rank"), tr("Keyword"), score_name, tr("Occurrences"), tr("Sentences")], short)),
            (tr("Keywords in context (first occurrence)"),
             html_table([tr("Keyword"), tr("Sentence")], [(r[1], r[5]) for r in rows if r[5]])),
        ]
        info = self.parent_widget.report_info(
            **{tr("Method"): method, tr("Keywords requested"): self.num_keywords.value(),
               **(self.parent_widget.simplify_info() if uses_simplified else {})})
        html = report_html(
            tr('{0} Keyword Extraction').format(method), info, sections, description,
            [tr("Scores from different methods are not comparable with each other."),
             tr("Occurrences are exact word matches; inflected forms are not included.")],
            validity=["keywords"])
        score_column = "score_lower_is_better" if method == "YAKE" else "score"
        self.keyword_results.show_report(
            html, ["rank", "keyword", score_column, "occurrences", "sentences", "first_context"],
            rows, "keywords")
