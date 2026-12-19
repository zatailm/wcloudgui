"""Dialog windows: InSet rules, table column choice, information dialogs"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTextBrowser, QVBoxLayout
from .i18n import tr
from .sentiment import DEFAULT_RULES, RULE_LISTS, RULE_NUMBERS, parse_terms, rule_conflicts
from .simplify import parse_exceptions
from .text import longest_column, table_column


def framed(widget):
    """Put a thin border around a number box so that it is visibly an input, in light and dark mode"""
    widget.setFrame(False)
    box = QFrame()
    box.setObjectName("spinframe")
    box.setStyleSheet("QFrame#spinframe { border: 1px solid palette(mid); border-radius: 4px; }")
    layout = QHBoxLayout(box)
    layout.setContentsMargins(1, 1, 1, 1)
    layout.addWidget(widget)
    return box


class WordListDialog(QDialog):
    """Edit a list of words (one per line); nothing changes unless OK is pressed"""

    def __init__(self, title, intro, words, default_words, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(420, 380)
        self.default_words = tuple(default_words)
        self.words = tuple(words)
        note = QLabel(intro)
        note.setWordWrap(True)
        self.editor = QPlainTextEdit()
        self.editor.setPlainText("\n".join(self.words))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.button(QDialogButtonBox.RestoreDefaults).setText(tr("Reset to Default"))
        buttons.accepted.connect(self.accept_words)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            lambda: self.editor.setPlainText("\n".join(self.default_words)))
        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addWidget(self.editor, 1)
        layout.addWidget(buttons)

    def accept_words(self):
        self.words = parse_exceptions(self.editor.toPlainText())
        self.accept()


class InSetRulesDialog(QDialog):
    """Edit the InSet rules; nothing changes unless every entry is valid and OK is pressed"""

    def __init__(self, rules, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("InSet Rules"))
        self.setMinimumWidth(720)
        self.result_rules = dict(rules)

        note = QLabel(tr("These rules are Textplora heuristics, not a standard. They apply only to the "
                      "InSet mode and are recorded in the report. Separate entries with commas. "
                      "An empty list turns that rule off. Neutral band: 0 means a sentence is neutral "
                      "only when its weights sum to exactly zero; 0.1 makes every sentence with a score "
                      "between -0.1 and 0.1 neutral."))
        note.setWordWrap(True)
        grid = QGridLayout()
        hints = {"strong": tr("e.g. tidak, bukan, belum"),
                 "soft": tr("e.g. kurang, agak kurang"),
                 "contrast": tr("e.g. tetapi, tapi, namun"),
                 "ignored": tr("lexicon words not to be scored, e.g. yang, saya, dari")}
        helps = {"strong": tr("Multiplies the next matched word by the strong multiplier (-1 reverses it)."),
                 "soft": tr("Gradual negators: use their own multiplier."),
                 "contrast": tr("Words that introduce the main point. Not suited to 'meskipun' or 'walaupun', "
                             "which introduce the minor point."),
                 "ignored": tr("These words are not scored on their own; lexicon phrases still are.")}
        self.lists, self.numbers = {}, {}
        row = 0
        for key, label in RULE_LISTS.items():
            edit = QLineEdit()
            edit.setPlaceholderText(hints[key])
            edit.setToolTip(helps[key])
            grid.addWidget(QLabel(label + ":"), row, 0)
            grid.addWidget(edit, row, 1)
            self.lists[key] = edit
            row += 1
        for key, (label, low, high) in RULE_NUMBERS.items():
            if key == "window":
                box = QSpinBox()
            else:
                box = QDoubleSpinBox()
                box.setDecimals(2)
                box.setSingleStep(0.05 if key == "neutral_band" else 0.1)
            box.setRange(low, high)
            grid.addWidget(QLabel(label + ":"), row, 0)
            grid.addWidget(box, row, 1)
            self.numbers[key] = box
            row += 1

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel
                                   | QDialogButtonBox.RestoreDefaults)
        buttons.button(QDialogButtonBox.RestoreDefaults).setText(tr("Reset to Default"))
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(lambda: self.fill(DEFAULT_RULES))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(note)
        layout.addLayout(grid)
        layout.addWidget(buttons)
        self.fill(rules)

    def fill(self, rules):
        for key, edit in self.lists.items():
            edit.setText(", ".join(rules[key]))
            edit.setCursorPosition(0)
        for key, box in self.numbers.items():
            box.setValue(rules[key])

    def accept(self):
        rules, problems = {}, []
        for key, edit in self.lists.items():
            rules[key], invalid = parse_terms(edit.text())
            if invalid:
                problems.append(tr('{0}: not valid: {1}').format(RULE_LISTS[key], ', '.join(invalid)))
        problems += rule_conflicts(rules)
        if problems:
            QMessageBox.warning(self, "InSet Rules", "\n".join(problems)
                                + "\n\nUse words or phrases of up to 4 words, and each in one list only.")
            return
        for key, box in self.numbers.items():
            box.interpretText()
            value = box.value()
            rules[key] = value if key == "window" else round(value, 2)
        self.result_rules = rules
        super().accept()

class TableColumnDialog(QDialog):
    """Choose the sheet and the one column that holds the text"""

    def __init__(self, tables, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Choose Text Column"))
        self.setMinimumWidth(640)
        self.tables = tables
        self.sheet = QComboBox()
        self.sheet.addItems(list(tables))
        self.header = QCheckBox(tr("First row holds the column names"))
        self.header.setChecked(True)
        self.column = QComboBox()
        self.preview = QLabel()
        self.preview.setTextFormat(Qt.PlainText)
        self.preview.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(tr("Each row of the chosen column becomes one unit of analysis.")))
        layout.addWidget(QLabel(tr("Sheet:")))
        layout.addWidget(self.sheet)
        layout.addWidget(self.header)
        layout.addWidget(QLabel(tr("Text column:")))
        layout.addWidget(self.column)
        layout.addWidget(self.preview)
        layout.addWidget(buttons)
        self.sheet.currentIndexChanged.connect(lambda _: self.list_columns())
        self.header.toggled.connect(lambda _: self.list_columns())
        self.column.currentIndexChanged.connect(lambda _: self.show_preview())
        self.list_columns()

    def list_columns(self):
        frame = self.tables[self.sheet.currentText()]
        has_header = self.header.isChecked()
        self.column.blockSignals(True)
        self.column.clear()
        for index in range(frame.shape[1]):
            self.column.addItem(table_column(frame, index, has_header)[0])
        self.column.setCurrentIndex(longest_column(frame, has_header))
        self.column.blockSignals(False)
        self.show_preview()

    def selection(self):
        frame = self.tables[self.sheet.currentText()]
        return table_column(frame, self.column.currentIndex(), self.header.isChecked())

    def show_preview(self):
        _, cells, skipped = self.selection()
        examples = "\n".join(f"- {cell[:150]}" for cell in cells[:3])
        self.preview.setText(tr('{0} rows with text, {1} empty or without letters.\n{2}').format(len(cells), skipped, examples))

class DialogFactory:
    """Factory class untuk membuat dialog yang umum digunakan"""
    
    @staticmethod
    def create_info_dialog(parent, title, content, modal=True, min_size=(500, 400)):
        """
        Membuat dialog informasi dengan QTextBrowser
        
        Args:
            parent: Widget parent
            title: Judul dialog
            content: Konten HTML untuk ditampilkan
            modal: Apakah dialog bersifat modal
            min_size: Ukuran minimum dialog (width, height)
            
        Returns:
            QDialog: Dialog yang sudah dikonfigurasi
        """
        dialog = QDialog(parent)
        dialog.setWindowTitle(title)
        dialog.setMinimumSize(*min_size)
        
        if modal:
            dialog.setWindowModality(Qt.ApplicationModal)
        else:
            dialog.setWindowModality(Qt.NonModal)
            
        dialog.setSizeGripEnabled(True)
        
        layout = QVBoxLayout()
        
        text_browser = QTextBrowser()
        text_browser.setHtml(content)
        text_browser.setOpenExternalLinks(True)
        text_browser.setReadOnly(True)
        layout.addWidget(text_browser)
        
        close_button = QPushButton(tr("Close"))
        close_button.clicked.connect(dialog.accept)
        layout.addWidget(close_button)
        
        dialog.setLayout(layout)
        return dialog
