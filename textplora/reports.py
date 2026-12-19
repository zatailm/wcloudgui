"""HTML reports, CSV export and the result panel"""

import csv
import re
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QMessageBox, QPushButton, QTextBrowser, QVBoxLayout, QWidget
from html import escape
from pathlib import Path
from .i18n import tr


def html_table(columns, rows):
    head = "".join(f"<th>{escape(str(c))}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>" for row in rows)
    return (f'<table border="1" cellspacing="0" cellpadding="3" width="100%">'
            f'<tr style="background-color:#d3d3d3; color:black">{head}</tr>{body}</table>')

class Report(str):
    """The report as it is saved (analysis information first). 'screen' is the same content with the
    results first, which is what the panel shows so that the answer is visible without scrolling."""
    screen = ""


VALIDITY_GENERAL = ("These results are produced automatically and are estimates, not the truth. Their accuracy depends "
                    "on the type of text, the language and the method chosen. Before using them in writing or "
                    "decisions, check a sample of the results by reading the texts yourself, or compare them with "
                    "your own manual coding (Validation tab). State the version, method and settings shown in "
                    "this report. Do not use these results to judge individuals.")

VALIDITY_NOTES = {
    "inset": ("InSet (lexicon): only counts words that are in its dictionary. Context, sarcasm and terms specific "
              "to your field are not understood. A text with few sentiment words may be labelled neutral."),
    "indoroberta": ("IndoRoBERTa: trained on reviews and comments (SmSA), so accuracy on formal text such as policy "
                    "documents or interview transcripts may differ. Each sentence is judged on its own, without "
                    "the sentences around it."),
    "english": "VADER, TextBlob and Flair are meant for English. Text in other languages will not be scored correctly.",
    "neutral": ("The default neutral threshold or range is only a starting choice, not a truth. Changing it changes "
                "the results, and the change is recorded in this report."),
    "topics": ("Topic models: you choose the number of topics, and a topic label is a human interpretation. Many "
               "documents are needed, and results can change when settings are changed."),
    "keywords": ("Keyword methods (YAKE, RAKE, TF-IDF) are statistics about words and how often they occur, not an "
                 "understanding of meaning."),
    "summary": "The summary selects sentences that already exist; it does not rewrite them, and it can miss something important.",
    "frequency": ("A word cloud or word count shows how often words occur. The result depends strongly on the "
                  "stopword list and does not prove anything by itself."),
}


def report_html(title, info, sections, method, limits, validity=None):
    """validity: keys of VALIDITY_NOTES for the validity note at the end (None for none, e.g. the validation report)"""
    head = f'<meta charset="utf-8"><h2>{escape(tr(title))}</h2>'
    info_table = html_table([tr("Analysis information"), ""], [(tr(str(k)), v) for k, v in info.items()])
    body = "".join(f"<h3>{escape(tr(heading))}</h3>{text}" for heading, text in sections)
    tail = (f"<h3>{tr('Method')}</h3><p>{tr(method)}</p>"
            f"<h3>{tr('Limitations')}</h3><ul>" + "".join(f"<li>{tr(item)}</li>" for item in limits) + "</ul>")
    if validity:
        tail += (f"<h3>{tr('Validity note')}</h3><p>{tr(VALIDITY_GENERAL)}</p><ul>"
                 + "".join(f"<li>{tr(VALIDITY_NOTES[key])}</li>" for key in validity) + "</ul>")
    report = Report(head + info_table + body + tail)
    report.screen = head + body + f"<h3>{tr('Analysis information')}</h3>" + info_table + tail
    return report

def write_table_csv(path, columns, rows):
    def safe(value):  # stop spreadsheet programs from treating text as a formula
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) \
                and not re.fullmatch(r"[+-]?\d+(\.\d+)?", value):  # a plain number is not a formula
            return "'" + value
        return value

    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows([[safe(value) for value in row] for row in rows])

def write_table_xlsx(path, columns, rows):
    """Excel file in which numbers are numbers (a spreadsheet with a decimal comma shows them correctly)
    and text is never read as a formula"""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    number = re.compile(r"[+-]?(0|[1-9]\d*)(\.\d+)?")
    numeric = []
    for index in range(len(columns)):  # a column is numeric when all of its filled cells are numbers
        cells = [row[index] for row in rows if str(row[index]).strip() != ""]
        numeric.append(bool(cells) and all(
            isinstance(c, (int, float)) or number.fullmatch(str(c).strip()) for c in cells))

    book = Workbook()
    sheet = book.active
    sheet.append(list(columns))
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        out = []
        for index, value in enumerate(row):
            if value is None or str(value).strip() == "":
                out.append(None)
            elif numeric[index] and isinstance(value, str):
                text = value.strip()
                out.append(float(text) if "." in text else int(text))
            else:
                out.append(value if not isinstance(value, str) else ILLEGAL_CHARACTERS_RE.sub("", value))
        sheet.append(out)
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            if isinstance(cell.value, str):
                cell.data_type = "s"  # never a formula, even when the text starts with "="
    for index, name in enumerate(columns, 1):
        longest = max([len(str(name))] + [len(str(r[index - 1])) for r in rows[:200]])
        sheet.column_dimensions[get_column_letter(index)].width = min(max(longest + 2, 8), 70)
    sheet.freeze_panes = "A2"
    book.save(path)

class ResultPanel(QWidget):
    """A report with 'Export CSV' and 'Save Report' buttons"""

    def __init__(self, placeholder, parent=None):
        super().__init__(parent)
        self.browser = QTextBrowser()
        self.browser.setPlaceholderText(placeholder)
        self.csv_button = QPushButton(tr("Export CSV"))
        self.csv_button.clicked.connect(self.export_csv)
        self.excel_button = QPushButton(tr("Export Excel"))
        self.excel_button.clicked.connect(self.export_excel)
        self.report_button = QPushButton(tr("Save Report"))
        self.report_button.clicked.connect(self.save_report)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.csv_button)
        buttons.addWidget(self.excel_button)
        buttons.addWidget(self.report_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)
        layout.addLayout(buttons)
        self.clear()

    def clear(self):
        self.browser.clear()
        self.html, self.columns, self.rows, self.name = "", [], [], "result"
        self.csv_button.setEnabled(False)
        self.excel_button.setEnabled(False)
        self.report_button.setEnabled(False)

    def show_report(self, html, columns, rows, name):
        self.html, self.columns, self.rows, self.name = html, columns, rows, name
        self.browser.setHtml(getattr(html, "screen", "") or html)
        self.csv_button.setEnabled(bool(rows))
        self.excel_button.setEnabled(bool(rows))
        self.report_button.setEnabled(True)

    def _save(self, title, suffix, file_filter, writer):
        path, _ = QFileDialog.getSaveFileName(self, title, self.name + suffix, file_filter)
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            writer(path)
            QMessageBox.information(self, title, tr("File saved."))
        except (OSError, ImportError) as e:
            QMessageBox.critical(self, title, tr('Failed to save: {0}').format(e))

    def export_csv(self):
        self._save(tr("Export CSV"), ".csv", tr("CSV file (*.csv)"),
                   lambda path: write_table_csv(path, self.columns, self.rows))

    def export_excel(self):
        self._save(tr("Export Excel"), ".xlsx", tr("Excel file (*.xlsx)"),
                   lambda path: write_table_xlsx(path, self.columns, self.rows))

    def save_report(self):
        self._save(tr("Save Report"), ".html", tr("Web page (*.html)"),
                   lambda path: Path(path).write_text(self.html, encoding="utf-8"))


class ReportWindow(QDialog):
    """A report in a window of its own (not modal), with the export buttons of ResultPanel"""

    def __init__(self, title, placeholder, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 680)
        self.panel = ResultPanel(placeholder)
        layout = QVBoxLayout(self)
        layout.addWidget(self.panel)

    def show_report(self, html, columns, rows, name):
        self.panel.show_report(html, columns, rows, name)
        self.show()
        self.raise_()
        self.activateWindow()
