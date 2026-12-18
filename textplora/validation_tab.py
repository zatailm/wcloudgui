"""The Validation tab: compare exported labels with manual coding"""

from datetime import datetime
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QGridLayout, QLabel, QMessageBox, QPushButton, QWidget
from .core import APP_VERSION, logger
from .dialogs import DialogFactory
from .reports import ResultPanel
from .validation import load_coded_file, paired_report, single_report
from .i18n import tr

FILE_FILTER = tr("Sentence table (*.csv *.xlsx *.xls)")

INTRO = (tr("<p><b>Check how well Textplora's labels match your own manual coding.</b></p>"
         "<ol>"
         "<li>Export the sentence table (Sentiment tab, Export CSV).</li>"
         "<li>In a spreadsheet, fill the <i>label_manual</i> column with POSITIVE, NEUTRAL or NEGATIVE, then save.</li>"
         "<li>Load the file here as File A and press Validate.</li>"
         "</ol>")
         + tr("<p>Automatic labels need checking. Compare them with your manual coding on a sample that is large "
              "enough and covers every class. The confidence interval shows how stable the figures are: the "
              "wider it is, the less certain they are.</p>"))

MORE_HTML = (tr("<h3>Comparing two modes or settings</h3>"
             "<p>Export both from the same text, copy the same manual labels into both files, and load them "
             "as File A and File B. The report then shows the accuracy of each and an exact McNemar test.</p>"
             "<h3>Which columns are used</h3>"
             "<p>Only <i>sentence</i>, <i>label_app</i> and <i>label_manual</i>. A spreadsheet program may "
             "alter the score column when saving, which does not matter here.</p>"
             "<h3>Which labels count</h3>"
             "<p>POSITIVE, NEUTRAL and NEGATIVE. Rows without a manual label, or with a label that is not "
             "recognised, are left out and counted in the report.</p>"))


class ValidationTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.files = {"A": None, "B": None}
        intro = QLabel(INTRO)
        intro.setTextFormat(Qt.RichText)
        intro.setWordWrap(True)
        self.labels = {"A": QLabel(tr("No file loaded")), "B": QLabel(tr("No file loaded (optional)"))}
        self.load_a = QPushButton(tr("Load File A..."))
        self.load_b = QPushButton(tr("Load File B (optional)..."))
        self.clear_b = QPushButton(tr("Remove File B"))
        self.more_button = QPushButton(tr("More info"))
        self.more_button.clicked.connect(self.show_more)
        self.run_button = QPushButton(tr("Validate"))
        self.run_button.setEnabled(False)
        self.clear_b.setEnabled(False)
        self.load_a.clicked.connect(lambda: self.load("A"))
        self.load_b.clicked.connect(lambda: self.load("B"))
        self.clear_b.clicked.connect(self.remove_b)
        self.run_button.clicked.connect(self.validate)
        self.results = ResultPanel(tr("The validation report appears here"))

        grid = QGridLayout(self)
        grid.addWidget(intro, 0, 0, 1, 2)
        grid.addWidget(self.more_button, 0, 2)
        grid.addWidget(self.load_a, 1, 0)
        grid.addWidget(self.labels["A"], 1, 1, 1, 2)
        grid.addWidget(self.load_b, 2, 0)
        grid.addWidget(self.labels["B"], 2, 1)
        grid.addWidget(self.clear_b, 2, 2)
        grid.addWidget(self.run_button, 3, 0, 1, 3)
        grid.addWidget(self.results, 4, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(4, 1)

    def show_more(self):
        dialog = DialogFactory.create_info_dialog(self, tr("Validation"), MORE_HTML, modal=False, min_size=(520, 360))
        dialog.show()

    def load(self, slot):
        path, _ = QFileDialog.getOpenFileName(self, tr('Load File {0}').format(slot), "", FILE_FILTER)
        if not path:
            return
        try:
            coded = load_coded_file(path)
        except Exception as e:
            logger.error(f"Validation file error: {e}", exc_info=True)
            QMessageBox.critical(self, tr("Validation"), tr('The file could not be read:\n{0}').format(e))
            return
        if not coded["units"]:
            QMessageBox.warning(
                self, "Validation",
                f"No unit with a recognised 'label_manual' was found "
                f"({coded['empty']} rows have it empty). Fill in the column first.")
            return
        self.files[slot] = coded
        text = tr('{0}: {1} units with a manual label').format(coded['name'], len(coded['units']))
        if coded["empty"] or coded["invalid"]:
            text += tr(' ({0} without a manual label, {1} not recognised)').format(coded['empty'], len(coded['invalid']))
        self.labels[slot].setText(text)
        self.update_buttons()

    def remove_b(self):
        self.files["B"] = None
        self.labels["B"].setText(tr("No file loaded (optional)"))
        self.update_buttons()

    def update_buttons(self):
        self.run_button.setEnabled(self.files["A"] is not None)
        self.clear_b.setEnabled(self.files["B"] is not None)

    def validate(self):
        info = {tr("Date"): datetime.now().strftime("%Y-%m-%d %H:%M"), tr("Software"): f"Textplora {APP_VERSION}"}
        try:
            if self.files["B"] is None:
                html, columns, rows = single_report(self.files["A"], info)
                name = "validation"
            else:
                html, columns, rows = paired_report(self.files["A"], self.files["B"], info)
                name = "validation_comparison"
        except Exception as e:
            logger.error(f"Validation error: {e}", exc_info=True)
            QMessageBox.critical(self, tr("Validation"), str(e))
            return
        self.results.show_report(html, columns, rows, name)
