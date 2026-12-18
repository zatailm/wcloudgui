"""Which models are downloaded, and the download status shown in the status bar"""

import os
import tempfile
from PySide6.QtCore import QObject, QTimer
from pathlib import Path
from .sentiment import INDOROBERTA_MODEL, INSET_DIR
from .i18n import tr


# ---------------- Status unduhan model ----------------
DOWNLOADS = {  # key: (name, approximate size in MB, size text)
    "inset": (tr("InSet lexicon"), None, tr("less than 1 MB")),
    "indoroberta": (tr("IndoRoBERTa model"), 500, tr("about 500 MB")),
    "flair": (tr("Flair model"), 253, tr("about 253 MB")),
}

MODE_DOWNLOAD = {
    "Flair": "flair",
    "Flair (Custom Model)": "flair",
    "Indonesia (InSet Lexicon)": "inset",
    "Indonesia (IndoRoBERTa)": "indoroberta",
}

def huggingface_model_dir():
    cache = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface", "hub")
    return Path(cache) / ("models--" + INDOROBERTA_MODEL.replace("/", "--"))

def is_downloaded(key):
    if key == "inset":
        return all((INSET_DIR / f"{name}.tsv").exists() for name in ("positive", "negative"))
    if key == "indoroberta":
        snapshots = huggingface_model_dir() / "snapshots"
        return any(path.exists() for pattern in ("*/model.safetensors", "*/pytorch_model.bin")
                   for path in snapshots.glob(pattern))
    root = Path(os.environ.get("FLAIR_CACHE_ROOT") or Path.home() / ".flair") / "models"
    return any(root.rglob("sentiment-en*.pt"))

def file_size(path):
    try:
        return path.stat().st_size if path.is_file() and not path.is_symlink() else 0
    except OSError:
        return 0  # file moved while we were looking

class DownloadMonitor(QObject):
    """Shows in the status bar how much of a model has arrived."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.key = None
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.update_status)

    @property
    def active(self):
        """True while a file is still being downloaded"""
        return self.key is not None and not is_downloaded(self.key)

    def _temp_files(self):
        return set(Path(tempfile.gettempdir()).glob("tmp*"))

    def start(self, key):
        self.key = key
        # Flair downloads into a new temporary file
        self.old_temp_files = self._temp_files() if key == "flair" else set()
        self.update_status()
        if self.key:
            self.timer.start()

    def update_status(self):
        if not self.key:
            return
        name, total, _ = DOWNLOADS[self.key]
        if is_downloaded(self.key):
            self.window.show_status(tr('Loading {0} into memory...').format(name))
            self.key = None
            self.timer.stop()
            self.window.update_mode_tooltips()
            return
        if total is None:
            self.window.show_status(tr('Downloading {0}...').format(name))
            return
        if self.key == "indoroberta":
            done = sum(file_size(p) for p in (huggingface_model_dir() / "blobs").glob("*"))
        else:
            done = max((file_size(p) for p in self._temp_files() - self.old_temp_files), default=0)
        megabytes = done / (1024 * 1024)
        percent = min(99, int(100 * megabytes / total))
        self.window.show_status(tr('Downloading {0}... {1} of ~{2} MB ({3}%)').format(name, format(megabytes, '.0f'), total, percent))

    def stop(self, message=tr("Ready")):
        self.key = None
        self.timer.stop()
        self.window.show_status(message)
        self.window.update_mode_tooltips()
