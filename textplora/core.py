"""Logging, exceptions, paths and constants shared by the whole program"""

import os
os.environ["QT_API"] = "pyside6"  # must be set before PySide6 is imported
import matplotlib
matplotlib.use("QtAgg")
import logging
import logging.handlers
import socket
import sys
from pathlib import Path


# Setup logging configuration
def setup_logging():
    """Setup application logging"""
    log_dir = Path.home() / ".textplora" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / "textplora.log"
    
    # Configure logging format
    fmt = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=1024*1024, backupCount=5
    )
    file_handler.setFormatter(fmt)
    
    # Console handler (a windowed build has no console: sys.stderr is None)
    console_handler = logging.StreamHandler() if sys.stderr is not None else None
    if console_handler:
        console_handler.setFormatter(fmt)
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    if console_handler:
        root_logger.addHandler(console_handler)
    
    return root_logger

logger = setup_logging()

# Custom exceptions
class TextploraError(Exception):
    """Base exception for Textplora application"""
    pass

class FileLoadError(TextploraError):
    """Error when loading files"""
    pass 

def setup_dll_path():
    if getattr(sys, 'frozen', False):
        application_path = os.path.dirname(sys.executable)
        dll_path = os.path.join(application_path, 'lib')
        if dll_path not in os.environ['PATH']:
            os.environ['PATH'] = dll_path + os.pathsep + os.environ['PATH']

setup_dll_path()

if getattr(sys, 'frozen', False):
    # PyInstaller: the data files are in sys._MEIPASS (the "_internal" folder, or Contents/Resources on macOS)
    APP_DIR = Path(getattr(sys, '_MEIPASS', Path(sys.executable).parent))
else:
    APP_DIR = Path(__file__).resolve().parent.parent

ICON_PATH = APP_DIR / "icon.ico"

logo_path = APP_DIR / "logo.png"

# Kelas untuk menyimpan konstanta aplikasi
class AppConstants:
    """Class to store application constants and configuration values"""
    
    # Konstanta aplikasi
    
    
    # Mapping untuk tipe skor berdasarkan mode analisis sentimen
    SCORE_TYPES = {
        "TextBlob": "Polarity Score", 
        "TextBlob (Custom Lexicon)": "Polarity Score",
        "VADER": "Compound Score",
        "VADER (Custom Lexicon)": "Compound Score",        
        "Flair": "Confidence Score",
        "Flair (Custom Model)": "Confidence Score",
        "Indonesia (InSet Lexicon)": "Mean Sentence Score",
        "Indonesia (IndoRoBERTa)": "Mean Sentence Score"
    }
    
    # Daftar mode analisis sentimen yang didukung
    SENTIMENT_MODES = list(SCORE_TYPES.keys())
    
    # Timeout untuk manajemen thread
    THREAD_TIMEOUT = {
        "SOFT": 1000,
        "FORCE": 500,
        "TERMINATION": 2000
    }

def is_connected():
    """Check if there is internet connection"""
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=3)
        return True
    except OSError:
        return False

# ---------------- Laporan hasil analisis ----------------
APP_VERSION = "1.22"
