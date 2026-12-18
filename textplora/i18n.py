"""Interface language. English is the default; Indonesian is chosen in the bottom bar.
The language is read once at start-up (a change takes effect after a restart), so every text can be
chosen when the program builds its windows."""

import os

LANGUAGES = {"en": "English", "id": "Bahasa Indonesia"}
LANG = "en"
_TABLE = {}


def _system_default():
    try:
        from PySide6.QtCore import QLocale
        return "id" if QLocale.system().name().lower().startswith(("id", "in")) else "en"
    except Exception:
        return "en"


def stored_language():
    """The language saved by the user, or the language of the system the first time"""
    try:
        from PySide6.QtCore import QSettings
        value = QSettings("Textplora", "Textplora").value("ui/language")
        if isinstance(value, str) and value in LANGUAGES:
            return value
    except Exception:
        pass
    return _system_default()


def save_language(code):
    from PySide6.QtCore import QSettings
    if code in LANGUAGES:
        QSettings("Textplora", "Textplora").setValue("ui/language", code)


def set_language(code):
    global LANG, _TABLE
    LANG = code if code in LANGUAGES else "en"
    _TABLE = {}
    if LANG == "id":
        from .i18n_id import TEXTS
        _TABLE = TEXTS


def tr(text):
    """The text in the chosen language; text without a translation is shown as it is"""
    return _TABLE.get(text, text) if _TABLE else text


set_language(os.environ.get("TEXTPLORA_LANG") or stored_language())
