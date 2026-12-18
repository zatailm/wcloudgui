"""Program entry point"""

import asyncio
import multiprocessing
import os
import sys
from PySide6.QtWidgets import QApplication
from qasync import QEventLoop
from .main_window import MainClass
from .services import LazyLoader
from .text import CACHED_FUNCTIONS


def main():
    """Start Textplora"""
    multiprocessing.freeze_support()  # needed by a packaged Windows build when a library starts a process
    if sys.platform == "win32":
        try:  # own taskbar identity and icon instead of the Python one
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Textplora.Textplora")
        except Exception:
            pass
    selftest = "--selftest" in sys.argv
    if selftest:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no screen is needed to test a build
    app = QApplication(sys.argv)
    app.setApplicationName("Textplora")
    app.setOrganizationName("Textplora")
    if selftest:
        from .selftest import run
        code = run()
        if sys.stdout is not None:
            sys.stdout.flush()
        os._exit(code)  # leave at once: background threads must not keep the test waiting
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    ex = MainClass()
    ex.show()

    def cleanup():
        """Enhanced cleanup"""
        try:
            ex.cleanup()
            loop.stop()
        finally:
            LazyLoader._cache.clear()
            for func in CACHED_FUNCTIONS:
                func.cache_clear()

    app.aboutToQuit.connect(cleanup)

    with loop:
        sys.exit(loop.run_forever())
