# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for Textplora (one folder, no console).
#   pyinstaller packaging/textplora.spec --noconfirm
# Result: dist/Textplora/ (Windows, Linux) and dist/Textplora.app (macOS).
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(ROOT))
from textplora.core import APP_VERSION  # noqa: E402

datas, binaries, hiddenimports = [], [], [
    "vaderSentiment.vaderSentiment",   # loaded by name (LazyLoader), so PyInstaller cannot see it
    "matplotlib.backends.backend_qtagg",
    "qasync",
]

# Packages that carry data files (fonts, lexicons, language profiles, stopword lists) or load their parts
# lazily. A package that is not installed is skipped here and reported by "Textplora --selftest".
for package in ("wordcloud", "textblob", "vaderSentiment", "yake", "langdetect", "sumy", "docx",
                "rake_nltk", "nltk", "flair", "transformers", "sentencepiece", "Sastrawi"):
    try:
        d, b, h = collect_all(package)
        datas += d; binaries += b; hiddenimports += h
    except Exception as error:
        print(f"[spec] {package}: not collected ({error})")
# Flair and transformers ask importlib.metadata which versions of their helper libraries are installed
# (for example gdown), so the *.dist-info folders of these packages and of everything they need are copied too.
for package in ("flair", "transformers", "gdown", "huggingface_hub", "tokenizers", "safetensors", "tqdm",
                "regex", "requests", "packaging", "filelock", "numpy", "pyyaml", "torch", "PySastrawi"):
    try:
        datas += copy_metadata(package, recursive=True)
    except Exception as error:
        print(f"[spec] {package}: metadata not copied ({error})")
for package in ("sklearn", "pandas", "openpyxl", "xlrd", "pypdf"):
    try:
        hiddenimports += collect_submodules(package)
    except Exception as error:
        print(f"[spec] {package}: submodules not collected ({error})")

for name in ("icon.ico", "logo.png", "LICENSE", "LISENSI_DAN_KUTIPAN.txt", "PRIVASI.txt"):  # icon, About logo, licence and notices (read from the program folder)
    if (ROOT / name).exists():
        datas.append((str(ROOT / name), "."))

excludes = ["tkinter", "pytest", "IPython", "jupyter", "notebook", "matplotlib.tests", "numpy.tests"]

a = Analysis([str(ROOT / "run_textplora.py")], pathex=[str(ROOT)], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)

icon_file = None
if sys.platform == "win32" and (ROOT / "icon.ico").exists():
    icon_file = str(ROOT / "icon.ico")
elif sys.platform == "darwin" and (ROOT / "icon.icns").exists():
    icon_file = str(ROOT / "icon.icns")

exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Textplora", console=False, icon=icon_file)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Textplora")

if sys.platform == "darwin":
    app = BUNDLE(coll, name="Textplora.app", icon=icon_file, bundle_identifier="com.textplora.app",
                 info_plist={"CFBundleName": "Textplora", "CFBundleDisplayName": "Textplora",
                             "CFBundleShortVersionString": APP_VERSION, "CFBundleVersion": APP_VERSION,
                             "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "11.0"})
