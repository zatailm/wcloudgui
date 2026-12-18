#!/bin/bash
# Build on your own Mac (Python 3.12, from the program folder):  bash build_macos.sh
# The result runs on the kind of Mac it was built on (Intel or Apple Silicon).
set -e
python -m pip install -r requirements.txt -r requirements-build.txt
python packaging/make_icons.py || true
pyinstaller packaging/textplora.spec --noconfirm
dist/Textplora.app/Contents/MacOS/Textplora --selftest
version=$(python -c "from textplora.core import APP_VERSION; print(APP_VERSION)")
arch=$(uname -m)
mkdir -p installer
hdiutil create -volname "Textplora" -srcfolder dist/Textplora.app -ov -format UDZO "installer/Textplora-${version}-macOS-${arch}.dmg"
echo "Disk image: installer/Textplora-${version}-macOS-${arch}.dmg"
