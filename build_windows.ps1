# Build on your own Windows computer (Python 3.12, from the program folder):
#   .\build_windows.ps1
python -m pip install -r requirements.txt -r requirements-build.txt
python packaging\make_icons.py
pyinstaller packaging\textplora.spec --noconfirm
dist\Textplora\Textplora.exe --selftest
Write-Host "Self-test result:"; Get-Content "$HOME\.textplora\selftest.txt"
# The installer needs Inno Setup 6 (https://jrsoftware.org/isinfo.php):
#   & "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" /DMyAppVersion=1.21 packaging\installer.iss
