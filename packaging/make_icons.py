"""Make icon.ico (Windows) and icon.icns (macOS) from logo.png.
   python packaging/make_icons.py          (run from the program folder; logo.png should be square, 1024 px or more)"""
import sys
from pathlib import Path
from PIL import Image

root = Path(__file__).resolve().parent.parent
logo = root / "logo.png"
if not logo.exists():
    sys.exit("logo.png not found next to run_textplora.py: no icons made (the build still works without them)")
image = Image.open(logo).convert("RGBA")
side = max(image.size)
square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
square.save(root / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
square.resize((1024, 1024), Image.LANCZOS).save(root / "icon.icns")
print("icon.ico and icon.icns written to", root)
