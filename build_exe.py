import sys
from pathlib import Path

import PyInstaller.__main__
from PIL import Image, ImageDraw

HERE = Path(__file__).parent
ICON = HERE / "assets" / "app.ico"


def make_icon():
    size = 256
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(tile).rounded_rectangle((0, 0, size - 1, size - 1), radius=56, fill=(12, 23, 51, 255))
    logo = Image.open(HERE / "assets" / "quantro-logo-cream.png").convert("RGBA")
    logo = logo.crop(logo.getbbox())
    logo.thumbnail((200, 200), Image.LANCZOS)
    tile.alpha_composite(logo, ((size - logo.width) // 2, (size - logo.height) // 2))
    tile.save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def build():
    make_icon()
    PyInstaller.__main__.run([str(HERE / "LicensePlateEnhancer.spec"), "--noconfirm",
                              "--distpath", str(HERE / "dist"), "--workpath", str(HERE / "build")])
    exe = HERE / "dist" / ("LicensePlateEnhancer.exe" if sys.platform == "win32" else "LicensePlateEnhancer")
    print(f"Built {exe} ({exe.stat().st_size / 2 ** 20:.0f} MB)")


if __name__ == "__main__":
    build()
