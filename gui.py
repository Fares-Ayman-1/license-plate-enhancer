# License Plate Enhancer - GUI in the Quantro AI style (navy / cream / gold), dark and light themes.
# Run:  python gui.py                  (opens the first plate of data/LPBlur/blur)
#       python gui.py path/to/plate.jpg (opens that plate)
#       python gui.py --light           (start in the light theme)
# Uses tkinter (and Pillow, already installed with matplotlib, for the theme animation).
# Brand fonts (Sora, Hanken Grotesk, JetBrains Mono): put their .ttf files in fonts/ and they are
# used automatically (without installing them); otherwise Segoe UI and Consolas are used.
#
# Shortcuts:  Ctrl+O open   Left/Right previous/next image in the folder
#             Up/Down change technique   Ctrl+K compare all   Ctrl+S save result   Ctrl+T theme
import base64
import csv
import sys
import time
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

import methods as m
from main import LOW_LIGHT, evaluate, read_gray

HERE = Path(__file__).parent
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
START_FOLDER = HERE / "data" / "LPBlur" / "blur"
LOGO = HERE / "assets" / "quantro-logo-cream.png"
FONT_DIR = HERE / "fonts"


# ---------------- Quantro AI colors ----------------
def mix(fg, bg, alpha):
    # color of fg drawn with this opacity on bg (tkinter has no transparency)
    f = [int(fg[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(bg[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(alpha * x + (1 - alpha) * y):02X}" for x, y in zip(f, b))


NAVY, CREAM, WHITE = "#0C1733", "#F5F1EA", "#FFFFFF"
GOLD, GOLD_BRIGHT, GOLD_DEEP = "#D3AE6C", "#E3C58A", "#B8914F"
GOOD, BAD = "#62D6A2", "#FFB4A8"            # brand success / error

# Dark: navy grounds, cream text, gold text allowed (gold on navy 8.5:1).
DARK = {
    "bg": "#091631", "panel": NAVY, "card": "#16275A", "hover": "#112251", "selected": "#16275A",
    "border": "#3C507E", "well": "#060D1E",
    "text": CREAM, "soft": mix(CREAM, NAVY, 0.66), "hint": mix(CREAM, NAVY, 0.52),
    "accent_text": GOLD, "eyebrow_line": mix(GOLD, NAVY, 0.45),
    "badge_bg": mix(GOLD, NAVY, 0.16), "badge_fg": GOLD_BRIGHT, "thumb": CREAM,
    "hist_blur": mix(CREAM, NAVY, 0.66), "hist_result": GOLD, "hist_sharp": CREAM,
    "hist_fill": mix(GOLD, "#060D1E", 0.18), "grid": mix("#3C507E", "#060D1E", 0.35),
    "good_fg": GOOD, "good_bg": mix(GOOD, "#16275A", 0.16), "bad_fg": BAD, "bad_bg": mix(BAD, "#16275A", 0.16),
    "same_bg": "#112251", "value_good": GOOD, "value_bad": BAD,
    "table_head_bg": "#112251", "table_head_fg": GOLD,
}
# Light: cream page, white cards, navy text. Gold is only a fill here (gold text on cream is 1.9:1).
LIGHT = {
    "bg": CREAM, "panel": WHITE, "card": WHITE, "hover": "#FBF8F2", "selected": mix(GOLD, WHITE, 0.18),
    "border": "#E5DFD0", "well": CREAM,
    "text": NAVY, "soft": mix(NAVY, WHITE, 0.70), "hint": mix(NAVY, WHITE, 0.62),
    "accent_text": NAVY, "eyebrow_line": mix(GOLD, WHITE, 0.60),
    "badge_bg": mix(GOLD, WHITE, 0.22), "badge_fg": NAVY, "thumb": WHITE,
    "hist_blur": mix(NAVY, CREAM, 0.35), "hist_result": GOLD_DEEP, "hist_sharp": NAVY,
    "hist_fill": mix(GOLD, CREAM, 0.35), "grid": "#E5DFD0",
    "good_fg": NAVY, "good_bg": mix(GOOD, WHITE, 0.45), "bad_fg": NAVY, "bad_bg": mix(BAD, WHITE, 0.60),
    "same_bg": CREAM, "value_good": NAVY, "value_bad": NAVY,
    "table_head_bg": CREAM, "table_head_fg": NAVY,
}
T = dict(DARK)          # the colors in use now
D = DARK                # the header and the status bar stay navy in both themes (as on quantro--ai.com)
THEME = "dark"
REVEAL_MS = 520         # brand theme switch: a circular reveal from the button
KEY = "#FF00FE"         # see-through color of the animation window

HEAD, BODY, MONO = "Segoe UI Semibold", "Segoe UI", "Consolas"   # replaced by brand fonts if found
# the "strong" cut of each font: Sora 600 headings, Hanken 600 buttons, JetBrains Mono 500 labels
STRONG = {"head": ("Segoe UI Semibold", "bold"), "body": ("Segoe UI", "bold"), "mono": ("Consolas", "bold")}

# name: (function, description, [(parameter, from, to, step, default), ...])
TECHNIQUES = {
    "Hist. Equalization": (m.hist_equalization,
                           "Spreads the gray levels over 0-255 to raise the global contrast. "
                           "Strong, but amplifies noise.", []),
    "CLAHE": (m.clahe, "Equalizes small tiles with a clip limit, so local contrast rises "
                       "while noise grows less.",
              [("clip", 1, 8, 0.5, 2), ("grid", 2, 16, 1, 8)]),
    "Gamma": (m.gamma_correction, "Power law s = r^gamma. Below 1 brightens dark plates, "
                                  "above 1 darkens.",
              [("gamma", 0.3, 2.5, 0.1, 0.8)]),
    "Retinex": (m.retinex, "log(image) - log(illumination). Removes uneven and low lighting.",
                [("sigma", 5, 100, 5, 30)]),
    "Gaussian": (m.gaussian_filter, "Weighted average of the neighbors. Removes noise but blurs.",
                 [("size", 3, 15, 2, 3)]),
    "Median": (m.median_filter, "Middle value of the neighbors. Keeps edges and removes "
                                "salt-and-pepper noise.",
               [("size", 3, 15, 2, 3)]),
    "Unsharp": (m.unsharp_masking, "Adds the image minus its blurred copy, so the character "
                                   "edges get stronger.",
                [("amount", 0, 3, 0.1, 1.0), ("sigma", 0.5, 5, 0.5, 1.0)]),
    "Wiener": (m.wiener_filter, "Undoes motion blur in the frequency domain with a PSF "
                                "(length, angle); K controls the noise.",
               [("length", 3, 25, 2, 9), ("angle", 0, 180, 5, 0), ("k", 0.005, 0.2, 0.005, 0.02)]),
}
GROUPS = [("CONTRAST & LIGHT", ["Hist. Equalization", "CLAHE", "Gamma", "Retinex"]),
          ("NOISE FILTERS", ["Gaussian", "Median"]),
          ("DEBLURRING", ["Unsharp", "Wiener"])]
INTEGER = {"size", "grid", "length", "angle"}
# name, number format, higher is better, unit
METRICS = [("MSE", "{:.1f}", False, ""), ("MAE", "{:.2f}", False, ""),
           ("PSNR", "{:.2f}", True, " dB"), ("SSIM", "{:.4f}", True, ""), ("Edge", "{:.4f}", True, "")]
TUNED = False      # True when the slider defaults come from results/parameters.csv
SC = 1.0           # screen scale (1.0 at 96 dpi), set when the window opens


def px(n):
    return int(round(n * SC))


def set_theme(name):
    global THEME
    THEME = name
    T.clear()
    T.update(LIGHT if name == "light" else DARK)


# ---------------- helpers without any window ----------------
def load_tuned_defaults(path=HERE / "results" / "parameters.csv"):
    # use the parameters chosen by main.py (on training images) as slider defaults
    global TUNED
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["method"] not in TECHNIQUES or row["parameters"] == "none":
                continue
            tuned = dict(part.split("=") for part in row["parameters"].split(", "))
            func, text, params = TECHNIQUES[row["method"]]
            params = [(n, lo, hi, st, snap(tuned.get(n, d), lo, hi, st)) for n, lo, hi, st, d in params]
            TECHNIQUES[row["method"]] = (func, text, params)
    TUNED = True


def load_font_files():
    # Windows: make the .ttf/.otf files in fonts/ usable by this program only (nothing is installed)
    if sys.platform == "win32" and FONT_DIR.is_dir():
        import ctypes
        for path in list(FONT_DIR.glob("*.ttf")) + list(FONT_DIR.glob("*.otf")):
            ctypes.windll.gdi32.AddFontResourceExW(str(path), 0x10, 0)   # 0x10 = FR_PRIVATE


def choose_fonts(root):
    global HEAD, BODY, MONO
    have = set(tkfont.families(root))
    HEAD = "Sora" if "Sora" in have else HEAD
    BODY = "Hanken Grotesk" if "Hanken Grotesk" in have else BODY
    MONO = "JetBrains Mono" if "JetBrains Mono" in have else MONO
    for kind, family in (("head", "Sora SemiBold"), ("body", "Hanken Grotesk SemiBold"),
                         ("mono", "JetBrains Mono Medium")):
        if family in have:
            STRONG[kind] = (family, "normal")


def strong(kind, size):
    family, weight = STRONG[kind]
    return (family, size, weight)


def ease(t, x1=0.16, y1=1.0, x2=0.3, y2=1.0):
    # cubic-bezier(.16, 1, .3, 1): the brand's smooth ease-out (fast start, long soft landing)
    def bezier(s, a, b):
        return 3 * (1 - s) ** 2 * s * a + 3 * (1 - s) * s * s * b + s ** 3
    low, high = 0.0, 1.0
    for _ in range(30):                 # find s with x(s) = t
        s = (low + high) / 2
        if bezier(s, x1, x2) < t:
            low = s
        else:
            high = s
    return bezier((low + high) / 2, y1, y2)


def run_method(name, img, values):
    params = {k: (int(v) if k in INTEGER else float(v)) for k, v in values.items()}
    return TECHNIQUES[name][0](img, **params)


def snap(value, low, high, step):
    value = low + round((float(value) - low) / step) * step
    return round(min(max(value, low), high), 6)


def show_value(value, step):
    decimals = 0 if step >= 1 else len(f"{step:g}".split(".")[1])
    return f"{value:.{decimals}f}"


def start_image(argv):
    # the plate to show when the window opens: the one given on the command line,
    # otherwise the first plate of the dataset (None if neither exists)
    files = [a for a in argv[1:] if not a.startswith("--")]
    if files and Path(files[0]).is_file():
        return Path(files[0])
    if START_FOLDER.is_dir():
        return next((p for p in sorted(START_FOLDER.iterdir()) if p.suffix.lower() in IMAGE_TYPES), None)
    return None


def find_sharp(blur_path):
    # .../blur/name.png  ->  .../sharp/name.png
    path = Path(blur_path)
    if path.parent.name.lower() == "blur":
        candidate = path.parent.parent / "sharp" / path.name
        if candidate.exists():
            return str(candidate)
    return None


def histogram(img):
    hist = np.bincount(img.ravel(), minlength=256).astype(float)
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")     # light smoothing for drawing
    return hist / hist.sum()


def png_photo(img):
    return tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", img)[1].tobytes()))


def to_photo(img, max_w, max_h):
    scale = min(max_w / img.shape[1], max_h / img.shape[0])
    w, h = max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))
    inter = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return png_photo(cv2.resize(img, (w, h), interpolation=inter))


def logo_photo(height):
    # the official QAi monogram (cream version for navy grounds), never recolored or stretched
    if not LOGO.exists():
        return None
    img = cv2.imdecode(np.fromfile(str(LOGO), np.uint8), cv2.IMREAD_UNCHANGED)
    scale = height / img.shape[0]
    return png_photo(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))


# ---------------- drawing helpers ----------------
def pill(canvas, x0, y0, x1, y1, fill="", outline="", width=1, tags=()):
    r = (y1 - y0) / 2
    if fill:
        canvas.create_oval(x0, y0, x0 + 2 * r, y1, fill=fill, outline=fill, tags=tags)
        canvas.create_oval(x1 - 2 * r, y0, x1, y1, fill=fill, outline=fill, tags=tags)
        canvas.create_rectangle(x0 + r, y0, x1 - r, y1, fill=fill, outline=fill, tags=tags)
    if outline:
        canvas.create_arc(x0, y0, x0 + 2 * r, y1, start=90, extent=180, style="arc",
                          outline=outline, width=width, tags=tags)
        canvas.create_arc(x1 - 2 * r, y0, x1, y1, start=-90, extent=180, style="arc",
                          outline=outline, width=width, tags=tags)
        canvas.create_line(x0 + r, y0, x1 - r, y0, fill=outline, width=width, tags=tags)
        canvas.create_line(x0 + r, y1, x1 - r, y1, fill=outline, width=width, tags=tags)


def spark(canvas, cx, cy, r, color=GOLD, tags=()):
    # the Quantro 4-point gold spark
    k = r * 0.22
    canvas.create_polygon(cx, cy - r, cx + k, cy - k, cx + r, cy, cx + k, cy + k,
                          cx, cy + r, cx - k, cy + k, cx - r, cy, cx - k, cy - k,
                          fill=color, outline="", tags=tags)


def canvas_chip(canvas, x, y, text, fg, bg, anchor="nw", tags=()):
    # small pill label drawn on a canvas
    font = tkfont.Font(font=strong("mono", 8))
    w, h = font.measure(text) + px(20), px(22)
    x0 = x if anchor == "nw" else x - w
    pill(canvas, x0, y, x0 + w, y + h, fill=bg, tags=tags)
    canvas.create_text(x0 + w / 2, y + h / 2, text=text, fill=fg, font=font, tags=tags)


def eyebrow(parent, text, bg):
    # mono uppercase label in a gold-hairline pill with a gold dot
    font = tkfont.Font(font=strong("mono", 8))
    w, h = font.measure(text) + px(36), px(24)
    canvas = tk.Canvas(parent, width=w, height=h, bg=bg, highlightthickness=0)
    pill(canvas, 1, 1, w - 2, h - 2, outline=T["eyebrow_line"])
    r = px(3.5)
    canvas.create_oval(px(12) - r, h / 2 - r, px(12) + r, h / 2 + r, fill=GOLD, outline="")
    canvas.create_text(px(22), h / 2, text=text, anchor="w", fill=T["accent_text"], font=font)
    return canvas


class PillButton(tk.Canvas):
    # header button (the header is navy in both themes):
    # gold with a navy label for the main action, otherwise a navy pill with a hairline border
    def __init__(self, parent, text, command, primary=False):
        self.font = tkfont.Font(font=strong("body", 10))
        h = px(38)
        w = h if len(text) <= 1 else self.font.measure(text) + px(44)
        super().__init__(parent, width=w, height=h, bg=D["panel"], highlightthickness=0, cursor="hand2")
        self.text, self.primary, self.command = text, primary, command
        self.bind("<Enter>", lambda e: self.draw(True))
        self.bind("<Leave>", lambda e: self.draw(False))
        self.bind("<ButtonRelease-1>", lambda e: command())
        self.draw(False)

    def draw(self, hover):
        self.delete("all")
        w, h = int(self["width"]), int(self["height"])
        if self.primary:
            pill(self, 1, 1, w - 2, h - 2, fill=GOLD_BRIGHT if hover else GOLD)
        else:
            pill(self, 1, 1, w - 2, h - 2, fill=D["hover"] if hover else D["panel"],
                 outline=GOLD if hover else D["border"])
        self.icon(w / 2, h / 2, hover)

    def icon(self, cx, cy, hover):
        self.create_text(cx, cy, text=self.text, fill=NAVY if self.primary else CREAM, font=self.font)


class ThemeButton(PillButton):
    # round button with a sun (go to light) or a moon (go to dark)
    def __init__(self, parent, command):
        super().__init__(parent, "", command)

    def icon(self, cx, cy, hover):
        color = GOLD_BRIGHT if hover else CREAM
        if THEME == "dark":                               # sun
            r = px(4.5)
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")
            for i in range(8):
                a = i * np.pi / 4
                self.create_line(cx + np.cos(a) * px(7.5), cy + np.sin(a) * px(7.5),
                                 cx + np.cos(a) * px(10), cy + np.sin(a) * px(10),
                                 fill=color, width=px(1.8), capstyle="round")
        else:                                             # crescent moon
            r = px(8)
            self.create_oval(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")
            back = D["hover"] if hover else D["panel"]
            self.create_oval(cx - r + px(5), cy - r - px(3), cx + r + px(5), cy + r - px(3),
                             fill=back, outline="")


class Slider(tk.Canvas):
    # flat slider: drag, click or use the mouse wheel
    def __init__(self, parent, low, high, step, value, command):
        super().__init__(parent, height=px(22), bg=T["panel"], highlightthickness=0, cursor="hand2")
        self.low, self.high, self.step, self.command = low, high, step, command
        self.value = snap(value, low, high, step)
        self.bind("<Button-1>", self.drag)
        self.bind("<B1-Motion>", self.drag)
        self.bind("<MouseWheel>", lambda e: self.set(self.value + (step if e.delta > 0 else -step)))
        self.bind("<Configure>", lambda e: self.redraw())

    def x_of(self, value):
        pad = px(9)
        return pad + (value - self.low) / (self.high - self.low) * max(self.winfo_width() - 2 * pad, 1)

    def drag(self, event):
        pad = px(9)
        width = max(self.winfo_width() - 2 * pad, 1)
        self.set(self.low + (event.x - pad) / width * (self.high - self.low))

    def set(self, value):
        value = snap(value, self.low, self.high, self.step)
        if value != self.value:
            self.value = value
            self.redraw()
            self.command(value)

    def get(self):
        return self.value

    def redraw(self):
        self.delete("all")
        y, x, r = self.winfo_height() / 2, self.x_of(self.value), px(7)
        self.create_line(px(9), y, self.winfo_width() - px(9), y, fill=T["border"], width=px(3),
                         capstyle="round")
        self.create_line(px(9), y, x, y, fill=GOLD, width=px(3), capstyle="round")
        self.create_oval(x - r, y - r, x + r, y + r, fill=T["thumb"], outline=GOLD, width=px(2))


# ---------------- the window ----------------
class App:
    def __init__(self, root):
        global SC
        SC = root.winfo_fpixels("1i") / 96
        load_font_files()
        choose_fonts(root)
        self.root = root
        self.blur = self.sharp = self.result = None
        self.blur_path, self.folder, self.index = None, [], -1
        self.sliders, self.photos = {}, {}
        self.job, self.split, self.split_box = None, 0.5, None
        self.method = "CLAHE"
        self.compare_window = None
        self.animating = False

        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        usable_h = screen_h - px(48) - px(40)      # taskbar and title bar
        w, h = min(px(1480), screen_w - px(40)), min(px(860), usable_h)
        root.title("License Plate Enhancer  ·  Quantro AI")
        root.geometry(f"{w}x{h}+{(screen_w - w) // 2}+{max((usable_h - h) // 2, 0)}")
        root.minsize(min(px(1100), w), min(px(680), h))
        icon = logo_photo(64)
        if icon:
            root.iconphoto(True, icon)
            self.icon = icon
        self.bind_keys()
        self.build()

    # ----- layout -----
    def build(self, values=None):
        # (re)creates every widget in the current theme; the loaded plate and settings are kept
        for widget in self.root.winfo_children():
            if not isinstance(widget, tk.Toplevel):
                widget.destroy()
        self.photos = {}
        self.root.configure(bg=T["bg"])
        self.style_table()
        self.build_header()
        self.build_status()
        body = tk.Frame(self.root, bg=T["bg"])
        body.pack(fill="both", expand=True)
        self.build_sidebar(body)
        self.build_main(body)
        if self.blur is not None:
            self.show_file_info()
        self.select(self.method, values)

    def style_table(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Q.Treeview", background=T["card"], fieldbackground=T["card"], foreground=T["text"],
                        rowheight=px(26), borderwidth=0, font=(BODY, 10))
        style.configure("Q.Treeview.Heading", background=T["table_head_bg"], foreground=T["table_head_fg"],
                        relief="flat", font=strong("mono", 9), borderwidth=0)
        style.map("Q.Treeview", background=[("selected", T["hover"])], foreground=[("selected", T["text"])])
        style.map("Q.Treeview.Heading", background=[("active", T["table_head_bg"])])
        style.layout("Q.Treeview", [("Q.Treeview.treearea", {"sticky": "nswe"})])   # no border

    def build_header(self):
        bg = D["panel"]
        header = tk.Frame(self.root, bg=bg)
        header.pack(fill="x")
        tk.Frame(self.root, bg=D["border"], height=1).pack(fill="x")      # hairline under the header
        logo = logo_photo(px(50))
        if logo:
            self.photos["logo"] = logo
            tk.Label(header, image=logo, bg=bg).pack(side="left", padx=(px(20), px(14)), pady=px(10))
        title = tk.Frame(header, bg=bg)
        title.pack(side="left", padx=(0 if logo else px(20), 0))
        tk.Label(title, text="License Plate Enhancer", bg=bg, fg=CREAM,
                 font=strong("head", 16)).pack(anchor="w")
        tk.Label(title, text="Grayscale enhancement and restoration  ·  LPBlur dataset", bg=bg,
                 fg=D["soft"], font=(BODY, 9)).pack(anchor="w")

        buttons = tk.Frame(header, bg=bg)
        buttons.pack(side="right", padx=px(20))
        PillButton(buttons, "Open image", self.open_blur, primary=True).pack(side="left", padx=px(3))
        PillButton(buttons, "◀", lambda: self.browse(-1)).pack(side="left", padx=(px(10), px(3)))
        PillButton(buttons, "▶", lambda: self.browse(1)).pack(side="left", padx=(px(3), px(10)))
        PillButton(buttons, "Open sharp", self.open_sharp).pack(side="left", padx=px(3))
        PillButton(buttons, "Compare all", self.compare_all).pack(side="left", padx=px(3))
        PillButton(buttons, "Save result", self.save).pack(side="left", padx=px(3))
        self.theme_button = ThemeButton(buttons, self.toggle_theme)
        self.theme_button.pack(side="left", padx=(px(10), 0))

        chip = tk.Frame(header, bg=D["card"], highlightthickness=1, highlightbackground=D["border"])
        chip.pack(side="right", padx=px(10))
        self.file_label = tk.Label(chip, text="No image loaded", bg=D["card"], fg=D["soft"],
                                   font=strong("body", 10), padx=px(12), pady=px(7))
        self.file_label.pack(side="left")
        self.light_badge = tk.Label(chip, text="", bg=D["card"], fg=D["soft"], font=strong("mono", 8),
                                    padx=px(8), pady=px(3))
        self.light_badge.pack(side="left", padx=(0, px(8)))

    def build_status(self):
        bg = D["panel"]
        bar = tk.Frame(self.root, bg=bg)
        bar.pack(fill="x", side="bottom")
        self.status = tk.Label(bar, text="Open a blurred plate image to start", bg=bg, fg=D["soft"],
                               anchor="w", padx=px(16), pady=px(6), font=(BODY, 9))
        self.status.pack(side="left", fill="x", expand=True)
        # live-text lock-up: gold spark + "Quantro" + gold "AI"
        lock = tk.Frame(bar, bg=bg)
        lock.pack(side="right", padx=(px(6), px(16)))
        mark = tk.Canvas(lock, width=px(14), height=px(14), bg=bg, highlightthickness=0)
        spark(mark, px(7), px(7), px(6))
        mark.pack(side="left", padx=(0, px(5)))
        tk.Label(lock, text="Quantro", bg=bg, fg=CREAM, font=strong("head", 10)).pack(side="left")
        tk.Label(lock, text="AI", bg=bg, fg=GOLD, font=strong("head", 10)).pack(side="left", padx=(px(3), 0))
        tk.Label(bar, text="Ctrl+O open    ← → browse    ↑ ↓ technique    Ctrl+K compare    "
                           "Ctrl+S save    Ctrl+T theme",
                 bg=bg, fg=D["hint"], padx=px(16), font=(BODY, 9)).pack(side="right")

    def build_sidebar(self, body):
        bg = T["panel"]
        side = tk.Frame(body, bg=bg, width=px(290), highlightthickness=1, highlightbackground=T["border"])
        side.pack(side="left", fill="y", padx=(px(14), 0), pady=px(14))
        side.pack_propagate(False)
        eyebrow(side, "TECHNIQUE", bg).pack(anchor="w", padx=px(16), pady=(px(16), px(6)))
        self.items = {}
        for group, names in GROUPS:
            tk.Label(side, text=group, bg=bg, fg=T["hint"], font=strong("mono", 8)).pack(
                anchor="w", padx=px(22), pady=(px(8), px(2)))
            for name in names:
                row = tk.Frame(side, bg=bg, cursor="hand2")
                row.pack(fill="x")
                bar = tk.Frame(row, bg=bg, width=px(3))
                bar.pack(side="left", fill="y")
                label = tk.Label(row, text=name, bg=bg, fg=T["soft"], anchor="w", padx=px(28),
                                 pady=px(5), font=(BODY, 10), cursor="hand2")
                label.pack(side="left", fill="x", expand=True)
                for widget in (row, bar, label):
                    widget.bind("<Button-1>", lambda e, n=name: self.select(n))
                    widget.bind("<Enter>", lambda e, n=name: self.paint_item(n, True))
                    widget.bind("<Leave>", lambda e, n=name: self.paint_item(n, False))
                self.items[name] = (row, bar, label)

        head = tk.Frame(side, bg=bg)
        head.pack(fill="x", padx=px(16), pady=(px(18), px(8)))
        eyebrow(head, "PARAMETERS", bg).pack(side="left")
        reset = tk.Label(head, text="Reset to tuned" if TUNED else "Reset", bg=bg,
                         fg=T["accent_text"], font=(BODY, 9, "underline"), cursor="hand2")
        reset.pack(side="right")
        reset.bind("<Button-1>", lambda e: self.select(self.method))
        self.slider_box = tk.Frame(side, bg=bg)
        self.slider_box.pack(fill="x", padx=px(20))
        self.tuned_note = tk.Label(side, text="", bg=bg, fg=T["hint"], justify="left", anchor="w",
                                   wraplength=px(250), font=(BODY, 8))
        self.tuned_note.pack(fill="x", padx=px(20), pady=(px(2), 0))

    def card(self, parent, title):
        frame = tk.Frame(parent, bg=T["card"], highlightthickness=1, highlightbackground=T["border"])
        head = tk.Frame(frame, bg=T["card"])
        head.pack(fill="x", padx=px(14), pady=(px(10), px(6)))
        tk.Label(head, text=title, bg=T["card"], fg=T["text"], font=strong("head", 11)).pack(side="left")
        return frame, head

    def build_main(self, body):
        card_bg = T["card"]
        main = tk.Frame(body, bg=T["bg"])
        main.pack(side="left", fill="both", expand=True, padx=px(14), pady=px(14))
        main.columnconfigure(0, weight=3, uniform="col")
        main.columnconfigure(1, weight=2, uniform="col")
        main.rowconfigure(0, weight=1)

        # before / after split view
        split, head = self.card(main, "Before  /  After")
        split.grid(row=0, column=0, sticky="nsew", padx=(0, px(12)))
        tk.Label(head, text="drag the divider to compare", bg=card_bg, fg=T["soft"],
                 font=(BODY, 9)).pack(side="right")
        self.description = tk.Label(split, text="", bg=card_bg, fg=T["soft"], anchor="w", justify="left",
                                    font=(BODY, 9))
        self.description.pack(fill="x", padx=px(14), pady=(0, px(8)))
        split.bind("<Configure>", lambda e: self.description.config(wraplength=e.width - px(30)))
        self.split_canvas = tk.Canvas(split, bg=T["well"], highlightthickness=0, cursor="sb_h_double_arrow")
        self.split_canvas.pack(fill="both", expand=True, padx=px(14), pady=(0, px(14)))
        self.split_canvas.bind("<Configure>", lambda e: self.render_split())
        self.split_canvas.bind("<Button-1>", self.move_split)
        self.split_canvas.bind("<B1-Motion>", self.move_split)

        right = tk.Frame(main, bg=T["bg"])
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        sharp, head = self.card(right, "Sharp reference")
        sharp.grid(row=0, column=0, sticky="nsew", pady=(0, px(12)))
        self.sharp_size = tk.Label(head, text="", bg=card_bg, fg=T["soft"], font=(MONO, 8))
        self.sharp_size.pack(side="right")
        self.sharp_canvas = tk.Canvas(sharp, bg=T["well"], highlightthickness=0)
        self.sharp_canvas.pack(fill="both", expand=True, padx=px(14), pady=(0, px(14)))
        self.sharp_canvas.bind("<Configure>", lambda e: self.render_sharp())

        hist, head = self.card(right, "Intensity histogram")
        hist.grid(row=1, column=0, sticky="nsew")
        for text, color in (("Sharp", T["hist_sharp"]), ("Result", T["hist_result"]),
                            ("Blurred", T["hist_blur"])):
            tk.Label(head, text=text, bg=card_bg, fg=T["text"], font=strong("body", 9)).pack(side="right")
            tk.Label(head, text="  ●", bg=card_bg, fg=color, font=(BODY, 10)).pack(side="right")
        self.hist_canvas = tk.Canvas(hist, bg=T["well"], highlightthickness=0)
        self.hist_canvas.pack(fill="both", expand=True, padx=px(14), pady=(0, px(14)))
        self.hist_canvas.bind("<Configure>", lambda e: self.render_histogram())

        label_row = tk.Frame(main, bg=T["bg"])
        label_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(px(14), px(8)))
        eyebrow(label_row, "SCORES", T["bg"]).pack(side="left")
        tk.Label(label_row, text="compared with the sharp reference  ·  change vs the blurred input",
                 bg=T["bg"], fg=T["soft"], font=(BODY, 9)).pack(side="left", padx=px(10))
        row = tk.Frame(main, bg=T["bg"])
        row.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.score = {}
        for i, (name, _, higher, _) in enumerate(METRICS):
            row.columnconfigure(i, weight=1, uniform="score")
            card = tk.Frame(row, bg=card_bg, highlightthickness=1, highlightbackground=T["border"])
            card.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else px(8), 0))
            top = tk.Frame(card, bg=card_bg)
            top.pack(fill="x", padx=px(14), pady=(px(10), 0))
            tk.Label(top, text=name, bg=card_bg, fg=T["accent_text"], font=strong("mono", 9)).pack(side="left")
            tk.Label(top, text="higher is better" if higher else "lower is better", bg=card_bg,
                     fg=T["soft"], font=(BODY, 8)).pack(side="right")
            value = tk.Label(card, text="—", bg=card_bg, fg=T["text"], font=strong("head", 20))
            value.pack(anchor="w", padx=px(14))
            bottom = tk.Frame(card, bg=card_bg)
            bottom.pack(fill="x", padx=px(14), pady=(0, px(12)))
            change = tk.Label(bottom, text="", bg=card_bg, fg=T["soft"], font=strong("mono", 9), padx=px(7))
            change.pack(side="left")
            base = tk.Label(bottom, text="", bg=card_bg, fg=T["soft"], font=(BODY, 9))
            base.pack(side="left", padx=px(6))
            self.score[name] = (value, change, base)

    def bind_keys(self):
        self.root.bind("<Control-o>", lambda e: self.open_blur())
        self.root.bind("<Control-s>", lambda e: self.save())
        self.root.bind("<Control-k>", lambda e: self.compare_all())
        self.root.bind("<Control-t>", lambda e: self.toggle_theme())
        self.root.bind("<Left>", lambda e: self.browse(-1))
        self.root.bind("<Right>", lambda e: self.browse(1))
        order = [n for _, names in GROUPS for n in names]
        self.root.bind("<Up>", lambda e: self.select(order[(order.index(self.method) - 1) % len(order)]))
        self.root.bind("<Down>", lambda e: self.select(order[(order.index(self.method) + 1) % len(order)]))

    # ----- light / dark theme -----
    def toggle_theme(self):
        if not self.animating:
            self.root.after(1, self.switch_theme)   # not inside the button's own click handler

    def switch_theme(self):
        # Circular reveal: a borderless window shows a screenshot of the old theme on top, the
        # window underneath is rebuilt in the new theme, then a growing circle of the see-through
        # color opens from the theme button until the new theme fills the window.
        self.animating = True
        root = self.root
        button = self.theme_button
        cx = button.winfo_rootx() - root.winfo_rootx() + button.winfo_width() / 2
        cy = button.winfo_rooty() - root.winfo_rooty() + button.winfo_height() / 2
        cover = self.cover_with_screenshot()
        values = self.values()
        compare_open = self.compare_window is not None and self.compare_window.winfo_exists()
        set_theme("light" if THEME == "dark" else "dark")
        self.build(values)
        if self.job:                                  # draw the plate now, not 40 ms later
            root.after_cancel(self.job)
        self.update()
        root.update()
        if compare_open:
            self.compare_window.destroy()
            self.compare_all()
            root.lift()
        if cover is None:
            self.animating = False
            return
        window, canvas, hole = cover
        w, h = root.winfo_width(), root.winfo_height()
        radius = max(np.hypot(x - cx, y - cy) for x in (0, w) for y in (0, h)) + 2
        start = time.perf_counter()

        def frame():
            t = min((time.perf_counter() - start) * 1000 / REVEAL_MS, 1)
            r = radius * ease(t)
            canvas.coords(hole, cx - r, cy - r, cx + r, cy + r)
            if t < 1:
                root.after(8, frame)
            else:
                window.destroy()
                self.animating = False
        frame()

    def cover_with_screenshot(self):
        root = self.root
        try:
            from PIL import ImageGrab, ImageTk
            x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
            shot = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
            window = tk.Toplevel(root)
            window.overrideredirect(True)
            window.geometry(f"{w}x{h}+{x}+{y}")
            window.attributes("-topmost", True)
            window.attributes("-transparentcolor", KEY)       # Windows: this color is see-through
            canvas = tk.Canvas(window, width=w, height=h, highlightthickness=0, bd=0)
            canvas.place(x=0, y=0)
            window.photo = ImageTk.PhotoImage(shot)
            canvas.create_image(0, 0, anchor="nw", image=window.photo)
            hole = canvas.create_oval(0, 0, 0, 0, fill=KEY, outline=KEY)
            window.update()
            return window, canvas, hole
        except Exception:          # no Pillow, not Windows, window off screen: switch without animation
            return None

    # ----- technique and parameters -----
    def paint_item(self, name, hover=False):
        row, bar, label = self.items[name]
        chosen = name == self.method
        bg = T["selected"] if chosen else (T["hover"] if hover else T["panel"])
        for widget in (row, label):
            widget.config(bg=bg)
        bar.config(bg=GOLD if chosen else bg)
        label.config(fg=T["text"] if chosen or hover else T["soft"],
                     font=strong("body", 10) if chosen else (BODY, 10))

    def select(self, name, values=None):
        # values: slider positions to keep (after a theme switch); otherwise the tuned defaults
        self.method = name
        for key in self.items:
            self.paint_item(key)
        for widget in self.slider_box.winfo_children():
            widget.destroy()
        self.sliders = {}
        _, text, params = TECHNIQUES[name]
        tuned = ", ".join(f"{p}={show_value(d, s)}" for p, _, _, s, d in params)
        self.description.config(text=f"{name}:  {text}")
        self.tuned_note.config(text=f"Tuned on training images: {tuned}" if TUNED and tuned else "")
        if not params:
            tk.Label(self.slider_box, text="This technique has no parameters", bg=T["panel"],
                     fg=T["hint"], font=(BODY, 9)).pack(anchor="w")
        for pname, low, high, step, default in params:
            self.add_slider(pname, low, high, step, (values or {}).get(pname, default))
        self.schedule()

    def add_slider(self, pname, low, high, step, default):
        bg = T["panel"]
        row = tk.Frame(self.slider_box, bg=bg)
        row.pack(fill="x")
        tk.Label(row, text=pname, bg=bg, fg=T["text"], font=(BODY, 10)).pack(side="left")
        shown = tk.Label(row, text=show_value(default, step), bg=T["badge_bg"], fg=T["badge_fg"],
                         font=strong("mono", 10), padx=px(7))
        shown.pack(side="right")

        def changed(value):
            shown.config(text=show_value(value, step))
            self.schedule()

        slider = Slider(self.slider_box, low, high, step, default, changed)
        slider.pack(fill="x", pady=(px(2), px(10)))
        self.sliders[pname] = slider

    def values(self):
        return {n: s.get() for n, s in self.sliders.items()}

    def schedule(self):
        if self.job:
            self.root.after_cancel(self.job)
        self.job = self.root.after(40, self.update)

    # ----- images -----
    def ask_image(self):
        return filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])

    def read(self, path):
        try:
            return read_gray(path)
        except ValueError as error:
            messagebox.showerror("Error", str(error))

    def load_blur(self, path):
        img = self.read(path)
        if img is None:
            return
        path = Path(path)
        self.blur, self.blur_path = img, path
        self.folder = sorted(p for p in path.parent.iterdir() if p.suffix.lower() in IMAGE_TYPES)
        self.index = self.folder.index(path) if path in self.folder else -1
        auto = find_sharp(path)          # looks for ../sharp/<same name>
        # never keep the sharp image of a previous plate: the scores would be wrong
        self.sharp = self.read(auto) if auto else None
        if self.sharp is not None and self.sharp.shape != self.blur.shape:
            self.sharp = cv2.resize(self.sharp, self.blur.shape[::-1])
        self.show_file_info()
        self.render_sharp()
        self.schedule()

    def show_file_info(self):
        position = f"   {self.index + 1} / {len(self.folder)}" if self.index >= 0 else ""
        self.file_label.config(text=self.blur_path.name + position, fg=CREAM)
        mean = self.blur.mean()
        low = mean < LOW_LIGHT
        self.light_badge.config(text=f"{'LOW LIGHT' if low else 'NORMAL LIGHT'}  ·  mean {mean:.0f}",
                                bg=D["badge_bg"] if low else D["hover"],
                                fg=GOLD_BRIGHT if low else D["soft"])

    def open_blur(self):
        path = self.ask_image()
        if path:
            self.load_blur(path)

    def browse(self, step):
        if not self.folder:
            self.open_blur()
            return
        self.load_blur(self.folder[(self.index + step) % len(self.folder)])

    def open_sharp(self):
        path = self.ask_image()
        if path and self.blur is not None:
            img = self.read(path)
            if img is not None:
                self.sharp = cv2.resize(img, self.blur.shape[::-1]) if img.shape != self.blur.shape else img
                self.render_sharp()
                self.schedule()
        elif path:
            messagebox.showinfo("Open sharp", "Open the blurred image first.")

    def update(self):
        self.job = None
        if self.blur is None:
            self.render_split()
            return
        self.result = run_method(self.method, self.blur, self.values())
        self.render_split()
        self.render_sharp()
        self.render_histogram()
        self.update_scores()
        self.status.config(text=f"{self.blur_path.name}   ·   {self.method}   ·   "
                                f"{self.blur.shape[1]} x {self.blur.shape[0]} px")

    # ----- drawing -----
    def empty(self, canvas, title, hint):
        w, h = canvas.winfo_width(), canvas.winfo_height()
        spark(canvas, w / 2, h / 2 - px(34), px(10))
        canvas.create_text(w / 2, h / 2, text=title, fill=T["text"], font=strong("head", 12))
        canvas.create_text(w / 2, h / 2 + px(24), text=hint, fill=T["soft"], font=(BODY, 9))

    def render_split(self):
        canvas = self.split_canvas
        canvas.delete("all")
        if self.blur is None or self.result is None:
            self.empty(canvas, "Open a blurred license plate image",
                       "Ctrl+O, then ← → to step through the folder")
            return
        pad = px(14)
        w, h = canvas.winfo_width() - 2 * pad, canvas.winfo_height() - 2 * pad
        if w < 10 or h < 10:
            return
        self.photos["before"] = to_photo(self.blur, w, h)
        self.photos["after"] = to_photo(self.result, w, h)
        iw, ih = self.photos["before"].width(), self.photos["before"].height()
        self.split_box = ((canvas.winfo_width() - iw) // 2, (canvas.winfo_height() - ih) // 2, iw, ih)
        self.draw_divider()

    def draw_divider(self):
        canvas = self.split_canvas
        canvas.delete("split")
        x0, y0, iw, ih = self.split_box
        cut = int(iw * self.split)
        canvas.create_image(x0, y0, anchor="nw", image=self.photos["after"], tags="split")
        if cut > 0:
            left = tk.PhotoImage(width=cut, height=ih)
            left.tk.call(left, "copy", self.photos["before"], "-from", 0, 0, cut, ih, "-to", 0, 0)
            self.photos["left"] = left
            canvas.create_image(x0, y0, anchor="nw", image=left, tags="split")
        x, cy, r = x0 + cut, y0 + ih / 2, px(15)
        canvas.create_line(x, y0, x, y0 + ih, fill=CREAM, width=px(2), tags="split")
        canvas.create_oval(x - r, cy - r, x + r, cy + r, fill=GOLD, outline=T["well"], width=px(2), tags="split")
        canvas.create_text(x, cy, text="◀▶", fill=NAVY, font=strong("body", 8), tags="split")
        canvas_chip(canvas, x0 + px(10), y0 + px(10), "BLURRED", CREAM, NAVY, "nw", "split")
        canvas_chip(canvas, x0 + iw - px(10), y0 + px(10), self.method.upper(), NAVY, GOLD, "ne", "split")

    def move_split(self, event):
        if not self.split_box:
            return
        x0, _, iw, _ = self.split_box
        self.split = min(max((event.x - x0) / iw, 0), 1)
        self.draw_divider()

    def render_sharp(self):
        canvas = self.sharp_canvas
        canvas.delete("all")
        if self.sharp is None:
            self.sharp_size.config(text="")
            self.empty(canvas, "No sharp reference", "found automatically in ../sharp, or use Open sharp")
            return
        pad = px(12)
        w, h = canvas.winfo_width() - 2 * pad, canvas.winfo_height() - 2 * pad
        if w < 10 or h < 10:
            return
        self.photos["sharp"] = to_photo(self.sharp, w, h)
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2, image=self.photos["sharp"])
        self.sharp_size.config(text=f"{self.sharp.shape[1]} x {self.sharp.shape[0]}")

    def render_histogram(self):
        canvas = self.hist_canvas
        canvas.delete("all")
        if self.blur is None or self.result is None:
            self.empty(canvas, "No image", "the gray-level distributions appear here")
            return
        w, h = canvas.winfo_width(), canvas.winfo_height()
        left, right, top, bottom = px(12), px(12), px(12), px(26)
        curves = [(histogram(self.blur), T["hist_blur"], 1), (histogram(self.result), T["hist_result"], 2)]
        if self.sharp is not None:
            curves.append((histogram(self.sharp), T["hist_sharp"], 2))
        peak = max(np.percentile(c, 99.5) for c, _, _ in curves) * 1.1
        xs = np.linspace(left, w - right, 256)
        for gray in (0, 64, 128, 192, 255):
            x = left + gray / 255 * (w - left - right)
            canvas.create_line(x, top, x, h - bottom, fill=T["grid"])
            canvas.create_text(x, h - bottom + px(12), text=str(gray), fill=T["soft"], font=(MONO, 8))
        for curve, color, width in curves:
            ys = h - bottom - np.minimum(curve / peak, 1) * (h - top - bottom)
            points = [c for p in zip(xs, ys) for c in p]
            if color == T["hist_result"]:
                canvas.create_polygon([left, h - bottom] + points + [w - right, h - bottom],
                                      fill=T["hist_fill"], outline="")
            canvas.create_line(points, fill=color, width=px(width), smooth=True)
        canvas.create_line(left, h - bottom, w - right, h - bottom, fill=T["border"])

    def update_scores(self):
        if self.sharp is None:
            for name, _, _, _ in METRICS:
                value, change, base = self.score[name]
                value.config(text="—", fg=T["soft"])
                change.config(text="", bg=T["card"])
                base.config(text="needs the sharp image")
            return
        before, after = evaluate(self.blur, self.sharp), evaluate(self.result, self.sharp)
        for name, fmt, higher, unit in METRICS:
            value, change, base = self.score[name]
            diff = after[name] - before[name]
            same = abs(diff) < 1e-9
            better = (diff > 0) == higher and not same
            if same:
                text_color, fg, bg = T["text"], T["soft"], T["same_bg"]
            elif better:
                text_color, fg, bg = T["value_good"], T["good_fg"], T["good_bg"]
            else:
                text_color, fg, bg = T["value_bad"], T["bad_fg"], T["bad_bg"]
            arrow = "=" if same else ("▲" if diff > 0 else "▼")
            value.config(text=fmt.format(after[name]) + unit, fg=text_color)
            change.config(text=f"{arrow} {fmt.format(diff) if diff < 0 else '+' + fmt.format(diff)}",
                          bg=bg, fg=fg)
            base.config(text=f"blurred {fmt.format(before[name])}")

    # ----- buttons -----
    def compare_all(self):
        if self.blur is None or self.sharp is None:
            messagebox.showinfo("Compare all", "Open both a blurred image and its sharp image first.")
            return
        rows = [("Blurred input", "-", self.blur)]
        for name, (_, _, params) in TECHNIQUES.items():
            used = self.values() if name == self.method else {p[0]: p[4] for p in params}
            text = ", ".join(f"{k}={v:g}" for k, v in used.items()) or "none"
            rows.append((name, text, run_method(name, self.blur, used)))
        scores = [evaluate(img, self.sharp) for _, _, img in rows]
        best = {}
        for key, _, higher, _ in METRICS:
            values = [s[key] for s in scores[1:]]
            best[key] = (max if higher else min)(values)

        bg, card_bg = T["bg"], T["card"]
        window = tk.Toplevel(self.root)
        self.compare_window = window
        window.title("All techniques  ·  Quantro AI")
        window.configure(bg=bg)
        window.bind("<Escape>", lambda e: window.destroy())
        eyebrow(window, "COMPARE ALL", bg).pack(anchor="w", padx=px(20), pady=(px(16), px(6)))
        tk.Label(window, text="All techniques on " + self.blur_path.name, bg=bg, fg=T["text"],
                 font=strong("head", 15)).pack(anchor="w", padx=px(20))
        tk.Label(window, text="Click a card to open that technique.  Gold border = best SSIM.  "
                              "The selected technique uses the current sliders, the others their "
                              "default (tuned) values.",
                 bg=bg, fg=T["soft"], font=(BODY, 9)).pack(anchor="w", padx=px(20), pady=(px(2), px(12)))

        grid = tk.Frame(window, bg=bg)
        grid.pack(padx=px(14))
        cards = [(n, t, img, s) for (n, t, img), s in zip(rows, scores)] + \
                [("Sharp reference", "-", self.sharp, None)]
        thumbs = []
        for i, (name, _, img, s) in enumerate(cards):
            star = s is not None and name != "Blurred input" and s["SSIM"] == best["SSIM"]
            outer = tk.Frame(grid, bg=GOLD if star else T["border"], padx=px(2) if star else 1,
                             pady=px(2) if star else 1)
            outer.grid(row=i // 5, column=i % 5, padx=px(5), pady=px(5))
            inner = tk.Frame(outer, bg=card_bg, cursor="hand2" if name in TECHNIQUES else "")
            inner.pack()
            photo = to_photo(img, px(210), px(80))
            thumbs.append(photo)
            pic = tk.Label(inner, image=photo, bg=T["well"], width=px(210), height=px(80))
            pic.pack(padx=px(8), pady=(px(8), px(6)))
            head = tk.Frame(inner, bg=card_bg)
            head.pack(fill="x", padx=px(10))
            dot = GOLD if name in TECHNIQUES else (T["text"] if s is None else T["soft"])
            tk.Label(head, text="●", bg=card_bg, fg=dot, font=(BODY, 8)).pack(side="left")
            tk.Label(head, text=name, bg=card_bg, fg=T["text"], font=strong("head", 10)).pack(
                side="left", padx=px(4))
            if star:
                tk.Label(head, text="BEST", bg=GOLD, fg=NAVY, font=strong("mono", 7), padx=px(5)).pack(side="right")
            info = "ground truth" if s is None else f"PSNR {s['PSNR']:.2f} dB   SSIM {s['SSIM']:.4f}"
            tk.Label(inner, text=info, bg=card_bg, fg=T["soft"], font=(BODY, 9)).pack(
                anchor="w", padx=px(10), pady=(px(2), px(10)))
            if name in TECHNIQUES:
                def pick(e, n=name):
                    window.destroy()
                    self.select(n)
                for widget in (inner, pic, head, *head.winfo_children(), *inner.winfo_children()):
                    widget.bind("<Button-1>", pick)
        window.thumbs = thumbs

        columns = ("Technique", "Parameters") + tuple(name for name, _, _, _ in METRICS)
        frame = tk.Frame(window, bg=T["border"], padx=1, pady=1)
        frame.pack(padx=px(19), pady=(px(10), px(20)), fill="x")
        table = ttk.Treeview(frame, columns=columns, show="headings", height=len(rows), style="Q.Treeview")
        for column in columns:
            table.heading(column, text=column.upper())
            width = {"Technique": 170, "Parameters": 230}.get(column, 105)
            table.column(column, width=px(width), anchor="w" if column == "Technique" else "center")
        table.pack(fill="x")
        table.tag_configure("base", foreground=T["soft"])
        for (name, text, _), s in zip(rows, scores):
            cells = []
            for key, fmt, _, _ in METRICS:
                star = " ★" if name != "Blurred input" and s[key] == best[key] else ""
                cells.append(fmt.format(s[key]) + star)
            table.insert("", "end", values=("  " + name, text, *cells),
                         tags=("base",) if name == "Blurred input" else ())
        window.update_idletasks()
        top = max((self.root.winfo_screenheight() - px(88) - window.winfo_reqheight()) // 2, 0)
        window.geometry(f"+{max((self.root.winfo_screenwidth() - window.winfo_reqwidth()) // 2, 0)}+{top}")

    def save(self):
        if self.result is None:
            messagebox.showinfo("Save", "Nothing to save yet.")
            return
        name = f"{self.blur_path.stem}_{self.method.replace('. ', '_').replace(' ', '_')}.png"
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=name,
                                            filetypes=[("PNG", "*.png")])
        if path:
            cv2.imencode(".png", self.result)[1].tofile(path)
            self.status.config(text="Saved " + path)


if __name__ == "__main__":
    if sys.platform == "win32":
        try:   # sharp text on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    load_font_files()
    load_tuned_defaults()
    if "--light" in sys.argv:
        set_theme("light")
    window = tk.Tk()
    app = App(window)
    first = start_image(sys.argv)
    if first:
        window.after(100, lambda: app.load_blur(first))   # after the window has its size
    window.mainloop()
