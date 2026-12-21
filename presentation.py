import ast
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

import main as M
import report as RP

OUT = "Presentation.pptx"
IMG = f"{M.OUT}/slides"
GUI_SHOT = "docs/explainer/img/gui.jpg"
SAMPLE_DIR = "assets/samples"
SAMPLES = ["grab1000.jpg", "grab1529.jpg", "grab281.jpg"]
TEAM = "Team members: "

NAVY, NAVY2, CREAM, GOLD = "0C1733", "16275A", "F5F1EA", "D3AE6C"
WHITE, INK, MUTED, LINE, TINT = "FFFFFF", "0C1733", "5B6478", "E1E5EE", "F3F5F9"
SOFT = "C9CCD6"
GOOD, FLAT, BAD = "1E7A4F", "6B7385", "B03A2E"
GOOD_FILL, FLAT_FILL, BAD_FILL = "2E9E6B", "B9C0CE", "C8553D"
FAMILY = {"contrast": "3F5A9A", "noise": "2E9E6B", "deblur": "B8914F"}
HEAD, BODY = "Segoe UI Semibold", "Segoe UI"
W, H, X0 = 13.333, 7.5, 0.6
CW = W - 2 * X0

TECHS = RP.TECHS
SHORT = {"Hist. Equalization": "HE", "Blurred input": "Blurred", "Sharp reference": "Sharp"}
FAMILY_OF = {"Hist. Equalization": "contrast", "CLAHE": "contrast", "Gamma": "contrast", "Retinex": "contrast",
             "Gaussian": "noise", "Median": "noise", "Unsharp": "deblur", "Wiener": "deblur"}
IDEA = {
    "Hist. Equalization": "Maps gray levels through the cumulative histogram so every level is used about equally.",
    "CLAHE": "Equalizes small tiles separately; each tile histogram is clipped, so contrast and noise gain stay bounded.",
    "Gamma": "Power-law curve on normalised intensity: gamma < 1 lifts the dark levels where characters hide.",
    "Retinex": "Divides out the illumination, estimated by a wide Gaussian blur, in the log domain.",
    "Gaussian": "Weighted average of the neighbours, falling off as a 2-D Gaussian: a linear low-pass filter.",
    "Median": "Replaces each pixel by the median of its window: removes spikes and keeps step edges.",
    "Unsharp": "Subtracts a blurred copy to get the detail, then adds it back amplified.",
    "Wiener": "Inverts a motion-blur PSF in the frequency domain; K keeps the division stable where H is small.",
}

S, L, D, C, base = RP.S, RP.L, RP.D, RP.C, RP.base
P = RP.params.set_index("method")
HAS_OCR = RP.HAS_OCR
OCR = RP.ocr.set_index("method") if HAS_OCR else None


def rgb(h):
    return RGBColor.from_string(h)


def name_of(m):
    return SHORT.get(m, m)


def parse(text):
    if not isinstance(text, str) or text == "none":
        return {}
    return {k.strip(): ast.literal_eval(v.strip()) for k, v in (p.split("=") for p in text.split(", "))}


def save_png(path, img):
    cv2.imencode(".png", img)[1].tofile(path)


def sample_images():
    os.makedirs(IMG, exist_ok=True)
    out = {}
    for name in SAMPLES:
        blur = M.read_gray(f"{SAMPLE_DIR}/blur/{name}")
        sharp = M.read_gray(f"{SAMPLE_DIR}/sharp/{name}")
        stem = name.rsplit(".", 1)[0]
        cells = {"Blurred input": blur}
        for tech, (func, _) in M.TECHNIQUES.items():
            cells[tech] = func(blur, **parse(P.loc[tech, "parameters"]))
        cells["Sharp reference"] = sharp
        out[name] = {}
        for key, img in cells.items():
            path = f"{IMG}/{stem}_{key.replace(' ', '_').replace('.', '')}.png"
            big = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            save_png(path, big)
            ssim = M.evaluate(img, sharp)["SSIM"] if key != "Sharp reference" else 1.0
            out[name][key] = (path, ssim, M.light_of(blur))
    return out


def math_png(name, tex, color="#0C1733", size=22):
    path = f"{IMG}/f_{name}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=size, color=color)
    fig.savefig(path, dpi=250, bbox_inches="tight", pad_inches=0.04, transparent=True)
    plt.close(fig)
    return path


TECH_TEX = {
    "Hist. Equalization": r"s_k=(L-1)\sum_{j=0}^{k}p_r(r_j)",
    "CLAHE": r"h'(r)=\min(h(r),\beta)+\frac{\mathrm{excess}}{256}",
    "Gamma": r"s=255\,\left(\frac{r}{255}\right)^{\gamma}",
    "Retinex": r"R=\log(I+1)-\log(G_\sigma*(I+1))",
    "Gaussian": r"w(s,t)=\frac{1}{2\pi\sigma^2}e^{-\frac{s^2+t^2}{2\sigma^2}}",
    "Median": r"g(x,y)=\mathrm{median}\{f(s,t):(s,t)\in S_{xy}\}",
    "Unsharp": r"g=f+k\,(f-f*G_\sigma)",
    "Wiener": r"\hat F=\frac{H^{*}}{|H|^{2}+K}\,G",
}
METRIC_CARDS = [
    ("MSE / MAE", "vs sharp", "lower is better", r"\frac{1}{MN}\sum(\hat f-f)^2",
     "Mean squared (and absolute) gray-level error."),
    ("PSNR", "vs sharp", "higher is better", r"10\log_{10}\frac{255^2}{MSE}",
     "MSE on a log scale, in dB."),
    ("SSIM", "vs sharp", "higher is better", r"\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}",
     "Luminance, contrast and structure in a 7×7 window."),
    ("Edge correlation", "vs sharp", "higher is better", r"\rho\left(|\nabla\hat f|,\,|\nabla f|\right)",
     "Are the Sobel edges in the right places?"),
    ("Contrast", "image alone", "describes", r"\sigma=\sqrt{\frac{1}{MN}\sum(\hat f-\mu)^2}",
     "Spread of the gray levels."),
    ("Sharpness", "image alone", "describes", r"\mathrm{Var}(\nabla^2\hat f)",
     "Variance of the Laplacian: edge energy."),
    ("Noise", "image alone", "describes", r"\sigma_n=\sqrt{\frac{\pi}{2}}\frac{\sum|\hat f*N|}{6(W-2)(H-2)}",
     "Immerkær's estimate; the mask cancels structure."),
    ("CER / CRR", "OCR, bonus", "text vs truth", r"\frac{S+D+I}{N},\ \frac{N-S-D}{N}",
     "Character error and recognition rates."),
]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
count = [0]


def new_slide(dark=False, notes=""):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
    count[0] += 1
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    if count[0] > 1:
        text(s, W - X0 - 1.0, H - 0.5, 1.0, 0.3, str(count[0]), 10, SOFT if dark else MUTED, align=PP_ALIGN.RIGHT)
        text(s, X0, H - 0.5, 6, 0.3, "Grayscale license plate enhancement · LPBlur", 10, SOFT if dark else MUTED)
    return s


def text(s, x, y, w, h, content, size=14, color=INK, bold=False, font=None, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=None, italic=False):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        runs = para if isinstance(para, list) else [(para, {})]
        for chunk, opt in runs:
            r = p.add_run()
            r.text = chunk
            f = r.font
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", italic)
            f.name = opt.get("font", font or (HEAD if opt.get("bold", bold) else BODY))
            f.color.rgb = rgb(opt.get("color", color))
    return box


def title(s, t, dark=False):
    text(s, X0, 0.45, CW, 0.9, t, 30, CREAM if dark else INK, font=HEAD, anchor=MSO_ANCHOR.TOP)


def card(s, x, y, w, h, fill=TINT, line=None, radius=0.07):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def badge(s, x, y, label, d=0.55, fill=GOLD, color=NAVY, size=16):
    shp = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(size), True, HEAD, rgb(color)
    return shp


def dot(s, x, y, color, d=0.16):
    shp = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(color)
    shp.line.fill.background()
    shp.shadow.inherit = False


def picture(s, path, x, y, w=None, h=None, alt=""):
    pic = s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic._element.nvPicPr.cNvPr.set("descr", alt or os.path.basename(path))
    return pic


def fit_picture(s, path, x, y, max_w, max_h, alt="", center=False):
    pic = picture(s, path, x, y, w=max_w, alt=alt)
    if pic.height > Inches(max_h):
        ratio = Inches(max_h) / pic.height
        pic.width, pic.height = int(pic.width * ratio), int(pic.height * ratio)
    if center:
        pic.left = int(Inches(x) + (Inches(max_w) - pic.width) / 2)
    return pic


def formula_picture(s, path, x, y, max_w, max_h, scale, alt="", center=False):
    px_w, px_h = Image.open(path).size
    w, h = px_w / 250 * scale, px_h / 250 * scale
    k = min(1, max_w / w, max_h / h)
    left = x + (max_w - w * k) / 2 if center else x
    return picture(s, path, left, y + (max_h - h * k) / 2, w=w * k, alt=alt)


def style_chart(ch, size=12):
    ch.has_title = False
    ch.font.size = Pt(size)
    ch.font.name = BODY
    ch.font.color.rgb = rgb(MUTED)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    ca.format.line.color.rgb = rgb(LINE)
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = rgb(INK)
    ca.has_major_gridlines = False


def bar_chart(s, x, y, w, h, cats, vals, fmt, colors, horizontal=True, label_color=INK, max_val=None, min_val=None,
              unit=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("value", vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_legend = False
    style_chart(ch)
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.color.rgb, dl.font.name = Pt(12), rgb(label_color), HEAD
    ser = plot.series[0]
    ser.invert_if_negative = False
    for pt, col in zip(ser.points, colors):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(col)
    for dpt in ser._element.findall(qn("c:dPt")):
        if dpt.find(qn("c:invertIfNegative")) is None:
            dpt.find(qn("c:idx")).addnext(dpt.makeelement(qn("c:invertIfNegative"), {"val": "0"}))
    if horizontal:
        ch.category_axis.reverse_order = True
        ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if max_val is not None:
        ch.value_axis.maximum_scale = max_val
    if min_val is not None:
        ch.value_axis.minimum_scale = min_val
    if unit is not None:
        ch.value_axis.major_unit = unit
    ch.value_axis.tick_labels.number_format = fmt.split(";")[0].replace("+", "")
    ch.value_axis.tick_labels.number_format_is_linked = False
    return ch


def table(s, x, y, w, rows, widths, size=13, row_h=0.42, header_fill=NAVY, first_bold=True, aligns=None):
    n_r, n_c = len(rows), len(rows[0])
    shape = s.shapes.add_table(n_r, n_c, Inches(x), Inches(y), Inches(w), Inches(row_h * n_r))
    t = shape.table
    for i, cw in enumerate(widths):
        t.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(row_h)
        for c, v in enumerate(row):
            cell = t.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header_fill if r == 0 else (TINT if r % 2 == 0 else WHITE))
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (aligns[c] if aligns else PP_ALIGN.LEFT)
            run = p.add_run()
            run.text = str(v)
            bold = r == 0 or (first_bold and c == 0)
            run.font.size, run.font.bold = Pt(size), bold
            run.font.name = HEAD if bold else BODY
            run.font.color.rgb = rgb(CREAM if r == 0 else INK)
    return t


def divider(num, head, sub, notes):
    s = new_slide(dark=True, notes=notes)
    text(s, 1.2, 2.2, 3, 1.2, num, 72, GOLD, font=HEAD)
    text(s, 1.2, 3.5, 10.5, 1.0, head, 40, CREAM, font=HEAD)
    text(s, 1.2, 4.55, 10, 0.8, sub, 18, SOFT)
    return s


def case_color(gain):
    return GOOD if gain > M.CASE_STEP else BAD if gain < -M.CASE_STEP else FLAT


IM = sample_images()
F = {m: math_png(f"t_{i}", TECH_TEX[m]) for i, m in enumerate(TECHS)}
MF = [math_png(f"m_{i}", c[3]) for i, c in enumerate(METRIC_CARDS)]
gain = {m: S.loc[m, "SSIM"] - base.SSIM for m in TECHS}
improved_both = [m for m in TECHS if S.loc[m, "SSIM"] > base.SSIM and S.loc[m, "PSNR"] > base.PSNR]
best = max(TECHS, key=gain.get)
sharp_all, blur_all = D.loc[("All", "Sharp")], D.loc[("All", "Blurred")]
lead = SAMPLES[0]

s = new_slide(dark=True, notes=(
    "Our project takes blurred, often dark license plates from the LPBlur dataset and asks how far classical, "
    "grayscale image processing can bring them back. Eight techniques, tuned only on training plates, are scored "
    "against the real sharp plate with PSNR and SSIM, and as a bonus with an OCR engine."))
text(s, 0.9, 1.25, 6.4, 0.4, "IMAGE PROCESSING · COURSE PROJECT", 13, GOLD, font=HEAD)
text(s, 0.9, 1.8, 6.6, 2.0, "Enhancing blurred license plates with classical image processing", 36, CREAM, font=HEAD)
text(s, 0.9, 4.3, 6.0, 1.1, f"8 grayscale techniques, tuned on training plates and scored on {RP.total} LPBlur "
     "test plates with PSNR, SSIM and OCR", 17, SOFT)
text(s, 0.9, 5.6, 6.0, 0.4, TEAM, 15, CREAM, font=HEAD)
text(s, 0.9, H - 0.6, 8, 0.3, "Python · OpenCV · scikit-image · EasyOCR", 11, SOFT)
card(s, 7.75, 1.05, 4.85, 5.2, NAVY2, line="3C507E")
text(s, 8.0, 1.3, 4.4, 0.3, "Blurred input", 12, SOFT, font=HEAD)
picture(s, IM[lead]["Blurred input"][0], 8.0, 1.65, w=4.35, alt="Blurred license plate from LPBlur")
text(s, 8.0, 3.7, 4.4, 0.3, "Target: the sharp plate", 12, GOLD, font=HEAD)
picture(s, IM[lead]["Sharp reference"][0], 8.0, 4.05, w=4.35, alt="The same plate, sharp")

s = new_slide(notes=(
    "Motion blur from moving cars smears each character into its neighbours, and night or shade adds low light. "
    "Both make plates hard to read for people and for automatic plate recognition. Only the blurred image is used "
    "for enhancement; the sharp plate is used only as the reference for scoring."))
title(s, "A blurred plate is a sharp plate, smeared and dimmed")
rows = [("Motion blur", f"Edge energy (variance of the Laplacian) falls from {sharp_all.Sharpness:.1f} on sharp "
                        f"plates to {blur_all.Sharpness:.1f} on blurred ones."),
        ("Low light", f"{RP.n_low} of the {RP.total} test plates have a mean gray level below {M.LOW_LIGHT}.")]
if HAS_OCR:
    rows.append(("Hard to read", f"OCR recognises {OCR.loc['Blurred input', 'CRR %']:.1f}% of characters on blurred "
                                 f"plates and {OCR.loc['Sharp reference', 'CRR %']:.1f}% on sharp ones."))
for i, (head, body) in enumerate(rows):
    y = 1.75 + i * 1.6
    badge(s, X0, y, str(i + 1))
    text(s, X0 + 0.8, y - 0.02, 5.2, 0.4, head, 20, INK, font=HEAD)
    text(s, X0 + 0.8, y + 0.45, 5.2, 0.9, body, 15, MUTED)
text(s, 7.6, 1.6, 5.1, 0.3, "Blurred input", 13, MUTED, font=HEAD)
picture(s, IM[lead]["Blurred input"][0], 7.6, 1.95, w=5.1, alt="Blurred plate")
text(s, 7.6, 4.3, 5.1, 0.3, "Sharp reference (used only for scoring)", 13, MUTED, font=HEAD)
picture(s, IM[lead]["Sharp reference"][0], 7.6, 4.65, w=5.1, alt="Sharp plate")

s = new_slide(notes=(
    "The project brief asks four questions; every answer comes from measured numbers. The rule that makes the "
    "numbers fair: parameters are never chosen on the test plates. As a bonus we asked whether better PSNR and SSIM "
    "actually make plates easier to read."))
title(s, "Four questions, one rule: never tune on test plates")
qs = [("Character visibility", "Which technique makes the characters most visible?"),
      ("Low illumination", "Which technique works best on dark plates?"),
      ("Blur vs noise", "Which reduces blur without adding too much noise?"),
      ("Edges and details", "Which preserves character edges and fine details?")]
for i, (head, body) in enumerate(qs):
    x, y = X0 + (i % 2) * (CW / 2 + 0.15), 1.6 + (i // 2) * 2.25
    card(s, x, y, CW / 2 - 0.15, 1.95)
    badge(s, x + 0.35, y + 0.4, f"Q{i + 1}", d=0.75, size=16)
    text(s, x + 1.35, y + 0.38, 4.4, 0.45, head, 20, INK, font=HEAD)
    text(s, x + 1.35, y + 0.9, 4.4, 0.8, body, 15, MUTED)
card(s, X0, 6.12, CW, 0.62, WHITE, line=LINE, radius=0.5)
text(s, X0 + 0.35, 6.12, CW - 0.7, 0.62, [[("Bonus  ", {"bold": True, "color": INK}),
     ("Do higher PSNR and SSIM make a plate easier for OCR to read?", {})]], 15, MUTED, anchor=MSO_ANCHOR.MIDDLE)

s = new_slide(notes=(
    f"LPBlur has {RP.pairs_total:,} real blurred and sharp plate pairs. We convert both to grayscale and keep the "
    "original size. One fixed split by file name gives training, validation and test parts that share no file. "
    "Tuning uses 50 training plates, the choice is checked on 50 validation plates, and the final scores come from "
    f"{RP.total} test plates."))
title(s, f"LPBlur: {RP.pairs_total:,} real pairs of blurred and sharp plates")
stats = [(f"{RP.pairs_total:,}", "blurred / sharp pairs"), ("350 × 150", "pixels, converted to gray"),
         (f"{RP.total}", "test plates scored"), (f"{RP.n_low}", f"low-light test plates (mean < {M.LOW_LIGHT})")]
sw = (CW - 3 * 0.3) / 4
for i, (big, small) in enumerate(stats):
    x = X0 + i * (sw + 0.3)
    card(s, x, 1.55, sw, 1.75)
    text(s, x + 0.3, 1.75, sw - 0.6, 0.8, big, 32, INK, font=HEAD)
    text(s, x + 0.3, 2.6, sw - 0.6, 0.6, small, 14, MUTED)
text(s, X0, 3.75, CW, 0.4, "One fixed split by file name (seed 0): no plate appears in two parts", 16, INK, font=HEAD)
parts = [("Train", RP.n_train_split, NAVY, CREAM, "50 plates choose each technique's parameters by grid search"),
         ("Validation", RP.n_val_split, GOLD, NAVY, "50 plates check that the choice holds on unseen plates"),
         ("Test", RP.n_test_split, "3F5A9A", WHITE, f"{RP.total} plates, used once, for every reported number")]
x = X0
for name, n, fill, fg, _ in parts:
    w = CW * n / RP.pairs_total
    shp = card(s, x, 4.3, w - 0.05, 0.75, fill, radius=0.2)
    text(s, x + 0.15, 4.3, w - 0.3, 0.75, f"{name if w > 2 else name[:3] + '.'} · {n:,}", 15 if w > 2 else 13, fg,
         font=HEAD,
         anchor=MSO_ANCHOR.MIDDLE)
    x += w
for i, (name, n, fill, _, desc) in enumerate(parts):
    x = X0 + i * (CW / 3)
    dot(s, x, 5.47, fill, d=0.2)
    text(s, x + 0.35, 5.38, CW / 3 - 0.5, 1.0, [[(f"{name} {100 * n / RP.pairs_total:.0f}%  ", {"bold": True,
          "color": INK}), (desc, {})]], 14, MUTED)

s = new_slide(notes=(
    "Every technique goes through the same six steps. The important arrow is between tuning and testing: the only "
    "thing that crosses from the training side to the test side is the chosen parameter values."))
title(s, "Six steps from an image pair to a score")
steps = [("Read", "Grayscale: Y = 0.299R + 0.587G + 0.114B"),
         ("Split", "70 / 10 / 20 % train, validation, test"),
         ("Tune", "Grid search on 50 train plates, max mean SSIM"),
         ("Validate", "Score and rank the choice on 50 validation plates"),
         ("Test", f"Enhance {RP.total} test plates, score 8 measures"),
         ("Report", "Tables, figures, cases, OCR bonus")]
cw = (CW - 5 * 0.25) / 6
line = s.shapes.add_connector(1, Inches(X0 + cw / 2), Inches(2.05), Inches(X0 + CW - cw / 2), Inches(2.05))
line.line.color.rgb = rgb(LINE)
line.line.width = Pt(2)
for i, (head, body) in enumerate(steps):
    x = X0 + i * (cw + 0.25)
    badge(s, x + cw / 2 - 0.4, 1.65, str(i + 1), d=0.8, fill=NAVY if i != 2 else GOLD,
          color=CREAM if i != 2 else NAVY, size=20)
    text(s, x, 2.7, cw, 0.45, head, 19, INK, font=HEAD, align=PP_ALIGN.CENTER)
    text(s, x, 3.2, cw, 1.4, body, 14, MUTED, align=PP_ALIGN.CENTER)
card(s, X0, 5.15, CW, 1.2, TINT)
badge(s, X0 + 0.35, 5.45, "!", d=0.6, fill=NAVY, color=GOLD, size=18)
text(s, X0 + 1.2, 5.15, CW - 1.5, 1.2, [[("Only the chosen parameter values cross from training to test. ",
     {"bold": True, "color": INK}), ("Test plates are never used to pick a setting, so the scores show how each "
     "technique does on plates it has never seen.", {})]], 15, MUTED, anchor=MSO_ANCHOR.MIDDLE)

divider("01", "Eight techniques", "Contrast and light · noise filters · deblurring",
        "Eight classical techniques in three families. Each one works on the gray image alone.")

s = new_slide(notes=(
    "Here is the same test plate through all eight techniques, with tuned parameters. Under each image is its SSIM "
    "against the sharp plate; green means it improved on the blurred input by more than 0.01, red that it got worse "
    "by more than 0.01, grey that the change was limited."))
title(s, "One plate, eight techniques")
order = [["Blurred input", "Hist. Equalization", "CLAHE", "Gamma", "Retinex"],
         ["Gaussian", "Median", "Unsharp", "Wiener", "Sharp reference"]]
gw = (CW - 4 * 0.2) / 5
for r, row in enumerate(order):
    for c, key in enumerate(row):
        x, y = X0 + c * (gw + 0.2), 1.6 + r * 2.35
        path, ssim, _ = IM[lead][key]
        fam = FAMILY_OF.get(key)
        if fam:
            dot(s, x, y + 0.09, FAMILY[fam])
        text(s, x + (0.28 if fam else 0), y, gw, 0.35, name_of(key) if key != "Hist. Equalization" else
             "Histogram eq.", 14, INK, font=HEAD)
        picture(s, path, x, y + 0.45, w=gw, alt=f"Plate after {key}")
        g = ssim - IM[lead]["Blurred input"][1]
        label = f"SSIM {ssim:.3f}" + ("" if key in ("Blurred input", "Sharp reference") else f"  ({g:+.3f})")
        text(s, x, y + 0.45 + gw * 150 / 350 + 0.1, gw, 0.3, label, 12,
             MUTED if fam is None else case_color(g), font=HEAD if fam else BODY)
lx = X0
for fam, lab in (("contrast", "Contrast and light"), ("noise", "Noise filters"), ("deblur", "Deblurring")):
    dot(s, lx, 6.48, FAMILY[fam])
    text(s, lx + 0.28, 6.4, 2.4, 0.3, lab, 13, MUTED)
    lx += 2.6


def tech_slide(title_text, names, notes):
    s = new_slide(notes=notes)
    title(s, title_text)
    cw2, chh = CW / 2 - 0.15, 2.55
    for i, m in enumerate(names):
        x, y = X0 + (i % 2) * (cw2 + 0.3), 1.5 + (i // 2) * (chh + 0.25)
        card(s, x, y, cw2, chh)
        dot(s, x + 0.35, y + 0.37, FAMILY[FAMILY_OF[m]])
        text(s, x + 0.65, y + 0.25, cw2 - 0.9, 0.4, RP.SHORT.get(m, m), 19, INK, font=HEAD)
        text(s, x + 0.35, y + 0.75, cw2 - 0.7, 0.7, IDEA[m], 13, MUTED)
        formula_picture(s, F[m], x + 0.35, y + 1.4, cw2 - 0.7, 0.65, 0.7, alt=f"Formula of {m}")
        tried = P.loc[m, "settings tried"]
        text(s, x + 0.35, y + chh - 0.42, cw2 - 0.7, 0.3, [[("Tuned  ", {"bold": True, "color": INK}),
             (f"{P.loc[m, 'parameters']}  ·  {tried} setting{'s' if tried > 1 else ''} tried", {})]], 12, MUTED)
    return s


tech_slide("Contrast and light: remap the gray levels", ["Hist. Equalization", "CLAHE", "Gamma", "Retinex"],
           "Point and local operations that change which gray level each pixel gets. They can make dark characters "
           "visible but cannot remove blur.")
tech_slide("Noise filters and deblurring: work on neighbourhoods", ["Gaussian", "Median", "Unsharp", "Wiener"],
           "Gaussian and median filters remove noise; unsharp masking and the Wiener filter try to undo blur. The "
           "Wiener filter assumes one motion-blur PSF for every plate, which is its main limitation.")

s = new_slide(notes=(
    "Five scores compare the result with the sharp plate pixel by pixel; three describe the image on its own and "
    "explain why a score went up or down. The OCR rates are the bonus measure of readability."))
title(s, "Eight measures per image, plus the OCR rates")
mw, mh = (CW - 3 * 0.2) / 4, 2.45
for i, (name, group, better, _, desc) in enumerate(METRIC_CARDS):
    x, y = X0 + (i % 4) * (mw + 0.2), 1.5 + (i // 4) * (mh + 0.25)
    card(s, x, y, mw, mh)
    text(s, x + 0.25, y + 0.2, mw - 0.5, 0.4, name, 17, INK, font=HEAD)
    text(s, x + 0.25, y + 0.62, mw - 0.5, 0.3, f"{group} · {better}", 11, MUTED, font=HEAD)
    formula_picture(s, MF[i], x + 0.25, y + 0.98, mw - 0.5, 0.66, 0.72, alt=f"Formula of {name}", center=True)
    text(s, x + 0.25, y + 1.78, mw - 0.5, 0.6, desc, 12, MUTED)

ranked_first = int((RP.params["validation rank"].str.split().str[0] == "1").sum())
s = new_slide(notes=(
    "For each technique we tried every setting in its grid on 50 training plates and kept the highest mean SSIM. "
    "Then we scored every setting on 50 validation plates. If the choice were overfitted to the training plates it "
    "would fall down the validation ranking; here every choice stays first."))
title(s, f"{'Every' if ranked_first == len(TECHS) else ranked_first} chosen setting also ranks first on validation")
rows = [["Technique", "Chosen setting", "Tried", "Train SSIM", "Val. SSIM", "Val. rank"]]
for m in TECHS:
    rows.append([RP.SHORT.get(m, m), P.loc[m, "parameters"], P.loc[m, "settings tried"],
                 f"{P.loc[m, 'train SSIM']:.4f}", f"{P.loc[m, 'validation SSIM']:.4f}", P.loc[m, "validation rank"]])
table(s, X0, 1.55, 8.6, rows, [2.3, 2.05, 0.8, 1.2, 1.2, 1.05], size=13, row_h=0.5,
      aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT])
card(s, 9.6, 1.55, W - X0 - 9.6, 4.5, NAVY)
text(s, 9.95, 1.95, 2.8, 1.2, f"{ranked_first} / {len(TECHS)}", 60, GOLD, font=HEAD)
text(s, 9.95, 3.25, 2.45, 1.4, "chosen settings rank 1st of all settings tried, on 50 plates the tuning never saw",
     15, CREAM)
text(s, 9.95, 4.85, 2.45, 1.0, "No sign of overfitting to the training plates", 13, SOFT)

divider("02", "Results", f"{RP.total} test plates · {RP.n_normal} normal light · {RP.n_low} low light",
        "Everything from here on is measured on test plates only.")

order_ssim = sorted(TECHS, key=lambda m: -gain[m])
s = new_slide(notes=(
    "Bars show the change from the blurred input, averaged over all test plates. Only the two noise filters improve "
    "both PSNR and SSIM, and by very little: the blurred input is already structurally close to the sharp plate and "
    "slightly noisy, so removing a little noise is the only change that helps every plate. Histogram equalization "
    "and Retinex lose the most because the references keep the scene's original lighting."))
head = (f"Only {' and '.join(name_of(m) for m in improved_both)} beat the input (+{max(gain.values()):.3f} SSIM)"
        if improved_both else "No technique beats the blurred input on both scores")
title(s, head)
text(s, X0, 1.45, 5.9, 0.35, "SSIM change vs blurred input", 15, INK, font=HEAD)
text(s, X0 + 6.2, 1.45, 5.9, 0.35, "PSNR change vs blurred input (dB)", 15, INK, font=HEAD)
cats = [name_of(m) for m in order_ssim]
bar_chart(s, X0 - 0.1, 1.85, 6.1, 4.7, cats, [round(gain[m], 4) for m in order_ssim], "+0.000;-0.000",
          [GOOD_FILL if gain[m] > 0 else BAD_FILL for m in order_ssim], min_val=-0.4, max_val=0.1, unit=0.1)
dp = {m: S.loc[m, "PSNR"] - base.PSNR for m in TECHS}
bar_chart(s, X0 + 6.1, 1.85, 6.1, 4.7, cats, [round(dp[m], 3) for m in order_ssim], "+0.00;-0.00",
          [GOOD_FILL if dp[m] > 0 else BAD_FILL for m in order_ssim], min_val=-20, max_val=4, unit=4)
text(s, X0, 6.6, CW, 0.3, f"Blurred input: PSNR {base.PSNR:.2f} dB, SSIM {base.SSIM:.3f} (mean of {RP.total} test "
     "plates)", 12, MUTED)

s = new_slide(notes=(
    "Three test plates, a normal one, a dark one and a bright one, through every technique. The number under each "
    "image is its SSIM against the sharp plate, colored by whether it improved, stayed about the same, or got worse."))
title(s, "Visual comparison on three test plates")
cols = ["Blurred input"] + TECHS + ["Sharp reference"]
gap = 0.08
cw3 = (CW - gap * (len(cols) - 1)) / len(cols)
for c, key in enumerate(cols):
    text(s, X0 + c * (cw3 + gap), 1.45, cw3, 0.3, name_of(key), 12, INK, font=HEAD, align=PP_ALIGN.CENTER)
for r, plate in enumerate(SAMPLES):
    y = 1.9 + r * 1.55
    b = IM[plate]["Blurred input"][1]
    light = IM[plate]["Blurred input"][2].lower()
    text(s, X0, y, 6, 0.3, f"{plate.rsplit('.', 1)[0]} · {light}", 12, MUTED)
    for c, key in enumerate(cols):
        x = X0 + c * (cw3 + gap)
        path, ssim, _ = IM[plate][key]
        picture(s, path, x, y + 0.3, w=cw3, alt=f"{plate} after {key}")
        g = ssim - b
        colr = MUTED if key in ("Blurred input", "Sharp reference") else case_color(g)
        text(s, x, y + 0.3 + cw3 * 150 / 350 + 0.06, cw3, 0.3, f"{ssim:.3f}", 12, colr, font=HEAD,
             align=PP_ALIGN.CENTER)
lx = X0
for colr, lab in ((GOOD, "improved (> +0.01)"), (FLAT, "limited"), (BAD, "degraded (< −0.01)")):
    dot(s, lx, 6.6, colr)
    text(s, lx + 0.28, 6.52, 2.6, 0.3, lab, 12, MUTED)
    lx += 2.7
text(s, lx + 0.2, 6.52, 4.5, 0.3, "SSIM vs the sharp plate", 12, MUTED)

s = new_slide(notes=(
    "Every test plate is labelled for every technique: improved if SSIM rose by more than 0.01, degraded if it fell "
    "by more than 0.01, limited otherwise. The noise filters and unsharp masking almost never move a plate; "
    "histogram equalization and Retinex degrade nearly every plate."))
most_improved = C["improved %"].idxmax()
title(s, "Contrast remapping degrades almost every plate")
cd = CategoryChartData()
cd.categories = [name_of(m) for m in TECHS]
for col in ("improved %", "limited %", "degraded %"):
    cd.add_series(col.replace(" %", ""), [C.loc[m, col] for m in TECHS])
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED_100, Inches(X0 - 0.1), Inches(1.5), Inches(7.9), Inches(5.1),
                        cd).chart
style_chart(ch)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
ch.category_axis.reverse_order = True
ch.value_axis.tick_labels.number_format = "0%"
ch.value_axis.tick_labels.number_format_is_linked = False
plot = ch.plots[0]
plot.gap_width, plot.overlap = 45, 100
plot.has_data_labels = True
plot.data_labels.number_format, plot.data_labels.number_format_is_linked = '[>=8]0"%";""', False
plot.data_labels.position = XL_LABEL_POSITION.CENTER
plot.data_labels.font.size, plot.data_labels.font.name = Pt(12), HEAD
for ser, fill, fg in zip(plot.series, (GOOD_FILL, FLAT_FILL, BAD_FILL), (WHITE, NAVY, WHITE)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(fill)
    ser.data_labels.font.color.rgb = rgb(fg)
    ser.data_labels.font.size, ser.data_labels.font.name = Pt(12), HEAD
    ser.data_labels.number_format, ser.data_labels.number_format_is_linked = '[>=8]0"%";""', False
    ser.data_labels.position = XL_LABEL_POSITION.CENTER
callouts = [(f"{C.loc['Hist. Equalization', 'degraded %']:.1f}%", BAD, "of test plates degraded by histogram "
             f"equalization (Retinex {C.loc['Retinex', 'degraded %']:.1f}%)"),
            (f"{C.loc['Median', 'limited %']:.1f}%", FLAT, "of plates barely changed by the median filter"),
            (f"{C.loc[most_improved, 'improved %']:.1f}%", GOOD, f"improved by {name_of(most_improved)}, the "
             "highest share of any technique")]
for i, (big, colr, small) in enumerate(callouts):
    y = 1.6 + i * 1.65
    card(s, 8.3, y, W - X0 - 8.3, 1.45)
    text(s, 8.6, y + 0.15, 3.9, 0.6, big, 30, colr, font=HEAD)
    text(s, 8.6, y + 0.8, 3.9, 0.6, small, 13, MUTED)

s = new_slide(notes=(
    "Low-light references are dark too, so any brightening moves a plate away from its target and is punished by "
    "every reference-based score. Gamma lifts dark plates with the smallest loss. Low-light pairs also score higher "
    "PSNR than normal ones only because dark pixels give small absolute errors."))
title(s, "Low light: dark references punish brightening")
keys = ["Blurred input"] + TECHS
cd = CategoryChartData()
cd.categories = [name_of(m) for m in keys]
cd.add_series("Normal light", [round(L.loc[("Normal light", m), "SSIM"], 3) for m in keys])
cd.add_series("Low light", [round(L.loc[("Low light", m), "SSIM"], 3) for m in keys])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(X0 - 0.1), Inches(1.5), Inches(8.3), Inches(5.1),
                        cd).chart
style_chart(ch, 12)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 1
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0.0", False
ch.category_axis.tick_labels.font.size = Pt(11)
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -5
for ser, fill in zip(plot.series, ("9AA8C7", NAVY)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(fill)
lo = lambda m: L.loc[("Low light", m), "SSIM"]
points = [("Gamma is the safest brightener", f"Low-light SSIM {lo('Gamma'):.3f} against {lo('Blurred input'):.3f} "
           "for the input."),
          ("Strong remapping is punished", f"CLAHE {lo('CLAHE'):.3f}, histogram eq. {lo('Hist. Equalization'):.3f}, "
           f"Retinex {lo('Retinex'):.3f}."),
          ("Dark is not better", f"Low-light PSNR {L.loc[('Low light', 'Blurred input'), 'PSNR']:.1f} dB vs normal "
           f"{L.loc[('Normal light', 'Blurred input'), 'PSNR']:.1f} dB: small pixels, small errors.")]
for i, (head, body) in enumerate(points):
    y = 1.6 + i * 1.65
    badge(s, 8.75, y, str(i + 1), d=0.5, size=14)
    text(s, 9.45, y - 0.02, W - X0 - 9.45, 0.4, head, 16, INK, font=HEAD)
    text(s, 9.45, y + 0.42, W - X0 - 9.45, 1.0, body, 13, MUTED)

s = new_slide(notes=(
    "Percent changes against the blurred input. Contrast methods raise contrast but also noise and Laplacian "
    "energy, because they stretch noise along with the signal. Only the Gaussian filter moves edges closer to the "
    "reference."))
title(s, "What each technique does to contrast, noise, blur and edges")
rows = [["Technique", "Contrast", "Noise", "Sharpness", "Edge corr.", "Visibility (SSIM, OCR)"]]
for _, r in RP.EFFECT.iterrows():
    rows.append([RP.SHORT.get(r.Technique, r.Technique)] + list(r.values[1:]))
table(s, X0, 1.5, CW, rows, [2.6, 1.5, 1.5, 1.7, 1.6, CW - 8.9], size=14, row_h=0.5,
      aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 4 + [PP_ALIGN.LEFT])
text(s, X0, 6.25, CW, 0.5, "Changes against the blurred input, mean of all test plates. Sharpness is the "
     "variance of the Laplacian, so stretched noise raises it too.", 12, MUTED)

if HAS_OCR:
    divider("03", "Bonus: can OCR read them?", f"EasyOCR on {int(RP.ocr.plates.iloc[0])} hand-labelled test plates "
            "· CER and CRR", "Does a better PSNR or SSIM actually make a plate easier for a machine to read?")
    crr = OCR["CRR %"]
    s = new_slide(notes=(
        "We typed in the true text of test plates from their sharp images, because LPBlur has none, and ran EasyOCR "
        "on the blurred input, every enhanced version and the sharp plate. Histogram equalization helps most, even "
        "though it has almost the worst SSIM. The sharp plates set the ceiling for this OCR engine."))
    best_ocr = crr[TECHS].idxmax()
    title(s, f"{RP.SHORT.get(best_ocr, best_ocr)} reads best, with almost the worst SSIM")
    setup = ["EasyOCR, English model, one text line per plate",
             "Only the 34 plate letters and digits allowed",
             "Left 14% cropped: the Chinese province character",
             f"True text of {int(RP.ocr.plates.iloc[0])} plates typed from the sharp images"]
    for i, t in enumerate(setup):
        badge(s, X0, 1.6 + i * 0.72, str(i + 1), d=0.45, size=13)
        text(s, X0 + 0.65, 1.62 + i * 0.72, 4.3, 0.6, t, 14, MUTED, anchor=MSO_ANCHOR.TOP)
    formula_picture(s, MF[-1], X0, 4.55, 4.6, 0.75, 0.95, alt="CER and CRR formulas")
    text(s, X0, 5.35, 4.8, 0.6, "S, D, I: substituted, deleted and inserted characters; N: true characters.",
         12, MUTED)
    keys = ["Blurred input"] + TECHS
    order_ocr = sorted(keys, key=lambda m: -crr[m])
    text(s, 5.8, 1.45, 6.9, 0.35, "Characters recognised, CRR %", 15, INK, font=HEAD)
    bar_chart(s, 5.7, 1.85, 4.6, 4.7, [name_of(m) for m in order_ocr], [round(crr[m], 1) for m in order_ocr],
              '0.0"%"', [GOLD if m == best_ocr else FLAT_FILL if m == "Blurred input" else NAVY for m in order_ocr],
              min_val=0, max_val=12, unit=4)
    card(s, 10.5, 1.85, W - X0 - 10.5, 4.7, NAVY)
    text(s, 10.75, 2.1, 1.8, 0.4, "Sharp plates", 14, SOFT, font=HEAD)
    text(s, 10.75, 2.5, 1.8, 0.9, f"{crr['Sharp reference']:.1f}%", 34, GOLD, font=HEAD)
    text(s, 10.75, 3.45, 1.8, 1.4, "CRR: the ceiling for this OCR engine", 13, CREAM)
    text(s, 10.75, 4.75, 1.8, 1.6, f"{OCR.loc['Sharp reference', 'plates read exactly %']:.1f}% of sharp plates "
         "read with no error; 0% of blurred or enhanced ones", 12, SOFT)

    an = RP.ocr_analysis.value.tolist()
    s = new_slide(notes=(
        "Across the eight techniques, the ones with higher SSIM and PSNR tend to read slightly worse, not better. Per "
        "plate, SSIM gain and OCR improvement barely relate. OCR wants strong character-to-background contrast; PSNR "
        "and SSIM reward staying close to the reference's gray levels."))
    title(s, "Higher PSNR and SSIM did not mean better reading")
    stats = [(f"{an[0]:+.2f}", "rank correlation of mean SSIM and CRR over the 8 techniques"),
             (f"{an[1]:+.2f}", "rank correlation of mean PSNR and CRR"),
             (f"{an[2]:+.2f}", "per plate: SSIM gain vs CER change")]
    for i, (big, small) in enumerate(stats):
        y = 1.55 + i * 1.62
        card(s, X0, y, 3.7, 1.42)
        text(s, X0 + 0.3, y + 0.12, 3.1, 0.6, big, 30, INK, font=HEAD)
        text(s, X0 + 0.3, y + 0.75, 3.1, 0.6, small, 12, MUTED)
    fit_picture(s, f"{M.OUT}/ocr_examples.png", 4.65, 1.55, W - X0 - 4.65, 4.6, alt=(
        "Four test plates after several techniques with the OCR text and CER under each"))
    text(s, 4.65, 6.3, W - X0 - 4.65, 0.4, "What OCR read (quoted) and the CER, on four test plates", 12, MUTED)

s = new_slide(notes=(
    "Each answer is read off the measured numbers on the test plates."))
title(s, "The answers, from the numbers")
lo_rank = sorted(["Gamma", "CLAHE", "Hist. Equalization", "Retinex"], key=lambda m: -lo(m))
answers = [
    ("Q1 · Character visibility", "Unsharp masking", f"Sharpness {base.Sharpness:.1f} → "
     f"{S.loc['Unsharp', 'Sharpness']:.1f} (sharp plates {sharp_all.Sharpness:.1f}) while SSIM stays "
     f"{S.loc['Unsharp', 'SSIM']:.3f}."),
    ("Q2 · Low illumination", RP.SHORT.get(lo_rank[0], lo_rank[0]), f"Low-light SSIM {lo(lo_rank[0]):.3f}; "
     f"CLAHE {lo('CLAHE'):.3f}, HE {lo('Hist. Equalization'):.3f}, Retinex {lo('Retinex'):.3f}."),
    ("Q3 · Less blur, little noise", "Unsharp masking", f"Noise {base.Noise:.2f} → {S.loc['Unsharp', 'Noise']:.2f}, "
     f"PSNR {S.loc['Unsharp', 'PSNR']:.2f} dB; Wiener {S.loc['Wiener', 'PSNR']:.2f} dB with one fixed PSF."),
    ("Q4 · Edges and details", "Gaussian filter", f"The only edge correlation above the input: "
     f"{S.loc['Gaussian', 'Edge']:.3f} vs {base.Edge:.3f}."),
]
for i, (q, a, ev) in enumerate(answers):
    x, y = X0 + (i % 2) * (CW / 2 + 0.15), 1.5 + (i // 2) * 2.25
    card(s, x, y, CW / 2 - 0.15, 2.0)
    text(s, x + 0.35, y + 0.22, 5.4, 0.3, q, 13, MUTED, font=HEAD)
    text(s, x + 0.35, y + 0.55, 5.4, 0.6, a, 26, INK, font=HEAD)
    text(s, x + 0.35, y + 1.2, 5.4, 0.7, ev, 13, MUTED)
if HAS_OCR:
    card(s, X0, 6.05, CW, 0.65, NAVY, radius=0.5)
    text(s, X0 + 0.35, 6.05, CW - 0.7, 0.65, [[("Bonus · OCR  ", {"bold": True, "color": GOLD}),
         (f"{RP.SHORT.get(best_ocr, best_ocr)}: CRR {crr[best_ocr]:.1f}% against {crr['Blurred input']:.1f}% for the "
          "blurred input", {})]], 15, CREAM, anchor=MSO_ANCHOR.MIDDLE)

s = new_slide(notes="Strengths and weaknesses of each technique, as observed on the test plates.")
title(s, "Advantages and limitations")
rows = [["Technique", "Advantage", "Limitation"]] + [[n_, a, l_] for n_, _, _, _, a, l_ in RP.TECH]
table(s, X0, 1.45, CW, rows, [2.9, 4.2, CW - 7.1], size=13, row_h=0.52)

s = new_slide(dark=True, notes=(
    "Classical filters cannot bring back what motion blur averaged away. They can trade one property for another: "
    "contrast for fidelity, sharpness for noise. Real deblurring of LPBlur needs a learned model or a PSF estimated "
    "for each plate."))
text(s, X0 + 0.3, 0.8, CW - 0.6, 1.0, "Classical filters cannot undo motion blur", 38, CREAM, font=HEAD)
concl = [(f"{max(gain.values()):+.3f}", f"best SSIM gain over the blurred input ({name_of(best)})"),
         (f"{C.loc['Hist. Equalization', 'degraded %']:.1f}%", "of test plates degraded by histogram equalization")]
if HAS_OCR:
    concl.append((f"{crr[best_ocr]:.1f}% vs {crr['Sharp reference']:.1f}%", "OCR on the best enhanced plates vs the "
                  "sharp plates"))
cw4 = (CW - 0.6 - 2 * 0.3) / len(concl)
for i, (big, small) in enumerate(concl):
    x = X0 + 0.3 + i * (cw4 + 0.3)
    card(s, x, 2.3, cw4, 2.4, NAVY2, line="3C507E")
    text(s, x + 0.35, 2.6, cw4 - 0.7, 0.9, big, 30, GOLD, font=HEAD)
    text(s, x + 0.35, 3.55, cw4 - 0.7, 1.0, small, 15, CREAM)
text(s, X0 + 0.3, 5.2, CW - 0.6, 0.4, "Next steps", 16, GOLD, font=HEAD)
text(s, X0 + 0.3, 5.6, CW - 0.6, 1.0, "Learned deblurring (LPDGAN, trained on LPBlur) before OCR · a PSF estimated "
     "for each plate for the Wiener filter · an OCR model trained on Chinese plates", 16, SOFT)

s = new_slide(notes=(
    "The desktop app runs every technique live on any plate image. Sliders start at the values tuned on training "
    "plates, and when the sharp plate is next to the blurred one the scores update as you move them."))
title(s, "Try it: the desktop app")
pic = fit_picture(s, GUI_SHOT, X0, 1.5, 8.2, 4.9, alt="The desktop app showing a plate, sliders and scores")
steps = ["Run LicensePlateEnhancer.exe", "Open a blurred plate; sample plates are included",
         "Pick a technique; sliders start at the tuned values", "Scores update live against the sharp plate",
         "Save the enhanced image"]
for i, t in enumerate(steps):
    y = 1.6 + i * 0.95
    badge(s, 9.2, y, str(i + 1), d=0.5, size=14)
    text(s, 9.9, y + 0.05, W - X0 - 9.9, 0.85, t, 14, MUTED)

s = new_slide(notes="Sources for the dataset, the techniques and the metrics.")
title(s, "References")
text(s, X0, 1.45, CW, 5.4, [f"[{i}]  {r}" for i, r in enumerate(RP.REFERENCES, 1)], 12, MUTED, spacing=7)

prs.save(OUT)
print(f"Created {OUT}: {len(prs.slides)} slides")
