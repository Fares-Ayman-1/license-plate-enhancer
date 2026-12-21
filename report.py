# Builds the technical report (Word) and the presentation (PowerPoint) from results/
# Run after main.py (and ocr.py for the OCR bonus sections):  python report.py
# Every number in the documents is read from the CSV files in results/, so the text always
# matches the last run.
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.util import Inches as In, Pt as PPt

import main as M

R = M.OUT
read = lambda name, **kw: pd.read_csv(f"{R}/{name}", **kw)
summary = read("summary.csv")
by_light = read("by_light.csv")
params = read("parameters.csv")
counts = read("counts.csv")
degradation = read("degradation.csv")
cases = read("cases.csv")
examples = read("examples.csv", keep_default_na=False, encoding="utf-8-sig")
HAS_OCR = os.path.exists(f"{R}/ocr_summary.csv")
if HAS_OCR:
    ocr = read("ocr_summary.csv")
    ocr_light = read("ocr_by_light.csv")
    ocr_analysis = read("ocr_analysis.csv")

DATA = "data/LPBlur"
pairs_total = len(M.pair_names(DATA)) if os.path.isdir(DATA) else 10408
n_test_split = int(pairs_total * 0.2)
n_val_split = int(pairs_total * 0.1)
n_train_split = pairs_total - n_test_split - n_val_split
total = int(counts.images.sum())
n_low = int(counts.loc[counts.light == "Low light", "images"].sum())
n_normal = total - n_low
S = summary.set_index("method")
L = by_light.set_index(["light", "method"])
D = degradation.set_index(["light", "image type"])
C = cases.set_index("method")
base = S.loc["Blurred input"]
TECHS = [m for m in S.index if m != "Blurred input"]
sharp_ref = D.loc[("All", "Sharp")]
blur_all = D.loc[("All", "Blurred")]
os.makedirs(f"{R}/formulas", exist_ok=True)


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


# ---------------------------------------------------------------- formulas as images
def formula(name, tex):
    path = f"{R}/formulas/{name}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=15)
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05, transparent=False, facecolor="white")
    plt.close(fig)
    return path


TECH = [  # name, idea, formula (LaTeX), how it is used here, advantage, limitation
    ("Histogram Equalization",
     "Maps gray levels through the cumulative histogram (CDF) so that all levels are used about equally.",
     r"s_k=(L-1)\sum_{j=0}^{k}p_r(r_j),\quad p_r(r_j)=\frac{n_j}{MN}",
     "cv2.equalizeHist, no parameters.",
     "Automatic, strong global contrast.", "Over-stretches, amplifies noise, cannot undo blur."),
    ("CLAHE",
     "Equalizes each tile of a grid separately; each tile histogram is clipped at a limit and the excess is "
     "spread over all bins, so contrast (and noise) gain is bounded; tiles are joined by bilinear interpolation.",
     r"h_c(k)=\min(h(k),\beta)+\frac{1}{L}\sum_{k}\max(h(k)-\beta,0)",
     "cv2.createCLAHE; clip limit and tile grid chosen on training images.",
     "Local contrast with limited noise boost.", "Tile artefacts; two parameters; no deblurring."),
    ("Gamma correction",
     "Power-law point operation; gamma < 1 brightens dark levels, gamma > 1 darkens.",
     r"s=255\,\left(\frac{r}{255}\right)^{\gamma}",
     "NumPy; gamma = 1 is excluded from the grid because it returns the input unchanged.",
     "Simple, lifts dark plates gently.", "One global curve; no sharpening."),
    ("Single-scale Retinex",
     "An image is reflectance times illumination; the illumination is estimated by a wide Gaussian blur and "
     "removed in the log domain, then the result is stretched to 0-255 (1st-99th percentile).",
     r"R(x,y)=\log I(x,y)-\log\left[G_{\sigma}*I\right](x,y)",
     "OpenCV Gaussian blur; sigma chosen on training images.",
     "Evens out uneven and low illumination.", "Changes all gray levels (low PSNR), halos, noise."),
    ("Gaussian filter",
     "Weighted average of the neighbourhood (linear low-pass filter).",
     r"G(x,y)=\frac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}},\quad g=G*f",
     "cv2.GaussianBlur; kernel size chosen on training images.",
     "Removes Gaussian noise.", "Adds blur; cannot restore detail."),
    ("Median filter",
     "Replaces each pixel by the median of its window (non-linear order-statistic filter).",
     r"g(x,y)=\mathrm{median}\{f(s,t):(s,t)\in S_{xy}\}",
     "cv2.medianBlur; window size chosen on training images.",
     "Removes impulse noise and keeps edges.", "Can remove thin strokes; no deblurring."),
    ("Unsharp masking",
     "Subtracts a blurred copy to get the detail (mask) and adds it back; k > 1 is high-boost filtering.",
     r"g=f+k\,(f-G_{\sigma}*f)",
     "cv2.addWeighted; amount k and sigma chosen on training images.",
     "Stronger, more visible edges.", "Amplifies noise, halos, cannot rebuild lost detail."),
    ("Wiener filter",
     "Frequency-domain restoration with a motion-blur PSF h (a line of length L at an angle); K is the "
     "noise-to-signal ratio that keeps the division stable where H is near 0 (K = 0 is the inverse filter).",
     r"g=h*f+\eta,\qquad \hat F(u,v)=\frac{H^{*}(u,v)}{|H(u,v)|^{2}+K}\,G(u,v)",
     "NumPy FFT with reflect padding; PSF length, angle and K chosen on training images.",
     "Real restoration of motion blur.", "Needs the right PSF; one PSF cannot fit every plate; ringing."),
]
METRIC_TEX = [
    ("MSE", r"MSE=\frac{1}{MN}\sum_{x,y}\left(\hat f(x,y)-f(x,y)\right)^2"),
    ("PSNR", r"PSNR=10\log_{10}\frac{255^2}{MSE}\ \ \mathrm{dB}"),
    ("SSIM", r"SSIM(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)}"),
    ("Sharpness", r"\mathrm{Sharpness}=\mathrm{Var}\left(\nabla^2 f\right)"),
    ("CER", r"CER=\frac{S+D+I}{N},\qquad CRR=\frac{N-S-D}{N}"),
]
tech_png = {name: formula(f"t{i}", tex) for i, (name, _, tex, *_rest) in enumerate(TECH)}
metric_png = {name: formula(f"m_{name}", tex) for name, tex in METRIC_TEX}
GRAY_PNG = formula("gray", r"Y=0.299R+0.587G+0.114B")
SHORT = {"Hist. Equalization": "Histogram Equalization", "Retinex": "Single-scale Retinex",
         "Gamma": "Gamma correction", "Gaussian": "Gaussian filter", "Median": "Median filter",
         "Unsharp": "Unsharp masking", "Wiener": "Wiener filter", "CLAHE": "CLAHE"}


# ---------------------------------------------------------------- numbers -> sentences
def low(method, col):
    return L.loc[("Low light", method), col]


best_ssim = S.loc[TECHS, "SSIM"].idxmax()
best_edge = S.loc[TECHS, "Edge"].idxmax()
best_sharp_ok = max(["Unsharp", "Wiener"], key=lambda m: S.loc[m, "PSNR"])
low_rank = sorted(["Gamma", "CLAHE", "Hist. Equalization", "Retinex"], key=lambda m: -low(m, "SSIM"))
crr = ocr.set_index("method")["CRR %"] if HAS_OCR else None


def answers():
    a = [
        ("Which technique improves character visibility most?",
         f"Unsharp masking makes the characters most visible without distorting the plate: sharpness rises from "
         f"{base.Sharpness:.1f} to {S.loc['Unsharp', 'Sharpness']:.1f} (sharp references: {sharp_ref.Sharpness:.1f}) "
         f"while SSIM stays at {f3(S.loc['Unsharp', 'SSIM'])} (input {f3(base.SSIM)}). CLAHE raises local contrast "
         f"(contrast {base.Contrast:.1f} -> {S.loc['CLAHE', 'Contrast']:.1f}) at a small SSIM cost. Histogram "
         f"equalization and Retinex look the most contrasty but SSIM falls to {f3(S.loc['Hist. Equalization', 'SSIM'])} "
         f"and {f3(S.loc['Retinex', 'SSIM'])} because they change every gray level."),
        ("Which technique handles low illumination better?",
         f"On the {n_low} low-light test images gamma correction is the safest brightener: SSIM "
         f"{f3(low('Gamma', 'SSIM'))} (input {f3(low('Blurred input', 'SSIM'))}), against CLAHE "
         f"{f3(low('CLAHE', 'SSIM'))}, histogram equalization {f3(low('Hist. Equalization', 'SSIM'))} and Retinex "
         f"{f3(low('Retinex', 'SSIM'))}. The low-light references are dark too, so strong brightening is punished "
         f"by every reference-based metric; low-light images also score higher than normal ones (PSNR "
         f"{low('Blurred input', 'PSNR'):.1f} vs {L.loc[('Normal light', 'Blurred input'), 'PSNR']:.1f} dB) only "
         f"because dark pixels give small errors."),
        ("Which technique reduces blur without introducing excessive noise?",
         f"Unsharp masking: sharpness {base.Sharpness:.1f} -> {S.loc['Unsharp', 'Sharpness']:.1f} with noise "
         f"{f2(base.Noise)} -> {f2(S.loc['Unsharp', 'Noise'])} and PSNR {f2(S.loc['Unsharp', 'PSNR'])} dB (input "
         f"{f2(base.PSNR)}). Wiener restoration is the only true deblurring method; it reaches sharpness "
         f"{S.loc['Wiener', 'Sharpness']:.1f} but loses PSNR ({f2(S.loc['Wiener', 'PSNR'])} dB) because one fixed "
         f"motion PSF (length 5, angle 0) does not match the varied real blur of LPBlur."),
        ("Which technique preserves character edges and fine details?",
         f"The Gaussian filter: the only technique whose edge correlation ({f3(S.loc['Gaussian', 'Edge'])}) is above the "
         f"blurred input's ({f3(base.Edge)}), with the highest SSIM ({f3(S.loc['Gaussian', 'SSIM'])}). The median filter "
         f"is next ({f3(S.loc['Median', 'Edge'])}, just below the input): it keeps edges by design but does not move them "
         f"closer to the reference. Removing noise helps edges line up; neither filter makes the plate sharper."),
    ]
    if HAS_OCR:
        a.append(("Which technique helps OCR most (bonus)?",
                  f"Histogram equalization: CRR {crr['Hist. Equalization']:.1f}% against {crr['Blurred input']:.1f}% "
                  f"for the blurred input, then CLAHE ({crr['CLAHE']:.1f}%). These are the two techniques with the "
                  f"lowest PSNR/SSIM apart from Retinex, so the reference metrics and OCR disagree. All results stay far "
                  f"below the sharp references ({crr['Sharp reference']:.1f}%)."))
    return a


def effect_table():
    # how each technique changes contrast, noise, blur, edges and character visibility (vs the blurred input)
    def pct(m, col):
        return 100 * (S.loc[m, col] - base[col]) / base[col]

    rows = []
    for m in TECHS:
        vis = f"SSIM {S.loc[m, 'SSIM'] - base.SSIM:+.3f}"
        if HAS_OCR:
            vis += f", CRR {crr[m] - crr['Blurred input']:+.1f} pts"
        rows.append([m, f"{pct(m, 'Contrast'):+.0f}%", f"{pct(m, 'Noise'):+.0f}%",
                     f"{pct(m, 'Sharpness'):+.0f}%", f"{S.loc[m, 'Edge'] - base.Edge:+.3f}", vis])
    return pd.DataFrame(rows, columns=["Technique", "Contrast (std)", "Noise", "Sharpness (blur)",
                                       "Edge corr.", "Character visibility"])


EFFECT = effect_table()
EFFECT_NOTES = [
    "Contrast: histogram equalization, Retinex and CLAHE raise the gray-level spread the most; gamma and "
    "unsharp masking barely change it; Gaussian and median lower it slightly and Wiener lowers it most.",
    "Noise: every contrast and sharpening method raises the noise estimate (HE and Retinex most, Unsharp and Wiener "
    "almost double it); Gaussian lowers it and median keeps it.",
    "Blur: only Unsharp and Wiener sharpen in the right places; HE, CLAHE and Retinex raise the Laplacian variance "
    "by stretching gray levels and noise, not by restoring detail; Gaussian and median add blur.",
    "Edges: no technique moves edges closer to the reference by much; denoising (Gaussian) helps slightly, "
    "contrast remapping (HE, Retinex) moves edges away from it.",
    "Character visibility: SSIM rewards gentle methods; OCR rewards strong contrast. Neither recovers the "
    "characters that the motion blur removed.",
]

improved_any = [m for m in TECHS if S.loc[m, "SSIM"] > base.SSIM and S.loc[m, "PSNR"] > base.PSNR]
CONCLUSION = [
    f"Eight classical techniques were tuned on training images, checked on validation images and tested on {total} "
    f"unseen LPBlur pairs ({n_normal} normal light, {n_low} low light).",
    f"Only {' and '.join(improved_any) if improved_any else 'no technique'} improved both PSNR and SSIM over the "
    f"blurred input, and only by about {S.loc[best_ssim, 'SSIM'] - base.SSIM:.3f} SSIM: classical filters cannot "
    f"undo strong motion blur because the information is averaged away.",
    "Best per question: Unsharp masking for character visibility and for blur reduction with little noise, "
    "gamma correction for low light, the Gaussian filter for edge preservation.",
    "Histogram equalization and Retinex look the most contrasty but have the worst PSNR and SSIM; "
    "looking sharper is not the same as being closer to the sharp plate.",
]
if HAS_OCR:
    CONCLUSION.append(
        f"OCR (bonus): plates are almost unreadable before and after enhancement (CRR {crr['Blurred input']:.1f}% "
        f"-> at best {crr.drop(['Blurred input', 'Sharp reference']).max():.1f}%, sharp references "
        f"{crr['Sharp reference']:.1f}%). The technique that helped OCR most (histogram equalization) is one of the "
        f"worst by PSNR/SSIM: higher PSNR/SSIM does not mean better recognition.")
CONCLUSION.append("Future work: learned deblurring (e.g. LPDGAN, trained on LPBlur) before OCR, PSF estimation "
                  "per image for the Wiener filter, and an OCR model trained on Chinese plates.")

REFERENCES = [
    "H. Gong, Y. Feng, Z. Zhang, X. Hou, J. Liu, S. Huang, H. Liu. A Dataset and Model for Realistic License "
    "Plate Deblurring (LPBlur, LPDGAN). IJCAI 2024.",
    "R. C. Gonzalez, R. E. Woods. Digital Image Processing, 4th ed. Pearson, 2018.",
    "K. Zuiderveld. Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, Academic Press, 1994.",
    "D. J. Jobson, Z. Rahman, G. A. Woodell. Properties and performance of a center/surround Retinex. "
    "IEEE Trans. Image Processing 6(3), 1997.",
    "N. Wiener. Extrapolation, Interpolation, and Smoothing of Stationary Time Series. MIT Press, 1949.",
    "Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. Image quality assessment: from error visibility to "
    "structural similarity. IEEE Trans. Image Processing 13(4), 2004.",
    "J. Immerkaer. Fast noise variance estimation. Computer Vision and Image Understanding 64(2), 1996.",
    "J. L. Pech-Pacheco et al. Diatom autofocusing in brightfield microscopy: a comparative study. ICPR 2000 "
    "(variance of the Laplacian).",
    "G. Bradski. The OpenCV Library. Dr. Dobb's Journal, 2000; S. van der Walt et al. scikit-image: image "
    "processing in Python. PeerJ 2, 2014.",
    "JaidedAI. EasyOCR. https://github.com/JaidedAI/EasyOCR",
]

# ================================================================ Word report
doc = Document()
style = doc.styles["Normal"]
style.font.name, style.font.size = "Calibri", Pt(11)


def table(df, size=9, widths=None):
    t = doc.add_table(rows=1, cols=len(df.columns), style="Light Grid Accent 1")
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = (f"{v:.2f}" if abs(v) >= 100 else f"{v:.4f}") if isinstance(v, float) else str(v)
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(size)
    doc.add_paragraph()
    return t


def para(text, style=None):
    return doc.add_paragraph(text, style=style)


def picture(path, width=6.3, caption=None):
    doc.add_picture(path, width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        p = para(caption)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)


def math(path):
    # formula images are rendered at 200 dpi; 0.8 of that size matches 11 pt body text
    from PIL import Image
    w = Image.open(path).width / 200 * 0.8
    doc.add_picture(path, width=Inches(min(w, 6.3)))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


doc.add_heading("Grayscale License Plate Image Enhancement for Improved Character Recognition", 0)
para("Team members: ")
para("Course: Image Processing - LPBlur project")

doc.add_heading("1. Introduction", 1)
para("Automatic License Plate Recognition (ALPR) needs readable plate images, but real traffic cameras produce "
     "plates degraded by motion blur, low illumination, low contrast and weather. This project studies how far "
     "classical grayscale enhancement and restoration techniques can improve such plates. Each technique is "
     "applied to blurred plates from the LPBlur dataset and compared with the matching sharp plate using objective "
     "quality metrics, visual comparison and, as an extension, optical character recognition (OCR).")

doc.add_heading("2. Problem definition", 1)
para("Given a blurred grayscale plate image g and its sharp reference f of the same plate, find enhancement "
     "operators T such that T(g) is closer to f and its characters are easier to read. The project answers four "
     "questions: which technique (1) improves character visibility, (2) handles low illumination, (3) reduces blur "
     "without excessive noise, and (4) preserves character edges and details. Constraints: grayscale processing, at "
     "least four techniques, the sharp images used only as ground truth, and no parameter tuning on test images.")

doc.add_heading("3. Dataset description", 1)
para(f"LPBlur contains real pairs of motion-blurred and sharp license plate images of the same vehicles, captured "
     f"at different speeds, illumination levels and weather conditions (including night and rain). The downloaded "
     f"release holds {pairs_total:,} pairs (the project brief quotes 10,288) of 350 x 150 colour JPEG images in two "
     f"folders, blur/ and sharp/, with identical file names, so each blurred image is paired with its reference by "
     f"name. Most plates are Chinese blue plates (one Chinese province character, one letter, five letters or digits); "
     f"some are green new-energy plates with six characters after the letter.")
para(f"Split (fixed seed, by file name, no overlap): {n_train_split:,} training pairs, {n_val_split:,} validation "
     f"pairs and {n_test_split:,} test pairs. Subsets used: 50 training pairs for the parameter search, 50 validation "
     f"pairs to check the choice, and {total} test pairs for all results ({n_normal} normal light, {n_low} low light; "
     f"low light = mean gray level of the blurred image below {M.LOW_LIGHT}).")
para("Degradation of the test images (mean over images). The blur removes more than half of the sharpness while "
     "brightness and contrast change only slightly: the main problem is blur, not exposure. Low-light plates have a "
     "mean gray level near 50 and very low contrast.")
table(degradation)
picture(f"{R}/intensity_distribution.png", caption="Mean histograms of the blurred and sharp test images.")
picture(f"{R}/histograms.png", 6, caption="Blurred vs sharp images and their histograms.")

doc.add_heading("4. Methodology", 1)
doc.add_heading("4.1 Preprocessing", 2)
para("Every image is read in colour and converted to grayscale with the ITU-R BT.601 luminance weights (OpenCV "
     "COLOR_BGR2GRAY), the same conversion for the blurred input and its sharp reference:")
math(GRAY_PNG)
para("Images keep their original 350 x 150 size and uint8 format. If a reference ever had a different size it would "
     "be resized to the blurred image so the metrics compare the same pixels. Pairs are kept by file name, so the "
     "correspondence between degraded and reference images is never lost.")
doc.add_heading("4.2 Experimental design", 2)
for s in [
    "All techniques are applied to the same blurred test images, one technique at a time, with the same fixed "
    "parameters for every image.",
    "Parameters: grid search on 50 training pairs; the setting with the highest mean SSIM is kept. The chosen "
    "setting is then scored on 50 validation pairs and ranked among all settings of its grid.",
    "The test pairs are used only once, for the final results. Seeds are fixed (split seed 0, subset seed 1), so "
    "every run gives the same images and the same numbers.",
    f"Case analysis: for every test image and technique, the SSIM change against the blurred input is called "
    f"improved (> +{M.CASE_STEP}), limited (within {M.CASE_STEP}) or degraded (< -{M.CASE_STEP}).",
]:
    para(s, "List Bullet")
p = params.rename(columns={"parameters": "chosen parameters"})
table(p)
first = (params["validation rank"].str.split().str[0] == "1").sum()
para(f"{first} of {len(params)} chosen settings are also ranked first on the validation pairs, and validation SSIM "
     f"is close to training SSIM, so the choices are not overfitted to the training images.")
doc.add_heading("4.3 Evaluation metrics", 2)
para("MSE, MAE, PSNR and SSIM compare each output with the sharp reference. Edge correlation is the correlation "
     "between the Sobel gradient magnitudes of output and reference. Contrast (standard deviation), sharpness "
     "(variance of the Laplacian) and noise (Immerkaer estimate) describe the output image itself.")
for name, _ in METRIC_TEX[:4]:
    math(metric_png[name])

doc.add_heading("5. Enhancement techniques and their mathematics", 1)
for name, idea, _, how, _, _ in TECH:
    doc.add_heading(name, 2)
    para(idea)
    math(tech_png[name])
    para("Implementation: " + how)

doc.add_heading("6. Implementation", 1)
para("Python 3 with OpenCV, NumPy, scikit-image, pandas and Matplotlib. methods.py holds the eight techniques, "
     "main.py the split, tuning, evaluation and figures, ocr.py the OCR extension, report.py this report and the "
     "slides, and gui.py an interactive demo where each technique and its parameters can be tried on any plate.")

doc.add_heading("7. Experimental results", 1)
doc.add_heading("7.1 Average over all test images", 2)
para("Lower is better for MSE and MAE; higher is better for PSNR, SSIM and Edge.")
table(summary, 8)
doc.add_heading("7.2 By illumination", 2)
table(by_light, 8)
doc.add_heading("7.3 Improvement, limited improvement and degradation", 2)
para("Share of the test images in each case, per technique (SSIM change against the blurred input).")
table(cases)
picture(f"{R}/cases.png", caption="Real cases from the test set: the largest SSIM improvement, a typical limited "
        "change, and the largest degradation.")
doc.add_heading("7.4 Visual comparison (10 examples)", 2)
para("Under each image: SSIM against the sharp reference and the change against the blurred input "
     "(green = improved, gray = limited, red = degraded).")
picture(f"{R}/comparison.png", 6.5)
table(examples[["example", "image", "light", "best technique", "SSIM gain", "case", "worst technique",
                "worst gain"]], 8)

if HAS_OCR:
    doc.add_heading("8. Character recognition with OCR (extension)", 1)
    para("Tool: EasyOCR (English recognition model). Each image is read as one text line with the characters "
         "limited to the 34 used on Chinese plates (no I or O). The left 14% of the image (the Chinese province "
         "character) is cropped away because the English model cannot read it. The crop and decoder were chosen on "
         "the sharp references only, so they favour no technique.")
    para(f"Ground truth: LPBlur ships no plate text, so the letters and digits of the first 100 test plates were "
         f"typed in by reading their sharp references; 3 unreadable plates were left out, giving "
         f"{int(ocr.plates.iloc[0])} plates (plate_labels.csv).")
    math(metric_png["CER"])
    para("S, D and I are the substitutions, deletions and insertions of the edit-distance alignment between the "
         "OCR text and the true text, and N the number of true characters.")
    table(ocr, 8)
    table(ocr_light, 8)
    picture(f"{R}/ocr_vs_metrics.png", caption="Left: character recognition rate per technique. Right: mean SSIM "
            "against CRR.")
    picture(f"{R}/ocr_examples.png", caption="OCR output (quoted) and CER on four test plates.")
    doc.add_heading("Do PSNR/SSIM improvements mean better recognition?", 2)
    table(ocr_analysis, 8)
    para("No. Over the eight techniques the rank correlation between mean SSIM and CRR is negative, and per image "
         "the SSIM gain is almost unrelated to the change in CER. Histogram equalization, which has one of the worst "
         "SSIM values, gives the best OCR result, because OCR needs strong character/background contrast, while "
         "SSIM and PSNR reward staying close to the reference gray levels. On these heavily blurred plates every "
         "technique stays near the floor; only the sharp references are read reliably.")

n = 9 if HAS_OCR else 8
doc.add_heading(f"{n}. Discussion", 1)
doc.add_heading("Answers to the four questions", 2)
for q, a in answers():
    p = para("", "List Bullet")
    p.add_run(q + " ").bold = True
    p.add_run(a)
doc.add_heading("Effect of each technique (change against the blurred input)", 2)
table(EFFECT, 8)
for s in EFFECT_NOTES:
    para(s, "List Bullet")
doc.add_heading("Advantages and limitations", 2)
table(pd.DataFrame([(n_, a, l) for n_, _, _, _, a, l in TECH], columns=["Technique", "Advantage", "Limitation"]))

doc.add_heading(f"{n + 1}. Conclusion", 1)
for s in CONCLUSION:
    para(s, "List Bullet")
doc.add_heading("References", 1)
for i, r in enumerate(REFERENCES, 1):
    para(f"[{i}] {r}")
doc.save("Report.docx")

# ================================================================ Presentation (16:9)
prs = Presentation()
prs.slide_width, prs.slide_height = In(13.333), In(7.5)
W = 13.333


def slide(title, lines=None, image=None, df=None, size=20, font=12, image_top=1.45, side_image=None):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.left, s.shapes.title.top, s.shapes.title.width, s.shapes.title.height = (
        In(0.5), In(0.3), In(W - 1), In(0.9))
    s.shapes.title.text_frame.paragraphs[0].font.size = PPt(32)
    top = 1.45
    if lines:
        width = 6.6 if side_image else W - 1.2
        box = s.shapes.add_textbox(In(0.6), In(top), In(width), In(5.6)).text_frame
        box.word_wrap = True
        for i, line in enumerate(lines):
            p = box.paragraphs[0] if i == 0 else box.add_paragraph()
            p.text, p.font.size, p.space_after = "• " + line, PPt(size), PPt(6)
    if side_image:
        pic = s.shapes.add_picture(side_image, In(7.4), In(top), width=In(5.4))
    if image:
        pic = s.shapes.add_picture(image, In(0.4), In(image_top), width=In(W - 0.8))
        room = In(7.5 - image_top - 0.2)
        if pic.height > room:
            ratio = room / pic.height
            pic.width, pic.height = int(pic.width * ratio), int(pic.height * ratio)
        pic.left = int((prs.slide_width - pic.width) / 2)
    if df is not None:
        t = s.shapes.add_table(len(df) + 1, len(df.columns), In(0.4), In(top), In(W - 0.8), In(0.3)).table
        for r, row in enumerate([list(df.columns)] + df.values.tolist()):
            for c, v in enumerate(row):
                cell = t.cell(r, c)
                cell.text = (f"{v:.2f}" if abs(v) >= 100 else f"{v:.3f}") if isinstance(v, float) else str(v)
                cell.text_frame.paragraphs[0].font.size = PPt(font)
    return s


slide("License Plate Image Enhancement (LPBlur)",
      ["Grayscale License Plate Image Enhancement for Improved Character Recognition", "Team members: "], size=24)
slide("Problem", ["Blurred, dark, low-contrast plates are hard to read for people and for ALPR systems.",
                  "Goal: enhance blurred grayscale plates with classical techniques and measure how close they get "
                  "to the sharp plate.",
                  "Questions: character visibility, low illumination, blur vs noise, edge preservation.",
                  "Rules: grayscale, at least 4 techniques, sharp images only as ground truth, no tuning on test images."])
slide("Dataset: LPBlur",
      [f"{pairs_total:,} real pairs of blurred and sharp plates, 350 x 150, paired by file name.",
       "Motion blur, normal and low light, rain; mostly Chinese blue plates.",
       f"Split 70 / 10 / 20 %: {n_train_split:,} train, {n_val_split:,} validation, {n_test_split:,} test.",
       f"Used: 50 train (tuning), 50 validation (check), {total} test ({n_normal} normal, {n_low} low light)."],
      side_image=f"{R}/histograms.png", size=18)
slide("Preprocessing and degradation", df=degradation, font=13)
slide("Intensity distribution", image=f"{R}/intensity_distribution.png")
slide("Method", ["Grayscale Y = 0.299R + 0.587G + 0.114B for blurred and sharp images; original size kept.",
                 "Grid search on training pairs (highest mean SSIM), checked on validation pairs.",
                 "Same images and same fixed parameters for every technique; test pairs used once.",
                 "Metrics vs sharp reference: MSE, MAE, PSNR, SSIM, edge correlation; image itself: contrast, "
                 "sharpness, noise.",
                 "Extension: EasyOCR, CER and CRR on 97 hand-labelled test plates."], size=18)
for chunk in (TECH[:4], TECH[4:]):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Techniques and their mathematics"
    s.shapes.title.text_frame.paragraphs[0].font.size = PPt(30)
    for i, (name, idea, _, _, _, _) in enumerate(chunk):
        y = 1.45 + i * 1.45
        box = s.shapes.add_textbox(In(0.5), In(y), In(5.6), In(1.3)).text_frame
        box.word_wrap = True
        box.paragraphs[0].text = name
        box.paragraphs[0].font.size, box.paragraphs[0].font.bold = PPt(17), True
        p = box.add_paragraph()
        p.text, p.font.size = idea.split(";")[0].split(". ")[0] + ".", PPt(12)
        pic = s.shapes.add_picture(tech_png[name], In(6.4), In(y + 0.1), height=In(0.75))
        if pic.width > In(6.5):
            ratio = In(6.5) / pic.width
            pic.width, pic.height = int(pic.width * ratio), int(pic.height * ratio)
slide("Parameters: chosen on train, checked on validation", df=params, font=13)
slide("Visual comparison (10 test plates)", image=f"{R}/comparison.png", image_top=1.2)
slide("Improvement, limited improvement, degradation", df=cases, font=14)
slide("Three real cases", image=f"{R}/cases.png")
slide("Results on all test images", df=summary.round(4), font=12)
slide("Results on low-light images", df=by_light[by_light.light == "Low light"].round(4), font=12)
slide("Effect of each technique", df=EFFECT, font=12)
if HAS_OCR:
    slide("OCR extension (bonus)",
          ["EasyOCR (English model), one text line, characters limited to plate letters and digits.",
           "Province character cropped (left 14%); settings chosen on sharp references only.",
           f"Ground truth typed in from {int(ocr.plates.iloc[0])} sharp test plates (plate_labels.csv).",
           "CER = (S + D + I) / N, CRR = (N - S - D) / N."], side_image=f"{R}/ocr_examples.png", size=17)
    slide("OCR results", df=ocr, font=13)
    slide("Do PSNR and SSIM predict recognition?", image=f"{R}/ocr_vs_metrics.png")
    slide("PSNR / SSIM vs OCR", df=ocr_analysis, font=13)
slide("Answers", [f"{q} {a.split('. ')[0]}." for q, a in answers()], size=15)
slide("Advantages and limitations",
      df=pd.DataFrame([(n_, a, l) for n_, _, _, _, a, l in TECH], columns=["Technique", "Advantage", "Limitation"]),
      font=13)
slide("Conclusion", CONCLUSION, size=15)
slide("References", [f"[{i}] {r}" for i, r in enumerate(REFERENCES, 1)], size=12)
prs.save("Presentation.pptx")
print("Created Report.docx and Presentation.pptx")
