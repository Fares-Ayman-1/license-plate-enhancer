# Builds the report (Word) and the presentation (PowerPoint) from results/
# Run after main.py:  python report.py
import pandas as pd
from docx import Document
from docx.shared import Inches
from pptx import Presentation
from pptx.util import Inches as In, Pt

R = "results"
summary = pd.read_csv(f"{R}/summary.csv")
by_light = pd.read_csv(f"{R}/by_light.csv")
params = pd.read_csv(f"{R}/parameters.csv")
counts = pd.read_csv(f"{R}/counts.csv")
degradation = pd.read_csv(f"{R}/degradation.csv")
examples = pd.read_csv(f"{R}/examples.csv", keep_default_na=False, encoding="utf-8-sig")
total = int(counts.images.sum())
base = summary[summary.method == "Blurred input"].iloc[0]
methods = summary[summary.method != "Blurred input"]
ref = degradation[(degradation.light == "All") & (degradation["image type"] == "Sharp")].iloc[0]

INTRO = ("Automatic License Plate Recognition needs readable plate images. Motion blur, low "
         "illumination and low contrast make characters hard to read. This project applies "
         "classical grayscale enhancement and restoration techniques to the LPBlur dataset.")

STEPS = [
    f"Dataset: {total} test pairs from LPBlur, chosen randomly with a fixed seed.",
    "Grayscale: Y = 0.299R + 0.587G + 0.114B for both blurred and sharp images.",
    "Parameter tuning on training images only (highest mean SSIM). Tuning and test images never "
    "overlap (separate folders, or a fixed 80% / 20% split of the dataset by file name).",
    "Images are processed at their original size (350 x 150 pixels in the downloaded LPBlur release).",
    "Each technique is applied separately to the blurred test images.",
    "Evaluation against the sharp reference: MSE, MAE, PSNR, SSIM and edge correlation (Sobel). "
    "Sharpness (variance of the Laplacian) and Noise (Immerkaer estimate) describe the image itself.",
    f"Images with mean gray level below 80 are counted as low light.",
]

# name, how it works, advantage, limitation
TECH = [
    ("Histogram Equalization", "Spreads gray levels using the cumulative histogram.",
     "Automatic, strong global contrast.", "Can over-enhance and amplify noise; does not deblur."),
    ("CLAHE", "Equalizes small tiles and clips the histogram.",
     "Improves local contrast and dark regions.", "Depends on clip limit and tile size; does not deblur."),
    ("Gamma Correction", "Power law s = r^gamma.",
     "Simple control of brightness, useful for dark images.",
     "One curve for the whole image; does not deblur."),
    ("Retinex (SSR)", "log(image) - log(Gaussian estimate of the illumination).",
     "Removes uneven and low illumination, shows details in dark regions.",
     "Changes the gray levels (lower PSNR), can create halos; does not deblur."),
    ("Gaussian Filter", "Weighted average of neighbors.",
     "Reduces Gaussian noise.", "Smooths edges and adds blur."),
    ("Median Filter", "Replaces each pixel with the neighborhood median.",
     "Removes salt-and-pepper noise and keeps edges better than averaging.",
     "Can remove thin character strokes."),
    ("Unsharp Masking", "Adds the difference between the image and its smoothed copy.",
     "Makes character edges stronger.", "Amplifies noise, can create halos, cannot recover lost detail."),
    ("Wiener Filter", "Restoration in the frequency domain with a motion blur PSF.",
     "Models the blur and controls noise with K.",
     "Needs the blur length and angle; one fixed PSF cannot fit all images, so ringing may appear."),
]


def best(table, column, smallest=False):
    i = table[column].idxmin() if smallest else table[column].idxmax()
    return table.loc[i, "method"], table.loc[i, column]


def verdict(question, column, table=methods, reference=base, smallest=False):
    name, value = best(table, column, smallest)
    improved = value < reference[column] if smallest else value > reference[column]
    word = "lowest" if smallest else "highest"
    return (f"{question} {name} has the {word} {column} among the techniques "
            f"({value:.4f}), {'better' if improved else 'not better'} than the blurred input "
            f"({reference[column]:.4f}).")


def blur_vs_noise():
    # Only the sharpening / restoration techniques try to undo blur. Contrast methods also raise the
    # Laplacian "sharpness" because they stretch gray levels, so they are not counted here.
    deblur = methods[methods.method.isin(["Unsharp", "Wiener"])]
    parts = [f"{r.method}: sharpness {base.Sharpness:.0f} -> {r.Sharpness:.0f}, "
             f"noise {base.Noise:.2f} -> {r.Noise:.2f}, SSIM {r.SSIM:.4f}" for r in deblur.itertuples()]
    text = (f"Blur reduction without excessive noise (deblurring techniques; sharp reference: "
            f"sharpness {ref.Sharpness:.0f}, noise {ref.Noise:.2f}). " + "; ".join(parts) + ". ")
    sharper = deblur[deblur.Sharpness > base.Sharpness]
    if sharper.empty:
        return text + "Neither technique made the blurred images sharper."
    name, _ = best(sharper, "SSIM")
    noisiest, worst = best(methods, "Noise")
    return (text + f"{name} reduces blur while keeping the structure closest to the reference "
            f"(highest SSIM). Of all techniques, {noisiest} adds the most noise ({worst:.2f}).")


findings = [
    verdict("Character visibility (structure, SSIM):", "SSIM"),
    verdict("Overall closeness to the sharp image:", "PSNR"),
]
low = by_light[by_light.light == "Low light"].reset_index(drop=True)
if len(low) and (low.method == "Blurred input").any():
    findings.append(verdict("Low illumination (low-light images only):", "PSNR",
                            low[low.method != "Blurred input"],
                            low[low.method == "Blurred input"].iloc[0]))
else:
    findings.append("Low illumination: no low-light images were found in this subset.")
findings.append(blur_vs_noise())
findings.append(verdict("Edges and details (Sobel edge correlation):", "Edge"))

better = methods[(methods.PSNR > base.PSNR) & (methods.SSIM > base.SSIM)].method.tolist()
conclusion = (("Techniques that improved both PSNR and SSIM over the blurred input: "
               + ", ".join(better) + ". ") if better else
              "No technique improved both PSNR and SSIM over the blurred input. ")
conclusion += ("Contrast methods (histogram equalization, CLAHE, gamma, Retinex) change intensities "
               "but cannot undo motion blur, so they can lower PSNR even when the plate looks "
               "clearer. Sharpening and Wiener restoration make edges stronger but also raise "
               "noise. Looking sharper does not always mean being closer to the reference. "
               "In low-light pairs the sharp reference is also dark, so brightening methods "
               "(histogram equalization, CLAHE, gamma, Retinex) lose PSNR and SSIM even when they "
               "make a dark plate visible; the character readability table is needed to judge them. "
               "Deep-learning deblurring (such as LPDGAN) is a possible extension.")

# ---------------- Word report ----------------
doc = Document()
doc.add_heading("Grayscale License Plate Image Enhancement for Improved Character Recognition", 0)
doc.add_paragraph("Team members: ")


def table(df):
    t = doc.add_table(rows=1, cols=len(df.columns), style="Light Grid Accent 1")
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = f"{v:.4f}" if isinstance(v, float) else str(v)


doc.add_heading("1. Introduction", 1)
doc.add_paragraph(INTRO)
doc.add_heading("2. Methodology", 1)
for s in STEPS:
    doc.add_paragraph(s, style="List Number")
doc.add_heading("3. Implementation", 1)
doc.add_paragraph("Python with OpenCV, NumPy, scikit-image and Matplotlib. "
                  "Files: methods.py (techniques), main.py (experiments), report.py (documents), "
                  "gui.py (interactive demo).")
for name, how, _, _ in TECH:
    doc.add_paragraph(f"{name}: {how}", style="List Bullet")
doc.add_heading("Selected parameters (tuned on training images)", 2)
table(params)
doc.add_heading("4. Degradation analysis", 1)
doc.add_paragraph("Average properties of the test images. Blurred images have much lower sharpness "
                  "than their sharp references; low-light images have a low mean intensity and "
                  "low contrast.")
table(degradation)
doc.add_picture(f"{R}/intensity_distribution.png", width=Inches(6.3))
doc.add_picture(f"{R}/histograms.png", width=Inches(6))
doc.add_heading("5. Experimental results", 1)
table(counts)
doc.add_heading("Average over all test images", 2)
doc.add_paragraph("Lower is better for MSE and MAE; higher is better for PSNR, SSIM and Edge.")
table(summary)
doc.add_heading("By illumination", 2)
table(by_light)
doc.add_heading("Visual comparison (10 examples)", 2)
doc.add_picture(f"{R}/comparison.png", width=Inches(6.3))
doc.add_heading("6. Character readability", 1)
doc.add_paragraph("For each of the 10 examples, count the characters that can be read correctly "
                  "(the true plate text is given when plate_info.txt was found). Full-size images "
                  "are in results/examples/.")
table(examples)
names = ["Blurred input"] + list(methods.method) + ["Sharp reference"]
t = doc.add_table(rows=len(names) + 1, cols=2, style="Light Grid Accent 1")
t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Image", "Readable characters (total of 10 examples)"
for i, n in enumerate(names, 1):
    t.rows[i].cells[0].text = n
doc.add_heading("7. Discussion", 1)
for f in findings:
    doc.add_paragraph(f, style="List Bullet")
doc.add_heading("Advantages and limitations", 2)
table(pd.DataFrame([(n, a, l) for n, _, a, l in TECH], columns=["Technique", "Advantage", "Limitation"]))
doc.add_heading("8. Conclusion", 1)
doc.add_paragraph(conclusion)
doc.save("Report.docx")

# ---------------- Presentation ----------------
prs = Presentation()


def slide(title, lines=None, image=None, df=None, size=18):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(30)
    if lines:
        box = s.shapes.add_textbox(In(0.6), In(1.6), In(8.8), In(5.4)).text_frame
        box.word_wrap = True
        for i, line in enumerate(lines):
            p = box.paragraphs[0] if i == 0 else box.add_paragraph()
            p.text, p.font.size, p.space_after = "• " + line, Pt(size), Pt(6)
    if image:
        pic = s.shapes.add_picture(image, In(0.3), In(1.6), width=In(9.4))
        if pic.height > In(5.7):
            ratio = In(5.7) / pic.height
            pic.width, pic.height = int(pic.width * ratio), int(pic.height * ratio)
            pic.left = int((prs.slide_width - pic.width) / 2)
    if df is not None:
        t = s.shapes.add_table(len(df) + 1, len(df.columns), In(0.3), In(1.6), In(9.4), In(0.3)).table
        for r, row in enumerate([list(df.columns)] + df.values.tolist()):
            for c, v in enumerate(row):
                cell = t.cell(r, c)
                cell.text = (f"{v:.2f}" if abs(v) >= 100 else f"{v:.4f}") if isinstance(v, float) else str(v)
                cell.text_frame.paragraphs[0].font.size = Pt(11)


slide("License Plate Image Enhancement (LPBlur)", ["Grayscale image processing project", "Team members: "])
slide("Problem", [INTRO])
slide("Methodology", STEPS, size=16)
slide("Techniques", [f"{n}: {how}" for n, how, _, _ in TECH], size=15)
slide("Degradation analysis", df=degradation)
slide("Intensity distribution", image=f"{R}/intensity_distribution.png")
slide("Blurred vs sharp", image=f"{R}/histograms.png")
slide("Visual comparison", image=f"{R}/comparison.png")
slide("Results (all test images)", df=summary[["method", "MSE", "MAE", "PSNR", "SSIM", "Edge"]])
slide("Discussion", findings, size=13)
slide("Conclusion", [conclusion], size=16)
prs.save("Presentation.pptx")
print("Created Report.docx and Presentation.pptx")
