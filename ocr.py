# Bonus: OCR before and after enhancement (EasyOCR)
# Run after main.py:  python ocr.py        (needs: pip install easyocr; models download on first run)
#
# Ground truth: plate_labels.csv. LPBlur has no plate text, so the text of 97 test plates was typed in
# by reading their SHARP reference images (3 of the first 100 test plates were unreadable and left out).
# Only the letters and digits are compared (e.g. "EL8G05" for 苏E·L8G05): the Chinese province
# character is cropped away because the English OCR model cannot read it.
#
# CER = (substitutions + deletions + insertions) / characters   lower is better
# CRR = (characters - substitutions - deletions) / characters    higher is better
import ast
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import main as M

OUT = M.OUT
ALLOWED = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"   # Chinese plates never use I or O
CROP = 0.14   # left part of the image holding the province character
# CROP and the decoder were chosen on the SHARP references only, so they favour no technique


def edit_ops(pred, true):
    # Levenshtein alignment -> (substitutions, deletions, insertions)
    n, m = len(true), len(pred)
    d = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]   # (cost, S, D, I)
    for i in range(1, n + 1):
        d[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        d[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c, s, dl, ins = d[i - 1][j - 1]
            same = true[i - 1] == pred[j - 1]
            options = [(c + (not same), s + (not same), dl, ins)]
            c, s, dl, ins = d[i - 1][j]
            options.append((c + 1, s, dl + 1, ins))
            c, s, dl, ins = d[i][j - 1]
            options.append((c + 1, s, dl, ins + 1))
            d[i][j] = min(options)
    return d[n][m][1:]


def read_plate(reader, img):
    w = img.shape[1]
    x = img[:, int(w * CROP):]
    h, w = x.shape
    text = reader.recognize(x, horizontal_list=[[0, w, 0, h]], free_list=[], allowlist=ALLOWED,
                            detail=0, decoder="beamsearch")
    return "".join(text).replace(" ", "")


def load_params():
    table = pd.read_csv(f"{OUT}/parameters.csv")
    params = {}
    for row in table.itertuples():
        params[row.method] = {} if row.parameters == "none" else {
            k: ast.literal_eval(v) for k, v in (p.split("=") for p in row.parameters.split(", "))}
    return params


def main():
    import easyocr
    labels = pd.read_csv("plate_labels.csv")
    params = load_params()
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)
    data_dir = "data/LPBlur"
    rows = []
    for k, (name, true) in enumerate(zip(labels.image, labels.plate), 1):
        blur = M.read_gray(os.path.join(data_dir, "blur", name))
        sharp = M.read_gray(os.path.join(data_dir, "sharp", name))
        images = M.apply_all(blur, params)
        images["Sharp reference"] = sharp
        for method, img in images.items():
            pred = read_plate(reader, img)
            s, dl, ins = edit_ops(pred, true)
            q = M.evaluate(img, sharp)
            rows.append({"image": name, "light": M.light_of(blur), "method": method, "true": true,
                         "OCR": pred, "chars": len(true), "S": s, "D": dl, "I": ins,
                         "exact": pred == true, "SSIM": q["SSIM"], "PSNR": q["PSNR"]})
        if k % 20 == 0:
            print(f"  {k} / {len(labels)} plates")
    data = pd.DataFrame(rows)
    data["CER"] = (data.S + data.D + data.I) / data.chars
    data.loc[data.method == "Sharp reference", "PSNR"] = np.nan   # identical to itself: PSNR is infinite
    data.to_csv(f"{OUT}/ocr_all.csv", index=False, encoding="utf-8-sig")

    order = list(images)
    g = data.groupby("method", sort=False)
    summary = pd.DataFrame({
        "plates": g.size(),
        "CER %": 100 * (g.S.sum() + g.D.sum() + g.I.sum()) / g.chars.sum(),
        "CRR %": 100 * (g.chars.sum() - g.S.sum() - g.D.sum()) / g.chars.sum(),
        "plates read exactly %": 100 * g.exact.mean(),
        "SSIM": g.SSIM.mean(), "PSNR": g.PSNR.mean()}).reindex(order).round(2).reset_index()
    summary.to_csv(f"{OUT}/ocr_summary.csv", index=False)
    by_light = (data.groupby(["light", "method"], sort=False)
                .apply(lambda t: pd.Series({"plates": len(t),
                                            "CER %": 100 * (t.S + t.D + t.I).sum() / t.chars.sum(),
                                            "CRR %": 100 * (t.chars - t.S - t.D).sum() / t.chars.sum()}),
                       include_groups=False).round(2).reset_index())
    by_light.to_csv(f"{OUT}/ocr_by_light.csv", index=False)

    # Advanced analysis: do PSNR / SSIM gains go with OCR gains?
    techniques = data[~data.method.isin(["Blurred input", "Sharp reference"])].copy()
    base = data[data.method == "Blurred input"].set_index("image")
    techniques["SSIM gain"] = techniques.SSIM - techniques.image.map(base.SSIM)
    techniques["PSNR gain"] = techniques.PSNR - techniques.image.map(base.PSNR)
    techniques["CER change"] = techniques.CER - techniques.image.map(base.CER)
    methods = summary[~summary.method.isin(["Blurred input", "Sharp reference"])]
    rank = lambda a, b: a.rank().corr(b.rank())   # Spearman correlation
    up = techniques["SSIM gain"] > 0
    better = techniques["CER change"] < 0
    worse = techniques["CER change"] > 0
    analysis = pd.DataFrame([
        ("Spearman: mean SSIM vs CRR over the 8 techniques", rank(methods.SSIM, methods["CRR %"])),
        ("Spearman: mean PSNR vs CRR over the 8 techniques", rank(methods.PSNR, methods["CRR %"])),
        ("Spearman: SSIM gain vs CER change, per image", rank(techniques["SSIM gain"], techniques["CER change"])),
        ("Spearman: PSNR gain vs CER change, per image", rank(techniques["PSNR gain"], techniques["CER change"])),
        ("Image-technique pairs where SSIM rose", up.mean() * 100),
        ("  ... and OCR got better (CER fell) %", (up & better).sum() / max(up.sum(), 1) * 100),
        ("  ... and OCR got worse (CER rose) %", (up & worse).sum() / max(up.sum(), 1) * 100),
        ("Image-technique pairs where SSIM fell", (~up).mean() * 100),
        ("  ... but OCR got better (CER fell) %", (~up & better).sum() / max((~up).sum(), 1) * 100),
    ], columns=["measure", "value"]).round(3)
    analysis.to_csv(f"{OUT}/ocr_analysis.csv", index=False)

    # figure 1: CRR of every technique (bars) and mean SSIM against CRR (scatter)
    tech = summary[summary.method != "Sharp reference"]
    sharp_crr = summary.loc[summary.method == "Sharp reference", "CRR %"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    colours = ["black" if m == "Blurred input" else "tab:blue" for m in tech.method]
    ax.barh(tech.method[::-1], tech["CRR %"][::-1], color=colours[::-1])
    for i, v in enumerate(tech["CRR %"][::-1]):
        ax.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=8)
    ax.set_xlabel(f"character recognition rate CRR % (sharp references: {sharp_crr:.1f}%)")
    ax = axes[1]
    ax.scatter(tech.SSIM, tech["CRR %"], color=colours)
    order_ = tech.sort_values("CRR %")
    ys = np.linspace(order_["CRR %"].min(), order_["CRR %"].max(), len(order_))
    for y, r in zip(ys, order_.itertuples()):   # labels in a column on the right, joined by thin lines
        ax.annotate(r.method, (r.SSIM, r[order_.columns.get_loc("CRR %") + 1]), xytext=(0.75, y),
                    textcoords="data", fontsize=7, va="center",
                    arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5))
    ax.set_xlim(0.35, 0.85)
    ax.set_xlabel("mean SSIM (vs sharp reference)")
    ax.set_ylabel("CRR %")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/ocr_vs_metrics.png", dpi=150)
    plt.close()

    # figure 2: OCR output on 4 plates
    show = ["Blurred input", "Gamma", "CLAHE", "Unsharp", "Wiener", "Sharp reference"]
    names = labels.image[:4]
    fig, axes = plt.subplots(len(names), len(show), figsize=(2.3 * len(show), 1.45 * len(names)))
    for r, name in enumerate(names):
        blur = M.read_gray(os.path.join(data_dir, "blur", name))
        sharp = M.read_gray(os.path.join(data_dir, "sharp", name))
        images = M.apply_all(blur, params)
        images["Sharp reference"] = sharp
        for c, method in enumerate(show):
            row = data[(data.image == name) & (data.method == method)].iloc[0]
            axes[r, c].imshow(images[method], cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].set_xlabel(f"'{row.OCR}'  CER {row.CER:.2f}", fontsize=7, labelpad=1,
                                  color="tab:green" if row.exact else "black")
            if r == 0:
                axes[r, c].set_title(method, fontsize=9)
        axes[r, 0].set_ylabel(labels.plate[r], fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT}/ocr_examples.png", dpi=150)
    plt.close()

    print(summary.to_string(index=False))
    print(analysis.to_string(index=False))


if __name__ == "__main__":
    main()
