# Grayscale License Plate Enhancement (LPBlur)
# Run:  python main.py --data data/LPBlur        (one folder, split 70% train / 10% validation / 20% test)
#   or: python main.py --train path/to/train --test path/to/test  (folders already split)
# Each folder must contain two subfolders: blur/ and sharp/ (same file names)
# plate_info.txt (image name, plate text) next to the folders is optional, used for readability
import argparse
import itertools
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

import methods as m

OUT = "results"
LOW_LIGHT = 80     # mean gray level below this = low light image
MIN_IMAGES = 500   # the project asks for at least 500 images
CASE_STEP = 0.01   # SSIM change vs the blurred input: > +0.01 improved, < -0.01 degraded, else limited

# name: (function, values to try on the TRAINING images)
TECHNIQUES = {
    "Hist. Equalization": (m.hist_equalization, {}),
    "CLAHE": (m.clahe, {"clip": [1.0, 2.0, 3.0], "grid": [4, 8]}),
    # 1.0 is left out on purpose: gamma = 1 returns the same image (no enhancement)
    "Gamma": (m.gamma_correction, {"gamma": [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.4]}),
    "Retinex": (m.retinex, {"sigma": [15, 30, 60]}),
    "Gaussian": (m.gaussian_filter, {"size": [3, 5]}),
    "Median": (m.median_filter, {"size": [3, 5]}),
    "Unsharp": (m.unsharp_masking, {"amount": [0.5, 1.0, 1.5], "sigma": [1.0, 2.0]}),
    "Wiener": (m.wiener_filter, {"length": [5, 9, 13], "angle": [0, 30, 60, 90, 120, 150],
                                 "k": [0.01, 0.05, 0.1, 0.2]}),
}
METRICS = ["MSE", "MAE", "PSNR", "SSIM", "Edge", "Contrast", "Sharpness", "Noise"]


def read_gray(path):
    # np.fromfile works with Chinese / Arabic file names on Windows
    color = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError("Cannot read image: " + path)
    return cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)   # Y = 0.299R + 0.587G + 0.114B


def read_plate_info(folder):
    # LPBlur keeps plate_info.txt next to train/ and test/  ->  {image name: plate text}
    for path in (os.path.join(folder, "plate_info.txt"),
                 os.path.join(os.path.dirname(os.path.abspath(folder)), "plate_info.txt")):
        if os.path.exists(path):
            info = {}
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.strip().split(",", 1)
                    if len(parts) == 2:
                        name = os.path.basename(parts[0].strip())
                        info[name] = info[os.path.splitext(name)[0]] = parts[1].strip()
            return info
    return {}


def pair_names(folder):
    blur_dir = os.path.join(folder, "blur")
    sharp_dir = os.path.join(folder, "sharp")
    for d in (blur_dir, sharp_dir):
        if not os.path.isdir(d):
            raise SystemExit("Folder not found: " + d)
    names = sorted(n for n in os.listdir(blur_dir)
                   if n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
                   and os.path.exists(os.path.join(sharp_dir, n)))
    if not names:
        raise SystemExit("No matching blur/sharp pairs in " + folder)
    return names


def split_names(folder, test_fraction=0.2, val_fraction=0.1):
    # fixed split of one folder into three parts that never overlap:
    #   train (choose parameters), validation (check the choice), test (final results only)
    names = pair_names(folder)
    random.Random(0).shuffle(names)
    n_test, n_val = int(len(names) * test_fraction), int(len(names) * val_fraction)
    return names[n_test + n_val:], names[n_test:n_test + n_val], names[:n_test]


def split_train(folder, val_fraction=0.125):
    # --train/--test given: keep a validation part aside from the training folder
    names = pair_names(folder)
    random.Random(0).shuffle(names)
    cut = int(len(names) * val_fraction)
    return names[cut:], names[:cut]


def load_pairs(folder, count, names=None):
    blur_dir = os.path.join(folder, "blur")
    sharp_dir = os.path.join(folder, "sharp")
    names = sorted(names) if names is not None else pair_names(folder)
    random.seed(1)   # same subset every run
    names = random.sample(names, min(count, len(names)))
    pairs = []
    for n in names:
        blur = read_gray(os.path.join(blur_dir, n))
        sharp = read_gray(os.path.join(sharp_dir, n))
        if sharp.shape != blur.shape:    # metrics need the same size
            sharp = cv2.resize(sharp, blur.shape[::-1], interpolation=cv2.INTER_AREA)
        pairs.append((n, blur, sharp))
    return pairs


def sharpness(img):
    # variance of the Laplacian: high = sharp edges, low = blurred
    return cv2.Laplacian(img, cv2.CV_64F).var()


def noise_sigma(img):
    # Immerkaer (1996) fast noise estimate: standard deviation of the noise in gray levels
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    h, w = img.shape
    response = cv2.filter2D(img.astype(np.float64), -1, kernel)[1:-1, 1:-1]
    return np.sqrt(np.pi / 2) * np.abs(response).sum() / (6 * (w - 2) * (h - 2))


def edges(x):  # Sobel gradient magnitude
    return np.hypot(cv2.Sobel(x, cv2.CV_64F, 1, 0), cv2.Sobel(x, cv2.CV_64F, 0, 1))


def evaluate(img, ref):
    diff = img.astype(np.float64) - ref.astype(np.float64)
    mse = np.mean(diff ** 2)
    psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-10))
    ssim = structural_similarity(ref, img, data_range=255)
    a, b = edges(img).ravel(), edges(ref).ravel()
    edge = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0
    return {"MSE": mse, "MAE": np.mean(np.abs(diff)), "PSNR": psnr, "SSIM": ssim, "Edge": edge,
            "Contrast": img.std(), "Sharpness": sharpness(img), "Noise": noise_sigma(img)}


def light_of(img):
    return "Low light" if img.mean() < LOW_LIGHT else "Normal light"


def mean_ssim(func, params, pairs):
    return np.mean([structural_similarity(s, func(b, **params), data_range=255) for _, b, s in pairs])


def tune(train, val):
    # grid search: every combination is scored on the TRAINING pairs (mean SSIM), the best is kept.
    # The VALIDATION pairs then check the choice: its score there and its rank among all
    # combinations. A choice that is also near the top on validation is not overfitted.
    best_params, rows = {}, []
    for name, (func, grid) in TECHNIQUES.items():
        options = [dict(zip(grid.keys(), v)) for v in itertools.product(*grid.values())]
        train_scores = [mean_ssim(func, o, train) for o in options]
        val_scores = [mean_ssim(func, o, val) for o in options]
        i = int(np.argmax(train_scores))
        rank = 1 + sum(v > val_scores[i] for v in val_scores)
        best_params[name] = options[i]
        rows.append({"method": name,
                     "parameters": ", ".join(f"{a}={b}" for a, b in options[i].items()) or "none",
                     "settings tried": len(options), "train SSIM": round(train_scores[i], 4),
                     "validation SSIM": round(val_scores[i], 4),
                     "validation rank": f"{rank} of {len(options)}"})
        print(f"  {name:20s} {options[i]}  train {train_scores[i]:.4f}  validation {val_scores[i]:.4f}"
              f"  (rank {rank} of {len(options)})")
    return best_params, pd.DataFrame(rows)


def case_of(gain):
    if gain > CASE_STEP:
        return "improved"
    return "degraded" if gain < -CASE_STEP else "limited"


def case_analysis(data):
    # every test image and technique: did SSIM go up, stay about the same, or go down?
    base = data[data.method == "Blurred input"].set_index("image")["SSIM"]
    d = data[data.method != "Blurred input"].copy()
    d["SSIM gain"] = d.SSIM - d.image.map(base)
    d["case"] = d["SSIM gain"].map(case_of)
    table = (pd.crosstab(d.method, d.case, normalize="index") * 100).reindex(
        columns=["improved", "limited", "degraded"], fill_value=0).round(1)
    table = table.reindex([m for m in TECHNIQUES]).reset_index()
    table.columns = ["method", "improved %", "limited %", "degraded %"]
    table["mean SSIM gain"] = table.method.map(d.groupby("method")["SSIM gain"].mean()).round(4)
    table.to_csv(f"{OUT}/cases.csv", index=False)
    return d


def case_figure(gains, test, params):
    # three real cases: the biggest improvement, a typical limited change, and the worst degradation
    lookup = {n: (b, s) for n, b, s in test}
    picks = [("Significant improvement", gains.loc[gains["SSIM gain"].idxmax()]),
             ("Limited improvement", gains[gains.method == "Gaussian"].sort_values("SSIM gain").iloc[
                 len(gains[gains.method == "Gaussian"]) // 2]),
             ("Degradation", gains.loc[gains["SSIM gain"].idxmin()])]
    fig, axes = plt.subplots(3, 3, figsize=(10, 4.4))
    for r, (label, row) in enumerate(picks):
        blur, sharp = lookup[row.image]
        out = TECHNIQUES[row.method][0](blur, **params[row.method])
        before = structural_similarity(sharp, blur, data_range=255)
        for c, (img, title) in enumerate([(blur, f"blurred  SSIM {before:.3f}"),
                                          (out, f"{row.method}  SSIM {row.SSIM:.3f} ({row['SSIM gain']:+.3f})"),
                                          (sharp, "sharp reference")]):
            axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_title(title, fontsize=8)
            axes[r, c].axis("off")
        axes[r, 0].text(-0.05, 0.5, label.replace(" ", "\n"), transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT}/cases.png", dpi=150)
    plt.close()


def apply_all(img, params):
    results = {"Blurred input": img}
    for name, (func, _) in TECHNIQUES.items():
        results[name] = func(img, **params[name])
    return results


def degradation_analysis(pairs):
    # Task 1: how blurred / dark / low contrast the inputs are compared with the references
    rows = []
    for name, blur, sharp in pairs:
        for kind, img in (("Blurred", blur), ("Sharp", sharp)):
            rows.append({"image": name, "light": light_of(blur), "image type": kind,
                         "Mean intensity": img.mean(), "Contrast (std)": img.std(),
                         "Sharpness": sharpness(img), "Noise": noise_sigma(img)})
    data = pd.DataFrame(rows)
    cols = ["Mean intensity", "Contrast (std)", "Sharpness", "Noise"]
    table = pd.concat([
        data.groupby("image type")[cols].mean().assign(light="All").reset_index(),
        data.groupby(["light", "image type"])[cols].mean().reset_index(),
    ])[["light", "image type"] + cols].round(2)
    table.to_csv(f"{OUT}/degradation.csv", index=False)

    # average intensity distribution of all images (blurred vs sharp, per light condition)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, light in zip(axes, ["Normal light", "Low light"]):
        chosen = [p for p in pairs if light_of(p[1]) == light]
        for idx, label, color in ((1, "Blurred", "tab:red"), (2, "Sharp", "tab:blue")):
            if chosen:
                hist = np.mean([np.bincount(p[idx].ravel(), minlength=256) / p[idx].size
                                for p in chosen], axis=0)
                ax.plot(hist, color=color, label=label)
        ax.set_title(f"{light} ({len(chosen)} images) - mean histogram")
        ax.set_xlabel("gray level")
        ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT}/intensity_distribution.png", dpi=150)
    plt.close()
    return table


def save_figures(pairs, params, plates, gains):
    examples = pairs[:10]
    colors = {"improved": "tab:green", "limited": "dimgray", "degraded": "tab:red"}
    # 1) comparison of 10 examples: blurred, all methods, sharp
    rows = []
    for name, blur, sharp in examples:
        images = apply_all(blur, params)
        images["Sharp reference"] = sharp
        rows.append(images)
        # full-size images of each example, for the report / presentation
        folder = os.path.join(OUT, "examples", os.path.splitext(name)[0])
        os.makedirs(folder, exist_ok=True)
        for title, img in images.items():
            cv2.imencode(".png", img)[1].tofile(os.path.join(folder, title.replace(".", "") + ".png"))
    titles = list(rows[0].keys())
    fig, axes = plt.subplots(len(rows), len(titles), squeeze=False,
                             figsize=(2.2 * len(titles), 1.3 * len(rows)))
    for r, images in enumerate(rows):
        name, sharp = examples[r][0], examples[r][2]
        for c, title in enumerate(titles):
            axes[r, c].imshow(images[title], cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for side in axes[r, c].spines.values():
                side.set_visible(False)
            if r == 0:
                axes[r, c].set_title(title, fontsize=9)
            if title == "Blurred input":   # SSIM under each image; colour = case vs the blurred input
                axes[r, c].set_xlabel(f"{structural_similarity(sharp, images[title], data_range=255):.3f}",
                                      fontsize=7, labelpad=1)
            elif title != "Sharp reference":
                g = gains[(gains.image == name) & (gains.method == title)].iloc[0]
                axes[r, c].set_xlabel(f"{g.SSIM:.3f} ({g['SSIM gain']:+.3f})", fontsize=7, labelpad=1,
                                      color=colors[g.case])
    plt.tight_layout()
    plt.savefig(f"{OUT}/comparison.png", dpi=150)
    plt.close()
    rows = []
    for i, (n, b, _) in enumerate(examples):
        g = gains[gains.image == n].set_index("method")
        top = g["SSIM gain"].idxmax()
        rows.append({"example": i + 1, "image": n, "light": light_of(b),
                     "plate text": plates.get(n, plates.get(os.path.splitext(n)[0], "")),
                     "best technique": top, "SSIM gain": round(g.loc[top, "SSIM gain"], 4),
                     "case": g.loc[top, "case"], "worst technique": g["SSIM gain"].idxmin(),
                     "worst gain": round(g["SSIM gain"].min(), 4)})
    pd.DataFrame(rows).to_csv(
        f"{OUT}/examples.csv", index=False, encoding="utf-8-sig")

    # 2) blurred vs sharp: images + histograms
    fig, axes = plt.subplots(3, 4, figsize=(14, 7))
    for r, (_, blur, sharp) in enumerate(pairs[:3]):
        for c, (img, title) in enumerate([(blur, "Blurred"), (sharp, "Sharp")]):
            axes[r, 2 * c].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r, 2 * c].set_title(title)
            axes[r, 2 * c].axis("off")
            axes[r, 2 * c + 1].hist(img.ravel(), bins=256, range=(0, 256))
            axes[r, 2 * c + 1].set_title(title + " histogram")
    plt.tight_layout()
    plt.savefig(f"{OUT}/histograms.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="one folder with blur/ and sharp/, split 70/10/20 train/validation/test")
    parser.add_argument("--train", help="used only to choose parameters")
    parser.add_argument("--test", help="used only for evaluation")
    parser.add_argument("--num", type=int, default=500, help="number of test images (at least 500)")
    parser.add_argument("--tune-num", type=int, default=50, help="number of training images")
    parser.add_argument("--val-num", type=int, default=50, help="number of validation images")
    args = parser.parse_args()
    if args.data:
        train_names, val_names, test_names = split_names(args.data)
        train_dir = test_dir = args.data
        print(f"Split {args.data}: {len(train_names)} training, {len(val_names)} validation, "
              f"{len(test_names)} test pairs")
    elif args.train and args.test:
        if os.path.abspath(args.train) == os.path.abspath(args.test):
            raise SystemExit("--train and --test must be different folders")
        train_dir, test_dir, test_names = args.train, args.test, None
        train_names, val_names = split_train(args.train)
    else:
        raise SystemExit("Give --data, or both --train and --test")
    os.makedirs(OUT, exist_ok=True)

    print("Choosing parameters on training images, checking them on validation images...")
    params, param_table = tune(load_pairs(train_dir, args.tune_num, train_names),
                               load_pairs(train_dir, args.val_num, val_names))
    param_table.to_csv(f"{OUT}/parameters.csv", index=False)

    print("Evaluating on test images...")
    test = load_pairs(test_dir, args.num, test_names)
    if len(test) < MIN_IMAGES:
        print(f"WARNING: only {len(test)} test pairs were used. The project asks for at least "
              f"{MIN_IMAGES}. Use --num {MIN_IMAGES} or more with a bigger test folder.")
    rows = []
    for name, blur, sharp in test:
        for method, img in apply_all(blur, params).items():
            rows.append({"image": name, "light": light_of(blur), "method": method,
                         **evaluate(img, sharp)})

    data = pd.DataFrame(rows)
    data.to_csv(f"{OUT}/all_images.csv", index=False, encoding="utf-8-sig")
    summary = data.groupby("method", sort=False)[METRICS].mean().round(4)
    summary.to_csv(f"{OUT}/summary.csv")
    data.groupby(["light", "method"], sort=False)[METRICS].mean().round(4).to_csv(f"{OUT}/by_light.csv")
    counts = data.drop_duplicates("image").light.value_counts()
    pd.DataFrame({"light": counts.index, "images": counts.values}).to_csv(f"{OUT}/counts.csv", index=False)

    print(degradation_analysis(test).to_string(index=False))
    gains = case_analysis(data)
    case_figure(gains, test, params)
    save_figures(test, params, read_plate_info(test_dir), gains)
    print(summary)
    print("Done. Now run: python report.py")


if __name__ == "__main__":
    main()
