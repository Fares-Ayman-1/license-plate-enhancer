# Grayscale License Plate Enhancement (LPBlur)
# Run:  python main.py --data data/LPBlur                       (one folder, split automatically)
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
METRICS = ["MSE", "MAE", "PSNR", "SSIM", "Edge", "Sharpness", "Noise"]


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


def split_names(folder, test_fraction=0.2):
    # fixed split of one folder: the training part (tuning) and the test part never overlap
    names = pair_names(folder)
    random.Random(0).shuffle(names)
    cut = int(len(names) * test_fraction)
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
            "Sharpness": sharpness(img), "Noise": noise_sigma(img)}


def light_of(img):
    return "Low light" if img.mean() < LOW_LIGHT else "Normal light"


def tune(pairs):
    best_params = {}
    for name, (func, grid) in TECHNIQUES.items():
        best_score, best = -1, {}
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid.keys(), values))
            score = np.mean([structural_similarity(s, func(b, **params), data_range=255)
                             for _, b, s in pairs])
            if score > best_score:
                best_score, best = score, params
        best_params[name] = best
        print(f"  {name:20s} {best}")
    return best_params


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


def save_figures(pairs, params, plates):
    examples = pairs[:10]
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
        for c, title in enumerate(titles):
            axes[r, c].imshow(images[title], cmap="gray", vmin=0, vmax=255)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUT}/comparison.png", dpi=150)
    plt.close()
    pd.DataFrame([{"example": i + 1, "image": n, "light": light_of(b),
                   "plate text": plates.get(n, plates.get(os.path.splitext(n)[0], ""))}
                  for i, (n, b, _) in enumerate(examples)]).to_csv(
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
    parser.add_argument("--data", help="one folder with blur/ and sharp/, split 80%% train / 20%% test")
    parser.add_argument("--train", help="used only to choose parameters")
    parser.add_argument("--test", help="used only for evaluation")
    parser.add_argument("--num", type=int, default=500, help="number of test images (at least 500)")
    parser.add_argument("--tune-num", type=int, default=50, help="number of training images")
    args = parser.parse_args()
    if args.data:
        train_names, test_names = split_names(args.data)
        train_dir = test_dir = args.data
        print(f"Split {args.data}: {len(train_names)} training pairs, {len(test_names)} test pairs")
    elif args.train and args.test:
        if os.path.abspath(args.train) == os.path.abspath(args.test):
            raise SystemExit("--train and --test must be different folders")
        train_dir, test_dir, train_names, test_names = args.train, args.test, None, None
    else:
        raise SystemExit("Give --data, or both --train and --test")
    os.makedirs(OUT, exist_ok=True)

    print("Choosing parameters on training images...")
    params = tune(load_pairs(train_dir, args.tune_num, train_names))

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
    pd.DataFrame([{"method": k, "parameters": ", ".join(f"{a}={b}" for a, b in v.items()) or "none"}
                  for k, v in params.items()]).to_csv(f"{OUT}/parameters.csv", index=False)
    counts = data.drop_duplicates("image").light.value_counts()
    pd.DataFrame({"light": counts.index, "images": counts.values}).to_csv(f"{OUT}/counts.csv", index=False)

    print(degradation_analysis(test).to_string(index=False))
    save_figures(test, params, read_plate_info(test_dir))
    print(summary)
    print("Done. Now run: python report.py")


if __name__ == "__main__":
    main()
