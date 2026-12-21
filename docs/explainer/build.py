# Builds docs/explainer/index.html from template.html: the Python code shown on the page is read
# from methods.py / main.py and the numbers from results/*.csv, so the page never drifts from them.
# Run from the project folder:  python docs/explainer/build.py
import html
import inspect
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import main  # noqa: E402
import methods  # noqa: E402

R = ROOT / "results"
summary = pd.read_csv(R / "summary.csv")
by_light = pd.read_csv(R / "by_light.csv")
tuning = pd.read_csv(R / "parameters.csv")
params = dict(tuning[["method", "parameters"]].values)
degr = pd.read_csv(R / "degradation.csv")
counts = dict(pd.read_csv(R / "counts.csv").values)
cases = pd.read_csv(R / "cases.csv")
ocr = pd.read_csv(R / "ocr_summary.csv")
ocr_an = pd.read_csv(R / "ocr_analysis.csv").value.tolist()
for name in ("cases.png", "ocr_vs_metrics.png", "ocr_examples.png"):   # figures shown on the page
    shutil.copy(R / name, HERE / "img" / name)

TOKEN = re.compile(r"(?P<com>#[^\n]*)|(?P<str>[rfb]?\"[^\"\n]*\"|[rfb]?'[^'\n]*')"
                   r"|(?P<kw>\b(?:def|return|for|in|if|else|elif|import|from|as|while|with|not|and"
                   r"|or|is|None|True|False|lambda|max|min)\b)"
                   r"|(?P<num>\b\d+\.?\d*(?:e-?\d+)?\b)")


def highlight(code):
    out, last = [], 0
    for m in TOKEN.finditer(code):
        out.append(html.escape(code[last:m.start()]))
        out.append(f'<span class="{m.lastgroup}">{html.escape(m.group())}</span>')
        last = m.end()
    out.append(html.escape(code[last:]))
    return "".join(out)


def src(ref):
    module, name = ref.split(".")
    code = inspect.getsource(getattr({"methods": methods, "main": main}[module], name)).rstrip()
    return f'<pre class="code"><code>{highlight(code)}</code></pre>'


def grid(name):
    _, g = main.TECHNIQUES[name]
    if not g:
        return "nothing to tune"
    n = 1
    parts = []
    for k, vals in g.items():
        n *= len(vals)
        parts.append(f"{k} ∈ {{{', '.join(f'{v:g}' for v in vals)}}}")
    return " × ".join(parts) + f" ({n} combination{'s' if n > 1 else ''})"


def fmt(v, d):
    return f"{v:.{d}f}"


def results_bars():
    base = summary[summary.method == "Blurred input"].iloc[0]
    rows = summary[summary.method != "Blurred input"].copy()
    rows["dP"] = rows.PSNR - base.PSNR
    rows["dS"] = rows.SSIM - base.SSIM
    rows = rows.sort_values("dS", ascending=False)
    mp, ms = rows.dP.abs().max(), rows.dS.abs().max()

    def bar(d, m, text):
        w = max(abs(d) / m * 50, 0.6)
        side = "pos" if d > 0 else "neg"
        style = f"left:50%;width:{w:.2f}%" if d > 0 else f"right:50%;width:{w:.2f}%"
        return f'<div class="dbar"><span class="{side}" style="{style}"></span><b class="{side}">{text}</b></div>'

    out = [f'<div class="rrow rhead"><span>Technique</span><span>PSNR change, dB '
           f'(blurred {base.PSNR:.2f})</span><span>SSIM change (blurred {base.SSIM:.4f})</span></div>']
    for r in rows.itertuples():
        win = " win" if r.dP > 0 and r.dS > 0 else ""
        out.append(f'<div class="rrow{win}"><span>{html.escape(r.method)}</span>'
                   f'{bar(r.dP, mp, f"{r.dP:+.2f} → {r.PSNR:.2f}")}'
                   f'{bar(r.dS, ms, f"{r.dS:+.4f} → {r.SSIM:.4f}")}</div>')
    return "\n".join(out)


def light_table():
    head = ("<tr><th>Technique</th><th>Normal PSNR</th><th>Normal SSIM</th>"
            "<th>Low-light PSNR</th><th>Low-light SSIM</th></tr>")
    body = []
    for name in summary.method:
        n = by_light[(by_light.light == "Normal light") & (by_light.method == name)].iloc[0]
        lo = by_light[(by_light.light == "Low light") & (by_light.method == name)].iloc[0]
        body.append(f"<tr><td>{html.escape(name)}</td><td>{n.PSNR:.2f}</td><td>{n.SSIM:.4f}</td>"
                    f"<td>{lo.PSNR:.2f}</td><td>{lo.SSIM:.4f}</td></tr>")
    return f'<table class="num"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def degradation_bars():
    a = degr[degr.light == "All"].set_index("image type")
    out = []
    for col, note in (("Sharpness", "variance of the Laplacian"), ("Contrast (std)", "standard deviation"),
                      ("Mean intensity", "gray level 0–255"), ("Noise", "Immerkær σ")):
        b, s = a.loc["Blurred", col], a.loc["Sharp", col]
        m = max(b, s)
        out.append(f'<div class="drow"><div class="dlab"><b>{col}</b><span>{note}</span></div>'
                   f'<div class="dpair"><div><i style="width:{b / m * 100:.1f}%"></i><em>Blurred {b:g}</em></div>'
                   f'<div><i class="s" style="width:{s / m * 100:.1f}%"></i><em>Sharp {s:g}</em></div></div>'
                   f'<div class="dchg">{(b - s) / s * 100:+.0f}%</div></div>')
    return "\n".join(out)


def tuned_js():
    keys = {"CLAHE": "clahe", "Gamma": "gamma", "Retinex": "retinex", "Gaussian": "gauss",
            "Median": "median", "Unsharp": "unsharp", "Wiener": "wiener"}
    out = {}
    for name, key in keys.items():
        out[key] = {k: float(v) for k, v in (p.split("=") for p in params[name].split(", "))}
    return str(out).replace("'", '"')


def table(df, cols, digits):
    # a plain HTML table; digits[i] decimals for column i (None = text)
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = []
    for row in df[cols].itertuples(index=False):
        cells = [html.escape(str(v)) if d is None else f"{v:.{d}f}" for v, d in zip(row, digits)]
        body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return f'<table class="num"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


page = (HERE / "template.html").read_text(encoding="utf-8")
base = summary[summary.method == "Blurred input"].iloc[0]
values = {
    "results_bars": results_bars(),
    "light_table": light_table(),
    "degradation_bars": degradation_bars(),
    "tuned_js": tuned_js(),
    "n_low": str(counts["Low light"]), "n_normal": str(counts["Normal light"]),
    "val_table": table(tuning, ["method", "parameters", "train SSIM", "validation SSIM", "validation rank"],
                       [None, None, 4, 4, None]),
    "cases_table": table(cases, list(cases.columns), [None, 1, 1, 1, 4]),
    "ocr_table": table(ocr, ["method", "CER %", "CRR %", "plates read exactly %", "SSIM"], [None, 1, 1, 1, 3]),
    "ocr_plates": str(int(ocr.plates.iloc[0])),
    "rho_ssim": f"{ocr_an[0]:.2f}", "rho_psnr": f"{ocr_an[1]:.2f}", "rho_gain": f"{ocr_an[2]:.2f}",
}
for name in main.TECHNIQUES:
    values[f"grid:{name}"] = grid(name)
    values[f"tuned:{name}"] = params[name]


def fill(m):
    key = m.group(1)
    if key.startswith("src:"):
        return src(key[4:])
    if key.startswith("sum:"):                     # sum:Method:Column:decimals
        _, method, col, d = key.split(":")
        return fmt(summary[summary.method == method].iloc[0][col], int(d))
    if key.startswith("ocr:"):                     # ocr:Method:Column:decimals
        _, method, col, d = key.split(":")
        return fmt(ocr[ocr.method == method].iloc[0][col], int(d))
    if key.startswith("low:"):
        _, method, col, d = key.split(":")
        row = by_light[(by_light.light == "Low light") & (by_light.method == method)].iloc[0]
        return fmt(row[col], int(d))
    return values[key]


page = re.sub(r"\{\{([^}]+)\}\}", fill, page)
(HERE / "index.html").write_text(page, encoding="utf-8")
print("wrote", HERE / "index.html", f"{len(page) / 1024:.0f} KB")
