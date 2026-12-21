"""Two-page study guide for the licence-plate project: the course topics it uses and how to defend the results.
Numbers are read from results/*.csv. Run: python guidegen.py, then the notes skill's measure/render."""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path.home() / '.claude/skills/notes/scripts'))
from notes_lib import *  # noqa: E402,F403

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / 'results'
S = pd.read_csv(RES / 'summary.csv').set_index('method')
L = pd.read_csv(RES / 'by_light.csv').set_index(['light', 'method'])
D = pd.read_csv(RES / 'degradation.csv').set_index(['light', 'image type'])
P = pd.read_csv(RES / 'parameters.csv').set_index('method')['parameters']
N = pd.read_csv(RES / 'counts.csv').set_index('light')['images']
KATEX = Path('D:/University/quantro-learn/node_modules/katex/dist')

SB = '<span class="src">Sections book</span>'
LB = '<span class="src">Lectures book</span>'
LEG = ('<b>Formula</b> in the cream box · <b>Example</b> in green = your own result · <b>✓</b> what to say · '
       '<span class="src">Sections book</span> / <span class="src">Lectures book</span> = page in F:\\uni\\Books · L1–L10 = lecture video')
CSS = '''
.f { font-size: 8.4pt; padding: 3px 2px; }
.f .katex, .ex .katex, td .katex { font-size: 1em; }
.f .katex-display { margin: 1px 0; }
.src { display: inline-block; border: 1px solid #d0d5dd; border-radius: 3px; padding: 0 3px; font-size: 6.4pt; font-weight: 400;
       color: #6b7280; background: #fff; margin: 0 2px; vertical-align: 1px; }
.where { font-size: 7pt; color: #475467; margin: 2px 0 1px; }
.qa p { margin: 0 0 2px; }
table.small { font-size: 6.4pt; } table.small td, table.small th { padding: 1px 2px; }
.qa b.q { color: #1e2a4a; }
'''


def m(t):
    return rf'\({t}\)'


def fm(*t):
    return '<div class="f">' + ''.join(rf'\[{x}\]' for x in t) + '</div>'


def ex(b):
    return f'<div class="ex">{b}</div>'


def trap(b):
    return f'<div class="trap">{b}</div>'


def where(*parts):
    return '<div class="where"><b>Study:</b> ' + ' · '.join(parts) + '</div>'


def table(rows, head=True, cls=''):
    out = [f'<table class="{cls}">']
    for i, r in enumerate(rows):
        tag = 'th' if head and i == 0 else 'td'
        out.append('<tr>' + ''.join(f'<{tag}>{x}</{tag}>' for x in r) + '</tr>')
    return ''.join(out) + '</table>'


def s(meth, col, d=3, light=None):
    v = (L.loc[(light, meth), col] if light else S.loc[meth, col])
    return f'{v:.{d}f}'


METH = ['Blurred input', 'Hist. Equalization', 'CLAHE', 'Gamma', 'Retinex', 'Gaussian', 'Median', 'Unsharp', 'Wiener']
SHORT = ['input', 'HE', 'CLAHE', 'Gamma', 'Retinex', 'Gauss', 'Median', 'Unsharp', 'Wiener']


# ---------------------------------------------------------------- figures
def img(path):
    import base64
    return ('<img style="width:100%;display:block;margin:2px 0" src="data:image/png;base64,'
            + base64.b64encode(Path(path).read_bytes()).decode() + '">')


PICKS = ['grab4954.jpg', 'grab9728.jpg']


def montage():
    import base64, io
    from PIL import Image, ImageDraw, ImageFont
    order = ['Blurred input', 'Hist Equalization', 'CLAHE', 'Gamma', 'Retinex',
             'Gaussian', 'Median', 'Unsharp', 'Wiener', 'Sharp reference']
    labels = ['blurred input', 'HE', 'CLAHE', 'Gamma', 'Retinex', 'Gaussian', 'Median', 'Unsharp', 'Wiener', 'sharp reference']
    ex_ = pd.read_csv(RES / 'examples.csv')
    picks = PICKS
    w, h, lab, gap = 245, 105, 22, 6
    font = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 15)
    out = Image.new('RGB', (5 * w + 4 * gap, 4 * (h + lab) + 3 * gap + 14), 'white')
    d = ImageDraw.Draw(out)
    for e, name in enumerate(picks):
        folder = RES / 'examples' / Path(name).stem
        for i, (m_, l_) in enumerate(zip(order, labels)):
            r, c = e * 2 + i // 5, i % 5
            x, y = c * (w + gap), r * (h + lab + gap) + (14 if e else 0)
            out.paste(Image.open(folder / f'{m_}.png').convert('RGB').resize((w, h), Image.LANCZOS), (x, y + lab))
            col = (21, 128, 61) if m_ == 'Sharp reference' else (30, 42, 74)
            d.text((x + 2, y + 2), l_ + ('   (normal light)' if i == 0 and e == 0 else '   (low light)' if i == 0 else ''), fill=col, font=font)
    buf = io.BytesIO()
    out.save(buf, 'JPEG', quality=88)
    return ('<img style="width:100%;display:block;margin:2px 0" src="data:image/jpeg;base64,'
            + base64.b64encode(buf.getvalue()).decode() + '">')



def fig_bars(col, lo, hi, ticks, title, fmt):
    ax = Ax(16, 12, 318, 40, (-.5, 8.5), (lo, hi))
    b = ax.frame() + ax.yt(ticks) + T(170, 7, title, NAVY, 'middle', True, 5.8)
    base = S.loc['Blurred input', col]
    b += f'<line x1="{ax.x}" y1="{ax.Y(base):.1f}" x2="{ax.x + ax.w}" y2="{ax.Y(base):.1f}" stroke="{GREY}" stroke-width=".6" stroke-dasharray="2 1.5"/>'
    for i, meth in enumerate(METH):
        v = S.loc[meth, col]
        c = GREY if i == 0 else GREEN if v >= base else RED
        x = ax.X(i)
        b += f'<rect x="{x - 12:.1f}" y="{ax.Y(v):.1f}" width="24" height="{ax.Y(lo) - ax.Y(v):.1f}" fill="{c}" opacity=".85"/>'
        b += T(x, ax.Y(v) - 1.8, fmt(v), c, 'middle', True, 5.2)
        b += T(x, ax.y + ax.h + 7, SHORT[i], '#475467', 'middle', fs=5.4)
    return svg(340, 62, b)


def fig_pipe():
    steps = [('LPBlur pairs', '#eef2ff', BLUE), ('gray: 0.299R+0.587G+0.114B', '#f2f4f7', GREY),
             ('split 70/10/20', '#f2f4f7', GREY), ('tune train, check val', '#fff7ed', ORANGE),
             ('8 methods · 500 test', '#e7f6ec', GREEN), ('PSNR · SSIM · MSE', '#e7f6ec', GREEN)]
    b, x = '', 4
    widths = [34, 66, 46, 52, 62, 44]
    for (lab, fill, st), w in zip(steps, widths):
        b += box(x, 6, w, 18, lab, fill, st, 4.9)
        if x + w < 330:
            b += arrow(x + w, 15, x + w + 6, 15)
        x += w + 6
    b += T(170, 33, 'test images are never used to choose parameters', ORANGE, 'middle', True, 5.3)
    return svg(340, 37, b)


# ---------------------------------------------------------------- page 1 left
L1 = sec(1, 'Your pipeline and Task 1', 'خطوات المشروع')
L1 += card(1, 1, 'The whole project in one line', 'المشروع في سطر',
           fig_pipe()
           + ex(f'Split gives 7,287 train / 1,040 validation / 2,081 test pairs. Tuned on 50 train, checked on 50 validation, tested on 500: {N["Normal light"]} normal light, '
                f'{N["Low light"]} low light (mean gray &lt; 80).'),
           'Same luminance formula for the blurred input and the sharp reference, as the PDF asks.')
L1 += card(1, 2, 'Grayscale conversion', 'التحويل إلى الرمادي',
           fm(r'Y=0.299R+0.587G+0.114B')
           + '<p>The eye is most sensitive to green, least to blue, so green gets the largest weight.</p>'
           + where(f'{SB} p. 3', f'{LB} p. 3', 'L1'),
           'Weights sum to 1, so white stays 255.')
L1 += card(1, 3, 'What the blur did (Task 1)', 'تحليل التدهور',
           table([['500 test pairs', 'mean', 'contrast σ', 'sharpness'],
                  ['blurred', f'{D.loc[("All", "Blurred"), "Mean intensity"]:.1f}', f'{D.loc[("All", "Blurred"), "Contrast (std)"]:.1f}',
                   f'<b>{D.loc[("All", "Blurred"), "Sharpness"]:.1f}</b>'],
                  ['sharp', f'{D.loc[("All", "Sharp"), "Mean intensity"]:.1f}', f'{D.loc[("All", "Sharp"), "Contrast (std)"]:.1f}',
                   f'<b>{D.loc[("All", "Sharp"), "Sharpness"]:.1f}</b>']])
           + '<p>Brightness and contrast barely change; <b>sharpness falls by more than half</b>. The problem is blur, not exposure.</p>'
           + img(RES / 'intensity_distribution.png')
           + where(f'{SB} p. 5 (reading histograms)', f'{LB} p. 5'),
           'Histograms of blurred and sharp nearly overlap: blur moves edges, not gray levels.')
L1 += sec(2, 'The techniques, from the course', 'التقنيات من المقرر')
L1 += card(2, 4, 'Histogram Equalization', 'معادلة المدرج التكراري',
           fm(r's_k=(L-1)\sum_{j\le k}p_r(r_j)')
           + '<p>Spreads the gray levels using the image’s own CDF. No parameters.</p>'
           + ex(f'SSIM {s("Blurred input", "SSIM")} → <b>{s("Hist. Equalization", "SSIM")}</b>, PSNR {s("Blurred input", "PSNR", 2)} → '
                f'<b>{s("Hist. Equalization", "PSNR", 2)}</b> dB: it changes the plate’s brightness everywhere.')
           + where(f'{SB} p. 5–6', f'{LB} p. 5–6', 'L2'),
           'Looks contrasty, scores worst with Retinex: it moves every gray level away from the reference.')
L1 += card(2, 5, 'CLAHE', 'CLAHE',
           '<p>Equalizes each tile of a grid separately, <b>clips</b> each tile’s histogram at a limit (stops noise being amplified), '
           f'then blends tiles. Tuned: <b>{P["CLAHE"]}</b>.</p>'
           + ex(f'SSIM {s("CLAHE", "SSIM")}, sharpness {s("Blurred input", "Sharpness", 1)} → {s("CLAHE", "Sharpness", 1)}.')
           + where(f'{SB} p. 9 (local equalization)', 'not explained in the lectures: learn it from your code'),
           'CLAHE = local HE + clip limit. Gentler than HE.')
L1 += card(2, 6, 'Gamma correction', 'تصحيح جاما',
           fm(r's=255\,(r/255)^{\gamma}')
           + f'<p>γ &lt; 1 brightens dark areas, γ &gt; 1 darkens. Tuned: <b>{P["Gamma"]}</b>. γ = 1 was left out of the grid: it returns the input unchanged.</p>'
           + where(f'{SB} p. 7', f'{LB} p. 5–6', 'L2'))

# ---------------------------------------------------------------- page 1 right
R1 = card(2, 7, 'Gaussian and median filters', 'المرشح الجاوسي والوسيط',
          f'<p>Gaussian: weighted average (linear). Median: sorts the window (non-linear), ignores lone spikes, keeps edges. '
            f'Both tuned to <b>size 5</b>.</p>'
          + where(f'{SB} p. 9–10', f'{LB} p. 7–8, 11–12', 'L3, L8'),
          'They remove noise, not blur. They don’t make plates sharper.')
R1 += card(2, 8, 'Unsharp masking', 'التقنيع غير الحاد',
           fm(r'g=f+k\,\big(f-f_{\text{blur}}\big)')
           + f'<p>Subtract a blurred copy to get the edges, add them back. Tuned: <b>{P["Unsharp"]}</b>. '
             'k &gt; 1 is high-boost filtering.</p>'
           + ex(f'Sharpness {s("Blurred input", "Sharpness", 1)} → <b>{s("Unsharp", "Sharpness", 1)}</b> with SSIM '
                f'{s("Unsharp", "SSIM")} (input {s("Blurred input", "SSIM")}).')
           + where(f'{LB} p. 7–8', f'{SB} p. 10 (Laplacian sharpening)', 'L3'),
           'It sharpens what is left; it cannot rebuild detail the blur removed.')
R1 += card(2, 9, 'Wiener filter and the PSF', 'مرشح فينر',
           fm(r'g=h\ast f+\eta\qquad \hat F=\frac{H^{*}}{|H|^2+K}\,G')
           + f'<p>h = motion-blur PSF, a line of length L at an angle. Inverse filtering (G/H) blows up noise where H ≈ 0; '
             f'K keeps the division safe. Tuned: <b>{P["Wiener"]}</b>.</p>'
           + ex(f'PSNR {s("Wiener", "PSNR", 2)} dB, below the input: real LPBlur blur is not one known straight motion.')
           + where(f'{LB} p. 11–12, 18', 'L7'),
           'Wiener = real restoration, but only as good as the guessed PSF.')
R1 += card(2, 10, 'Retinex (not in the course)', 'ريتنكس',
           fm(r'R=\log I-\log\big(G_\sigma * I\big)')
           + f'<p>Estimates the lighting with a large Gaussian blur and removes it. Tuned: <b>{P["Retinex"]}</b>.</p>'
           + f'<p>Worst PSNR ({s("Retinex", "PSNR", 2)} dB): it changes every brightness on purpose.</p>',
           'Named in the project PDF’s workflow; explain it from your code.')
R1 += card(2, 10, 'Tuned parameters', 'المعاملات المختارة',
           table([[k, P[k]] for k in ['CLAHE', 'Gamma', 'Retinex', 'Gaussian', 'Median', 'Unsharp', 'Wiener']], head=False, cls='nw'),
           'Grid search on mean SSIM: every combination tried (Wiener: 3 lengths × 6 angles × 4 K = 72).')
R1 += sec(3, 'The metrics', 'المقاييس')
R1 += card(3, 11, 'MSE, PSNR, SSIM (required)', 'المقاييس المطلوبة',
           fm(r'MSE=\frac{1}{MN}\sum(\hat f-f)^2\qquad PSNR=10\log_{10}\frac{255^2}{MSE}')
           + '<p><b>SSIM</b> compares local <b>luminance</b> (means), <b>contrast</b> (variances) and <b>structure</b> (covariance) '
             'in a sliding window; 1 = identical. Best match for readability: it looks at shapes, not just pixel errors.</p>'
           + where(f'{LB} p. 12, 18 (MSE, SNR)', 'SSIM is not in the course'),
           'Lower MSE, higher PSNR and SSIM = closer to the sharp plate.')
R1 += card(3, 12, 'Your extra metrics', 'مقاييس إضافية',
           table([['MAE', 'mean |f̂ − f|'],
                  ['Edge', 'correlation of Sobel maps (Sobel: SB p. 10)'],
                  ['Sharpness', 'variance of the Laplacian (SB p. 10)'],
                  ['Noise', 'Immerkær estimate of σ']], head=False),
           'Sharpness and Noise use only the output; the other five need the sharp reference.')

# ---------------------------------------------------------------- page 2 left
L2 = sec(4, 'Your results', 'النتائج')
L2 += card(4, 13, 'Scores on 500 test images', 'الدرجات',
           fig_bars('SSIM', .3, .7, [.4, .5, .6, .7], 'SSIM (dashed = blurred input; green = above it)', lambda v: f'{v:.3f}')
           + fig_bars('Sharpness', 0, 110, [0, 50, 100], 'Sharpness (variance of the Laplacian; sharp references: 15.9)', lambda v: f'{v:.1f}')
           + table([['', *SHORT],
                    ['PSNR', *[s(x, 'PSNR', 1) for x in METH]],
                    ['MSE', *[f'{S.loc[x, "MSE"]:.0f}' for x in METH]]], cls='nw small'),
           'Only Gaussian and median beat the input on SSIM, by 0.003.')
L2 += card(4, 14, 'Q1 · Character visibility', 'وضوح الحروف',
           ex(f'<b>Unsharp masking</b>: sharpness doubles ({s("Blurred input", "Sharpness", 1)} → {s("Unsharp", "Sharpness", 1)}) '
              f'while SSIM stays {s("Unsharp", "SSIM")}. CLAHE adds local contrast (SSIM {s("CLAHE", "SSIM")}).')
           + trap(f'HE and Retinex look the most contrasty but SSIM drops to about 0.4: they distort the plate.'))
L2 += card(4, 15, 'Q2 · Low illumination', 'الإضاءة المنخفضة',
           table([['Low light only', 'input', 'Gamma', 'CLAHE', 'HE', 'Retinex'],
                  ['SSIM', *[s(x, 'SSIM', light='Low light') for x in ('Blurred input', 'Gamma', 'CLAHE', 'Hist. Equalization', 'Retinex')]],
                  ['PSNR', *[s(x, 'PSNR', 1, light='Low light') for x in ('Blurred input', 'Gamma', 'CLAHE', 'Hist. Equalization', 'Retinex')]],
                  ['SSIM, normal light', *[s(x, 'SSIM', light='Normal light') for x in ('Blurred input', 'Gamma', 'CLAHE', 'Hist. Equalization', 'Retinex')]]])
           + ex('<b>Gamma</b> is the safest brightener: it lifts dark plates with the smallest loss.')
           + trap(f'Low-light images score <b>higher</b> than normal ones (PSNR {s("Blurred input", "PSNR", 1, "Low light")} vs '
                  f'{s("Blurred input", "PSNR", 1, "Normal light")}): dark pixels give small errors, not better pictures.'))

L2 += card(4, 16, 'Q3 · Less blur, little noise', 'تقليل التمويه',
          table([['', 'Sharpness', 'Noise', 'PSNR'],
                 *[[x, s(x, 'Sharpness', 1), s(x, 'Noise', 2), s(x, 'PSNR', 2)] for x in ('Blurred input', 'Unsharp', 'Wiener', 'CLAHE')]])
          + ex('<b>Unsharp masking</b>: the most sharpening for its noise, PSNR unchanged. Wiener second: a real deblur, but the PSF is a guess.'))
L2 += card(4, 17, 'Q4 · Edges and details', 'الحواف والتفاصيل',
           ex(f'<b>Gaussian and median</b>: best edge correlation ({s("Gaussian", "Edge")}, {s("Median", "Edge")}; input '
              f'{s("Blurred input", "Edge")}) and best SSIM. Median keeps edges by design; removing noise makes edge maps line up.'),
           )
L2 += card(4, 17, 'What it looks like', 'كيف تبدو النتائج',
           montage(),
           'Show these in the presentation: HE and Retinex flood the plate; Unsharp and CLAHE help; nothing reaches the sharp reference.')

L2 += card(4, 18, 'The conclusion to say', 'الخلاصة',
           '<p>No classical method truly restores the sharp plate: the best SSIM gain is <b>+0.003</b>. Motion blur removes information '
           'that point operations and small filters cannot bring back. HE and Retinex look better but score worse.</p>',
           'Pick by question: Unsharp for visibility, Gamma for low light, Gaussian/median for edges.')

# ---------------------------------------------------------------- page 2 right
R2 = ''
R2 += card(4, 18, 'Advantages and limitations', 'المزايا والعيوب',
           table([['Technique', 'Good at', 'Limitation'],
                  ['HE', 'global contrast, no parameters', 'over-stretches, boosts noise'],
                  ['CLAHE', 'local contrast, noise limited', 'tile artifacts; clip and grid to tune'],
                  ['Gamma', 'lifting dark plates', 'no sharpening; one global curve'],
                  ['Retinex', 'uneven lighting', 'changes all brightness, halos'],
                  ['Gaussian', 'Gaussian noise', 'adds blur'],
                  ['Median', 'impulse noise, edges kept', 'slower (sorting); no deblur'],
                  ['Unsharp', 'visible edges', 'amplifies noise, halos'],
                  ['Wiener', 'true deblurring', 'needs the right PSF and K']]),
           'This table is Deliverable 4 (discussion) in short.')
R2 += sec(5, 'Questions you may be asked', 'أسئلة متوقعة')
R2 += card(5, 19, 'Short answers', 'إجابات قصيرة',
           '<div class="qa">'
           + ''.join(f'<p><b class="q">{q}</b> {a}</p>' for q, a in [
               ('Why grayscale?', 'Required; characters are shape and contrast, not colour; one channel = simpler, faster.'),
               ('Why tune on train only?', 'Tuning on test would leak the answers. Grid search on 50 train pairs; 50 validation pairs confirm the choice (every choice ranks 1st there); test untouched.'),
               ('Why SSIM to tune?', 'It measures structure, closest to readability; PSNR only measures pixel error.'),
               ('Why does HE score worst?', 'It remaps every gray level, so every pixel differs from the reference.'),
               ('CLAHE vs HE?', 'Local tiles plus a clip limit, so less noise and no over-stretching.'),
               ('What is K in Wiener?', 'Noise-to-signal ratio: K = 0 is the inverse filter, larger K = safer, smoother.'),
               ('What is the PSF?', 'The blur kernel: here a line of length 5 at angle 0 (horizontal motion).'),
               ('PSNR or SSIM?', 'SSIM for readability; PSNR is required and easy to compare.'),
               ('Why does Wiener lose PSNR?', 'One fixed PSF for all plates; the real blur varies in length and direction.'),
               ('Why can’t you get the sharp plate back?', 'Blur averages neighbouring pixels: that information is gone.'),
               ('Why a validation set?', 'To check the train choice on unseen pairs before the test: a choice that also wins there is not overfitted.'),
               ('How was OCR ground truth made?', 'LPBlur has no plate text: 97 test plates were read from their sharp images (letters and digits only).'),
           ]) + '</div>')
O = pd.read_csv(RES / 'ocr_summary.csv').set_index('method')
OA = pd.read_csv(RES / 'ocr_analysis.csv').set_index('measure')['value']
R2 += card(5, 20, 'Bonus: OCR (CER, CRR)', 'التعرف على الحروف',
           fm(r'CER=\frac{S+D+I}{N}\qquad CRR=\frac{N-S-D}{N}')
           + table([['', 'input', 'HE', 'CLAHE', 'Gauss', 'Unsharp', 'sharp'],
                    ['CRR %', *[f"{O.loc[x, 'CRR %']:.1f}" for x in ('Blurred input', 'Hist. Equalization', 'CLAHE', 'Gaussian', 'Unsharp', 'Sharp reference')]]], cls='nw')
           + ex(f'EasyOCR on {int(O.plates.iloc[0])} hand-labelled test plates. <b>HE helps OCR most</b> but has almost the worst SSIM: '
                f'Spearman(SSIM, CRR) = {OA["Spearman: mean SSIM vs CRR over the 8 techniques"]:.2f}. Higher PSNR/SSIM ≠ better reading.'),
           'Blur removed the characters: no classical method brings OCR anywhere near the sharp plates.')
R2 += card(5, 20, 'Study it fast', 'ادرس بسرعة',
           table([['What', 'Where'],
                  ['Math + live demos', 'license-plate-explainer.vercel.app'],
                  ['Code, line by line, Arabic', 'claude.ai artifact “شرح كود المشروع”'],
                  ['Code to know', '<code>methods.py</code>; <code>evaluate</code>, <code>tune</code> in <code>main.py</code>']]))
R2 += card(5, '★', 'Numbers to know', 'أرقام يجب حفظها', table([
    ['Test images (normal / low)', '500 (277 / 223)'],
    ['Train pairs used to tune', '50'],
    ['Blurred → sharp sharpness', '6.9 → 15.9'],
    ['Best SSIM (Gaussian, median)', '0.665 vs 0.662'],
    ['Worst (Retinex, HE) SSIM', '0.389, 0.409'],
    ['Unsharp sharpness', '15.1'],
], head=False, cls='nw'))

out = HERE / 'guide.html'
sheet(str(out), series='IP', unit='Project', n=1, title='License Plate Enhancement', ar='دليل مذاكرة المشروع',
      sub='What to study for the project discussion · numbers from results/*.csv (500 LPBlur test images)',
      pages=[(L1, R1), (L2, R2)], notes=['', ''], legend=LEG, css=CSS)
doc = out.read_text(encoding='utf-8')
k = KATEX.as_uri()
doc = doc.replace('</head>', f'<link rel="stylesheet" href="{k}/katex.min.css"><script src="{k}/katex.min.js"></script>'
                             f'<script src="{k}/contrib/auto-render.min.js"></script></head>')
doc = doc.replace('</body>', r'''<script>renderMathInElement(document.body,{delimiters:[{left:'\\[',right:'\\]',display:true},
{left:'\\(',right:'\\)',display:false}],throwOnError:true});</script></body>''')
doc = doc.replace('Project 1 · License Plate Enhancement — all the rules', 'Project · License Plate Enhancement — what to study')
doc = doc.replace('>1 دليل مذاكرة المشروع</div>', '>دليل مذاكرة المشروع</div>')
count = iter(range(1, 99))
doc = re.sub(r'<span class="num">\d+</span>', lambda _: f'<span class="num">{next(count)}</span>', doc)
out.write_text(doc, encoding='utf-8')
