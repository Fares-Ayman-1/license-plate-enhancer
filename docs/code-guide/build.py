# Builds docs/code-guide/index.html: an Arabic, line-by-line walkthrough of the project's code.
# The code shown is read from the real files, the Arabic notes from notes/*.json
# (check them first with check_notes.py). Run from anywhere:  python docs/code-guide/build.py
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# file -> notes files (in order) and a one-line role shown in the overview
FILES = [
    ("methods.py", ["methods.json"], "التقنيات الثماني لتحسين الصورة"),
    ("main.py", ["main.json"], "خط التجربة: القراءة والتقسيم والضبط والتقييم والنتائج"),
    ("ocr.py", ["ocr.json"], "الإضافة الاختيارية: قراءة اللوحات بـ OCR قبل التحسين وبعده"),
    ("report.py", ["report.json"], "بناء التقرير Word والعرض PowerPoint من النتائج"),
    ("gui.py", ["gui_1.json", "gui_2.json", "gui_3.json"], "الواجهة الرسومية بتصميم Quantro والثيمين"),
    ("docs/explainer/build.py", ["explainer_build.json"], "بناء صفحة الشرح التفاعلية من القالب"),
]

TOKEN = re.compile(r"(?P<com>#[^\n]*)|(?P<str>[rfbu]{0,2}\"[^\"\n]*\"|[rfbu]{0,2}'[^'\n]*')"
                   r"|(?P<kw>\b(?:def|class|return|for|in|if|else|elif|import|from|as|while|with|not|and"
                   r"|or|is|None|True|False|lambda|try|except|finally|raise|yield|global|pass|break|continue)\b)"
                   r"|(?P<num>\b\d+\.?\d*(?:e-?\d+)?\b)")


def highlight(code):
    out, last = [], 0
    for m in TOKEN.finditer(code):
        out.append(html.escape(code[last:m.start()]))
        out.append(f'<span class="{m.lastgroup}">{html.escape(m.group())}</span>')
        last = m.end()
    out.append(html.escape(code[last:]))
    return "".join(out)


def arabic(text):
    """Escape, turn `code` into <code>, keep paragraph breaks."""
    parts = []
    for para in str(text).strip().split("\n\n"):
        chunks = re.split(r"`([^`]*)`", html.escape(para.strip()))
        para_html = "".join(f'<code dir="ltr">{c}</code>' if i % 2 else c for i, c in enumerate(chunks))
        parts.append(para_html.replace("\n", "<br>"))
    return parts


def slug(path):
    return re.sub(r"[^a-z0-9]+", "-", path.lower()).strip("-")


def render_file(path, notes_files, role):
    src = (ROOT / path).read_text(encoding="utf-8").splitlines()
    data = [json.loads((HERE / "notes" / n).read_text(encoding="utf-8")) for n in notes_files]
    blocks = [b for d in data for b in d["blocks"]]
    intro = next((d["intro"] for d in data if d.get("intro")), "")
    fid = slug(path)
    out = [f'<section class="file" id="{fid}">',
           f'<header class="fhead"><p class="eyebrow">ملف</p><h2 dir="ltr">{html.escape(path)}</h2>'
           f'<p class="role">{html.escape(role)} · <span dir="ltr">{len(src)}</span> سطر · '
           f'<span dir="ltr">{len(blocks)}</span> كتلة</p></header>']
    out += [f"<p class='intro'>{p}</p>" for p in arabic(intro)]
    out.append('<details class="toc"><summary>فهرس الكتل في هذا الملف</summary><ol>')
    for b in blocks:
        out.append(f'<li><a href="#{fid}-{b["start"]}">{html.escape(b["title"])}</a>'
                   f' <span class="rng" dir="ltr">{b["start"]}–{b["end"]}</span></li>')
    out.append("</ol></details>")
    for b in blocks:
        out.append(f'<article class="block" id="{fid}-{b["start"]}">')
        out.append(f'<div class="bhead"><h3>{html.escape(b["title"])}</h3>'
                   f'<span class="rng" dir="ltr">{html.escape(path)} : {b["start"]}–{b["end"]}</span></div>')
        out += [f"<p class='summary'>{p}</p>" for p in arabic(b["summary"])]
        out.append('<div class="rows">')
        for n in sorted(b["lines"], key=lambda n: (n["from"], n["to"])):
            code = "\n".join(
                f'<span class="ln">{i}</span>{highlight(src[i - 1]) or " "}' for i in range(n["from"], n["to"] + 1))
            label = str(n["from"]) if n["from"] == n["to"] else f'{n["from"]}–{n["to"]}'
            out.append('<div class="row">'
                       f'<pre class="code" dir="ltr"><code>{code}</code></pre>'
                       f'<div class="note"><span class="lab">سطر <b dir="ltr">{label}</b></span>'
                       + "".join(f"<p>{p}</p>" for p in arabic(n["text"])) + "</div></div>")
        out.append("</div></article>")
    out.append("</section>")
    return "\n".join(out), len(src), len(blocks), sum(len(b["lines"]) for b in blocks)


sections, cards = [], []
total_lines = total_notes = 0
for path, notes, role in FILES:
    if not all((HERE / "notes" / n).exists() for n in notes):
        print("skipped (notes missing):", path)
        continue
    body, n_lines, n_blocks, n_notes = render_file(path, notes, role)
    sections.append(body)
    total_lines += n_lines
    total_notes += n_notes
    cards.append(f'<a class="fcard" href="#{slug(path)}"><b dir="ltr">{html.escape(path)}</b>'
                 f'<span>{html.escape(role)}</span><em><span dir="ltr">{n_lines}</span> سطر · '
                 f'<span dir="ltr">{n_blocks}</span> كتلة · <span dir="ltr">{n_notes}</span> شرح</em></a>')

page = (HERE / "page_template.html").read_text(encoding="utf-8")
page = (page.replace("{{cards}}", "\n".join(cards))
            .replace("{{sections}}", "\n".join(sections))
            .replace("{{total_lines}}", f"{total_lines:,}")
            .replace("{{total_notes}}", f"{total_notes:,}")
            .replace("{{nav}}", "".join(f'<a href="#{slug(p)}" dir="ltr">{html.escape(p.replace("docs/", ""))}</a>'
                                        for p, _, _ in FILES)))
(HERE / "index.html").write_text(page, encoding="utf-8")
print(f"wrote {HERE / 'index.html'}: {total_lines} lines, {total_notes} notes, {len(page) / 1024:.0f} KB")
