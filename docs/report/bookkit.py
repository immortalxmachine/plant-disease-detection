"""
Minimal typesetting toolkit for the technical report.

WHY NOT MARKDOWN + PANDOC
-------------------------
The report needs running heads, chapter openers, figure numbering that is
consistent between the caption and the cross-reference, callout boxes, and
a table of contents carrying real page numbers. Markdown gives none of those
without a heavy toolchain. These ~150 lines of helpers give full control over
the printed page while keeping the content files readable as prose.

Rendering path:  content -> HTML (print CSS) -> Chrome headless -> PDF
                 -> reportlab overlay for folios -> pypdf for bookmarks.
"""
import base64, html, os, re

ASSETS = "results/report_assets"

_state = {"chapter": 0, "figure": 0, "table": 0, "toc": [], "figs": [], "tabs": []}
_out = []


def emit(s):
    _out.append(s)


def render():
    return "\n".join(_out)


def reset():
    _out.clear()
    _state.update({"chapter": 0, "figure": 0, "table": 0, "toc": [], "figs": [], "tabs": []})


# ── structure ────────────────────────────────────────────────────────────────

def part(number, title, blurb=""):
    slug = f"part-{number}"
    _state["toc"].append(("part", f"Part {number}", title, slug))
    emit(f'<section class="part-page" id="{slug}">'
         f'<div class="part-num">Part {number}</div>'
         f'<h1 class="part-title">{title}</h1>'
         f'<p class="part-blurb">{blurb}</p></section>')


def chapter(title, kicker="", blurb=""):
    _state["chapter"] += 1
    _state["figure"] = 0
    _state["table"] = 0
    n = _state["chapter"]
    slug = f"ch-{n}"
    _state["toc"].append(("chapter", str(n), title, slug))
    emit(f'<section class="chapter" id="{slug}" data-runhead="{html.escape(title)}">'
         f'<div class="ch-open">'
         f'<div class="ch-kicker">{kicker or "Chapter"}</div>'
         f'<div class="ch-num">{n}</div>'
         f'<h1 class="ch-title">{title}</h1>'
         + (f'<p class="ch-blurb">{blurb}</p>' if blurb else "")
         + '</div>')
    return n


def endchapter():
    emit("</section>")


def h2(title):
    n = _state["chapter"]
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] + f"-{n}"
    _state["toc"].append(("section", "", title, slug))
    emit(f'<h2 id="{slug}">{title}</h2>')


def h3(title):
    emit(f"<h3>{title}</h3>")


def h4(title):
    emit(f"<h4>{title}</h4>")


def p(text):
    emit(f"<p>{text}</p>")


def lead(text):
    emit(f'<p class="lead">{text}</p>')


def ul(items, tight=False):
    cls = ' class="tight"' if tight else ""
    emit(f"<ul{cls}>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>")


def ol(items):
    emit("<ol>" + "".join(f"<li>{i}</li>" for i in items) + "</ol>")


def dl(pairs):
    emit("<dl>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in pairs) + "</dl>")


def why(text, title="Why it is done this way"):
    """The rationale callout. Used after every non-obvious design decision."""
    emit(f'<div class="callout why"><div class="co-title">{title}</div><div>{text}</div></div>')


def note(text, title="Note"):
    emit(f'<div class="callout note"><div class="co-title">{title}</div><div>{text}</div></div>')


def caution(text, title="Caution"):
    emit(f'<div class="callout caution"><div class="co-title">{title}</div><div>{text}</div></div>')


def result(text, title="Result"):
    emit(f'<div class="callout result"><div class="co-title">{title}</div><div>{text}</div></div>')


def quote(text, attrib=""):
    emit(f'<blockquote>{text}' + (f"<cite>{attrib}</cite>" if attrib else "") + "</blockquote>")


def pagebreak():
    emit('<div class="pagebreak"></div>')


def keepblock(fn):
    emit('<div class="keep">')
    fn()
    emit("</div>")


# ── figures & tables ─────────────────────────────────────────────────────────

_MAXW = 1500          # nothing in an A4 column needs more than this
_CACHE = {}


def _b64(path):
    """
    Embed an image as a data URI, re-encoding it first.

    WHY: the report embeds 30 figures directly in the HTML so the PDF is a
    single self-contained file. At source resolution that produces a 30 MB+
    document, which is awkward to email. Downscaling to the width an A4 column
    can actually resolve, and choosing JPEG for photographic panels and
    optimised PNG for line art, cuts that by roughly two thirds with no visible
    loss at print size.
    """
    if path in _CACHE:
        return _CACHE[path]
    import io
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width > _MAXW:
            im = im.resize((_MAXW, round(im.height * _MAXW / im.width)), Image.LANCZOS)
        buf = io.BytesIO()
        # Line art (plots, diagrams) has few distinct colours and compresses far
        # better as PNG; photographic panels are the opposite.
        colours = im.getcolors(maxcolors=40000)
        if colours is None:
            im.save(buf, "JPEG", quality=84, optimize=True, progressive=True)
            mime = "jpeg"
        else:
            im.save(buf, "PNG", optimize=True)
            mime = "png"
    out = (mime, base64.b64encode(buf.getvalue()).decode())
    _CACHE[path] = out
    return out


def figure(asset, caption, why_text=None, width="100%", full=False):
    """asset: filename inside results/report_assets/ (without .png) or a full path."""
    _state["figure"] += 1
    ch = _state["chapter"]
    num = f"{ch}.{_state['figure']}"
    path = asset if os.path.sep in asset or asset.endswith(".png") else f"{ASSETS}/{asset}.png"
    if not os.path.exists(path):
        emit(f'<div class="callout caution">Missing asset: {html.escape(path)}</div>')
        return num
    _state["figs"].append((num, caption))
    cls = "figure full" if full else "figure"
    mime, data = _b64(path)
    emit(f'<figure class="{cls}">'
         f'<img src="data:image/{mime};base64,{data}" style="width:{width}">'
         f'<figcaption><span class="fignum">Figure {num}</span> {caption}</figcaption>'
         + (f'<div class="figwhy"><b>Reading this figure.</b> {why_text}</div>' if why_text else "")
         + "</figure>")
    return num


def table(headers, rows, caption="", note_text="", align=None, small=False):
    _state["table"] += 1
    ch = _state["chapter"]
    num = f"{ch}.{_state['table']}"
    _state["tabs"].append((num, caption))
    align = align or ["left"] + ["right"] * (len(headers) - 1)
    th = "".join(f'<th style="text-align:{a}">{h}</th>' for h, a in zip(headers, align))
    tr = ""
    for r in rows:
        if r is None:
            tr += '<tr class="rule"><td colspan="%d"></td></tr>' % len(headers)
            continue
        tr += "<tr>" + "".join(f'<td style="text-align:{a}">{c}</td>' for c, a in zip(r, align)) + "</tr>"
    emit(f'<div class="tablewrap{" small" if small else ""}">'
         + (f'<div class="tabcap"><span class="fignum">Table {num}</span> {caption}</div>' if caption else "")
         + f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"
         + (f'<div class="tabnote">{note_text}</div>' if note_text else "")
         + "</div>")
    return num


def code(text, lang="python", caption=""):
    esc = html.escape(text.strip("\n"))
    emit(f'<div class="codeblock">'
         + (f'<div class="codecap">{caption}</div>' if caption else "")
         + f'<pre class="lang-{lang}"><code>{esc}</code></pre></div>')


def kpi(items):
    """items: list of (value, label, sublabel)"""
    cells = "".join(
        f'<div class="kpi"><div class="kpi-v">{v}</div><div class="kpi-l">{l}</div>'
        f'<div class="kpi-s">{s}</div></div>' for v, l, s in items)
    emit(f'<div class="kpirow">{cells}</div>')


def state():
    return _state
