"""
Build the technical report.

PIPELINE
--------
  1. Assemble content modules into one HTML document (print CSS, embedded images).
  2. Render pass 1 with Chrome headless -> PDF, to discover where each chapter lands.
  3. Re-render pass 2 with real page numbers in the table of contents.
  4. Stamp every page with the author byline and a folio, using reportlab + pypdf.
  5. Write PDF bookmarks so the document is navigable in any reader.

The two-pass approach is what gives the contents list real page numbers. Adding
right-aligned numbers into existing dotted-leader rows does not change any row
height, so pagination is identical between the two passes.
"""
import os, re, sys, html, json, shutil, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # docs/report -> project root
sys.path[:0] = [HERE, os.path.join(ROOT, "src")]
os.chdir(ROOT)

import bookkit as bk
from bookkit import emit, render, reset, state

AUTHOR = "ADHITHYAA PARAMASIVAM"
TITLE = "Multimodal Plant Disease Detection"
OUT_PDF = os.path.join(ROOT, "docs", "Multimodal_Plant_Disease_Detection_Technical_Report.pdf")

R = json.load(open("results/report_assets/results.json"))
S = json.load(open("results/report_assets/stats_data.json"))

import content_a as A
import content_b as B
import content_c as C
import content_d as D
import content_e as E
import content_f as F
import content_g as G
import content_h as H


# ─────────────────────────────────────────────────────────────────────────────
def toc_html(pagemap=None):
    """pagemap: slug -> printed page number, or None on the first pass."""
    rows = []
    for kind, num, title, slug in state()["toc"]:
        pg = "" if pagemap is None else str(pagemap.get(slug, ""))
        if kind == "part":
            rows.append(f'<div class="toc-row toc-part"><span class="t">{num} &nbsp;&mdash;&nbsp; '
                        f'{title}</span><span class="dots"></span><span class="pg">{pg}</span></div>')
        elif kind == "chapter":
            rows.append(f'<div class="toc-row toc-chapter"><span class="t">'
                        f'<span class="toc-num">{num}</span>{title}</span>'
                        f'<span class="dots"></span><span class="pg">{pg}</span></div>')
        else:
            rows.append(f'<div class="toc-row toc-section"><span class="t">{title}</span>'
                        f'<span class="dots"></span><span class="pg">{pg}</span></div>')
    return '<section class="fm"><h1>Contents</h1><div class="toc">' + "".join(rows) + "</div></section>"


def listing_html(items, heading, label):
    rows = "".join(
        f'<div class="toc-row"><span class="t"><span class="toc-num">{n}</span>{cap}</span>'
        f'<span class="dots"></span><span class="pg"></span></div>'
        for n, cap in items)
    return f'<section class="fm"><h1>{heading}</h1><div class="toc listing">{rows}</div></section>'


def build_body():
    reset()
    A.cover(R)
    A.how_to_read()
    A.abstract(R)
    A.at_a_glance(R, S)
    body_start = len(bk._out)          # everything after front matter

    bk.part("I", "The Problem",
            "Why plant-disease diagnosis is a bottleneck for food security, what the six "
            "pathogens in this label set actually are, where the published work stops, and the "
            "task written down precisely enough to be tested.")
    A.ch_introduction(R, S)
    A.ch_biology()
    A.ch_related_work()
    A.ch_problem_statement()

    bk.part("II", "The Data",
            "The PlantifyDr corpus as it is actually used here, the environmental modality "
            "derived from plant-pathology literature, and the pipeline that turns 32,191 files "
            "into batched tensors without falling over.")
    B.ch_dataset(R, S)
    B.ch_environment(R, S)
    B.ch_pipeline(R, S)

    bk.part("III", "The Method",
            "Every layer, every hyperparameter and every training decision, each stated together "
            "with the failure it exists to prevent.")
    C.ch_architecture(R, S)
    C.ch_fusion_design()
    C.ch_training(R, S)

    bk.part("IV", "The Results",
            "What the trained model does on 4,829 images it has never seen &mdash; and, more "
            "importantly, what happens when the environmental signal it was built around is "
            "taken away from it.")
    D.ch_baseline(R, S)
    D.ch_headline(R, S)
    D.ch_errors(R, S)
    D.ch_calibration(R, S)
    D.ch_ablation(R, S)
    D.ch_significance(R, S)
    D.ch_representation(R, S)

    bk.part("V", "The Argument",
            "What this evidence licenses anyone to claim, every reason to doubt it, the numbers "
            "in the project's other documents reconciled against it, and what to do next.")
    E.ch_discussion(R, S)
    E.ch_threats(R, S)
    E.ch_reconcile(R, S)
    E.ch_future(R, S)

    bk.part("VI", "Reference",
            "The codebase file by file, the commands to reproduce every number, the full "
            "configuration surface, forty examination questions with answers, and the complete "
            "tables behind the figures.")
    F.ch_code_walkthrough(R, S)
    F.ch_reproduce(R, S)
    F.ch_config_reference(R, S)
    F.ch_viva(R, S)
    H.ch_design(R, S)
    F.ch_glossary()
    G.appendices(R, S)
    G.bibliography()

    front = "\n".join(bk._out[:body_start])
    body = "\n".join(bk._out[body_start:])
    return front, body


def assemble(front, body, pagemap=None):
    css = open(os.path.join(HERE, "style.css"), encoding="utf8").read()
    figs = listing_html(state()["figs"], "List of figures", "Figure")
    tabs = listing_html(state()["tabs"], "List of tables", "Table")
    return (f"<title>{html.escape(TITLE)}</title><style>{css}</style>"
            + front + toc_html(pagemap) + figs + tabs + body)


# ─────────────────────────────────────────────────────────────────────────────
def find_chrome():
    for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("chrome"), shutil.which("google-chrome"), shutil.which("chromium")]:
        if p and os.path.exists(p):
            return p
    raise RuntimeError("No Chrome/Edge binary found for PDF rendering.")


def render_pdf(html_text, out_pdf):
    src = os.path.join(tempfile.gettempdir(), "pddcnn_report.html")
    with open(src, "w", encoding="utf8") as f:
        f.write(html_text)
    if os.path.exists(out_pdf):
        os.remove(out_pdf)
    cmd = [find_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", "--run-all-compositor-stages-before-draw",
           "--virtual-time-budget=90000",
           f"--print-to-pdf={out_pdf}", "file:///" + src.replace("\\", "/")]
    subprocess.run(cmd, capture_output=True, timeout=600)
    if not os.path.exists(out_pdf):
        raise RuntimeError("Chrome did not produce a PDF")
    return out_pdf


def page_of_headings(pdf_path, targets):
    """Map each heading's plain text to the 1-based page it first appears on."""
    from pypdf import PdfReader
    rd = PdfReader(pdf_path)
    pages = []
    for pg in rd.pages:
        try:
            pages.append(re.sub(r"\s+", " ", pg.extract_text() or "").lower())
        except Exception:
            pages.append("")
    # The contents list repeats every heading verbatim, so a naive search finds
    # them all on the contents page. Skip past the front matter first: the
    # "List of tables" heading is the last thing before the body and is the one
    # heading that never appears inside the contents list.
    start = 0
    for i, pt in enumerate(pages):
        if "list of tables" in pt:
            start = i + 1
    # Part openers set letter-spacing on the kicker, so Chrome emits "p a r t i"
    # rather than "part i". Match those against a whitespace-stripped copy.
    tight = [re.sub(r"\s+", "", pt) for pt in pages]
    out, cursor = {}, start
    for slug, kind, num, text in targets:
        needle = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text))).lower().strip()
        probe = needle[:46]
        # A part title is short and generic ("The Data"), so it matches ordinary
        # prose on an earlier page. Require the part number on the same page.
        extra = re.sub(r"\s+", "", num).lower() if kind == "part" else None
        found = None
        for i in range(cursor, len(pages)):
            if probe and probe in pages[i] and (extra is None or extra in tight[i]):
                found = i + 1
                cursor = i
                break
        if found is None:
            for i in range(start, len(pages)):
                if probe and probe in pages[i] and (extra is None or extra in tight[i]):
                    found = i + 1
                    break
        if found:
            out[slug] = found
    return out, len(rd.pages)


def stamp(pdf_path, out_path):
    """Author byline + folio on every page; PDF bookmarks for every chapter."""
    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.colors import HexColor

    rd = PdfReader(pdf_path)
    n = len(rd.pages)
    overlay = os.path.join(tempfile.gettempdir(), "pddcnn_stamp.pdf")
    W, H = A4
    c = canvas.Canvas(overlay, pagesize=A4)
    ink, rule = HexColor("#5c6b63"), HexColor("#d8e0da")
    for i in range(n):
        if i == 0:                                  # never stamp the cover
            c.showPage()
            continue
        c.setStrokeColor(rule)
        c.setLineWidth(0.5)
        c.line(50, 40, W - 50, 40)
        c.setFillColor(ink)
        c.setFont("Helvetica", 6.6)
        c.drawString(50, 30, f"MULTIMODAL PLANT DISEASE DETECTION  \u00b7  by {AUTHOR}")
        c.setFont("Helvetica-Bold", 7.6)
        c.drawRightString(W - 50, 30, str(i + 1))
        c.showPage()
    c.save()

    st = PdfReader(overlay)
    w = PdfWriter()
    for i, pg in enumerate(rd.pages):
        try:
            pg.merge_page(st.pages[i])
        except Exception:
            pass
        w.add_page(pg)
    return w, n


def main():
    print("[1/5] assembling content ...")
    front, body = build_body()
    targets = [(slug, k, n, title) for k, n, title, slug in state()["toc"]]
    html1 = assemble(front, body, None)
    print(f"      {len(html1)/1e6:.1f} MB of HTML, {len(state()['toc'])} TOC entries, "
          f"{len(state()['figs'])} figures, {len(state()['tabs'])} tables")

    print("[2/5] pass 1 render (discovering page numbers) ...")
    tmp1 = os.path.join(tempfile.gettempdir(), "pddcnn_pass1.pdf")
    render_pdf(html1, tmp1)
    pagemap, npages = page_of_headings(tmp1, targets)
    print(f"      {npages} pages; located {len(pagemap)}/{len(targets)} headings")

    print("[3/5] pass 2 render (with contents page numbers) ...")
    html2 = assemble(front, body, pagemap)
    tmp2 = os.path.join(tempfile.gettempdir(), "pddcnn_pass2.pdf")
    render_pdf(html2, tmp2)

    print("[4/5] stamping byline and folios ...")
    writer, n = stamp(tmp2, OUT_PDF)

    print("[5/5] writing bookmarks ...")
    pagemap2, _ = page_of_headings(tmp2, targets)
    parent = None
    for kind, num, title, slug in state()["toc"]:
        pg = pagemap2.get(slug)
        if not pg:
            continue
        clean = html.unescape(re.sub(r"<[^>]+>", "", title))
        idx = min(pg - 1, n - 1)
        if kind == "part":
            parent = writer.add_outline_item(f"{num} — {clean}", idx)
        elif kind == "chapter":
            writer.add_outline_item(f"{num}. {clean}", idx, parent=parent)
    writer.add_metadata({"/Title": TITLE, "/Author": AUTHOR,
                         "/Subject": "Multimodal CNN + environmental MLP fusion for plant "
                                     "disease classification on the PlantifyDr corpus"})
    with open(OUT_PDF, "wb") as f:
        writer.write(f)
    print(f"\nDONE  {OUT_PDF}")
    print(f"      {n} pages, {os.path.getsize(OUT_PDF)/1e6:.1f} MB")
    return n


if __name__ == "__main__":
    main()
