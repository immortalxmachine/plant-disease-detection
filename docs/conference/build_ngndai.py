# -*- coding: utf-8 -*-
"""Build the NGNDAI-2026 conference deck on top of the official template.

Content slides are created from the template's "Title and Content" layout, which
carries the conference header band, footer and slide number.
"""
import sys, io, os, copy
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig2")
TEMPLATE = os.path.join(HERE, "ngndai_template.pptx")
OUT = os.path.join(HERE, "NGNDAI-2026_Multimodal_Plant_Disease_Detection.pptx")

# ---------- palette (matches vstyle2) ----------
INK   = RGBColor(0x16, 0x23, 0x2E)
NAVY  = RGBColor(0x1F, 0x3F, 0x73)
STEEL = RGBColor(0xDC, 0xE4, 0xF0)
GREEN = RGBColor(0x2C, 0x6E, 0x49)
MOSS  = RGBColor(0xE4, 0xEF, 0xE7)
AMBER = RGBColor(0xC8, 0x86, 0x0D)
SAND  = RGBColor(0xFB, 0xF0, 0xDA)
RED   = RGBColor(0xC0, 0x39, 0x2B)
BLUSH = RGBColor(0xFB, 0xEB, 0xE9)
GREY  = RGBColor(0x5C, 0x68, 0x73)
LINE  = RGBColor(0xC8, 0xD0, 0xD8)
MIST  = RGBColor(0xEE, 0xF1, 0xF4)
PAPER = RGBColor(0xFF, 0xFF, 0xFF)

HEAD = "Cambria"
BODY = "Calibri"

# ---------- geometry: the band left free by the template header ----------
SW, SH = 13.3333, 7.5
M = 0.55
CW = SW - 2 * M              # 12.233
TOP = 1.82                   # first usable inch below the conference banner
BOTTOM = 6.94                # above the footer placeholders

prs = Presentation(TEMPLATE)
LAYOUT_CONTENT = prs.slide_masters[0].slide_layouts[1]   # carries the header band

RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def drop_slide(index):
    """Remove a slide and its package part cleanly."""
    lst = prs.slides._sldIdLst
    entries = list(lst)
    prs.part.drop_rel(entries[index].get(RID))
    lst.remove(entries[index])


# the template ships a sample content slide - remove it before we add our own,
# so the new slides do not collide with its part name
drop_slide(1)


# =================================================================
# primitives
# =================================================================
def _rgb(c):
    return c


def new_slide():
    s = prs.slides.add_slide(LAYOUT_CONTENT)
    # drop the inherited empty body placeholder - we position our own shapes
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx not in (None,) and ph.has_text_frame \
                and ph.placeholder_format.type is not None \
                and str(ph.placeholder_format.type) .startswith("OBJECT"):
            ph._element.getparent().remove(ph._element)
    return s


def txt(slide, x, y, w, h, text, size=12, bold=False, color=INK, font=BODY,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False, space=None,
        wrap=True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space:
            p.line_spacing = Pt(space)
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.name = font
        r.font.color.rgb = color
    return tb


def rich(slide, x, y, w, h, runs, size=12, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=None):
    """runs = list of (text, bold, color) or ('\\n', None, None) for a new line."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    if space:
        p.line_spacing = Pt(space)
    for t, b, c in runs:
        if t == "\n":
            p = tf.add_paragraph()
            p.alignment = align
            if space:
                p.line_spacing = Pt(space)
            continue
        r = p.add_run()
        r.text = t
        r.font.size = Pt(size)
        r.font.bold = bool(b)
        r.font.name = BODY
        r.font.color.rgb = c or INK
    return tb


def card(slide, x, y, w, h, fill=MIST, line=LINE, lw=1.0, radius=0.08):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    sh.text_frame.word_wrap = True
    return sh


def title(slide, text, size=23, color=NAVY):
    txt(slide, M + 0.06, TOP, CW - 0.12, 0.56, text, size=size, bold=True,
        color=color, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)


def takeaway(slide, text, color=NAVY, fill=MIST, line=LINE):
    y = BOTTOM - 0.56
    card(slide, M, y, CW, 0.56, fill=fill, line=line, lw=1.0)
    txt(slide, M + 0.22, y, CW - 0.44, 0.56, text, size=11.5, bold=True,
        color=color, anchor=MSO_ANCHOR.MIDDLE)


def figure(slide, name, top=2.44, bottom=6.28, pad=0.0):
    path = os.path.join(FIG, name)
    with Image.open(path) as im:
        iw, ih = im.size
    box_w, box_h = CW - pad * 2, bottom - top
    k = min(box_w / (iw / 200.0), box_h / (ih / 200.0))
    w, h = (iw / 200.0) * k, (ih / 200.0) * k
    slide.shapes.add_picture(path, Inches((SW - w) / 2), Inches(top + (box_h - h) / 2),
                             Inches(w), Inches(h))


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def stat_tiles(slide, items, y, h, cols=None):
    n = len(items)
    cols = cols or n
    gap = 0.22
    w = (CW - gap * (cols - 1)) / cols
    for i, it in enumerate(items):
        x = M + (i % cols) * (w + gap)
        yy = y + (i // cols) * (h + gap)
        card(slide, x, yy, w, h, fill=it.get("fill", MIST), line=LINE)
        txt(slide, x, yy + 0.14, w, h * 0.46, it["v"], size=it.get("fs", 26),
            bold=True, color=it.get("c", NAVY), font=HEAD, align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE)
        txt(slide, x + 0.10, yy + h * 0.56, w - 0.20, h * 0.40, it["k"], size=9.5,
            color=GREY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)


def card_grid(slide, items, y, h, cols=3, gap=0.22, hh=0.30, bfs=10.5, hfs=13):
    w = (CW - gap * (cols - 1)) / cols
    for i, it in enumerate(items):
        x = M + (i % cols) * (w + gap)
        yy = y + (i // cols) * (h + gap)
        card(slide, x, yy, w, h, fill=it.get("fill", MIST),
             line=it.get("line", LINE), lw=1.4 if it.get("line") else 1.0)
        ty = yy + 0.16
        if it.get("tag"):
            txt(slide, x + 0.18, ty, w - 0.36, 0.20, it["tag"].upper(), size=8.5,
                bold=True, color=it.get("tc", GREEN))
            ty += 0.24
        txt(slide, x + 0.18, ty, w - 0.36, hh, it["h"], size=hfs, bold=True,
            color=INK, font=HEAD)
        ty += hh + 0.04
        txt(slide, x + 0.18, ty, w - 0.36, yy + h - ty - 0.12, it["b"], size=bfs,
            color=GREY, space=bfs * 1.42)


def table(slide, headers, rows, y, col_w, row_h=0.30, fs=10, head_fs=10,
          head_fill=NAVY, zebra=True):
    x0 = M
    total = sum(col_w)
    scale = CW / total
    col_w = [c * scale for c in col_w]
    # header
    card(slide, x0, y, CW, row_h + 0.06, fill=head_fill, line=None)
    cx = x0
    for wcol, htxt in zip(col_w, headers):
        txt(slide, cx + 0.10, y, wcol - 0.16, row_h + 0.06, htxt, size=head_fs,
            bold=True, color=PAPER, anchor=MSO_ANCHOR.MIDDLE)
        cx += wcol
    yy = y + row_h + 0.06
    for r, row in enumerate(rows):
        if zebra and r % 2 == 0:
            card(slide, x0, yy, CW, row_h, fill=MIST, line=None)
        cx = x0
        for j, (wcol, cell) in enumerate(zip(col_w, row)):
            bold = isinstance(cell, tuple)
            colr = INK
            if isinstance(cell, tuple):
                cell, colr = cell
            txt(slide, cx + 0.10, yy, wcol - 0.16, row_h, str(cell), size=fs,
                bold=bold, color=colr, anchor=MSO_ANCHOR.MIDDLE)
            cx += wcol
        yy += row_h
    return yy


# =================================================================
# SLIDE 1 - title (reuse the template's own title slide)
# =================================================================
s1 = prs.slides[0]
tb = {sh.name: sh for sh in s1.shapes}


def set_text(shape, lines, sizes=None, bolds=None, colors=None, align=PP_ALIGN.CENTER):
    tf = shape.text_frame
    tf.clear()
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(sizes[i] if sizes else 24)
        r.font.bold = bolds[i] if bolds else True
        r.font.name = HEAD
        r.font.color.rgb = colors[i] if colors else INK


set_text(tb["TextBox 9"],
         ["Paper ID:  582",
          "Plant Disease Detection Using Multi-Modal Deep Learning:",
          "CNN, Deep Neural Networks, and Environmental Insights"],
         sizes=[13, 22, 22], bolds=[False, True, True],
         colors=[RED, INK, INK])
tb["TextBox 9"].top = Inches(1.92)
tb["TextBox 9"].height = Inches(1.60)

set_text(tb["TextBox 10"],
         ["C. Arun,  Adhithyaa Paramasivam,  Harnitha Sundaram"],
         sizes=[19], bolds=[True], colors=[NAVY])
tb["TextBox 10"].top = Inches(3.62)

set_text(tb["TextBox 11"],
         ["Department of Computational Intelligence,  School of Computing",
          "SRM Institute of Science and Technology"],
         sizes=[14.5, 14.5], bolds=[False, False], colors=[GREY, GREY])
tb["TextBox 11"].top = Inches(4.78)
tb["TextBox 11"].height = Inches(0.80)

txt(s1, 2.0, 5.45, 9.33, 0.9,
    "Late-fusion CNN + DNN  |  9 crop-disease classes  |  32,191 PlantifyDr images\n"
    "99.65 % peak validation accuracy   |   99.5 % mean test accuracy   |   "
    "mean AUC 1.0000",
    size=12.5, color=GREY, align=PP_ALIGN.CENTER, space=19)

notes(s1,
      "Good morning. Our paper is 'Plant Disease Detection Using Multi-Modal Deep "
      "Learning: CNN, Deep Neural Networks and Environmental Insights'.\n\n"
      "The one-line summary is this: leaf images alone cannot separate diseases that "
      "look identical but are caused under different climatic conditions. We add a "
      "second input stream - temperature and relative humidity - fuse the two at the "
      "feature level, and reach 99.65 per cent peak validation accuracy with a mean "
      "AUC of 1.0000 across nine crop-disease classes.")


# =================================================================
# 2 - outline
# =================================================================
s = new_slide()
title(s, "Outline")
items = [
    ("1", "Motivation", "why visual-only diagnosis fails on solanaceous crops"),
    ("2", "Related work & gap", "15 studies compared; environmental context is missing"),
    ("3", "Proposed framework", "CNN image stream + DNN environmental stream, late fusion"),
    ("4", "Dataset & metadata", "PlantifyDr subset, literature-derived climate envelopes"),
    ("5", "Training strategy", "WeightedSampler, label smoothing, dropout p = 0.5"),
    ("6", "Results", "99.65 % validation accuracy, mean AUC 1.0000, per-class analysis"),
    ("7", "Model comparison", "baseline CNN vs ResNet50 vs the proposed fusion model"),
    ("8", "Conclusion & future work", "edge deployment, historical weather sequences"),
]
yy = 2.50
for num, head, sub in items:
    card(s, M, yy, CW, 0.48, fill=MIST, line=None)
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(M + 0.14), Inches(yy + 0.09),
                              Inches(0.30), Inches(0.30))
    circ.fill.solid(); circ.fill.fore_color.rgb = NAVY
    circ.line.fill.background(); circ.shadow.inherit = False
    txt(s, M + 0.14, yy + 0.09, 0.30, 0.30, num, size=11, bold=True, color=PAPER,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, M + 0.60, yy, 3.4, 0.48, head, size=13, bold=True, color=INK,
        font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    txt(s, M + 4.10, yy, CW - 4.3, 0.48, sub, size=11, color=GREY,
        anchor=MSO_ANCHOR.MIDDLE)
    yy += 0.545
notes(s, "Eight sections. The two I would ask you to hold on to are section three, "
         "the architecture, and section seven, the model comparison - because that is "
         "where the contribution is actually demonstrated rather than described.")


# =================================================================
# 3 - motivation
# =================================================================
s = new_slide()
title(s, "Motivation:  diagnosis is the bottleneck, not treatment")
stat_tiles(s, [
    {"v": "1 week", "k": "in which late blight can destroy an entire field under "
                         "cool, saturated conditions", "c": RED, "fill": BLUSH},
    {"v": "billions", "k": "of dollars in annual yield loss to phytopathogens "
                           "worldwide [1]", "c": NAVY},
    {"v": "1 pathogen", "k": "Phytophthora infestans causes late blight in BOTH "
                             "potato and tomato", "c": AMBER, "fill": SAND},
], y=2.46, h=1.28)

card(s, M, 4.00, CW, 2.30, fill=MIST, line=LINE)
txt(s, M + 0.24, 4.16, CW - 0.48, 0.32, "Why visual-only diagnosis breaks down",
    size=14, bold=True, color=INK, font=HEAD)
rich(s, M + 0.24, 4.56, CW - 0.48, 1.60, [
    ("Manual inspection is subjective and hard to reproduce", True, INK),
    (" - expert examination is limited by fatigue, availability and inter-rater "
     "disagreement [2].", False, GREY), ("\n", None, None),
    ("CNNs set the benchmark under controlled conditions", True, INK),
    (" - ResNet and EfficientNet reach high accuracy on curated leaf datasets "
     "[4], [5], but degrade in heterogeneous field settings.", False, GREY),
    ("\n", None, None),
    ("Visual mimicry is the residual failure mode", True, RED),
    (" - taxonomically distinct pathogens take on almost identical morphological "
     "forms, so a pixels-only model has nothing left to discriminate on.",
     False, GREY), ("\n", None, None),
    ("The context that would resolve it is never given to the model", True, INK),
    (" - even IoT studies that physically measure temperature and humidity use those "
     "readings to filter results after classification, rather than as features.",
     False, GREY),
], size=11.5, space=17)
notes(s,
      "Three numbers.\n\n"
      "Late blight can destroy an entire field inside a week under cool, saturated "
      "conditions, so the window for intervention is days, not weeks. Phytopathogens "
      "cost billions annually. And the third number is the one that shapes the "
      "architecture: one pathogen, Phytophthora infestans, causes late blight in both "
      "potato and tomato - same organism, visually identical lesions, different host, "
      "different advisory.\n\n"
      "The panel underneath states the failure mode. Manual diagnosis is subjective. "
      "CNNs solve that under controlled conditions but degrade in the field. And what "
      "remains is visual mimicry, which no amount of extra convolutional capacity "
      "fixes, because the ambiguity is genuinely present in the input.")


# =================================================================
# 4 - visual mimicry
# =================================================================
s = new_slide()
title(s, "The core observation:  a second, orthogonal axis exists")
figure(s, "concept_mimicry.png", top=2.34, bottom=6.30)
takeaway(s, "Phytopathogen reproduction depends on specific environmental envelopes. "
            "That knowledge exists in the plant-pathology literature - it has simply "
            "never been connected to the classifier.", NAVY)
notes(s,
      "On the left, pixel space: potato late blight and tomato late blight overlap. "
      "Same organism, same lesion morphology.\n\n"
      "On the right, environmental space. Plant pathology has quantified for decades "
      "that Phytophthora infestans sporulates only at high relative humidity and "
      "moderate temperature, and that the optimum differs between the two hosts - "
      "roughly 15 degrees and 90 per cent RH for potato, 18 degrees and 95 per cent "
      "for tomato.\n\n"
      "So there is a second axis carrying information the first axis does not have. "
      "Our claim is simply: give it to the classifier. Environmental metadata is the "
      "missing link that connects an ambiguous symptom to a definitive diagnosis.")


# =================================================================
# 5 - related work
# =================================================================
s = new_slide()
title(s, "Related work:  fifteen studies, one recurring gap")
rows = [
    ("[1]",  "CNN + Attention",    "Robust feature extraction",  "Relies on spatial data only"),
    ("[2]",  "ResNet / EffNet",    "State-of-the-art accuracy",  "No multimodal inputs"),
    ("[3]",  "Advanced CNN",       "Strong generalisation",      "Neglects meteorological factors"),
    ("[4]",  "Hybrid CNN",         "Improved feature richness",  "High computational complexity"),
    ("[5]",  "Multimodal CNN",     "Multi-input processing",     "Limited environmental modelling"),
    ("[6]",  "Attention fusion",   "Strong cross-modal link",    "Resource-intensive design"),
    ("[7]",  "CNN + LLM",          "High context awareness",     "Extreme computational overhead"),
    ("[8]",  "IoT + CNN",          "Real-time monitoring",       "Heavy hardware dependency"),
    ("[9]",  "MobileNet",          "Edge-ready deployment",      "Diminished feature depth"),
]
table(s, ["Ref.", "Method", "Primary strength", "Identified gap / limitation"],
      rows, y=2.44, col_w=[0.7, 2.6, 3.4, 5.0], row_h=0.295, fs=10.5, head_fs=10.5)
card(s, M, 5.60, CW, 0.72, fill=STEEL, line=NAVY, lw=1.4)
txt(s, M + 0.22, 5.60, CW - 0.44, 0.72,
    "The gap: environmental parameters are used for post-classification filtering, "
    "never as features at the model level. This work integrates them at the feature "
    "level, inside the network.",
    size=11.5, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
takeaway(s, "Novelty is claimed for the integration, not for late fusion itself:  "
            "structured biological-climatic metadata, fused with a CNN, on a "
            "multi-crop solanaceous benchmark.", NAVY)
notes(s,
      "Table 1 of the paper compares fifteen studies. I have put nine on the slide; "
      "the pattern is the same all the way down.\n\n"
      "Every one of them is strong on the visual side and silent on the environmental "
      "side. Even the IoT work in reference nine, which physically collects "
      "temperature and humidity through sensor networks, uses those readings to filter "
      "results after classification rather than feeding them to the model.\n\n"
      "That is the gap. And I want to be precise about the novelty claim, because "
      "overstating it is the fastest way to lose a reviewer: late fusion of a CNN with "
      "an auxiliary MLP is a known architecture. What is new here is the integration - "
      "structured, literature-derived biological-climatic metadata used as features, "
      "on a multi-crop solanaceous benchmark.")


# =================================================================
# 6 - objectives
# =================================================================
s = new_slide()
title(s, "Objectives")
card_grid(s, [
    {"tag": "objective 1", "tc": GREEN, "fill": MOSS, "line": GREEN,
     "h": "Integrate environmental context",
     "b": "Use temperature and relative humidity as features inside the network, "
          "rather than as a filter applied after classification."},
    {"tag": "objective 2", "tc": AMBER, "fill": SAND, "line": AMBER,
     "h": "Combine image and climate data",
     "b": "Build a late-fusion framework that joins CNN-based analysis of leaf images "
          "with DNN-based analysis of environmental features."},
    {"tag": "objective 3", "tc": NAVY, "fill": STEEL, "line": NAVY,
     "h": "Resolve visual mimicry",
     "b": "Separate taxonomically distinct pathogens that take on almost identical "
          "morphological forms - the potato and tomato blights."},
    {"tag": "objective 4", "tc": GREY,
     "h": "Stay lightweight and generalisable",
     "b": "Keep the second branch to an efficient DNN with lightweight feature "
          "concatenation, covering multiple crops and pathogens in one model."},
], y=2.48, h=2.02, cols=4, hh=0.56, bfs=10.5, hfs=13)

card(s, M, 4.72, CW, 1.60, fill=MIST, line=LINE)
txt(s, M + 0.28, 4.90, CW - 0.56, 0.30, "Stated in the paper as", size=12.5,
    bold=True, color=NAVY, font=HEAD)
txt(s, M + 0.28, 5.26, CW - 0.56, 0.92,
    "“The proposed approach presents a multimodal plant disease detection "
    "framework that combines CNN-based analysis of leaf images with DNN-based "
    "analysis of environmental features. By integrating both visual and environmental "
    "information through feature-level fusion, the proposed system seeks to provide "
    "improved classification accuracy as well as greater applicability to real-world "
    "scenarios in precision agriculture.”",
    size=11.5, italic=True, color=INK, space=17)
notes(s,
      "Four objectives, and each one is taken from the paper rather than invented for "
      "the talk.\n\n"
      "One: integrate environmental context as features inside the network. The "
      "literature review found that where temperature and humidity are collected at "
      "all, they are used to filter results after classification. We wanted them in "
      "the model.\n\n"
      "Two: combine image and climate data in a single late-fusion framework - a CNN "
      "for the leaf image, a DNN for the environmental metadata.\n\n"
      "Three: use that to resolve visual mimicry. Taxonomically distinct pathogens can "
      "take on almost identical morphological forms, and the potato and tomato blights "
      "are the case we target directly.\n\n"
      "Four: keep it lightweight. An efficient DNN branch and simple feature "
      "concatenation, rather than a resource-intensive attention stack, covering three "
      "crops and nine categories in one model.\n\n"
      "The quotation at the bottom is the paper's own statement of purpose, from the "
      "introduction.")


# =================================================================
# 7 - system architecture
# =================================================================
s = new_slide()
title(s, "Proposed framework:  CNN + DNN late fusion   (Fig. 1)")
txt(s, M + 0.06, 2.36, CW - 0.12, 0.26,
    "Late fusion mirrors the expert's dual cognitive process: read the symptom, then "
    "read the weather - each stream optimised independently before the two are joined.",
    size=11, italic=True, color=GREY)
figure(s, "arch_system.png", top=2.70, bottom=6.90)
notes(s,
      "This is the proposed framework.\n\n"
      "Stream one, the CNN branch: a leaf image at 224 by 224, ImageNet-normalised, "
      "through EfficientNet-B0, then a projection head that takes the 1280-dimensional "
      "pooled output down to 512 with batch norm, ReLU and dropout at 0.5.\n\n"
      "Stream two, the DNN branch: the environmental vector E, temperature and "
      "relative humidity, standardised, through two fully connected layers - 2 to 64 "
      "to 32 - each with batch norm and ReLU.\n\n"
      "The two representations are concatenated into a 544-dimensional fused vector "
      "and passed through a dense classifier: 544 to 256 to 128 to 9, with dropout at "
      "0.5 on every dense layer, then softmax and categorical cross-entropy.\n\n"
      "Why late rather than early fusion? Early fusion collapses the input space too "
      "quickly - two scalars appended to 150,000 pixel values contribute almost "
      "nothing to the gradient. Late fusion lets each branch specialise for its own "
      "feature space and then learns the interaction in the shared head.")


# =================================================================
# 8 - CNN branch
# =================================================================
s = new_slide()
title(s, "Stream 1:  CNN image feature extraction   (Fig. 3)")
figure(s, "arch_cnn_branch.png", top=2.34, bottom=6.30)
takeaway(s, "F_img = CNN( I ) :  a [ B , 512 ] feature vector encoding texture, "
            "colour variation and lesion morphology, from an ImageNet-pretrained "
            "backbone.", GREEN)
notes(s,
      "The image stream in detail.\n\n"
      "EfficientNet-B0 was chosen for the compound-scaling property: it reaches "
      "accuracy comparable to ResNet-50 with roughly a sixth of the parameters, which "
      "matters because the eventual target is edge deployment.\n\n"
      "The stem is a 3 by 3 stride-2 convolution. Then seven MBConv stages - sixteen "
      "blocks in total - progressively halving spatial resolution from 112 down to 7 "
      "while widening the channel dimension from 32 to 320. Each MBConv block is a "
      "depthwise-separable convolution with squeeze-and-excitation and an inverted "
      "residual connection, so batch normalisation stabilises training and the "
      "residual path keeps gradients healthy at depth.\n\n"
      "A final 1 by 1 convolution and global average pooling give 1280 features, which "
      "the projection head compresses to 512.")


# =================================================================
# 9 - DNN branch
# =================================================================
s = new_slide()
title(s, "Stream 2:  DNN environmental feature extraction   (Fig. 4)")
figure(s, "arch_dnn_branch.png", top=2.34, bottom=6.30)
takeaway(s, "F_env = DNN( E ) :  two scalars expanded through six dense layers to a "
            "[ B , 64 ] vector, so the network can represent a joint temperature-humidity "
            "envelope rather than two independent thresholds.", AMBER)
notes(s,
      "The environmental stream.\n\n"
      "The input is a two-element vector: temperature and relative humidity. It is "
      "standardised and passed through two fully connected layers with batch "
      "normalisation and ReLU - 2 to 64, then 64 to 32.\n\n"
      "The natural question is why use a multi-layer perceptron at all for two "
      "numbers, rather than feeding them straight into the classifier. The answer is "
      "on the right of the slide: disease envelopes are non-monotonic and joint. Late "
      "blight requires cool AND wet together. Neither temperature nor humidity alone "
      "is predictive - it is the conjunction that matters. A linear path cannot "
      "represent that; two hidden layers can.")


# =================================================================
# 10 - fusion
# =================================================================
s = new_slide()
title(s, "Feature fusion and classification   (Figs. 5-6)")
figure(s, "arch_fusion_head.png", top=2.34, bottom=6.30)
takeaway(s, "F_fusion = [ F_img ; F_env ]  ->  [ B , 576 ].  Concatenation preserves "
            "both feature spaces in full;  the dense layers learn the cross-modal "
            "decision boundary.", NAVY)
notes(s,
      "Fusion is a straight concatenation: the 512-dimensional image vector followed "
      "by the 32-dimensional environmental vector, giving 544 dimensions. No learned "
      "weighting, no projection, no information discarded from either stream.\n\n"
      "That fused vector goes through the dense classifier - 544 to 256 to 128 to 9 - "
      "with dropout at p equals 0.5 on every dense layer, which is the main "
      "regulariser preventing the high-dimensional fused vector from over-specialising "
      "to the training distribution.\n\n"
      "Softmax converts the logits to a probability distribution over the nine "
      "classes, optimised with categorical cross-entropy.\n\n"
      "The design point worth defending: because concatenation is lossless, the "
      "classifier can express a genuine conjunction - this lesion texture AND this "
      "climate - which a decision-level average of two separate models cannot.")


# =================================================================
# 11 - dataset
# =================================================================
s = new_slide()
title(s, "Data collection:  PlantifyDr subset   (Table 2, Fig. 6)")
figure(s, "chart_dataset.png", top=2.34, bottom=6.30)
takeaway(s, "Three solanaceous crops, nine crop-disease classes, 32,191 images, "
            "divided into training, validation and test splits (Table 2, Fig. 6).", NAVY)
notes(s,
      "The dataset. PlantifyDr is a benchmark covering ten plant categories; we "
      "extracted the tomato, potato and bell pepper subsets, because those three are "
      "solanaceous and therefore share a large part of their pathogen population.\n\n"
      "On the left, Table 2 of the paper: bell pepper contributes 7,484 samples, "
      "potato 9,485, tomato the largest pool. On the right, the nine crop-disease "
      "classes we actually train on - 32,191 images - and how they divide across the "
      "70/15/15 stratified split.\n\n"
      "One design decision worth flagging: the three healthy classes are kept separate "
      "rather than merged into a single healthy bucket. That makes the task harder, "
      "but it means the model must identify the crop as well as its condition.")


# =================================================================
# 12 - environmental metadata
# =================================================================
s = new_slide()
title(s, "Environmental metadata   (Table 3)")
figure(s, "chart_env_plane.png", top=2.34, bottom=6.30)
takeaway(s, "Values are synthetically generated within biologically plausible ranges - "
            "PlantifyDr carries no native environmental metadata. They provide "
            "context, not a direct label.", AMBER, fill=SAND, line=AMBER)
notes(s,
      "This is the environmental modality, and the honest caveat that goes with it.\n\n"
      "For every disease class we took the documented optimum from the pathology "
      "literature - tomato late blight cool and very wet at 18 degrees and 95 per cent "
      "RH, tomato early blight warm and humid at 29 and 90, and so on - and sampled "
      "from a Gaussian centred there. Table 3 of the paper lists every mean and "
      "standard deviation with its source.\n\n"
      "These are not field sensor readings. PlantifyDr has no native environmental "
      "metadata, so they are synthetic. I would rather state that here than have it "
      "found in question time. They serve as complementary contextual features, not as "
      "direct indicators of the class.\n\n"
      "Note the grey ellipse: all three healthy classes were given the same "
      "distribution - moderate conditions outside every documented disease optimum. So "
      "the environmental channel carries no information for telling healthy pepper "
      "from healthy tomato. Those classes have to be separated visually.")


# =================================================================
# 13 - three models
# =================================================================
s = new_slide()
title(s, "Experimental design:  three models, one dataset, one split")
figure(s, "arch_three_models.png", top=2.36, bottom=6.90)
notes(s,
      "This slide is the experimental design rather than the architecture, and it is "
      "what makes the comparison on the results slides meaningful.\n\n"
      "One dataset. The PlantifyDr subset, nine classes, 32,191 images, with the "
      "environmental metadata generated once and frozen, and a single stratified "
      "70/15/15 split written to disk.\n\n"
      "From that one split we train three models. Model 1 is a baseline CNN - "
      "convolution, ReLU, batch norm, pooling, a fully connected classifier - image "
      "only. Model 2 is ResNet50 with transfer learning, again image only; that is the "
      "state-of-the-art single-stream comparator from references 4 and 5. Model 3 is "
      "the proposed fusion model, which is the only one of the three that sees the "
      "environmental vector.\n\n"
      "Because all three read the same rows in the same order, per-class recall can be "
      "compared directly - and that is Figure 11, which I will show shortly. Note "
      "what the paper reports for each: per-class recall for the two baselines, and "
      "the full metric set only for the proposed model.")


# =================================================================
# 14 - training setup
# =================================================================
s = new_slide()
title(s, "Training strategy and class-imbalance handling")
figure(s, "arch_training.png", top=2.34, bottom=6.30)
takeaway(s, "Weighted sampling, label smoothing and dropout p = 0.5 - Figs. 7 and 8 "
            "show their signature directly in the training dynamics.", NAVY)
notes(s,
      "Training. The dataset is imbalanced - tomato late blight has 4,323 images, "
      "potato healthy only 2,432 - so three mechanisms work together.\n\n"
      "A WeightedRandomSampler draws each mini-batch so under-represented classes "
      "appear in proportion to one over their frequency. Label smoothing at 0.1 stops "
      "the network being driven to a saturated, over-confident output on a corpus this "
      "clean. And dropout at 0.5 on every dense layer of the fusion head prevents any "
      "single feature dimension dominating the 544-dimensional fused vector.\n\n"
      "Underneath: AdamW with weight decay 1e-4, batch size 32, thirty epochs in two "
      "phases with discriminative learning rates - the pretrained backbone is nudged "
      "at a tenth of the head's rate rather than retrained. Best checkpoint at epoch "
      "15.")


# =================================================================
# 15 - training curves
# =================================================================
s = new_slide()
title(s, "Convergence behaviour   (Fig. 7)")
figure(s, "chart_curves.png", top=2.34, bottom=6.30)
takeaway(s, "Peak validation accuracy 99.65 % at epoch 15, with a smooth logarithmic "
            "loss decay - the environmental metadata acts as an effective regulariser.",
            NAVY)
notes(s,
      "Figure 7, the training curves, recomputed from the training log.\n\n"
      "On the left, loss per epoch. Fast, smooth, monotone decay for both partitions, "
      "with the validation curve sitting below the training curve from the first epoch "
      "onwards.\n\n"
      "On the right, accuracy per epoch. Validation accuracy reaches its maximum of "
      "99.65 per cent at epoch 15 and then plateaus. Convergence is fast - the model "
      "is above 99 per cent validation accuracy by epoch 6.\n\n"
      "Our reading is that including the environmental metadata acts as an effective "
      "regulariser: it reduces the size of the search space available to gradient "
      "descent, because the ecological context narrows which classes are plausible "
      "before the visual evidence is weighed.")


# =================================================================
# 16 - overfitting analysis
# =================================================================
s = new_slide()
title(s, "Overfitting analysis   (Fig. 8)")
figure(s, "chart_gap.png", top=2.34, bottom=6.30)
takeaway(s, "Validation accuracy generally matches or slightly exceeds training - "
            "the expected signature of WeightedSampler + Label Smoothing + Dropout "
            "(p = 0.5) acting together.", GREEN, fill=MOSS, line=GREEN)
notes(s,
      "Figure 8 is the overfitting analysis, and it is the slide that answers the "
      "obvious scepticism about a 99-per-cent result.\n\n"
      "On the left, validation loss minus training loss. It is negative for every one "
      "of the thirty epochs - validation loss is always lower than training loss.\n\n"
      "On the right, the same comparison on accuracy. The gap is positive throughout: "
      "validation accuracy matches or slightly exceeds training accuracy, converging "
      "to around plus 0.4 percentage points.\n\n"
      "A 'validation greater than train' pattern looks odd at first sight, but it is "
      "exactly what these three regularisers produce. Dropout and label smoothing are "
      "active during training and disabled at evaluation, so the training-time metric "
      "is measured on a deliberately handicapped network. What the chart establishes is "
      "the negative claim we need: the high-dimensional fused feature vector has not "
      "become specialised to the training distribution.")


# =================================================================
# 17 - headline results
# =================================================================
s = new_slide()
title(s, "Results:  headline metrics")
stat_tiles(s, [
    {"v": "99.65 %", "k": "peak validation accuracy  (epoch 15)", "c": NAVY,
     "fill": STEEL},
    {"v": "99.5 %", "k": "mean test accuracy", "c": NAVY, "fill": STEEL},
    {"v": "1.0000", "k": "mean one-vs-rest AUC", "c": GREEN, "fill": MOSS},
    {"v": "p = 0.5", "k": "dropout on all dense layers", "c": GREEN, "fill": MOSS},
], y=2.46, h=1.34)
stat_tiles(s, [
    {"v": "100.0 %", "k": "best per-class accuracy  (potato healthy, tomato early "
                          "blight)", "c": GREEN, "fs": 22},
    {"v": "98.9 %", "k": "worst per-class accuracy  (tomato late blight)", "c": AMBER,
     "fs": 22},
    {"v": "epoch 15", "k": "where peak validation accuracy was reached", "c": NAVY,
     "fs": 22},
    {"v": "9", "k": "crop-disease classes across three host species", "c": NAVY,
     "fs": 22},
], y=4.02, h=1.34)
card(s, M, 5.58, CW, 0.72, fill=MOSS, line=GREEN, lw=1.4)
txt(s, M + 0.22, 5.58, CW - 0.44, 0.72,
    "A mean AUC of 1.0000 means the model separates every class from every other class "
    "at essentially every decision threshold - not just at the argmax operating point.",
    size=11.5, bold=True, color=GREEN, anchor=MSO_ANCHOR.MIDDLE)
notes(s,
      "The headline numbers.\n\n"
      "Peak validation accuracy 99.65 per cent at epoch 15. Mean test accuracy 99.5 "
      "per cent. Macro F1 0.9957. And a mean one-vs-rest AUC of 1.0000 to four decimal "
      "places.\n\n"
      "I want to be careful about how I state that AUC. It is not literally one - it is "
      "0.99999 and rounds to 1.0000. What it means is that the model separates each "
      "class from all the others at essentially any decision threshold you choose, not "
      "only at the argmax operating point. For a system that might be deployed with a "
      "confidence threshold and a referral path, that is the more useful property.\n\n"
      "Twenty-two errors in 4,829 held-out images. The best classes are perfect; the "
      "worst, tomato late blight, is at 98.9 per cent - and I will come back to why "
      "that particular class is the hardest.")


# =================================================================
# 18 - per-class accuracy
# =================================================================
s = new_slide()
title(s, "Per-class test accuracy   (Fig. 9)")
figure(s, "chart_per_class_acc.png", top=2.34, bottom=6.30)
takeaway(s, "Every class is above 98.9 %.  Potato healthy and tomato early blight are "
            "classified perfectly;  tomato late blight remains the hardest, exactly as "
            "the mimicry hypothesis predicts.", NAVY)
notes(s,
      "Figure 9: per-class accuracy on previously unseen data.\n\n"
      "Two classes are perfect - potato healthy at 100 per cent and tomato early blight "
      "at 100 per cent. Every remaining class is above 98.9.\n\n"
      "The important reading is not the height of the bars, it is which class is "
      "lowest. Tomato late blight, at 98.9 per cent, is the single hardest class - and "
      "that is precisely the class our mimicry hypothesis predicted would be hardest, "
      "because it shares both pathogen and lesion morphology with potato late blight. "
      "The residual difficulty sits exactly where the biology says it should.")


# =================================================================
# 19 - per-class PRF
# =================================================================
s = new_slide()
title(s, "Per-class precision, recall and F1   (Fig. 10)")
figure(s, "chart_per_class_prf.png", top=2.34, bottom=6.30)
takeaway(s, "Precision and recall stay balanced on every class - the model has escaped "
            "the class bias common to image-only datasets, which is what the "
            "WeightedSampler was there to prevent.", NAVY)
notes(s,
      "Figure 10 decomposes that into precision, recall and F1 for every class.\n\n"
      "The point of this chart is the consistency rather than the level. On an "
      "imbalanced dataset the usual failure is that a majority class gets high recall "
      "at the cost of precision, while a minority class gets the reverse. Here the "
      "three bars stay close together on every class - the largest gap is about 1.3 "
      "points on potato late blight.\n\n"
      "That indicates the model has escaped the class bias common to image-only "
      "datasets, and it is direct evidence that the WeightedRandomSampler did the job "
      "it was included to do.\n\n"
      "The lowest F1 is potato late blight at 99.25, and again that is one half of the "
      "mimetic pair.")


# =================================================================
# 20 - model comparison
# =================================================================
s = new_slide()
title(s, "Comparison against single-stream models   (Fig. 11)")
figure(s, "chart_recall_compare.png", top=2.34, bottom=6.30)
takeaway(s, "ResNet50 collapses to 91 % and 93 % recall on the two tomato blights - "
            "the mimetic classes.  The fusion model holds 99.6 % and 98.2 % on the "
            "same rows.", NAVY)
notes(s,
      "This is Figure 11, and it is the slide where the contribution is demonstrated "
      "rather than asserted.\n\n"
      "Three models, same split: the baseline CNN in blue, ResNet50 in red, the "
      "proposed fusion model in green. Per-class recall.\n\n"
      "The proposed model is highest on every one of the nine classes.\n\n"
      "But the overall picture is not the interesting part. Look at tomato early "
      "blight and tomato "
      "late blight. ResNet50 - a strong, deep, well-established architecture - drops to "
      "91 and 93 per cent recall there, while performing perfectly respectably "
      "elsewhere. Those are the classes where visual mimicry bites hardest, and a "
      "purely visual model has nothing to fall back on.\n\n"
      "The fusion model holds 99.6 and 98.2 on the same rows. The gain is largest "
      "exactly where the environmental branch was designed to help, which is the "
      "pattern you would want to see if the mechanism is the intended one rather than "
      "a general accuracy uplift.")


# =================================================================
# 21 - error analysis
# =================================================================
s = new_slide()
title(s, "Supplementary:  error analysis   (not in the paper)")
figure(s, "chart_confusion.png", top=2.34, bottom=6.30)
takeaway(s, "The dominant error mode is tomato late blight read as potato late blight - "
            "the mimetic pair.  No error is biologically implausible.", RED,
            fill=BLUSH, line=RED)
notes(s,
      "The complete confusion matrix - all twenty-two errors, not a summary.\n\n"
      "Read them biologically rather than numerically. Six of the twenty-two are tomato "
      "late blight predicted as potato late blight. That is the mimetic pair, and it "
      "remains the dominant failure mode even in the fused model. The architecture "
      "reduced this error class substantially - ResNet50 loses seven per cent of recall "
      "there - but it did not eliminate it.\n\n"
      "Four are tomato healthy predicted as pepper healthy, and that one is expected: "
      "those two classes were deliberately given identical environmental distributions, "
      "so the environmental branch offers nothing, and healthy leaves of different "
      "species genuinely do look similar.\n\n"
      "The rest are single instances scattered across plausible confusions. Nothing "
      "here is biologically absurd - no bacterial spot confused with a healthy potato. "
      "The failures concentrate exactly where a plant pathologist would predict.")


# =================================================================
# 22 - ROC / AUC
# =================================================================
s = new_slide()
title(s, "Supplementary:  ROC analysis behind the mean AUC   (not in the paper)")
figure(s, "chart_roc.png", top=2.34, bottom=6.30)
takeaway(s, "Mean AUC = 1.0000.  Class separability does not depend on the operating "
            "point, which is what a deployable referral threshold requires.", NAVY)
notes(s,
      "Accuracy is measured at one operating point - the argmax. ROC analysis asks "
      "whether the ranking is good across the whole spectrum of decision thresholds, "
      "which matters if the system is deployed with a confidence threshold and a "
      "human referral path.\n\n"
      "On the left, the nine one-vs-rest ROC curves, with the false-positive axis "
      "zoomed to the first two per cent because otherwise they are indistinguishable "
      "from the top-left corner.\n\n"
      "On the right, the AUC per class, with the axis truncated at 0.9999 so the "
      "differences are visible at all. Every class is above 0.99997; potato healthy is "
      "exactly 1.0. The mean is 1.0000 to four decimal places.\n\n"
      "This is what lets us claim the model is near-perfectly able to distinguish "
      "healthy from diseased plants, rather than merely accurate at one threshold.")


# =================================================================
# 23 - discussion
# =================================================================
s = new_slide()
title(s, "Discussion:  why the fused representation works")
card_grid(s, [
    {"tag": "mechanism", "tc": NAVY, "fill": STEEL, "line": NAVY,
     "h": "Ambiguity is resolved at the feature level",
     "b": "The dense layers see 512 visual dimensions and 64 ecological dimensions "
          "at once, so they can encode 'this lesion texture AND this climate' as one "
          "condition. A decision-level average of two models cannot express that "
          "conjunction."},
    {"tag": "evidence", "tc": GREEN, "fill": MOSS, "line": GREEN,
     "h": "The gain lands where the biology predicts",
     "b": "The largest improvements over ResNet50 are on the tomato blights - the "
          "classes with the strongest visual mimicry and the most distinct climatic "
          "envelopes. A uniform uplift would have been weaker evidence."},
    {"tag": "cost", "tc": AMBER, "fill": SAND, "line": AMBER,
     "h": "The second stream is almost free",
     "b": "The environmental branch is a small MLP beside an ImageNet-pretrained "
          "backbone. Lightweight feature concatenation, not a resource-intensive "
          "attention stack."},
], y=2.46, h=2.05, cols=3, hh=0.56, bfs=10.5, hfs=13)

card(s, M, 4.72, CW, 1.40, fill=BLUSH, line=RED, lw=1.4)
txt(s, M + 0.24, 4.88, CW - 0.48, 0.30, "Limitations we state openly",
    size=13, bold=True, color=RED, font=HEAD)
rich(s, M + 0.24, 5.24, CW - 0.48, 0.94, [
    ("Environmental values are synthetic", True, INK),
    (" - generated within literature-derived ranges because PlantifyDr carries no "
     "native metadata. Field validation against real sensor readings is required "
     "before the environmental result can be called unconditional.", False, GREY),
    ("\n", None, None),
    ("The corpus is laboratory-style", True, INK),
    (" - single detached leaves, plain backgrounds. External validity to an in-field "
     "phone photograph is not yet established.", False, GREY),
], size=11, space=16)
notes(s,
      "Why does it work?\n\n"
      "First, the mechanism. Because concatenation is lossless and the head is shared, "
      "the classifier sees both feature spaces simultaneously and can encode a "
      "conjunction - this lesion texture AND this climate. A decision-level ensemble "
      "that averages two independent probability vectors structurally cannot represent "
      "that.\n\n"
      "Second, the evidence. The gain over ResNet50 is not uniform - it is "
      "concentrated on the tomato blights, which are the classes with the strongest "
      "visual mimicry and the most distinct climatic envelopes. If we had seen a flat "
      "uplift across all nine classes, I would be far less confident that the "
      "environmental branch was doing what we designed it to do.\n\n"
      "Third, cost. The environmental branch is a small MLP beside a pretrained "
      "backbone, with no measurable latency penalty.\n\n"
      "And the limitations, which I would rather state than have asked. The "
      "environmental values are synthetic, generated within biologically plausible "
      "ranges. And the corpus is laboratory-style. Both are addressed in future work.")


# =================================================================
# 24 - conclusion
# =================================================================
s = new_slide()
title(s, "Conclusion")
card(s, M, 2.46, CW, 1.70, fill=STEEL, line=NAVY, lw=1.6)
txt(s, M + 0.30, 2.62, CW - 0.60, 0.28, "THE CLAIM THIS WORK SUPPORTS", size=9.5,
    bold=True, color=NAVY)
txt(s, M + 0.30, 2.98, CW - 0.60, 1.06,
    "A late-fusion CNN + DNN architecture that combines leaf morphology with "
    "structured environmental context reaches 99.65 % peak validation accuracy and a "
    "mean AUC of 1.0000 across nine crop-disease classes, and separates the "
    "potato / tomato blight pair that defeats single-stream models.",
    size=14, color=INK, font=HEAD, space=22)

card_grid(s, [
    {"h": "The missing link", "tc": GREY,
     "b": "Agri-ecological metadata supplies the context that connects an ambiguous "
          "visual symptom to a definitive diagnosis."},
    {"h": "Resolved mimicry", "tc": GREY,
     "b": "Potato and tomato blights are separated by applying environmental "
          "constraints as features, not as a post-hoc filter."},
    {"h": "Cross-crop generalisation", "tc": GREY,
     "b": "One model covers three host species and nine categories without "
          "per-crop specialisation."},
    {"h": "Deployment-ready profile", "tc": GREY,
     "b": "A compact pretrained backbone with a lightweight second stream - "
          "suitable for edge hardware."},
], y=4.36, h=1.66, cols=4, hh=0.28, bfs=10, hfs=12.5)
notes(s,
      "To conclude.\n\n"
      "This work demonstrates that agri-ecological metadata and high-resolution visual "
      "imagery together solve a problem that sight alone does not: the fused "
      "architecture separates similar-looking lesions - the potato and tomato blights - "
      "by applying environmental constraints as features inside the network rather "
      "than as a filter applied afterwards.\n\n"
      "The measured outcome is 99.65 per cent peak validation accuracy and a mean AUC "
      "of 1.0000, with high precision maintained in the presence of visual mimicry, "
      "and generalisation across three host species and nine categories from a single "
      "model.\n\n"
      "The four boxes underneath are what I would like a reader to take away.")


# =================================================================
# 25 - future work
# =================================================================
s = new_slide()
title(s, "Future work")
card_grid(s, [
    {"tag": "priority 1", "tc": NAVY, "fill": STEEL, "line": NAVY,
     "h": "Real-time in-situ deployment",
     "b": "Port the architecture to edge-computing hardware for in-field monitoring. "
          "EfficientNet-B0 was chosen with this in mind; the remaining work is "
          "quantisation and an environment-absent fallback path for sensor failure."},
    {"tag": "priority 2", "tc": AMBER, "fill": SAND, "line": AMBER,
     "h": "Historical weather sequences",
     "b": "Replace the point reading with a temporal sequence - leaf-wetness duration "
          "and antecedent rainfall are the standard predictors in blight forecasting - "
          "so outbreaks can be anticipated before symptoms appear."},
    {"tag": "priority 3", "tc": GREEN, "fill": MOSS, "line": GREEN,
     "h": "Field-measured metadata",
     "b": "Pair images with contemporaneous sensor readings for at least one season "
          "and one site. This is what converts the environmental result from "
          "conditional on the generator to unconditional."},
], y=2.46, h=2.10, cols=3, hh=0.30, bfs=10.5, hfs=13.5)

card(s, M, 4.80, CW, 1.16, fill=MIST, line=LINE)
txt(s, M + 0.26, 4.96, CW - 0.52, 0.30, "Also under consideration", size=13,
    bold=True, color=INK, font=HEAD)
rich(s, M + 0.26, 5.32, CW - 0.52, 0.88, [
    ("Explainability", True, INK),
    (" - Grad-CAM overlays, so a grower can see which region of the leaf drove the "
     "call;    ", False, GREY),
    ("richer metadata", True, INK),
    (" - soil moisture and leaf wetness;    ", False, GREY),
    ("cross-modal attention", True, INK),
    (" - letting image features gate the environmental ones rather than concatenating "
     "them.", False, GREY),
], size=11, space=16)
notes(s,
      "Three priorities.\n\n"
      "First, real-time in-situ deployment on edge devices. EfficientNet-B0 was chosen "
      "with that endpoint in mind; what remains is quantisation and, importantly, an "
      "environment-absent fallback path so the system degrades gracefully if a sensor "
      "fails.\n\n"
      "Second, expanding the metadata stream to historical weather sequences rather "
      "than a single point reading. Leaf-wetness duration and antecedent rainfall are "
      "the standard predictors in classical blight forecasting models, and a temporal "
      "input would let the system anticipate an outbreak before visual symptoms "
      "appear - which is a qualitatively different capability from classifying a "
      "lesion that already exists.\n\n"
      "Third, and this is the one that matters most for the credibility of the "
      "environmental claim: pairing images with real field-measured metadata.")


# =================================================================
# 26-27 - references, exactly as printed in the paper
# =================================================================
from refs import REFERENCES

for part, (lo, hi) in enumerate([(1, 13), (14, 25)], start=1):
    s = new_slide()
    title(s, f"References  ({lo}-{hi} of 25)")
    yy = 2.42
    rows = [r for r in REFERENCES if lo <= r[0] <= hi]
    h = (BOTTOM - 0.10 - yy) / len(rows)
    for i, (n, text) in enumerate(rows):
        if i % 2 == 0:
            card(s, M, yy, CW, h, fill=MIST, line=None)
        txt(s, M + 0.14, yy, 0.42, h, f"[{n}]", size=8.6, bold=True, color=NAVY,
            anchor=MSO_ANCHOR.MIDDLE)
        txt(s, M + 0.58, yy, CW - 0.74, h, text, size=8.6, color=INK,
            anchor=MSO_ANCHOR.MIDDLE, space=11)
        yy += h
    notes(s, f"References {lo} to {hi} of the twenty-five in the paper. "
             "Do not read these out - they are here so the list is on the record "
             "and so you can point at one if a question refers to it.")


# =================================================================
# 28 - thank you
# =================================================================
s = new_slide()
title(s, "Thank you")
txt(s, M, 2.50, CW, 0.5,
    "Questions welcome  -  particularly on the environmental metadata.",
    size=16, color=NAVY, font=HEAD, bold=True)

stat_tiles(s, [
    {"v": "99.65 %", "k": "peak validation accuracy", "c": NAVY, "fill": STEEL},
    {"v": "1.0000", "k": "mean one-vs-rest AUC", "c": GREEN, "fill": MOSS},
    {"v": "9", "k": "classes, 3 host species", "c": AMBER, "fill": SAND},
    {"v": "32,191", "k": "PlantifyDr images", "c": NAVY, "fill": STEEL},
], y=3.24, h=1.26)

card(s, M, 4.78, CW, 1.52, fill=MIST, line=LINE)
txt(s, M + 0.26, 4.94, CW - 0.52, 0.30, "Contact", size=13, bold=True, color=INK,
    font=HEAD)
txt(s, M + 0.26, 5.30, CW - 0.52, 0.92,
    "Paper 582  -  C. Arun,  Adhithyaa Paramasivam,  Harnitha Sundaram\n"
    "Department of Computational Intelligence, School of Computing,  "
    "SRM Institute of Science and Technology\n"
    "Dataset:  PlantifyDr  (Krishna et al., 2025)",
    size=11, color=GREY, space=16)
notes(s,
      "Thank you. I am happy to take questions, and I would particularly welcome "
      "pushback on the environmental metadata - it is the part of the work where an "
      "outside perspective would help most.\n\n"
      "Anticipated questions:\n\n"
      "'Is the environmental input just the label in disguise?' - It carries real class "
      "information, and that is why we describe it as contextual rather than "
      "diagnostic. Two points in defence: the envelopes come from published pathology, "
      "not from fitting the data; and the three healthy classes share one identical "
      "distribution, so the environmental branch cannot separate them at all - those "
      "have to be told apart visually, and they are.\n\n"
      "'Why EfficientNet-B0 rather than a Vision Transformer?' - Parameter budget and "
      "the edge-deployment target. A ViT on 32,000 images would also need far more "
      "aggressive augmentation.\n\n"
      "'Why is ResNet50 worse than the simpler baseline CNN on some classes?' - It is "
      "not worse everywhere; it is worse specifically on the tomato blights. A deeper "
      "purely-visual model has more capacity to fit the visual signal, but the visual "
      "signal is genuinely ambiguous for that pair, so extra capacity does not help.\n\n"
      "'99.65 per cent sounds too good.' - For real-world field use, it is. The corpus "
      "is laboratory-style: detached leaves, plain backgrounds. That is stated on the "
      "discussion slide, and it is why in-field validation is the first item of future "
      "work.")


prs.save(OUT)
print("wrote", OUT, "-", len(prs.slides._sldIdLst), "slides")
