/* Conference deck: "Does the weather help a leaf classifier?"
   Multimodal plant disease detection - CNN + environmental MLP late fusion.
   Build:  NODE_PATH=<npm global> node build_deck.js                        */

const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const FIG = path.join(__dirname, "figures");
const OUT = path.join(__dirname, "Multimodal_Plant_Disease_Detection_Conference.pptx");

/* ---------- palette ------------------------------------------------ */
const INK = "0E1F16";
const FOREST = "2C6E49";
const MOSS = "97BC62";
const AMBER = "C8860D";
const SLATE = "26456B";
const CLAY = "A8382A";
const GREY = "5A6B60";
const MIST = "EFF3EE";
const LINE = "C7D2C9";
const PAPER = "FFFFFF";
const CHALK = "D8E4DA";

const HEAD = "Cambria";
const BODY = "Calibri";

/* ---------- png dimensions (IHDR) ---------------------------------- */
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
const DPI = 200;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 in
pres.author = "Adhithyaa Paramasivam";
pres.title = "Multimodal Plant Disease Detection";

const W = 13.333, H = 7.5, M = 0.62;

/* =================================================================
   building blocks
   ================================================================= */
function kickerTitle(s, kicker, title, opts) {
  const o = opts || {};
  s.addText(kicker.toUpperCase(), {
    isTextBox: true, x: M, y: 0.30, w: W - 2 * M, h: 0.26,
    fontFace: BODY, fontSize: 10.5, bold: true, color: o.kc || FOREST,
    charSpacing: 1.6, margin: 0, valign: "middle",
  });
  s.addText(title, {
    isTextBox: true, x: M, y: 0.58, w: W - 2 * M, h: 0.62,
    fontFace: HEAD, fontSize: o.fs || 27, bold: true, color: INK,
    margin: 0, valign: "middle",
  });
}

function takeaway(s, text, color) {
  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 6.38, w: W - 2 * M, h: 0.72, fill: { color: MIST },
    line: { color: LINE, width: 1 }, rectRadius: 0.09,
  });
  s.addText(text, {
    isTextBox: true, x: M + 0.28, y: 6.38, w: W - 2 * M - 0.56, h: 0.72,
    fontFace: BODY, fontSize: 13, bold: true, color: color || SLATE,
    margin: 0, valign: "middle",
  });
}

function pageNo(s, n) {
  s.addText(String(n), {
    isTextBox: true, x: W - M - 0.6, y: H - 0.46, w: 0.6, h: 0.3,
    fontFace: BODY, fontSize: 9.5, color: LINE, align: "right", margin: 0,
  });
}

/** figure slide: kicker + title + centred image + takeaway bar */
function figSlide(n, kicker, title, img, tw, tcol, opts) {
  const o = opts || {};
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, kicker, title, { kc: o.kc });
  const p = path.join(FIG, img);
  const d = pngSize(p);
  const iw = d.w / DPI, ih = d.h / DPI;
  const boxW = o.boxW || (W - 2 * M - 0.4);
  const boxH = o.boxH || (tw ? 4.72 : 5.42);
  const top = o.top || 1.42;
  const k = Math.min(boxW / iw, boxH / ih);
  const w = iw * k, h = ih * k;
  s.addImage({ path: p, x: (W - w) / 2, y: top + (boxH - h) / 2, w: w, h: h });
  if (tw) takeaway(s, tw, tcol);
  pageNo(s, n);
  return s;
}

/** dark section divider */
function sectionSlide(n, num, title, sub) {
  const s = pres.addSlide();
  s.background = { color: INK };
  s.addShape(pres.ShapeType.ellipse, {
    x: M, y: 2.62, w: 0.92, h: 0.92, fill: { color: FOREST }, line: { color: FOREST, width: 0 },
  });
  s.addText(num, {
    isTextBox: true, x: M, y: 2.62, w: 0.92, h: 0.92, fontFace: HEAD,
    fontSize: 24, bold: true, color: PAPER, align: "center", valign: "middle", margin: 0,
  });
  s.addText(title, {
    isTextBox: true, x: M + 1.32, y: 2.52, w: W - M - 1.9, h: 0.7,
    fontFace: HEAD, fontSize: 34, bold: true, color: PAPER, margin: 0, valign: "middle",
  });
  s.addText(sub, {
    isTextBox: true, x: M + 1.32, y: 3.24, w: W - M - 2.4, h: 0.9,
    fontFace: BODY, fontSize: 14.5, color: CHALK, margin: 0, valign: "top",
  });
  pageNo(s, n);
  return s;
}

/** row of stat tiles */
function statRow(s, stats, y, h) {
  const n = stats.length;
  const gap = 0.30;
  const w = (W - 2 * M - gap * (n - 1)) / n;
  stats.forEach((st, i) => {
    const x = M + i * (w + gap);
    s.addShape(pres.ShapeType.roundRect, {
      x: x, y: y, w: w, h: h, fill: { color: st.fill || MIST },
      line: { color: LINE, width: 1 }, rectRadius: 0.11,
    });
    s.addText(st.v, {
      isTextBox: true, x: x, y: y + 0.20, w: w, h: h * 0.44,
      fontFace: HEAD, fontSize: st.fs || 34, bold: true, color: st.c || SLATE,
      align: "center", valign: "middle", margin: 0,
    });
    s.addText(st.k, {
      isTextBox: true, x: x + 0.16, y: y + h * 0.60, w: w - 0.32, h: h * 0.34,
      fontFace: BODY, fontSize: 11.5, color: GREY, align: "center",
      valign: "top", margin: 0,
    });
  });
}

/** grid of content cards */
function cardGrid(s, cards, opts) {
  const o = opts || {};
  const cols = o.cols || 3;
  const gap = o.gap || 0.30;
  const y = o.y || 1.55;
  const h = o.h || 2.15;
  const rows = Math.ceil(cards.length / cols);
  const w = (W - 2 * M - gap * (cols - 1)) / cols;
  cards.forEach((c, i) => {
    const r = Math.floor(i / cols), col = i % cols;
    const x = M + col * (w + gap);
    const yy = y + r * (h + gap);
    s.addShape(pres.ShapeType.roundRect, {
      x: x, y: yy, w: w, h: h, fill: { color: c.fill || MIST },
      line: { color: c.line || LINE, width: c.line ? 1.5 : 1 }, rectRadius: 0.10,
    });
    let ty = yy + 0.24;
    if (c.tag) {
      s.addText(c.tag.toUpperCase(), {
        isTextBox: true, x: x + 0.26, y: ty, w: w - 0.52, h: 0.24,
        fontFace: BODY, fontSize: 10, bold: true, color: c.tc || FOREST,
        charSpacing: 1.2, margin: 0, valign: "middle",
      });
      ty += 0.30;
    }
    const hh = c.hh || o.hh || 0.42;
    s.addText(c.h, {
      isTextBox: true, x: x + 0.26, y: ty, w: w - 0.52, h: hh,
      fontFace: HEAD, fontSize: c.hfs || 16, bold: true, color: INK,
      margin: 0, valign: "top",
    });
    ty += hh + 0.06;
    s.addText(c.b, {
      isTextBox: true, x: x + 0.26, y: ty, w: w - 0.52, h: yy + h - ty - 0.18,
      fontFace: BODY, fontSize: c.bfs || 12.5, color: GREY, margin: 0,
      valign: "top", lineSpacing: 17,
    });
  });
  return rows;
}

/* =================================================================
   1 - TITLE
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: INK };
  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 1.02, w: 3.05, h: 0.42, fill: { color: FOREST },
    line: { color: FOREST, width: 0 }, rectRadius: 0.20,
  });
  s.addText("MULTIMODAL DEEP LEARNING", {
    isTextBox: true, x: M, y: 1.02, w: 3.05, h: 0.42, fontFace: BODY,
    fontSize: 9.5, bold: true, color: PAPER, align: "center",
    valign: "middle", charSpacing: 1.2, margin: 0,
  });
  s.addText("Does the weather help\na leaf classifier?", {
    isTextBox: true, x: M, y: 1.72, w: 10.6, h: 1.90, fontFace: HEAD,
    fontSize: 46, bold: true, color: PAPER, margin: 0, valign: "top",
    lineSpacing: 52,
  });
  s.addText(
    "A controlled study of environmental fusion for solanaceous plant-disease detection",
    {
      isTextBox: true, x: M, y: 3.66, w: 10.4, h: 0.5, fontFace: BODY,
      fontSize: 17, color: MOSS, margin: 0, valign: "middle",
    });
  s.addText(
    "EfficientNet-B0  +  a two-input environmental MLP,  late-fused  |  " +
    "9 classes  |  32,191 images  |  99.54 % test accuracy",
    {
      isTextBox: true, x: M, y: 4.22, w: 11.2, h: 0.4, fontFace: BODY,
      fontSize: 12.5, color: CHALK, margin: 0, valign: "middle",
    });
  s.addShape(pres.ShapeType.line, {
    x: M, y: 5.22, w: 2.4, h: 0, line: { color: FOREST, width: 2.5 },
  });
  s.addText("Adhithyaa Paramasivam", {
    isTextBox: true, x: M, y: 5.44, w: 8, h: 0.36, fontFace: HEAD,
    fontSize: 17, bold: true, color: PAPER, margin: 0, valign: "middle",
  });
  s.addText("Dataset: PlantifyDr  |  code, split files and checkpoint released",
    {
      isTextBox: true, x: M, y: 5.86, w: 9, h: 0.34, fontFace: BODY,
      fontSize: 12, color: GREY, margin: 0, valign: "middle",
    });
  s.addNotes(
    "Good morning. The question in the title is a real one, not a rhetorical one - " +
    "and the honest answer we arrived at is 'yes, measurably, but not in the way we " +
    "expected, and not by as much as the headline number suggests'. " +
    "That is what this talk is about: a fusion architecture, a controlled ablation " +
    "protocol, and one result we did not predict.");
}

/* =================================================================
   2 - WHAT THIS TALK CLAIMS
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "the short version", "Three claims, in order of strength");
  cardGrid(s, [
    {
      tag: "claim 1", tc: SLATE, fill: "EFF3F8", line: SLATE,
      h: "The architecture works",
      b: "A late-fusion CNN + MLP reaches 99.54 % test accuracy and 0.9957 macro F1 " +
         "on nine solanaceous classes, from a single 4.84 M-parameter model.",
    },
    {
      tag: "claim 2", tc: FOREST, fill: "F2F8F3", line: FOREST,
      h: "The environmental branch is load-bearing",
      b: "Destroying the environmental signal costs 6.2 to 21.7 accuracy points. " +
         "The branch is 0.05 % of the parameters and is doing real work.",
    },
    {
      tag: "claim 3", tc: AMBER, fill: "FDF8EE", line: AMBER,
      h: "The gain sits exactly where pathology says it should",
      b: "All of it lands on the two visually mimetic late blights, and none of it " +
         "on the classes whose environmental envelopes coincide. That was predicted " +
         "in advance.",
    },
  ], { y: 1.50, h: 2.86, hh: 0.74 });

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 4.58, w: W - 2 * M, h: 1.86, fill: { color: "FBEFEF" },
    line: { color: CLAY, width: 1.5 }, rectRadius: 0.10,
  });
  s.addText("AND ONE CLAIM WE DO NOT MAKE", {
    isTextBox: true, x: M + 0.30, y: 4.78, w: 6, h: 0.26, fontFace: BODY,
    fontSize: 10, bold: true, color: CLAY, charSpacing: 1.2, margin: 0,
  });
  s.addText(
    "We do NOT claim the fused model beats a plain image-only CNN on this corpus. " +
    "The measured difference is +0.12 pp, the bootstrap interval spans zero, and " +
    "McNemar returns p = 0.26. We will show you exactly why - and why that is the " +
    "more interesting result.",
    {
      isTextBox: true, x: M + 0.30, y: 5.12, w: W - 2 * M - 0.60, h: 1.16,
      fontFace: BODY, fontSize: 14, color: INK, margin: 0, valign: "top",
      lineSpacing: 21,
    });
  pageNo(s, 2);
  s.addNotes(
    "I want to put the conclusions up front so that you can spend the rest of the " +
    "talk testing them rather than waiting for them.\n\n" +
    "Three positive claims, ordered by how strongly the evidence supports them. " +
    "And one claim we deliberately do not make - the obvious one, that fusion beats " +
    "an image-only model. It doesn't, on this dataset, at a level we can resolve. " +
    "Chapter and verse on that in the last third of the talk.\n\n" +
    "If you take one thing away: a negative result on the headline metric, with a " +
    "mechanism confirmed underneath it, is a better contribution than an " +
    "unfalsifiable accuracy number.");
}

/* =================================================================
   3 - MOTIVATION
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "motivation", "Crop loss is a diagnosis problem before it is a yield problem");
  statRow(s, [
    { v: "1 week", k: "in which late blight can destroy an entire field under cool, saturated conditions", c: CLAY },
    { v: "2 weeks", k: "the diagnostic delay that turns a manageable outbreak into a total loss", c: SLATE },
    { v: "1 pathogen", k: "Phytophthora infestans causes late blight in BOTH potato and tomato", c: AMBER },
  ], 1.55, 2.00);

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 3.86, w: W - 2 * M, h: 2.62, fill: { color: MIST },
    line: { color: LINE, width: 1 }, rectRadius: 0.10,
  });
  s.addText("The failure mode this project targets", {
    isTextBox: true, x: M + 0.32, y: 4.04, w: 8, h: 0.36, fontFace: HEAD,
    fontSize: 17, bold: true, color: INK, margin: 0, valign: "middle",
  });
  s.addText([
    { text: "Aggregate accuracy hides where a classifier actually fails. ", options: { bold: true, color: INK, breakLine: false } },
    { text: "Published leaf-disease models report 99 %+ and almost never publish the confusion matrix that would show which pairs absorb the errors.", options: { color: GREY, breakLine: true } },
    { text: "The errors concentrate on taxonomically distinct pathogens with similar lesion morphology.", options: { bold: true, color: INK, breakLine: true } },
    { text: "Potato and tomato late blight are the canonical case: same pathogen, same lesions, different host - and a treatment decision that differs.", options: { color: GREY, breakLine: false } },
  ], {
    isTextBox: true, x: M + 0.32, y: 4.50, w: W - 2 * M - 0.64, h: 1.86,
    fontFace: BODY, fontSize: 14, margin: 0, valign: "top", lineSpacing: 25,
  });
  pageNo(s, 3);
  s.addNotes(
    "Three numbers to frame the problem.\n\n" +
    "Late blight, caused by the oomycete Phytophthora infestans, can destroy an " +
    "entire field inside a week under cool, saturated conditions. Caught in the first " +
    "days it is manageable; caught two weeks later it usually is not. The difference " +
    "between a manageable loss and a total loss is very often just the number of days " +
    "between the first lesion and the correct name being attached to it.\n\n" +
    "That naming step is the bottleneck - not treatment. It needs a trained " +
    "pathologist, which most smallholder growers cannot reach on the timescale that " +
    "matters, or a laboratory assay, which is slower and more expensive still.\n\n" +
    "Third number is the one that motivates the architecture. Phytophthora infestans " +
    "causes late blight in both potato and tomato. Same pathogen, visually identical " +
    "lesions, but different host, different crop-rotation implications, different " +
    "advisory.\n\n" +
    "And here is the methodological complaint underneath this project: the field " +
    "reports aggregate accuracy and almost never publishes the confusion matrix. " +
    "So the fact that all the errors sit on two or three mimetic pairs is invisible " +
    "in the literature. We publish ours in full.");
}

/* =================================================================
   4 - MIMICRY
   ================================================================= */
figSlide(4, "the core observation",
  "Two classes that pixels cannot separate, but weather can",
  "concept_mimicry.png",
  "If two diseases are visually identical but ecologically distinct, the " +
  "discriminative information is not in the image at all - it is in the conditions " +
  "the plant is growing in.", SLATE)
  .addNotes(
    "This is the whole idea on one slide.\n\n" +
    "On the left: in pixel space, potato late blight and tomato late blight overlap. " +
    "They are caused by the same organism and the lesions look the same. No amount " +
    "of extra convolutional capacity fixes an ambiguity that is genuinely present " +
    "in the input.\n\n" +
    "On the right: plant pathology has quantified, for decades, that these two " +
    "diseases become epidemic under measurably different conditions. Potato late " +
    "blight peaks around 15 degrees and 90 per cent humidity; tomato late blight " +
    "around 18 degrees and 95 per cent.\n\n" +
    "So there is a second axis carrying information the first axis does not have. " +
    "The claim of this work is simply: connect it to the classifier. The information " +
    "exists in the agronomic literature; it has just never been wired into the model.");

/* =================================================================
   5 - THE GAP
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "related work", "Three generations of approach, and what each still leaves open");
  cardGrid(s, [
    {
      tag: "gap 1", tc: CLAY, h: "Mimetic pairs absorb the errors",
      b: "Image-only models confuse taxonomically distinct pathogens with similar " +
         "lesions. Reported figures are aggregate, so the concentration is never visible.",
    },
    {
      tag: "gap 2", tc: CLAY, h: "Environmental context is ignored",
      b: "Pathogen incidence is governed by temperature and humidity to a degree " +
         "pathology quantified decades ago. That knowledge is almost never given " +
         "to the classifier.",
    },
    {
      tag: "gap 3", tc: CLAY, h: "Reproducibility is weak",
      b: "Fixed seeds, published splits, released checkpoints and controlled " +
         "ablations are the exception, so improvements are hard to attribute to " +
         "the stated mechanism.",
    },
    {
      tag: "our answer", tc: FOREST, fill: "F2F8F3", line: FOREST,
      h: "A second, orthogonal modality",
      b: "Plus the complete confusion matrix and every error pair enumerated, " +
         "not summarised.",
    },
    {
      tag: "our answer", tc: FOREST, fill: "F2F8F3", line: FOREST,
      h: "Environment from the literature",
      b: "Parameterised from peer-reviewed pathology rather than requiring an IoT " +
         "deployment - testable today, at a validity cost we address head-on.",
    },
    {
      tag: "our answer", tc: FOREST, fill: "F2F8F3", line: FOREST,
      h: "Seed 42, splits on disk",
      b: "A baseline re-scored on the identical test rows for a genuinely paired " +
         "comparison, and four ablations that isolate the new component.",
    },
  ], { y: 1.46, h: 2.58, gap: 0.24, hh: 0.72 });

  pageNo(s, 5);
  s.addNotes(
    "Top row: three gaps. Bottom row: what we did about each.\n\n" +
    "I want to be careful about the novelty claim, because overstating it is the " +
    "fastest way to lose a reviewer. Late fusion of a CNN with an auxiliary MLP is " +
    "textbook. We did not invent it. What we are claiming is the combination: this " +
    "particular fusion, applied to this particular mimicry problem, with the second " +
    "modality parameterised directly from pathology literature, and - crucially - " +
    "validated by an ablation protocol strict enough to attribute the difference to " +
    "that modality rather than to noise.\n\n" +
    "Gap three is the one I would press hardest on as a reviewer, and it is the one " +
    "we spent the most effort closing. Everything in this talk is reproducible from " +
    "the released split files.");
}

/* =================================================================
   6 - HYPOTHESES
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "method", "Four hypotheses, each with a stated falsification condition");
  const rows = [
    ["H1", "The fused model exceeds 99 % accuracy on a held-out stratified test split.",
      "Falsified by: accuracy at or below 99 %, or any per-class F1 below 0.98.", SLATE],
    ["H2", "The environmental branch contributes; performance degrades when the signal is destroyed.",
      "Falsified by: accuracy unchanged, within bootstrap error, when environment is clamped or shuffled.", FOREST],
    ["H3", "The contribution concentrates in the mimetic pairs and is absent for the healthy classes.",
      "Falsified by: a uniform contribution, or one concentrated in the healthy classes.", AMBER],
    ["H4", "The improvement over an image-only baseline exceeds sampling variation.",
      "Falsified by: a bootstrap 95 % CI on the difference that contains zero, or a non-significant McNemar test.", CLAY],
  ];
  let y = 1.52;
  rows.forEach((r) => {
    s.addShape(pres.ShapeType.roundRect, {
      x: M, y: y, w: W - 2 * M, h: 1.10, fill: { color: MIST },
      line: { color: LINE, width: 1 }, rectRadius: 0.09,
    });
    s.addShape(pres.ShapeType.ellipse, {
      x: M + 0.28, y: y + 0.28, w: 0.54, h: 0.54, fill: { color: r[3] },
      line: { color: r[3], width: 0 },
    });
    s.addText(r[0], {
      isTextBox: true, x: M + 0.28, y: y + 0.28, w: 0.54, h: 0.54,
      fontFace: BODY, fontSize: 13, bold: true, color: PAPER,
      align: "center", valign: "middle", margin: 0,
    });
    s.addText(r[1], {
      isTextBox: true, x: M + 1.06, y: y + 0.15, w: W - 2 * M - 1.4, h: 0.44,
      fontFace: BODY, fontSize: 14.5, bold: true, color: INK,
      margin: 0, valign: "middle",
    });
    s.addText(r[2], {
      isTextBox: true, x: M + 1.06, y: y + 0.58, w: W - 2 * M - 1.4, h: 0.40,
      fontFace: BODY, fontSize: 12, color: GREY, margin: 0, valign: "middle",
    });
    y += 1.22;
  });
  pageNo(s, 6);
  s.addNotes(
    "This slide is the reason the rest of the talk is evidence rather than " +
    "description.\n\n" +
    "Four hypotheses, each written with the condition that would falsify it, " +
    "committed to before the test set was ever read. H1 is the headline accuracy " +
    "claim. H2 asks whether the environmental branch does anything at all. H3 asks " +
    "whether it does the specific thing pathology predicts. H4 asks whether the " +
    "end-to-end improvement is statistically real.\n\n" +
    "I will come back to this table at the end and give you a verdict on each. " +
    "Spoiler: three are supported and one is not, and the one that isn't is the " +
    "one everybody expects to be.");
}

/* =================================================================
   7 - SECTION: DATA
   ================================================================= */
sectionSlide(7, "1", "The data",
  "Where the images come from, how the environmental modality was constructed, " +
  "and why it is synthetic")
  .addNotes("First of three parts. The data.");

/* =================================================================
   8 - CORPUS
   ================================================================= */
figSlide(8, "the image corpus",
  "32,191 leaf images, nine classes, three host species",
  "chart_corpus.png",
  "Split 70 / 15 / 15, stratified on the label, seed 42 - and written to disk, so " +
  "every model in this talk sees exactly the same rows.", FOREST)
  .addNotes(
    "The corpus is a nine-class subset of PlantifyDr, taken from Kaggle. Tomato, " +
    "potato and bell pepper - the three solanaceous hosts - because that is where " +
    "the cross-host mimicry lives.\n\n" +
    "Note the three healthy classes are kept separate rather than merged into one " +
    "'healthy' bucket. At the time that looked like a decision that only made the " +
    "problem harder. It turned out to be the single most important design choice in " +
    "the project, and I will explain why when we get to the ablation.\n\n" +
    "Imbalance ratio is 1.78 to 1 - mild, but we still use inverse-frequency class " +
    "weights in the loss. The split is stratified, seeded, and saved to disk. That " +
    "last point matters: it is what makes the three-model comparison later on a " +
    "genuinely paired one.");

/* =================================================================
   9 - ENVIRONMENTAL MODALITY
   ================================================================= */
figSlide(9, "the second modality",
  "Temperature and humidity, taken from the pathology literature",
  "chart_env_plane.png",
  "Values are synthetic: drawn per class from N(mu, sigma) with mu and sigma taken " +
  "from published disease-optimum studies. This is the project's principal validity " +
  "limitation and we return to it.", AMBER)
  .addNotes(
    "Here is the environmental modality, and here is the honest caveat that goes " +
    "with it.\n\n" +
    "For each class we took the documented disease optimum from the pathology " +
    "literature - tomato late blight, cool and very wet, roughly 15 to 21 degrees " +
    "and 90 to 100 per cent relative humidity - and sampled temperature and humidity " +
    "from a Gaussian centred there. The empirical moments match the specification to " +
    "two decimal places, which we verify in the report.\n\n" +
    "These are not field sensor readings. They are synthetic. That is the biggest " +
    "threat to validity in the work and I would rather state it on slide nine than " +
    "have it found in question time.\n\n" +
    "Look at the grey ellipse in the middle. All three healthy classes were given " +
    "the same distribution - moderate conditions, outside every documented disease " +
    "optimum. That means the environmental channel carries literally zero information " +
    "for distinguishing healthy pepper from healthy tomato from healthy potato. " +
    "Remember that. It becomes our built-in control.\n\n" +
    "And note the two late blights, top left: they overlap substantially. Their " +
    "Bhattacharyya distance is 0.50 - the least separable disease pair in the set. " +
    "So whatever gain we see there is coming from a modest signal, not an obvious one.");

/* =================================================================
   10 - PIPELINE
   ================================================================= */
figSlide(10, "data pipeline",
  "Generated once, frozen, and shared by every model in this study",
  "arch_pipeline.png",
  "Augmentation is applied to the training partition only. The environmental values " +
  "are never augmented - perturbing them would destroy the very signal under test.",
  SLATE, { top: 1.62 })
  .addNotes(
    "Six stages. The two worth commenting on:\n\n" +
    "Stage two, environmental synthesis, happens exactly once and the result is " +
    "written into dataset.csv. It is not re-sampled per epoch. Every model, every " +
    "ablation, every run sees the identical values. Without that, none of the later " +
    "comparisons would be paired.\n\n" +
    "Stage five, augmentation - horizontal flip, rotation up to twenty degrees, " +
    "colour jitter, random resized crop - applies to the training partition only, " +
    "and only to the image. We deliberately do not jitter the environmental values. " +
    "Adding noise there would be augmenting away the exact signal we are trying to " +
    "measure.");

/* =================================================================
   11 - SECTION: MODELS
   ================================================================= */
sectionSlide(11, "2", "The models",
  "One architecture, three models, and the design decision that makes the " +
  "comparison meaningful")
  .addNotes("Part two. The architecture, and the three models we build from one dataset.");

/* =================================================================
   12 - ARCHITECTURE
   ================================================================= */
figSlide(12, "proposed model",
  "Late-fusion CNN + environmental MLP",
  "arch_fusion.png",
  "4.84 M parameters total. The environmental branch is 2,464 of them - 0.05 % of " +
  "the model.", SLATE)
  .addNotes(
    "The architecture. Two encoders, one join, one head.\n\n" +
    "Visual branch: EfficientNet-B0 pretrained on ImageNet, chosen over ResNet-50 " +
    "because it gets comparable accuracy at roughly a sixth of the parameters, " +
    "which matters if this is ever going to run on a phone. Its 1280-dimensional " +
    "pooled output is projected to 512 with ReLU and dropout.\n\n" +
    "Environmental branch: a two-input MLP, 2 to 64 to 32, with batch norm. Two " +
    "thousand four hundred and sixty four parameters. Why an MLP at all, rather than " +
    "feeding two raw scalars into the head? Because the relationship is non-monotonic " +
    "- late blight likes cool AND wet, and neither variable alone is predictive. " +
    "The MLP gives the model somewhere to represent that interaction.\n\n" +
    "They are concatenated into a 544-dimensional vector and passed through a shared " +
    "head, 544 to 256 to 128 to 9.\n\n" +
    "Note the asymmetry in the parameter budget - the environmental branch is one " +
    "twentieth of one per cent of the model. Keep that number in mind; it makes the " +
    "ablation result more surprising, not less.");

/* =================================================================
   13 - THREE MODELS, ONE DATASET     <<< requested slide
   ================================================================= */
figSlide(13, "experimental design",
  "Three models, one dataset, one split",
  "arch_three_models.png",
  null, null,
  { top: 1.26, boxH: 6.06, boxW: W - 2 * M })
  .addNotes(
    "This is the slide I would like you to remember, because it is the experimental " +
    "design rather than the architecture.\n\n" +
    "One dataset. One CSV. One stratified split, seed 42, written to disk. From that " +
    "single split we build three models that answer three different questions.\n\n" +
    "Model A, the image-only CNN: what can pixels alone do? EfficientNet-B0, a 512 " +
    "projection, a classifier. No environmental input anywhere in the graph. This is " +
    "the control, and it was trained as a genuinely separate model, not by masking " +
    "the fusion model's inputs.\n\n" +
    "Model B, environment-only: how much information is in the weather by itself? " +
    "A multinomial logistic regression on two standardised scalars. Twenty-seven " +
    "parameters. This is a probe, not a competitor.\n\n" +
    "Model C, the proposed fusion model: does adding the second modality pay?\n\n" +
    "The critical detail is at the bottom. All three are scored on the same 4,829 " +
    "test rows, in the same order. That is what licenses a paired analysis - McNemar " +
    "on the discordant pairs and a paired bootstrap on the accuracy difference. " +
    "If we had used three different splits, every comparison later in this talk " +
    "would be worthless.\n\n" +
    "One implementation note that cost us a day: the baseline was originally trained " +
    "with a different label ordering, so its class indices did not line up with the " +
    "fusion model's. The comparison silently looked worse than it was. Publishing " +
    "the split files is what let us find it.");

/* =================================================================
   14 - WHY LATE FUSION
   ================================================================= */
figSlide(14, "design decision",
  "Where to fuse - and why the answer is not arbitrary",
  "arch_fusion_options.png",
  "Late fusion is the only one of the three that lets the classifier represent " +
  "'cool AND wet AND this lesion texture' as a single joint condition.", SLATE)
  .addNotes(
    "There are three places you can join two modalities, and the choice has a " +
    "testable consequence.\n\n" +
    "Early fusion - append the environment to the pixel tensor as extra channels. " +
    "Rejected: two scalars against 150,528 pixel values. The convolutional stack " +
    "would spatially smear a quantity that has no spatial extent, and the gradient " +
    "signal would be negligible.\n\n" +
    "Decision fusion - train two classifiers and average their probabilities. " +
    "Rejected for a subtler reason: a weighted average of two marginal opinions " +
    "cannot represent a conjunction. It cannot say 'this is late blight because it " +
    "is cool AND wet AND the lesion has this texture'. It can only say 'the image " +
    "model is 60 per cent confident and the weather model is 40 per cent confident'.\n\n" +
    "Late, feature-level fusion is what we use. Each modality gets its own encoder, " +
    "sized to its own information content, and the shared head sees both " +
    "representations at once and can learn interactions between them.");

/* =================================================================
   15 - TRAINING
   ================================================================= */
figSlide(15, "training protocol",
  "Two phases, discriminative learning rates, one look at the test set",
  "arch_training.png",
  "Best checkpoint: epoch 15, 99.65 % validation accuracy. Mean train-validation " +
  "gap 0.79 pp - no meaningful overfitting.", FOREST)
  .addNotes(
    "Training is in two phases, and the reason is worth thirty seconds.\n\n" +
    "Phase one: freeze the backbone, train only the head and the environmental " +
    "branch, five epochs. At initialisation the head is random, so its gradients are " +
    "large and essentially meaningless. Letting those propagate into a pretrained " +
    "ImageNet backbone destroys filters that took a lot of compute to learn. Freezing " +
    "for five epochs lets the head become sane first.\n\n" +
    "Phase two: unfreeze everything, but with discriminative learning rates - the " +
    "backbone at 1e-5, one tenth of the head's 1e-4. The early layers are already " +
    "good general-purpose edge and texture detectors; they need nudging, not " +
    "retraining.\n\n" +
    "Loss is class-weighted, label-smoothed cross-entropy. Label smoothing at 0.1 " +
    "because on a dataset this clean the model will happily drive itself to " +
    "saturation and become badly overconfident.\n\n" +
    "Best checkpoint at epoch 15. Mean train-validation gap under one percentage " +
    "point across training, so no overfitting worth worrying about. And the test " +
    "partition was read exactly once, after selection was finished.");

/* =================================================================
   16 - SECTION: RESULTS
   ================================================================= */
sectionSlide(16, "3", "The results",
  "Headline metrics, error analysis, and then the experiment that the whole " +
  "project exists to run")
  .addNotes("Part three. Results - and then the ablation, which is the real content.");

/* =================================================================
   17 - HEADLINE NUMBERS
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "headline results", "Model C on 4,829 held-out images");
  statRow(s, [
    { v: "99.54 %", k: "test accuracy", c: SLATE, fill: "EFF3F8" },
    { v: "0.9957", k: "macro F1", c: SLATE, fill: "EFF3F8" },
    { v: "0.9949", k: "Cohen's kappa", c: SLATE },
    { v: "22", k: "errors in 4,829 images", c: CLAY },
  ], 1.52, 1.72);
  statRow(s, [
    { v: "0.99999", k: "macro one-vs-rest AUC", c: FOREST, fs: 30 },
    { v: "0.9987", k: "top-2 accuracy", c: FOREST, fs: 30 },
    { v: "0.9925", k: "lowest per-class F1 (potato late blight)", c: FOREST, fs: 30 },
    { v: "15.9 ms", k: "median CPU latency per image", c: FOREST, fs: 30 },
  ], 3.46, 1.72);

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 5.44, w: W - 2 * M, h: 1.30, fill: { color: "F2F8F3" },
    line: { color: FOREST, width: 1.5 }, rectRadius: 0.10,
  });
  s.addText("H1 SUPPORTED", {
    isTextBox: true, x: M + 0.32, y: 5.62, w: 3, h: 0.28, fontFace: BODY,
    fontSize: 10.5, bold: true, color: FOREST, charSpacing: 1.4, margin: 0,
  });
  s.addText(
    "Above 99 % accuracy, and no class falls below 0.98 F1. But an accuracy figure " +
    "on a laboratory-style corpus is the least interesting number in this talk - " +
    "so let us look at what it is hiding.",
    {
      isTextBox: true, x: M + 0.32, y: 5.92, w: W - 2 * M - 0.64, h: 0.70,
      fontFace: BODY, fontSize: 14, color: INK, margin: 0, valign: "top",
      lineSpacing: 20,
    });
  pageNo(s, 17);
  s.addNotes(
    "The headline numbers. 99.54 per cent accuracy, macro F1 0.9957, kappa 0.9949 - " +
    "and kappa matters here because it corrects for chance agreement under class " +
    "imbalance, so it is the number to quote rather than raw accuracy.\n\n" +
    "22 errors in 4,829 images. Twenty-two. That small a number is going to make " +
    "every statistical comparison later in this talk underpowered, and I will be " +
    "honest about that when we get there.\n\n" +
    "H1 is supported. But I want to move past this slide quickly, because on a " +
    "laboratory corpus of centred, evenly-lit, single-leaf photographs, 99 per cent " +
    "is close to the ceiling and it tells you almost nothing about the mechanism. " +
    "The interesting question is not how high the number is. It is where the " +
    "remaining errors are, and what happens when we take the environment away.");
}

/* =================================================================
   18 - THREE MODELS COMPARED
   ================================================================= */
figSlide(18, "the three models",
  "What each modality can do on its own, and together",
  "chart_three_acc.png",
  "Environment alone reaches 58.89 % - five times chance, from two numbers. " +
  "Images alone reach 99.42 %. Together: 99.54 %.", SLATE)
  .addNotes(
    "The three models from slide thirteen, scored on the same rows.\n\n" +
    "Model B, environment only, twenty-seven parameters, reaches 58.89 per cent. " +
    "Against a chance rate of 11.1 per cent that is more than five times chance, " +
    "from two floating-point numbers and no image at all. So the environmental " +
    "channel genuinely carries a large amount of class information - which, I should " +
    "say plainly, is partly a property of how it was generated.\n\n" +
    "Model A, images only, 99.42 per cent.\n\n" +
    "Model C, fusion, 99.54 per cent.\n\n" +
    "Now: 99.42 to 99.54 is twelve hundredths of a percentage point. Six errors. " +
    "Anybody who has done this seriously is already suspicious, and you should be. " +
    "We test that difference properly in a few slides and it does not survive. " +
    "But before we get there I want to show you that the mechanism is nonetheless " +
    "real, because those two facts are not in contradiction.");

/* =================================================================
   19 - ERROR ANALYSIS
   ================================================================= */
figSlide(19, "error analysis",
  "All 22 errors, published in full",
  "chart_confusion.png",
  "The largest single error mode - 6 of 22 - is tomato late blight read as potato " +
  "late blight. The residual failure is exactly the pair the architecture was " +
  "designed to attack.", CLAY, { top: 1.30 })
  .addNotes(
    "The complete confusion matrix. Not a summary of it - all of it, which is what " +
    "we said the literature does not do.\n\n" +
    "Twenty-two errors. Read them biologically rather than numerically.\n\n" +
    "Six of the twenty-two are tomato late blight predicted as potato late blight. " +
    "That is the mimetic pair, and it is still the dominant failure mode even in " +
    "the fused model. The architecture reduced this error class; it did not " +
    "eliminate it.\n\n" +
    "Four are tomato healthy predicted as pepper healthy. That one is expected and " +
    "in a sense unavoidable: those two classes were deliberately given identical " +
    "environmental distributions, so the environmental branch offers nothing, and " +
    "healthy leaves of different species genuinely do look similar.\n\n" +
    "The rest are singletons scattered across plausible confusions.\n\n" +
    "There is no error here that is biologically absurd. Nothing is confusing a " +
    "bacterial spot with a healthy potato. The failures are concentrated exactly " +
    "where a plant pathologist would predict, which is a modest but real form of " +
    "validation.");

/* =================================================================
   20 - CALIBRATION
   ================================================================= */
figSlide(20, "beyond accuracy",
  "Is the confidence score trustworthy?",
  "chart_calibration.png",
  "ECE = 0.086, and the model is under-confident - it is systematically less sure " +
  "than it should be. For an advisory system that is the safe direction to be wrong " +
  "in.", FOREST)
  .addNotes(
    "Accuracy tells you how often the top-1 answer is right. It says nothing about " +
    "whether the probability attached to that answer means anything - and for an " +
    "agricultural advisory tool, where a low-confidence output should trigger a " +
    "human check, that is arguably more important.\n\n" +
    "Left: the reliability diagram. The observed curve sits above the diagonal, " +
    "which means the model is under-confident. When it says 70 per cent, it is right " +
    "more often than 70 per cent of the time. Expected calibration error is 0.086.\n\n" +
    "That is a direct consequence of label smoothing at 0.1 - we told the model " +
    "never to be fully certain, and it obeyed. If you wanted a well-calibrated " +
    "probability you would fit a temperature scaling parameter on the validation set.\n\n" +
    "But note the direction of the miscalibration. An under-confident model refers " +
    "too many cases to a human. An over-confident one gives a farmer a wrong answer " +
    "with an authoritative number attached. Under-confidence is the failure mode " +
    "you want.\n\n" +
    "Right panel: correct predictions average 0.91 confidence, wrong ones average " +
    "0.55. The score separates errors from successes, which is what makes the next " +
    "slide possible.");

/* =================================================================
   21 - SELECTIVE PREDICTION
   ================================================================= */
figSlide(21, "deployment behaviour",
  "The model knows when it does not know",
  "chart_risk_coverage.png",
  "Deferring the least-confident 5 % of images to a human removes 100 % of the " +
  "remaining errors. That is a deployable operating point, not a hypothetical one.",
  SLATE)
  .addNotes(
    "This is the risk-coverage curve, and it is the most practically useful chart " +
    "in the deck.\n\n" +
    "The x-axis is coverage: what share of images we let the model answer, taking " +
    "the most confident first. The y-axis is the error rate among the ones it does " +
    "answer.\n\n" +
    "At 99 per cent coverage the error rate is 0.08 per cent. At 95 per cent " +
    "coverage - meaning we hand the least-confident one image in twenty to an " +
    "agronomist - the error rate on everything else is zero. Every single one of " +
    "the 22 errors sits inside the least-confident five per cent of the test set.\n\n" +
    "So the honest deployment story is not 'a 99.5 per cent accurate classifier'. " +
    "It is 'a system that answers nineteen of every twenty queries with no observed " +
    "errors, and knows to escalate the twentieth'. That is a much easier thing to " +
    "put in front of a farmer.");

/* =================================================================
   22 - ABLATION
   ================================================================= */
figSlide(22, "the core experiment",
  "One trained model, six input conditions",
  "chart_ablation.png",
  "H2 STRONGLY SUPPORTED. Clamping the environment to the dataset mean costs 6.19 pp; " +
  "shuffling it costs 21.72 pp. A branch holding 0.05 % of the parameters is " +
  "load-bearing.", FOREST)
  .addNotes(
    "This is the experiment the whole project exists to run.\n\n" +
    "One trained model. The weights never change. All we vary is what the model is " +
    "shown at inference time.\n\n" +
    "Full multimodal, with the real environmental values: 99.54.\n\n" +
    "Clamp the environment to the dataset mean - so it carries no per-image " +
    "information but is still a plausible reading: 93.93. That is a 6.19 point drop.\n\n" +
    "Fix it at a neutral 25 degrees and 60 per cent, a value the model has seen " +
    "mostly from healthy plants: 84.86.\n\n" +
    "Shuffle the environmental values across the test set - so every image gets a " +
    "reading that belongs to a different image, actively misleading rather than " +
    "merely uninformative: 78.30. A 21.7 point collapse.\n\n" +
    "H2 is strongly supported. A branch holding one twentieth of one per cent of the " +
    "parameters is load-bearing, not decorative. If you delete its input the model " +
    "falls over.\n\n" +
    "And notice the shuffled row is a deployment warning as much as a scientific " +
    "result: it is the number you get if a field sensor fails and reports garbage.");

/* =================================================================
   23 - PER-CLASS CONTRIBUTION
   ================================================================= */
figSlide(23, "the strongest evidence",
  "Where the environmental branch pays - and where it does not",
  "chart_env_contrib.png",
  "H3 SUPPORTED, exactly as predicted. +24.5 pp and +18.2 pp of recall on the two " +
  "late blights; exactly 0.00 pp on the four classes whose environmental envelopes " +
  "coincide.", SLATE)
  .addNotes(
    "If you remember one result from this talk, make it this one - not the accuracy " +
    "figure.\n\n" +
    "This is the per-class version of the ablation: how much recall each class loses " +
    "when the environmental input is destroyed.\n\n" +
    "Tomato late blight loses 24.5 percentage points. Potato late blight loses 18.2. " +
    "Those are the two visually mimetic classes - the ones we built the whole thing " +
    "for.\n\n" +
    "Potato healthy, tomato healthy, potato early blight and pepper bacterial spot " +
    "lose exactly zero. Not approximately zero. Zero.\n\n" +
    "Now, why does that matter so much? Consider what a label leak would look like. " +
    "If the model were simply inverting the environmental generator to read the class " +
    "off the temperature, removing the environment would damage every class, " +
    "including the healthy ones. It did not. The healthy classes were untouched - " +
    "which is exactly what must happen if the mechanism is the biological one, " +
    "because all three healthy classes were given the same distribution and so there " +
    "is nothing there to leak.\n\n" +
    "And this pattern was predicted in advance, from the Bhattacharyya separability " +
    "of the environmental distributions, before the ablation was run. A prediction " +
    "made first and confirmed afterwards is a categorically stronger form of " +
    "evidence than a pattern noticed after the fact.\n\n" +
    "That control exists only because we kept the three healthy classes separate " +
    "instead of merging them - a decision that looked at the time like it was only " +
    "making the task harder.");

/* =================================================================
   24 - SIGNIFICANCE
   ================================================================= */
figSlide(24, "the honest part",
  "Is the improvement over the image-only baseline statistically real?",
  "chart_significance.png",
  "H4 NOT SUPPORTED. +0.12 pp, 95 % CI [-0.06, +0.31] pp contains zero, " +
  "McNemar p = 0.263 on 20 discordant pairs. We report this as a negative result.",
  CLAY)
  .addNotes(
    "And here is the part that a lot of papers would have quietly left out.\n\n" +
    "The fused model beats the image-only baseline by 0.12 percentage points. Six " +
    "images. We tested whether that survives.\n\n" +
    "Bootstrap, ten thousand resamples of the paired predictions: the 95 per cent " +
    "interval on the difference runs from minus 0.06 to plus 0.31 percentage points. " +
    "It contains zero.\n\n" +
    "McNemar's test on the discordant pairs - the only images where the two models " +
    "disagree. There are twenty of them: thirteen where fusion is right and the " +
    "baseline is wrong, seven the other way. Chi-squared 1.25, p equals 0.263.\n\n" +
    "H4 is not supported, and we say so.\n\n" +
    "Two things to be precise about. First, this is a failure to detect a difference, " +
    "not a demonstration that none exists - with only twenty disagreements the test " +
    "has almost no power. Second, and more importantly: this does not contradict the " +
    "previous slide. The ablation and the baseline comparison are different questions. " +
    "The ablation asks whether the branch is doing work inside this model, and it " +
    "clearly is. This asks whether that work translates into an end-to-end win over " +
    "a separate model, and on this corpus it does not resolve. The next slide " +
    "explains why.");

/* =================================================================
   25 - SHORTCUT LEARNING
   ================================================================= */
figSlide(25, "the unanticipated finding",
  "The fusion model's image branch is weaker than the baseline's",
  "concept_shortcut.png",
  "This was not predicted. It is a textbook case of shortcut learning - and " +
  "identifying it is a result in its own right.", CLAY)
  .addNotes(
    "This is the single most revealing number in the study, and we did not predict " +
    "it.\n\n" +
    "Go back to the ablation. With the environment clamped to the mean, the fusion " +
    "model scores 93.93 per cent. The image-only baseline, which never had an " +
    "environmental input at all, scores 99.42 per cent on exactly the same rows. " +
    "The fusion model's image branch is roughly five and a half points WORSE than " +
    "the baseline's.\n\n" +
    "The explanation is shortcut learning. During training the optimiser exploits " +
    "whichever signal reduces the loss fastest. Because the synthetic environmental " +
    "values are drawn per class from separable distributions, they are an easier " +
    "route to the label than fine lesion morphology is. So the model took the " +
    "shortcut. Capacity that the baseline was forced to spend learning subtle " +
    "texture, the fusion model simply left unspent.\n\n" +
    "Three consequences. One: it bounds the claim. The environmental branch is not " +
    "adding independent evidence on top of a fully-trained image branch - it is " +
    "partially substituting for one. That is precisely why the end-to-end gain is " +
    "small.\n\n" +
    "Two: it predicts a deployment failure mode. If this system were fielded and its " +
    "sensor failed, accuracy would fall further than it would for a plain image " +
    "classifier. Any real deployment needs an environment-absent fallback path.\n\n" +
    "Three: it identifies the fix. Environmental dropout - randomly zeroing the " +
    "environmental input for some fraction of training batches - would force the " +
    "image branch to stay competent alone while still letting the head use the " +
    "environment when it is available. That is the highest-value single change " +
    "available to this project.\n\n" +
    "A study that reported only the headline accuracy would never have found this.");

/* =================================================================
   26 - COST
   ================================================================= */
figSlide(26, "what it costs",
  "Parameter budget and deployment profile",
  "chart_cost.png",
  "The second modality adds 2,464 parameters and no measurable latency. Whatever " +
  "you conclude about the benefit, the cost side of the ledger is essentially zero.",
  FOREST)
  .addNotes(
    "Briefly, the cost side.\n\n" +
    "4.84 million parameters total, of which the backbone is 4.01 million. The " +
    "environmental MLP is 2,464 parameters - five hundredths of one per cent.\n\n" +
    "Median CPU inference is 15.9 milliseconds per image, 95th percentile 20.3. The " +
    "checkpoint is under 20 megabytes, which fits comfortably on a mid-range phone.\n\n" +
    "The point of this slide is the asymmetry. Even if you are sceptical about how " +
    "much the environmental branch buys you, it costs essentially nothing to carry. " +
    "The interesting engineering question is not whether to include it - it is how " +
    "to train it so that it adds rather than substitutes.");

/* =================================================================
   27 - VERDICT
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "back to slide 6", "Verdict on the four hypotheses");
  const rows = [
    ["H1", "Accuracy above 99 %, no class below 0.98 F1", "SUPPORTED",
      "99.54 % test accuracy; lowest per-class F1 is 0.9925.", FOREST, "F2F8F3"],
    ["H2", "The environmental branch contributes", "STRONGLY SUPPORTED",
      "Clamping the environment costs 6.19 pp; shuffling it costs 21.72 pp.", FOREST, "F2F8F3"],
    ["H3", "The contribution concentrates in the mimetic pairs", "SUPPORTED, AS PREDICTED",
      "+24.50 pp and +18.18 pp on the late blights; +0.00 pp on four other classes.", FOREST, "F2F8F3"],
    ["H4", "The gain over the baseline exceeds sampling variation", "NOT SUPPORTED",
      "+0.12 pp; 95 % CI [-0.06, +0.31] pp contains zero; McNemar p = 0.263.", CLAY, "FBEFEF"],
  ];
  let y = 1.50;
  rows.forEach((r) => {
    s.addShape(pres.ShapeType.roundRect, {
      x: M, y: y, w: W - 2 * M, h: 1.14, fill: { color: r[5] },
      line: { color: r[4], width: 1.4 }, rectRadius: 0.09,
    });
    s.addShape(pres.ShapeType.ellipse, {
      x: M + 0.28, y: y + 0.30, w: 0.54, h: 0.54, fill: { color: r[4] },
      line: { color: r[4], width: 0 },
    });
    s.addText(r[0], {
      isTextBox: true, x: M + 0.28, y: y + 0.30, w: 0.54, h: 0.54,
      fontFace: BODY, fontSize: 13, bold: true, color: PAPER,
      align: "center", valign: "middle", margin: 0,
    });
    s.addText(r[1], {
      isTextBox: true, x: M + 1.06, y: y + 0.16, w: 6.1, h: 0.42,
      fontFace: BODY, fontSize: 14, bold: true, color: INK, margin: 0, valign: "middle",
    });
    s.addText(r[3], {
      isTextBox: true, x: M + 1.06, y: y + 0.58, w: 8.4, h: 0.42,
      fontFace: BODY, fontSize: 12, color: GREY, margin: 0, valign: "middle",
    });
    s.addText(r[2], {
      isTextBox: true, x: W - M - 3.5, y: y + 0.16, w: 3.2, h: 0.82,
      fontFace: BODY, fontSize: 13.5, bold: true, color: r[4],
      align: "right", margin: 0, valign: "middle",
    });
    y += 1.26;
  });
  pageNo(s, 27);
  s.addNotes(
    "The verdict table. Three supported, one not.\n\n" +
    "And I want to argue that this is a better outcome than four out of four would " +
    "have been. Four supported hypotheses on a corpus this clean would mean the " +
    "falsification conditions were too weak. H4 failing is the evidence that the " +
    "protocol had teeth.\n\n" +
    "The claim 'we improved accuracy by a fraction of a point' invites a reviewer to " +
    "check the significance test, which does not support it. The claim 'we " +
    "demonstrated that a late-fusion architecture measurably uses environmental " +
    "context, that the usage lands exactly where plant pathology predicts, and that " +
    "this corpus is too easy for the end-to-end benefit to be resolvable' is fully " +
    "supported by the evidence - and it points directly at the next experiment. " +
    "The second claim is the better contribution.");
}

/* =================================================================
   28 - THREATS TO VALIDITY
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "limitations", "Threats to validity, ranked by how much they matter",
    { kc: CLAY });
  cardGrid(s, [
    {
      tag: "threat 1  -  severe", tc: CLAY, fill: "FBEFEF", line: CLAY,
      h: "The environment is synthetic",
      b: "Values are sampled from literature-derived Gaussians, not measured in a " +
         "field. Real readings are noisier, correlated in time, and often outside " +
         "the documented optimum. Every environmental result here is conditional on " +
         "the generator being a fair model of reality.",
      bfs: 12,
    },
    {
      tag: "threat 2  -  moderate", tc: CLAY, h: "The corpus is laboratory-style",
      b: "PlantifyDr images are single detached leaves, centred, evenly lit, plain " +
         "background. External validity to a phone photo taken in a field is " +
         "unestablished, and the visual task is near-saturated - which is itself why " +
         "H4 could not resolve.",
      bfs: 12,
    },
    {
      tag: "threat 3  -  moderate", tc: CLAY, h: "The test set is too small",
      b: "4,829 images and 22 errors. Detecting a 0.12 pp difference at 80 % power " +
         "would need on the order of 10^5 test images. The negative result on H4 is " +
         "a power limitation, not a demonstration of no effect.",
      bfs: 12,
    },
  ], { y: 1.48, h: 2.60, hh: 0.46 });

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 4.32, w: W - 2 * M, h: 2.42, fill: { color: MIST },
    line: { color: LINE, width: 1 }, rectRadius: 0.10,
  });
  s.addText("What we checked, so that these are the only threats", {
    isTextBox: true, x: M + 0.32, y: 4.54, w: 8, h: 0.34, fontFace: HEAD,
    fontSize: 16, bold: true, color: INK, margin: 0, valign: "middle",
  });
  s.addText([
    { text: "No leakage between splits", options: { bullet: true, bold: true, color: INK, breakLine: false } },
    { text: " - the split is stratified on the label, written to disk, and every model reads the same file.", options: { color: GREY, breakLine: true } },
    { text: "The comparison is genuinely paired", options: { bullet: true, bold: true, color: INK, breakLine: false } },
    { text: " - the baseline was re-scored on the identical test rows, in the same order, after a label-ordering bug was found and fixed.", options: { color: GREY, breakLine: true } },
    { text: "The environmental branch is not simply inverting the generator", options: { bullet: true, bold: true, color: INK, breakLine: false } },
    { text: " - if it were, ablating it would damage the healthy classes too. It does not.", options: { color: GREY, breakLine: false } },
  ], {
    isTextBox: true, x: M + 0.32, y: 4.96, w: W - 2 * M - 0.64, h: 1.68,
    fontFace: BODY, fontSize: 12.5, margin: 0, valign: "top", paraSpaceAfter: 6,
  });
  pageNo(s, 28);
  s.addNotes(
    "Three threats, ranked.\n\n" +
    "Threat one is severe and I have flagged it twice already: the environment is " +
    "synthetic. Real sensor data is noisier, autocorrelated in time, and frequently " +
    "sits outside the documented optimum because plants get diseased in conditions " +
    "that are merely tolerable, not ideal. Every environmental result in this talk " +
    "is conditional on the generator being a fair model of reality, and validating " +
    "that requires field data we do not have.\n\n" +
    "Threat two: the corpus is laboratory-style. Detached leaves on plain " +
    "backgrounds. That is also why the visual task is nearly saturated, which is why " +
    "H4 could never have resolved on this data.\n\n" +
    "Threat three: statistical power. To detect a 0.12 point difference at 80 per " +
    "cent power you would need on the order of a hundred thousand test images. We " +
    "have five thousand.\n\n" +
    "The bottom panel lists what we did check, so that these three are the only " +
    "threats I am asking you to hold against the work.");
}

/* =================================================================
   29 - FUTURE WORK
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: PAPER };
  kickerTitle(s, "next", "What the results point at, in priority order");
  cardGrid(s, [
    {
      tag: "priority 1", tc: SLATE, fill: "EFF3F8", line: SLATE,
      h: "Environmental dropout",
      b: "Randomly zero the environmental input for a fraction of training batches. " +
         "Forces the image branch to stay competent alone, directly attacking the " +
         "shortcut identified on slide 25. Cheapest, highest-value change available.",
      bfs: 12,
    },
    {
      tag: "priority 2", tc: SLATE, h: "Real sensor data",
      b: "Pair images with contemporaneous field readings, even for a single season " +
         "and a single site. This is the only thing that converts the environmental " +
         "result from conditional to unconditional.", bfs: 12,
    },
    {
      tag: "priority 3", tc: SLATE, h: "A harder corpus",
      b: "In-field photographs with cluttered backgrounds and variable lighting. " +
         "The conditions under which fusion should matter are absent from PlantifyDr " +
         "by construction.", bfs: 12,
    },
    {
      tag: "priority 4", tc: GREY, h: "Cross-modal attention",
      b: "Let the image features gate the environmental ones rather than simply " +
         "concatenating. Only worth doing after priority 1 - otherwise it makes the " +
         "shortcut easier, not harder.", bfs: 12,
    },
    {
      tag: "priority 5", tc: GREY, h: "Grad-CAM and explainability",
      b: "An advisory tool that cannot show a farmer which part of the leaf drove " +
         "the call will not be trusted. Cheap to add, high value in the field.",
      bfs: 12,
    },
    {
      tag: "priority 6", tc: GREY, h: "Richer environment",
      b: "Soil moisture, leaf wetness duration, rainfall, and time-series rather " +
         "than a point reading. Leaf wetness duration in particular is the standard " +
         "predictor in blight forecasting models.", bfs: 12,
    },
  ], { y: 1.50, h: 2.44, gap: 0.26, hh: 0.44 });
  pageNo(s, 29);
  s.addNotes(
    "Six things, in the order I would actually do them.\n\n" +
    "Priority one falls straight out of the shortcut-learning finding: environmental " +
    "dropout. It is a handful of lines of code and it directly attacks the mechanism " +
    "we identified. If I could run one more experiment, it would be this one, and I " +
    "would expect the clamped-environment number to move from 93.9 back up towards " +
    "the baseline's 99.4 while keeping the ablation gap.\n\n" +
    "Priority two is real sensor data. Everything environmental in this talk is " +
    "conditional until someone does this.\n\n" +
    "Priority three, a harder corpus - because we have shown the mechanism works, " +
    "but the conditions under which it would matter are absent from PlantifyDr by " +
    "construction.\n\n" +
    "I want to flag priority four specifically. Cross-modal attention is the obvious " +
    "architectural next step, and it is the wrong thing to do first. A stronger " +
    "fusion mechanism, without environmental dropout, would make the shortcut easier " +
    "to take, not harder.");
}

/* =================================================================
   30 - THE CLAIM
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: INK };
  s.addText("THE CLAIM THIS WORK IS ENTITLED TO MAKE", {
    isTextBox: true, x: M, y: 0.92, w: W - 2 * M, h: 0.34, fontFace: BODY,
    fontSize: 11, bold: true, color: MOSS, charSpacing: 1.6, margin: 0,
  });
  s.addText(
    "A late-fusion CNN + MLP architecture on a nine-class PlantifyDr subset reaches " +
    "99.54 % test accuracy with a macro F1 of 0.9957. Controlled ablation shows the " +
    "environmental branch is load-bearing: destroying the signal costs 6.2 to 21.7 " +
    "percentage points. That contribution is concentrated in the two visually " +
    "mimetic late blights (+24.5 and +18.2 pp of recall) and is exactly zero for " +
    "the classes whose environmental envelopes coincide - matching a prediction made " +
    "before the ablation was run.",
    {
      isTextBox: true, x: M, y: 1.44, w: W - 2 * M - 0.4, h: 2.60,
      fontFace: HEAD, fontSize: 21, color: PAPER, margin: 0, valign: "top",
      lineSpacing: 32,
    });
  s.addText(
    "The end-to-end improvement over an image-only baseline is +0.12 pp and is not " +
    "statistically distinguishable from zero on a test set of this size. We report " +
    "that as a negative result, and we identify the reason: the corpus is too easy, " +
    "and the fusion model has learned to substitute the environmental shortcut for " +
    "visual competence rather than to add to it.",
    {
      isTextBox: true, x: M, y: 4.20, w: W - 2 * M - 0.4, h: 1.50,
      fontFace: BODY, fontSize: 15, color: CHALK, margin: 0, valign: "top",
      lineSpacing: 24,
    });
  s.addShape(pres.ShapeType.line, {
    x: M, y: 5.86, w: 2.2, h: 0, line: { color: FOREST, width: 2.5 },
  });
  s.addText(
    "Mechanism demonstrated. Magnitude unresolved. Next experiment identified.",
    {
      isTextBox: true, x: M, y: 6.06, w: W - 2 * M, h: 0.44, fontFace: BODY,
      fontSize: 15, bold: true, italic: true, color: MOSS, margin: 0,
      valign: "middle",
    });
  pageNo(s, 30);
  s.addNotes(
    "This is the paragraph I would be willing to defend line by line.\n\n" +
    "Read it slowly if you want - it is deliberately written so that every clause " +
    "maps onto a specific piece of evidence in this talk.\n\n" +
    "And the bottom line: mechanism demonstrated, magnitude unresolved, next " +
    "experiment identified. I would rather present that than a number I could not " +
    "defend.");
}

/* =================================================================
   31 - Q&A
   ================================================================= */
{
  const s = pres.addSlide();
  s.background = { color: INK };
  s.addText("Thank you", {
    isTextBox: true, x: M, y: 1.60, w: 8, h: 1.0, fontFace: HEAD,
    fontSize: 48, bold: true, color: PAPER, margin: 0, valign: "middle",
  });
  s.addText("Questions welcome - particularly on the synthetic environment.", {
    isTextBox: true, x: M, y: 2.66, w: 9.5, h: 0.5, fontFace: BODY,
    fontSize: 17, color: MOSS, margin: 0, valign: "middle",
  });

  const items = [
    ["Adhithyaa Paramasivam", "author"],
    ["PlantifyDr  (lavaman151, Kaggle)", "dataset"],
    ["Seed 42, splits + checkpoint released", "reproducibility"],
    ["99.54 % / 0.9957 macro F1 / 22 errors", "headline"],
  ];
  const gap = 0.30;
  const w = (W - 2 * M - gap * 3) / 4;
  items.forEach((it, i) => {
    const x = M + i * (w + gap);
    s.addShape(pres.ShapeType.roundRect, {
      x: x, y: 3.86, w: w, h: 1.24, fill: { color: "16321F" },
      line: { color: "27452F", width: 1 }, rectRadius: 0.09,
    });
    s.addText(it[1].toUpperCase(), {
      isTextBox: true, x: x + 0.22, y: 4.04, w: w - 0.44, h: 0.26,
      fontFace: BODY, fontSize: 9.5, bold: true, color: MOSS,
      charSpacing: 1.2, margin: 0, valign: "middle",
    });
    s.addText(it[0], {
      isTextBox: true, x: x + 0.22, y: 4.34, w: w - 0.44, h: 0.62,
      fontFace: BODY, fontSize: 13, color: PAPER, margin: 0, valign: "top",
    });
  });
  s.addText(
    "Backup slides follow: per-class metrics, the environmental generator " +
    "specification, and the full error enumeration.",
    {
      isTextBox: true, x: M, y: 5.50, w: W - 2 * M, h: 0.4, fontFace: BODY,
      fontSize: 12, italic: true, color: GREY, margin: 0, valign: "middle",
    });
  pageNo(s, 31);
  s.addNotes(
    "Thank you. I am happy to take questions, and I would genuinely welcome pushback " +
    "on the synthetic environment - it is the part of this work I am least " +
    "comfortable with and the part where an outside perspective would help most.\n\n" +
    "Anticipated questions and short answers:\n\n" +
    "'Isn't the environment just a label in disguise?' - Partly, yes, and that is " +
    "the honest reading of the 58.89 per cent environment-only result. The defence " +
    "is the per-class ablation: a pure label leak would damage every class equally " +
    "when removed. It damaged only the two the biology predicts.\n\n" +
    "'Why not merge the healthy classes?' - Because keeping them separate gave us " +
    "the control that makes the previous answer possible.\n\n" +
    "'Why EfficientNet-B0 and not a ViT?' - Parameter budget and deployment target. " +
    "A ViT on 32k images would also need far more aggressive augmentation.\n\n" +
    "'99.5 per cent sounds too good.' - It is, for real-world use. The corpus is " +
    "laboratory-style. That is threat two on the limitations slide, and it is why " +
    "I would not quote this number as a field accuracy.");
}

/* =================================================================
   BACKUP SLIDES
   ================================================================= */
figSlide(32, "backup", "Per-class precision, recall and F1",
  "chart_per_class_prf.png", null, null, { top: 1.34 });
figSlide(33, "backup", "Calibration and confidence separation", "chart_calibration.png",
  null, null, { top: 1.40 });
figSlide(34, "backup", "Parameter budget and latency", "chart_cost.png",
  null, null, { top: 1.50 });

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote " + OUT));
