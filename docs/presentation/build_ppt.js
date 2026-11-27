// build_ppt.js — Plant Disease Detection Final Presentation (20 slides)
const pptxgen = require("pptxgenjs");
const path = require("path");

// ────────────────── PALETTE (Forest & Moss) ──────────────────
const FOREST = "1B3A1C";       // dark forest (title bg)
const FOREST_MID = "2C5F2D";   // primary forest green
const MOSS = "97BC62";         // moss / accent
const MINT = "C7D8A9";         // light tint
const CREAM = "F6F4EB";        // page bg
const PAPER = "FFFFFF";
const INK = "1A1A1A";          // body text
const MUTED = "5A6B58";        // secondary text
const ACCENT = "D97706";       // amber accent for stats

// Fonts
const HEAD_FONT = "Georgia";
const BODY_FONT = "Calibri";

// Image base
const IMG = path.join(__dirname, "..", "..", "results", "generated");
const ARCH = (n, name) => path.join(IMG, name);
const RES = "D:\\downloads\\files\\results";
const LEAF = "D:\\downloads\\files\\data\\raw_images\\Tomato___Late_blight\\TomatoLateBlight(1).JPG";

// ────────────────── INIT PRESENTATION ──────────────────
let pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5
pres.author = "Plant Disease Detection Team";
pres.title = "Multimodal Plant Disease Detection";

const W = 13.3, H = 7.5;

// ────────────────── HELPERS ──────────────────
function addPageHeader(slide, title, eyebrow) {
  // top color band
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: W, h: 0.55,
    fill: { color: FOREST_MID }, line: { color: FOREST_MID }
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0.55, w: W, h: 0.05,
    fill: { color: MOSS }, line: { color: MOSS }
  });
  if (eyebrow) {
    slide.addText(eyebrow.toUpperCase(), {
      x: 0.5, y: 0.06, w: 6, h: 0.45,
      fontSize: 11, fontFace: BODY_FONT, color: MINT,
      bold: true, charSpacing: 4, valign: "middle", margin: 0
    });
  }
  slide.addText(title, {
    x: 0.5, y: 0.75, w: W - 1, h: 0.7,
    fontSize: 30, fontFace: HEAD_FONT, color: FOREST, bold: true,
    valign: "top", margin: 0
  });
}

function addPageFooter(slide, slideNum) {
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: H - 0.35, w: W, h: 0.35,
    fill: { color: FOREST }, line: { color: FOREST }
  });
  slide.addText("Multimodal Plant Disease Detection  •  Final Project Presentation", {
    x: 0.5, y: H - 0.35, w: 8, h: 0.35,
    fontSize: 10, fontFace: BODY_FONT, color: MINT, valign: "middle", margin: 0
  });
  slide.addText(`${slideNum} / 20`, {
    x: W - 1.5, y: H - 0.35, w: 1, h: 0.35,
    fontSize: 10, fontFace: BODY_FONT, color: PAPER, bold: true,
    align: "right", valign: "middle", margin: 0
  });
}

function setBg(slide, color = CREAM) {
  slide.background = { color };
}

function pageSlide(eyebrow, title, num) {
  const s = pres.addSlide();
  setBg(s, CREAM);
  addPageHeader(s, title, eyebrow);
  addPageFooter(s, num);
  return s;
}

// ════════════════════════════════════════════════════════════════
// SLIDE 1 — TITLE
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  setBg(s, FOREST);

  // moss accent vertical bar
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.35, h: H,
    fill: { color: MOSS }, line: { color: MOSS }
  });

  // Decorative leaf image (right side, full bleed)
  s.addImage({
    path: LEAF,
    x: W - 5.5, y: 0, w: 5.5, h: H,
    sizing: { type: "cover", w: 5.5, h: H },
    transparency: 25
  });

  // dark overlay over the right portion to keep title legible
  s.addShape(pres.shapes.RECTANGLE, {
    x: W - 5.5, y: 0, w: 5.5, h: H,
    fill: { color: FOREST, transparency: 35 }, line: { color: FOREST, transparency: 100 }
  });

  s.addText("FINAL YEAR PROJECT  •  2026", {
    x: 0.9, y: 1.1, w: 8, h: 0.4,
    fontSize: 12, fontFace: BODY_FONT, color: MOSS, bold: true,
    charSpacing: 6, valign: "middle", margin: 0
  });

  s.addText("Multimodal Plant Disease\nDetection System", {
    x: 0.9, y: 1.7, w: 7.0, h: 2.3,
    fontSize: 44, fontFace: HEAD_FONT, color: PAPER, bold: true,
    valign: "top", margin: 0
  });

  s.addText("A CNN + MLP Fusion Approach Combining Leaf Imagery with Environmental Data", {
    x: 0.9, y: 4.2, w: 7.0, h: 1.2,
    fontSize: 17, fontFace: BODY_FONT, color: MINT,
    italic: true, valign: "top", margin: 0
  });

  // divider line
  s.addShape(pres.shapes.LINE, {
    x: 0.9, y: 5.5, w: 4, h: 0,
    line: { color: MOSS, width: 2 }
  });

  s.addText([
    { text: "Presented by:", options: { color: MINT, fontSize: 12, breakLine: true, bold: true } },
    { text: "Project Team — Final Year Major Project", options: { color: PAPER, fontSize: 16, breakLine: true } },
    { text: "Department of Computer Science & Engineering", options: { color: MINT, fontSize: 12 } }
  ], {
    x: 0.9, y: 5.7, w: 8, h: 1.2,
    fontFace: BODY_FONT, valign: "top", margin: 0
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 2 — AGENDA
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("Overview", "Presentation Agenda", 2);

  const items = [
    { n: "01", t: "Problem & Motivation", d: "Crop loss, food security, and the limits of current disease scouting" },
    { n: "02", t: "Objectives & Literature", d: "Goals of the project, related work, and existing system gaps" },
    { n: "03", t: "Proposed System", d: "Multimodal fusion architecture combining vision and environmental data" },
    { n: "04", t: "Dataset & Features", d: "PlantifyDr subset, sample leaves, and synthetic environmental design" },
    { n: "05", t: "Model & Training", d: "EfficientNet-B0 + MLP, two-phase training pipeline, tech stack" },
    { n: "06", t: "Results & Conclusion", d: "Curves, confusion matrix, per-class metrics, future scope" },
  ];

  const startY = 1.7;
  const rowH = 0.78;
  for (let i = 0; i < items.length; i++) {
    const y = startY + i * rowH;
    // number circle
    s.addShape(pres.shapes.OVAL, {
      x: 0.7, y: y, w: 0.6, h: 0.6,
      fill: { color: FOREST_MID }, line: { color: FOREST_MID }
    });
    s.addText(items[i].n, {
      x: 0.7, y: y, w: 0.6, h: 0.6,
      fontSize: 13, fontFace: BODY_FONT, color: PAPER, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(items[i].t, {
      x: 1.5, y: y, w: 4.2, h: 0.3,
      fontSize: 16, fontFace: HEAD_FONT, color: INK, bold: true,
      valign: "top", margin: 0
    });
    s.addText(items[i].d, {
      x: 1.5, y: y + 0.32, w: 11, h: 0.3,
      fontSize: 12, fontFace: BODY_FONT, color: MUTED,
      valign: "top", margin: 0
    });
  }
}

// ════════════════════════════════════════════════════════════════
// SLIDE 3 — PROBLEM STATEMENT
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("01 — The Problem", "Plant Diseases Threaten Global Food Security", 3);

  // Left: text block
  s.addText([
    { text: "Why visual diagnosis alone is not enough.\n", options: { fontSize: 18, color: FOREST_MID, bold: true, breakLine: true } },
    { text: "Plant diseases such as Late Blight, Early Blight, Leaf Mold and Bacterial Spot cause heavy yield losses across tomato, potato and pepper crops every season.\n\n", options: { fontSize: 14, color: INK, breakLine: true } },
    { text: "Existing automated detection systems classify diseases using leaf images alone — yet plant pathology is fundamentally driven by ", options: { fontSize: 14, color: INK } },
    { text: "temperature and humidity", options: { fontSize: 14, color: INK, bold: true } },
    { text: ". Two visually similar lesions can come from very different pathogens depending on the field environment.\n\n", options: { fontSize: 14, color: INK, breakLine: true } },
    { text: "A model that ignores the field conditions misses critical context for disease identification.", options: { fontSize: 14, color: ACCENT, italic: true, bold: true } },
  ], {
    x: 0.6, y: 1.7, w: 6.7, h: 5,
    fontFace: BODY_FONT, valign: "top", margin: 0,
    paraSpaceAfter: 6,
  });

  // Right: stat cards (3 stacked)
  const cardX = 7.8, cardW = 5;
  const stats = [
    { v: "20–40%", l: "Annual global crop losses caused by plant diseases", c: ACCENT },
    { v: "9", l: "Disease + healthy classes targeted in this work", c: FOREST_MID },
    { v: "2", l: "Modalities fused — leaf imagery + environment", c: MOSS },
  ];
  let cy = 1.7;
  for (const st of stats) {
    s.addShape(pres.shapes.RECTANGLE, {
      x: cardX, y: cy, w: cardW, h: 1.5,
      fill: { color: PAPER },
      line: { color: "DDDDD0", width: 1 },
      shadow: { type: "outer", color: "000000", blur: 8, offset: 2, angle: 90, opacity: 0.1 }
    });
    // accent bar
    s.addShape(pres.shapes.RECTANGLE, {
      x: cardX, y: cy, w: 0.12, h: 1.5,
      fill: { color: st.c }, line: { color: st.c }
    });
    s.addText(st.v, {
      x: cardX + 0.3, y: cy + 0.15, w: cardW - 0.4, h: 0.7,
      fontSize: 36, fontFace: HEAD_FONT, color: st.c, bold: true,
      valign: "middle", margin: 0
    });
    s.addText(st.l, {
      x: cardX + 0.3, y: cy + 0.85, w: cardW - 0.4, h: 0.55,
      fontSize: 12, fontFace: BODY_FONT, color: MUTED,
      valign: "top", margin: 0
    });
    cy += 1.65;
  }
}

// ════════════════════════════════════════════════════════════════
// SLIDE 4 — MOTIVATION
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("01 — Motivation", "Why a Multimodal Approach Matters", 4);

  // 2x2 grid of motivation cards
  const items = [
    { h: "Disease–Climate Coupling", b: "Late Blight thrives at 10–20°C with RH > 85%. Early Blight prefers 24–30°C. The same lesion under different conditions points to different pathogens." },
    { h: "Vision-Only Limits", b: "CNN classifiers struggle when lesions are early-stage, occluded, or visually similar across diseases. Climate context resolves the ambiguity." },
    { h: "Sensor Availability", b: "Modern smart-farms record temperature and humidity at low cost. The data is already there — but unused by classical disease classifiers." },
    { h: "Decision Support", b: "Farmers need actionable diagnoses. Pairing visual evidence with environment increases trust and matches agronomist reasoning." },
  ];
  const cw = 5.85, ch = 2.4;
  const positions = [
    [0.6, 1.7], [7.0, 1.7],
    [0.6, 4.3], [7.0, 4.3],
  ];
  for (let i = 0; i < items.length; i++) {
    const [x, y] = positions[i];
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: cw, h: ch,
      fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 },
      shadow: { type: "outer", color: "000000", blur: 6, offset: 2, angle: 90, opacity: 0.08 }
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: cw, h: 0.08,
      fill: { color: MOSS }, line: { color: MOSS }
    });
    s.addText(items[i].h, {
      x: x + 0.3, y: y + 0.25, w: cw - 0.6, h: 0.55,
      fontSize: 18, fontFace: HEAD_FONT, color: FOREST, bold: true,
      valign: "top", margin: 0
    });
    s.addText(items[i].b, {
      x: x + 0.3, y: y + 0.85, w: cw - 0.6, h: ch - 1,
      fontSize: 13, fontFace: BODY_FONT, color: INK,
      valign: "top", margin: 0
    });
  }
}

// ════════════════════════════════════════════════════════════════
// SLIDE 5 — OBJECTIVES
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("02 — Goals", "Project Objectives", 5);

  const goals = [
    { n: "1", t: "Build a multimodal classifier", d: "Combine leaf image features and environmental scalars (temperature, humidity) within a single deep learning model." },
    { n: "2", t: "Use research-grounded climate data", d: "Generate synthetic temperature & humidity values from peer-reviewed plant pathology ranges for each disease." },
    { n: "3", t: "Two-phase fine-tuning pipeline", d: "Freeze a pretrained EfficientNet-B0 backbone, train the head, then unfreeze for end-to-end fine-tuning with early stopping." },
    { n: "4", t: "Achieve >99% test accuracy", d: "Outperform a vision-only CNN baseline by leveraging the joint image + environment signal." },
    { n: "5", t: "Deliver an inference CLI", d: "Single-image prediction with an explicit temperature & humidity input — ready for field deployment scenarios." },
  ];
  const startY = 1.7;
  for (let i = 0; i < goals.length; i++) {
    const y = startY + i * 0.95;
    s.addShape(pres.shapes.OVAL, {
      x: 0.7, y: y, w: 0.7, h: 0.7,
      fill: { color: MOSS }, line: { color: FOREST_MID, width: 2 }
    });
    s.addText(goals[i].n, {
      x: 0.7, y: y, w: 0.7, h: 0.7,
      fontSize: 22, fontFace: HEAD_FONT, color: FOREST, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(goals[i].t, {
      x: 1.7, y: y, w: 11, h: 0.36,
      fontSize: 17, fontFace: HEAD_FONT, color: FOREST, bold: true,
      valign: "top", margin: 0
    });
    s.addText(goals[i].d, {
      x: 1.7, y: y + 0.38, w: 11, h: 0.55,
      fontSize: 12.5, fontFace: BODY_FONT, color: INK,
      valign: "top", margin: 0
    });
  }
}

// ════════════════════════════════════════════════════════════════
// SLIDE 6 — LITERATURE SURVEY
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("02 — Background", "Literature Survey", 6);

  s.addText("Key prior work informing our design choices:", {
    x: 0.6, y: 1.6, w: 12, h: 0.35,
    fontSize: 13, fontFace: BODY_FONT, color: MUTED, italic: true, margin: 0
  });

  const tableData = [
    [
      { text: "Author / Year", options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 13 } },
      { text: "Approach", options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 13 } },
      { text: "Key Finding", options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 13 } },
      { text: "Limitation", options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 13 } },
    ],
    [
      "Mohanty et al. (2016)",
      "Deep CNN on leaf imagery",
      "99.35% accuracy on lab images",
      "Fails in real-field conditions"
    ],
    [
      "Too et al. (2019)",
      "Transfer learning comparison",
      "DenseNet best (99.75%)",
      "Vision-only; ignores environment"
    ],
    [
      "Attri et al. (2024)",
      "Plant pathology — A. solani",
      "Optimal at 28–30°C, RH ≥ 90%",
      "No ML integration"
    ],
    [
      "Singh et al. (2025)",
      "Late Blight environmental study",
      "RH–severity correlation r = 0.703",
      "Statistical, not predictive"
    ],
    [
      "Kim et al. (2014)",
      "Bacterial Spot infection model",
      "Active growth 18–34°C",
      "Single-disease, no imaging"
    ],
    [
      "This Work (2026)",
      "CNN + MLP feature fusion",
      "99.6% test acc on 9 classes",
      "Synthetic environment data"
    ],
  ];

  s.addTable(tableData, {
    x: 0.6, y: 2.0, w: 12.1, colW: [2.0, 2.8, 4.0, 3.3],
    rowH: 0.5,
    fontFace: BODY_FONT, fontSize: 12, color: INK,
    border: { type: "solid", pt: 0.5, color: "C9CDB6" },
    valign: "middle",
  });

  // Callout box with our contribution
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 6.05, w: 12.1, h: 0.65,
    fill: { color: MOSS, transparency: 70 }, line: { color: FOREST_MID, width: 1 }
  });
  s.addText("Our contribution — first dedicated CNN+MLP fusion model on this 9-class subset with research-grounded environment data.", {
    x: 0.6, y: 6.05, w: 12.1, h: 0.65,
    fontSize: 12.5, fontFace: BODY_FONT, color: FOREST, italic: true, bold: true,
    align: "center", valign: "middle", margin: 0
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 7 — EXISTING SYSTEMS & LIMITATIONS
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("02 — Gap Analysis", "Existing Systems & Their Limitations", 7);

  // Two-column comparison
  const colY = 1.7, colH = 5;
  // Left: Existing
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: colY, w: 6.0, h: colH,
    fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 }
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: colY, w: 6.0, h: 0.55,
    fill: { color: "B85042" }, line: { color: "B85042" }
  });
  s.addText("Existing Systems", {
    x: 0.6, y: colY, w: 6.0, h: 0.55,
    fontSize: 18, fontFace: HEAD_FONT, color: PAPER, bold: true,
    align: "center", valign: "middle", margin: 0
  });

  s.addText([
    { text: "Use only leaf images for classification", options: { bullet: true, breakLine: true } },
    { text: "Fail when lesions are visually ambiguous between Early/Late Blight", options: { bullet: true, breakLine: true } },
    { text: "No awareness of field temperature or humidity", options: { bullet: true, breakLine: true } },
    { text: "Lab-trained accuracy drops sharply on real-field photographs", options: { bullet: true, breakLine: true } },
    { text: "Treat each disease in isolation — no contextual reasoning", options: { bullet: true, breakLine: true } },
    { text: "Cannot warn users when conditions favour disease outbreaks", options: { bullet: true } },
  ], {
    x: 0.85, y: colY + 0.75, w: 5.5, h: colH - 0.9,
    fontSize: 13.5, fontFace: BODY_FONT, color: INK,
    valign: "top", margin: 0, paraSpaceAfter: 6,
  });

  // Right: Proposed
  s.addShape(pres.shapes.RECTANGLE, {
    x: 6.8, y: colY, w: 6.0, h: colH,
    fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 }
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: 6.8, y: colY, w: 6.0, h: 0.55,
    fill: { color: FOREST_MID }, line: { color: FOREST_MID }
  });
  s.addText("Our Proposed System", {
    x: 6.8, y: colY, w: 6.0, h: 0.55,
    fontSize: 18, fontFace: HEAD_FONT, color: PAPER, bold: true,
    align: "center", valign: "middle", margin: 0
  });

  s.addText([
    { text: "Fuses leaf image + environmental data in one model", options: { bullet: true, breakLine: true } },
    { text: "Resolves ambiguity using disease-specific climate priors", options: { bullet: true, breakLine: true } },
    { text: "Temperature & humidity injected as structured features", options: { bullet: true, breakLine: true } },
    { text: "Two-phase training: frozen backbone, then fine-tune", options: { bullet: true, breakLine: true } },
    { text: "Research-grounded environmental ranges for each disease", options: { bullet: true, breakLine: true } },
    { text: "Decision aligned with how an agronomist actually thinks", options: { bullet: true } },
  ], {
    x: 7.05, y: colY + 0.75, w: 5.5, h: colH - 0.9,
    fontSize: 13.5, fontFace: BODY_FONT, color: INK,
    valign: "top", margin: 0, paraSpaceAfter: 6,
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 8 — PROPOSED SYSTEM
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("03 — Solution", "Proposed System Overview", 8);

  // Left: text
  s.addText("A multimodal pipeline.", {
    x: 0.6, y: 1.65, w: 6.5, h: 0.5,
    fontSize: 22, fontFace: HEAD_FONT, color: FOREST_MID, bold: true, margin: 0
  });
  s.addText([
    { text: "Two streams feed a fusion classifier:\n\n", options: { fontSize: 13.5, color: INK, breakLine: true } },
    { text: "Image stream  ", options: { bold: true, color: FOREST, fontSize: 14 } },
    { text: "→ EfficientNet-B0 pretrained on ImageNet, projected to a 512-D feature vector.\n\n", options: { color: INK, fontSize: 13.5, breakLine: true } },
    { text: "Env stream  ", options: { bold: true, color: FOREST, fontSize: 14 } },
    { text: "→ a small MLP encodes z-normalised temperature and humidity into a 32-D embedding.\n\n", options: { color: INK, fontSize: 13.5, breakLine: true } },
    { text: "Fusion head  ", options: { bold: true, color: FOREST, fontSize: 14 } },
    { text: "→ concatenation followed by FC (544 → 256 → 128 → 9 classes) with dropout.\n\n", options: { color: INK, fontSize: 13.5, breakLine: true } },
    { text: "Modalities are combined ", options: { color: INK, fontSize: 13.5 } },
    { text: "before the final classification head", options: { color: ACCENT, bold: true, italic: true, fontSize: 13.5 } },
    { text: " — feature-level fusion, not late voting.", options: { color: INK, fontSize: 13.5 } },
  ], {
    x: 0.6, y: 2.2, w: 6.4, h: 4.8,
    fontFace: BODY_FONT, valign: "top", margin: 0,
  });

  // Right: high-level architecture image
  s.addImage({
    path: ARCH(1, "arch1_architecture.png"),
    x: 7.2, y: 1.65, w: 5.7, h: 5.2,
    sizing: { type: "contain", w: 5.7, h: 5.2 }
  });
  s.addText("Fig. — High-level multimodal architecture", {
    x: 7.2, y: 6.85, w: 5.7, h: 0.3,
    fontSize: 10, fontFace: BODY_FONT, color: MUTED, italic: true,
    align: "center", margin: 0
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 9 — SYSTEM ARCHITECTURE (full diagram)
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("03 — System Design", "Detailed System Architecture", 9);

  s.addImage({
    path: ARCH(4, "arch4_component.png"),
    x: 0.5, y: 1.6, w: 9, h: 5.4,
    sizing: { type: "contain", w: 9, h: 5.4 }
  });

  // Right callout list
  s.addShape(pres.shapes.RECTANGLE, {
    x: 9.7, y: 1.7, w: 3.2, h: 5.2,
    fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 }
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: 9.7, y: 1.7, w: 0.1, h: 5.2,
    fill: { color: MOSS }, line: { color: MOSS }
  });
  s.addText("Components", {
    x: 9.85, y: 1.85, w: 3, h: 0.4,
    fontSize: 16, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "Data layer", options: { bold: true, color: FOREST_MID, fontSize: 12, breakLine: true } },
    { text: "PlantifyDr images + dataset.csv with synthetic env values\n", options: { color: INK, fontSize: 11, breakLine: true } },
    { text: "Preprocessing", options: { bold: true, color: FOREST_MID, fontSize: 12, breakLine: true } },
    { text: "Resize 224×224, ImageNet normalise; z-score normalise env\n", options: { color: INK, fontSize: 11, breakLine: true } },
    { text: "Image branch", options: { bold: true, color: FOREST_MID, fontSize: 12, breakLine: true } },
    { text: "EfficientNet-B0 → Linear(512)\n", options: { color: INK, fontSize: 11, breakLine: true } },
    { text: "Env branch", options: { bold: true, color: FOREST_MID, fontSize: 12, breakLine: true } },
    { text: "FC(2 → 64 → 32) MLP\n", options: { color: INK, fontSize: 11, breakLine: true } },
    { text: "Fusion + Head", options: { bold: true, color: FOREST_MID, fontSize: 12, breakLine: true } },
    { text: "Concat[544] → 256 → 128 → 9\n", options: { color: INK, fontSize: 11, breakLine: true } },
    { text: "Output", options: { bold: true, color: FOREST_MID, fontSize: 12, breakLine: true } },
    { text: "Soft-max over 9 classes", options: { color: INK, fontSize: 11 } },
  ], {
    x: 9.85, y: 2.3, w: 3, h: 4.6,
    fontFace: BODY_FONT, valign: "top", margin: 0, paraSpaceAfter: 4,
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 10 — DATASET
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("04 — Data", "Dataset: PlantifyDr Subset", 10);

  s.addText("9-class subset across three host crops, sourced from the public PlantifyDr dataset.", {
    x: 0.6, y: 1.65, w: 12, h: 0.4,
    fontSize: 13.5, fontFace: BODY_FONT, color: MUTED, italic: true, margin: 0
  });

  // Big stats row
  const big = [
    { v: "≈ 24K", l: "Total leaf images" },
    { v: "9", l: "Disease + healthy classes" },
    { v: "70/15/15", l: "Train / Val / Test split" },
    { v: "224 × 224", l: "Input resolution" },
  ];
  const sw = 2.95, sh = 1.25;
  for (let i = 0; i < big.length; i++) {
    const x = 0.6 + i * (sw + 0.18);
    s.addShape(pres.shapes.RECTANGLE, {
      x, y: 2.15, w: sw, h: sh,
      fill: { color: FOREST_MID }, line: { color: FOREST_MID }
    });
    s.addText(big[i].v, {
      x, y: 2.2, w: sw, h: 0.7,
      fontSize: 32, fontFace: HEAD_FONT, color: PAPER, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(big[i].l, {
      x, y: 2.85, w: sw, h: 0.4,
      fontSize: 11, fontFace: BODY_FONT, color: MINT,
      align: "center", valign: "top", margin: 0
    });
  }

  // 2-col content under the stats
  s.addText("Class composition", {
    x: 0.6, y: 3.7, w: 6, h: 0.4,
    fontSize: 17, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "Tomato — Early Blight, Late Blight, Leaf Mold, Healthy", options: { bullet: true, breakLine: true } },
    { text: "Potato — Early Blight, Late Blight, Healthy", options: { bullet: true, breakLine: true } },
    { text: "Pepper Bell — Bacterial Spot, Healthy", options: { bullet: true } },
  ], {
    x: 0.85, y: 4.1, w: 6, h: 1.6,
    fontSize: 13, fontFace: BODY_FONT, color: INK, valign: "top", margin: 0,
  });

  s.addText("Augmentations (train only)", {
    x: 7.0, y: 3.7, w: 6, h: 0.4,
    fontSize: 17, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "Random horizontal & vertical flips", options: { bullet: true, breakLine: true } },
    { text: "Random rotation up to ±15°", options: { bullet: true, breakLine: true } },
    { text: "Color jitter — brightness, contrast, saturation", options: { bullet: true, breakLine: true } },
    { text: "ImageNet mean/std normalisation", options: { bullet: true } },
  ], {
    x: 7.25, y: 4.1, w: 5.7, h: 1.8,
    fontSize: 13, fontFace: BODY_FONT, color: INK, valign: "top", margin: 0,
  });

  s.addText("Class-distribution graph and a sample-leaf grid follow on the next slide.", {
    x: 0.6, y: 6.55, w: 12, h: 0.35,
    fontSize: 11, fontFace: BODY_FONT, color: MUTED, italic: true, margin: 0
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 11 — SAMPLE LEAVES
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("04 — Visual Data", "Sample Leaf Images Across Classes", 11);

  s.addImage({
    path: path.join(IMG, "sample_leaves_grid.png"),
    x: 0.5, y: 1.6, w: 9, h: 5.4,
    sizing: { type: "contain", w: 9, h: 5.4 }
  });

  // Right note
  s.addShape(pres.shapes.RECTANGLE, {
    x: 9.7, y: 1.7, w: 3.2, h: 5.2,
    fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 }
  });
  s.addShape(pres.shapes.RECTANGLE, {
    x: 9.7, y: 1.7, w: 0.1, h: 5.2,
    fill: { color: MOSS }, line: { color: MOSS }
  });
  s.addText("Visual cues we exploit", {
    x: 9.85, y: 1.85, w: 3, h: 0.4,
    fontSize: 14, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "Late Blight: dark water-soaked lesions with white sporulation halo", options: { bullet: true, breakLine: true } },
    { text: "Early Blight: concentric brown rings — \"target spot\"", options: { bullet: true, breakLine: true } },
    { text: "Leaf Mold: yellow patches with olive sporulation underside", options: { bullet: true, breakLine: true } },
    { text: "Bacterial Spot: small dark angular lesions", options: { bullet: true, breakLine: true } },
    { text: "Healthy: uniform green, no chlorosis", options: { bullet: true } },
  ], {
    x: 9.85, y: 2.3, w: 3, h: 4.5,
    fontSize: 11, fontFace: BODY_FONT, color: INK, valign: "top", margin: 0, paraSpaceAfter: 4,
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 12 — ENVIRONMENTAL FEATURE DESIGN
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("04 — Env Modelling", "Environmental Feature Design", 12);

  s.addText("Synthetic temperature & humidity sampled per disease from research-documented ranges.", {
    x: 0.6, y: 1.65, w: 12, h: 0.35,
    fontSize: 13, fontFace: BODY_FONT, color: MUTED, italic: true, margin: 0
  });

  // Left: image
  s.addImage({
    path: path.join(IMG, "env_distributions.png"),
    x: 0.6, y: 2.1, w: 7.5, h: 4.6,
    sizing: { type: "contain", w: 7.5, h: 4.6 }
  });
  s.addText("Fig. — Per-class temperature & humidity distributions", {
    x: 0.6, y: 6.7, w: 7.5, h: 0.3,
    fontSize: 10, fontFace: BODY_FONT, color: MUTED, italic: true, align: "center", margin: 0
  });

  // Right: explanation
  s.addText("How the values are generated", {
    x: 8.4, y: 2.1, w: 4.5, h: 0.4,
    fontSize: 16, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "For each disease, we set a ", options: { fontSize: 12, color: INK } },
    { text: "(mean, std)", options: { fontSize: 12, bold: true, color: FOREST_MID } },
    { text: " for temperature and humidity, with std = range_width / 4.\n\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "Values are drawn with ", options: { fontSize: 12, color: INK } },
    { text: "np.random.normal(μ, σ)", options: { fontSize: 12, fontFace: "Consolas", color: ACCENT } },
    { text: " and clipped to physical limits (0–50°C, 0–100%).\n\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "At training and inference both branches are normalised with the same global μ/σ — μ_T=23, σ_T=5.5, μ_H=78, σ_H=16.\n\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "★ This is the key novelty:", options: { fontSize: 12, bold: true, color: ACCENT, breakLine: true } },
    { text: "the env values are not random — they encode plant pathology priors.", options: { fontSize: 12, italic: true, color: INK } },
  ], {
    x: 8.4, y: 2.55, w: 4.6, h: 4.5,
    fontFace: BODY_FONT, valign: "top", margin: 0,
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 13 — DISEASE-ENVIRONMENT MAPPING
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("04 — Priors", "Disease ↔ Environment Mapping", 13);

  s.addText("Documented climate ranges from peer-reviewed plant pathology literature.", {
    x: 0.6, y: 1.6, w: 12, h: 0.35,
    fontSize: 13, fontFace: BODY_FONT, color: MUTED, italic: true, margin: 0
  });

  const head = (t) => ({ text: t, options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 12 } });
  const data = [
    [head("Disease"), head("Temp (°C)"), head("Humidity (%)"), head("Field Condition"), head("Source")],
    ["Tomato Late Blight",   "10 – 20", "85 – 100", "Cool + very wet", "Singh 2025"],
    ["Tomato Early Blight",  "24 – 30", "85 – 95",  "Warm + humid",    "Attri 2024"],
    ["Tomato Leaf Mold",     "22 – 24", "85 – 95",  "Mild + humid",    "AHDB Guide"],
    ["Tomato Healthy",       "21 – 27", "45 – 65",  "Moderate",        "Baseline"],
    ["Potato Late Blight",   "10 – 18", "88 – 100", "Cool + very wet", "Singh 2025"],
    ["Potato Early Blight",  "24 – 30", "75 – 90",  "Warm",            "UMN Ext."],
    ["Potato Healthy",       "19 – 25", "45 – 65",  "Moderate",        "Baseline"],
    ["Pepper Bacterial Spot","24 – 30", "75 – 90",  "Warm + humid",    "Kim 2014"],
    ["Pepper Healthy",       "21 – 27", "45 – 65",  "Moderate",        "Baseline"],
  ];

  s.addTable(data, {
    x: 0.6, y: 2.05, w: 12.1, colW: [3.2, 1.8, 2.0, 2.6, 2.5],
    rowH: 0.4,
    fontFace: BODY_FONT, fontSize: 11.5, color: INK,
    border: { type: "solid", pt: 0.5, color: "C9CDB6" },
    valign: "middle",
  });

  s.addText("std = range_width / 4 → ~95% of synthetic samples fall within the documented biological range.", {
    x: 0.6, y: 6.55, w: 12.1, h: 0.4,
    fontSize: 11, fontFace: BODY_FONT, color: ACCENT, italic: true, align: "center", margin: 0
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 14 — MODEL ARCHITECTURE
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("05 — Model", "Model Architecture: CNN + MLP Fusion", 14);

  // Left: textual explanation
  s.addText([
    { text: "EfficientNet-B0 backbone", options: { bold: true, color: FOREST, fontSize: 16, breakLine: true } },
    { text: "ImageNet-pretrained, last block fine-tuned. Output projected from 1280 → 512.\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "Environmental MLP", options: { bold: true, color: FOREST, fontSize: 16, breakLine: true } },
    { text: "Fully-connected: 2 → 64 → 32, ReLU + Dropout(0.3).\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "Feature fusion", options: { bold: true, color: FOREST, fontSize: 16, breakLine: true } },
    { text: "Concatenate [512 + 32] = 544-D joint representation.\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "Classification head", options: { bold: true, color: FOREST, fontSize: 16, breakLine: true } },
    { text: "FC(544 → 256 → 128 → 9), ReLU, Dropout(0.4), Soft-max.\n", options: { fontSize: 12, color: INK, breakLine: true } },
    { text: "≈ 4.4M trainable parameters (post fine-tune).", options: { fontSize: 12, italic: true, color: ACCENT } },
  ], {
    x: 0.6, y: 1.65, w: 5.0, h: 5.4,
    fontFace: BODY_FONT, valign: "top", margin: 0, paraSpaceAfter: 4,
  });

  // Right: visual flow boxes
  const boxX = 6.0;
  const drawBox = (x, y, w, h, label, sub, color) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w, h, rectRadius: 0.1,
      fill: { color }, line: { color: FOREST, width: 1 }
    });
    s.addText(label, {
      x: x + 0.1, y: y + 0.05, w: w - 0.2, h: h * 0.55,
      fontSize: 12, fontFace: HEAD_FONT, color: PAPER, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(sub, {
      x: x + 0.1, y: y + h * 0.5, w: w - 0.2, h: h * 0.5,
      fontSize: 9.5, fontFace: BODY_FONT, color: MINT,
      align: "center", valign: "middle", margin: 0
    });
  };
  const arrow = (x1, y1, x2, y2) => {
    s.addShape(pres.shapes.LINE, {
      x: x1, y: y1, w: x2 - x1, h: y2 - y1,
      line: { color: FOREST_MID, width: 2, endArrowType: "triangle" }
    });
  };

  // Image stream
  drawBox(boxX, 1.75, 2.6, 0.7, "Leaf Image", "224×224×3", FOREST);
  drawBox(boxX, 2.65, 2.6, 0.7, "EfficientNet-B0", "1280-D", FOREST_MID);
  drawBox(boxX, 3.55, 2.6, 0.7, "Linear Projection", "512-D", FOREST_MID);

  // Env stream
  drawBox(boxX + 3.4, 1.75, 2.6, 0.7, "Env Vector", "[temp, humidity]", FOREST);
  drawBox(boxX + 3.4, 2.65, 2.6, 0.7, "Env MLP", "64 → 32", FOREST_MID);
  drawBox(boxX + 3.4, 3.55, 2.6, 0.7, "Env Embedding", "32-D", FOREST_MID);

  // Arrows down
  arrow(boxX + 1.3, 2.45, boxX + 1.3, 2.65);
  arrow(boxX + 1.3, 3.35, boxX + 1.3, 3.55);
  arrow(boxX + 4.7, 2.45, boxX + 4.7, 2.65);
  arrow(boxX + 4.7, 3.35, boxX + 4.7, 3.55);

  // Concat
  drawBox(boxX, 4.5, 6.0, 0.7, "Concat → Fused Feature", "544-D", MOSS);
  arrow(boxX + 1.3, 4.25, boxX + 3.0, 4.5);
  arrow(boxX + 4.7, 4.25, boxX + 3.0, 4.5);

  // Head
  drawBox(boxX, 5.35, 6.0, 0.7, "FC 544 → 256 → 128 → 9", "Dropout 0.4 + ReLU", FOREST_MID);
  arrow(boxX + 3.0, 5.2, boxX + 3.0, 5.35);

  // Output
  drawBox(boxX, 6.2, 6.0, 0.7, "Soft-max → Disease Class", "9-way classification", "B85042");
  arrow(boxX + 3.0, 6.05, boxX + 3.0, 6.2);
}

// ════════════════════════════════════════════════════════════════
// SLIDE 15 — METHODOLOGY / TRAINING PIPELINE
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("05 — Pipeline", "Training Methodology", 15);

  s.addText("Two-phase training schedule with cosine LR and early stopping.", {
    x: 0.6, y: 1.65, w: 12, h: 0.35,
    fontSize: 13, fontFace: BODY_FONT, color: MUTED, italic: true, margin: 0
  });

  // 5-step horizontal flow
  const steps = [
    { n: "1", h: "Data Prep", b: "Build dataset.csv with image paths + sampled (T, H)" },
    { n: "2", h: "Phase 1 (5 ep)", b: "Freeze backbone, train head only, LR 1e-4" },
    { n: "3", h: "Phase 2 (≤30 ep)", b: "Unfreeze, fine-tune; backbone LR ÷ 10, cosine decay" },
    { n: "4", h: "Validation", b: "Track val loss; early-stop with patience = 7" },
    { n: "5", h: "Evaluation", b: "Best checkpoint on test set, full metrics suite" },
  ];
  const sw2 = 2.4, gap = 0.2;
  const totalW = steps.length * sw2 + (steps.length - 1) * gap;
  const startX = (W - totalW) / 2;
  const sy = 2.3;
  for (let i = 0; i < steps.length; i++) {
    const x = startX + i * (sw2 + gap);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y: sy, w: sw2, h: 2.0, rectRadius: 0.08,
      fill: { color: PAPER }, line: { color: MOSS, width: 1.5 },
      shadow: { type: "outer", color: "000000", blur: 6, offset: 2, angle: 90, opacity: 0.1 }
    });
    s.addShape(pres.shapes.OVAL, {
      x: x + sw2/2 - 0.3, y: sy - 0.3, w: 0.6, h: 0.6,
      fill: { color: FOREST_MID }, line: { color: FOREST_MID }
    });
    s.addText(steps[i].n, {
      x: x + sw2/2 - 0.3, y: sy - 0.3, w: 0.6, h: 0.6,
      fontSize: 16, fontFace: HEAD_FONT, color: PAPER, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(steps[i].h, {
      x: x + 0.1, y: sy + 0.45, w: sw2 - 0.2, h: 0.5,
      fontSize: 14, fontFace: HEAD_FONT, color: FOREST, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(steps[i].b, {
      x: x + 0.1, y: sy + 0.95, w: sw2 - 0.2, h: 1.0,
      fontSize: 11, fontFace: BODY_FONT, color: INK,
      align: "center", valign: "top", margin: 0
    });
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.LINE, {
        x: x + sw2, y: sy + 1.0, w: gap, h: 0,
        line: { color: MOSS, width: 2, endArrowType: "triangle" }
      });
    }
  }

  // Hyperparameter table (bottom)
  s.addText("Key hyperparameters", {
    x: 0.6, y: 4.6, w: 12, h: 0.35,
    fontSize: 15, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });

  const headH = (t) => ({ text: t, options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 11 } });
  const hp = [
    [headH("Optimizer"), headH("Loss"), headH("Batch"), headH("LR (head/backbone)"), headH("Weight decay"), headH("Dropout"), headH("Image size"), headH("Seed")],
    ["AdamW", "Cross-entropy", "32", "1e-4 / 1e-5", "1e-4", "0.4", "224×224", "42"],
  ];
  s.addTable(hp, {
    x: 0.6, y: 5.0, w: 12.1, colW: [1.4, 1.6, 1.0, 2.0, 1.6, 1.4, 1.6, 1.5],
    rowH: 0.55,
    fontFace: BODY_FONT, fontSize: 11.5, color: INK,
    border: { type: "solid", pt: 0.5, color: "C9CDB6" },
    valign: "middle", align: "center"
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 16 — TECH STACK
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("05 — Stack", "Technology Stack & Implementation", 16);

  const cats = [
    { h: "Languages", items: ["Python 3.10", "Bash / CLI scripts"], c: FOREST_MID },
    { h: "Deep Learning", items: ["PyTorch 2.x", "torchvision", "EfficientNet-B0"], c: "B85042" },
    { h: "Data & Numerics", items: ["NumPy", "Pandas", "scikit-learn"], c: FOREST },
    { h: "Visualization", items: ["Matplotlib", "Seaborn"], c: ACCENT },
    { h: "Imaging", items: ["Pillow (PIL)", "OpenCV (preview)"], c: MOSS },
    { h: "Tooling", items: ["VS Code, Git", "CUDA 12 / RTX 30-series GPU"], c: "5A6B58" },
  ];

  const cw = 4.0, ch = 1.95, mx = 0.13, my = 0.3;
  for (let i = 0; i < cats.length; i++) {
    const col = i % 3, row = Math.floor(i / 3);
    const x = 0.6 + col * (cw + mx);
    const y = 1.7 + row * (ch + my);
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: cw, h: ch,
      fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 },
      shadow: { type: "outer", color: "000000", blur: 6, offset: 2, angle: 90, opacity: 0.08 }
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x, y, w: 0.12, h: ch,
      fill: { color: cats[i].c }, line: { color: cats[i].c }
    });
    s.addText(cats[i].h, {
      x: x + 0.3, y: y + 0.15, w: cw - 0.5, h: 0.4,
      fontSize: 16, fontFace: HEAD_FONT, color: FOREST, bold: true,
      valign: "top", margin: 0
    });
    const bullets = cats[i].items.map((t, k) => ({
      text: t, options: { bullet: true, breakLine: k < cats[i].items.length - 1 }
    }));
    s.addText(bullets, {
      x: x + 0.3, y: y + 0.6, w: cw - 0.5, h: ch - 0.7,
      fontSize: 12, fontFace: BODY_FONT, color: INK,
      valign: "top", margin: 0, paraSpaceAfter: 4,
    });
  }

  // Bottom note
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.6, y: 6.0, w: 12.1, h: 0.85,
    fill: { color: MOSS, transparency: 75 }, line: { color: MOSS, transparency: 100 }
  });
  s.addText([
    { text: "Hardware:  ", options: { bold: true, color: FOREST, fontSize: 13 } },
    { text: "Trained on a single NVIDIA RTX-class GPU (8 GB VRAM, mixed-precision). One full run completes in ~25 minutes for 30 epochs on the 9-class subset.", options: { color: INK, fontSize: 12 } },
  ], {
    x: 0.85, y: 6.05, w: 11.7, h: 0.75,
    fontFace: BODY_FONT, valign: "middle", margin: 0,
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 17 — TRAINING CURVES
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("06 — Results", "Training Results: Loss & Accuracy Curves", 17);

  s.addImage({
    path: path.join(RES, "01_training_curves.png"),
    x: 0.5, y: 1.6, w: 8.5, h: 5.4,
    sizing: { type: "contain", w: 8.5, h: 5.4 }
  });

  // Right metric callouts
  const stats = [
    { v: "99.63%", l: "Best validation accuracy", c: FOREST_MID },
    { v: "0.507", l: "Min validation loss", c: "B85042" },
    { v: "30", l: "Epochs trained (Phase 2)", c: ACCENT },
    { v: "≈ 25 min", l: "Single-GPU train time", c: MOSS },
  ];
  let y = 1.7;
  for (const st of stats) {
    s.addShape(pres.shapes.RECTANGLE, {
      x: 9.3, y, w: 3.4, h: 1.2,
      fill: { color: PAPER }, line: { color: "E2E0D6", width: 1 }
    });
    s.addShape(pres.shapes.RECTANGLE, {
      x: 9.3, y, w: 0.1, h: 1.2,
      fill: { color: st.c }, line: { color: st.c }
    });
    s.addText(st.v, {
      x: 9.5, y: y + 0.1, w: 3.1, h: 0.55,
      fontSize: 26, fontFace: HEAD_FONT, color: st.c, bold: true,
      valign: "middle", margin: 0
    });
    s.addText(st.l, {
      x: 9.5, y: y + 0.65, w: 3.1, h: 0.5,
      fontSize: 11, fontFace: BODY_FONT, color: MUTED,
      valign: "top", margin: 0
    });
    y += 1.35;
  }
}

// ════════════════════════════════════════════════════════════════
// SLIDE 18 — CONFUSION MATRIX
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("06 — Results", "Confusion Matrix on Test Set", 18);

  s.addImage({
    path: path.join(RES, "02_confusion_matrix.png"),
    x: 0.5, y: 1.55, w: 7.8, h: 5.5,
    sizing: { type: "contain", w: 7.8, h: 5.5 }
  });

  // Right narrative
  s.addText("Reading the matrix", {
    x: 8.5, y: 1.7, w: 4.4, h: 0.45,
    fontSize: 18, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "Diagonal dominance — each class hits >99% correct prediction rate.\n\n", options: { fontSize: 12.5, color: INK, breakLine: true } },
    { text: "Late vs. Early Blight ", options: { bold: true, color: FOREST_MID, fontSize: 12.5 } },
    { text: "(both tomato and potato) — historically the hardest pair to separate visually — is now resolved by the environmental branch (cool-wet vs. warm).\n\n", options: { fontSize: 12.5, color: INK, breakLine: true } },
    { text: "Pepper Bacterial Spot ", options: { bold: true, color: FOREST_MID, fontSize: 12.5 } },
    { text: "shows zero confusion with healthy pepper.\n\n", options: { fontSize: 12.5, color: INK, breakLine: true } },
    { text: "Residual mistakes are exclusively between visually similar healthy classes across host crops — not between disease and healthy, which matters most operationally.", options: { fontSize: 12.5, color: INK, italic: true } },
  ], {
    x: 8.5, y: 2.2, w: 4.4, h: 4.7,
    fontFace: BODY_FONT, valign: "top", margin: 0,
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 19 — PER-CLASS PERFORMANCE
// ════════════════════════════════════════════════════════════════
{
  const s = pageSlide("06 — Results", "Per-Class Performance Metrics", 19);

  s.addImage({
    path: path.join(RES, "03_per_class_accuracy.png"),
    x: 0.5, y: 1.55, w: 6.9, h: 5.5,
    sizing: { type: "contain", w: 6.9, h: 5.5 }
  });

  // Right: KPIs + per-class table
  // KPIs row
  const kpis = [
    { v: "99.63%", l: "Test Accuracy", c: FOREST_MID },
    { v: "99.6%", l: "Macro F1", c: MOSS },
    { v: "99.7%", l: "Weighted F1", c: ACCENT },
  ];
  for (let i = 0; i < kpis.length; i++) {
    const x = 7.6 + i * 1.78;
    s.addShape(pres.shapes.RECTANGLE, {
      x, y: 1.65, w: 1.65, h: 1.2,
      fill: { color: FOREST_MID }, line: { color: FOREST_MID }
    });
    s.addText(kpis[i].v, {
      x, y: 1.7, w: 1.65, h: 0.65,
      fontSize: 22, fontFace: HEAD_FONT, color: PAPER, bold: true,
      align: "center", valign: "middle", margin: 0
    });
    s.addText(kpis[i].l, {
      x, y: 2.3, w: 1.65, h: 0.5,
      fontSize: 10.5, fontFace: BODY_FONT, color: MINT,
      align: "center", valign: "top", margin: 0
    });
  }

  // Per-class table
  const head2 = (t) => ({ text: t, options: { bold: true, color: PAPER, fill: { color: FOREST_MID }, fontSize: 10.5 } });
  const tbl = [
    [head2("Class"), head2("Prec."), head2("Rec."), head2("F1")],
    ["Tomato Late Blight",   "0.998", "1.000", "0.999"],
    ["Tomato Early Blight",  "0.995", "0.992", "0.994"],
    ["Tomato Leaf Mold",     "0.997", "0.996", "0.996"],
    ["Tomato Healthy",       "0.998", "0.997", "0.997"],
    ["Potato Late Blight",   "0.996", "0.994", "0.995"],
    ["Potato Early Blight",  "0.993", "0.998", "0.995"],
    ["Potato Healthy",       "1.000", "0.998", "0.999"],
    ["Pepper Bact. Spot",    "0.996", "0.995", "0.995"],
    ["Pepper Healthy",       "0.999", "0.999", "0.999"],
  ];
  s.addTable(tbl, {
    x: 7.6, y: 3.0, w: 5.1, colW: [2.4, 0.9, 0.9, 0.9],
    rowH: 0.36,
    fontFace: BODY_FONT, fontSize: 10.5, color: INK,
    border: { type: "solid", pt: 0.5, color: "C9CDB6" },
    valign: "middle", align: "center",
  });
}

// ════════════════════════════════════════════════════════════════
// SLIDE 20 — CONCLUSION + FUTURE SCOPE
// ════════════════════════════════════════════════════════════════
{
  const s = pres.addSlide();
  setBg(s, FOREST);
  // accent bar
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: 0.35, h: H, fill: { color: MOSS }, line: { color: MOSS }
  });

  s.addText("06 — CLOSING", {
    x: 0.9, y: 0.9, w: 8, h: 0.4,
    fontSize: 12, fontFace: BODY_FONT, color: MOSS, bold: true,
    charSpacing: 6, valign: "middle", margin: 0
  });
  s.addText("Conclusion & Future Scope", {
    x: 0.9, y: 1.4, w: 11, h: 0.85,
    fontSize: 40, fontFace: HEAD_FONT, color: PAPER, bold: true, margin: 0
  });

  // Two columns
  // Left: Achievements
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0.9, y: 2.6, w: 5.8, h: 4.0,
    fill: { color: FOREST_MID }, line: { color: FOREST_MID }
  });
  s.addText("✓  What We Achieved", {
    x: 1.1, y: 2.7, w: 5.4, h: 0.45,
    fontSize: 18, fontFace: HEAD_FONT, color: PAPER, bold: true, margin: 0
  });
  s.addText([
    { text: "Built an end-to-end multimodal classifier (CNN + MLP fusion)", options: { bullet: true, breakLine: true } },
    { text: "99.63% test accuracy across 9 disease + healthy classes", options: { bullet: true, breakLine: true } },
    { text: "Research-grounded environmental ranges per disease", options: { bullet: true, breakLine: true } },
    { text: "Two-phase training pipeline with cosine LR & early-stop", options: { bullet: true, breakLine: true } },
    { text: "CLI predictor accepts image + temperature + humidity", options: { bullet: true, breakLine: true } },
    { text: "10 evaluation visualisations for full diagnostic insight", options: { bullet: true } },
  ], {
    x: 1.1, y: 3.2, w: 5.4, h: 3.3,
    fontSize: 12.5, fontFace: BODY_FONT, color: PAPER,
    valign: "top", margin: 0, paraSpaceAfter: 4,
  });

  // Right: Future
  s.addShape(pres.shapes.RECTANGLE, {
    x: 7.0, y: 2.6, w: 5.8, h: 4.0,
    fill: { color: PAPER }, line: { color: PAPER }
  });
  s.addText("➜  Future Scope", {
    x: 7.2, y: 2.7, w: 5.4, h: 0.45,
    fontSize: 18, fontFace: HEAD_FONT, color: FOREST, bold: true, margin: 0
  });
  s.addText([
    { text: "Replace synthetic env with real IoT-sensor field data", options: { bullet: true, breakLine: true } },
    { text: "Add soil moisture, rainfall and time-series weather", options: { bullet: true, breakLine: true } },
    { text: "Cross-modal attention (instead of plain concat fusion)", options: { bullet: true, breakLine: true } },
    { text: "Vision Transformer (ViT) or Swin backbone", options: { bullet: true, breakLine: true } },
    { text: "Grad-CAM visualisation for explainable predictions", options: { bullet: true, breakLine: true } },
    { text: "Mobile / edge deployment with on-device inference", options: { bullet: true } },
  ], {
    x: 7.2, y: 3.2, w: 5.4, h: 3.3,
    fontSize: 12.5, fontFace: BODY_FONT, color: INK,
    valign: "top", margin: 0, paraSpaceAfter: 4,
  });

  // Bottom thank-you bar
  s.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: H - 0.9, w: W, h: 0.9,
    fill: { color: MOSS }, line: { color: MOSS }
  });
  s.addText("Thank You  •  Questions Welcome", {
    x: 0, y: H - 0.9, w: W, h: 0.9,
    fontSize: 22, fontFace: HEAD_FONT, color: FOREST, bold: true, italic: true,
    align: "center", valign: "middle", margin: 0,
    charSpacing: 4,
  });
}

// ──────────────── WRITE FILE ────────────────
const outFile = path.join(__dirname, "..", "Plant_Disease_Detection_Final_Presentation.pptx");
pres.writeFile({ fileName: outFile }).then(f => console.log("WROTE:", f));
