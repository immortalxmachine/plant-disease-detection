# 🌿 Interactive Web Demo

**A project by Adhithyaa Paramasivam**

A one-click front-end that explains the Multimodal Plant Disease Detection project and
demonstrates the trained model running live.

---

## Start it

Double-click **`START_DEMO.bat`** in the project root.

That's it. The launcher uses the project's existing `venv`, starts a local server on
port 7860, and opens your browser automatically. Leave the console window open;
press `Ctrl+C` there to stop.

Manual equivalent:

```bash
venv\Scripts\python.exe webapp\server.py
```

---

## What's on the page

| Section | What it shows |
|---|---|
| **Hero** | The problem framing and headline numbers, read live from the checkpoint |
| **01 Live demo** | Real inference against `models/best_model.pth` |
| **02 How it works** | Architecture diagram, design rationale, hyperparameters from `config.py` |
| **03 Environment** | The temperature/humidity plane, per-class ranges, literature citations |
| **04 Results** | Training curve, scores, multimodal-vs-baseline comparison, evaluation figures |
| **05 Dataset** | Per-class counts and splits, dataset audit figures |
| **06 Run it** | How to reproduce the pipeline, limitations, next steps |

### The live demo supports three ways to run the model

1. **Sample leaf + environment** — pick one of 72 thumbnails, set temperature and
   humidity, and diagnose. Ground truth is known, so the page tells you whether the
   prediction was right.
2. **Your own image + environment** — upload any leaf photo and supply readings.
3. **Image only (no environmental data)** — toggle *"No — image only"*. Since the network
   requires something on its second input, the demo does **not** invent a number: it
   classifies the leaf at all 441 points of the weather plane and averages the resulting
   distributions, integrating the environment branch out. That is the honest image-only
   answer this architecture can give.

### Two features worth showing in a viva

- **Decision map** — the leaf is encoded once, then re-classified across a 21 × 21
  temperature × humidity grid. Each cell is the winning class. A single-colour map means
  the image alone is decisive; a patchwork means the environment is changing the
  diagnosis. This makes the fusion visible rather than asserted.
- **Environment contribution** — the top classes are shown both with your reading applied
  and with the environment marginalised out, so the delta attributable to the
  environmental branch is explicit.

---

## Implementation notes

- **No new dependencies.** The HTTP layer is `http.server` from the Python standard
  library — no Flask, no FastAPI, nothing installed. The front-end is plain HTML, CSS and
  ES2020 with no framework and no CDN, so the page works with zero network access.
- **The server only reads.** It never writes to or modifies any existing project file.
- **Model loads in the background** (~3 s) while the page paints, with a live status pill.
- **Inference is fast** because image features are computed once per request and reused
  across all 442 forward passes (1 for your reading + 441 for the sweep) — typically
  ~30–60 ms total on CPU.
- **File serving is allow-listed** to `results/`, `results/report_assets/`, `results/baseline/`
  and `data/raw_images/`; path traversal is rejected.

### Files

```
webapp/
├── server.py            # stdlib HTTP server + inference engine
├── README_WEBAPP.md     # this file
└── static/
    ├── index.html       # page structure and written content
    ├── style.css        # styling
    └── app.js           # interactivity, canvas charts, API calls
```

Change the port with `set PDD_PORT=7861` before launching; set `PDD_NO_BROWSER=1` to stop
it opening a browser tab.

---

## Dataset

Leaf imagery comes from the **PlantifyDr** dataset
(`lavaman151/plantifydr-dataset` on Kaggle) — nine classes across tomato, potato and bell
pepper. Environmental values are **synthetic**, sampled from distributions documented in
plant-pathology literature; see the *Environment* section of the page for the sources and
an honest account of what that limitation means.
