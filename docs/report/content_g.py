"""Appendices and bibliography."""
import json
import numpy as np
import pandas as pd
from bookkit import *
from config import CLASS_NAMES, ENV_PARAMS

CN = CLASS_NAMES
PRET = {
    "pepper_bacterial_spot": "Pepper &mdash; Bacterial Spot", "pepper_healthy": "Pepper &mdash; Healthy",
    "potato_early_blight": "Potato &mdash; Early Blight", "potato_healthy": "Potato &mdash; Healthy",
    "potato_late_blight": "Potato &mdash; Late Blight", "tomato_early_blight": "Tomato &mdash; Early Blight",
    "tomato_healthy": "Tomato &mdash; Healthy", "tomato_late_blight": "Tomato &mdash; Late Blight",
    "tomato_leaf_mold": "Tomato &mdash; Leaf Mold",
}
ABB = {c: PRET[c].split(" &mdash; ")[0][:3] + "." + PRET[c].split(" &mdash; ")[1][:9] for c in CN}


def appendices(R, S):
    chapter("Appendices",
            kicker="Reference",
            blurb="Complete tables, raw logs and the artefact manifest, for anyone who needs to "
                  "check a number rather than read a claim.")

    # ── A: classification report ─────────────────────────────────────────────
    h2("Appendix A  &mdash;  Full classification report")
    rows = []
    for c in CN:
        pc = R["per_class"][c]
        rows.append([f"<code>{c}</code>", f"{pc['precision']:.4f}", f"{pc['recall']:.4f}",
                     f"{pc['f1-score']:.4f}", f"{R['auc'][c]:.6f}", f"{R['ap'][c]:.6f}",
                     f"{int(pc['support']):,}"])
    rows.append(None)
    rows.append(["<b>macro avg</b>", f"<b>{R['macro_precision']:.4f}</b>",
                 f"<b>{R['macro_recall']:.4f}</b>", f"<b>{R['macro_f1']:.4f}</b>",
                 f"<b>{R['macro_auc']:.6f}</b>", "", f"<b>{R['n_test']:,}</b>"])
    rows.append(["<b>weighted avg</b>", "", "", f"<b>{R['weighted_f1']:.4f}</b>", "", "",
                 f"<b>{R['n_test']:,}</b>"])
    table(["Class", "Precision", "Recall", "F1", "AUC", "Avg precision", "Support"], rows,
          caption="Complete per-class test metrics for the multimodal fusion model.", small=True)

    # ── B: confusion matrix ──────────────────────────────────────────────────
    h2("Appendix B  &mdash;  Confusion matrix as a table")
    try:
        cache = np.load("results/report_assets/test_cache.npz")
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(cache["y_true"], cache["logits"].argmax(1), labels=range(len(CN)))
        rows = []
        for i, c in enumerate(CN):
            rows.append([PRET[c]] + [(f"<b>{cm[i,j]}</b>" if i == j else (str(cm[i, j]) if cm[i, j] else "&middot;"))
                                     for j in range(len(CN))] + [f"{cm[i].sum():,}"])
        rows.append(None)
        rows.append(["<b>Predicted total</b>"] + [f"<b>{cm[:, j].sum():,}</b>" for j in range(len(CN))]
                    + [f"<b>{cm.sum():,}</b>"])
        table(["True \\ Predicted"] + [ABB[c] for c in CN] + ["Total"], rows,
              caption="Test-set confusion matrix. Rows are true classes, columns predicted. "
                      "Diagonal in bold; a middle dot means zero.",
              align=["left"] + ["right"] * (len(CN) + 1), small=True)
    except Exception as e:
        note(f"Confusion table unavailable: {e}")

    # ── C: training log ──────────────────────────────────────────────────────
    h2("Appendix C  &mdash;  Complete phase-2 training log")
    try:
        log = pd.read_csv("results/training_log.csv")
        best = int(log.val_acc.idxmax())
        rows = []
        for i, r in log.iterrows():
            mark = " &nbsp;&#9733;" if i == best else ""
            rows.append([f"{int(r.epoch)}{mark}", f"{r.train_loss:.4f}", f"{r.train_acc*100:.3f}%",
                         f"{r.val_loss:.4f}", f"{r.val_acc*100:.3f}%", f"{r.lr:.3e}"])
        table(["Epoch", "Train loss", "Train acc", "Val loss", "Val acc", "Learning rate"], rows,
              caption="Every epoch of phase-2 fine-tuning, verbatim from "
                      "<code>results/training_log.csv</code>. The star marks the epoch whose "
                      "weights were saved as the final checkpoint.", small=True)
    except Exception as e:
        note(f"Training log unavailable: {e}")

    # ── D: environmental parameters ──────────────────────────────────────────
    h2("Appendix D  &mdash;  Environmental parameters and their sources")
    rows = []
    src = {
        "tomato_early_blight": "Attri et al. 2024 [1]", "potato_early_blight": "Attri et al. 2024 [1]; UMN Extension",
        "tomato_late_blight": "Singh et al. 2025 [2]; UC IPM", "potato_late_blight": "Singh et al. 2025 [2]; UF EDIS PP301",
        "tomato_leaf_mold": "AHDB Horticulture [3]; PNW Handbooks", "pepper_bacterial_spot": "Kim et al. 2014 [4]; Bhatt et al. 2007",
        "tomato_healthy": "Moderate; outside all disease optima", "potato_healthy": "Moderate; outside all disease optima",
        "pepper_healthy": "Moderate; outside all disease optima",
    }
    for c in CN:
        t, h = ENV_PARAMS[c]["temp"], ENV_PARAMS[c]["humidity"]
        e = S["generator_fidelity"][c]
        rows.append([PRET[c], f"{t[0]:.1f} &plusmn; {t[1]:.1f}", f"{e['temp_emp'][0]:.2f} &plusmn; {e['temp_emp'][1]:.2f}",
                     f"{h[0]:.1f} &plusmn; {h[1]:.1f}", f"{e['hum_emp'][0]:.2f} &plusmn; {e['hum_emp'][1]:.2f}",
                     src[c]])
    table(["Class", "Temp spec", "Temp realised", "RH spec", "RH realised", "Source"], rows,
          caption="Specified and realised environmental parameters with literature provenance.",
          note_text="Specified values are the (mean, &sigma;) pairs in <code>ENV_PARAMS</code>. "
                    "Realised values are computed over all 32,191 generated rows. Divergence at "
                    "the extremes is caused by clipping humidity at 100%.",
          align=["left", "right", "right", "right", "right", "left"], small=True)

    # ── E: separability matrix ───────────────────────────────────────────────
    h2("Appendix E  &mdash;  Full Bhattacharyya separability matrix")
    bh = S["bhattacharyya"]
    M = {}
    for k, v in bh.items():
        a, b = k.split("|")
        M[(a, b)] = v
        M[(b, a)] = v
    rows = []
    for a in CN:
        rows.append([PRET[a]] + [("&mdash;" if a == b else f"{M.get((a,b),0):.2f}") for b in CN])
    table(["Class"] + [ABB[c] for c in CN], rows,
          caption="Pairwise Bhattacharyya distance between the class-conditional bivariate "
                  "Gaussians in (temperature, humidity). Larger means more separable from the "
                  "environment alone.",
          align=["left"] + ["right"] * len(CN), small=True)

    # ── F: ablation raw ──────────────────────────────────────────────────────
    h2("Appendix F  &mdash;  Ablation and per-class contribution, raw values")
    ref = R["ablation"].get("Full multimodal (image + true env)", R["test_accuracy"])
    rows = [[k, f"{v*100:.4f}%", f"{(v-ref)*100:+.4f} pp"] for k, v in R["ablation"].items()]
    table(["Variant", "Accuracy", "&Delta;"], rows, caption="Ablation ladder, raw values.")
    d = R["env_delta_per_class_pp"]
    rows = [[PRET[c], f"{d[c]:+.3f} pp"] for c in CN]
    table(["Class", "Recall &Delta; from the environmental input"], rows,
          caption="Per-class recall attributable to the environmental input.")

    # ── G: error list ────────────────────────────────────────────────────────
    h2("Appendix G  &mdash;  Every misclassification")
    rows = [[str(i), PRET[e["true"]], PRET[e["pred"]], str(e["n"])]
            for i, e in enumerate(R["error_pairs"], 1)]
    rows.append(None)
    rows.append(["", "<b>Total</b>", "", f"<b>{R['n_errors']}</b>"])
    table(["#", "True class", "Predicted as", "Count"], rows,
          caption=f"All {R['n_errors']} test-set errors, grouped by confusion pair.",
          align=["right", "left", "left", "right"])

    # ── H: manifest ──────────────────────────────────────────────────────────
    h2("Appendix H  &mdash;  Artefact manifest")
    p("Everything this report was generated from, and everything it generated. A reader who wants "
      "to verify a claim rather than accept it should start here.")
    table(["Artefact", "What it is"],
          [["<code>data/dataset.csv</code>", "32,191 rows: image path, label, class index, "
            "synthetic temperature and humidity. The frozen corpus."],
           ["<code>models/best_model.pth</code>",
            f"The released multimodal checkpoint, epoch {R['inference_meta']['ckpt_epoch']}, "
            f"validation accuracy {R['inference_meta']['ckpt_val_acc']:.6f}."],
           ["<code>results/baseline/baseline_model.pth</code>", "The image-only baseline checkpoint."],
           ["<code>results/training_log.csv</code>", "Per-epoch phase-2 log; Appendix C is this "
            "file verbatim."],
           ["<code>results/report_assets/split_{train,val,test}.csv</code>",
            "The exact partition every number in this report was computed on."],
           ["<code>results/report_assets/test_cache.npz</code>",
            "Cached image features, environmental features, logits and labels for the test split."],
           ["<code>results/report_assets/baseline_cache.npz</code>",
            "Baseline logits on the identical test rows, remapped to the canonical class order."],
           ["<code>results/report_assets/results.json</code>",
            "Every scalar quoted in Parts IV and V, machine-readable."],
           ["<code>results/report_assets/stats_data.json</code>",
            "Corpus statistics, generator fidelity, separability matrix, image audit."],
           ["<code>results/report_assets/fig*.png</code>", "All 24 figures at 170 dpi."]],
          caption="Artefact manifest.", align=["left", "left"])
    endchapter()


def bibliography():
    chapter("Bibliography",
            kicker="Reference",
            blurb="Sources for the pathology parameters, the dataset and the related work.")

    h2("Dataset")
    ol(["M. S. Krishna et al., &ldquo;PlantifyDr: A Multi-Dataset Approach to Plant Disease "
        "Detection,&rdquo; <i>Preprints.org</i>, 2024. Distributed at "
        "<code>kaggle.com/datasets/lavaman151/plantifydr-dataset</code>. <b>The sole image source "
        "for this project.</b>"])

    h2("Plant pathology &mdash; sources of the environmental parameters")
    ol(["K. Attri et al., &ldquo;Influence of Temperature and Relative Humidity on Spore "
        "Germination and Early Blight Disease Development of Tomato Caused by <i>Alternaria "
        "solani</i>,&rdquo; <i>International Journal of Economic Plants</i>, vol. 11, no. 3, "
        "pp. 290&ndash;295, 2024. doi:10.23910/2/2024.5501a. "
        "<i>Used for: both early blight classes.</i>",
        "R. Singh et al., &ldquo;Impact of late blight (<i>Phytophthora infestans</i>) on tomato "
        "yield and its environmental correlation,&rdquo; <i>Indian Phytopathology</i>, vol. 78, "
        "pp. 365&ndash;371, 2025. doi:10.1007/s42360-025-00861-2. "
        "<i>Used for: both late blight classes.</i>",
        "AHDB Horticulture, <i>Tomato Leaf Mould</i> &mdash; Best Practice Guide. "
        "<i>Used for: tomato leaf mold.</i>",
        "Pacific Northwest Pest Management Handbooks, Oregon State University. "
        "<i>Corroborating source for tomato leaf mold.</i>",
        "H. J. Kim et al., &ldquo;Development of a Model to Predict the Primary Infection Date of "
        "Bacterial Spot on Hot Pepper,&rdquo; <i>PLOS ONE</i>, 2014. PMC4174847. "
        "<i>Used for: pepper bacterial spot.</i>",
        "N. Bhatt et al., <i>Journal of Bacteriology</i>, 2007. PMC1951904. "
        "<i>Corroborating source for pepper bacterial spot.</i>",
        "University of California Integrated Pest Management (UC IPM) Guidelines; University of "
        "Wisconsin Extension; University of Minnesota Extension; University of Florida EDIS "
        "PP301. <i>Corroborating extension sources.</i>"])

    h2("Related work in multimodal plant-disease detection")
    ol(["M. Mohiuddin et al., &ldquo;Multimodal Plant Disease Detection,&rdquo; ResearchGate "
        "preprint, 2025.",
        "XMACNet, &ldquo;Attention-Based Multimodal CNN Fusion for Plant Pathology,&rdquo; "
        "arXiv:2603.06750, 2026.",
        "R. Lee et al., &ldquo;Multimodal CNN and LLM Integration for Visual Plant Disease "
        "Reasoning,&rdquo; arXiv:2504.20419, 2025.",
        "L. Hou et al., &ldquo;Multimodal Data Fusion for Plant Disease Diagnosis,&rdquo; "
        "<i>Plants</i> (MDPI), vol. 13, 2024. Impact factor 4.0."])

    h2("Methods and architectures")
    ol(["M. Tan and Q. V. Le, &ldquo;EfficientNet: Rethinking Model Scaling for Convolutional "
        "Neural Networks,&rdquo; <i>ICML</i>, 2019. <i>The backbone.</i>",
        "I. Loshchilov and F. Hutter, &ldquo;Decoupled Weight Decay Regularization,&rdquo; "
        "<i>ICLR</i>, 2019. <i>AdamW.</i>",
        "I. Loshchilov and F. Hutter, &ldquo;SGDR: Stochastic Gradient Descent with Warm "
        "Restarts,&rdquo; <i>ICLR</i>, 2017. <i>Cosine annealing.</i>",
        "C. Szegedy et al., &ldquo;Rethinking the Inception Architecture for Computer "
        "Vision,&rdquo; <i>CVPR</i>, 2016. <i>Label smoothing.</i>",
        "S. Ioffe and C. Szegedy, &ldquo;Batch Normalization,&rdquo; <i>ICML</i>, 2015.",
        "C. Guo et al., &ldquo;On Calibration of Modern Neural Networks,&rdquo; <i>ICML</i>, 2017. "
        "<i>Expected calibration error and reliability diagrams.</i>",
        "Q. McNemar, &ldquo;Note on the sampling error of the difference between correlated "
        "proportions or percentages,&rdquo; <i>Psychometrika</i>, vol. 12, pp. 153&ndash;157, 1947.",
        "T. G. Dietterich, &ldquo;Approximate Statistical Tests for Comparing Supervised "
        "Classification Learning Algorithms,&rdquo; <i>Neural Computation</i>, vol. 10, 1998. "
        "<i>The argument for McNemar over unpaired tests.</i>",
        "L. van der Maaten and G. Hinton, &ldquo;Visualizing Data using t-SNE,&rdquo; <i>JMLR</i>, "
        "vol. 9, 2008.",
        "R. Geirhos et al., &ldquo;Shortcut Learning in Deep Neural Networks,&rdquo; <i>Nature "
        "Machine Intelligence</i>, vol. 2, 2020. <i>The phenomenon identified in &sect;18.3.</i>",
        "A. Bhattacharyya, &ldquo;On a measure of divergence between two statistical "
        "populations,&rdquo; <i>Bulletin of the Calcutta Mathematical Society</i>, 1943."])
    endchapter()
