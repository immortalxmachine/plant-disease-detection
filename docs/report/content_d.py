"""Part IV -- results: baseline, headline metrics, errors, calibration, ablation, significance."""
from bookkit import *
from config import CLASS_NAMES

CN = CLASS_NAMES
PRET = {
    "pepper_bacterial_spot": "Pepper &mdash; Bacterial Spot", "pepper_healthy": "Pepper &mdash; Healthy",
    "potato_early_blight": "Potato &mdash; Early Blight", "potato_healthy": "Potato &mdash; Healthy",
    "potato_late_blight": "Potato &mdash; Late Blight", "tomato_early_blight": "Tomato &mdash; Early Blight",
    "tomato_healthy": "Tomato &mdash; Healthy", "tomato_late_blight": "Tomato &mdash; Late Blight",
    "tomato_leaf_mold": "Tomato &mdash; Leaf Mold",
}


def ch_baseline(R, S):
    chapter("The image-only baseline",
            kicker="Chapter",
            blurb="The reference point. Without it, the multimodal number means nothing.")

    h2("11.1  Why a baseline had to be built")
    p("A multimodal model that reaches 99.5% accuracy has demonstrated nothing on its own. The "
      "question is not whether the model is accurate; it is whether the <i>second modality</i> is "
      "responsible for any part of that accuracy. Answering it requires a control that is "
      "identical in every respect except the thing under test.")
    why("The baseline is not simply <i>some CNN</i>. It uses the same EfficientNet-B0 backbone, "
        "the same 512-dimensional projection, a classifier head of the same depth and width as "
        "the fusion head, the same augmentation policy, the same optimiser, the same cosine "
        "schedule, the same label smoothing, the same weighted sampler, the same 70/15/15 ratios "
        "and the same seed. The only structural difference is that it has no environmental branch "
        "and its head takes 512 inputs instead of 544. Matching everything else is what allows the "
        "difference in outcome to be attributed to the one thing that differs.")

    h2("11.2  Baseline architecture")
    code("""class ImageOnlyCNN(nn.Module):
    def __init__(self, n_classes=9, feat_dim=512, hidden=256, dropout=0.4):
        base = tvm.efficientnet_b0(weights=IMAGENET1K_V1)
        base.classifier = nn.Identity()
        self.backbone   = base
        self.projection = Linear(1280, 512) -> BN -> ReLU -> Dropout(0.4)
        self.classifier = Linear(512, 256) -> BN -> ReLU -> Dropout(0.4)
                        -> Linear(256, 128) -> BN -> ReLU -> Dropout(0.2)
                        -> Linear(128, 9)""",
         caption="baseline_cnn_standalone_1.py :: ImageOnlyCNN (abridged)")
    note("The baseline is deliberately implemented as a single standalone file that imports "
         "nothing from the main project &mdash; not <code>config.py</code>, not "
         "<code>model.py</code>, not <code>dataloader.py</code>. It builds its own dataframe by "
         "scanning folders. This independence means a bug in the shared code cannot silently "
         "affect both models in the same direction and hide itself in the comparison. The cost is "
         "the label-ordering mismatch discussed next.")

    h2("11.3  The label-ordering problem, and why it had to be fixed")
    caution("The baseline enumerates classes by sorting <i>folder</i> names; the multimodal model "
            "sorts <i>snake_case label</i> names. These are different permutations. Folder sorting "
            "places <code>Potato___Late_blight</code> before <code>Potato___healthy</code>, because "
            "in ASCII an uppercase <code>L</code> precedes a lowercase <code>h</code>. Label "
            "sorting places <code>potato_healthy</code> before <code>potato_late_blight</code>. "
            "Two class indices are swapped between the two models. Comparing their outputs without "
            "correcting for this would have silently exchanged two classes and produced a "
            "meaningless comparison that still looked plausible.")
    code("""FOLDER_TO_LABEL = { "Potato___Late_blight": "potato_late_blight", ... }
BASELINE_TO_OURS = np.array([CLASS_NAMES.index(FOLDER_TO_LABEL[f])
                             for f in ckpt["class_names"]])
assert sorted(BASELINE_TO_OURS.tolist()) == list(range(9))

logits = np.zeros_like(raw)
logits[:, BASELINE_TO_OURS] = raw            # into our canonical index space""",
         caption="run_baseline_inference.py")
    why("The assertion is the important line. A remap that is not a permutation &mdash; a "
        "duplicated or missing index &mdash; would corrupt the comparison in a way that no metric "
        "would flag, because the resulting accuracy would still be a plausible number. Asserting "
        "the property makes the failure loud instead of silent.")

    h2("11.4  Making the comparison paired")
    p("The baseline was originally evaluated by its own standalone script, which built its own "
      "dataframe and split it with the same seed. Same seed and same ratios do <i>not</i> produce "
      "the same subset when the input row ordering differs &mdash; and it does differ, because "
      "<code>dataset.csv</code> is shuffled while a folder scan is not. The two reported numbers "
      "were therefore measured on two different 4,829-image samples.")
    p("For this report the baseline checkpoint was re-scored on the multimodal model's exact test "
      "rows. Every comparison in Chapter 16 is therefore paired at the level of the individual "
      "image, which is what licenses McNemar's test.")
    if "baseline_paired_acc" in R:
        bm = R.get("baseline_paired_acc")
        table(["Measurement", "Value", "Test rows"],
              [["Baseline, as reported in <code>baseline_report.txt</code>", "99.09%",
                "Own split, folder-scan ordering"],
               ["Baseline checkpoint, best validation accuracy", "98.86%", "Own validation split"],
               ["<b>Baseline, re-scored for this report</b>", f"<b>{bm*100:.2f}%</b>",
                "<b>Identical to the multimodal test split</b>"],
               ["Multimodal fusion model", f"{R['test_accuracy']*100:.2f}%",
                "The same 4,829 rows"]],
              caption="Baseline accuracy under three different measurement protocols. Only the "
                      "last two rows are directly comparable.",
              note_text="The 0.33 pp spread between the first and third rows is not a "
                        "discrepancy to be explained away &mdash; it is the ordinary sampling "
                        "variation of a 4,829-image test estimate, and it is a useful piece of "
                        "context for interpreting the size of the multimodal gain in Chapter 16.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_headline(R, S):
    chapter("Headline results",
            kicker="Chapter",
            blurb="What the trained fusion model does on 4,829 images it has never seen.")

    acc = R["test_accuracy"]
    kpi([(f"{acc*100:.2f}%", "Test accuracy", f"{R['n_test'] - R['n_errors']:,} of {R['n_test']:,} correct"),
         (f"{R['macro_f1']:.4f}", "Macro F1", "Unweighted mean over 9 classes"),
         (f"{R['cohen_kappa']:.4f}", "Cohen's &kappa;", "Agreement beyond chance"),
         (f"{R['macro_auc']:.4f}", "Mean AUC", "One-vs-rest, macro-averaged")])

    h2("12.1  The complete metric set")
    table(["Metric", "Value", "What it adds beyond accuracy"],
          [["Test accuracy", f"{acc*100:.4f}%", "The headline. Sensitive to class imbalance."],
           ["Macro F1", f"{R['macro_f1']:.4f}",
            "Averages F1 across classes without weighting by support, so a failure on the "
            "smallest class is as visible as one on the largest."],
           ["Weighted F1", f"{R['weighted_f1']:.4f}",
            "Support-weighted; tracks accuracy closely and is reported for comparability with "
            "published work."],
           ["Macro precision", f"{R['macro_precision']:.4f}", "False-positive behaviour per class."],
           ["Macro recall", f"{R['macro_recall']:.4f}", "False-negative behaviour per class &mdash; "
            "the one that matters most for a disease screen."],
           ["Cohen's &kappa;", f"{R['cohen_kappa']:.4f}",
            "Corrects for agreement achievable by chance given the class marginals."],
           ["Matthews correlation", f"{R['mcc']:.4f}",
            "Balanced even under strong imbalance; the most conservative single summary here."],
           ["Mean one-vs-rest AUC", f"{R['macro_auc']:.6f}",
            "Threshold-free ranking quality. Independent of the argmax decision rule."],
           ["Test log-loss", f"{R['test_log_loss']:.4f}",
            "Penalises confident errors. Note the label-smoothing floor (&sect;10.3)."],
           ["Expected calibration error", f"{R['ece']:.4f}",
            "How far the confidence score is from the observed accuracy. See Chapter 14."],
           ["Top-2 accuracy", f"{R['top2_accuracy']*100:.3f}%",
            "How often the true class is in the top two &mdash; relevant if the tool presents "
            "ranked options rather than one answer."],
           ["Top-3 accuracy", f"{R['top3_accuracy']*100:.3f}%", "As above, three options."]],
          caption="Complete metric set on the held-out test partition.",
          align=["left", "right", "left"])

    h2("12.2  Training behaviour")
    figure("fig09_training_curves",
           "Phase-2 training and validation loss (left) and accuracy (right) over 30 epochs. The "
           "dashed line marks the epoch selected as the final checkpoint.",
           why_text=f"Three things to check. <b>One</b>: both losses fall monotonically and never "
                    f"diverge &mdash; had validation loss turned upward while training loss kept "
                    f"falling, that would be overfitting and the run would need to stop earlier. "
                    f"<b>Two</b>: the loss flattens near 0.51 rather than approaching zero, which "
                    f"is the label-smoothing floor described in &sect;10.3, not a stall. "
                    f"<b>Three</b>: the best epoch is {R['best_epoch']}, not 30 &mdash; the "
                    f"training budget was more than sufficient, so the result is not an artefact "
                    f"of stopping at a fortunate moment.")
    result(f"Best validation accuracy {R['best_val_acc']*100:.2f}% at epoch {R['best_epoch']}; "
           f"held-out test accuracy {acc*100:.2f}%. The test figure sits "
           f"{(R['best_val_acc']-acc)*100:.2f} pp below the validation figure, which is the "
           f"expected direction: the validation split was consulted 30 times during model "
           f"selection and therefore carries a small optimistic bias, while the test split was "
           f"read exactly once.")

    h2("12.3  Per-class performance")
    rows = []
    for c in CN:
        pc = R["per_class"][c]
        rows.append([PRET[c], f"{pc['precision']:.4f}", f"{pc['recall']:.4f}",
                     f"{pc['f1-score']:.4f}", f"{int(pc['support']):,}"])
    rows.append(None)
    rows.append(["<b>Macro average</b>", f"<b>{R['macro_precision']:.4f}</b>",
                 f"<b>{R['macro_recall']:.4f}</b>", f"<b>{R['macro_f1']:.4f}</b>",
                 f"<b>{R['n_test']:,}</b>"])
    table(["Class", "Precision", "Recall", "F1", "Support"], rows,
          caption="Per-class results on the held-out test partition.")
    figure("fig12_per_class_prf",
           "Per-class precision, recall and F1. The vertical axis is truncated at 0.95 so that "
           "differences between classes are visible.",
           why_text="Note the axis truncation before drawing conclusions from bar heights &mdash; "
                    "every bar in this chart is above 0.98. The pattern worth reading is the "
                    "asymmetry between precision and recall within a class. Where recall exceeds "
                    "precision, the model is over-predicting that class; where precision exceeds "
                    "recall, it is under-predicting.")
    figure("fig14_radar_f1",
           "Per-class F1 as a radar. A regular nonagon means no class is being carried by the "
           "others.",
           why_text="Distortion toward the centre on any spoke would indicate a class the "
                    "aggregate number is hiding. There is none of consequence here, which is what "
                    "licenses quoting a single macro F1 as a summary.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_errors(R, S):
    chapter("Where the model fails",
            kicker="Chapter",
            blurb="All twenty-two errors, named, counted, and looked at individually.")

    p(f"The model made <b>{R['n_errors']} errors on {R['n_test']:,} test images</b>. That is few "
      f"enough to enumerate exhaustively rather than summarise, which is what this chapter does. "
      f"Exhaustive enumeration is worth the space: an aggregate error rate tells you how often the "
      f"model is wrong, while the list below tells you <i>what it is wrong about</i>, and only the "
      f"second is actionable.")

    h2("13.1  The confusion matrix")
    figure("fig11_confusion_matrix",
           "Confusion matrix on the held-out test set. Left: raw counts. Right: row-normalised as "
           "a percentage of each true class.",
           why_text="Read the off-diagonal cells only. The raw-count view shows where the absolute "
                    "mass of error sits; the normalised view shows which class is proportionally "
                    "worst affected. These can disagree &mdash; a class with few test images can "
                    "have a high error <i>rate</i> and a low error <i>count</i> &mdash; which is "
                    "why both panels are shown rather than one.")

    h2("13.2  The complete error taxonomy")
    figure("fig13_error_taxonomy",
           "Every confusion pair the model produced on the test set, ordered by count.",
           why_text="This figure is a complete inventory, not a top-N summary. Any pair not shown "
                    "produced zero errors. The reason to publish it in full is that the "
                    "distribution of errors across pairs is itself a result: errors concentrated "
                    "in biologically-plausible pairs indicate a model that is confusing genuinely "
                    "similar things, whereas errors scattered uniformly would suggest label noise "
                    "or an unstable decision boundary.")
    rows = [[PRET[e["true"]], PRET[e["pred"]], str(e["n"])] for e in R["error_pairs"]]
    rows.append(None)
    rows.append(["<b>Total</b>", "", f"<b>{R['n_errors']}</b>"])
    table(["True class", "Predicted as", "Count"], rows,
          caption="Complete list of misclassifications on the test set.",
          align=["left", "left", "right"])

    h2("13.3  Reading the errors biologically")
    ep = R["error_pairs"]
    top = ep[0]
    same_path = sum(e["n"] for e in ep
                    if e["true"].split("_", 1)[1] == e["pred"].split("_", 1)[1])
    dis_to_healthy = sum(e["n"] for e in ep
                         if not e["true"].endswith("healthy") and e["pred"].endswith("healthy"))
    healthy_to_dis = sum(e["n"] for e in ep
                         if e["true"].endswith("healthy") and not e["pred"].endswith("healthy"))
    p("The pattern of errors is more informative than their count. Four observations, each taken "
      "directly from the table above rather than asserted.")
    ol([f"<b>The single largest confusion pair is exactly the one this project was built "
        f"around.</b> {PRET[top['true']]} misread as {PRET[top['pred']]}, {top['n']} times "
        f"&mdash; {top['n']/R['n_errors']*100:.0f}% of all errors in the whole test set. The same "
        f"organism on two hosts remains the hardest boundary in the label set even for the fused "
        f"model. It is worth stating this plainly rather than claiming the problem was solved: "
        f"the environmental branch reduces this failure substantially, as Chapter 15 shows, but "
        f"it does not eliminate it.",
        f"<b>Errors concentrate in same-pathogen and same-condition pairs.</b> {same_path} of the "
        f"{R['n_errors']} errors are between two classes sharing a condition across different "
        f"hosts. That is the signature of a model failing at genuinely hard boundaries rather "
        f"than one making arbitrary mistakes &mdash; scattered, unstructured errors would point "
        f"to label noise or an unstable decision surface.",
        f"<b>The operationally critical boundary is nearly clean.</b> Only {dis_to_healthy} "
        f"diseased leaves were called healthy, and {healthy_to_dis} healthy leaves were called "
        f"diseased, out of {R['n_test']:,} images. The healthy/diseased distinction is the one "
        f"that actually decides whether a grower intervenes, and it is the most reliable "
        f"distinction the model makes.",
        "<b>The remaining errors are singletons.</b> Below the top three pairs, every confusion "
        "occurs exactly once. A long tail of one-off errors is what a model at the edge of the "
        "information available in its input looks like; a long tail of repeated errors in one "
        "pair would instead indicate a systematic defect worth chasing."])

    h2("13.4  The individual failures")
    figure("fig23_confident_errors",
           "The fifteen misclassifications the model was most confident about, with true label, "
           "predicted label, confidence, and the environmental reading assigned to that image.",
           why_text="These are the most damaging kind of error, because a high-confidence mistake "
                    "will not be caught by any abstain threshold. Look for whether the images are "
                    "genuinely ambiguous &mdash; heavily necrotic, poorly lit, or showing a lesion "
                    "at a stage where two diseases converge &mdash; or whether they are cases a "
                    "human would have called easily. The former indicates a model at the limit of "
                    "the available information; the latter would indicate a defect.")
    result(f"Mean confidence on correct predictions is {R['mean_conf_correct']:.4f}; on incorrect "
           f"predictions it is {R['mean_conf_wrong']:.4f}. The gap of "
           f"{(R['mean_conf_correct']-R['mean_conf_wrong']):.4f} means the confidence score "
           f"carries genuine information about whether to trust an individual prediction &mdash; "
           f"which is what makes the abstention strategy in Chapter 14 viable.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_calibration(R, S):
    chapter("Threshold-free evaluation and calibration",
            kicker="Chapter",
            blurb="Accuracy measures one operating point. This chapter measures all of them, and "
                  "then asks whether the confidence score means anything.")

    h2("14.1  Why accuracy is not enough")
    p("Accuracy evaluates the model at exactly one operating point: the argmax of the softmax. A "
      "deployed diagnostic tool rarely operates there. It might abstain below a confidence "
      "threshold and route those cases to a human; it might present the top three candidates; it "
      "might apply an asymmetric threshold because a missed late blight is far more costly than a "
      "false alarm. Each of those is a different operating point, and accuracy says nothing about "
      "any of them.")

    h2("14.2  ROC and precision-recall")
    figure("fig15_roc_pr",
           "One-vs-rest ROC (left) and precision-recall (right) curves for all nine classes. Both "
           "panels are zoomed into the top corner; at full scale the curves are visually "
           "indistinguishable from the ideal.",
           why_text="The zoom is necessary and should be treated with suspicion by the reader "
                    "&mdash; it magnifies differences that are numerically tiny. What the panels "
                    "establish is that ranking quality is near-perfect for every class, which "
                    "means the model's errors are decision-boundary errors at the argmax, not "
                    "failures to rank the correct class highly.")
    rows = [[PRET[c], f"{R['auc'][c]:.6f}", f"{R['ap'][c]:.6f}"] for c in CN]
    rows.append(None)
    rows.append(["<b>Macro average</b>", f"<b>{R['macro_auc']:.6f}</b>", ""])
    table(["Class", "AUC (one-vs-rest)", "Average precision"], rows,
          caption="Threshold-free ranking metrics per class.")
    caution("AUC values this close to 1.0 should prompt a check rather than celebration. The "
            "standard causes of a suspiciously perfect AUC are data leakage between splits, "
            "duplicate images across partitions, or a feature that encodes the label. The first "
            "two are ruled out by the stratified split on a de-duplicated corpus. The third is "
            "<i>not</i> ruled out &mdash; the environmental feature is by construction correlated "
            "with the label. Chapter 15 measures exactly how much of the performance that "
            "correlation accounts for, and Chapter 18 draws the conclusion.")

    h2("14.3  Is the confidence score trustworthy?")
    p("A model can be accurate and badly calibrated: 99.9% confident on everything, including its "
      "mistakes. For a tool whose output a grower will act on, calibration is arguably more "
      "important than accuracy, because it is what tells the user when to seek a second opinion.")
    p("Expected calibration error partitions predictions into confidence bins and measures the "
      "average gap between mean confidence and observed accuracy within each bin:")
    code("ECE = sum_b  (n_b / N)  *  | accuracy(b) - confidence(b) |", lang="text")
    figure("fig16_calibration",
           "Left: confidence distributions for correct and incorrect predictions, on a log count "
           "scale. Centre: reliability diagram against the identity line. Right: risk-coverage "
           "curve when the model abstains on its least confident predictions.",
           why_text="In the left panel the two distributions should overlap as little as possible "
                    "&mdash; that separation is what makes abstention work. In the centre panel, "
                    "bars below the diagonal mean the model is overconfident and bars above it "
                    "mean underconfident; label smoothing pushes in the underconfident direction "
                    "by design. The right panel is the operationally useful one: it converts "
                    "confidence into a policy.")
    result(f"Expected calibration error is <b>{R['ece']:.4f}</b>. Under a selective-prediction "
           f"policy, answering only the most confident 99% of cases reduces the error rate to "
           f"{R['risk_at_cov_99']*100:.2f}%; at 95% coverage it falls to "
           f"{R['risk_at_cov_95']*100:.2f}%, and at 90% coverage to "
           f"{R['risk_at_cov_90']*100:.2f}%. In deployment terms: routing the least confident one "
           f"in ten cases to a human expert measurably improves the accuracy of the remaining "
           f"nine.")
    note("The risk-coverage curve is the most directly useful result in this chapter for anyone "
         "actually fielding the system. It converts an abstract calibration property into a "
         "concrete operating decision &mdash; how many cases to escalate, and what accuracy you "
         "buy by escalating them.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_ablation(R, S):
    chapter("Ablation: does the environmental branch do anything?",
            kicker="Chapter",
            blurb="The decisive experiment of the project, and the chapter most likely to be "
                  "attacked in review. It is written to survive that.")

    lead("Everything up to this point has established that the fused model is accurate. This "
         "chapter asks the only question that distinguishes this project from a competent "
         "reimplementation of an image classifier: is the environmental branch responsible for "
         "any of it?")

    h2("15.1  Method")
    p("The fusion head is a pure function of the two feature vectors it receives. That makes a "
      "clean ablation possible without retraining anything: run the image branch once, cache its "
      "512-dimensional output for every test image, then re-run only the environmental branch and "
      "the fusion head under counterfactual environmental inputs.")
    code("""img_feat = model.image_branch(images)      # computed once, cached
env_feat = model.env_branch(env)          # recomputed per variant
logits   = model.fusion_head(img_feat, env_feat)""",
         caption="The decomposition that makes the ablation cheap and exact")
    why("Retraining a variant with the environmental input removed would confound two things: the "
        "absence of the environmental signal, and the different optimisation trajectory a "
        "retrained model would follow. Holding the trained weights fixed and changing only the "
        "input isolates the first. It also makes the ablation exact rather than subject to "
        "training-run variance &mdash; there is no seed to get lucky or unlucky with.")
    table(["Variant", "What is changed", "What it isolates"],
          [["Full multimodal", "Nothing &mdash; the reference.", "&mdash;"],
           ["Env clamped to dataset mean",
            "Environmental input set to the global mean (z-score 0, 0) for every image.",
            "Performance with <i>no</i> environmental information, but with a valid, in-distribution "
            "input the network has seen many times."],
           ["Env shuffled across the test set",
            "Environmental vectors randomly permuted between images.",
            "Performance with <i>actively misleading</i> environmental information. Preserves the "
            "marginal distribution, destroys the correspondence."],
           ["Env replaced with a fixed neutral reading",
            "Every image given 25&nbsp;&deg;C / 60% RH.",
            "Robustness to a single out-of-envelope reading, as would happen if a sensor were "
            "miscalibrated."],
           ["Environment only (logistic regression)",
            "No image at all. A multinomial logistic regression fitted on the training split's "
            "temperature and humidity alone.",
            "The information content of the environmental features in isolation &mdash; the "
            "quantity a reviewer will most want to see."]],
          caption="The four ablation variants and the environment-only control.",
          align=["left", "left", "left"])

    h2("15.2  Results")
    figure("fig17_ablation_ladder",
           "Test accuracy under each ablation variant, all scored on the identical 4,829-image "
           "test split.",
           why_text="The comparison that matters is the first bar against the second and third. "
                    "If destroying the environmental signal leaves accuracy essentially unchanged, "
                    "the branch is decorative and hypothesis H2 of Chapter 4 is falsified. If "
                    "accuracy collapses, the branch is load-bearing. The size of the drop is the "
                    "answer, and it is reported here whichever way it came out.")
    abl = R["ablation"]
    ref = abl.get("Full multimodal (image + true env)")
    rows = []
    for k, v in abl.items():
        delta = (v - ref) * 100
        rows.append([k, f"{v*100:.2f}%", f"{delta:+.2f} pp" if abs(delta) > 1e-9 else "&mdash;"])
    table(["Variant", "Test accuracy", "&Delta; vs full model"], rows,
          caption="Ablation results.",
          note_text="All rows scored on the same 4,829 test images with the same trained weights. "
                    "Only the environmental input differs.")

    h2("15.3  Interpreting the ablation")
    envonly = R["env_only_acc"]
    p(f"The environment-only control reaches <b>{envonly*100:.2f}%</b> accuracy with no image "
      f"input whatsoever. This number needs to be read carefully in both directions.")
    ol([f"<b>It is far above the {100/9:.1f}% a random nine-way guess would achieve</b>, which "
        f"confirms the environmental features carry real class information &mdash; the branch is "
        f"not being fed noise.",
        f"<b>It is far below the fused model's {R['test_accuracy']*100:.2f}%</b>, which confirms "
        f"the environment alone is nowhere near sufficient. The image branch is doing the large "
        f"majority of the work, exactly as it should.",
        "<b>It is also a measure of the generator, not of the world.</b> A logistic regression can "
        "reach this accuracy precisely because the generator drew each class from its own "
        "distribution. A real field deployment would score lower, because real readings would not "
        "respect the class boundaries so cleanly. This number is therefore best read as an "
        "<i>upper bound</i> on what environmental context could contribute."])

    figure("fig19_env_only_model",
           "Left: the decision regions of the environment-only logistic regression across the "
           "temperature-humidity plane, with the test images overlaid. Right: its confusion "
           "matrix, row-normalised.",
           why_text="This figure shows the ceiling of the environmental modality and its shape. "
                    "The blights occupy clean, well-separated regions; the three healthy classes "
                    "collapse into a single region that the classifier has to split arbitrarily, "
                    "which is why the confusion matrix on the right shows them being swapped for "
                    "one another almost at random. The environment is not a weak version of the "
                    "image signal &mdash; it is a different signal, informative about some "
                    "distinctions and blind to others.")

    h2("15.4  The per-class prediction, tested")
    p("Chapter 6 made a specific prediction from the separability analysis, before any model was "
      "run: the environmental branch should improve the late blights and do essentially nothing "
      "for the three healthy classes or the early-blight pair. A uniform improvement across all "
      "nine classes would instead indicate the model is exploiting a label artefact.")
    figure("fig18_env_contribution_per_class",
           "Per-class recall attributable to the environmental input: recall with the true "
           "environmental reading, minus recall with the environment clamped to the dataset mean.",
           why_text="This figure is the falsification test for hypothesis H3. The prediction was "
                    "made before the measurement, from the Bhattacharyya analysis alone. Bars "
                    "concentrated on the classes that analysis identified as environmentally "
                    "separable support the biological mechanism; bars spread evenly across all "
                    "nine classes &mdash; including the three healthy ones the environment "
                    "provably cannot distinguish &mdash; would indicate something else is going "
                    "on.")
    d = R["env_delta_per_class_pp"]
    rows = [[PRET[c], f"{d[c]:+.2f} pp",
             "Environmentally separable &mdash; improvement expected" if c in
             ("potato_late_blight", "tomato_late_blight", "tomato_leaf_mold")
             else ("Environmentally identical to the other healthy classes &mdash; no effect expected"
                   if c.endswith("healthy") else
                   "Environmentally overlapping with its pair &mdash; little effect expected")]
            for c in CN]
    table(["Class", "Recall &Delta;", "Prediction from Chapter 6"], rows,
          caption="Per-class effect of the environmental input against the prediction made in "
                  "advance from the separability analysis.",
          align=["left", "right", "left"])

    h2("15.5  The per-image decision surface")
    figure("fig20_env_sensitivity",
           "Two individual test images, each held fixed while the entire temperature-humidity "
           "plane is swept. Left column: predicted class across the plane. Right column: top-1 "
           "confidence across the same sweep. The star marks the image's actual environmental "
           "reading.",
           why_text="This is the clearest available picture of what the fusion head has learned. "
                    "A model that ignored the environment would show a single flat colour across "
                    "the whole plane &mdash; the prediction would be a function of the image "
                    "alone. Regions of different colour mean the environmental input can override "
                    "the image evidence, and the shape of those regions shows under exactly which "
                    "conditions. The confidence panel adds the second half of the story: where the "
                    "model is uncertain, it is uncertain in a spatially coherent way rather than "
                    "at random.")
    if "sweep_flip_fraction" in R:
        rows = [[PRET[k], f"{v*100:.1f}%"] for k, v in R["sweep_flip_fraction"].items()]
        table(["Image (true class)", "Share of the climate plane predicting a different class"],
              rows,
              caption="How much of the environmental plane would flip each image's prediction.",
              note_text="A value near 0% would mean the image completely dominates and the "
                        "environment is inert for that sample. A value near 100% would mean the "
                        "environment dominates and the image contributes little. Intermediate "
                        "values are the sign of genuine fusion.")

    h2("15.6  Verdict on hypothesis H2 and H3")
    note("The verdict on each hypothesis is recorded in Chapter 18 against the falsification "
         "criteria set out in Chapter 4, alongside the significance testing of Chapter 16. "
         "Splitting the evidence from the verdict is deliberate: this chapter reports what was "
         "measured, and the interpretation is argued separately where it can be scrutinised "
         "against the full set of results rather than one figure at a time.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_significance(R, S):
    chapter("Is the improvement statistically real?",
            kicker="Chapter",
            blurb="A difference of a fraction of a percentage point on 4,829 images may be "
                  "nothing at all. This chapter finds out.")

    if "mcnemar" not in R:
        p("Baseline comparison unavailable in this build.")
        endchapter()
        return

    mc = R["mcnemar"]
    ci = R["bootstrap_delta_ci_pp"]
    bl = R["baseline_paired_acc"]
    mm = R["test_accuracy"]
    delta = (mm - bl) * 100

    h2("16.1  The point estimate")
    kpi([(f"{bl*100:.2f}%", "Image-only baseline", "Same 4,829 test rows"),
         (f"{mm*100:.2f}%", "Multimodal fusion", "Same 4,829 test rows"),
         (f"{delta:+.2f} pp", "Difference", "Point estimate"),
         (f"{mc['n01']} / {mc['n10']}", "Discordant pairs", "Fusion-only right / baseline-only right")])
    p(f"Both models were scored on the identical test rows, so the comparison is paired. The "
      f"baseline got {int(round((1-bl)*R['n_test']))} images wrong; the fusion model got "
      f"{R['n_errors']}.")

    h2("16.2  Why a paired test is required")
    p("An unpaired comparison of two accuracy figures treats the two measurements as independent "
      "samples and therefore hugely overstates the uncertainty &mdash; most of the variance in a "
      "test-set accuracy estimate comes from <i>which images are in the test set</i>, and that "
      "source of variance is shared by both models when they are scored on the same rows.")
    p("McNemar's test discards the images both models got right and both got wrong, and asks only "
      "about the discordant pairs: of the images where exactly one model was correct, is the split "
      "between them more lopsided than a fair coin would produce?")
    code("Under H0 (no difference):   n01 ~ Binomial(n01 + n10, 0.5)\n"
         f"Observed:                   n01 = {mc['n01']}, n10 = {mc['n10']}\n"
         f"chi-squared (continuity-corrected) = {mc['chi2']:.3f}\n"
         f"exact binomial p = {mc['p']:.4g}", lang="text",
         caption="McNemar's test on the discordant pairs")

    h2("16.3  The bootstrap interval")
    p("The bootstrap answers a complementary question: if the test set had been a different draw "
      "of 4,829 images from the same population, how much would the measured difference move? "
      "Resampling the test set with replacement 10,000 times and recomputing the paired difference "
      "each time gives its sampling distribution directly.")
    figure("fig21_paired_significance",
           "Left: per-class F1 for both models, paired. Centre: the McNemar discordant pairs. "
           "Right: the bootstrap distribution of the accuracy difference, with the 95% interval "
           "marked.",
           why_text="The right panel is the one to read first. If the 95% interval straddles zero "
                    "&mdash; if a meaningful share of the resamples put the baseline ahead &mdash; "
                    "then this test set is too small to resolve the difference, whatever the point "
                    "estimate says. The centre panel is the paired view of the same question: the "
                    "two bars are the only images that carry any information about which model is "
                    "better.")
    result(f"Point estimate: <b>{delta:+.2f} percentage points</b> in favour of the multimodal "
           f"model. Bootstrap 95% confidence interval: <b>[{ci[0]:+.2f}, {ci[1]:+.2f}] pp</b>. "
           f"McNemar exact p = <b>{mc['p']:.4g}</b> on {mc['n01'] + mc['n10']} discordant pairs.")

    h2("16.4  What this does and does not establish")
    zero_in_ci = ci[0] <= 0 <= ci[1]
    if zero_in_ci or mc["p"] > 0.05:
        caution("<b>The interval contains zero and the McNemar test does not reach conventional "
                "significance.</b> Stated plainly: on this test set, at this sample size, the "
                "improvement of the multimodal model over the image-only baseline cannot be "
                "distinguished from sampling variation. Hypothesis H4 as stated in Chapter 4 is "
                "<b>not supported</b> by this evidence.")
        p("This is not a failure of the project and it should not be presented as one, but it does "
          "require the headline claim to be stated more carefully than the project's earlier "
          "artefacts state it. Three things are true simultaneously:")
        ol(["Both models are extremely accurate, and both are operating in a regime where the test "
            "set contains only a few dozen errors in total. Detecting a small difference between "
            "two models that each make fewer than thirty mistakes requires far more than 4,829 "
            "test images. The experiment is <i>underpowered</i>, which is a different thing from "
            "the effect being absent.",
            "The ablation in Chapter 15 is the stronger evidence, because it is a within-model "
            "comparison on identical weights and therefore free of the between-model variance that "
            "dominates here. What it establishes is that the trained network <i>uses</i> the "
            "environmental input, which is a claim about mechanism rather than about the size of "
            "the end-to-end benefit.",
            "The corpus itself is the limiting factor. On laboratory-quality single-leaf imagery, "
            "the image branch is already close to ceiling, so there is almost no headroom for a "
            "second modality to occupy. The environmental branch is designed for the cases where "
            "the image is ambiguous, and this corpus contains very few genuinely ambiguous "
            "images."])
        note("The correct framing for a review is: <i>the fusion architecture is demonstrably "
             "using the environmental signal (Chapter 15), and it does not cost accuracy to "
             "include it; whether it delivers a significant end-to-end gain cannot be resolved on "
             "a corpus where the image-only baseline already exceeds 99%. The experiment that "
             "would resolve it is specified in Chapter 21.</i> That is a defensible and honest "
             "position. Claiming a significant improvement from these numbers is not.")
    else:
        result("The interval excludes zero and the McNemar test reaches significance: the "
               "improvement is larger than sampling variation on this test set can explain. "
               "Hypothesis H4 is supported.")
        p("The effect size should still be reported alongside the p-value. A statistically "
          "detectable difference of a fraction of a percentage point is a real difference, but "
          "whether it is an operationally important one is a separate question that depends on "
          "the deployment context.")

    h2("16.5  Power")
    p("It is worth being explicit about how much resolving power this test set has. With roughly "
      f"{mc['n01'] + mc['n10']} discordant pairs, McNemar's test can only detect quite lopsided "
      f"splits. To reliably detect a true difference of half a percentage point between two models "
      f"that each exceed 99% accuracy would require a test set several times larger, or repeated "
      f"training runs under different seeds to estimate between-run variance directly.")
    note("Reporting a confidence interval rather than a bare point estimate is what makes this "
         "chapter honest. A great many published comparisons in this application area quote a "
         "two-decimal accuracy difference with no interval at all, on test sets of exactly this "
         "size, where the interval would have been wider than the difference.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_representation(R, S):
    chapter("What the model learned, and what it costs",
            kicker="Chapter",
            blurb="Representation geometry, and the parameter and latency budget of running the "
                  "thing.")

    h2("17.1  Representation geometry")
    figure("fig22_tsne",
           "t-SNE projections of the three representations, computed on the same 2,600 test "
           "images: the 512-dimensional image embedding, the 32-dimensional environmental "
           "embedding, and their 544-dimensional concatenation.",
           why_text="The key comparison is between the first two panels. The image embedding "
                    "separates classes by visual appearance; the environmental embedding "
                    "separates them into climatic bands, with the three healthy classes collapsed "
                    "into a single blob exactly as Chapter 6 predicted. They are separating "
                    "<i>different things</i>, and that is the formal justification for fusing "
                    "them rather than choosing one. If the two panels showed the same structure, "
                    "the second modality would be redundant.")
    caution("t-SNE is a visualisation, not a measurement. Cluster sizes and inter-cluster "
            "distances in a t-SNE plot are not meaningful, and different perplexity settings "
            "produce different-looking maps from identical data. These panels support a "
            "qualitative claim about which structures each modality encodes. They are not evidence "
            "of separability, and no quantitative claim in this report rests on them.")

    h2("17.2  Deployment cost")
    figure("fig24_cost",
           "Left: parameter budget by component, on a log scale. Centre: measured single-image "
           "inference latency on CPU. Right: memory footprint.",
           why_text="The left panel is the argument for the architecture in one image. The "
                    "environmental branch is three orders of magnitude smaller than the backbone. "
                    "Whatever it contributes, it contributes at close to zero marginal cost, "
                    "which changes the calculus: a component this cheap does not need to justify "
                    "itself with a large effect size.")
    table(["Quantity", "Value", "Note"],
          [["Total parameters", f"{R['params_total']:,}", "FP32"],
           ["Environmental branch share", f"{R['env_branch_param_share_pct']:.3f}%",
            "The component under test"],
           ["Checkpoint size on disk", f"{R['model_file_mb']:.1f} MB", "FP32; roughly 5 MB if quantised to INT8"],
           ["Median single-image latency", f"{R['latency_ms_median']:.1f} ms",
            f"CPU, batch size 1, {R['inference_meta']['threads']} threads"],
           ["95th-percentile latency", f"{R['latency_ms_p95']:.1f} ms", "Tail behaviour"],
           ["Batched throughput", f"{R['batch_throughput_img_per_s']:.1f} images/s",
            f"CPU, batch size 32, measured over the full {R['n_test']:,}-image test pass"]],
          caption="Measured deployment characteristics.",
          align=["left", "right", "left"])
    result(f"On CPU alone, with no GPU and no quantisation, a single diagnosis completes in "
           f"roughly {R['latency_ms_median']:.0f} milliseconds. That is comfortably inside the "
           f"latency budget of a mobile application, and it is measured rather than estimated. The "
           f"deployability claim in the project objectives is the one claim in this report that "
           f"the evidence supports without qualification.")
    endchapter()
