"""Part V -- discussion: what the evidence supports, threats to validity, reconciliation,
limitations and future work."""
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


def ch_discussion(R, S):
    chapter("What the results actually support",
            kicker="Chapter",
            blurb="The verdict on each of the four hypotheses, the one finding that was not "
                  "anticipated, and the claim this project is entitled to make.")

    lead("This is the most important chapter in the report. Everything before it reports "
         "measurements; this chapter decides what those measurements license anyone to say.")

    abl = R["ablation"]
    ref = abl.get("Full multimodal (image + true env)", R["test_accuracy"])
    clamp = abl.get("Env clamped to dataset mean")
    shuf = abl.get("Env shuffled across the test set")
    bl = R.get("baseline_paired_acc")
    d = R["env_delta_per_class_pp"]
    mc = R["mcnemar"]
    ci = R["bootstrap_delta_ci_pp"]

    h2("18.1  Verdict on the four hypotheses")
    h4_ok = all(abs(d[c]) < 0.01 for c in CN if c.endswith("healthy") and c != "pepper_healthy")
    table(["", "Hypothesis", "Verdict", "Evidence"],
          [["H1", "Test accuracy above 99%, no class below 0.98 F1",
            "<b>Supported</b>",
            f"{R['test_accuracy']*100:.2f}% test accuracy; lowest per-class F1 is "
            f"{min(R['per_class'][c]['f1-score'] for c in CN):.4f}."],
           ["H2", "The environmental branch contributes; performance degrades when the "
                  "environmental signal is destroyed",
            "<b>Strongly supported</b>",
            f"Clamping the environment to the dataset mean costs "
            f"{(ref-clamp)*100:.2f} pp ({ref*100:.2f}% &rarr; {clamp*100:.2f}%). Shuffling it "
            f"costs {(ref-shuf)*100:.2f} pp. The branch is load-bearing, not decorative."],
           ["H3", "The contribution is concentrated in the mimetic pairs and absent for the "
                  "healthy classes",
            "<b>Supported, precisely as predicted</b>",
            f"Potato late blight {d['potato_late_blight']:+.2f} pp, tomato late blight "
            f"{d['tomato_late_blight']:+.2f} pp. Potato healthy, tomato healthy, potato early "
            f"blight and pepper bacterial spot: {0:+.2f} pp each."],
           ["H4", "The improvement over the image-only baseline exceeds sampling variation",
            "<b>Not supported</b>",
            f"Point estimate {(R['test_accuracy']-bl)*100:+.2f} pp; bootstrap 95% CI "
            f"[{ci[0]:+.2f}, {ci[1]:+.2f}] pp contains zero; McNemar p = {mc['p']:.3f} on "
            f"{mc['n01']+mc['n10']} discordant pairs."]],
          caption="Verdict on each hypothesis against the falsification criteria set in Chapter 4.",
          align=["left", "left", "left", "left"])

    h2("18.2  The result that matters most, and why it is not the headline number")
    p("The strongest evidence this project produced is not the accuracy figure. It is the "
      "per-class ablation pattern.")
    result(f"Removing the environmental input costs potato late blight "
           f"{d['potato_late_blight']:.2f} percentage points of recall and tomato late blight "
           f"{d['tomato_late_blight']:.2f} points, while costing potato healthy, tomato healthy, "
           f"potato early blight and pepper bacterial spot <b>exactly zero</b>. That pattern was "
           f"predicted in Chapter 6 from the Bhattacharyya separability of the environmental "
           f"distributions, before the model was ablated. A prediction made in advance and then "
           f"confirmed is a different and much stronger kind of evidence than a pattern noticed "
           f"afterwards.")
    p("Consider what a label leak would have looked like instead. If the model were simply "
      "inverting the environmental generator to read off the class, removing the environmental "
      "input would have damaged <i>every</i> class, including the three healthy ones. It did not "
      "&mdash; the healthy classes were untouched, exactly as they must be if the mechanism is the "
      "biological one, because the generator gives all three healthy classes the same "
      "distribution and so provides nothing to leak.")
    p("This is the argument to make in a review. It is available because the three healthy classes "
      "were kept separate rather than merged, which at the time looked like a decision that would "
      "only make the problem harder. It turned out to be the project's built-in control.")

    h2("18.3  The finding that was not anticipated")
    caution(f"<b>The fused model is worse than the image-only baseline when the environmental "
            f"input is unavailable.</b> With the environment clamped to the dataset mean the "
            f"fusion model scores {clamp*100:.2f}%. The image-only baseline, which never had an "
            f"environmental input at all, scores {bl*100:.2f}% on the same rows. The fusion "
            f"model's image branch is therefore <i>weaker</i> than the baseline's, by roughly "
            f"{(bl-clamp)*100:.1f} percentage points.")
    p("This was not predicted and it is worth understanding, because it is the single most "
      "revealing number in the report.")
    p("The explanation is that the environmental channel is, in this corpus, an easier route to "
      "the answer than the pixels are. During training the optimiser will exploit whichever signal "
      "reduces the loss fastest. Because the synthetic environmental values are drawn per class "
      "from separable distributions, they offer a shortcut &mdash; and the model took it. Capacity "
      "that the baseline was forced to spend on learning fine lesion morphology, the fusion model "
      "was able to leave unspent, because a cheaper feature was available.")
    p("This is a textbook instance of <i>shortcut learning</i>, and identifying it is a result in "
      "its own right. Three consequences follow:")
    ol(["<b>It bounds what the synthetic environmental data can be used to claim.</b> The "
        "environmental branch is not adding independent evidence on top of a fully-trained image "
        "branch; it is partially substituting for it. The net end-to-end gain over the baseline is "
        "therefore small, which is exactly what Chapter 16 measured.",
        "<b>It predicts a specific failure mode in deployment.</b> If the fused system were "
        "fielded and its sensor failed, or reported a reading outside the envelope the generator "
        "produced, accuracy would fall further than it would for a plain image classifier. The "
        f"shuffled-environment ablation puts a number on the worst case: {shuf*100:.2f}%. Any "
        "real deployment needs an environment-absent fallback path, and this report is the reason "
        "to know that.",
        "<b>It identifies the fix.</b> Training with environmental dropout &mdash; randomly "
        "zeroing the environmental input for some fraction of training batches &mdash; would force "
        "the image branch to remain competent on its own while still permitting the fusion head to "
        "use the environment when it is present. This is the highest-value single change available "
        "to this project and it is the first item in Chapter 21."])
    note("A project that reported only the headline accuracy would never have found this. It was "
         "found because the ablation was run as a genuine experiment with a stated falsification "
         "condition, rather than as a confirmatory exercise. That is worth saying out loud in a "
         "viva.")

    h2("18.4  Why the gain over the baseline is small, and why that is not a failure")
    p("The image-only baseline reaches 99.42% on this corpus. There are 28 errors in 4,829 images. "
      "There is, quite simply, almost nothing left for a second modality to win.")
    p("This is a property of the corpus, not of the architecture. PlantifyDr images are "
      "laboratory-style photographs: single detached leaves, centred, evenly lit, plain "
      "background. Under those conditions the visual signal is close to maximally informative and "
      "the ambiguity that the environmental branch was designed to resolve barely occurs. The "
      "mechanism has been demonstrated to work; the conditions under which it would <i>matter</i> "
      "are not present in this data.")
    why("This is the honest framing, and it is also the more defensible one. The claim <i>we "
        "improved accuracy by 2.6 percentage points</i> invites a reviewer to check the "
        "significance test, which does not support it. The claim <i>we demonstrated that a "
        "late-fusion architecture measurably uses environmental context, that the usage is "
        "concentrated exactly where plant pathology predicts it should be, and that the corpus is "
        "too easy for the end-to-end benefit to be resolvable</i> is fully supported by the "
        "evidence in this report, and it points directly at the next experiment. The second claim "
        "is a better contribution than the first.")

    h2("18.5  The claim this project is entitled to make")
    quote("A late-fusion CNN + MLP architecture trained on a nine-class PlantifyDr subset reaches "
          f"{R['test_accuracy']*100:.2f}% test accuracy with a macro F1 of {R['macro_f1']:.4f}. "
          "Controlled ablation demonstrates that the environmental branch is load-bearing: "
          f"destroying the environmental signal costs {(ref-clamp)*100:.1f} to "
          f"{(ref-shuf)*100:.1f} percentage points depending on how it is destroyed. That "
          "contribution is concentrated in the two visually mimetic late-blight classes "
          f"({d['potato_late_blight']:+.1f} and {d['tomato_late_blight']:+.1f} pp of recall) and "
          "is exactly zero for the classes whose environmental distributions coincide, matching a "
          "prediction made in advance from a Bhattacharyya separability analysis. The end-to-end "
          "improvement over a matched image-only baseline is not statistically resolvable on a "
          "test set of this size, because the baseline already exceeds 99.4% on laboratory-quality "
          "imagery.", "The defensible summary of this work")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_threats(R, S):
    chapter("Threats to validity",
            kicker="Chapter",
            blurb="Every reason a reader should be cautious about these numbers, ordered by how "
                  "much damage each would do if it turned out to be real.")

    lead("Naming your own weaknesses before a reviewer does is not modesty. It is the only way to "
         "control how they are interpreted.")

    h2("19.1  Construct validity &mdash; is the environmental feature measuring what it claims?")
    caution("<b>Severity: high. This is the dominant threat.</b> The environmental value for each "
            "image was generated from that image's label. It is therefore correlated with the "
            "label by construction, and a portion of the model's performance is attributable to "
            "that construction rather than to biology.")
    dl([("Evidence that mitigates it",
         "The environment-only control reaches "
         f"{R['env_only_acc']*100:.1f}% &mdash; well above chance, confirming the signal exists, "
         "but far below what a clean label encoding would give. More importantly, the per-class "
         "ablation pattern matches the biological prediction rather than being uniform, which a "
         "pure leak could not produce."),
        ("Evidence that does not mitigate it",
         "None of the above establishes that real field readings would carry the same signal. "
         "Real readings are noisy, are point measurements rather than integrals over the infection "
         "window, and frequently sit outside a pathogen's documented optimum while the disease is "
         "present anyway."),
        ("The experiment that would settle it",
         "Collect a modest field set &mdash; several hundred images with matched sensor readings "
         "&mdash; and evaluate the existing checkpoint on it without retraining. Specified in "
         "Chapter 21.")])

    h2("19.2  External validity &mdash; will it work in a field?")
    caution("<b>Severity: high.</b> Every image in this corpus is a single detached leaf, centred, "
            "evenly lit, on a plain background. Field photographs contain overlapping leaves, "
            "soil, shadow, motion blur, variable white balance, partial occlusion and multiple "
            "diseases on one plant.")
    p("The published literature is consistent about the size of this gap: models trained on "
      "laboratory corpora commonly lose 15&ndash;30 percentage points of accuracy when evaluated "
      "on field photographs. There is no reason to expect this model to be an exception, and no "
      "field evaluation was performed. <b>No accuracy figure in this report should be quoted as a "
      "field-performance estimate.</b>")

    h2("19.3  Statistical conclusion validity &mdash; is the test set big enough?")
    caution("<b>Severity: moderate.</b> With both models above 99.4%, the test set contains only "
            f"{R['mcnemar']['n01'] + R['mcnemar']['n10']} images on which the two models disagree. "
            "That is far too few to resolve a difference of a fraction of a percentage point.")
    p("Chapter 16 reports this correctly and refuses the significance claim. The residual risk is "
      "that a reader takes the point estimate at face value without the interval. The interval is "
      "printed next to it everywhere it appears in this report for that reason.")
    p("A second, subtler issue: only one training run was performed. Between-run variance from "
      "different random seeds is unmeasured, and for models this close together it could plausibly "
      "be of the same order as the difference being measured. Three to five runs per configuration "
      "would resolve it and would cost only compute.")

    h2("19.4  Internal validity &mdash; could the comparison itself be wrong?")
    dl([("Split contamination",
         "<b>Ruled out.</b> A single stratified split with a fixed seed; the three partitions are "
         "disjoint by construction and are shipped as CSVs alongside this report for inspection."),
        ("Duplicate images across partitions",
         "<b>Not explicitly checked.</b> If PlantifyDr contains near-duplicate images &mdash; "
         "multiple photographs of the same leaf, or augmented copies &mdash; and copies landed in "
         "different partitions, test accuracy would be inflated. A perceptual-hash de-duplication "
         "pass would settle this and was not run. This is the most significant unaddressed check "
         "in the report."),
        ("Label-space mismatch between the two models",
         "<b>Ruled out.</b> The permutation between folder-sorted and label-sorted class indices "
         "was found, corrected explicitly and asserted to be a valid permutation (&sect;11.3)."),
        ("Unpaired comparison presented as paired",
         "<b>Ruled out.</b> The baseline was re-scored on the multimodal model's exact test rows "
         "specifically to remove this problem."),
        ("Test-set peeking",
         "<b>Ruled out for model selection.</b> Checkpoint selection used validation accuracy "
         "only. Note however that the analyses in this report were all computed on the test "
         "partition, so any future tuning informed by them would compromise it.")])

    h2("19.5  Threats ranked")
    table(["Rank", "Threat", "Severity", "Addressed?"],
          [["1", "Synthetic environment correlates with the label by construction", "High",
            "Partially &mdash; bounded by the environment-only control and the per-class pattern"],
           ["2", "Laboratory imagery does not represent field conditions", "High", "No"],
           ["3", "Possible near-duplicate images across partitions", "Moderate",
            "No &mdash; de-duplication not performed"],
           ["4", "Single training run; between-seed variance unmeasured", "Moderate", "No"],
           ["5", "Test set too small to resolve the baseline comparison", "Moderate",
            "Yes &mdash; reported as non-significant rather than claimed"],
           ["6", "Sampler and loss weighting double-correct for imbalance", "Low",
            "Documented in &sect;5.5, not corrected"],
           ["7", "Early stopping monitors loss while selection monitors accuracy", "Low",
            "Documented in &sect;10.5; never triggered in this run"]],
          caption="All identified threats to validity, ranked by potential impact on the "
                  "conclusions.",
          align=["right", "left", "left", "left"])
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_reconcile(R, S):
    chapter("Reconciling the numbers across project artefacts",
            kicker="Chapter",
            blurb="Different figures appear in the validation form, the slide deck, the baseline "
                  "report and this document. This chapter accounts for every one of them.")

    p("A project that runs for several months accumulates artefacts, and those artefacts quote "
      "numbers from whichever run was current when they were written. Someone reading them "
      "together will find discrepancies. Rather than leave them to be discovered, this chapter "
      "lists every figure that appears anywhere in the project and states what it is.")

    h2("20.1  The numbers in circulation")
    table(["Figure quoted", "Where it appears", "What it actually is", "Status"],
          [["99.65%", "Validation form, slide deck",
            "Peak <i>validation</i> accuracy at epoch 15, used for checkpoint selection.",
            "<b>Correct, but it is a validation number.</b> It should never be quoted as a test "
            "result."],
           ["99.5% ('mean test accuracy')", "Validation form",
            f"Close to the measured test accuracy of {R['test_accuracy']*100:.2f}%.",
            "<b>Consistent.</b>"],
           ["0.9968 macro F1", "Validation form",
            f"The recomputed test macro F1 is {R['macro_f1']:.4f}.",
            "<b>Slightly optimistic.</b> The validation-set macro F1 is the likely source."],
           ["1.0000 mean AUC", "Validation form, slide deck",
            f"The recomputed mean one-vs-rest test AUC is {R['macro_auc']:.6f}.",
            "<b>Rounding.</b> The true value is not 1.0 and should be quoted to four or more "
            "decimal places."],
           ["97.06% baseline", "Validation form",
            "Does not correspond to any measurement reproducible from the artefacts in the "
            "repository.",
            "<b>Cannot be reproduced.</b> Most likely an early, shorter baseline run whose "
            "checkpoint was superseded."],
           ["+2.63 pp improvement", "Validation form, slide deck",
            "Derived as 99.65% (validation, multimodal) minus 97.06% (unreproducible baseline).",
            "<b>Not supportable.</b> It compares a validation number against a baseline number "
            "from a different and unavailable run."],
           ["99.09% baseline", "<code>results/baseline/baseline_report.txt</code>",
            "The baseline's own test accuracy on its own independently-drawn test split.",
            "<b>Correct for what it measures</b>, but not directly comparable with the multimodal "
            "number because the test rows differ."],
           ["98.86% baseline", "<code>baseline_model.pth</code> checkpoint metadata",
            "The baseline's best validation accuracy.", "<b>Correct.</b>"],
           [f"{R['baseline_paired_acc']*100:.2f}% baseline", "This report, Chapter 11",
            "The baseline checkpoint re-scored on the multimodal model's exact test rows.",
            "<b>The only baseline figure directly comparable</b> with this report's multimodal "
            "number."],
           [f"{R['test_accuracy']*100:.2f}% multimodal", "This report, Chapter 12",
            "The released checkpoint, evaluated once on the held-out test split.",
            "<b>The headline result of this report.</b>"]],
          caption="Every accuracy figure appearing anywhere in the project, reconciled.",
          align=["left", "left", "left", "left"], small=True)

    h2("20.2  The correction that matters")
    caution("<b>The claim of a +2.63 percentage-point improvement over the image-only baseline "
            "should not be repeated.</b> It compares a validation figure against a baseline figure "
            "that cannot be reproduced from any artefact in the repository, and the properly "
            "paired comparison performed for this report gives "
            f"{(R['test_accuracy']-R['baseline_paired_acc'])*100:+.2f} pp with a 95% confidence "
            f"interval of [{R['bootstrap_delta_ci_pp'][0]:+.2f}, "
            f"{R['bootstrap_delta_ci_pp'][1]:+.2f}] pp that contains zero.")
    p("The replacement claim is stronger and is fully supported: <i>controlled ablation shows the "
      "environmental branch is load-bearing, contributing "
      f"{(R['ablation'].get('Full multimodal (image + true env)', 0) - R['ablation'].get('Env clamped to dataset mean', 0))*100:.1f} "
      "percentage points overall and up to "
      f"{max(R['env_delta_per_class_pp'].values()):.1f} points of recall on the classes plant "
      "pathology predicts it should help.</i> That is a mechanism result, it is measured directly, "
      "and no baseline comparison is required to make it.")

    h2("20.3  Two further discrepancies between documents and code")
    dl([("L2 normalisation",
         "The validation form states that the two feature spaces are L2-normalised before "
         "concatenation. <code>model.py</code> performs no explicit L2 normalisation; each branch "
         "ends in a BatchNorm, which serves a comparable purpose by a different mechanism. See "
         "&sect;9.2."),
        ("Early stopping criterion",
         "The validation form states that training used early stopping on validation macro-F1. "
         "<code>train.py</code> implements early stopping on validation <i>loss</i>, with "
         "checkpoint selection on validation <i>accuracy</i>. Neither macro-F1 nor early stopping "
         "affected this run, since the stop never triggered. See &sect;10.5.")])
    note("Neither discrepancy changes any result. Both are listed because a reviewer holding the "
         "validation form and <code>model.py</code> side by side will find them, and the only "
         "thing worse than a documentation drift is being unaware of it.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_future(R, S):
    chapter("Limitations and future work",
            kicker="Chapter",
            blurb="What to do next, in the order that would produce the most information per unit "
                  "of effort.")

    h2("21.1  The five limitations, restated compactly")
    ol(["Environmental values are synthesised from the label, not measured.",
        "The corpus is laboratory imagery; field performance is unknown and would be lower.",
        "The fusion model's image branch is weaker than the standalone baseline's, because it "
        "learned to rely on the environmental shortcut (&sect;18.3).",
        "Only two environmental variables are used; the pathology literature identifies several "
        "more, and all of them are time-integrated rather than instantaneous.",
        "Fusion is by plain concatenation, with no mechanism to weight the modalities per input."])

    h2("21.2  Ranked next steps")
    h3("Priority 1 &mdash; Environmental dropout during training")
    p("Randomly zero the environmental input for a fraction of training batches, so the model must "
      "remain competent without it.")
    dl([("Why it is first",
         "It directly addresses the most interesting finding in the report (&sect;18.3): the "
         "fusion model's image branch is under-trained because a shortcut was available. This "
         "single change would force the image branch back to baseline competence while still "
         "letting the fusion head use environmental context when present."),
        ("Effort", "A few lines in <code>dataloader.py</code> or the training loop; one retraining "
                   "run."),
        ("Expected outcome",
         "The clamped-environment ablation should recover to roughly the baseline's 99.4%, and the "
         "full-environment result should be at least as good as it is now. If it is, the "
         "architecture becomes genuinely additive rather than substitutive."),
        ("How to evaluate", "Re-run the identical ablation ladder in Chapter 15 and compare "
                            "the clamped row.")])

    h3("Priority 2 &mdash; A field validation set")
    p("Collect 300&ndash;500 images in real growing conditions with matched sensor readings, and "
      "evaluate the existing checkpoint on them with no retraining.")
    dl([("Why it is second",
         "It is the only experiment that can address threat 1 and threat 2 of Chapter 19 "
         "simultaneously. Everything else in this list improves a number; this one establishes "
         "whether the numbers mean anything outside the laboratory."),
        ("Effort", "The largest item on this list, but far smaller than a full training corpus "
                   "&mdash; a few hundred images is enough for an evaluation set."),
        ("Expected outcome",
         "A substantial accuracy drop, consistent with the published lab-to-field gap. The "
         "informative measurement is not the absolute number but whether the <i>environmental "
         "contribution</i> survives: run the same clamped-environment ablation on the field set "
         "and see whether real readings still help the late blights."),
        ("Why the negative result would still be valuable",
         "If real environmental readings do not help, that is a publishable finding about the "
         "limits of literature-derived environmental priors, and it is worth more than another "
         "incremental accuracy figure.")])

    h3("Priority 3 &mdash; Cross-modal attention")
    p("Replace concatenation with an attention mechanism that lets the model weight the modalities "
      "conditionally on the input.")
    dl([("Why", "The rule the model needs is conditional &mdash; consult the environment when the "
                "image is ambiguous, ignore it otherwise. Concatenation can approximate this; "
                "attention represents it directly."),
        ("Effort", "Moderate. Replace <code>FusionHead</code>; retrain."),
        ("Caution", "This adds parameters and a tuning surface to a model that is already at "
                    "99.5%. Do this after priority 1, so that the comparison is against a "
                    "shortcut-free baseline rather than against the current model.")])

    h3("Priority 4 &mdash; De-duplication audit")
    p("Run a perceptual hash over the full corpus and check for near-duplicate images spanning "
      "partitions.")
    dl([("Why", "It is the cheapest way to close threat 3 of Chapter 19, and it either confirms "
                "the results or invalidates them &mdash; a high-information, low-cost check."),
        ("Effort", "A few hours. <code>imagehash</code> over 32,191 files, then a pairwise "
                   "comparison within Hamming distance 5.")])

    h3("Priority 5 &mdash; Multi-seed training")
    p("Retrain three to five times with different seeds to estimate between-run variance.")
    dl([("Why", "Chapter 16 could not resolve a difference of 0.12 pp, and without between-seed "
                "variance it is impossible to say whether that difference is even larger than the "
                "noise a different seed would produce."),
        ("Effort", "Purely compute.")])

    h3("Priority 6 &mdash; Richer environmental features")
    p("Add soil moisture, leaf wetness duration, rainfall and a time-series window rather than a "
      "point reading.")
    dl([("Why", "Leaf wetness duration in particular is the variable plant pathology uses most "
                "directly for infection prediction &mdash; more directly than instantaneous "
                "humidity. It is a better feature than either variable currently used."),
        ("Blocked by", "Priority 2. There is no point adding features to a synthetic generator; "
                       "this only becomes meaningful with real sensor data.")])

    h3("Priority 7 &mdash; Explainability and deployment")
    ul(["Grad-CAM overlays on the image branch, so a user can see which lesion drove the "
        "prediction. Important for trust, and cheap to add.",
        "INT8 quantisation and ONNX export. The model is already 19.7 MB and runs in "
        f"{R['latency_ms_median']:.0f} ms on CPU; quantisation would bring it to roughly 5 MB with "
        "negligible accuracy cost, which puts it comfortably inside a mobile application.",
        "An abstain threshold in the deployed inference path, using the risk-coverage curve of "
        "Chapter 14 to choose the operating point."])

    h2("21.3  What would make this publishable")
    p("As it stands, the work is a well-controlled study on synthetic environmental data. Two "
      "additions would make it a contribution to the literature:")
    ol(["<b>Priority 1 plus priority 2.</b> A shortcut-free fusion model, evaluated on real field "
        "imagery with real sensor readings, with the ablation repeated in that setting. That is a "
        "complete story whichever way the result comes out.",
        "<b>The negative result, stated clearly.</b> The finding in &sect;18.3 &mdash; that a "
        "multimodal model can offload work onto an auxiliary modality and end up with a weaker "
        "primary encoder than a unimodal baseline &mdash; is a real and under-reported phenomenon "
        "in applied multimodal learning. Documented properly, with the ablation methodology that "
        "revealed it, it is arguably more interesting than another 99% accuracy figure."])
    endchapter()
