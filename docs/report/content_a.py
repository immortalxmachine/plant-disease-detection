"""Front matter and Part I -- problem, biology, prior work, formal statement."""
from bookkit import *


def cover(R):
    acc = R["test_accuracy"] * 100
    emit(f"""
<section class="cover">
  <div class="cover-kicker">Minor Project &middot; Technical Report</div>
  <h1 class="cover-title">Multimodal Plant<br>Disease Detection</h1>
  <p class="cover-sub">Fusing leaf imagery with environmental context to resolve
  visual mimicry between taxonomically distinct plant pathogens.</p>
  <div class="cover-rule"></div>
  <div class="cover-by">by Adhithyaa Paramasivam</div>
  <div class="cover-meta">
    Domain &nbsp;&middot;&nbsp; Deep Learning &middot; Multimodal AI &middot; Computer Vision<br>
    Application &nbsp;&middot;&nbsp; Plant Pathology &middot; AI for Sustainable Agriculture
  </div>
  <div class="cover-foot">
    9 classes &nbsp;&middot;&nbsp; 32,191 leaf images &nbsp;&middot;&nbsp;
    EfficientNet-B0 + environmental MLP &nbsp;&middot;&nbsp; late fusion<br>
    Held-out test accuracy <b>{acc:.2f}%</b> &nbsp;&middot;&nbsp;
    macro F1 <b>{R['macro_f1']:.4f}</b> &nbsp;&middot;&nbsp;
    seed 42, fully reproducible<br>
    UN Sustainable Development Goal 2 &mdash; Zero Hunger
  </div>
</section>""")


def how_to_read():
    emit('<section class="fm"><h1>How to read this report</h1>')
    lead("This document is written to be studied, not skimmed. It is organised so that "
         "you can start at any chapter and still know why the work in front of you was done.")
    p("Three conventions run through every chapter and are worth learning before you start.")
    dl([
        ("Rationale boxes",
         "Every non-obvious decision in the project is followed by a green <b>Why it is done this "
         "way</b> box. These boxes are the argument of the report. If you read nothing else, read "
         "these: they are what turns a list of hyperparameters into a defensible method."),
        ("Reading-the-figure notes",
         "Each figure is followed by a short note explaining what to look at and what would have "
         "falsified the claim. A figure that could not have come out the other way is decoration, "
         "not evidence; the notes make the difference explicit."),
        ("Honest-limits boxes",
         "Red <b>Caution</b> boxes mark the places where the evidence is weaker than the headline "
         "number suggests. There are several. They are in the report on purpose, because the "
         "fastest way to lose a viva is to be told about a weakness you had not already named "
         "yourself."),
    ])
    emit('<h2>Suggested reading paths</h2>')
    dl([
        ("If you have one hour before a review",
         "Chapter 1 (the problem), the KPI panel at the start of Chapter 12, Chapter 15 "
         "(the ablation &mdash; this is the decisive experiment), Chapter 18 (what the results "
         "do and do not support), and Chapter 25 (the question bank)."),
        ("If you are preparing to defend the method",
         "Part III end to end, then Chapter 18 and Chapter 19 on threats to validity. Most "
         "examiner questions come from exactly those pages."),
        ("If you are re-running or extending the code",
         "Part VI. Chapter 22 walks every source file line group by line group; Chapter 23 is "
         "the reproduction recipe with expected runtimes."),
        ("If you are writing the paper",
         "Chapter 3 (related work and gap), Chapter 4 (formal problem statement), Part IV for "
         "the numbers, and Appendix A for the tables you will need to paste in."),
    ])
    emit('<h2>A note on the numbers in this report</h2>')
    p("Every quantitative claim in Parts IV and V was recomputed from the trained checkpoint at "
      "the time this document was generated, by running the saved model over the held-out test "
      "split and caching its outputs. None of the figures are copied from earlier drafts, slides "
      "or the project validation form. Where a recomputed number disagrees with a number that "
      "appears in an earlier project artefact, the disagreement is reported and explained rather "
      "than quietly resolved &mdash; see Chapter 20.")
    emit("</section>")


def at_a_glance(R, S):
    """A single dense page carrying every number a reader is likely to be asked for."""
    emit('<section class="fm"><h1>Results at a glance</h1>')
    lead("Every headline number in this report, on one page. Each row states which partition it "
         "was measured on, because that distinction is where most reporting errors in projects of "
         "this kind come from.")
    kpi([(f"{R['test_accuracy']*100:.2f}%", "Test accuracy",
          f"{R['n_test'] - R['n_errors']:,} of {R['n_test']:,} correct"),
         (f"{R['macro_f1']:.4f}", "Macro F1", "Unweighted, 9 classes"),
         (f"{R['n_errors']}", "Total errors", f"out of {R['n_test']:,} test images"),
         (f"{R['latency_ms_median']:.0f} ms", "Inference", "CPU, single image")])
    ref = R["ablation"].get("Full multimodal (image + true env)", R["test_accuracy"])
    clamp = R["ablation"].get("Env clamped to dataset mean")
    shuf = R["ablation"].get("Env shuffled across the test set")
    d = R["env_delta_per_class_pp"]
    table(["", "Quantity", "Value", "Measured on"],
          [["<b>Model</b>", "Test accuracy", f"{R['test_accuracy']*100:.2f}%", "Held-out test, read once"],
           ["", "Peak validation accuracy", f"{R['best_val_acc']*100:.2f}%",
            f"Validation, epoch {R['best_epoch']} of 30"],
           ["", "Macro F1 / weighted F1", f"{R['macro_f1']:.4f} / {R['weighted_f1']:.4f}", "Test"],
           ["", "Cohen's &kappa; / MCC", f"{R['cohen_kappa']:.4f} / {R['mcc']:.4f}", "Test"],
           ["", "Mean one-vs-rest AUC", f"{R['macro_auc']:.6f}", "Test"],
           ["", "Expected calibration error", f"{R['ece']:.4f}", "Test"],
           ["", "Top-2 / top-3 accuracy", f"{R['top2_accuracy']*100:.2f}% / {R['top3_accuracy']*100:.2f}%", "Test"],
           None,
           ["<b>Baseline</b>", "Image-only CNN, paired", f"{R['baseline_paired_acc']*100:.2f}%",
            "The identical test rows"],
           ["", "Difference (fusion &minus; baseline)",
            f"{(R['test_accuracy']-R['baseline_paired_acc'])*100:+.2f} pp", "Paired point estimate"],
           ["", "Bootstrap 95% CI on that difference",
            f"[{R['bootstrap_delta_ci_pp'][0]:+.2f}, {R['bootstrap_delta_ci_pp'][1]:+.2f}] pp",
            "10,000 resamples &mdash; <b>contains zero</b>"],
           ["", "McNemar exact p",
            f"{R['mcnemar']['p']:.3f} on {R['mcnemar']['n01']+R['mcnemar']['n10']} discordant pairs",
            "<b>Not significant</b>"],
           None,
           ["<b>Ablation</b>", "Full multimodal", f"{ref*100:.2f}%", "Test"],
           ["", "Environment clamped to dataset mean", f"{clamp*100:.2f}%",
            f"Test &mdash; <b>{(ref-clamp)*100:.2f} pp drop</b>"],
           ["", "Environment shuffled across the test set", f"{shuf*100:.2f}%",
            f"Test &mdash; <b>{(ref-shuf)*100:.2f} pp drop</b>"],
           ["", "Environment only, no image at all", f"{R['env_only_acc']*100:.2f}%",
            "Logistic regression on 2 scalars"],
           ["", "Recall gained from environment, potato late blight",
            f"{d['potato_late_blight']:+.2f} pp", "Test"],
           ["", "Recall gained from environment, tomato late blight",
            f"{d['tomato_late_blight']:+.2f} pp", "Test"],
           ["", "Recall gained, all three healthy classes",
            f"{d['potato_healthy']:+.2f} / {d['tomato_healthy']:+.2f} / {d['pepper_healthy']:+.2f} pp",
            "Test &mdash; as predicted in Chapter 6"],
           None,
           ["<b>Data</b>", "Corpus", "PlantifyDr, 9 classes, 32,191 images", "&mdash;"],
           ["", "Partition", "22,533 / 4,829 / 4,829", "Stratified 70/15/15, seed 42"],
           ["", "Class imbalance ratio", f"{S['imbalance_ratio']:.2f} : 1", "Largest / smallest class"],
           None,
           ["<b>Cost</b>", "Parameters", f"{R['params_total']:,}", "FP32"],
           ["", "Environmental branch share", f"{R['env_branch_param_share_pct']:.3f}%", "Of the total"],
           ["", "Checkpoint size", f"{R['model_file_mb']:.1f} MB", "FP32 on disk"],
           ["", "Median / p95 latency",
            f"{R['latency_ms_median']:.1f} / {R['latency_ms_p95']:.1f} ms", "CPU, batch size 1"]],
          caption="Every headline number in this report.",
          align=["left", "left", "right", "left"], small=True)
    result("The two numbers to hold on to: <b>the environmental branch is load-bearing</b> "
           f"(destroying it costs {(ref-clamp)*100:.1f} to {(ref-shuf)*100:.1f} percentage points, "
           f"concentrated entirely on the classes plant pathology predicts), and <b>the "
           f"end-to-end gain over an image-only baseline is not statistically resolvable</b> on a "
           f"corpus where that baseline already reaches {R['baseline_paired_acc']*100:.2f}%. "
           f"Chapter 18 explains why both are true at once, and why the second is a fact about the "
           f"corpus rather than about the architecture.")
    emit("</section>")


def abstract(R):
    emit('<section class="fm"><h1>Abstract</h1>')
    p("Global food security depends on the accurate and timely identification of plant disease. "
      "Tomato, potato and bell pepper &mdash; three of the most widely cultivated food crops on "
      "earth &mdash; lose a substantial share of annual yield to fungal, oomycete and bacterial "
      "pathogens, and conventional diagnosis remains slow, expensive and largely out of reach for "
      "smallholder farmers. Convolutional neural networks have been applied to this problem for "
      "close to a decade with headline accuracies above 99%, yet they share a structural blind "
      "spot: when two taxonomically distinct pathogens produce visually similar lesions, an "
      "image-only model has no information left with which to separate them.")
    p("This project addresses that blind spot by adding a second modality. A late-fusion "
      "architecture combines an EfficientNet-B0 image branch with a small multilayer perceptron "
      "that encodes two environmental scalars, ambient temperature and relative humidity. The "
      "environmental values are not measured in the field; they are synthesised per class from "
      "Gaussian distributions whose means and standard deviations are taken from peer-reviewed "
      "plant-pathology literature on the infection conditions of each pathogen. The two feature "
      "vectors are concatenated and passed to a shared classification head, trained end to end in "
      "two phases with a frozen-then-unfrozen backbone.")
    p(f"On a curated nine-class subset of the PlantifyDr corpus &mdash; 32,191 leaf images split "
      f"70/15/15 with stratification and a fixed seed &mdash; the fused model reaches "
      f"<b>{R['test_accuracy']*100:.2f}% accuracy</b> on the {R['n_test']:,}-image held-out test "
      f"set, with a macro F1 of <b>{R['macro_f1']:.4f}</b>, Cohen's kappa of "
      f"<b>{R['cohen_kappa']:.4f}</b> and a mean one-vs-rest AUC of <b>{R['macro_auc']:.4f}</b>. "
      f"An image-only EfficientNet-B0 baseline, re-scored on the identical test rows to permit a "
      f"paired comparison, reaches <b>{R.get('baseline_paired_acc', float('nan'))*100:.2f}%</b>.")
    p("The report treats the size and the source of that difference as the central question rather "
      "than the conclusion. Four ablations isolate the environmental branch: clamping the "
      "environmental input to the dataset mean, shuffling it across the test set, replacing it "
      "with a fixed neutral reading, and training an environment-only classifier with no image "
      "input at all. A paired McNemar test and a 10,000-sample bootstrap quantify whether the gain "
      "over the baseline is distinguishable from sampling noise. A per-image sweep over the entire "
      "temperature-humidity plane shows the decision surface the fused model actually implements.")
    p("The report also states plainly what this evidence cannot support. Because the environmental "
      "features are generated per class from non-overlapping distributions, a portion of the "
      "measured gain reflects the separability of the synthetic generator rather than a "
      "biological signal that would survive contact with field sensor data. Chapters 18 and 19 "
      "quantify that concern and set out the specific experiment that would settle it.")
    emit("</section>")


# ═════════════════════════════════════════════════════════════════════════════
def ch_introduction(R, S):
    chapter("The problem, and why it is worth solving",
            kicker="Chapter",
            blurb="Crop loss, the economics of diagnosis, and the specific failure mode of "
                  "image-only classifiers that this project sets out to repair.")

    h2("1.1  Food security is a diagnosis problem before it is a yield problem")
    p("A plant disease that is identified in the first days of an outbreak is usually manageable. "
      "The same disease identified two weeks later is often not. Early blight on tomato spreads "
      "from the lower canopy upward and can be arrested with a targeted fungicide programme if it "
      "is caught while lesions are confined to a few basal leaves. Late blight, caused by the "
      "oomycete <i>Phytophthora infestans</i>, can destroy an entire field inside a week under "
      "cool, saturated conditions. The difference between a manageable loss and a total loss is "
      "very often the number of days between the first lesion and the correct name being attached "
      "to it.")
    p("That naming step is the bottleneck. It requires either a trained plant pathologist, which "
      "most smallholder growers cannot access on the timescale that matters, or a laboratory "
      "assay, which is slower and more expensive still. The practical consequence is that a large "
      "fraction of the world's disease-driven crop loss is not caused by the absence of a "
      "treatment. It is caused by the absence of a timely diagnosis.")
    why("This framing determines the entire shape of the project. If the bottleneck were "
        "treatment, the right contribution would be agronomic. Because the bottleneck is "
        "<i>diagnosis under time pressure and without expert access</i>, the right contribution is "
        "a classifier that runs on a device a grower already owns, returns an answer in "
        "milliseconds, and &mdash; critically &mdash; is honest about its own uncertainty. That "
        "last requirement is why Chapter 14 spends an entire chapter on calibration rather than "
        "treating accuracy as the finish line.")

    h2("1.2  The three crops, and why these nine classes")
    p("The system covers tomato, potato and bell pepper. The choice is not arbitrary. These three "
      "are solanaceous crops &mdash; members of the nightshade family &mdash; which means they "
      "share a large part of their pathogen population. <i>Alternaria solani</i> causes early "
      "blight on both tomato and potato. <i>Phytophthora infestans</i> causes late blight on both. "
      "A grower rotating between these crops in the same soil faces the same organisms year after "
      "year.")
    p("Shared pathogens across different hosts is exactly the condition under which an image-only "
      "classifier is most likely to fail, and therefore exactly the condition under which a second "
      "modality has the most to offer. That is the reasoning behind the nine-class label set:")
    table(
        ["#", "Class label", "Host", "Causal agent", "Type"],
        [["1", "pepper_bacterial_spot", "Bell pepper", "<i>Xanthomonas campestris</i> pv. <i>vesicatoria</i>", "Bacterium"],
         ["2", "pepper_healthy", "Bell pepper", "&mdash;", "Negative class"],
         ["3", "potato_early_blight", "Potato", "<i>Alternaria solani</i>", "Fungus"],
         ["4", "potato_healthy", "Potato", "&mdash;", "Negative class"],
         ["5", "potato_late_blight", "Potato", "<i>Phytophthora infestans</i>", "Oomycete"],
         ["6", "tomato_early_blight", "Tomato", "<i>Alternaria solani</i>", "Fungus"],
         ["7", "tomato_healthy", "Tomato", "&mdash;", "Negative class"],
         ["8", "tomato_late_blight", "Tomato", "<i>Phytophthora infestans</i>", "Oomycete"],
         ["9", "tomato_leaf_mold", "Tomato", "<i>Passalora fulva</i> (syn. <i>Fulvia fulva</i>)", "Fungus"]],
        caption="The nine-class label set. Note that classes 3 and 6 share a pathogen, as do "
                "classes 5 and 8. Those two pairs are the hard cases the architecture is built for.",
        align=["right", "left", "left", "left", "left"])
    note("The label set deliberately includes a healthy class for each host rather than one "
         "generic <i>healthy</i> class. Merging them would have been easier and would have raised "
         "the headline accuracy, because a nine-way problem with three near-identical classes is "
         "harder than a seven-way problem. Keeping them separate preserves a genuinely useful "
         "capability &mdash; the system identifies the crop as well as its condition &mdash; and "
         "it gives the evaluation three classes that the environmental branch provably cannot "
         "help with, which turns out to be an unusually clean internal control. Chapter 15 uses "
         "them exactly that way.")

    h2("1.3  The failure mode this project targets")
    p("Convolutional networks trained on public leaf-disease corpora &mdash; including PlantifyDr, "
      "the corpus used here &mdash; routinely report accuracies above 99%. Taken at face value, "
      "that would suggest the problem is solved and there is nothing left to contribute. It is not "
      "solved, for a reason that the aggregate number conceals.")
    p("Consider potato late blight and tomato late blight. They are caused by the same organism. "
      "The lesion it produces is a water-soaked, irregular, grey-green to brown necrotic patch, "
      "frequently with a pale chlorotic halo and, in humid conditions, a white sporulating margin "
      "on the underside of the leaf. That description is accurate for both hosts, because the "
      "lesion is a property of the pathogen's mode of attack rather than of the host leaf. Two "
      "images, one from each host, can be visually near-identical.")
    p("An image-only classifier presented with such a pair has no remaining evidence. It can lean "
      "on secondary cues &mdash; leaf shape, venation pattern, margin serration &mdash; but those "
      "cues are weak, are frequently occluded by the lesion itself, and are exactly the cues that "
      "aggressive data augmentation is designed to make the model ignore. The model is being asked "
      "to answer a question that the input does not contain the answer to.")
    result("The contribution of this project is to change the input rather than the model. "
           "<i>P. infestans</i> requires cool, saturated air &mdash; roughly 10&ndash;21&nbsp;&deg;C "
           "with relative humidity above 90%. <i>A. solani</i> requires warm conditions, around "
           "28&ndash;30&nbsp;&deg;C. Two lesions that are visually identical are therefore produced "
           "under climatic conditions that are not. If the classifier is given the temperature and "
           "humidity alongside the pixels, the ambiguity is no longer irreducible.")

    h2("1.4  Objectives")
    p("The project set five objectives at the outset. They are restated here because Part IV is "
      "structured to report against each one in turn, and Chapter 18 audits which were met.")
    ol(["Curate a nine-class subset of the PlantifyDr corpus spanning tomato, potato and bell "
        "pepper, with a reproducible stratified train/validation/test partition.",
        "Build an image-only EfficientNet-B0 baseline as a strict reference point, trained under "
        "the same seed, split and augmentation policy so that the later comparison is controlled.",
        "Design and implement a multimodal late-fusion model integrating leaf imagery with "
        "environmental metadata.",
        "Exceed 99% validation accuracy and a macro F1 of 0.99, and outperform the image-only "
        "baseline specifically on the visually mimetic disease pairs.",
        "Contribute to UN Sustainable Development Goal 2 (Zero Hunger) by demonstrating a "
        "diagnosis path that is accessible without laboratory infrastructure."])

    h2("1.5  Contributions of this report")
    p("Beyond the system itself, this document makes four contributions that the source code alone "
      "does not.")
    ul(["A quantitative characterisation of the environmental feature space, including a pairwise "
        "Bhattacharyya separability analysis that establishes an upper bound on what the "
        "environmental branch can contribute before any model is trained (Chapter 6).",
        "A four-way ablation of the environmental branch, run by re-executing the fusion head "
        "under counterfactual environmental inputs while holding the image features fixed &mdash; "
        "which isolates the branch's contribution without retraining anything (Chapter 15).",
        "A paired statistical comparison against the image-only baseline, made possible by "
        "re-scoring the baseline checkpoint on the multimodal model's exact test rows rather than "
        "comparing two independently-drawn test samples (Chapter 16).",
        "An explicit account of the ways in which the headline result overstates what has been "
        "demonstrated, together with the specific experiment that would resolve each one "
        "(Chapters 18 and 19)."])
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_biology():
    chapter("The pathology behind the labels",
            kicker="Chapter",
            blurb="What each of the six disease classes actually is, how it presents on the leaf, "
                  "and the climatic envelope under which it establishes. This chapter is the "
                  "source of every number in the environmental generator.")

    lead("A classifier's label set is a biological claim. This chapter states the claim for each "
         "class in enough detail that the environmental parameters used later can be checked "
         "against the literature rather than accepted on trust.")

    h2("2.1  Early blight &mdash; <i>Alternaria solani</i>")
    p("Early blight is a necrotrophic fungal disease affecting both tomato and potato. It "
      "overwinters in infected debris and soil, and infection begins on the oldest, lowest leaves "
      "where humidity is highest and leaf senescence has begun.")
    dl([("Presentation",
         "Small dark brown to black lesions, typically 3&ndash;12&nbsp;mm, which expand into the "
         "characteristic concentric-ring or <i>target-spot</i> pattern. A chlorotic yellow halo "
         "usually surrounds each lesion. Severely affected leaves yellow completely and abscise, "
         "progressively defoliating the plant from the bottom up."),
        ("Climatic requirement",
         "Warm conditions. Maximum spore germination occurs at approximately 30&nbsp;&deg;C, and "
         "conidial germination requires relative humidity at or above 90%, or the presence of free "
         "leaf-surface moisture. The documented optimum is 28&ndash;30&nbsp;&deg;C."),
        ("Why it matters here",
         "Early blight on tomato and early blight on potato are the same organism on two hosts. "
         "They therefore occupy nearly the same environmental envelope, which means the "
         "environmental branch <i>cannot</i> separate them. This is a genuine limitation and it is "
         "visible in the results: see the separability matrix in Chapter 6 and the per-class "
         "ablation in Chapter 15."),
        ("Primary source",
         "Attri, K. et al. (2024), <i>Influence of Temperature and Relative Humidity on Spore "
         "Germination and Early Blight Disease Development of Tomato Caused by Alternaria "
         "solani</i>, International Journal of Economic Plants 11(3), 290&ndash;295.")])

    h2("2.2  Late blight &mdash; <i>Phytophthora infestans</i>")
    p("Late blight is not a fungus. <i>Phytophthora infestans</i> is an oomycete, a member of the "
      "Stramenopiles, more closely related to brown algae than to true fungi. The distinction is "
      "practically important because it determines which chemistries are effective &mdash; most "
      "conventional fungicides target biochemical pathways that oomycetes do not possess.")
    p("This is the pathogen responsible for the Irish potato famine of the 1840s, and it remains "
      "the single most destructive disease of potato worldwide. Under favourable conditions it can "
      "move through a field in under a week.")
    dl([("Presentation",
         "Irregular, water-soaked, grey-green lesions that darken to brown or near-black. Lesions "
         "are not confined by leaf veins and frequently begin at leaf tips and margins. Under high "
         "humidity a white downy sporulating growth appears on the underside of the lesion margin "
         "&mdash; this is the diagnostic sign, and it is the feature most often absent from a "
         "photograph taken from above."),
        ("Climatic requirement",
         "Cool and saturated. Infection is favoured at mean temperatures of roughly "
         "10&ndash;21&nbsp;&deg;C with relative humidity above 90%; a documented correlation of "
         "r&nbsp;=&nbsp;0.703 exists between relative humidity and disease severity. Sporangia "
         "require free water or near-saturated air to germinate."),
        ("Why it matters here",
         "This is the central case for the whole project. Potato late blight and tomato late "
         "blight are visually the hardest pair in the label set, and their environmental "
         "envelopes are the ones the generator places furthest apart within the cool-wet region "
         "(potato at approximately 15&nbsp;&deg;C, tomato at approximately 18&nbsp;&deg;C). "
         "If the environmental branch works anywhere, it must work here."),
        ("Primary source",
         "Singh, R. et al. (2025), <i>Impact of late blight (Phytophthora infestans) on tomato "
         "yield and its environmental correlation</i>, Indian Phytopathology 78, 365&ndash;371. "
         "Corroborated by UC IPM guidelines and University of Wisconsin Extension material.")])

    h2("2.3  Tomato leaf mold &mdash; <i>Passalora fulva</i>")
    p("Leaf mold is primarily a greenhouse and high-tunnel disease. It is uncommon in open field "
      "production precisely because it requires sustained high humidity that outdoor air movement "
      "usually prevents.")
    dl([("Presentation",
         "Diffuse pale-green to yellow blotches on the upper leaf surface with indistinct margins. "
         "The diagnostic feature is on the <i>underside</i>: an olive-green to greyish-brown "
         "velvety mould layer directly beneath each upper-surface blotch. Lesions coalesce, leaves "
         "curl, wither and drop."),
        ("Climatic requirement",
         "Mild and persistently humid. Epidemics develop at 22&ndash;24&nbsp;&deg;C with relative "
         "humidity above 85%; the Pacific Northwest handbooks give a wider window of "
         "18&ndash;27&nbsp;&deg;C at 90&ndash;100% RH."),
        ("Why it matters here",
         "Leaf mold occupies a distinct middle band of the environmental plane &mdash; warmer than "
         "late blight, cooler than early blight, wetter than any healthy class. It is the "
         "class whose environmental envelope is most cleanly separated from all others, and it "
         "achieves correspondingly strong per-class metrics."),
        ("Primary source",
         "AHDB Horticulture Best Practice Guide, <i>Tomato Leaf Mould</i>; Pacific Northwest Pest "
         "Management Handbooks, Oregon State University.")])

    h2("2.4  Bacterial spot &mdash; <i>Xanthomonas campestris</i> pv. <i>vesicatoria</i>")
    p("The only bacterial disease in the label set. It is seed-borne and splash-dispersed, which "
      "makes it explosive after overhead irrigation or heavy rain and effectively untreatable once "
      "established &mdash; management is preventive and sanitary rather than curative.")
    dl([("Presentation",
         "Small, water-soaked circular spots that become necrotic and angular, often with a "
         "distinct yellow halo. Lesion centres frequently dry, crack and fall out, producing a "
         "shot-hole appearance. On fruit the lesions are raised and scabby."),
        ("Climatic requirement",
         "Warm and humid. Active growth spans 18&ndash;34&nbsp;&deg;C with an optimum of "
         "26&ndash;30&nbsp;&deg;C, in combination with high relative humidity or leaf wetness."),
        ("Why it matters here",
         "Its envelope overlaps substantially with early blight, being warm and humid. The "
         "separation between the two therefore has to come from the image branch: bacterial "
         "angular shot-hole lesions look nothing like the concentric target-spot of "
         "<i>A. solani</i>. This is the complementary case to late blight &mdash; visually easy, "
         "environmentally ambiguous &mdash; and the two cases together are what makes fusion "
         "worthwhile rather than either modality alone."),
        ("Primary source",
         "Kim, H. J. et al. (2014), <i>Development of a Model to Predict the Primary Infection "
         "Date of Bacterial Spot on Hot Pepper</i>, PLOS ONE (PMC4174847); Bhatt, N. et al. "
         "(2007), Journal of Bacteriology (PMC1951904).")])

    h2("2.5  The healthy classes")
    p("Three classes &mdash; healthy tomato, healthy potato, healthy bell pepper &mdash; carry no "
      "pathogen and therefore have no pathogen-derived climatic envelope. The generator assigns "
      "them moderate conditions deliberately placed outside every documented disease optimum: "
      "around 22&ndash;24&nbsp;&deg;C at approximately 55% relative humidity, with a wider standard "
      "deviation than any disease class.")
    caution("The three healthy classes are given <i>nearly identical</i> environmental parameters. "
            "This is honest &mdash; there is no biological reason a healthy pepper should sit at a "
            "different temperature from a healthy tomato &mdash; but it has a direct consequence "
            "for the results. The environmental branch cannot distinguish the three healthy "
            "classes from one another at all, and any separation between them is entirely the work "
            "of the image branch. Chapter 15 uses this as a built-in control: if the ablation "
            "showed the environmental input improving healthy-class recall, something would be "
            "wrong with the experiment.")

    h2("2.6  Why getting the label right has a cost attached")
    p("A classification error is not an abstract loss of accuracy. Each of these six diseases is "
      "managed differently, and several of the management strategies are actively wrong for the "
      "others. This table is the reason the confusion matrix in Chapter 13 is worth reading pair "
      "by pair rather than as a single number.")
    table(["Disease", "Primary management", "Cost of confusing it with the wrong class"],
          [["Early blight (<i>A. solani</i>)",
            "Protectant and systemic fungicides on a preventive schedule; crop rotation; removal "
            "of lower infected foliage; resistant cultivars.",
            "Mistaken for late blight: an unnecessarily aggressive and expensive oomycete "
            "programme. Mistaken for a healthy leaf: progressive defoliation from the bottom up."],
           ["Late blight (<i>P. infestans</i>)",
            "Oomycete-specific chemistry (phenylamides, cyanoacetamide-oximes, mandipropamid); "
            "destruction of cull piles and volunteers; immediate action.",
            "<b>The most expensive error in the label set.</b> Mistaken for early blight, the "
            "grower applies a conventional fungicide that <i>does not work on oomycetes</i>, loses "
            "several days, and can lose the field."],
           ["Leaf mold (<i>P. fulva</i>)",
            "Humidity management first &mdash; ventilation, spacing, avoiding overhead irrigation; "
            "fungicide secondary; resistant cultivars.",
            "Mistaken for a foliar blight: the grower reaches for chemistry when the actual fix is "
            "environmental. Treatment fails while the underlying humidity problem persists."],
           ["Bacterial spot (<i>Xanthomonas</i>)",
            "Certified seed, copper-based bactericides preventively, strict sanitation, avoiding "
            "work in wet foliage. Effectively incurable once established.",
            "Mistaken for a fungal disease: fungicides are applied to a bacterium and have no "
            "effect. The window in which sanitation could have contained it closes."],
           ["Healthy",
            "No intervention.",
            "A healthy leaf called diseased costs an unnecessary spray, money, and avoidable "
            "chemical load. A diseased leaf called healthy costs the entire early-intervention "
            "window &mdash; the failure mode this project exists to reduce."]],
          caption="Management strategy per class and the operational cost of getting it wrong.",
          align=["left", "left", "left"], small=True)
    result("Note the asymmetry. The costliest single confusion is late blight misread as early "
           "blight, because the two require chemically unrelated treatments and late blight moves "
           "fastest. That is also, biologically, one of the easier pairs to separate on "
           "environment &mdash; cool and saturated against hot and humid &mdash; which is the "
           "clearest argument for the architecture in this report.")

    h2("2.7  Summary of the climatic envelopes")
    table(
        ["Class", "Temp mean (&deg;C)", "Temp &sigma;", "RH mean (%)", "RH &sigma;", "Regime"],
        [["Potato late blight", "15.0", "2.5", "90.0", "5.0", "Cold, saturated"],
         ["Tomato late blight", "18.0", "2.0", "95.0", "3.0", "Cool, saturated"],
         ["Potato healthy", "22.0", "3.0", "55.0", "10.0", "Moderate, dry"],
         ["Tomato leaf mold", "23.0", "1.5", "92.0", "4.0", "Mild, very humid"],
         ["Tomato healthy", "24.0", "3.0", "55.0", "10.0", "Moderate, dry"],
         ["Pepper healthy", "24.0", "3.0", "55.0", "10.0", "Moderate, dry"],
         ["Pepper bacterial spot", "27.0", "1.5", "82.0", "6.0", "Warm, humid"],
         ["Tomato early blight", "29.0", "1.5", "90.0", "5.0", "Hot, humid"],
         ["Potato early blight", "29.0", "2.0", "85.0", "6.0", "Hot, humid"]],
        caption="Class-conditional environmental parameters, ordered by temperature. Each row is "
                "the (mean, &sigma;) pair passed to <code>np.random.normal</code> in "
                "<code>dataset_generator.py</code>. The regime column is the qualitative reading.",
        note_text="Standard deviations follow the convention &sigma; = range&nbsp;width&nbsp;/&nbsp;4, "
                  "so that roughly 95% of generated samples land inside the biologically documented "
                  "range for that pathogen.")
    p("Reading the table top to bottom traces a temperature gradient from the late blights through "
      "the healthy classes and leaf mold to the early blights and bacterial spot. That gradient is "
      "the entire information content available to the environmental branch. Chapter 6 measures "
      "exactly how much class information it carries.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_related_work():
    chapter("Related work and the research gap",
            kicker="Chapter",
            blurb="Where automated plant-disease classification currently stands, what the "
                  "published multimodal attempts do, and the specific opening this project "
                  "occupies.")

    h2("3.1  Three generations of approach")
    h3("Generation 1 &mdash; hand-engineered features")
    p("Work before roughly 2015 extracted colour histograms, texture descriptors such as GLCM and "
      "LBP, and shape moments from segmented lesion regions, then classified with an SVM or a "
      "random forest. These systems were interpretable and cheap, and they generalised poorly: "
      "performance collapsed when lighting, camera or cultivar changed, because the features were "
      "specified by a human who could not anticipate every nuisance factor.")
    h3("Generation 2 &mdash; convolutional networks and transfer learning")
    p("From 2016 onward, the release of large public leaf-image corpora changed the field. "
      "Fine-tuned AlexNet, VGG, ResNet, Inception and later EfficientNet variants reported "
      "98&ndash;99.7% accuracy across several dozen classes, and this is where the majority of "
      "published work still sits. The recurring criticism is that these corpora consist "
      "overwhelmingly of single detached leaves photographed against uniform laboratory "
      "backgrounds, so a model can achieve very high accuracy by learning cues that do not exist "
      "in a field photograph. That criticism applies to the corpus used in this project too, and "
      "&sect;5.7 and Chapter 19 treat it as a first-class limitation rather than a footnote.")
    h3("Generation 3 &mdash; multimodal and context-aware systems")
    p("Recent work has begun to add information beyond the pixel array: attention-based fusion of "
      "multiple image modalities (XMACNet), integration of vision models with language models for "
      "diagnostic reasoning (Lee et al., 2025), and fusion of image data with sensor or "
      "spectral streams (Hou et al., 2024). This project belongs to the third generation, and "
      "specifically to the sensor-fusion branch of it.")

    h2("3.2  The five works from which the gap was identified")
    table(
        ["#", "Reference", "Venue / year", "IF", "What it establishes"],
        [["1", "M. Mohiuddin et al., <i>Multimodal Plant Disease Detection</i>",
          "ResearchGate preprint, 2025", "&mdash;",
          "Demonstrates that multimodal fusion is being actively explored for this task, but "
          "without a controlled ablation isolating the non-image modality."],
         ["2", "XMACNet, <i>Attention-Based Multimodal CNN Fusion for Plant Pathology</i>",
          "arXiv:2603.06750, 2026", "&mdash;",
          "Shows attention-based fusion outperforming naive concatenation &mdash; the main "
          "architectural avenue this project leaves unexplored, and the first item in future work."],
         ["3", "R. Lee et al., <i>Multimodal CNN and LLM Integration for Visual Plant Disease "
          "Reasoning</i>", "arXiv:2504.20419, 2025", "&mdash;",
          "Adds a reasoning layer over visual features; establishes that context improves "
          "diagnosis, though the context is linguistic rather than physical."],
         ["4", "L. Hou et al., <i>Multimodal Data Fusion for Plant Disease Diagnosis</i>",
          "Plants (MDPI) 13, 2024", "4.0",
          "The closest prior work: fuses imagery with auxiliary data streams. Confirms the "
          "direction is sound and peer-reviewed."],
         ["5", "M. S. Krishna et al., <i>PlantifyDr: A Multi-Dataset Approach to Plant Disease "
          "Detection</i>", "Preprints.org, 2024", "&mdash;",
          "The source of the image corpus used here, and the reference for its curation."]],
        caption="The five works from which the research gap was identified, in IEEE-style "
                "reference form.",
        align=["right", "left", "left", "right", "left"], small=True)

    h2("3.3  The gap, stated in three parts")
    ol(["<b>Image-only models confuse taxonomically distinct pathogens with similar lesion "
        "morphology.</b> The <i>P. infestans</i> potato/tomato pair is the canonical case. "
        "Published accuracy figures are aggregate and therefore conceal per-pair failure "
        "concentration; very few papers publish the full confusion matrix that would reveal it.",
        "<b>Existing systems neglect environmental context.</b> Pathogen incidence is governed by "
        "temperature and humidity to a degree that plant pathology has quantified for decades, yet "
        "that knowledge is almost never given to the classifier. The information exists; it is "
        "simply not connected to the model.",
        "<b>Reproducibility is weak.</b> Fixed seeds, published splits, released checkpoints and "
        "controlled ablations are the exception rather than the rule, which makes reported "
        "improvements difficult to attribute to the mechanism their authors claim."])

    h2("3.4  How this project addresses each")
    dl([("Against gap 1",
         "A second modality is added whose discriminative axis is orthogonal to the visual one. "
         "The complete confusion matrix and a full enumeration of every error pair are published "
         "in Chapter 13 rather than summarised."),
        ("Against gap 2",
         "Environmental context is synthesised from peer-reviewed literature rather than requiring "
         "an IoT deployment. This makes the approach testable today, at the cost of a validity "
         "concern that Chapter 18 addresses head-on rather than eliding."),
        ("Against gap 3",
         "Seed 42 throughout, a stratified split saved to disk and shipped with the report, a "
         "released checkpoint, a baseline re-scored on the identical test rows for a genuinely "
         "paired comparison, and four ablations that isolate the contribution of the new "
         "component.")])

    caution("It is worth being precise about the novelty claim. Late fusion of a CNN with an "
            "auxiliary MLP is a standard architecture and this project does not claim to have "
            "invented it. What is claimed is the <i>combination</i>: this specific fusion applied "
            "to solanaceous disease mimicry, with the auxiliary modality parameterised directly "
            "from plant-pathology literature, and validated by an ablation protocol strict enough "
            "to attribute the difference to that modality. Overstating architectural novelty is "
            "the most common way a project of this kind loses credibility in review.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_problem_statement():
    chapter("Formal problem statement",
            kicker="Chapter",
            blurb="The task written down precisely, so that every later claim has something "
                  "unambiguous to be a claim about.")

    h2("4.1  The task")
    p("Let <i>X</i><sub>img</sub> denote the space of RGB leaf photographs and "
      "<i>X</i><sub>env</sub> = &#8477;<sup>2</sup> the space of environmental readings "
      "(temperature in degrees Celsius, relative humidity in percent). Let "
      "<i>Y</i> = {1, &hellip;, 9} be the label set of Table 1.1.")
    p("We seek a function")
    code("f : X_img  x  X_env  ->  Delta^8\n"
         "f(x, e) = softmax( g( phi(x) , psi(e) ) )", lang="text",
         caption="The model, as a composition")
    p("where &phi; : <i>X</i><sub>img</sub> &rarr; &#8477;<sup>512</sup> is the image encoder, "
      "&psi; : <i>X</i><sub>env</sub> &rarr; &#8477;<sup>32</sup> is the environmental encoder, "
      "<i>g</i> : &#8477;<sup>544</sup> &rarr; &#8477;<sup>9</sup> is the fusion classifier, and "
      "&Delta;<sup>8</sup> is the 8-simplex of probability distributions over nine classes. The "
      "argument of <i>g</i> is the concatenation [&phi;(<i>x</i>) ; &psi;(<i>e</i>)].")

    h2("4.2  The objective")
    p("Training minimises the class-weighted, label-smoothed cross-entropy over the training "
      "partition:")
    code("L  =  - sum_c  w_c  *  y~_c  *  log f_c(x, e)\n\n"
         "where   y~_c  =  (1 - eps) * y_c  +  eps / C          (label smoothing, eps = 0.1)\n"
         "        w_c   =  C * (1/n_c) / sum_k (1/n_k)          (inverse-frequency class weights)\n"
         "        C     =  9,   n_c = number of training images of class c",
         lang="text", caption="Training objective")

    h2("4.3  What is being claimed, and what would falsify it")
    p("Stating the hypothesis in falsifiable form is what allows Part IV to be evidence rather "
      "than description.")
    table(
        ["", "Claim", "What would falsify it"],
        [["H1", "The fused model classifies the nine classes with accuracy above 99% on a held-out "
                "stratified test split.",
          "Test accuracy at or below 99%, or a per-class F1 below 0.98 for any class."],
         ["H2", "The environmental branch contributes to that accuracy; performance degrades when "
                "the environmental signal is destroyed.",
          "Accuracy unchanged, within bootstrap error, when the environmental input is clamped to "
          "the dataset mean or shuffled across the test set."],
         ["H3", "The contribution is concentrated in the visually mimetic pairs, and is absent for "
                "the three healthy classes whose envelopes coincide.",
          "A uniform contribution across all classes, or a contribution concentrated in the "
          "healthy classes &mdash; either would indicate the branch is exploiting an artefact "
          "rather than the intended biological signal."],
         ["H4", "The improvement over an image-only baseline exceeds what sampling variation on a "
                "test set of this size can produce.",
          "A bootstrap 95% confidence interval on the accuracy difference that contains zero, or a "
          "non-significant McNemar test on the discordant pairs."]],
        caption="The four hypotheses under test, with their falsification conditions.",
        align=["left", "left", "left"])
    note("Chapter 18 returns to this table and records the verdict on each hypothesis against the "
         "measured evidence, including the one that does not come out as the project's original "
         "framing predicted.")

    h2("4.4  Evaluation protocol")
    dl([("Partition",
         "Stratified 70 / 15 / 15 over the full 32,191-image corpus, seed 42. Stratification is "
         "applied on <code>label_idx</code>, so the class proportions of the corpus are preserved "
         "in all three partitions."),
        ("Model selection",
         "The checkpoint with the highest validation accuracy is retained. The test partition is "
         "read exactly once, after selection is complete."),
        ("Primary metrics",
         "Accuracy, macro-averaged F1, per-class precision/recall/F1, Cohen's &kappa;, Matthews "
         "correlation coefficient, one-vs-rest AUC and average precision, expected calibration "
         "error."),
        ("Comparison protocol",
         "The image-only baseline checkpoint is re-scored on the identical test rows, giving a "
         "paired sample. Significance is assessed with McNemar's test on discordant pairs and a "
         "10,000-resample bootstrap confidence interval on the accuracy difference.")])
    caution("Because validation and test are both 15% of the corpus, both partitions contain 4,829 "
            "images. They are disjoint. The validation partition drove checkpoint selection and "
            "was therefore seen 30 times during training; the test partition was held out entirely "
            "and read once. Wherever this report quotes 99.65% it is referring to the validation "
            "figure used for selection, and wherever it quotes the test figure it says so "
            "explicitly. Conflating the two is the most common reporting error in student projects "
            "of this type.")
    endchapter()
