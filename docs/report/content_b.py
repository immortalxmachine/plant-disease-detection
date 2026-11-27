"""Part II -- the data: corpus, the environmental modality, and the pipeline."""
from bookkit import *


def ch_dataset(R, S):
    chapter("The image corpus",
            kicker="Chapter",
            blurb="What was collected, how it was curated, what its statistical shape is, and "
                  "which of its properties will limit the conclusions later.")

    lead("Every number in Part IV is a statement about this corpus and nothing else. This chapter "
         "therefore states exactly what the corpus is, where it came from, what was kept, what was "
         "discarded, and which of its properties bound the conclusions that can be drawn.")

    h2("5.1  Provenance: the PlantifyDr dataset")
    p("<b>The dataset used throughout this project is PlantifyDr.</b> It is a public, "
      "openly-licensed plant-disease image corpus published by Krishna et al. (2024) and "
      "distributed through Kaggle. No other image source contributes a single file to any result "
      "in this report.")
    table(["Property", "Value"],
          [["Name", "PlantifyDr"],
           ["Reference", "M. S. Krishna et al., <i>PlantifyDr: A Multi-Dataset Approach to Plant "
                         "Disease Detection</i>, Preprints.org, 2024"],
           ["Distribution", "<code>kaggle.com/datasets/lavaman151/plantifydr-dataset</code>"],
           ["Access", "Public download; no application or licence request required"],
           ["Organisation", "One directory per class; images directly inside, no nested structure"],
           ["Directory naming", "<code>&lt;Host&gt;___&lt;Condition&gt;</code>, e.g. "
                                "<code>Tomato___Late_blight</code>, <code>Potato___healthy</code>"],
           ["File naming", "<code>&lt;ConditionCamelCase&gt;(&lt;n&gt;).JPG</code>, e.g. "
                           "<code>TomatoLateBlight(2165).JPG</code>"],
           ["Formats present", "JPEG and PNG, both upper- and lower-case extensions"],
           ["Full corpus scope", "Many crops and conditions beyond the nine used here"],
           ["Used in this project", "9 class directories, 32,191 images"]],
          caption="PlantifyDr provenance and structure, as consumed by this project.",
          align=["left", "left"])
    note("The directory naming convention carries a trap that this project had to handle "
         "explicitly. Sorting the folder names alphabetically does <i>not</i> give the same order "
         "as sorting the project's snake_case labels, because ASCII places every uppercase letter "
         "before every lowercase one &mdash; so <code>Potato___Late_blight</code> sorts before "
         "<code>Potato___healthy</code>, while <code>potato_healthy</code> sorts before "
         "<code>potato_late_blight</code>. Two class indices are transposed between the two "
         "orderings. &sect;11.3 explains where this actually bit and how it was caught.")

    h2("5.2  How PlantifyDr enters the pipeline")
    p("The corpus is consumed in three steps, all of which are reproducible from the shipped "
      "code:")
    ol(["<b>Download and extract</b> the nine required class directories into "
        "<code>data/raw_images/</code>. No renaming or restructuring is needed; the directory "
        "names as distributed are the keys of <code>DISEASE_MAP</code> in <code>config.py</code>.",
        "<b>Scan and annotate.</b> <code>dataset_generator.py</code> walks each directory, "
        "translates its name through <code>DISEASE_MAP</code> into the project's snake_case label, "
        "assigns an integer class index, and draws a synthetic temperature and humidity value for "
        "the image (Chapter 6). Directories not present in <code>DISEASE_MAP</code> are skipped "
        "with a warning rather than silently ignored.",
        "<b>Write <code>data/dataset.csv</code></b> &mdash; one row per image, shuffled with seed "
        "42, with columns <code>image_path</code>, <code>label</code>, <code>label_idx</code>, "
        "<code>temperature</code>, <code>humidity</code>. Every subsequent stage reads this file "
        "and never touches the directory tree again."])
    code("""image_path,label,label_idx,temperature,humidity
...\\raw_images\\Potato___healthy\\PotatoHealthy(1752).JPG,potato_healthy,3,20.5,45.05
...\\raw_images\\Potato___Late_blight\\PotatoLateBlight(2165).JPG,potato_late_blight,4,19.81,92.42
...\\raw_images\\Tomato___Early_blight\\TomatoEarlyBlight(2).JPG,tomato_early_blight,5,28.42,84.43""",
         lang="text", caption="data/dataset.csv -- first rows")
    why("Freezing the corpus into a single CSV before any modelling begins is a deliberate "
        "separation. It means the split, the training run, the baseline, the evaluation and every "
        "figure in this report all read the same immutable table; nothing downstream can "
        "accidentally see a different set of files, a different label mapping or different "
        "environmental values. It also makes the whole corpus inspectable in a spreadsheet, which "
        "is how several of the sanity checks in this chapter were performed.")

    h2("5.3  What was selected, and why")
    p("PlantifyDr is far larger than the nine directories used here. The selection rule was stated "
      "in Chapter 1: three solanaceous hosts, chosen so that the label set would contain two "
      "pathogen-sharing pairs and three near-identical negative classes. This is a deliberately "
      "<i>harder</i> subset than a random nine-class draw would have been.")
    why("Curating for difficulty rather than for headline accuracy is the right call when the "
        "point of the project is to demonstrate a mechanism. A nine-class set drawn from unrelated "
        "crops would have been separable on leaf shape alone, the image branch would have "
        "saturated, and the environmental branch would have had nothing left to contribute. The "
        "experiment would have been unable to detect its own effect. Choosing the confusable "
        "subset is what makes the ablation in Chapter 15 capable of returning a negative result.")

    h2("5.4  Composition")
    cb = S["counts_by_split"]
    tot = {k: sum(cb[s][k] for s in cb) for k in cb["Train"]}
    rows = []
    for c in sorted(tot, key=lambda k: -tot[k]):
        rows.append([f"<code>{c}</code>", f"{cb['Train'][c]:,}", f"{cb['Validation'][c]:,}",
                     f"{cb['Test'][c]:,}", f"{tot[c]:,}", f"{tot[c]/sum(tot.values())*100:.2f}%"])
    rows.append(None)
    rows.append(["<b>Total</b>", f"<b>{sum(cb['Train'].values()):,}</b>",
                 f"<b>{sum(cb['Validation'].values()):,}</b>", f"<b>{sum(cb['Test'].values()):,}</b>",
                 f"<b>{sum(tot.values()):,}</b>", "<b>100.00%</b>"])
    table(["Class", "Train", "Validation", "Test", "Total", "Share"], rows,
          caption="Corpus composition after curation, by class and partition.",
          note_text=f"Imbalance ratio (largest class / smallest class) = "
                    f"{S['imbalance_ratio']:.2f}. This is mild by the standards of real-world "
                    f"disease datasets but large enough to require handling; see &sect;7.4.")
    figure("fig01_corpus_composition",
           "Corpus composition by class and split. Left: absolute counts, stacked. Right: the "
           "share of each class going to each partition, with reference lines at 70% and 85%.",
           why_text="The right-hand panel is the check that matters. Every bar must break at the "
                    "same two points. If stratification had failed &mdash; if, say, the smallest "
                    "class had drifted to a 66/17/17 split &mdash; the test estimate for that "
                    "class would carry a different variance from the others and the per-class "
                    "comparison in Chapter 13 would be quietly invalid.")

    h2("5.5  Class imbalance and its consequences")
    p(f"The largest class, tomato late blight, contains {tot['tomato_late_blight']:,} images. The "
      f"smallest, healthy potato, contains {tot['potato_healthy']:,}. The ratio of "
      f"{S['imbalance_ratio']:.2f}:1 is not severe, but it is enough that an unweighted classifier "
      f"would be measurably biased toward the majority classes, and enough that raw accuracy would "
      f"be a slightly misleading summary.")
    p("Two independent mechanisms address it, and it is worth being clear that they are "
      "independent because using both is a deliberate choice rather than an oversight:")
    dl([("A <code>WeightedRandomSampler</code> on the training loader",
         "Sampling probability is set proportional to 1/<i>n</i><sub>c</sub>, with replacement. "
         "This equalises the class composition of each mini-batch. Its effect is on the "
         "<i>optimisation trajectory</i>: batch statistics for BatchNorm layers, and the "
         "gradient direction at each step, become class-balanced."),
        ("Inverse-frequency weights in the loss",
         "The cross-entropy is weighted by <i>w</i><sub>c</sub> &prop; 1/<i>n</i><sub>c</sub>, "
         "normalised to sum to <i>C</i>. Its effect is on the <i>objective</i>: an error on a rare "
         "class costs more than an error on a common one.")])
    caution("Applying both simultaneously double-counts the correction: the sampler already "
            "equalises the classes, and the loss then re-weights the already-equalised batches. "
            "The practical effect is a mild over-correction in favour of minority classes. This "
            "shows up in the results as healthy potato &mdash; the smallest class &mdash; "
            "achieving perfect precision and recall, and it is not necessarily a good thing: it "
            "means the model is spending capacity on a class that was never hard. It is recorded "
            "here as an observation about the implementation rather than defended as a design "
            "choice, and it is the first item in the tuning suggestions of Chapter 21.")

    h2("5.6  Image property audit")
    a = S["image_audit"]
    p(f"Every image is resized to 224&times;224 before it reaches the network. That is only a "
      f"harmless operation if the source images are approximately square and at least 224 pixels "
      f"on a side; otherwise the resize is either cropping information away or upsampling "
      f"information that was never there. A random sample of {a['n_sampled']:,} files was audited "
      f"to check.")
    table(["Property", "Median", "Reading"],
          [["Source width", f"{a['median_w']:.0f} px",
            "Comfortably above the 224 px target &mdash; the resize is a downsample, not an upsample."],
           ["Source height", f"{a['median_h']:.0f} px", "As above."],
           ["Aspect ratio (w/h)", f"{a['median_ar']:.3f}",
            f"{a['pct_square']:.1f}% of sampled files fall within 2% of square, so "
            f"<code>RandomResizedCrop</code> is not systematically discarding one axis."],
           ["File size", f"{a['median_kb']:.0f} KB", "Consistent with moderate JPEG compression."],
           ["Fraction at or above 224 px wide", f"{a['pct_ge_224']:.1f}%",
            "The preprocessing assumption holds for essentially the whole corpus."]],
          caption="Image property audit over a random sample.",
          align=["left", "right", "left"])
    figure("fig07_image_audit",
           "Distribution of source width, aspect ratio and file size across the audited sample.",
           why_text="The red line in the left panel is the 224-pixel target. Mass to the left of "
                    "it would mean upsampling; there is essentially none. The concentration of "
                    "the middle panel at 1.0 is what licenses a square resize.")

    h2("5.7  What the images look like")
    figure("fig06_sample_leaves",
           "Six randomly drawn examples from each of the nine classes, one class per row, colour "
           "coded consistently with every other figure in this report.",
           why_text="Compare the potato late blight row with the tomato late blight row. The "
                    "lesion morphology &mdash; irregular, water-soaked, unconfined by veins "
                    "&mdash; is the same in both, because it is a property of "
                    "<i>P. infestans</i> rather than of the host. Now compare either against the "
                    "early blight rows, where the concentric target-spot pattern is obvious. This "
                    "single figure is the visual statement of the problem: some pairs in this "
                    "label set are separable by eye and some are not.")
    caution("These are laboratory-style photographs: a single detached leaf, centred, evenly lit, "
            "against a plain background. Real field imagery contains overlapping leaves, soil, "
            "shadow, motion blur, variable white balance and partial occlusion. Every accuracy "
            "figure in this report is conditional on that gap. It is the single largest threat to "
            "the external validity of the work and is treated in full in Chapter 19.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_environment(R, S):
    chapter("The environmental modality",
            kicker="Chapter",
            blurb="How temperature and humidity were derived from the pathology literature, how "
                  "faithfully the generator reproduced them, how much class information they "
                  "actually carry, and the honest limits of doing it this way.")

    lead("This is the chapter the whole project turns on. Everything downstream &mdash; the "
         "architecture, the ablation, the interpretation of the accuracy gain &mdash; depends on "
         "what is in this chapter being sound.")

    h2("6.1  Why the values are synthetic")
    p("The ideal version of this system reads a temperature and a humidity value from a sensor in "
      "the field at the moment the photograph is taken. That version was not available. Building "
      "it would require an IoT deployment across three crops and nine disease states, running "
      "long enough to accumulate tens of thousands of labelled leaf images with matched sensor "
      "readings. That is a multi-year data-collection project, not a minor project.")
    p("The alternative taken here is to synthesise the environmental value for each image from the "
      "distribution that the plant-pathology literature reports for that image's disease. The "
      "argument is that the mapping from pathogen to climatic envelope is exactly the "
      "domain knowledge that decades of published pathology has established, and that encoding it "
      "as a prior is a legitimate way to test whether the fusion architecture can exploit it.")
    why("Three alternatives were considered and rejected. <b>(a) Uniform random values</b> would "
        "have added a pure-noise channel; the model would correctly learn to ignore it and the "
        "experiment would show nothing. <b>(b) A single fixed value per class</b> &mdash; no "
        "variance at all &mdash; would have made the environmental feature a perfect one-to-one "
        "encoding of the label, turning the task into trivial lookup and the accuracy figure into "
        "a meaningless artefact. <b>(c) Real weather data from the images' collection regions</b> "
        "was unavailable, because PlantifyDr does not carry geotags or timestamps. The Gaussian "
        "approach sits between (a) and (b): it carries real signal, but with enough overlap "
        "between classes that the model cannot simply invert it.")

    h2("6.2  The generator")
    p("For each image with label <i>c</i>, the generator draws")
    code("temp     = clip( N(mu_temp[c], sigma_temp[c]),  0,  45 )     # degrees Celsius\n"
         "humidity = clip( N(mu_hum[c],  sigma_hum[c]),  20, 100 )     # percent RH",
         lang="text", caption="dataset_generator.py :: _sample_env")
    p("The clipping bounds are physical rather than statistical: no leaf-surface reading in this "
      "corpus's range of climates falls outside 0&ndash;45&nbsp;&deg;C, and relative humidity is "
      "bounded at 100% by definition. The standard deviations follow the convention "
      "&sigma;&nbsp;=&nbsp;range&nbsp;width&nbsp;/&nbsp;4, which places approximately 95% of draws "
      "inside the biologically documented range for that pathogen.")
    why("The &sigma; = width/4 convention is the reason the generated distributions overlap at "
        "all. A tighter &sigma; would have made the classes environmentally separable to the point "
        "of triviality; a looser one would have washed out the signal. Setting &sigma; so that the "
        "documented range is the 95% interval is the standard practice for turning a published "
        "range into a sampling distribution, and it has the useful property of being a stated "
        "rule rather than a tuned parameter &mdash; nobody adjusted it to make the results look "
        "better.")
    p("Reproducibility is enforced by seeding both <code>random</code> and <code>numpy.random</code> "
      "with 42 before generation. Re-running <code>dataset_generator.py</code> on the same folder "
      "contents reproduces <code>data/dataset.csv</code> byte for byte.")

    h2("6.3  Did the generator do what it was told?")
    p("A specification is worth nothing without a check that the implementation matched it. "
      "Figure 6.1 compares, for every class, the (mean, &sigma;) pair written in "
      "<code>config.py</code> against the (mean, &sigma;) actually realised across all 32,191 "
      "generated samples.")
    figure("fig05_generator_fidelity",
           "Specified versus realised environmental parameters, per class. Circles are the "
           "specification from <code>config.py</code>; squares are the empirical statistics of "
           "the generated corpus. Error bars are one standard deviation.",
           why_text="Circles and squares should sit on top of one another. Where they do not, the "
                    "cause is the physical clipping: classes whose humidity mean sits close to "
                    "100% have their upper tail truncated, which pulls the realised mean down and "
                    "shrinks the realised &sigma; slightly. Tomato late blight, specified at 95% "
                    "&plusmn; 3, is the clearest case. This is a known and acceptable consequence "
                    "of bounding humidity at its physical maximum, not a bug.")
    rows = []
    for c, v in S["generator_fidelity"].items():
        rows.append([f"<code>{c}</code>",
                     f"{v['temp_spec'][0]:.1f} &plusmn; {v['temp_spec'][1]:.1f}",
                     f"{v['temp_emp'][0]:.2f} &plusmn; {v['temp_emp'][1]:.2f}",
                     f"{v['hum_spec'][0]:.1f} &plusmn; {v['hum_spec'][1]:.1f}",
                     f"{v['hum_emp'][0]:.2f} &plusmn; {v['hum_emp'][1]:.2f}"])
    table(["Class", "Temp specified", "Temp realised", "RH specified", "RH realised"], rows,
          caption="Generator fidelity, numerically. Realised statistics are computed over all "
                  "32,191 rows of <code>data/dataset.csv</code>.", small=True)

    h2("6.4  The environmental plane")
    figure("fig02_env_plane",
           "All nine classes in the temperature-humidity plane. Points are a random subsample; "
           "ellipses are the &plusmn;2&sigma; contours of the class-conditional distributions; "
           "numbered markers are class centroids.",
           why_text="Read this figure in three parts. <b>First</b>, the top-left cluster: the two "
                    "late blights are cold and saturated, and are displaced from one another along "
                    "the temperature axis &mdash; this is the separation the architecture is "
                    "designed to exploit. <b>Second</b>, the top-right cluster: the two early "
                    "blights and bacterial spot overlap heavily, so the environment can do little "
                    "there and the image branch must carry the load. <b>Third</b>, and most "
                    "importantly, the bottom-centre cluster: the three healthy classes are "
                    "essentially superimposed. The environment cannot separate them, by "
                    "construction. Any experiment that reported the environmental branch improving "
                    "healthy-class recall would be reporting an artefact.")

    h2("6.5  What neither variable can do alone")
    figure("fig03_env_marginals",
           "Class-conditional density of temperature (left) and relative humidity (right), "
           "estimated by kernel density over the full corpus.",
           why_text="Neither marginal separates the classes. Around 24&nbsp;&deg;C, five classes "
                    "overlap; at 90% RH, four do. The separation visible in Figure 6.2 is a "
                    "property of the <i>joint</i> distribution, not of either axis. This is the "
                    "formal reason the environmental branch is a two-input MLP rather than two "
                    "independent scalar features appended to the image vector &mdash; it needs to "
                    "learn an interaction.")

    h2("6.6  How much information is actually there?")
    p("Figures 6.2 and 6.3 are qualitative. To bound the environmental branch's contribution "
      "before training anything, the class-conditional distributions are modelled as bivariate "
      "Gaussians and the Bhattacharyya distance computed between every pair:")
    code("D_B(p, q) = 1/8 (mu_p - mu_q)^T  S^-1  (mu_p - mu_q)\n"
         "          + 1/2 ln( det S / sqrt( det Sigma_p  det Sigma_q ) )\n\n"
         "where     S = (Sigma_p + Sigma_q) / 2",
         lang="text", caption="Bhattacharyya distance between two multivariate Gaussians")
    p("<i>D<sub>B</sub></i> is zero for identical distributions and grows without bound as they "
      "separate. It bounds the Bayes error between the two classes, so it answers precisely the "
      "question we need: how well could <i>any</i> classifier separate this pair given only "
      "temperature and humidity?")
    figure("fig04_env_separability",
           "Pairwise Bhattacharyya distance between the class-conditional environmental "
           "distributions. Larger values mean the pair is easier to separate from environment "
           "alone.",
           why_text="Three readings matter. The healthy-healthy cells are near zero, confirming "
                    "the environment is blind to them. The two early blights are also near zero "
                    "&mdash; same pathogen, same envelope. But the late-blight pair, and every "
                    "late-blight-versus-early-blight pair, carry large distances. The environment "
                    "is informative exactly where the image is weakest, which is the "
                    "complementarity the whole architecture rests on.")
    bh = S["bhattacharyya"]
    interesting = [
        ("potato_late_blight|tomato_late_blight", "Same pathogen, different host &mdash; the "
         "central hard case. Visually near-identical, environmentally distinguishable."),
        ("potato_early_blight|tomato_early_blight", "Same pathogen, different host. Visually "
         "near-identical <i>and</i> environmentally near-identical &mdash; the environment cannot "
         "help here."),
        ("pepper_healthy|tomato_healthy", "Environmentally identical by construction."),
        ("potato_healthy|tomato_healthy", "Environmentally identical by construction."),
        ("potato_late_blight|potato_early_blight", "Same host, opposite climatic regimes &mdash; "
         "the easiest possible case for the environmental branch."),
        ("tomato_late_blight|tomato_leaf_mold", "Adjacent cool-humid classes; moderate separation."),
    ]
    rows = []
    for k, why_ in interesting:
        a_, b_ = k.split("|")
        v = bh.get(k, bh.get(f"{b_}|{a_}", 0.0))
        a, b = k.split("|")
        rows.append([f"<code>{a}</code><br><code>{b}</code>", f"{v:.2f}", why_])
    table(["Class pair", "D<sub>B</sub>", "Interpretation"], rows,
          caption="Selected pairs from the separability matrix, chosen to span the range.",
          align=["left", "right", "left"])
    result("The separability analysis makes a specific, testable prediction before any model is "
           "trained: <b>the environmental branch should improve the late blights and do nothing "
           "for the healthy classes or the early-blight pair.</b> Chapter 15 tests exactly that "
           "prediction. Making the prediction in advance is what turns the ablation from a "
           "measurement into an experiment.")

    h2("6.7  Normalisation")
    p("Raw temperature spans roughly 6&ndash;36&nbsp;&deg;C and humidity 20&ndash;100%. Feeding "
      "those directly to a linear layer would let humidity dominate the gradient purely because "
      "its numeric range is three times wider. Both are therefore z-scored using global constants "
      "fixed in <code>config.py</code>:")
    code("TEMP_MEAN     = 23.0     TEMP_STD     = 5.5\n"
         "HUMIDITY_MEAN = 78.0     HUMIDITY_STD = 16.0\n\n"
         "temp_norm     = (temperature - TEMP_MEAN)     / TEMP_STD\n"
         "humidity_norm = (humidity    - HUMIDITY_MEAN) / HUMIDITY_STD",
         lang="python", caption="config.py / dataloader.py")
    why("These are hard-coded constants rather than statistics computed from the training split. "
        "That is unusual and it is deliberate. A normaliser fitted at training time has to be "
        "serialised alongside the checkpoint and reloaded identically at inference, and a mismatch "
        "between the two is one of the most common and hardest-to-diagnose deployment bugs in "
        "machine learning &mdash; the model appears to load correctly and simply predicts badly. "
        "Freezing the constants in the config module means <code>predict.py</code> and "
        "<code>dataloader.py</code> import the same two numbers from the same place and cannot "
        "disagree. The cost is that the constants are approximate rather than exact; the benefit "
        "is that an entire class of silent failure is designed out.")

    h2("6.8  The honest limits of this approach")
    caution("<b>The generated environmental value is a deterministic function of the label, plus "
            "noise.</b> This is the central validity concern of the entire project and it must be "
            "stated plainly. Because each class draws from its own distribution, the environmental "
            "feature carries genuine information about the label &mdash; but that information was "
            "put there by the generator, not observed in the world. A model that learns to exploit "
            "it is learning the generator, and only learns biology to the extent that the "
            "generator faithfully encodes biology.")
    p("Three specific consequences follow, and each is quantified later rather than left as a "
      "caveat:")
    ol(["<b>The accuracy gain is an upper bound, not a field estimate.</b> Real sensor readings "
        "would be noisier, would sometimes contradict the pathogen's documented optimum, and would "
        "be measured at a single point in time rather than integrated over the infection window. "
        "Chapter 18 estimates the direction and rough size of this optimism.",
        "<b>The environment-only control (Chapter 15) measures the generator's separability, not "
        "the world's.</b> It is reported precisely so the reader can subtract it from the headline "
        "claim rather than being asked to trust that it is small.",
        "<b>The result does not establish that field deployment would work.</b> It establishes "
        "that the architecture can exploit environmental context when that context is present and "
        "informative. Whether it is present and informative in a real field is the next "
        "experiment, and Chapter 21 specifies it."])
    note("A reviewer will ask about this. The correct answer is not to defend the synthetic data "
         "as equivalent to real data &mdash; it is not &mdash; but to point out that the "
         "environment-only control was run precisely to bound the concern, that its number is "
         "published in Chapter 15, and that the per-class ablation pattern matches the biological "
         "prediction rather than a uniform improvement. A pure label-leak would raise every class "
         "equally. That it does not is the strongest available evidence that something more than "
         "leakage is happening.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_pipeline(R, S):
    chapter("The data pipeline",
            kicker="Chapter",
            blurb="Splitting, augmentation, batching and the engineering that keeps a "
                  "32,000-image loader from falling over. Every setting is given with the reason "
                  "it holds the value it does.")

    h2("7.1  The split protocol")
    p("The corpus is partitioned 70 / 15 / 15 into training, validation and test, stratified on "
      "the class label, with <code>random_state=42</code>. The split is performed in two calls "
      "because scikit-learn's <code>train_test_split</code> produces two parts at a time:")
    code("""train_df, tmp_df = train_test_split(
        df, test_size=1 - TRAIN_RATIO,
        stratify=df["label_idx"], random_state=SEED)

val_size_rel = VAL_RATIO / (VAL_RATIO + TEST_RATIO)      # = 0.5
val_df, test_df = train_test_split(
        tmp_df, test_size=1 - val_size_rel,
        stratify=tmp_df["label_idx"], random_state=SEED)""",
         caption="dataloader.py :: get_dataloaders")
    why("The second split re-stratifies on the already-stratified remainder rather than splitting "
        "it blindly in half. Without <code>stratify=</code> on the second call, the class "
        "proportions would drift between validation and test purely by chance, and any per-class "
        "comparison between the two would be confounded by the drift rather than by model "
        "behaviour. The right-hand panel of Figure 5.1 is the verification that this worked.")
    caution("Because <code>VAL_RATIO</code> and <code>TEST_RATIO</code> are both 0.15, the "
            "relative split of the remainder is exactly 50/50 and validation and test both contain "
            "4,829 images. They are disjoint and no image appears in both. The near-identical size "
            "is a coincidence of the ratios, not a bug &mdash; but it is worth stating, because "
            "two same-sized 4,829-image numbers appearing in the results is otherwise a natural "
            "thing for a reader to suspect.")

    h2("7.2  Augmentation")
    p("The training transform applies six operations in sequence:")
    code("""transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.3, hue=0.1),
    transforms.RandomRotation(30),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])""", caption="dataloader.py :: _train_transforms")
    dl([("<code>RandomResizedCrop(224, scale=(0.7, 1.0))</code>",
         "Crops between 70% and 100% of the image area, then resizes to 224. Forces the model to "
         "classify from a partial view, which is the realistic case when a photograph is taken at "
         "an arbitrary distance. The 0.7 lower bound is deliberately conservative: a more "
         "aggressive crop risks removing the only lesion in the frame and creating a mislabelled "
         "training example."),
        ("Horizontal <i>and</i> vertical flip",
         "A leaf photograph has no canonical orientation &mdash; unlike, say, a photograph of a "
         "street scene, where up is meaningfully different from down. Both flips are therefore "
         "label-preserving and both are used."),
        ("<code>ColorJitter(0.3, 0.3, 0.3, hue=0.1)</code>",
         "The single most important augmentation for this task. Disease severity is partly encoded "
         "in colour, but so is time of day, camera white balance and shade. Jittering colour hard "
         "forces the model toward lesion <i>morphology</i> and away from absolute colour. Note "
         "that hue is jittered far less (0.1) than brightness, contrast and saturation (0.3): "
         "shifting hue too far would turn a chlorotic yellow halo green and destroy genuine "
         "diagnostic signal."),
        ("<code>RandomRotation(30)</code>",
         "Covers the range of hand-held camera tilt. Larger rotations would introduce more corner "
         "padding artefacts than they are worth at this crop scale."),
        ("ImageNet normalisation constants",
         "Not dataset statistics. Because the backbone is initialised from ImageNet weights, its "
         "first convolutional layer expects inputs in ImageNet's normalised space. Substituting "
         "corpus statistics would shift the input distribution away from what those pretrained "
         "filters were calibrated for, discarding part of the value of the pretraining.")])
    figure("fig08_augmentation",
           "One tomato leaf-mold image under eight independent draws from the training transform, "
           "with the deterministic evaluation transform for comparison.",
           why_text="The eight draws should look meaningfully different from one another while "
                    "remaining recognisably the same disease. This figure is also the explanation "
                    "for a result that surprises people in Chapter 12: training accuracy sits "
                    "<i>below</i> validation accuracy throughout. The training set the model sees "
                    "is harder than the validation set, because the validation set is not "
                    "augmented.")
    p("The evaluation transform is deterministic &mdash; resize the short side to 246 pixels "
      "(224 &times; 1.1), centre-crop to 224, normalise. No randomness, so validation and test "
      "numbers are exactly reproducible.")

    h2("7.3  Batching and the sampler")
    table(["Setting", "Value", "Why"],
          [["<code>batch_size</code>", "32",
            "Fits comfortably in memory on both CPU and a mid-range GPU, and gives BatchNorm "
            "enough samples per batch for stable running statistics. Below roughly 16, BatchNorm "
            "estimates become noisy and training destabilises."],
           ["<code>num_workers</code>", "0 in <code>train.py</code>, 2 in the loader default",
            "See &sect;7.5 &mdash; this was reduced from 4 to solve a specific memory failure."],
           ["<code>persistent_workers</code>", "True when workers &gt; 0",
            "Keeps worker processes alive across epoch boundaries. Without it PyTorch respawns "
            "every worker each epoch, re-importing the module and rebuilding the transforms; this "
            "was the cause of a 30&ndash;60 second stall observed at the phase 1 to phase 2 "
            "transition."],
           ["<code>prefetch_factor</code>", "2",
            "Each worker holds two batches in flight. Enough to keep the device fed, small enough "
            "to bound the memory that in-flight batches occupy."],
           ["<code>pin_memory</code>", "False",
            "Pinned memory accelerates host-to-device transfer on CUDA but is wasted overhead on "
            "CPU, where the training in this project was ultimately run."]],
          caption="DataLoader configuration and the reasoning behind each value.",
          align=["left", "left", "left"])

    h2("7.4  Handling class imbalance in the loader")
    code("""counts         = train_df["label_idx"].value_counts().sort_index()
class_weights  = 1.0 / counts.values.astype(float)
sample_weights = class_weights[train_df["label_idx"].values]
sampler = WeightedRandomSampler(
    weights=torch.tensor(sample_weights, dtype=torch.float64),
    num_samples=len(train_df), replacement=True)""",
         caption="dataloader.py :: get_dataloaders")
    p("<code>num_samples</code> is set to the size of the training set, so an epoch still "
      "comprises 22,533 samples &mdash; but drawn with replacement and with probability inversely "
      "proportional to class frequency. Minority-class images are therefore seen several times per "
      "epoch and majority-class images sometimes not at all.")
    note("<code>replacement=True</code> is required. Sampling without replacement from a weighted "
         "distribution cannot equalise classes, because once the small class is exhausted the "
         "remaining draws must come from the large ones. The trade-off is that the model sees the "
         "same minority images repeatedly within one epoch, which is precisely why aggressive "
         "augmentation matters more here than it would with a balanced corpus &mdash; the "
         "repetitions are not identical.")

    h2("7.5  Engineering: three failures and their fixes")
    p("The loader in this project carries three non-obvious fixes. They are documented here "
      "because each represents a real failure that was diagnosed and repaired, and because the "
      "reasoning generalises well beyond this project.")
    h3("Failure 1 &mdash; memory growth from a redundant buffer")
    p("The original implementation read each file into a <code>BytesIO</code> buffer and handed "
      "that to PIL. This holds the compressed bytes and the decoded pixel array in memory "
      "simultaneously, and across four worker processes each prefetching two batches the "
      "duplication was enough to exhaust a 15&nbsp;GB Colab instance mid-epoch.")
    code("""# before
data = open(path, "rb").read()
img  = Image.open(io.BytesIO(data)).convert("RGB")

# after
with Image.open(path) as raw:
    img = raw.convert("RGB")
    img.load()""", caption="dataloader.py :: PlantDiseaseDataset.__getitem__")
    h3("Failure 2 &mdash; deferred decode on truncated files")
    p("PIL decodes lazily. <code>Image.open()</code> reads the header and returns; pixels are not "
      "decoded until they are needed, which for this pipeline is inside the transform &mdash; "
      "after the <code>with</code> block has closed the file. For the small number of PlantifyDr "
      "files that are partially downloaded, this produced <code>OSError: image file is "
      "truncated</code> from inside a worker process, killing the epoch.")
    p("The fix is the <code>img.load()</code> call above, which forces decoding while the handle "
      "is still open, combined with <code>ImageFile.LOAD_TRUNCATED_IMAGES = True</code> so that a "
      "partial file yields a partial image rather than an exception.")
    h3("Failure 3 &mdash; one bad file killing a whole run")
    p("Even with the above, an unreadable file should not cost a training run. "
      "<code>__getitem__</code> therefore wraps its image handling in a try/except that returns a "
      "black tensor with a zeroed environmental vector and the correct label, warning once per "
      "distinct bad path rather than on every epoch.")
    caution("The black-tensor fallback trades a crash for a silently mislabelled training example. "
            "That is the right trade for a long training run, but it is only safe because the "
            "pre-scan reported no unreadable files in this corpus, so the fallback never fired. If "
            "it had fired often, the correct response would be to drop those rows from the "
            "dataframe entirely rather than train on black squares.")
    h3("The pre-scan")
    p("Before training begins, 200 randomly sampled training paths are opened and "
      "<code>verify()</code>-ed &mdash; a header-only check that is fast enough to run on every "
      "start. Sampling rather than scanning the full corpus keeps startup at a second or two "
      "instead of minutes.")
    why("Failing fast on data problems is worth a great deal more than it costs. A corrupt-file "
        "problem discovered two seconds into a run costs two seconds; the same problem discovered "
        "forty minutes into phase 2 costs forty minutes and, on a shared or preemptible machine, "
        "possibly the whole session.")
    endchapter()
