"""Part VI -- reference: code walkthrough, reproduction, config, viva question bank, glossary."""
from bookkit import *
from config import CLASS_NAMES

CN = CLASS_NAMES


def ch_code_walkthrough(R, S):
    chapter("The codebase, file by file",
            kicker="Chapter",
            blurb="What every module does, what it exposes, and where to look when something "
                  "breaks.")

    h2("22.1  Module map")
    table(["File", "Lines", "Responsibility", "Depends on"],
          [["<code>config.py</code>", "~200",
            "Single source of truth: paths, class map, environmental parameters with literature "
            "citations, normalisation constants, all hyperparameters, the seed.", "nothing"],
           ["<code>dataset_generator.py</code>", "~120",
            "Scans <code>data/raw_images/</code>, maps PlantifyDr folder names to labels, draws "
            "synthetic environmental values, writes <code>data/dataset.csv</code>.", "config"],
           ["<code>dataloader.py</code>", "~300",
            "Dataset class, augmentation pipelines, stratified split, weighted sampler, loader "
            "factory, corrupt-file pre-scan.", "config"],
           ["<code>model.py</code>", "~200",
            "<code>ImageBranch</code>, <code>EnvBranch</code>, <code>FusionHead</code>, "
            "<code>PlantDiseaseModel</code>, freeze/unfreeze and parameter-group helpers.",
            "config"],
           ["<code>train.py</code>", "~200",
            "Two-phase training loop, early stopping, checkpointing, CSV logging, final test pass.",
            "config, dataloader, model"],
           ["<code>evaluate.py</code>", "~600",
            "Ten evaluation plots and a console classification report.",
            "config, dataloader, model"],
           ["<code>predict.py</code>", "~110",
            "Single-image inference as a CLI and as a Python API.", "config, model"],
           ["<code>baseline_cnn_standalone_1.py</code>", "~900",
            "Fully self-contained image-only baseline: its own config, dataset, model, training "
            "loop and plots.", "nothing"],
           ["<code>run_full_inference.py</code>", "~90",
            "Caches image features, environmental features, logits and labels for the test split "
            "in one forward pass. Written for this report.", "config, dataloader, model"],
           ["<code>run_baseline_inference.py</code>", "~130",
            "Re-scores the baseline checkpoint on the multimodal test rows, with the label "
            "permutation fix. Written for this report.", "config"],
           ["<code>figs_data.py</code> / <code>figs_model.py</code>", "~250 / ~460",
            "Generate all 24 figures in this report from the caches.", "config, figstyle"]],
          caption="Module map of the project.",
          align=["left", "right", "left", "left"], small=True)

    h2("22.2  <code>config.py</code> &mdash; the single source of truth")
    p("Everything configurable lives here and nothing else defines a constant. This is a deliberate "
      "discipline rather than a stylistic preference.")
    why("The failure this prevents is subtle and expensive. If <code>TEMP_MEAN</code> were defined "
        "in <code>dataloader.py</code> and again in <code>predict.py</code>, the two could drift "
        "apart during editing, and the result would be a model that trains correctly and then "
        "makes systematically wrong predictions at inference &mdash; with no error message, "
        "because both values are individually valid. Centralising the constant makes the two files "
        "structurally incapable of disagreeing.")
    ul(["<b>Paths</b> are derived from <code>__file__</code> so the project runs from any working "
        "directory, and every output directory is created at import time with "
        "<code>exist_ok=True</code>.",
        "<b><code>DISEASE_MAP</code></b> is the boundary between PlantifyDr's naming and the "
        "project's. <code>CLASS_NAMES</code> is the <i>sorted</i> set of its values, which makes "
        "the class index deterministic and independent of dictionary insertion order.",
        "<b><code>ENV_PARAMS</code></b> carries its literature citations inline as comments, so "
        "the provenance of each number travels with the number.",
        "<b>Normalisation constants</b> are frozen here for the reason given in &sect;6.7."])

    h2("22.3  <code>dataloader.py</code> &mdash; where most of the engineering is")
    h3("<code>PlantDiseaseDataset.__getitem__</code>")
    code("""with Image.open(img_path) as raw:
    img = raw.convert("RGB")
    img.load()                       # force decode while the handle is open
...
temp_norm     = (float(self.temperatures[idx]) - TEMP_MEAN)     / TEMP_STD
humidity_norm = (float(self.humidities[idx])   - HUMIDITY_MEAN) / HUMIDITY_STD
env   = torch.tensor([temp_norm, humidity_norm], dtype=torch.float32)
label = torch.tensor(int(self.labels[idx]), dtype=torch.long)
return img, env, label""", caption="dataloader.py")
    p("Three details worth noting. The <code>img.load()</code> call and its rationale are in "
      "&sect;7.5. The environmental normalisation happens <i>here</i>, per sample, rather than in "
      "the model &mdash; which means the model always receives already-normalised input and "
      "<code>predict.py</code> must apply the identical transform, which it does, importing the "
      "same constants. And the whole image path is wrapped in a try/except returning a black "
      "tensor, so one unreadable file cannot kill an epoch.")
    h3("<code>get_dataloaders</code>")
    p("Returns <code>(train_loader, val_loader, test_loader, class_weights_tensor)</code>. The "
      "class weights are computed over the <i>full</i> dataframe rather than the training split, "
      "which is a minor inconsistency &mdash; the sampler uses training-split counts, the loss "
      "uses corpus counts. With a stratified split these are proportionally identical, so it has "
      "no practical effect, but they should be computed from the same source.")

    h2("22.4  <code>model.py</code>")
    code("""def parameter_groups(self, lr_backbone=1e-5, lr_head=1e-4):
    backbone_params = list(self.image_branch.backbone.parameters())
    head_params     = (list(self.image_branch.projection.parameters()) +
                       list(self.env_branch.parameters()) +
                       list(self.fusion_head.parameters()))
    return [{"params": backbone_params, "lr": lr_backbone},
            {"params": head_params,     "lr": lr_head}]""", caption="model.py")
    p("This helper is what makes discriminative learning rates (&sect;10.2) a one-line change at "
      "the call site. Note that the image branch's <i>projection</i> is grouped with the head, not "
      "with the backbone &mdash; correctly, since it is randomly initialised and needs to learn "
      "quickly, unlike the pretrained convolutional trunk.")
    note("<code>model.py</code> is runnable as a script. Executing it prints the total and "
         "trainable parameter counts and pushes a dummy batch through to verify the output shape. "
         "A thirty-second smoke test that catches shape errors before a multi-hour training run "
         "does is worth having in every model file.")

    h2("22.5  <code>train.py</code>")
    code("""def _run_epoch(model, loader, criterion, optimizer, phase):
    is_train = (phase == "train")
    model.train() if is_train else model.eval()
    with torch.set_grad_enabled(is_train):
        for images, env, labels in loader:
            logits = model(images, env)
            loss   = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()""", caption="train.py")
    p("One function serves both training and evaluation, switching on the <code>phase</code> "
      "argument. This is worth doing because the alternative &mdash; two near-identical loops "
      "&mdash; is one of the most reliable sources of subtle bugs in training code: forgetting "
      "<code>model.eval()</code> leaves dropout active during validation and makes the validation "
      "number quietly wrong.")
    caution("<code>running_loss += loss.item() * images.size(0)</code> then dividing by the total "
            "is correct and important. Averaging the per-batch loss values directly would "
            "mis-weight the final partial batch, which contains fewer samples than the rest.")

    h2("22.6  <code>predict.py</code>")
    code("""from predict import predict
result = predict("leaf.jpg", temperature=25.0, humidity=80.0, top_k=3)
# {'predicted_class': 'tomato_leaf_mold',
#  'confidence': 0.9812,
#  'top_k': [('tomato_leaf_mold', 0.9812), ('tomato_late_blight', 0.0121), ...]}""",
         caption="predict.py -- Python API")
    code("""python predict.py --image "data/raw_images/Tomato___Leaf_Mold/TomatoLeafMold(1).JPG" \\
                  --temperature 25.0 --humidity 80.0 --top_k 3""",
         lang="bash", caption="predict.py -- CLI")
    caution("<code>_load_model()</code> reloads the checkpoint from disk on <i>every</i> call to "
            "<code>predict()</code>. For a single CLI invocation this is irrelevant; for a server "
            "handling repeated requests it would dominate the latency, turning a "
            f"{R['latency_ms_median']:.0f} ms inference into a multi-second operation. Any "
            "deployment must hoist the model load outside the request path. This is the first "
            "change to make when productionising the code.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_reproduce(R, S):
    chapter("Reproducing every number in this report",
            kicker="Chapter",
            blurb="Exact commands, expected runtimes and expected outputs.")

    h2("23.1  Environment")
    code("""python -m venv venv
venv\\Scripts\\activate            # Windows
source venv/bin/activate          # Linux / macOS
pip install -r requirements.txt
pip install scipy pypdf reportlab   # additional, for the report pipeline""",
         lang="bash", caption="Setup")
    table(["Package", "Version used", "Purpose"],
          [["torch", R["inference_meta"]["torch"], "Model and training"],
           ["torchvision", "0.26.0", "EfficientNet-B0 and ImageNet weights"],
           ["numpy / pandas", "&ge; 1.24 / &ge; 2.0", "Arrays and the dataset table"],
           ["scikit-learn", "&ge; 1.3", "Splits, metrics, logistic regression, t-SNE"],
           ["matplotlib / seaborn", "&ge; 3.7 / &ge; 0.12", "All figures"],
           ["Pillow", "&ge; 10.0", "Image decoding"],
           ["scipy", "any recent", "Kernel density, binomial test"]],
          caption="Dependency versions.")

    h2("23.2  The full pipeline")
    table(["Step", "Command", "Output", "Runtime"],
          [["1", "<code>python dataset_generator.py</code>", "<code>data/dataset.csv</code> "
            "(32,191 rows)", "~30 s"],
           ["2", "<code>python train.py</code>", "<code>models/best_model.pth</code>, "
            "<code>results/training_log.csv</code>", "hours on CPU; ~1 h on a T4"],
           ["3", "<code>python baseline_cnn_standalone_1.py</code>",
            "<code>results/baseline/</code>", "similar to step 2"],
           ["4", "<code>python run_full_inference.py</code>",
            "<code>results/report_assets/test_cache.npz</code>, split CSVs, "
            "<code>inference_meta.json</code>",
            f"{R['inference_meta']['wall_seconds']:.0f} s on CPU"],
           ["5", "<code>python run_baseline_inference.py</code>",
            "<code>results/report_assets/baseline_cache.npz</code>", "~65 s on CPU"],
           ["6", "<code>python figs_data.py</code>", "Figures 5.1&ndash;7.1 and "
            "<code>stats_data.json</code>", "~2 min"],
           ["7", "<code>python figs_model.py</code>", "Figures 10.1&ndash;17.2 and "
            "<code>results.json</code>", "~4 min (t-SNE dominates)"],
           ["8", "<code>python book/build.py</code>", "This PDF", "~1 min"]],
          caption="The complete reproduction pipeline in execution order.",
          align=["right", "left", "left", "right"], small=True)
    note("Steps 4 onward do not require retraining. If <code>models/best_model.pth</code> and "
         "<code>results/baseline/baseline_model.pth</code> are present, every number and every "
         "figure in Parts IV and V can be regenerated from scratch in under ten minutes on a "
         "laptop CPU.")

    h2("23.3  A Windows-specific trap")
    caution("On Windows, PyTorch <code>DataLoader</code> with <code>num_workers &gt; 0</code> uses "
            "the <i>spawn</i> start method, which re-imports the main module inside each worker "
            "process. A script whose top-level code is not guarded by "
            "<code>if __name__ == \"__main__\":</code> will therefore re-execute its entire body "
            "in every worker &mdash; and hang, silently, with near-zero CPU usage and no error "
            "message. This was encountered while producing this report: the first inference run "
            "consumed 8 seconds of CPU across 27 minutes of wall time before the cause was found. "
            "The inference scripts shipped with this report use <code>num_workers=0</code>, which "
            "sidesteps the issue entirely and costs nothing, because the CNN forward pass rather "
            "than image loading is the bottleneck on CPU.")

    h2("23.4  Expected values")
    p("A correct reproduction should produce these numbers exactly, since every stage is seeded "
      "and inference is deterministic in <code>eval()</code> mode.")
    table(["Quantity", "Expected value"],
          [["Corpus size", "32,191 images"],
           ["Split sizes", "22,533 train / 4,829 validation / 4,829 test"],
           ["Checkpoint epoch", str(R["inference_meta"]["ckpt_epoch"])],
           ["Checkpoint validation accuracy", f"{R['inference_meta']['ckpt_val_acc']:.6f}"],
           ["Test accuracy (multimodal)", f"{R['test_accuracy']:.6f}"],
           ["Test errors (multimodal)", f"{R['n_errors']} of {R['n_test']:,}"],
           ["Test accuracy (baseline, paired)", f"{R['baseline_paired_acc']:.6f}"],
           ["Macro F1", f"{R['macro_f1']:.6f}"],
           ["Mean one-vs-rest AUC", f"{R['macro_auc']:.6f}"],
           ["Environment-only accuracy", f"{R['env_only_acc']:.6f}"],
           ["Total parameters", f"{R['params_total']:,}"]],
          caption="Reference values for verifying a reproduction.")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_config_reference(R, S):
    chapter("Configuration reference",
            kicker="Chapter",
            blurb="Every tunable parameter, its value, and the consequence of changing it.")

    h2("24.1  Data and split")
    table(["Parameter", "Value", "Effect of increasing", "Effect of decreasing"],
          [["<code>IMAGE_SIZE</code>", "224",
            "More spatial detail; quadratic cost increase; departs from the resolution the "
            "backbone was pretrained at.",
            "Faster; small lesions become unresolvable."],
           ["<code>TRAIN_RATIO</code>", "0.70", "More training data, less reliable evaluation.",
            "Better-estimated metrics, weaker model."],
           ["<code>VAL_RATIO</code> / <code>TEST_RATIO</code>", "0.15 / 0.15",
            "Tighter confidence intervals &mdash; directly relevant to Chapter 16, which was "
            "underpowered.", "Wider intervals; unreliable model selection."],
           ["<code>SEED</code>", "42", "&mdash;",
            "Changing it changes the split and the initialisation; expect small variation in every "
            "reported figure."]],
          caption="Data-level configuration.", align=["left", "left", "left", "left"], small=True)

    h2("24.2  Model")
    table(["Parameter", "Value", "Effect of increasing", "Effect of decreasing"],
          [["<code>CNN_BACKBONE</code>", "<code>efficientnet_b0</code>",
            "<code>resnet50</code> is 5&times; the parameters for marginally lower ImageNet "
            "accuracy.", "&mdash;"],
           ["<code>CNN_FEAT_DIM</code>", "512",
            "Retains more image detail; worsens the concatenation imbalance of &sect;9.2.",
            "Improves the balance; discards image information."],
           ["<code>ENV_FEAT_DIM</code>", "32",
            "Gives the environmental branch more of the fused vector; risks the shortcut of "
            "&sect;18.3 becoming worse.",
            "At 2, the branch cannot represent interactions at all."],
           ["<code>FUSION_HIDDEN</code>", "256",
            "More capacity to model cross-modal interaction; more parameters to overfit with.",
            "Below ~64 the head becomes an information bottleneck."],
           ["<code>DROPOUT</code>", "0.4",
            "Stronger regularisation; slower convergence; at very high values the model "
            "underfits.", "Faster fitting; the training/validation gap of &sect;10.4 would "
            "invert."]],
          caption="Model-level configuration.", align=["left", "left", "left", "left"], small=True)

    h2("24.3  Training")
    table(["Parameter", "Value", "Effect of increasing", "Effect of decreasing"],
          [["<code>BATCH_SIZE</code>", "32",
            "Smoother gradients, more memory; BatchNorm statistics improve.",
            "Below ~16, BatchNorm estimates get noisy and training destabilises."],
           ["<code>NUM_EPOCHS</code>", "30",
            "Also lengthens the cosine schedule, so it is not simply <i>more training</i>.",
            "Truncates the schedule; the LR never reaches its floor."],
           ["<code>LEARNING_RATE</code>", "1e-4",
            "Faster early progress; risks damaging pretrained features.",
            "Safer, slower; may not escape the initialisation."],
           ["<code>WEIGHT_DECAY</code>", "1e-4",
            "More regularisation; too much fights the pretrained weights.",
            "Less regularisation."],
           ["Label smoothing", "0.1",
            "Better calibration, lower confidence; raises the loss floor further.",
            "At 0, the model becomes overconfident &mdash; see &sect;10.3."],
           ["Grad-clip max-norm", "5.0", "Effectively disables clipping.",
            "Below ~1.0 it starts to bias the optimisation direction."],
           ["Early-stopping patience", "7", "More tolerance for plateaus.",
            "Risks stopping during a temporary plateau."]],
          caption="Training-level configuration.", align=["left", "left", "left", "left"], small=True)
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_viva(R, S):
    chapter("Question bank",
            kicker="Chapter",
            blurb="Forty questions an examiner is likely to ask, with the answer this report's "
                  "evidence supports. The hard ones are at the end.")

    lead("These are written as answers you can give, not as facts to memorise. Where the honest "
         "answer is a limitation, the answer says so &mdash; conceding a real weakness cleanly is "
         "always stronger than defending it badly.")

    def qa(items, heading):
        h2(heading)
        for q, a in items:
            h4(q)
            p(a)

    ref = R["ablation"].get("Full multimodal (image + true env)", R["test_accuracy"])
    clamp = R["ablation"].get("Env clamped to dataset mean")
    shuf = R["ablation"].get("Env shuffled across the test set")
    d = R["env_delta_per_class_pp"]

    qa([
        ("Q1. In one sentence, what does your project do?",
         "It classifies nine plant-disease conditions across tomato, potato and bell pepper by "
         "fusing a leaf photograph with two environmental readings &mdash; temperature and "
         "relative humidity &mdash; so that diseases which look alike but occur under different "
         "climatic conditions can be told apart."),
        ("Q2. Why do you need the environmental data at all? CNNs already hit 99% on this task.",
         "Because the aggregate 99% hides a specific failure. Potato and tomato late blight are "
         "caused by the same organism, <i>Phytophthora infestans</i>, and produce visually "
         "near-identical lesions &mdash; the lesion is a property of the pathogen, not of the "
         "host. An image-only model has no evidence left to separate them. But the two hosts are "
         "infected under different climatic conditions, so the environment carries the information "
         "the image does not."),
        ("Q3. Why these nine classes?",
         "Three solanaceous crops that share pathogens, chosen deliberately for difficulty. The "
         "set contains two pathogen-sharing pairs, which are the hard cases, and three healthy "
         "classes with near-identical environmental profiles, which act as a built-in control: the "
         "environmental branch provably cannot help them, so if the ablation showed it helping "
         "them, something would be wrong."),
        ("Q4. Where does the data come from?",
         "PlantifyDr, a public plant-disease image corpus published by Krishna et al. in 2024 and "
         "distributed through Kaggle. Nine class directories, 32,191 images. That is the only "
         "image source in the project."),
        ("Q5. What is your headline result?",
         f"{R['test_accuracy']*100:.2f}% accuracy on a held-out test set of {R['n_test']:,} "
         f"images, macro F1 {R['macro_f1']:.4f}, Cohen's kappa {R['cohen_kappa']:.4f}, mean "
         f"one-vs-rest AUC {R['macro_auc']:.4f}. {R['n_errors']} errors in total."),
    ], "25.1  Opening questions")

    qa([
        ("Q6. Walk me through the architecture.",
         "Two branches. The image branch is an ImageNet-pretrained EfficientNet-B0 with its "
         "classifier replaced, giving a 1280-dimensional feature, projected to 512. The "
         "environmental branch takes two scalars through 2&rarr;64&rarr;32 with BatchNorm and "
         "ReLU. The two are concatenated into 544 dimensions and passed through a fusion head of "
         "544&rarr;256&rarr;128&rarr;9. Trained end to end."),
        ("Q7. Why late fusion rather than early or decision fusion?",
         "Early fusion would apply convolutions to a broadcast scalar, which is meaningless. "
         "Decision fusion cannot represent an interaction &mdash; and the rule the model needs is "
         "an interaction: <i>consult temperature only when the image says late blight</i>. Late "
         "fusion puts both signals in front of a shared nonlinear head, which is the minimum "
         "machinery for that rule to be learnable."),
        ("Q8. Why project the image features from 1280 to 512?",
         "To fix the dimensional imbalance at the concatenation. Raw, the ratio is 1280:32, which "
         "is 40:1, and the fusion layer would be dominated by image features simply because there "
         "are more of them. Projecting brings it to 16:1. The projection also adds a BatchNorm, so "
         "both branches arrive at the concatenation on a comparable numerical scale."),
        ("Q9. Why EfficientNet-B0 and not ResNet-50?",
         "Slightly better ImageNet accuracy for about a fifth of the parameters and a tenth of the "
         "FLOPs. For a system meant to run on modest hardware that is decisive. ResNet-50 is still "
         "supported in the code via <code>CNN_BACKBONE</code>."),
        ("Q10. Why is dropout 0.4 in some places and 0.2 in others?",
         "Regularise where the representation is wide and redundant; ease off where it is narrow "
         "and each unit carries more of the decision. Dropping 40% of the units immediately before "
         "a 9-way classifier injects noise into exactly the layer that has to be precise."),
        ("Q11. Why train in two phases?",
         "At initialisation the head is random, so its gradients are large and arbitrary. If the "
         "backbone were trainable from step one those gradients would degrade the pretrained "
         "ImageNet features before the head has learned anything worth preserving &mdash; "
         "catastrophic forgetting. Five epochs with the backbone frozen lets the head converge "
         "first, so the gradients reaching the backbone afterwards are small and informative."),
        ("Q12. Why a different learning rate for the backbone?",
         "The two parts are in different states. The backbone needs gentle adjustment from a good "
         "starting point; the head is still learning its task and needs to move. A single rate "
         "must be too large for one or too small for the other. A factor of ten apart is the "
         "conventional resolution."),
    ], "25.2  Architecture and training")

    qa([
        ("Q13. Where do the temperature and humidity values come from?",
         "They are synthesised. For each class we take the pathogen's documented infection "
         "conditions from peer-reviewed plant-pathology literature, use those as the mean and set "
         "sigma to a quarter of the documented range, and draw a Gaussian sample per image, "
         "clipped to physical bounds."),
        ("Q14. So you generated the feature from the label. Isn't that just a label leak?",
         "That is exactly the right question and it is the project's main validity concern. Three "
         "pieces of evidence bound it. First, an environment-only logistic regression with no "
         f"image reaches {R['env_only_acc']*100:.1f}% &mdash; well above the 11% chance level, so "
         f"the signal is real, but far below the fused model, so it is not a clean encoding of the "
         f"label. Second, and much more importantly, the per-class ablation pattern is not "
         f"uniform: removing the environment costs the late blights "
         f"{d['tomato_late_blight']:.0f} and {d['potato_late_blight']:.0f} points of recall and "
         f"costs the healthy classes exactly zero. A pure label leak would damage every class "
         f"equally. Third, that pattern was predicted in advance from a Bhattacharyya separability "
         f"analysis of the distributions, before the ablation was run."),
        ("Q15. Why not use real weather data?",
         "PlantifyDr carries no geotags or timestamps, so there is nothing to join real weather "
         "against. Collecting matched image-and-sensor data at this scale is a multi-year "
         "programme. The synthetic approach makes the architecture testable now, at the cost of a "
         "validity limitation that the report states explicitly and bounds quantitatively."),
        ("Q16. Why Gaussian rather than uniform?",
         "A uniform draw over the documented range implies every value in the range is equally "
         "likely, which is not what the pathology says &mdash; there is an optimum, and incidence "
         "falls away either side of it. A Gaussian centred on the optimum encodes that. Setting "
         "sigma to a quarter of the range puts about 95% of samples inside the documented window."),
        ("Q17. Why do the three healthy classes get the same parameters?",
         "Because there is no biological reason a healthy pepper should sit at a different "
         "temperature from a healthy tomato. Assigning them different distributions would have "
         "manufactured a signal that does not exist. Keeping them identical is honest, and it also "
         "gives the experiment a free control."),
    ], "25.3  The environmental modality &mdash; the questions you will actually be asked")

    qa([
        ("Q18. How do you know the environmental branch is doing anything?",
         f"Four ablations. Clamping the environmental input to the dataset mean drops accuracy from "
         f"{ref*100:.2f}% to {clamp*100:.2f}%. Shuffling it across the test set drops it to "
         f"{shuf*100:.2f}%. An environment-only classifier with no image reaches "
         f"{R['env_only_acc']*100:.1f}%. And a per-image sweep over the whole climate plane shows "
         f"the predicted class changing as the environment changes. The branch is load-bearing."),
        ("Q19. Why not just retrain a version without the environmental branch?",
         "That would confound two things: the absence of the signal, and the different "
         "optimisation trajectory a retrained model would follow. Because the fusion head is a "
         "pure function of the two feature vectors, we can hold the trained weights fixed and "
         "change only the input, which isolates the effect exactly and removes training-run "
         "variance from the measurement."),
        ("Q20. Your model beats the image-only baseline by only 0.12 points. Is that significant?",
         "No, and the report says so. The bootstrap 95% confidence interval on the difference "
         f"is [{R['bootstrap_delta_ci_pp'][0]:+.2f}, {R['bootstrap_delta_ci_pp'][1]:+.2f}] "
         f"percentage points and contains zero; McNemar gives p = {R['mcnemar']['p']:.2f} on "
         f"{R['mcnemar']['n01']+R['mcnemar']['n10']} discordant pairs. The experiment is "
         f"underpowered: both models make fewer than thirty mistakes on 4,829 images, and "
         f"resolving a difference that small needs a much larger test set. The ablation is the "
         f"stronger evidence, because it is a within-model comparison free of between-model "
         f"variance."),
        ("Q21. Then what is your actual contribution?",
         "A demonstration that a late-fusion architecture measurably uses environmental context, "
         "that the usage is concentrated exactly where plant pathology predicts it should be, and "
         "a quantification of what that costs &mdash; 0.05% of the parameter budget. Plus a "
         "finding we did not expect, in Q22."),
        ("Q22. What is the most interesting thing you found?",
         f"That the fusion model is <i>worse</i> than the image-only baseline when the environment "
         f"is unavailable: {clamp*100:.2f}% against {R['baseline_paired_acc']*100:.2f}%. Its image "
         f"branch is weaker, because during training the environmental channel was an easier route "
         f"to the answer and the optimiser took it. That is shortcut learning, and it explains why "
         f"the end-to-end gain is small &mdash; the environment is partly substituting for the "
         f"image rather than adding to it. The fix is environmental dropout during training, and "
         f"it is the first item in our future work."),
        ("Q23. Your AUC is 0.99999. Isn't that suspicious?",
         "It should prompt a check, yes. The standard causes are split leakage, duplicate images "
         "across partitions, or a feature that encodes the label. The split is stratified from a "
         "single shuffled table with a fixed seed and the partitions are disjoint. Duplicates were "
         "<i>not</i> explicitly checked &mdash; that is an acknowledged gap and a de-duplication "
         "audit is priority 4 in our future work. The third cause is real and is the synthetic "
         "environment question, answered in Q14."),
    ], "25.4  Evidence and ablation")

    qa([
        ("Q24. What is label smoothing and why did you use it?",
         "It replaces the one-hot target with 0.9 for the true class and 0.1 spread over the rest. "
         "Without it, cross-entropy is only minimised as the correct logit goes to infinity, so "
         "the model becomes 99.99% confident on everything including its mistakes. Smoothing caps "
         "the reward for confidence and improves calibration, which matters here because a field "
         "tool whose confidence score is meaningless is worse than one that admits uncertainty."),
        ("Q25. Your loss flattens around 0.51. Is that a stall?",
         "No, that is the label-smoothing floor. With epsilon 0.1 on nine classes the minimum "
         "achievable cross-entropy is around 0.5, not zero. Comparing these loss values against a "
         "model trained without smoothing would be meaningless."),
        ("Q26. Your validation accuracy is higher than your training accuracy. Is that a bug?",
         "No &mdash; it is the expected consequence of augmentation and dropout. The training set "
         "is heavily augmented and the validation set is not, so the model is scored on an easier "
         "distribution than it trains on; and dropout is active during training but disabled at "
         f"evaluation. The mean gap is {R['mean_gap_pp']:+.2f} points, in that direction, for "
         f"every epoch."),
        ("Q27. What is expected calibration error?",
         f"It bins predictions by confidence and measures the average gap between mean confidence "
         f"and observed accuracy in each bin. Ours is {R['ece']:.3f}. Label smoothing pushes the "
         f"model toward underconfidence, which is the safer direction for a diagnostic tool."),
        ("Q28. What is McNemar's test and why did you use it?",
         "For comparing two classifiers on the same test set. It throws away the images both got "
         "right and both got wrong &mdash; those carry no information about which is better "
         "&mdash; and asks whether the split of the discordant pairs is more lopsided than a fair "
         "coin. It is the correct test for a paired comparison; an unpaired two-proportion test "
         "would massively overstate the uncertainty."),
        ("Q29. Why did you re-score the baseline instead of using its published number?",
         "Because the baseline built its own dataframe by scanning folders while the main pipeline "
         "reads a shuffled CSV. Same seed and same ratios do not give the same subset when the "
         "input row order differs, so the two published numbers were measured on different "
         "4,829-image samples. Re-scoring on identical rows is what makes the comparison paired."),
        ("Q30. What is a WeightedRandomSampler and why replacement=True?",
         "It draws training samples with probability inverse to class frequency, so each batch is "
         "roughly class-balanced. Replacement is required: without it, once the smallest class is "
         "exhausted the remaining draws must come from the larger ones and the balancing fails."),
    ], "25.5  Method details")

    qa([
        ("Q31. What are the biggest limitations of this work?",
         "Three, in order. The environmental data is synthetic and correlated with the label by "
         "construction. The imagery is laboratory-style single leaves, so field performance is "
         "unknown and would be substantially lower. And the fusion model's image branch is weaker "
         "than the baseline's because of the shortcut effect in Q22."),
        ("Q32. Would this work in a real field?",
         "Unknown, and the report does not claim it would. Published work consistently reports "
         "15&ndash;30 point accuracy drops moving from laboratory corpora to field photographs, "
         "and we have no reason to expect an exception. No figure in this report should be quoted "
         "as a field estimate."),
        ("Q33. What would you do with three more months?",
         "Two things. First, retrain with environmental dropout, which should repair the shortcut "
         "and make the architecture genuinely additive; that is a one-week change. Second, collect "
         "300&ndash;500 field images with matched sensor readings and evaluate the existing "
         "checkpoint on them without retraining, then repeat the same ablation on that set. That "
         "second experiment is the one that decides whether any of this transfers."),
        ("Q34. What if the field experiment showed the environment doesn't help?",
         "That would be a publishable negative result about the limits of literature-derived "
         "environmental priors, and more valuable than another incremental accuracy number. The "
         "experiment is designed to be informative either way, which is the point."),
        ("Q35. Why is your reported accuracy different from the validation form's 99.65%?",
         "99.65% is the peak <i>validation</i> accuracy, which is what checkpoint selection used. "
         f"The test accuracy on data the model has never seen is {R['test_accuracy']*100:.2f}%. "
         f"The validation figure carries an optimistic bias because it was consulted thirty times "
         f"during selection. Chapter 20 reconciles every number that appears anywhere in the "
         f"project."),
        ("Q36. The form claims +2.63 points over the baseline. Can you defend that?",
         "No, and I would not try. It compares a validation number against a baseline number that "
         "cannot be reproduced from any artefact in the repository. The properly paired comparison "
         f"is {(R['test_accuracy']-R['baseline_paired_acc'])*100:+.2f} points with a confidence "
         f"interval containing zero. The claim we can defend is the ablation result, which is "
         f"stronger evidence and does not need a baseline comparison at all."),
    ], "25.6  Limitations &mdash; the questions that decide the grade")

    qa([
        ("Q37. How fast is it, and how big?",
         f"{R['params_total']:,} parameters, {R['model_file_mb']:.1f} MB on disk in FP32, "
         f"{R['latency_ms_median']:.0f} ms median for a single image on CPU with no GPU and no "
         f"quantisation. INT8 quantisation would bring it to roughly 5 MB. That is comfortably "
         f"inside a mobile application's budget, and it is measured rather than estimated."),
        ("Q38. What does the environmental branch cost?",
         f"{R['params'].get('Environmental MLP (2->64->32)', 0):,} parameters, which is "
         f"{R['env_branch_param_share_pct']:.3f}% of the model. Whatever it contributes, it "
         f"contributes at essentially zero marginal cost."),
        ("Q39. How would you deploy this?",
         "Quantise to INT8 and export to ONNX. Hoist the model load out of the request path "
         "&mdash; <code>predict.py</code> currently reloads the checkpoint on every call, which is "
         "fine for a CLI and fatal for a server. Add an abstain threshold using the risk-coverage "
         "curve in Chapter 14, and add an environment-absent fallback path, because the ablation "
         "shows the model degrades badly without a sensor reading."),
        ("Q40. If you had to justify this project in one sentence, what would it be?",
         "We showed that giving a plant-disease classifier the climatic conditions alongside the "
         "photograph measurably changes what it does &mdash; concentrated precisely on the disease "
         "pair that plant pathology says it should be, at 0.05% of the parameter cost &mdash; and "
         "we did the controls carefully enough to know both what that demonstrates and what it "
         "does not."),
    ], "25.7  Deployment and closing")

    qa([
        ("Q41. Why 224&times;224 and not a higher resolution?",
         "Because EfficientNet-B0 was pretrained at 224 and its receptive fields are calibrated "
         "for that scale. Going higher costs compute quadratically and moves the input away from "
         "the distribution the pretrained filters expect. Our image audit (&sect;5.6) confirms the "
         "source images are comfortably above 224 pixels and close to square, so the resize is a "
         "clean downsample rather than an upsample."),
        ("Q42. Why a 70/15/15 split rather than cross-validation?",
         "Cross-validation would give tighter estimates and would have helped with the "
         "underpowered comparison in Chapter 16. It costs five training runs instead of one, which "
         "was outside the compute budget. It is the honest answer, and multi-seed training is "
         "priority 5 in our future work for exactly this reason."),
        ("Q43. What is BatchNorm actually doing in your model?",
         "Two distinct jobs. In the branches it stabilises training by normalising activations. "
         "But the one that matters architecturally is at the <i>end</i> of each branch: it puts "
         "the 512-dimensional image vector and the 32-dimensional environmental vector on "
         "comparable numerical scales before they are concatenated. Without it the fusion layer "
         "would waste capacity learning to rescale one against the other."),
        ("Q44. Why not use a Vision Transformer?",
         "ViTs need substantially more data or much heavier pretraining to beat a well-tuned CNN "
         "at this scale, and they are larger and slower at inference &mdash; which works against "
         "the deployment goal. At 32,191 images a fine-tuned EfficientNet-B0 is the better "
         "engineering choice. It is listed as a possible extension, not a missed opportunity."),
        ("Q45. How would you extend this to more crops?",
         "The architecture generalises unchanged &mdash; only <code>DISEASE_MAP</code> and "
         "<code>ENV_PARAMS</code> in <code>config.py</code> need new entries, plus the "
         "corresponding PlantifyDr folders. The real work is not code: it is finding the "
         "peer-reviewed infection-condition data for each new pathogen, because that is what "
         "<code>ENV_PARAMS</code> encodes. Adding a class without that literature would mean "
         "inventing its environmental envelope, which would undermine the whole premise."),
        ("Q46. What happens if the user enters a wildly wrong temperature?",
         f"Accuracy degrades, and we measured how far: with every image given a fixed neutral "
         f"25&nbsp;&deg;C / 60% RH reading the model scores "
         f"{R['ablation'].get('Env fixed at 25 C / 60% RH', 0)*100:.2f}%, and with environment "
         f"shuffled at random it falls to "
         f"{R['ablation'].get('Env shuffled across the test set', 0)*100:.2f}%. That is a real "
         f"deployment risk and it is why we recommend an environment-absent fallback path and, "
         f"before that, retraining with environmental dropout."),
        ("Q47. Which parts of this did each of you do?",
         "Answer this honestly and specifically in the room &mdash; examiners ask it to check that "
         "both students understand the whole system, not to allocate credit. Whatever the split, "
         "both of you should be able to answer any question in this bank, because the boundary "
         "between the data pipeline, the model and the evaluation is exactly where the interesting "
         "problems in this project turned out to be."),
        ("Q48. What was the hardest part?",
         "Not the model &mdash; the model is a standard late-fusion architecture. The hard parts "
         "were three: designing an ablation strict enough that it could have returned a negative "
         "result (Chapter 15); realising that the baseline comparison was unpaired and fixing it "
         "by re-scoring on identical rows (&sect;11.4); and interpreting the finding in "
         "&sect;18.3, where the fusion model turned out to have a weaker image branch than the "
         "baseline because it had learned to lean on the environmental shortcut. That last one "
         "took the longest to understand and is the most interesting thing in the report."),
    ], "25.8  Questions that come up less often, but do come up")
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_glossary():
    chapter("Glossary and notation",
            kicker="Chapter",
            blurb="Terms used in this report, defined as they are used here.")

    h2("27.1  Machine learning")
    dl([("Ablation", "Removing or disabling one component of a system to measure its contribution. "
                     "Here, applied to the environmental input rather than to a layer."),
        ("AUC", "Area under the ROC curve. The probability that a random positive is ranked above "
                "a random negative. Threshold-independent."),
        ("BatchNorm", "Normalises each feature across the batch to zero mean and unit variance, "
                      "then applies a learned scale and shift. Stabilises training and, in this "
                      "model, equalises the scale of the two branches before concatenation."),
        ("Bootstrap", "Resampling the test set with replacement many times to estimate the "
                      "sampling distribution of a statistic without assuming its form."),
        ("Calibration", "The agreement between predicted confidence and observed accuracy. A "
                        "model is calibrated if its 80%-confidence predictions are right 80% of "
                        "the time."),
        ("Catastrophic forgetting", "Loss of previously-learned representations when a pretrained "
                                    "network is fine-tuned too aggressively."),
        ("Cohen's kappa", "Agreement corrected for the agreement expected by chance given the "
                          "class marginals."),
        ("Cosine annealing", "A learning-rate schedule following a half-cosine from the initial "
                             "rate to a floor over the training run."),
        ("Discriminative learning rates", "Different learning rates for different parameter "
                                          "groups; here, backbone versus head."),
        ("ECE", "Expected calibration error. The support-weighted mean absolute gap between "
                "confidence and accuracy across confidence bins."),
        ("Label smoothing", "Replacing the one-hot target with a softened distribution to prevent "
                            "the model from driving logits to extremes."),
        ("Late fusion", "Combining modalities at the feature level, after each has been encoded "
                        "separately. The architecture used here."),
        ("McNemar's test", "A paired significance test for two classifiers on the same test set, "
                           "based only on the discordant pairs."),
        ("Macro average", "The unweighted mean of a metric across classes; treats every class as "
                          "equally important regardless of size."),
        ("MCC", "Matthews correlation coefficient. A balanced measure that remains meaningful "
                "under class imbalance."),
        ("Shortcut learning", "A model exploiting an easily-learned correlate of the label instead "
                              "of the intended signal. Observed in this project in &sect;18.3."),
        ("Stratified split", "A partition that preserves the class proportions of the source data "
                             "in every part."),
        ("t-SNE", "A nonlinear dimensionality-reduction method for visualising high-dimensional "
                  "data. Preserves local neighbourhoods; cluster sizes and distances in the output "
                  "are not meaningful."),
        ("Transfer learning", "Initialising from weights trained on a different, usually larger, "
                              "task &mdash; here ImageNet."),
        ("Weighted sampler", "A sampler that draws training examples with class-dependent "
                             "probability to counteract imbalance.")])

    h2("27.2  Plant pathology")
    dl([("Chlorosis", "Yellowing of leaf tissue from loss of chlorophyll; the halo around many "
                      "lesion types."),
        ("Conidium (pl. conidia)", "An asexual fungal spore. Germination requirements determine "
                                   "the climatic envelope of the disease."),
        ("Fungicide resistance", "Why correct identification matters: oomycetes do not respond to "
                                 "many conventional fungicides."),
        ("Lesion", "A localised region of diseased tissue. Its morphology &mdash; shape, margin, "
                   "colour, zonation &mdash; is the primary visual diagnostic."),
        ("Necrosis", "Death of plant tissue; the brown or black regions of a mature lesion."),
        ("Oomycete", "A member of the Stramenopiles, superficially fungus-like but more closely "
                     "related to brown algae. <i>Phytophthora infestans</i> is one, which is why "
                     "late blight does not respond to standard fungicides."),
        ("Relative humidity", "Water vapour present as a percentage of the maximum the air can "
                              "hold at that temperature. Governs spore germination in every "
                              "pathogen in this label set."),
        ("Solanaceous", "Of the nightshade family. Tomato, potato and pepper are all solanaceous, "
                        "which is why they share pathogens."),
        ("Sporulation", "Production of spores; the white downy growth on the underside of a late "
                        "blight lesion, and the diagnostic sign most often missing from a "
                        "photograph taken from above."),
        ("Target spot", "The concentric-ring lesion pattern characteristic of "
                        "<i>Alternaria solani</i>.")])

    h2("27.3  Notation")
    table(["Symbol", "Meaning"],
          [["<i>x</i>", "A leaf image, [3, 224, 224] after preprocessing"],
           ["<i>e</i>", "An environmental reading, [temperature, humidity]"],
           ["&phi;(<i>x</i>)", "Image embedding, &#8477;<sup>512</sup>"],
           ["&psi;(<i>e</i>)", "Environmental embedding, &#8477;<sup>32</sup>"],
           ["<i>g</i>(&middot;)", "Fusion classifier, &#8477;<sup>544</sup> &rarr; &#8477;<sup>9</sup>"],
           ["<i>C</i>", "Number of classes, 9"],
           ["<i>n<sub>c</sub></i>", "Number of training images of class <i>c</i>"],
           ["<i>w<sub>c</sub></i>", "Loss weight for class <i>c</i>"],
           ["&epsilon;", "Label-smoothing coefficient, 0.1"],
           ["<i>D<sub>B</sub></i>", "Bhattacharyya distance between two distributions"],
           ["pp", "Percentage points &mdash; an absolute difference between two percentages"]],
          caption="Notation used in this report.", align=["left", "left"])
    endchapter()
