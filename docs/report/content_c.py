"""Part III -- the method: architecture, fusion design, training protocol, engineering."""
from bookkit import *


def ch_architecture(R, S):
    chapter("Architecture, layer by layer",
            kicker="Chapter",
            blurb="Every tensor shape, every parameter count, and the reason each component is "
                  "the size and shape that it is.")

    h2("8.1  The whole model in one view")
    code("""Input: leaf image [B, 3, 224, 224]          Input: env [B, 2]
              |                                        |
       EfficientNet-B0                          Linear(2 -> 64)
       (ImageNet pretrained)                    BatchNorm1d(64)
              |                                 ReLU
        features [B, 1280]                      Dropout(0.2)
              |                                        |
       Linear(1280 -> 512)                      Linear(64 -> 32)
       BatchNorm1d(512)                         BatchNorm1d(32)
       ReLU                                     ReLU
       Dropout(0.4)                                    |
              |                                 env_feat [B, 32]
       img_feat [B, 512]                               |
              |                                        |
              +---------------- concat ----------------+
                                 |
                          fused [B, 544]
                                 |
                        Linear(544 -> 256)
                        BatchNorm1d(256)
                        ReLU
                        Dropout(0.4)
                                 |
                        Linear(256 -> 128)
                        BatchNorm1d(128)
                        ReLU
                        Dropout(0.2)
                                 |
                        Linear(128 -> 9)
                                 |
                          logits [B, 9]""",
         lang="text", caption="PlantDiseaseModel, complete forward path")

    h2("8.2  The image branch")
    h3("Why EfficientNet-B0")
    p("The backbone is EfficientNet-B0 initialised from ImageNet weights. The choice was made "
      "against ResNet-50, which the codebase still supports as an alternative via "
      "<code>CNN_BACKBONE</code>.")
    table(["", "EfficientNet-B0", "ResNet-50"],
          [["Parameters", "~5.3 M", "~25.6 M"],
           ["ImageNet top-1", "~77.7%", "~76.1%"],
           ["FLOPs at 224&times;224", "~0.39 G", "~4.1 G"],
           ["Feature dimension", "1280", "2048"]],
          caption="Backbone comparison at the point of selection.")
    why("EfficientNet-B0 gives slightly better ImageNet accuracy for roughly one fifth of the "
        "parameters and one tenth of the compute. For a project whose stated goal is field "
        "deployment on modest hardware, that trade is decisive. The compound scaling that produces "
        "the EfficientNet family &mdash; balancing depth, width and resolution together rather "
        "than one at a time &mdash; is also a better match for 224&times;224 inputs than ResNet-50, "
        "which was designed with a different resolution regime in mind.")
    h3("Why a projection layer at all")
    p("The backbone's classifier is replaced with <code>nn.Identity()</code>, exposing its "
      "1280-dimensional pooled feature. A projection block then maps 1280 &rarr; 512.")
    code("""self.projection = nn.Sequential(
    nn.Linear(in_features, feat_dim),   # 1280 -> 512
    nn.BatchNorm1d(feat_dim),
    nn.ReLU(inplace=True),
    nn.Dropout(DROPOUT),                # 0.4
)""", caption="model.py :: ImageBranch")
    why("The projection exists to fix a scale problem in the fusion. Concatenating a raw 1280-d "
        "image vector with a 32-d environmental vector gives the image branch a 40:1 dimensional "
        "advantage in the fused representation; the first fusion layer would be dominated by image "
        "features simply because there are more of them, and the environmental signal would be "
        "difficult to learn. Projecting to 512 reduces the ratio to 16:1. It also inserts a "
        "BatchNorm, which puts image features on a comparable numerical scale to the environmental "
        "features that emerge from their own BatchNorm &mdash; without which the concatenation "
        "would join two vectors with different variances and the fusion layer would spend capacity "
        "learning to rescale them.")

    h2("8.3  The environmental branch")
    code("""self.net = nn.Sequential(
    nn.Linear(2, 64),   nn.BatchNorm1d(64), nn.ReLU(inplace=True),
    nn.Dropout(DROPOUT / 2),                # 0.2
    nn.Linear(64, 32),  nn.BatchNorm1d(32), nn.ReLU(inplace=True),
)""", caption="model.py :: EnvBranch")
    p("Two scalars expand to 64 units, then compress to 32. The expansion is the important part.")
    why("A linear map from two inputs directly to the fusion space could only produce a linear "
        "function of temperature and humidity, and Figure 6.3 showed that no linear function of "
        "either variable separates the classes &mdash; the signal lives in their joint structure. "
        "The 2&rarr;64 expansion followed by a nonlinearity is what gives the branch the capacity "
        "to represent regions of the plane (for example, <i>cool AND wet</i>) rather than "
        "half-planes. Sixty-four hidden units is generous for a two-input problem, which is "
        "deliberate: the branch is so small in absolute terms that over-provisioning it costs "
        "essentially nothing, while under-provisioning it would silently cap the effect the whole "
        "project is trying to measure.")
    note("Dropout in this branch is halved to 0.2. With only two inputs, dropping 40% of a 64-unit "
         "layer's activations removes a substantial fraction of a very small amount of "
         "information. The asymmetry between 0.4 in the image path and 0.2 here reflects the fact "
         "that the image branch has vastly more redundancy to spare.")

    h2("8.4  The fusion head")
    code("""fused = torch.cat([img_feat, env_feat], dim=1)     # [B, 544]

self.net = nn.Sequential(
    nn.Linear(544, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
    nn.Dropout(0.4),
    nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
    nn.Dropout(0.2),
    nn.Linear(128, 9),
)""", caption="model.py :: FusionHead")
    p("Two hidden layers with a halving width, then the classifier. Dropout tapers from 0.4 to 0.2 "
      "as the representation narrows.")
    why("The taper matters. Dropout at 0.4 immediately before a 9-way output layer would randomly "
        "silence a large fraction of a 128-unit representation at every step, injecting noise into "
        "exactly the layer whose job is a precise decision. Heavy regularisation belongs where the "
        "representation is wide and redundant; light regularisation belongs where it is narrow and "
        "each unit carries more of the decision.")
    caution("The fusion is plain concatenation followed by a learned linear map. This is the "
            "simplest possible fusion operator and the model has no explicit mechanism to weight "
            "the modalities against each other per input &mdash; it cannot decide that <i>for this "
            "particular image</i> the environment should dominate. Cross-modal attention would "
            "provide that, and it is the single most promising architectural extension. It is "
            "listed first in Chapter 21 for that reason.")

    h2("8.5  The parameter budget")
    if "params" in R:
        tot = R["params_total"]
        rows = [[k, f"{v:,}", f"{v/tot*100:.3f}%"] for k, v in R["params"].items()]
        rows.append(None)
        rows.append(["<b>Total</b>", f"<b>{tot:,}</b>", "<b>100.000%</b>"])
        table(["Component", "Parameters", "Share"], rows,
              caption="Parameter budget of the trained model.",
              note_text=f"The environmental branch &mdash; the component this entire project is "
                        f"about &mdash; accounts for "
                        f"{R['env_branch_param_share_pct']:.3f}% of the model. "
                        f"The checkpoint on disk is {R['model_file_mb']:.1f} MB in FP32.")
        result(f"The environmental branch costs "
               f"{R['params'].get('Environmental MLP (2->64->32)', 0):,} parameters, or "
               f"{R['env_branch_param_share_pct']:.3f}% of the total. Whatever accuracy it "
               f"returns, it is bought at close to the cheapest price available in the "
               f"architecture. That ratio is the strongest argument for the design even if the "
               f"accuracy gain proves modest.")

    h2("8.6  Design choices audited")
    table(["Choice", "Value", "Justification", "What the alternative would cost"],
          [["Image feature dim", "512",
            "Balances the 40:1 concatenation ratio down to 16:1.",
            "1280 (no projection) drowns the env branch; 128 discards image detail."],
           ["Env feature dim", "32",
            "Large enough to encode a 2-D region structure, small enough to stay a minority of the "
            "fused vector.",
            "2 (raw passthrough) cannot represent interactions; 512 would let a 2-input branch "
            "dominate a 1280-input one."],
           ["Fusion hidden", "256 &rarr; 128",
            "Standard halving funnel; keeps the head under 0.15 M parameters.",
            "A single 544&rarr;9 layer removes the capacity to learn cross-modal interactions."],
           ["Dropout", "0.4 wide, 0.2 narrow",
            "Regularise where redundancy is high, not where the decision is made.",
            "Uniform 0.4 measurably destabilises the final layer; uniform 0.2 under-regularises "
            "the 512-d path."],
           ["Fusion operator", "Concatenation",
            "Simplest operator that permits the head to learn any interaction it needs.",
            "Attention is strictly more expressive but adds parameters and a tuning surface; "
            "element-wise sum would require equal dimensions and force a shared feature space."]],
          caption="Architectural decisions, each with its alternative and the cost of taking it.",
          align=["left", "left", "left", "left"], small=True)
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_fusion_design():
    chapter("Why late fusion",
            kicker="Chapter",
            blurb="The design space of multimodal fusion, and the argument for the point in it "
                  "that this project occupies.")

    h2("9.1  The three places you can fuse")
    dl([("Early fusion (input level)",
         "Concatenate the raw modalities before any learned processing &mdash; for instance by "
         "appending temperature and humidity as two extra channels of the image tensor, or by "
         "painting them into the corner pixels. Simple, and almost always wrong when the "
         "modalities have different structure: a convolution slid across a spatial image applies "
         "no meaningful operation to a scalar that has been broadcast across the plane."),
        ("Late fusion (feature level) &mdash; used here",
         "Encode each modality with its own architecture, then combine the resulting feature "
         "vectors. Each encoder is free to have the right inductive bias for its input: "
         "convolutional and translation-equivariant for the image, fully connected for the two "
         "scalars."),
        ("Decision fusion (prediction level)",
         "Train two independent classifiers and combine their outputs by voting or by averaging "
         "probabilities. The most modular option, and the least powerful: it cannot represent any "
         "interaction between the modalities, because by the time the two signals meet they have "
         "already been compressed to nine numbers each.")])
    why("Decision fusion is the one that would actually fail here, and it is worth understanding "
        "why. The rule the environment ought to teach the model is conditional: <i>if the image "
        "suggests late blight, then temperature separates potato from tomato; if the image "
        "suggests early blight, temperature says nothing</i>. That is an interaction between the "
        "modalities. A decision-fusion system averaging two independent probability vectors has no "
        "way to express it &mdash; the environmental classifier's opinion is applied with the same "
        "weight whether the image was ambiguous or not. Feature-level fusion puts both signals in "
        "front of a shared nonlinear head, which is the minimum machinery required for the rule to "
        "be learnable at all.")

    h2("9.2  The dimensional-imbalance problem")
    p("Multimodal fusion has a recurring pathology: when one modality is far higher-dimensional "
      "than the other, the network learns to ignore the smaller one. The cause is partly "
      "optimisation &mdash; more dimensions contribute more gradient &mdash; and partly that the "
      "larger modality is usually sufficient on its own for most examples, so there is little "
      "pressure to use the smaller one.")
    p("Here the raw ratio is 1280:2. Three mitigations are applied, in order:")
    ol(["<b>Project the image down.</b> 1280 &rarr; 512 reduces the ratio to 256:1 on the raw "
        "inputs.",
        "<b>Expand the environment up.</b> 2 &rarr; 32 brings the ratio at the concatenation to "
        "16:1.",
        "<b>BatchNorm both branches before concatenating.</b> Each branch's output is normalised "
        "to comparable scale, so the fusion layer receives two vectors of similar variance rather "
        "than one that numerically swamps the other."])
    note("The project validation form describes the two feature spaces as being "
         "<i>L2-normalised</i> before concatenation. The implementation in "
         "<code>model.py</code> does not perform an explicit L2 normalisation; it relies on the "
         "BatchNorm at the end of each branch to achieve the same purpose. The two are not "
         "identical operations &mdash; BatchNorm standardises per feature across the batch, L2 "
         "normalisation rescales per sample across features &mdash; and the report describes what "
         "the code does. This is noted rather than glossed because a reviewer reading both "
         "documents will find the discrepancy.")

    h2("9.3  Where this design sits relative to the alternatives")
    table(["Approach", "Can model interactions?", "Parameter cost", "Used here"],
          [["Early fusion (channel concat)", "Poorly &mdash; no shared structure", "Negligible", "No"],
           ["Late fusion by concatenation", "Yes, via the shared head", "Low", "<b>Yes</b>"],
           ["Gated fusion", "Yes, with an explicit learned gate", "Low", "No &mdash; future work"],
           ["Cross-modal attention", "Yes, input-conditionally", "Moderate", "No &mdash; future work"],
           ["Decision fusion / voting", "No", "Two full models", "No"]],
          caption="The fusion design space, and this project's position within it.",
          align=["left", "left", "left", "left"])
    endchapter()


# ═════════════════════════════════════════════════════════════════════════════
def ch_training(R, S):
    chapter("The training protocol",
            kicker="Chapter",
            blurb="Two phases, discriminative learning rates, label smoothing, cosine annealing "
                  "and early stopping &mdash; each with the failure it is there to prevent.")

    h2("10.1  Why training happens in two phases")
    p("Training is split into a warm-up phase with the backbone frozen and a fine-tuning phase "
      "with everything trainable.")
    code("""# Phase 1 -- 5 epochs, backbone frozen
model.freeze_backbone()
optimizer_warmup = AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE * 5,          # 5e-4
    weight_decay=WEIGHT_DECAY)

# Phase 2 -- up to 30 epochs, everything trainable
model.unfreeze_backbone()
param_groups = model.parameter_groups(
    lr_backbone=LEARNING_RATE / 10,   # 1e-5
    lr_head=LEARNING_RATE)            # 1e-4
optimizer = AdamW(param_groups, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)""",
         caption="train.py :: train")
    why("At initialisation the projection, environmental branch and fusion head are random. Their "
        "gradients are therefore large and effectively arbitrary. If the backbone were trainable "
        "from step one, those large random gradients would flow straight back into ImageNet "
        "features that took a great deal of compute to learn, and would degrade them before the "
        "head has learned anything useful to preserve. This is <i>catastrophic forgetting</i>, and "
        "it is the single most common way transfer learning is done badly. Freezing the backbone "
        "for five epochs lets the head converge to something sensible first, so that when the "
        "backbone is unfrozen the gradients reaching it are small and informative.")
    p("Phase 1 uses a learning rate five times the base rate. The head is being trained from "
      "scratch and there is nothing fragile downstream of it to protect, so it can afford to move "
      "quickly.")

    h2("10.2  Discriminative learning rates")
    p("In phase 2 the backbone learns at 1&times;10<sup>&minus;5</sup> and everything else at "
      "1&times;10<sup>&minus;4</sup> &mdash; a factor of ten apart, implemented through parameter "
      "groups.")
    why("The two parts of the network are in completely different states. The backbone is already "
        "near a good solution for generic visual features and needs gentle adjustment toward leaf "
        "textures; the head is still learning its task and needs to move. A single learning rate "
        "must either be too large for the backbone or too small for the head. Splitting them is "
        "the standard resolution, and the factor of ten is the conventional starting ratio.")

    h2("10.3  The loss function")
    code("criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)",
         caption="train.py")
    h3("Label smoothing")
    p("With &epsilon;&nbsp;=&nbsp;0.1, the target for the true class becomes 0.9 rather than 1.0, "
      "and the remaining 0.1 is spread across the other eight classes.")
    why("Cross-entropy against a one-hot target is minimised only when the correct logit goes to "
        "positive infinity. The optimiser therefore pushes logits toward extremes indefinitely, "
        "producing a model that is 99.99% confident on everything &mdash; including its errors. "
        "Label smoothing caps the reward for confidence, which improves calibration substantially. "
        "For this project that matters more than usual: a field diagnostic tool whose confidence "
        "score is meaningless is worse than one that admits uncertainty, because a grower cannot "
        "tell when to seek a second opinion. Chapter 14 measures the resulting calibration "
        "directly.")
    caution("Label smoothing has a side effect that surprises readers of the training log: it puts "
            "a floor under the loss. The minimum achievable value is no longer zero but roughly "
            "0.5 for a nine-class problem at &epsilon;&nbsp;=&nbsp;0.1. The loss curves in Chapter "
            "12 flatten near 0.50&ndash;0.52 <i>because that is the floor</i>, not because "
            "training stalled. Comparing these loss values against a model trained without label "
            "smoothing is meaningless.")
    h3("Class weights")
    p("Weights are inverse-frequency, normalised so they sum to the number of classes. See "
      "&sect;5.5 for the interaction with the weighted sampler and why applying both is a mild "
      "over-correction.")

    h2("10.4  Optimiser and schedule")
    dl([("AdamW",
         "Adam with decoupled weight decay. In standard Adam, L2 regularisation is folded into the "
         "gradient and is then divided by the per-parameter adaptive scale, which means "
         "differently-scaled parameters receive different amounts of decay &mdash; not what was "
         "intended. AdamW applies decay directly to the weights, making it a genuine "
         "regulariser."),
        ("Weight decay 1&times;10<sup>&minus;4</sup>",
         "A conventional value for fine-tuning. Larger values fight against the pretrained weights "
         "the backbone is supposed to preserve."),
        ("Cosine annealing, T_max = 30, &eta;<sub>min</sub> = 1&times;10<sup>&minus;7</sup>",
         "The learning rate follows a half-cosine from its initial value down to essentially zero "
         "over the full 30 epochs. High early rates explore; low late rates settle into a minimum. "
         "Unlike step decay it has no discontinuities and no schedule points to tune."),
        ("Gradient clipping at max-norm 5.0",
         "Bounds the global gradient norm. Cheap insurance: a single pathological batch cannot "
         "take a step large enough to destroy the run.")])
    if "best_epoch" in R:
        figure("fig10_lr_and_gap",
               "The cosine learning-rate schedule (purple, log scale) against the per-epoch "
               "generalisation gap (bars).",
               why_text="The bars are validation accuracy minus training accuracy. They are "
                        "positive throughout &mdash; validation outperforms training in every "
                        "epoch. That is the opposite of overfitting and it has a specific cause: "
                        "the training set is augmented and the validation set is not, so the model "
                        "is scored on an easier distribution than it trains on. Dropout, which is "
                        "active during training and disabled at evaluation, contributes the same "
                        f"way. The mean gap is {R['mean_gap_pp']:+.2f} percentage points.")

    h2("10.5  Model selection and early stopping")
    p("The checkpoint with the highest validation accuracy is saved after every improving epoch. "
      "An early-stopping monitor watches validation <i>loss</i> with patience 7.")
    caution("Selection and stopping watch different quantities &mdash; accuracy for the checkpoint, "
            "loss for the stop signal. This is not necessarily wrong, but it is inconsistent, and "
            "it means the run could in principle stop on a loss plateau while accuracy is still "
            "improving. In this run the point is moot: early stopping never fired and training ran "
            "the full 30 epochs. It is flagged because a reviewer reading <code>train.py</code> "
            "will notice it.")
    if "best_epoch" in R:
        result(f"The best validation accuracy, {R['best_val_acc']*100:.2f}%, was reached at epoch "
               f"{R['best_epoch']} of 30. The remaining 15 epochs did not improve on it. This is a "
               f"healthy signal: the budget was sufficient, and the reported result is not an "
               f"artefact of stopping at a lucky final epoch.")

    h2("10.6  Reproducibility")
    table(["Mechanism", "Where", "What it fixes"],
          [["<code>SEED = 42</code>", "<code>config.py</code>", "Single source of truth for every seeded call."],
           ["<code>random.seed</code>, <code>np.random.seed</code>", "<code>dataset_generator.py</code>",
            "Environmental value generation is byte-identical on re-run."],
           ["<code>torch.manual_seed</code>", "<code>train.py</code>",
            "Weight initialisation and augmentation draws."],
           ["<code>cudnn.deterministic = True</code>", "<code>train.py</code>",
            "Forces deterministic cuDNN kernels; costs some speed on GPU."],
           ["<code>random_state=SEED</code>", "both <code>train_test_split</code> calls",
            "The partition is reproducible and is also written to disk alongside this report."]],
          caption="Reproducibility mechanisms and their scope.",
          align=["left", "left", "left"])
    note("The splits used for every number in this report are shipped as "
         "<code>results/report_assets/split_train.csv</code>, <code>split_val.csv</code> and "
         "<code>split_test.csv</code>. A reader who wants to verify a figure does not have to "
         "trust that the seed reproduces &mdash; they can read the exact rows.")
    endchapter()
