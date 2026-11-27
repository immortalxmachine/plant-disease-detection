"""Chapter 26 -- system design views (architecture, DFD, component, use case, sequence,
deployment)."""
from bookkit import *


def ch_design(R, S):
    chapter("System design views",
            kicker="Reference",
            blurb="The same system drawn six different ways. Each view answers a question the "
                  "others cannot, and together they are the engineering documentation the source "
                  "code does not contain.")

    lead("A model definition tells you what the tensors do. It does not tell you which process "
         "writes which file, who the actors are, what runs where, or what happens in what order "
         "when a user asks for a prediction. These six views do.")

    h2("26.1  Layered architecture")
    figure("results/generated/arch1_architecture.png",
           "Layered architecture. The presentation layer holds the interfaces a person touches; "
           "the application layer holds the two branches, the fusion head and the training and "
           "evaluation engines; the data layer holds every persisted artefact.",
           why_text="Follow the two flows separately. The <b>inference flow</b> enters at the CLI, "
                    "splits into the image and environmental branches, meets at the concatenation, "
                    "and leaves as top-k predictions. The <b>training flow</b> runs along the "
                    "bottom: raw images become <code>dataset.csv</code>, which feeds the trainer, "
                    "which writes a checkpoint, which the evaluation engine reads. The two flows "
                    "share the model definition and nothing else, which is why inference has no "
                    "dependency on the training code.")

    h2("26.2  Data flow")
    figure("results/report_assets/arch3_dfd.png",
           "Level-1 data flow diagram. Processes P1&ndash;P7 form the inference path; "
           "P8&ndash;P11 form the offline training and evaluation path. Data stores D1&ndash;D5 "
           "are the files on disk.",
           why_text="The point of a DFD is that it names every store and every transformation, so "
                    "there is no step where data appears from nowhere. Note that temperature and "
                    "humidity bypass the image preprocessor entirely (P1 straight to P3) and only "
                    "meet the image path at P6 &mdash; that separation is precisely what makes "
                    "the ablations of Chapter 15 possible, because the two paths can be "
                    "manipulated independently.")

    h2("26.3  Components and their dependencies")
    figure("results/generated/arch4_component.png",
           "Component diagram. Arrows are compile-time or import-time dependencies, annotated "
           "with what flows along them.",
           why_text="Two structural facts are worth reading off this diagram. <b>First</b>, "
                    "<code>config.py</code> is depended on by everything and depends on nothing "
                    "&mdash; the property that makes it a safe single source of truth "
                    "(&sect;22.2). <b>Second</b>, the baseline component reaches "
                    "<code>data/raw_images/</code> directly and bypasses <code>config.py</code> "
                    "entirely. That deliberate independence is what stops a shared bug from "
                    "affecting both models in the same direction and hiding itself in the "
                    "comparison &mdash; and it is also the origin of the label-ordering problem "
                    "documented in &sect;11.3. Both consequences follow from the same arrow being "
                    "absent.")

    h2("26.4  Actors and use cases")
    figure("results/generated/arch5_usecase.png",
           "Use case diagram. Two actors: the researcher, who builds and evaluates, and the end "
           "user, who only predicts.",
           why_text="The asymmetry between the two actors is the design statement. The end user "
                    "touches exactly one use case, <i>Predict Disease</i>, which internally "
                    "includes image preprocessing and environmental normalisation but exposes "
                    "neither. Everything else &mdash; dataset generation, training, ablation, "
                    "evaluation &mdash; belongs to the researcher and never appears in the "
                    "deployed surface. That is what makes a 19.7 MB checkpoint and a single "
                    "function the entire deliverable for a field user.")

    h2("26.5  What happens during one prediction")
    figure("results/generated/arch6_sequence.png",
           "Inference sequence diagram, annotated with the exact tensor shape at every message. "
           "One call to <code>predict()</code>, end to end.",
           why_text="This is the most useful single diagram for anyone debugging the code. Every "
                    "message carries its tensor shape, so a shape mismatch can be localised to a "
                    "specific arrow rather than hunted through a stack trace. Note the environmental "
                    "normalisation happening in <code>ENVNORM</code> before the branch is called "
                    "&mdash; using the same two constants the dataloader uses, which is the "
                    "invariant &sect;6.7 exists to protect. Note also that "
                    "<code>load_model()</code> appears at the top of <i>every</i> call, which is "
                    "the performance defect flagged in &sect;22.6.")

    h2("26.6  Where it runs")
    figure("results/report_assets/arch7_deployment.png",
           "Deployment diagram. The compute node, the file system, the external one-time "
           "downloads, and the developer terminal that drives them.",
           why_text="Two external dependencies exist and both are one-time downloads: the "
                    "PlantifyDr corpus from Kaggle, and the ImageNet-pretrained EfficientNet-B0 "
                    "weights, which torchvision fetches automatically on first run. After those, "
                    "the system is fully offline &mdash; there is no inference-time network "
                    "dependency at all. For a tool intended for rural deployment that is not a "
                    "detail, it is a requirement, and this diagram is where it is verified.")

    h2("26.7  Reading the six views together")
    table(["View", "Question it answers", "Where it is used elsewhere in this report"],
          [["Layered architecture", "What are the major subsystems and which layer does each "
            "belong to?", "Chapter 8"],
           ["Data flow", "What transforms what, and which files are written?",
            "Chapter 15 &mdash; the branch separation is what makes ablation possible"],
           ["Component", "Which module imports which, and what flows along that edge?",
            "&sect;11.3, &sect;22.2"],
           ["Use case", "Who does what with the system?", "Chapter 21 &mdash; deployment scope"],
           ["Sequence", "In what order, with what tensor shapes?", "&sect;22.6"],
           ["Deployment", "What runs where, and what does it need from the network?",
            "Chapter 17 &mdash; the deployability claim"]],
          caption="The six design views and what each one is for.",
          align=["left", "left", "left"])
    note("A class diagram is deliberately not included here. The class structure of this project "
         "is shallow &mdash; four <code>nn.Module</code> subclasses and two dataset classes &mdash; "
         "and Chapter 22 documents each of them with its actual signatures, which is more precise "
         "than a box-and-arrow rendering of the same information would be.")
    endchapter()
