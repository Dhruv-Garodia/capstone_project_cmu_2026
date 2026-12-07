# Éponge: slice-aware segmentation of pFIB-SEM catalyst layers

MCDS Capstone 2026, Carnegie Mellon University · Mentor: Roby Gauthier

Éponge turns plasma-FIB-SEM image stacks of iridium-oxide catalyst layers (the anodes of PEM water
electrolysers) into **pore / solid / outside-the-layer** maps and physical numbers: porosity, pore sizes,
connectivity and tortuosity, each with an uncertainty range. It ships as a Python library with a
command-line tool and as a website that runs the model entirely in your browser.

<p align="center">
  <img src="docs/figures/segmentation_examples.png" width="760" alt="Held-out test slices from the three stacks and the pores found by MillNet-SA2">
</p>

## Highlights

| | |
|---|---|
| **Benchmark** | 352 hand-labelled slices from three stacks (compressed, uncompressed, pristine), four annotators, two review rounds, Fleiss' κ 0.969–0.995 |
| **Model** | **MillNet-SA2**, 2.6 M parameters, **0.935 ± 0.001 mIoU** (3 seeds) against 0.919 for nnU-Net 2D at the same training budget |
| **Significance** | Better than nnU-Net on uncompressed and pristine for every seed (paired-bootstrap CI excludes zero), tied on compressed |
| **Digital twin** | Synthetic stacks with exact masks: MillNet-SA2 reaches **0.930 pore IoU** against exact truth (U-Net 0.883, Otsu 0.782) |
| **New acquisitions** | Fine-tuning on **2 labelled slices** reaches 0.913 mIoU on an unseen stack, 5 slices reach 0.937 |
| **External data** | On the public FIB-SEM benchmark of Röding et al. (2021): 0.797 mIoU, level with the published CNN |
| **Deployment** | Static website, model runs on the visitor's GPU with TensorFlow.js, images never leave the computer |

Full results and the method are in the final report; [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) lists every
number with the run that produced it.

## System architecture

The system has a **research pipeline**, which turns raw stacks into a benchmark and a trained model, and a
**delivery pipeline**, which puts that model in front of users. Both share one model zoo and one evaluation module,
so every number in the report and on the website comes from the same code.

```mermaid
flowchart LR
    subgraph R["Research pipeline"]
        direction LR
        RAW[("Raw pFIB-SEM<br/>stacks (3)")] --> ANN["Annotation<br/>napari, 4 annotators,<br/>2 review rounds"]
        ANN --> BEN[("Benchmark<br/>352 slices + fixed split")]
        BEN --> TRN["Training<br/>model zoo, one loader,<br/>one loss, one budget"]
        TRN --> EVL["Evaluation<br/>validation for selection,<br/>test scored once"]
        BEN -. hand masks .-> TWIN["Digital twin<br/>SliceGAN structure +<br/>physics + GAN look"]
        TWIN --> TV[("Twin volumes<br/>+ exact masks")]
        TV -. exact-truth test .-> EVL
    end
    subgraph D["Delivery pipeline"]
        direction TB
        W[("Selected<br/>weights")] --> EXP["Export<br/>ONNX, TF.js float16"]
        EXP --> LIB["Python library + CLI<br/>researchers"]
        EXP --> WEB["Website<br/>runs in the browser"]
    end
    EVL --> W
```

### Who uses what

```mermaid
flowchart LR
    U1["Electrode and materials<br/>researchers"] -- "TIFF stack, pixel size" --> SYS
    SYS -- "masks, metrics.json,<br/>figures, 3D mesh" --> U1
    U2["Imaging and ML<br/>researchers"] -- "new model, config" --> SYS
    SYS -- "benchmark, split,<br/>scores, twin volumes" --> U2
    U3["Occasional users"] -- "slice or stack<br/>(stays in the browser)" --> SYS
    SYS -- "overlay, numbers, JSON" --> U3
    MIC["pFIB-SEM microscope"] -. "raw stacks" .-> SYS
    SYS(["Éponge<br/>library · CLI · website<br/>benchmark · digital twin"])
```

### The model: MillNet-SA2

MillNet-SA2 labels the centre slice of a 7-slice window. Its design follows three properties of the data:
material seen through a pore slides by about a pixel per slice while the cut surface stays still (slice context),
brightness drifts between frames (frame context), and "inside the layer" is a smoother decision than
"pore or solid" (factorised head).

```mermaid
flowchart LR
    IN["7 slices<br/>z−3 … z+3"] --> BANK["Shifted-slice bank<br/>+ learned slide field<br/>→ 38 channels"]
    BANK --> ENC["Residual U-Net encoder<br/>24 → 48 → 96 → 128"]
    ENC --> AX["Axial attention<br/>rows, then columns"]
    AX --> DEC["Decoder with<br/>skip connections"]
    DEC --> HEAD["Factorised head<br/>P(outside), P(pore | inside)"]
    HEAD --> OUT["pore / solid / outside"]
    Q["Frame statistics<br/>16 grey-level quantiles"] -- "FiLM: scale + shift" --> ENC
    Q -- "FiLM: scale + shift" --> AX
    ENC -. skips .-> DEC
```

The ablation in the report shows that the **frame statistics** carry most of the gain (removing them costs
1.7 mIoU points, 3–5 on the uncompressed stack), and that the neighbouring slices sharpen pore boundaries
(pore IoU 0.890 → 0.898). Every setting needed to rebuild the model is in Appendix Table 20 of the report and in
[`eponge/src/eponge/models/zoo.py`](eponge/src/eponge/models/zoo.py).

### Digital twin

```mermaid
flowchart LR
    M[("Hand masks<br/>training slices")] --> SG["SliceGAN<br/>3D pore–solid volumes"]
    SG --> PH["Physics<br/>viewing ray behind the cut,<br/>shine-through dims with depth"]
    PH --> GAN["Conditional GAN<br/>microscope appearance"]
    GAN --> IMG["Realistic images"]
    SG --> MASK["Exact masks"]
```

Because the structure is generated first and the image is rendered from it, every pixel's true class is known.

## Quick start

```bash
pip install -e "eponge[export,viz3d,dev]"        # Python ≥ 3.10

eponge analyze slice.png --out results/          # one image
eponge analyze stack.tif --out results/          # a multi-page TIFF: 3D metrics and a 3D view
```

```python
import eponge

res = eponge.analyze_file("stack.tif", pixel_nm=6.0)
print(res.metrics["porosity"], res.uncertainty)
res.save("results/")
```

The website needs no installation: see [docs/WEBSITE.md](docs/WEBSITE.md) to run it locally or deploy it.

## Reproducing the results

The data lives next to the repository (it is not in git): `final_dataset/{comp,uncomp,pristine}` with
`images.tif`, `masks/` and `split.json`. The split is the same for every stack: training 0–83, validation 87–97,
test 101–117.

```bash
# headline model, one seed (≈ 2.2 h on an Apple M4)
python eponge/scripts/train_final.py --arch millnet --k 3 --learned-slide --slide-max 1.5 --slide-reg 0.05 \
    --iters 7500 --bs 6 --crop 512 --seed 0 --out runs/final_models/millnet_sa2_long_k3_s0

# every model and baseline on the test slices, then the tables in the report
python eponge/scripts/eval_final.py
python eponge/scripts/report_final.py
```

[eponge/scripts/README.md](eponge/scripts/README.md) groups every script by what it reproduces.

## Repository layout

| Path | Contents |
|---|---|
| [`eponge/`](eponge/) | The library: data and preprocessing, model zoo, training, inference with uncertainty, metrics, 3D meshes, figures, CLI and tests |
| [`eponge/scripts/`](eponge/scripts/) | Experiment scripts behind every table and figure in the report |
| [`webapp/`](webapp/) | The website (static HTML, TensorFlow.js, three.js) |
| [`pore_pipeline/`](pore_pipeline/) | Classical segmentation pipeline and the team's 2.5D U-Net |
| [`docs/`](docs/) | Library, website and digital-twin guides, and the full results log |
| `runs/` | Training summaries and logs for the reported models |
| `model/`, `utils/`, `scripts/`, `puma-synthetic-gen/` | Spring-semester synthetic-data pipeline ([docs/LEGACY_README.md](docs/LEGACY_README.md)) |

## Documentation

| Document | Read it for |
|---|---|
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Every final result, with the run behind it |
| [docs/LIBRARY.md](docs/LIBRARY.md) | Python API, CLI, metrics and figures |
| [docs/WEBSITE.md](docs/WEBSITE.md) | Using, running and deploying the website |
| [docs/DIGITAL_TWIN.md](docs/DIGITAL_TWIN.md), [docs/DIGITAL_TWIN_SETUP.md](docs/DIGITAL_TWIN_SETUP.md) | How the twin is built, calibrated and used |
| [eponge/README.md](eponge/README.md) | Package overview and conventions |

## Development

```bash
pip install -e "eponge[dev]"
cd eponge
ruff check . && ruff format --check .            # lint and formatting
pytest -q                                        # unit tests
```

## Team

| | Led |
|---|---|
| **Aaditya Vikram** | MillNet-SA2 architecture, baselines and ablations |
| **Dhruv Garodia** | Generalisation to unseen acquisitions, the classical pipeline and the 2.5D U-Net |
| **Yunzhi Lu** | Porosity calibration and reproducibility checks |
| **Hou Kin Wan** | Digital twin and synthetic stacks |

All four of us annotated the benchmark and cross-checked each other's slices, and every result was reviewed by
at least one other teammate before it went into the report. Weekly check-ins with our mentor and a shared results
log kept the four lines of work aligned, and the results agree across them: two of us trained the same baseline
independently, with separate code, and got the same score (0.915 and 0.916 mIoU).

We thank Roby Gauthier for his guidance throughout both semesters, the MCDS program and the Language
Technologies Institute, Ferner et al. (2024) for the acquisitions behind the benchmark, and Röding et al. (2021)
for releasing their data openly.
