<h1 align="center">Éponge</h1>

<p align="center">
  <b>Slice-aware segmentation and porosity analysis for pFIB-SEM stacks of porous catalyst layers</b><br>
  MCDS Capstone 2026 · Carnegie Mellon University · Mentor: Roby Gauthier
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c">
  <img alt="Lint: ruff" src="https://img.shields.io/badge/lint-ruff-d7ff64">
  <img alt="Tests: pytest" src="https://img.shields.io/badge/tests-pytest-0a9edc">
  <img alt="Version 0.2.0" src="https://img.shields.io/badge/version-0.2.0-0f7f7a">
</p>

Éponge turns plasma-FIB-SEM image stacks of iridium-oxide catalyst layers (the anodes of PEM water electrolysers)
into **pore / solid / outside-the-layer** maps and the physical numbers electrode researchers need: porosity, pore
sizes, connectivity and tortuosity, each with an uncertainty range. It comes as a Python library with a command-line
tool, and as a website that runs the model entirely in the browser.

<p align="center">
  <img src="docs/figures/segmentation_examples.png" width="820" alt="Held-out test slices from the three stacks and the pores found by MillNet-SA2">
</p>

**Contents:** [Highlights](#highlights) · [System architecture](#system-architecture) ·
[The model](#the-model-millnet-sa2) · [Digital twin](#digital-twin) · [Results](#results) ·
[Quick start](#quick-start) · [Reproducing the results](#reproducing-the-results) ·
[Repository layout](#repository-layout) · [Team](#team)

## Highlights

| | |
|---|---|
| **Benchmark** | 352 hand-labelled slices from three stacks (compressed, uncompressed, pristine), four annotators, two review rounds, Fleiss' κ 0.969–0.995 |
| **Model** | **MillNet-SA2**: 2.6 M parameters, **0.935 ± 0.001 mIoU** over 3 seeds, against 0.919 for nnU-Net 2D at the same training budget |
| **Significance** | Better than nnU-Net on uncompressed and pristine for every seed (paired-bootstrap 95 % CI excludes zero), level on compressed |
| **Digital twin** | Synthetic stacks with exact masks: MillNet-SA2 reaches **0.930 pore IoU** against exact truth (U-Net 0.883, Otsu 0.782) |
| **New acquisitions** | Fine-tuning on **2 labelled slices** reaches 0.913 mIoU on an unseen stack, and 5 slices reach 0.937 |
| **External data** | Public FIB-SEM benchmark of Röding et al. (2021): 0.797 mIoU, level with the published CNN |
| **Deployment** | A static website runs MillNet on the visitor's GPU with TensorFlow.js, so images never leave the computer |

## System architecture

<p align="center">
  <img src="docs/figures/system_architecture.svg" width="100%" alt="Éponge system architecture: research pipeline from raw stacks to evaluation, digital twin, shared eponge package, and delivery pipeline to the library, CLI and website">
</p>

The system has two halves that share one package.

* **Research pipeline.** Three raw pFIB-SEM stacks are labelled by hand in napari under one written pore rule
  (① → ②) and frozen into a benchmark with a fixed split (③). Every model, ours and the baselines, is trained with the
  same loader, loss and budget (④), selected on validation slices, and scored once on the test slices (⑤).
* **Digital twin.** SliceGAN learns 3D structures from the hand masks, a physics step adds shine-through from material
  behind the cut, and a conditional GAN gives the images the microscope's look. Because the structure comes first,
  every pixel's true class is known, which gives a test with exact truth.
* **Delivery pipeline.** The selected MillNet checkpoints ship with the Python library and the `eponge` command-line
  tool, and are exported to TensorFlow.js (batch norm folded, float16) for the website and to ONNX for other tools.
* **One codebase.** Both pipelines use the same `eponge` modules for loading, models, inference and metrics, so the
  numbers in the report, the CLI and the website come from the same code.

## The model: MillNet-SA2

<p align="center">
  <img src="docs/figures/millnet_sa2_architecture.svg" width="100%" alt="MillNet-SA2: seven input slices feed a fixed slide bank, a learned slide field and frame statistics; a five-level residual U-Net with axial attention at the bottleneck and a factorised head outputs solid, pore or outside for the centre slice">
</p>

MillNet-SA2 labels the centre slice of a 7-slice window. Each part answers a property of the data.

| Part | Why it is there |
|---|---|
| ① Fixed slide bank and ② learned slide field | Material seen through a pore slides by about a pixel per slice, while the cut surface stays still. Shifted neighbour slices (38 input channels in total) let the network tell the two apart |
| ③ Frame statistics (FiLM) | Brightness and contrast drift between frames. 16 grey-level quantiles of the whole frame scale and shift the features at the stem and at the bottleneck |
| ④ Axial attention | Long-range context along the layer and through it, at 1/32 resolution |
| ⑤ Factorised head | "Inside the layer?" is a smoother decision than "pore or solid?", so the head predicts P(outside) and P(pore \| inside) separately |

**What the ablations show.** Frame statistics carry most of the gain: removing them costs 1.7 mIoU points, and 3–5
points on the uncompressed stack. Slice context shows up in pore IoU, which mIoU hides: in a plain 2.5D U-Net, going
from one to seven slices raises pore IoU from 0.851 to 0.868. Every setting needed to rebuild the model is in the
report's appendix and in [`eponge/src/eponge/models/zoo.py`](eponge/src/eponge/models/zoo.py).

## Digital twin

<p align="center">
  <img src="docs/figures/twin_real_vs_gan_v2.png" width="820" alt="Held-out slices: real image, GAN twin, earlier physics twin and mask for the compressed, uncompressed and pristine stacks">
</p>

*Held-out slices. Columns: real image, GAN twin, earlier physics-only twin, mask. Rows: compressed, uncompressed, pristine.*

The twin gives images whose masks are exact, which real data can never give. A model trained on real images scores
0.915 / 0.949 / 0.949 mIoU on the real test slices and 0.913 / 0.927 / 0.895 on their twin versions, so the twin looks
close to the real microscope. The released dataset has 60 volumes with images and exact masks;
[docs/DIGITAL_TWIN.md](docs/DIGITAL_TWIN.md) explains how it is built and calibrated.

## Results

Test mIoU on the hand-annotated benchmark (full table and every run in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).

| Model | Seeds | Compressed | Uncompressed | Pristine | **Mean** | Params |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **MillNet-SA2** (ours, matched budget) | 3 | 0.913 ± 0.003 | **0.946 ± 0.002** | **0.948 ± 0.002** | **0.935 ± 0.001** | 2.6 M |
| nnU-Net 2D (Isensee et al., 2021) | 1 | **0.915** | 0.922 | 0.921 | 0.919 | – |
| U-Net, ResNet-34 encoder (ImageNet) | 1 | 0.900 | 0.893 | 0.933 | 0.909 | 24 M |
| UNet++, ResNet-34 encoder | 1 | 0.893 | 0.874 | 0.929 | 0.899 | 26 M |
| SegFormer MiT-B2 | 1 | 0.889 | 0.835 | 0.910 | 0.878 | 25 M |
| Otsu threshold, given the true layer boundary | – | 0.883 | 0.851 | 0.840 | 0.858 | – |

## Quick start

```bash
pip install -e "eponge[export,viz3d]"            # Python ≥ 3.10

eponge analyze slice.png --out results/          # one image
eponge analyze stack.tif --out results/          # a multi-page TIFF: 3D metrics and a 3D view
```

```python
import eponge

res = eponge.analyze_file("stack.tif", pixel_nm=6.0)
print(res.metrics["porosity"], res.uncertainty)
res.save("results/")      # masks, metrics.json and the three figures
```

The website needs no installation: [docs/WEBSITE.md](docs/WEBSITE.md) shows how to run it locally or deploy it.

## Reproducing the results

The data lives next to the repository (it is not in git): `final_dataset/{comp,uncomp,pristine}`, each with
`images.tif`, `masks/` and `split.json`. The split is the same for every stack: training 0–83, validation 87–97,
test 101–117. The gaps keep the ±3-slice context from crossing splits.

```bash
# headline model, one seed (about 2.2 h on an Apple M4 laptop)
python eponge/scripts/train_final.py --arch millnet --k 3 --learned-slide --slide-max 1.5 --slide-reg 0.05 \
    --iters 7500 --bs 6 --crop 512 --seed 0 --out runs/final_models/millnet_sa2_long_k3_s0

# score every trained model and baseline on the test slices, then build the report tables
python eponge/scripts/eval_final.py
python eponge/scripts/report_final.py
```

[eponge/scripts/README.md](eponge/scripts/README.md) lists every experiment script under the report section it
reproduces.

## Repository layout

| Path | Contents |
|---|---|
| [`eponge/`](eponge/) | The library: loading and preprocessing, model zoo, training, inference with uncertainty, metrics, 3D meshes, figures, CLI and tests |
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
| [eponge/README.md](eponge/README.md) | Package overview, modules and conventions |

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

Éponge was a true team effort. All four of us annotated the benchmark by hand and cross-checked each other's slices,
and every result was reviewed by at least one teammate before it went into the report. Weekly check-ins with our
mentor and a shared results log kept the four lines of work moving together, and the work holds up across them: two
of us trained the same baseline independently, with separate code, and got the same score (0.915 and 0.916 mIoU).

We thank Roby Gauthier for his guidance throughout both semesters, the MCDS program and the Language Technologies
Institute, Ferner et al. (2024) for the acquisitions behind the benchmark, and Röding et al. (2021) for releasing
their data openly.
