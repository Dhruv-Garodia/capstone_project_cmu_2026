# Experiment scripts

Each script reproduces one part of the final report. Run them from the repository root, for example
`python eponge/scripts/train_final.py --help`. They read the benchmark from `final_dataset/` next to the
repository and write to `runs/`.

## Final results (report Section 12)

| Script | Produces |
|---|---|
| `train_final.py` | Trains and scores one model on the four-annotator benchmark (MillNet-SA2 and every learned baseline) |
| `nnunet_baseline.py` | nnU-Net v2 baseline, 2D and 3D full resolution, at the matched training budget |
| `eval_final.py` | Scores every trained model and the non-learned baselines on the test slices |
| `report_final.py` | The tables and figures of the results section, from one evaluation pass |
| `loso_adapt.py` | Leave-one-stack-out models with label-free adaptation (histogram matching, AdaBN) |
| `pipeline.py` | Runs the full experiment queue unattended, in order, with logs |

## Benchmark construction (report Section 7.1)

| Script | Produces |
|---|---|
| `make_initial_masks.py` | Starting masks for a stack without annotations |
| `clean_boundary.py`, `correct_phase_window.py`, `map_contrast.py` | Catalyst-layer boundary and pore rule for each stack |
| `make_annotations_v2.py` | Refined labels from first-pass napari masks |
| `make_review_package.py`, `napari_review.py` | The four-person review package and the napari review tool |
| `boundary_porosity.py` | Porosity of a stack under each pore rule and model |

## Digital twin (report Sections 7.2.3 and 12.4)

| Script | Produces |
|---|---|
| `segment_full_stack.py` | Real-derived geometry for the twin |
| `slicegan_twin.py` | 3D structures with SliceGAN, one model per acquisition |
| `twin_refiner.py`, `gan_select.py` | The conditional GAN that gives the twin the microscope's appearance |
| `twin_experiment.py`, `twin_per_stack.py`, `twin_context_check.py` | Exact-truth benchmark on twin volumes |
| `twin_pretrain.py` | Pretraining on the twin before fine-tuning on real labels |
| `ferner_oracle.py` | The Ferner et al. (2024) rule with parameters tuned against exact truth |
| `export_twin_dataset.py` | The released twin dataset with exact masks |

## External benchmark and cross-checks (report Section 12.5)

| Script | Produces |
|---|---|
| `external_benchmark.py`, `bootstrap_external.py` | Public FIB-SEM benchmark of Röding et al. (2021), with bootstrap confidence intervals |
| `cross_sample.py` | Porosity across the three acquisitions |
| `compare_models.py`, `legacy_unet.py` | Model comparison on the first single-stack split, including the spring-semester U-Net |
| `make_demo_mesh.py` | The 3D pore-network mesh shown on the website |
