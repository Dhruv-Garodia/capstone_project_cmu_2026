# eponge

Segmentation, porosity and microstructure analysis for pFIB-SEM images and stacks of porous catalyst layers
(IrO₂ anodes of PEM water electrolysers). One call takes a slice or a stack to a three-class segmentation
(solid, pore, outside the catalyst layer), physical metrics with uncertainty, and three figures.

```bash
pip install -e ".[export,viz3d]"          # from this folder; Python ≥ 3.10
eponge analyze slice.png --out results/   # a single image
eponge analyze stack.tif --out results/   # a multi-page TIFF: 3D metrics and an interactive 3D view
```

```python
import eponge

res = eponge.analyze_file("stack.tif", pixel_nm=6.0)
res.metrics["porosity"], res.metrics["tortuosity"], res.uncertainty["porosity_mc"]
res.save("results/")      # masks, metrics.json and the three figures
```

## Modules

| Module | Contents |
|---|---|
| `eponge.io` | TIFF, PNG and folder loading (8, 16 and 32 bit); mask encoding (`0` pore, `255` solid, `128` outside) |
| `eponge.preprocess` | Percentile normalisation, FFT de-curtaining, optional phase-correlation registration |
| `eponge.annotation` | Label refinement for napari annotations: one documented pore rule for every frame |
| `eponge.models` | Model zoo behind one `build_model(config)` call: MillNet-SA2, residual U-Net, pretrained baselines |
| `eponge.data`, `eponge.train` | Random-crop dataset with scale, gamma, noise and curtaining augmentation; training loop and CLI |
| `eponge.inference` | Tiled whole-frame inference, flip test-time augmentation, Monte Carlo dropout porosity bands |
| `eponge.evaluate` | mIoU, pore IoU, layer IoU and porosity error per frame |
| `eponge.metrics` | Porosity, local-thickness pore sizes, chord lengths, specific surface, connectivity, tortuosity factor, depth profile, REV curve |
| `eponge.simulate`, `eponge.ferner` | Digital-twin renderer and a reimplementation of the Ferner et al. (2024) rule |
| `eponge.baselines` | Fixed, Otsu and local thresholds for comparison tables |
| `eponge.viz`, `eponge.mesh` | The three figures and the 3D pore-network mesh |
| `eponge.export` | ONNX export and browser weights (batch norm folded, float16) |

## The three figures

1. **Segmentation map** (`viz1_segmentation_map.png`): input, class overlay with the catalyst-layer boundary,
   and a local pore-diameter map in nm.
2. **Quantitative panel** (`viz2_quantitative.png`): volume-weighted pore-size distribution, porosity through the
   depth of the layer, and the REV convergence curve.
3. **3D pore network** (`viz3_3d_pore_network.html`, stacks): interactive isosurface of the pore phase. For a single
   image, a connectivity map highlights the clusters that span the layer (`viz3_connectivity.png`).

## Commands

```bash
eponge analyze   stack.tif --out results/
eponge train     --stack stack.tif --labels masks/ --out runs/millnet_k3 --arch millnet --k 3
eponge export-onnx runs/millnet_k3/best.pt model.onnx
eponge export-web  runs/millnet_k3/best.pt ../webapp/model
```

The experiments behind the final report are in [`scripts/`](scripts/README.md).

## Conventions

* Network classes: `0` solid, `1` pore, `2` outside the catalyst layer. PNG masks: `255`, `0`, `128`.
* Axes: rows (y) run through the layer, columns (x) along it, slices (z) follow the milling direction.
* The default pixel size is 6 nm; pass `pixel_nm` for other data.
* Porosity is reported inside the catalyst layer only.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

Lint and formatting rules are in `pyproject.toml` (line length 120).
