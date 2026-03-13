# Source Design Optimization for Depth Image Reconstruction in X-ray Imaging

Research code for Source Design Optimization for Depth Image Reconstruction in X-ray Imaging built on top of `torch` and `tomosipo`.

## Repository Layout

- `main.py`: example experiment entry point
- `OED_.py`: upper-level optimization loop over the design vector `beta`
- `recon.py`: lower-level reconstruction model
- `simplex.py`: capped-simplex projection for sparse design updates
- `display_angles.py`: utility to visualize saved `beta` designs
- `shared.py`: shared operator helpers
- `assets/phantoms/`: PNG masks used by the electronic phantom example

## Setup

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate bilevel-tomosipo
```

The code will use CUDA automatically if available, and otherwise falls back to CPU.

## Run

```bash
python main.py
```

Square phantom example:

```bash
python main.py --experiment square --square-size 128 --square-views 64
```

Electronic phantom example with a custom source grid:

```bash
python main.py --experiment electronic --source-grid-shape 6 6 --source-grid-range 6.0 6.0
```

Generated training artifacts are written under `direct-beta/`.

## Visualize a Saved Design

```bash
python display_angles.py path/to/checkpoint.pt --output beta_plot.png
```

## Assets

The electronic phantom uses RGBA PNG masks stored in `assets/phantoms/`. Only the alpha channel is consumed by the code. Update `assets/phantoms/README.md` with provenance and license information before publishing.

## Notes

- This is research code, not a packaged library.
- Geometry and optimization hyperparameters can be configured through `python main.py --help`.
