# Models

Each model has its own self-contained folder with the notebook, checkpoints, and evaluation artifacts.
Shared data code stays in `src/` (`config.py`, `00_audit.py`, `01_make_splits.py`, `dataset.py`).
Data-level artifacts (audit, splits, dataset index) stay in `outputs/`.

## Layout

```
models/
├── README.md
└── unet_baseline/
    ├── unet_baseline.ipynb     # full pipeline: data -> U-Net -> loss -> train -> evaluate -> visualize
    ├── checkpoints/            # best_model.pt, last_model.pt, history.json (gitignored *.pt)
    └── evaluation/             # summary.md, metrics.csv, per_sample.csv, samples.png, training_curves.png
```

## Running the notebook

From the project root:

```powershell
python -m nbconvert --to notebook --execute --inplace "models\unet_baseline\unet_baseline.ipynb"
```

Or open it in Jupyter and run all cells. Hyperparameters can be overridden with environment
variables (defaults are the verified 20-epoch baseline):

- `EBHI_EPOCHS` (default `20`)
- `EBHI_BATCH_SIZE` (default `4`)
- `EBHI_LR` (default `1e-3`)
- `EBHI_RUN_DIR` (default `models/unet_baseline`; useful for isolated test runs)

## Baseline results (20 epochs, best checkpoint)

| Subset | N | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| all | 446 | 0.9392 | 0.8900 | 0.9257 | 0.9594 |
| excluding full masks | 436 | 0.9401 | 0.8913 | 0.9240 | 0.9623 |

Full masks (`is_full_mask`, 10 samples in test, all Adenocarcinoma) have ground truth covering
more than 99% of pixels and are reported separately.

## Adding a new model

1. Create `models/<model_name>/` with `<model_name>.ipynb`, `checkpoints/`, and `evaluation/`.
2. Keep `src/` data pipeline and the split manifests in `outputs/splits/` unchanged so results
   are directly comparable.
3. Use the same evaluation protocol (all samples and excluding full masks).
