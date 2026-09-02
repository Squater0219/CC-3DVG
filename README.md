# CC-3DVG supplementary code

This anonymous repository implements CC-3DVG, a post-generation reasoning
framework operating on frozen 3D visual grounding predictions. It forms
overlap-connected consensus hypotheses, selects a hypothesis with the Cluster
Selection Module (CSM), and ranks its members with the Cluster Localization
Module (CLM). The frozen backbone is not updated.

The released setting is ScanRefer validation with single-stage PV-Ground,
256 predictions, hypothesis IoU threshold 0.8, minimum hypothesis size 2, and
seed 111.

## Environment

```bash
conda env create -f environment.yml
conda activate cc3dvg
```

The development environment used Python 3.12.13, PyTorch 2.6.0, CUDA 12.4,
and NumPy 2.4.4.
Use generic environment variables for all machine-dependent locations:

```bash
export PROJECT_ROOT="$(pwd)"
export ARTIFACT_ROOT="${PROJECT_ROOT}/artifacts"
```

## Artifacts

Licensed datasets and pretrained weights are not redistributed. Arrange the
released artifacts as follows:

```text
artifacts/
├── checkpoints/
│   └── cc3dvg_scanrefer_pv_single_seed111.pth
└── cache/
    ├── pv_single_scanrefer/validation/
    │   ├── manifest.json
    │   └── rank_00_val_batch_*.pth
    └── cc3dvg/
        ├── selector_val.pth
        └── localizer_val.pth
```

Check the layout:

```bash
bash scripts/prepare_data.sh
```

## Evaluation

```bash
bash scripts/evaluate_cc3dvg.sh --device cuda:0
```

or equivalently:

```bash
bash scripts/reproduce_main_results.sh --device cuda:0
```

For artifacts outside the repository:

```bash
bash scripts/evaluate_cc3dvg.sh \
  --artifact-root "${ARTIFACT_ROOT}" --device cuda:0
```

The evaluator validates the explicit experiment configuration, checkpoint
SHA-256, cache cardinalities, selector/localizer membership alignment, frozen
feature marker, sample ordering, and model parameter count. It then reports
Overall, Unique, and Multiple Acc@0.25/Acc@0.50, mIoU, and selected-cluster
oracle metrics. This package does not perform a separate numerical backbone
reproduction gate.

Outputs are written to `outputs/scanrefer_pv_single/` and are excluded from the
submission archive.

## Configuration

`configs/cc3dvg/scanrefer_pv_single.json` records the dataset, split, seed,
checkpoint hashes, prediction count, clustering parameters, architecture,
evaluation thresholds, cache paths, and routing behavior. Paths are relative
to this repository and can be redirected with `--artifact-root`.

## Troubleshooting

If evaluation stops, check the checkpoint hash, cache placement, 9,508-sample
ScanRefer validation ordering, 256-query setting, and whether selector and
localizer caches were built from the same hypotheses. Do not edit the expected
cache cardinalities to hide an artifact mismatch.

Before archiving, run:

```bash
python scripts/audit_anonymity.py
```

Only this directory is intended for the anonymous archive. Local datasets,
weights, caches, generated predictions, development experiments, and Git
history must not be included.

