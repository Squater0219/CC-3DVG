<div align="center">

# CC-3DVG

### Prediction Consensus Reasoning for 3D Visual Grounding

**Minjung Gong · Yejun Jung · Dongyun Kim · Jinsun Park**

**Accepted at the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) 2027**

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](environment.yml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](environment.yml)
[![Task](https://img.shields.io/badge/Task-3D%20Visual%20Grounding-6f42c1.svg)](#overview)
[![Dataset](https://img.shields.io/badge/Dataset-ScanRefer-2ea44f.svg)](#released-results)
[![Conference](https://img.shields.io/badge/WACV-2027-8a2be2.svg)](https://wacv.thecvf.com/Conferences/2027/AcceptedPapers)
[![Checkpoint](https://img.shields.io/badge/Checkpoint-Google%20Drive-4285F4.svg)](https://drive.google.com/file/d/1YuDBYRLS66MhoUTp73teY3ieI-U99U0d/view?usp=sharing)

*A lightweight post-generation framework that turns redundant predictions from
a frozen 3D visual grounding model into structured consensus evidence.*

</div>

---

## Overview

Modern 3D visual grounding models produce a population of highly overlapping
box predictions, but standard inference discards this population and returns a
single highest-scoring box. **CC-3DVG** treats prediction multiplicity as a
useful signal instead. It groups mutually supporting predictions into spatial
hypotheses, reasons across those hypotheses using language, and then identifies
the most reliable member within the selected group.

CC-3DVG is designed as a plug-and-play module over frozen grounding outputs:

- **Backbone-agnostic reasoning:** the 3DVG backbone remains frozen.
- **Population-aware selection:** overlapping predictions form consensus
  hypotheses rather than being suppressed independently.
- **Language-conditioned comparison:** the Cluster Selection Module compares
  hypothesis populations through frozen text features.
- **Fine-grained localization:** the Cluster Localization Module ranks members
  only inside the selected hypothesis.
- **Small trainable footprint:** CSM and CLM add **1,159,620 parameters**.

```mermaid
flowchart LR
    A[Frozen 3DVG Backbone] --> B[Prediction Population<br/>boxes · scores · query features]
    B --> C[IoU Graph Grouping<br/>tau = 0.8 · min size = 2]
    C --> D[Consensus Hypotheses]
    T[Frozen Text Tokens] --> E[Cluster Selection Module]
    D --> E
    E --> F[Selected Hypothesis]
    F --> G[Cluster Localization Module]
    G --> H[Final Grounded Box]
```

## Method at a Glance

### 1. Consensus hypothesis formation

Given the frozen backbone predictions, CC-3DVG creates an undirected graph in
which two boxes are connected when their axis-aligned 3D IoU is at least
`0.8`. Connected components with at least two members are retained as
consensus hypotheses. The released ScanRefer setting uses all `256` backbone
predictions without changing their ordering.

### 2. Cluster Selection Module (CSM)

For each hypothesis, CSM combines four complementary descriptions:

| Branch | Input | Role |
|---|---|---|
| Query | Mean-pooled 288-D query features | Semantic prediction content |
| Score | Mean grounding score | Backbone confidence |
| Geometry | Mean 8-corner box representation | Spatial extent and location |
| Population | 9-D consensus statistics | Size, score distribution, and overlap |

The four branches are projected into a shared 192-D space. Hypothesis tokens
cross-attend to frozen text tokens and are compared with a one-layer
inter-hypothesis Transformer. A scalar head produces the final hypothesis
logits.

### 3. Cluster Localization Module (CLM)

CLM operates only on members of the CSM-selected hypothesis. Each member is
represented by its normalized 288-D frozen query and a standardized 12-D
descriptor containing score, box geometry, intra-hypothesis agreement, medoid
support, and center/size consistency. A compact MLP ranks the members and
returns the final grounded box.

### 4. Isolated-gradient training

CSM and CLM are optimized jointly in time but with isolated gradients. CSM is
supervised by the highest-quality hypothesis, while CLM receives soft-IoU and
pairwise ranking supervision on the detached hard-routed hypothesis. Neither
loss updates the frozen grounding backbone.

## Released Results

The released checkpoint corresponds to **ScanRefer validation**, single-stage
PV-Ground, `N=256`, `tau=0.8`, minimum hypothesis size `2`, and seed `111`.

| Method | Overall Acc@0.25 | Overall Acc@0.50 | mIoU |
|---|---:|---:|---:|
| Frozen PV-Ground | 59.024 | 47.592 | — |
| **PV-Ground + CC-3DVG** | **60.002** | **48.948** | **40.436** |

| Subset | Acc@0.25 | Acc@0.50 |
|---|---:|---:|
| Unique | 87.949 | 75.264 |
| Multiple | 55.100 | 44.332 |
| Selected-cluster oracle | 60.970 | 53.765 |

All table values are displayed on a
`0–100` scale. The machine-readable reference values are stored in
[`configs/reference_metrics.json`](configs/reference_metrics.json).

## Quick Start

### 1. Create the environment

```bash
conda env create -f environment.yml
conda activate cc3dvg
```

The development environment used Python 3.12.13, PyTorch 2.6.0, CUDA 12.4,
and NumPy 2.4.4.

### 2. Define machine-dependent paths

No local filesystem path is hard-coded. Use generic environment variables:

```bash
export PROJECT_ROOT="$(pwd)"
export ARTIFACT_ROOT="${PROJECT_ROOT}/artifacts"
```

### 3. Prepare released artifacts

Download the released **ScanRefer / PV-Ground Single / seed 111 CC-3DVG
checkpoint** from [Google Drive](https://drive.google.com/file/d/1YuDBYRLS66MhoUTp73teY3ieI-U99U0d/view?usp=sharing).
Dataset files and frozen backbone feature caches are not redistributed. Place
the downloaded checkpoint and frozen feature caches under:

```text
${ARTIFACT_ROOT}/
├── checkpoints/
│   └── cc3dvg_scanrefer_pv_single_seed111.pth
└── cache/
    ├── pv_single_scanrefer/
    │   └── validation/
    │       ├── manifest.json
    │       └── rank_00_val_batch_*.pth
    └── cc3dvg/
        ├── selector_val.pth
        └── localizer_val.pth
```

Validate the artifact layout:

```bash
ARTIFACT_ROOT="${ARTIFACT_ROOT}" bash scripts/prepare_data.sh
```

### 4. Evaluate CC-3DVG

```bash
bash scripts/reproduce_main_results.sh \
  --artifact-root "${ARTIFACT_ROOT}" \
  --device cuda:0
```

The shorter equivalent command is:

```bash
bash scripts/evaluate_cc3dvg.sh \
  --artifact-root "${ARTIFACT_ROOT}" \
  --device cuda:0
```

Expected console output:

```text
[CC-3DVG Evaluation]
Acc@0.25: 0.600021
Acc@0.50: 0.489483
mIoU: 0.404364
Cluster Oracle @0.25/@0.50: 0.609697 / 0.537652
Unique @0.25/@0.50: 0.879493 / 0.752643
Multiple @0.25/@0.50: 0.550995 / 0.443318
```

Predictions and metrics are written to
`${PROJECT_ROOT}/outputs/scanrefer_pv_single/`.

## Evaluation Integrity Checks

The public entry point performs structural artifact validation before
evaluation:

- CC-3DVG checkpoint SHA-256;
- expected `9,508` validation samples;
- expected `82,953` hypotheses and `811,105` members;
- selector/localizer member-offset alignment;
- frozen and detached upstream-feature marker;
- original validation ordering; and
- exact model parameter count.

This release intentionally does not perform a separate numerical backbone
reproduction gate.

## Repository Structure

```text
.
├── cc3dvg/
│   ├── core.py                 # cache loading and batch construction
│   ├── evaluate.py             # public evaluation entry point
│   └── model.py                # exact CSM and CLM inference architecture
├── configs/
│   ├── cc3dvg/
│   │   └── scanrefer_pv_single.json
│   └── reference_metrics.json
├── scripts/
│   ├── audit_release.py
│   ├── evaluate_cc3dvg.sh
│   ├── prepare_data.sh
│   └── reproduce_main_results.sh
├── environment.yml
└── README.md
```

## Configuration

[`configs/cc3dvg/scanrefer_pv_single.json`](configs/cc3dvg/scanrefer_pv_single.json)
explicitly records the dataset, split, seed, prediction count, clustering
parameters, architecture dimensions, evaluation thresholds, checkpoint hashes,
cache paths, and routing behavior. All paths are repository-relative and can be
redirected with `--artifact-root`.

## Troubleshooting

If evaluation stops before producing metrics, verify:

1. the released checkpoint has not been renamed or modified;
2. the feature cache contains all 9,508 ScanRefer validation samples;
3. the frozen backbone cache uses 256 predictions per expression;
4. selector and localizer caches were formed from identical hypotheses; and
5. the installed PyTorch/CUDA versions match the compiled environment.

Do not modify the expected cache cardinalities to bypass an artifact mismatch.

## Citation

If you find CC-3DVG useful in your research, please cite our WACV 2027 paper:

```bibtex
@inproceedings{gong2027cc3dvg,
  title     = {{CC-3DVG}: Prediction Consensus Reasoning for 3D Visual Grounding},
  author    = {Gong, Minjung and Jung, Yejun and Kim, Dongyun and Park, Jinsun},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year      = {2027}
}
```

Before creating a release archive, run `python scripts/audit_release.py` to
check for machine-local paths, private addresses, and development artifacts.

## Acknowledgements

This implementation builds on the standard ScanRefer evaluation protocol and
the frozen PV-Ground prediction interface. We thank the authors of the public
3D visual grounding and 3D detection codebases that enabled this work.
