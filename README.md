# HIT: An Interpretable Dual-Branch Framework for Sample-Level Phenotype Prediction from Single-Cell Transcriptomic Data

HIT stands for Hierarchical, Interpretable, and Trustworthy. This repository is
the code-only paper implementation of HIT. It predicts sample-level phenotypes
from preprocessed single-cell RNA-seq data by combining a regulon-cell branch
with a gene-state branch through probability-level fusion.

No source data, participant metadata, checkpoints, locked predictions, figure
panels, or manuscript outputs are included. Configure local data paths only in
`configs/datasets.local.json`, which is ignored by Git.

## License

HIT is released under the [MIT License](LICENSE).

This is a code release, not a clinical decision-support product. The model must
not be used to make clinical decisions without independent validation and the
appropriate regulatory review.

## Installation

For a standard Python installation, use Python 3.10+ and install a PyTorch
build appropriate for your system:

```bash
git clone <repository-url>
cd hit-sc
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

The tested Linux GPU environment is also provided for Conda users:

```bash
conda env create -f environment.yml
conda activate hit-sc
pip install -e .
```

Copy `configs/datasets.six_benchmark.example.json` to
`configs/datasets.local.json`, replace the placeholder paths, and keep that
local file out of version control. Its field names are the exact ones used by
the paper profiles, while all paths remain portable placeholders.

## Configure data and run the model

```bash
hit-train --dataset-registry configs/datasets.local.json --dataset Ren_2021 \
  --celltype-column celltype --output-dir outputs/ren_example
```

For leave-one-cohort-out evaluation, create manifests using
`scripts/data/build_loco_manifests.py`, then pass the resulting JSON with
`--external-manifest`. The manifest records train/test cohorts and label maps;
the referenced cohort files remain local.

The released paper profiles record the six-cohort within-cohort benchmark and
the canonical COVID-19 external-cohort result. They distinguish an executable
fresh run from an audit of the protected historical result, particularly where
a reported row was formed by outer-fold-safe fusion of frozen branch outputs.
For both profiles, `alpha_cell` is the regulon-cell-branch probability weight
in `p_final = alpha_cell * p_regulon_cell + (1 - alpha_cell) *
p_raw_hvg_state`; see [the paper-reproduction workflow](docs/PAPER_REPRODUCTION.md)
for the source-only external-cohort selection contract.

See [docs/PAPER_REPRODUCTION.md](docs/PAPER_REPRODUCTION.md) for the required
input, preprocessing, and experiment-level contracts.

## Repository layout

```text
src/hit_mainline/       model, feature construction, and training
src/hit_paper/train.py  command-line training pipeline
scripts/                primary-protocol launchers, LOCO manifest construction, and fusion
configs/                non-sensitive paper templates and profiles
docs/                   paper-reproduction and model-use documentation
```

The input, preprocessing, and experiment contracts are documented in
[docs/PAPER_REPRODUCTION.md](docs/PAPER_REPRODUCTION.md); intended use and
limitations are documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Reproducibility scope

All random seeds, outer-fold assignments, input registry, training command,
software environment, and data-access versions should be archived with a run.
Add the final manuscript citation and dataset accession citations before public
release.

Before creating a public GitHub release, confirm institutional license approval,
the final author list, and dataset-specific accessions/checksums.
