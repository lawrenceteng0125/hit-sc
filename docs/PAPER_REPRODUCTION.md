# Paper-reproduction workflow

The code package separates a portable model implementation from data access and
paper-specific execution. A manuscript claim is reproducible only when all
items below are archived together.

## 1. Prepare local inputs

1. Obtain each source dataset under its own data-use terms.
2. Run the approved cohort-specific preprocessing workflow and record the
   provenance described below.
3. Copy `configs/datasets.six_benchmark.example.json` to
   `configs/datasets.local.json` and replace only local paths and verified
   column names.
4. Confirm the input and metadata contract for every cohort before training.

### Input and metadata contract

HIT consumes an already processed `.h5ad` file. The public release does not
silently re-normalize, re-annotate, or recompute cohort labels, because these
are dataset-specific scientific decisions. The selected dataset-registry entry
must name `.obs` columns for the patient/sample, grouped split unit, phenotype,
outer fold, and cell population. `adata.X` must be a non-empty
cell-by-feature expression matrix, and `adata.var_names` must contain the
identifiers used for feature construction.

For each cohort, create a non-versioned `data/<cohort>/PROVENANCE.md` or an
equivalent archival record containing:

1. Source accession, release date, download URL, license/data-use terms, and
   checksum of the downloaded artifact.
2. Cell and patient inclusion/exclusion criteria; the phenotype mapping;
   handling of missing labels and repeated samples.
3. The layer selected for `adata.X`, normalization and transformation,
   gene-identifier convention, duplicate-gene handling, and feature filtering.
4. Cell-annotation source/version and the mapping used when labels are
   harmonized.
5. The patient-grouped outer-fold assignment rule and random seed.

### Processing boundary

HIT performs fold-local feature construction: standardization, HVG/regulon
selection, state construction, and any feature collapse are fitted on outer
training cells only. Upstream QC, normalization, batch correction, cell-type
annotation, and cohort label harmonization are not inferred by the package.
They must be supplied as a versioned preprocessing workflow before a paper
profile is declared reproducible. Input-field compatibility does not establish
biological equivalence with the authors' processed datasets.

## 2. Execute fixed experiment profiles

The released result definitions are deliberately versioned separately:

- `configs/paper/within_dataset_primary_profile.json` — the six-dataset
  primary Hybrid HIT result (Raw-HVG512 `source_zscore` state branch);
- `configs/paper/covid3_loco_rank_bacc_final_candidate_profile.json` — the
  canonical COVID-19 external-cohort result, using rank-normalized calibration
  selected by source-only maximin balanced accuracy.

These are recovered scientific specifications. They do not promise a bitwise
recreation without the archived input versions, fold assignments and protected
frozen branch predictions.

`scripts/reproducibility/fuse_paper_profiles.py` implements the recovered
probability-fusion contracts after branch training: `within` selects each
outer-fold alpha from the other four folds only; `loco` performs bidirectional
source-only policy selection for every held-out cohort. It consumes only fresh
branch predictions and writes a new output directory; it must never be pointed
at a locked result directory.

In both profiles, `alpha_cell` always denotes the regulon-cell-branch
probability weight:
`p_final = alpha_cell * p_regulon_cell + (1 - alpha_cell) * p_raw_hvg_state`.
For COVID3 LOCO, the same convention applies when selecting alpha, evaluating
source-only calibration candidates, and fusing the held-out cohort. Historical
outer-policy records are audit references only; a fresh run must re-estimate
all source-only choices rather than reuse them.

The canonical COVID-19 external-cohort profile keeps alpha selection
source-composite based, while the rank-normalized calibration policy is chosen
by source-only maximin balanced accuracy. This targets the operating-point
metric without using held-out-cohort information. Fresh reruns must still
re-estimate every source-only choice from newly generated inputs.

For a COVID3 LOCO rerun, first use `scripts/data/build_loco_manifests.py` with
the three cohorts. It writes three outer manifests and the two source-only
inner validation manifests needed for each outer split. Then run
`scripts/run_paper_covid3_loco_primary.sh REGISTRY MANIFEST_PLAN OUTPUT_DIR`.
The launcher trains only the frozen regulon-cell and Raw-HVG512 `row_zscore`
branches. Run the `loco` fusion utility afterwards against the generated plan;
it selects alpha, normalization, and threshold without held-out-cohort labels.

Do not infer the primary performance or external-cohort arguments from a figure
or from unversioned command history; use the corresponding profile above.

## 3. Validate and archive outputs

For every experiment, archive:

- the local registry (with paths redacted if needed), data checksums, and the
  exact training and fusion commands;
- all five outer-fold patient prediction tables and their fold metrics;
- an aggregate metrics table, uncertainty method, and a comparison with the
  manuscript values using a predeclared numerical tolerance.

Keep all protected snapshots and locked source predictions outside this public
repository. If figure code is published, release it separately with only
redistributable table inputs.
