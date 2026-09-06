# HIT model card

## Intended use

HIT is a research implementation for patient-level phenotype prediction from
preprocessed scRNA-seq cohorts. It is intended for retrospective method
evaluation and hypothesis generation, including held-out model-sensitivity
analysis of cells, cell populations, regulons, and HVG features.

## Out of scope

HIT is not validated for diagnosis, prognosis, treatment selection, or any
clinical decision. The probability-drop analyses are neither experimental
perturbations nor causal effect estimates.

## Inputs and outputs

Inputs are preprocessed AnnData files with patient/sample, grouped split,
phenotype, fold, and cell-population metadata. The model outputs patient-level
phenotype probabilities and fold-level prediction/metric files. See
`docs/PAPER_REPRODUCTION.md` for the input contract and experiment workflow.

## Known limitations

- Performance can change under cohort shift, population composition change,
  laboratory protocol differences, and cell annotation mismatch.
- DoRothEA-backed regulon features depend on resource version and gene-ID
  overlap; the network cache must be archived with a paper run.
- Within-dataset folds do not establish external transportability.
- XAI scores depend on the trained model, held-out crop construction, and the
  selected attenuation baseline. They should be assessed with random controls,
  outer-fold uncertainty, and independent biological evidence.

## Responsible use

Use patient-grouped splitting, predeclare all model-selection and feature-set
rules, retain provenance manifests, and seek domain review before interpreting
any molecular or cellular finding as biologically actionable.
