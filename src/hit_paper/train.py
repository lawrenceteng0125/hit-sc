#!/usr/bin/env python3
"""HIT dual-branch training pipeline.

Implements:
- decoupler ULM regulon scoring on patient-by-celltype expression profiles
- shared expression-state tokens learned from training-fold cell profiles
- separate regulon-cell and gene-state branch encoders
- masked attention pooling to patient embedding
- 5-fold evaluation based on obs['fold_id']
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from hit_mainline.arg_utils import (
    parse_csv_bool_list,
    parse_csv_float_list,
    parse_csv_int_list,
    parse_csv_str_list,
)
from hit_mainline.config import (
    CellBranchDatasetArrays,
    DatasetConfig,
    PreparedFoldArrays,
    StateSelectionCandidate,
    load_dataset_registry,
)
from hit_mainline.io_utils import (
    build_cell_level_data,
    build_cell_level_data_from_parts,
    clean_obs_value,
    coerce_sparse_matrix,
    get_obs_columns_h5,
    load_minimal_h5ad_parts,
    load_scgpt_state_matrix,
    majority_vote,
    resolve_celltype_column,
)
from hit_mainline.branch_hparams import (
    get_effective_cell_branch_hparams,
    get_effective_state_hparams,
    get_effective_state_split_bins,
)
from hit_mainline.metrics_utils import (
    aggregate_group_predictions,
    apply_temperature_to_probs,
    build_prediction_dataframe_from_probs,
    compute_metrics_from_probs,
    early_stop_score,
    fit_temperature_from_probs,
    select_best_prob_fusion_alpha,
)
from hit_mainline.cell_branch_utils import (
    PatientTensorDataset,
    align_grouped_prediction_matrices,
    build_cell_branch_dataset,
    build_global_cell_token_meta,
    build_patient_tensors,
    build_single_token_patient_matrix,
    group_cell_branch_dataset_by_patient,
    sample_cell_branch_crop_rows,
    sample_rows_with_optional_replacement,
    subset_cell_branch_dataset_by_groups,
)
from hit_mainline.cell_branch_train_utils import (
    fit_cell_branch_model_impl,
    select_cell_branch_fusion_with_inner_cv_impl,
)
from hit_mainline.cell_branch_late_fusion_utils import (
    run_cell_branch_late_fusion_impl,
)
from hit_mainline.cell_branch_prepare_utils import (
    prepare_cell_branch_fold_datasets,
)
from hit_mainline.augment_utils import (
    apply_cell_branch_crop_mixup,
    apply_patient_token_mixup,
    build_label_aware_permutation,
    build_token_dropout_view,
    classification_loss,
    generate_patient_token_mixup_augmented_samples,
    mix_patient_token_tensors,
    mix_single_token_vectors,
    prediction_consistency_loss,
    sample_masked_cell_positions,
)
from hit_mainline.regulon_utils import (
    build_cell_level_raw_hvg_features,
    build_cell_level_regulon_features,
    build_stat_enhanced_raw_hvg_features,
    build_stat_enhanced_regulon_features,
    load_dorothea_network_cached,
)
from hit_mainline.selection_utils import (
    build_state_selection_candidates,
    resolve_selection_metric,
    stable_state_candidate_seed_offset,
)
from hit_mainline.patient_celltype_aggregation_utils import (
    aggregate_pseudobulk_from_cells,
    build_test_multicrop_pseudobulk,
    build_train_resampled_pseudobulk,
    filter_pseudobulk_by_min_cells,
    transform_variance_expr,
)
from hit_mainline.state_utils import (
    apply_state_feature_count_shrinkage,
    compute_gene_state_cell_weights,
    state_feature_columns,
)
from hit_mainline.train_utils import (
    build_grouped_inner_cv_splits,
    build_optimizer_for_model,
    cleanup_after_fold,
    split_grouped_train_val,
)
from hit_mainline.training_eval_utils import (
    collect_grouped_loader_predictions,
    collect_loader_predictions,
    evaluate_model,
    prepare_training_arrays,
)
from hit_mainline.shared_state_tokenization_utils import (
    apply_shared_state_tokenization,
    apply_shared_prototype_labels,
    compute_shared_prototype_cell_features,
    fit_shared_prototype_model,
)
from hit_mainline.gene_state_feature_utils import (
    apply_prototype_split_celltypes,
    apply_state_signal_weights,
    apply_state_split_celltypes,
    build_state_signal_celltype_weights,
    compute_celltype_prototype_cell_features,
    compute_state_signal_celltype_stats,
    fit_celltype_prototype_models,
    select_state_split_celltypes,
)


class GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.scale * grad_output, None


def gradient_reverse(x: torch.Tensor, scale: float) -> torch.Tensor:
    return GradientReverse.apply(x, float(scale))


def cohort_labels_from_groups(groups: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    names = []
    for group in np.asarray(groups, dtype=object):
        text = str(group)
        names.append(text.split("::", 1)[0] if "::" in text else text)
    unique = {name: idx for idx, name in enumerate(sorted(set(names)))}
    labels = np.asarray([unique[name] for name in names], dtype=np.int64)
    return labels, unique


class PatientTensorDomainDataset(Dataset):
    def __init__(self, base: PatientTensorDataset, domain_y: np.ndarray):
        if len(base) != int(domain_y.shape[0]):
            raise ValueError("Domain labels must align with the patient tensor dataset.")
        self.base = base
        self.domain_y = torch.from_numpy(domain_y.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        return (*self.base[idx], self.domain_y[idx])


def make_source_domain_balanced_sampler(
    domain_y: np.ndarray | None,
    seed: int,
) -> WeightedRandomSampler | None:
    if domain_y is None:
        return None
    domain_y = np.asarray(domain_y, dtype=np.int64)
    if domain_y.shape[0] == 0:
        return None
    valid = domain_y >= 0
    valid_domains = domain_y[valid]
    if len(np.unique(valid_domains)) <= 1:
        return None
    counts = np.bincount(valid_domains)
    weights = np.zeros(domain_y.shape[0], dtype=np.float64)
    valid_weights = 1.0 / np.maximum(counts[valid_domains], 1)
    weights[valid] = valid_weights
    if np.any(~valid):
        weights[~valid] = float(valid_weights.mean()) if valid_weights.size else 1.0
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=int(domain_y.shape[0]),
        replacement=True,
        generator=generator,
    )


def source_domain_balanced_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    domain_y: torch.Tensor | None,
    class_weights: torch.Tensor | None,
    label_smoothing: float = 0.0,
    balance_weight: float = 1.0,
) -> torch.Tensor:
    normal_loss = classification_loss(
        logits,
        target,
        class_weights,
        label_smoothing=label_smoothing,
    )
    balance_weight = float(np.clip(balance_weight, 0.0, 1.0))
    if balance_weight <= 0.0:
        return normal_loss
    if domain_y is None:
        return normal_loss
    domain_y = domain_y.to(device=logits.device, dtype=torch.long)
    valid_domain = domain_y >= 0
    if not bool(valid_domain.any()):
        return normal_loss

    if not (target.dtype in (torch.int32, torch.int64, torch.long) and target.ndim == 1):
        return normal_loss
    per_sample = F.cross_entropy(
        logits,
        target.to(device=logits.device, dtype=torch.long),
        weight=class_weights,
        label_smoothing=float(max(0.0, label_smoothing)),
        reduction="none",
    )

    domain_losses = []
    for domain in torch.unique(domain_y[valid_domain]):
        keep = valid_domain & (domain_y == domain)
        if bool(keep.any()):
            domain_losses.append(per_sample[keep].mean())
    if not domain_losses:
        domain_balanced_loss = per_sample.mean()
    else:
        domain_balanced_loss = torch.stack(domain_losses).mean()
    return (1.0 - balance_weight) * normal_loss + balance_weight * domain_balanced_loss


def source_domain_vrex_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    domain_y: torch.Tensor | None,
    class_weights: torch.Tensor | None,
    label_smoothing: float = 0.0,
    penalty_weight: float = 0.0,
) -> torch.Tensor:
    normal_loss = classification_loss(
        logits,
        target,
        class_weights,
        label_smoothing=label_smoothing,
    )
    penalty_weight = float(max(0.0, penalty_weight))
    if penalty_weight <= 0.0 or domain_y is None:
        return normal_loss
    if not (target.dtype in (torch.int32, torch.int64, torch.long) and target.ndim == 1):
        return normal_loss

    domain_y = domain_y.to(device=logits.device, dtype=torch.long)
    valid_domain = domain_y >= 0
    if not bool(valid_domain.any()):
        return normal_loss
    per_sample = F.cross_entropy(
        logits,
        target.to(device=logits.device, dtype=torch.long),
        weight=class_weights,
        label_smoothing=float(max(0.0, label_smoothing)),
        reduction="none",
    )
    domain_losses = []
    for domain in torch.unique(domain_y[valid_domain]):
        keep = valid_domain & (domain_y == domain)
        if bool(keep.any()):
            domain_losses.append(per_sample[keep].mean())
    if len(domain_losses) <= 1:
        return normal_loss
    stacked = torch.stack(domain_losses)
    return normal_loss + penalty_weight * torch.var(stacked, unbiased=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _first_gene_index(genes: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    for idx, gene in enumerate(np.asarray(genes, dtype=object)):
        out.setdefault(str(gene), int(idx))
    return out


def _align_sparse_to_genes(
    x_sparse: sp.csr_matrix,
    source_genes: np.ndarray,
    selected_genes: Sequence[str],
) -> sp.csr_matrix:
    source_lookup = _first_gene_index(source_genes)
    src_idx: list[int] = []
    dst_idx: list[int] = []
    for out_col, gene in enumerate(selected_genes):
        src_col = source_lookup.get(str(gene))
        if src_col is not None:
            src_idx.append(int(src_col))
            dst_idx.append(int(out_col))
    if not src_idx:
        return sp.csr_matrix((x_sparse.shape[0], len(selected_genes)), dtype=np.float32)
    sub = x_sparse[:, np.asarray(src_idx, dtype=np.int64)].tocoo(copy=False)
    mapped_cols = np.asarray(dst_idx, dtype=np.int64)[sub.col]
    return sp.csr_matrix(
        (sub.data.astype(np.float32, copy=False), (sub.row, mapped_cols)),
        shape=(x_sparse.shape[0], len(selected_genes)),
    )


def load_external_manifest_parts(
    manifest_path: str,
    args: argparse.Namespace,
) -> tuple[sp.csr_matrix, pd.DataFrame, np.ndarray, pd.Series, pd.Series, np.ndarray, str, int, np.ndarray]:
    manifest = json.loads(Path(manifest_path).read_text())
    cohorts = manifest["cohorts"]
    train_cohorts = set(map(str, manifest["train_cohorts"]))
    test_cohorts = set(map(str, manifest["test_cohorts"]))
    label_map = {str(k): str(v) for k, v in manifest["label_map"].items()}
    exclude_labels = set(map(str, manifest.get("exclude_labels", [])))
    selected_labels = set(map(str, manifest.get("labels", [])))
    celltype_fallback = str(manifest.get("celltype_fallback", "unknown"))

    cohort_parts = []
    train_gene_sets = []
    n_obs_total = 0
    for cohort in cohorts:
        cohort_name = str(cohort["name"])
        path = str(cohort["path"])
        instance_col = str(cohort["instance_col"])
        split_group_col = str(cohort["split_group_col"])
        label_col = str(cohort["label_col"])
        celltype_col = str(cohort.get("celltype_col", ""))
        obs_columns = get_obs_columns_h5(path)
        obs_cols = [instance_col, split_group_col, label_col]
        if celltype_col and celltype_col in obs_columns:
            obs_cols.append(celltype_col)
        x_sparse, obs_df, genes = load_minimal_h5ad_parts(path, obs_cols=obs_cols)
        n_obs_total += int(x_sparse.shape[0])
        if cohort_name in train_cohorts:
            train_gene_sets.append(set(map(str, genes)))
        cohort_parts.append((cohort_name, cohort, x_sparse, obs_df, genes, celltype_col if celltype_col in obs_df.columns else ""))

    if not train_gene_sets:
        raise ValueError(f"No training cohorts defined in external manifest: {manifest_path}")
    selected_genes = sorted(set.intersection(*train_gene_sets))
    if not selected_genes:
        raise ValueError(f"Empty training-cohort gene intersection in manifest: {manifest_path}")

    x_parts = []
    obs_parts = []
    valid_parts = []
    offset = 0
    for cohort_name, cohort, x_sparse, obs_df, genes, celltype_col in cohort_parts:
        instance_col = str(cohort["instance_col"])
        split_group_col = str(cohort["split_group_col"])
        label_col = str(cohort["label_col"])
        raw_label = obs_df[label_col].map(clean_obs_value).astype(object)
        mapped_label = raw_label.map(lambda x: label_map.get(str(x)) if x is not None else None)
        keep = mapped_label.notna()
        if exclude_labels:
            keep &= ~raw_label.astype(str).isin(exclude_labels)
        if selected_labels:
            keep &= mapped_label.astype(str).isin(selected_labels)
        keep_idx = np.flatnonzero(keep.to_numpy())
        if keep_idx.shape[0] == 0:
            offset += int(x_sparse.shape[0])
            continue
        per_patient_cap = int(getattr(args, "external_max_cells_per_patient", 0))
        if per_patient_cap > 0:
            kept_obs = obs_df.iloc[keep_idx]
            kept_instances = kept_obs[instance_col].map(clean_obs_value).astype(str).to_numpy(dtype=object)
            rng = np.random.default_rng(int(args.seed) + sum(ord(ch) for ch in cohort_name))
            capped_local = []
            for patient in sorted(set(map(str, kept_instances))):
                patient_rows = np.flatnonzero(kept_instances.astype(str) == patient)
                if patient_rows.shape[0] > per_patient_cap:
                    patient_rows = np.sort(rng.choice(patient_rows, size=per_patient_cap, replace=False))
                capped_local.append(patient_rows)
            if capped_local:
                keep_idx = keep_idx[np.concatenate(capped_local).astype(np.int64, copy=False)]
        x_sel = _align_sparse_to_genes(x_sparse[keep_idx], genes, selected_genes)
        obs_sel = pd.DataFrame(
            {
                "external_instance": [
                    f"{cohort_name}::{clean_obs_value(v)}" for v in obs_df.iloc[keep_idx][instance_col]
                ],
                "external_split_group": [
                    f"{cohort_name}::{clean_obs_value(v)}" for v in obs_df.iloc[keep_idx][split_group_col]
                ],
                "external_label": mapped_label.iloc[keep_idx].astype(str).to_numpy(dtype=object),
                "external_fold": 0 if cohort_name in test_cohorts else 1,
                "external_celltype": (
                    obs_df.iloc[keep_idx][celltype_col].map(clean_obs_value).fillna(celltype_fallback).astype(str).to_numpy(dtype=object)
                    if celltype_col
                    else np.full(keep_idx.shape[0], celltype_fallback, dtype=object)
                ),
                "external_cohort": np.full(keep_idx.shape[0], cohort_name, dtype=object),
            }
        )
        x_parts.append(x_sel)
        obs_parts.append(obs_sel)
        valid_parts.append(offset + keep_idx)
        offset += int(x_sparse.shape[0])

    if not x_parts:
        raise ValueError(f"No cells remained after external manifest label mapping: {manifest_path}")
    x_all = sp.vstack(x_parts, format="csr")
    obs_all = pd.concat(obs_parts, ignore_index=True)
    valid_idx = np.concatenate(valid_parts).astype(np.int64, copy=False)
    if int(args.max_cells) > 0 and x_all.shape[0] > int(args.max_cells):
        rng = np.random.default_rng(int(args.seed))
        idx = np.sort(rng.choice(x_all.shape[0], size=int(args.max_cells), replace=False))
        x_all = x_all[idx]
        obs_all = obs_all.iloc[idx].reset_index(drop=True)
        valid_idx = valid_idx[idx]
        print(f"Subsampled external manifest to {x_all.shape[0]} cells for smoke/debug.")

    cfg = DatasetConfig(
        name=str(manifest["dataset_name"]),
        path=str(manifest_path),
        instance_col="external_instance",
        split_group_col="external_split_group",
        label_col="external_label",
        fold_col="external_fold",
        celltype_col="external_celltype",
    )
    cell_expr, cell_meta, genes, patient_label, patient_fold, local_valid_idx = build_cell_level_data_from_parts(
        x_all,
        obs_all,
        np.asarray(selected_genes, dtype=object),
        cfg,
        celltype_col="external_celltype",
    )
    return (
        cell_expr,
        cell_meta,
        genes,
        patient_label,
        patient_fold,
        valid_idx[local_valid_idx],
        "external_celltype",
        n_obs_total,
        np.asarray([f"external::{i}" for i in range(n_obs_total)], dtype=object),
    )


def _select_top_variable_genes(x_cells: sp.csr_matrix | np.ndarray, top_k: int) -> np.ndarray:
    n_genes = x_cells.shape[1]
    if n_genes == 0:
        return np.zeros((0,), dtype=np.int64)
    top_k = max(1, min(int(top_k), int(n_genes)))
    if sp.issparse(x_cells):
        mean = np.asarray(x_cells.mean(axis=0)).ravel().astype(np.float32)
        sq = x_cells.copy().tocsr().astype(np.float32)
        if sq.nnz:
            sq.data **= 2
        mean_sq = np.asarray(sq.mean(axis=0)).ravel().astype(np.float32)
    else:
        arr = np.asarray(x_cells, dtype=np.float32)
        mean = arr.mean(axis=0).astype(np.float32, copy=False)
        mean_sq = np.square(arr, dtype=np.float32).mean(axis=0).astype(np.float32, copy=False)
    var = np.maximum(mean_sq - mean ** 2, 0.0)
    if top_k >= n_genes:
        return np.argsort(var)[::-1].astype(np.int64, copy=False)
    idx = np.argpartition(var, -top_k)[-top_k:]
    idx = idx[np.argsort(var[idx])[::-1]]
    return idx.astype(np.int64, copy=False)


def label_separation_score(values: np.ndarray, labels: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels, dtype=object).reshape(-1)
    if values.shape[0] != labels.shape[0] or values.shape[0] < 2:
        return 0.0

    unique = np.unique(labels)
    if unique.shape[0] < 2:
        return 0.0

    overall = float(values.mean())
    ss_between = 0.0
    ss_within = 0.0
    for lab in unique:
        mask = labels == lab
        if not np.any(mask):
            continue
        group_vals = values[mask]
        group_mean = float(group_vals.mean())
        ss_between += float(group_vals.shape[0]) * (group_mean - overall) ** 2
        ss_within += float(np.square(group_vals - group_mean, dtype=np.float32).sum())
    if ss_between <= 0.0:
        return 0.0
    return float(ss_between / max(ss_within, 1e-8))


def orient_state_scores_by_patient_label(
    scores: np.ndarray,
    patient_ids: np.ndarray,
    patient_label: pd.Series | None,
    high_quantile: float,
) -> tuple[np.ndarray, float]:
    if patient_label is None:
        return scores, 1.0

    label_lookup = {str(k): str(v) for k, v in patient_label.items()}
    patient_ids = np.asarray(patient_ids, dtype=object).reshape(-1)
    cell_labels = np.asarray([label_lookup.get(str(pid), "") for pid in patient_ids], dtype=object)
    valid = cell_labels != ""
    if int(np.unique(cell_labels[valid]).shape[0]) < 2:
        return scores, 1.0

    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    q = float(np.clip(high_quantile, 1e-6, 1.0 - 1e-6))
    pos_thr = float(np.quantile(scores, q))
    neg_thr = float(np.quantile(scores, 1.0 - q))

    patient_series = pd.Series(patient_ids[valid].astype(str), name="instance")
    label_series = pd.Series(cell_labels[valid].astype(str), name="label")
    pos_series = pd.Series((scores[valid] > pos_thr).astype(np.float32), name="state_high")
    neg_series = pd.Series((scores[valid] < neg_thr).astype(np.float32), name="state_high")

    pos_df = pd.concat((patient_series, label_series, pos_series), axis=1)
    neg_df = pd.concat((patient_series, label_series, neg_series), axis=1)
    pos_patient = pos_df.groupby("instance", observed=True).agg({"label": majority_vote, "state_high": "mean"})
    neg_patient = neg_df.groupby("instance", observed=True).agg({"label": majority_vote, "state_high": "mean"})

    pos_score = label_separation_score(
        pos_patient["state_high"].to_numpy(dtype=np.float32),
        pos_patient["label"].to_numpy(dtype=object),
    )
    neg_score = label_separation_score(
        neg_patient["state_high"].to_numpy(dtype=np.float32),
        neg_patient["label"].to_numpy(dtype=object),
    )
    if neg_score > pos_score + 1e-8:
        return -scores, -1.0
    return scores, 1.0


def fit_celltype_state_models(
    x_cells: sp.csr_matrix | np.ndarray,
    cell_df: pd.DataFrame,
    top_genes: int,
    min_cells: int,
    high_quantile: float,
    split_bins: int = 2,
    patient_label: pd.Series | None = None,
    label_orient: bool = False,
) -> Dict[str, Dict[str, np.ndarray | float]]:
    models: Dict[str, Dict[str, np.ndarray | float]] = {}
    split_bins = int(max(2, split_bins))
    grouped = cell_df.groupby("celltype", observed=True).indices
    for celltype, rows_idx in grouped.items():
        rows = np.asarray(rows_idx, dtype=np.int64)
        if rows.shape[0] < max(int(min_cells), 4):
            continue
        top_idx = _select_top_variable_genes(x_cells[rows], top_genes)
        if top_idx.shape[0] < 2:
            continue
        x_block = x_cells[rows][:, top_idx]
        x_dense = x_block.toarray().astype(np.float32, copy=False) if sp.issparse(x_block) else np.asarray(x_block, dtype=np.float32)
        mu = x_dense.mean(axis=0).astype(np.float32, copy=False)
        sigma = x_dense.std(axis=0).astype(np.float32, copy=False)
        keep = sigma >= 1e-6
        if int(np.sum(keep)) < 2:
            continue
        mu = mu[keep]
        sigma = sigma[keep]
        sigma[sigma < 1e-6] = 1.0
        gene_idx = top_idx[keep]
        x_std = (x_dense[:, keep] - mu[None, :]) / sigma[None, :]
        try:
            _, _, vt = np.linalg.svd(x_std, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        if vt.shape[0] == 0:
            continue
        pc1 = vt[0].astype(np.float32, copy=False)
        scores = x_std @ pc1
        orient_sign = 1.0
        if label_orient:
            scores, orient_sign = orient_state_scores_by_patient_label(
                scores=scores,
                patient_ids=cell_df["instance"].to_numpy(copy=False)[rows],
                patient_label=patient_label,
                high_quantile=high_quantile,
            )
            if orient_sign < 0.0:
                pc1 = (-pc1).astype(np.float32, copy=False)
        threshold = float(np.quantile(scores, high_quantile))
        bin_edges = np.empty((0,), dtype=np.float32)
        if split_bins > 2:
            quantiles = np.linspace(0.0, 1.0, split_bins + 1, dtype=np.float32)[1:-1]
            if quantiles.size > 0:
                bin_edges = np.quantile(scores, quantiles).astype(np.float32, copy=False)
        models[str(celltype)] = {
            "gene_idx": gene_idx.astype(np.int64, copy=False),
            "mu": mu.astype(np.float32, copy=False),
            "sigma": sigma.astype(np.float32, copy=False),
            "pc1": pc1.astype(np.float32, copy=False),
            "threshold": np.float32(threshold),
            "bin_edges": bin_edges,
            "orient_sign": np.float32(orient_sign),
        }
    return models


def compute_celltype_state_cell_features(
    x_cells: sp.csr_matrix | np.ndarray,
    cell_df: pd.DataFrame,
    state_models: Dict[str, Dict[str, np.ndarray | float]],
) -> Dict[str, np.ndarray]:
    n_cells = x_cells.shape[0]
    state_score = np.zeros(n_cells, dtype=np.float32)
    state_high = np.zeros(n_cells, dtype=np.float32)
    state_high_score = np.zeros(n_cells, dtype=np.float32)
    state_high_raw_score = np.zeros(n_cells, dtype=np.float32)
    state_bin = np.zeros(n_cells, dtype=np.int64)
    state_modeled = np.zeros(n_cells, dtype=np.float32)

    if not state_models:
        return {
            "state_score": state_score,
            "state_high": state_high,
            "state_high_score": state_high_score,
            "state_high_raw_score": state_high_raw_score,
            "state_bin": state_bin,
            "state_modeled": state_modeled,
        }

    grouped = cell_df.groupby("celltype", observed=True).indices
    for celltype, rows_idx in grouped.items():
        model = state_models.get(str(celltype))
        if model is None:
            continue
        rows = np.asarray(rows_idx, dtype=np.int64)
        gene_idx = np.asarray(model["gene_idx"], dtype=np.int64)
        mu = np.asarray(model["mu"], dtype=np.float32)
        sigma = np.asarray(model["sigma"], dtype=np.float32)
        pc1 = np.asarray(model["pc1"], dtype=np.float32)
        threshold = float(model["threshold"])
        bin_edges = np.asarray(model.get("bin_edges", np.empty((0,), dtype=np.float32)), dtype=np.float32)
        x_block = x_cells[rows][:, gene_idx]
        x_dense = x_block.toarray().astype(np.float32, copy=False) if sp.issparse(x_block) else np.asarray(x_block, dtype=np.float32)
        x_std = (x_dense - mu[None, :]) / sigma[None, :]
        scores = x_std @ pc1
        high_mask = scores > threshold
        if bin_edges.size > 0:
            bins = np.digitize(scores, bin_edges, right=False).astype(np.int64, copy=False)
        else:
            bins = high_mask.astype(np.int64, copy=False)

        state_score[rows] = scores.astype(np.float32, copy=False)
        state_high[rows] = high_mask.astype(np.float32, copy=False)
        state_high_score[rows] = np.maximum(scores - threshold, 0.0).astype(np.float32, copy=False)
        state_high_raw_score[rows] = np.where(high_mask, scores, 0.0).astype(np.float32, copy=False)
        state_bin[rows] = bins
        state_modeled[rows] = 1.0

    return {
        "state_score": state_score,
        "state_high": state_high,
        "state_high_score": state_high_score,
        "state_high_raw_score": state_high_raw_score,
        "state_bin": state_bin,
        "state_modeled": state_modeled,
    }








class HITModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dim: int,
        n_classes: int,
        celltypes: Sequence[str],
        dropout: float,
        celltype_embed_dim: int = 0,
        celltype_embed_init: str = "normal",
        celltype_embed_init_std: float = 0.02,
        composition_dim: int = 0,
        composition_hidden_dim: int = 0,
        global_input_dim: int = 0,
        global_hidden_dim: int = 128,
        use_global_dual_view: bool = False,
        global_gate_bias: float = -2.0,
        n_cohort_domains: int = 0,
        cohort_adversarial_hidden_dim: int = 64,
        token_self_attn_heads: int = 0,
    ):
        super().__init__()
        self.celltypes = list(celltypes)
        self.celltype_embed_dim = int(max(0, celltype_embed_dim))
        self.celltype_embed_init = str(celltype_embed_init)
        self.celltype_embed_init_std = float(max(0.0, celltype_embed_init_std))
        encoder_input_dim = int(input_dim + self.celltype_embed_dim)

        if self.celltype_embed_dim > 0:
            self.celltype_embedding = nn.Embedding(len(self.celltypes), self.celltype_embed_dim)
            if self.celltype_embed_init == "normal":
                nn.init.normal_(
                    self.celltype_embedding.weight,
                    mean=0.0,
                    std=self.celltype_embed_init_std,
                )
            elif self.celltype_embed_init == "zero":
                nn.init.zeros_(self.celltype_embedding.weight)
            else:
                raise ValueError(f"Unsupported celltype_embed_init: {self.celltype_embed_init}")
        else:
            self.celltype_embedding = None

        self.shared = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(),
        )
        self.token_self_attn_heads = int(max(0, token_self_attn_heads))
        if self.token_self_attn_heads > 0:
            if int(embed_dim) % self.token_self_attn_heads != 0:
                raise ValueError(
                    f"embed_dim={embed_dim} must be divisible by "
                    f"token_self_attn_heads={self.token_self_attn_heads}"
                )
            self.token_self_attn = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=self.token_self_attn_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.token_self_attn_norm = nn.LayerNorm(embed_dim)
        else:
            self.token_self_attn = None
            self.token_self_attn_norm = None

        self.query = nn.Parameter(torch.randn(embed_dim) * 0.02)
        self.composition_dim = int(max(0, composition_dim))
        self.composition_hidden_dim = int(max(0, composition_hidden_dim))
        if self.composition_dim > 0 and self.composition_hidden_dim > 0:
            self.composition_proj = nn.Sequential(
                nn.Linear(self.composition_dim, self.composition_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            classifier_input_dim = embed_dim + self.composition_hidden_dim
        else:
            self.composition_proj = None
            classifier_input_dim = embed_dim

        self.use_global_dual_view = bool(use_global_dual_view) and int(global_input_dim) > 0
        self.global_input_dim = int(max(0, global_input_dim))
        self.global_hidden_dim = int(max(1, global_hidden_dim))
        if self.use_global_dual_view:
            self.global_encoder = nn.Sequential(
                nn.Linear(self.global_input_dim, self.global_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.global_hidden_dim, embed_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.global_gate = nn.Linear(embed_dim * 2, 1)
            nn.init.zeros_(self.global_gate.weight)
            nn.init.constant_(self.global_gate.bias, float(global_gate_bias))
        else:
            self.global_encoder = None
            self.global_gate = None

        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_dim),
            nn.Dropout(dropout),
            nn.Linear(classifier_input_dim, n_classes),
        )
        self.n_cohort_domains = int(max(0, n_cohort_domains))
        if self.n_cohort_domains > 1:
            domain_hidden = int(max(1, cohort_adversarial_hidden_dim))
            self.cohort_domain_classifier = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, domain_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(domain_hidden, self.n_cohort_domains),
            )
        else:
            self.cohort_domain_classifier = None

    def encode_tokens(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        toks = []
        for i, ct in enumerate(self.celltypes):
            cur = x[:, i, :]
            if self.celltype_embedding is not None:
                ct_idx = torch.full(
                    (cur.shape[0],),
                    i,
                    dtype=torch.long,
                    device=cur.device,
                )
                ct_embed = self.celltype_embedding(ct_idx)
                cur = torch.cat((cur, ct_embed), dim=1)
            tok = self.shared(cur)
            toks.append(tok.unsqueeze(1))

        h = torch.cat(toks, dim=1)
        if self.token_self_attn is not None and self.token_self_attn_norm is not None:
            key_padding_mask = mask <= 0.0
            attn_out, _ = self.token_self_attn(
                h,
                h,
                h,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            h = self.token_self_attn_norm(h + attn_out)
        return h

    def pool_tokens(self, h: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        scores = torch.einsum("bkd,d->bk", h, self.query)
        scores = scores.masked_fill(mask <= 0.0, -1e9)
        alpha = F.softmax(scores, dim=1)
        alpha = alpha * mask
        alpha = alpha / (alpha.sum(dim=1, keepdim=True) + 1e-8)
        z = torch.einsum("bk,bkd->bd", alpha, h)
        return z, {"ortho_loss": h.new_zeros(()), "attn": alpha.unsqueeze(1)}

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        composition: torch.Tensor | None = None,
        global_x: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        domain_grl_scale: float = 1.0,
        return_aux: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.encode_tokens(x, mask)
        z, aux = self.pool_tokens(h, mask)
        if self.global_encoder is not None and global_x is not None and global_x.shape[1] > 0:
            if global_mask is None:
                global_mask = torch.ones((global_x.shape[0],), dtype=z.dtype, device=global_x.device)
            global_mask = global_mask.to(dtype=z.dtype).view(-1, 1)
            global_z = self.global_encoder(global_x) * global_mask
            gate = torch.sigmoid(self.global_gate(torch.cat((z, global_z), dim=1))) * global_mask
            z = z + gate * global_z
            aux["global_embedding"] = global_z
            aux["global_gate"] = gate
        if self.composition_proj is not None:
            if composition is None:
                composition = z.new_zeros((z.shape[0], self.composition_dim))
            comp_z = self.composition_proj(composition)
            z_cls = torch.cat((z, comp_z), dim=1)
        else:
            z_cls = z
        logits = self.classifier(z_cls)
        if return_aux:
            aux["patient_embedding"] = z
            if self.cohort_domain_classifier is not None:
                aux["cohort_domain_logits"] = self.cohort_domain_classifier(
                    gradient_reverse(z, float(domain_grl_scale))
                )
            return logits, aux
        return logits


class CellBranchModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dim: int,
        n_classes: int,
        n_heads: int,
        dropout: float,
        pooling: str,
        bag_pooling: str,
    ):
        super().__init__()
        self.pooling = str(pooling)
        self.bag_pooling = str(bag_pooling)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(),
        )
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=max(1, int(n_heads)),
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.pool_query = (
            nn.Parameter(torch.randn(embed_dim) * 0.02)
            if self.pooling == "attention"
            else None
        )
        self.bag_pool_query = (
            nn.Parameter(torch.randn(embed_dim) * 0.02)
            if self.bag_pooling == "attention"
            else None
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, n_classes),
        )

    def encode_cells(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.input_proj(x)
        key_padding_mask = mask <= 0.0
        attn_out, _ = self.self_attn(
            h,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.norm(h + attn_out)

    def pool_embeddings(
        self,
        h: torch.Tensor,
        mask: torch.Tensor,
        pooling: str,
        query: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if pooling == "mean":
            alpha = mask / (mask.sum(dim=1, keepdim=True) + 1e-8)
            z = torch.einsum("bk,bkd->bd", alpha, h)
            return z, alpha
        if pooling == "attention":
            if query is None:
                raise RuntimeError("Attention pooling requires a learned query parameter.")
            scores = torch.einsum("bkd,d->bk", h, query)
            scores = scores.masked_fill(mask <= 0.0, -1e9)
            alpha = F.softmax(scores, dim=1)
            alpha = alpha * mask
            alpha = alpha / (alpha.sum(dim=1, keepdim=True) + 1e-8)
            z = torch.einsum("bk,bkd->bd", alpha, h)
            return z, alpha
        raise ValueError(f"Unsupported pooling mode: {pooling}")

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        composition: torch.Tensor | None = None,
        global_x: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del composition, global_x, global_mask
        if x.ndim == 3:
            h = self.encode_cells(x, mask)
            z, alpha = self.pool_embeddings(
                h,
                mask,
                pooling=self.pooling,
                query=self.pool_query,
            )
            logits = self.classifier(z)
            if return_aux:
                aux = {
                    "ortho_loss": z.new_zeros(()),
                    "attn": alpha.unsqueeze(1),
                    "patient_embedding": z,
                }
                return logits, aux
            return logits
        if x.ndim == 4:
            batch_size, num_crops, crop_size, feat_dim = x.shape
            x_flat = x.reshape(batch_size * num_crops, crop_size, feat_dim)
            mask_flat = mask.reshape(batch_size * num_crops, crop_size)
            h_flat = self.encode_cells(x_flat, mask_flat)
            crop_z_flat, cell_alpha_flat = self.pool_embeddings(
                h_flat,
                mask_flat,
                pooling=self.pooling,
                query=self.pool_query,
            )
            crop_z = crop_z_flat.reshape(batch_size, num_crops, -1)
            crop_mask = (mask.sum(dim=2) > 0.0).to(dtype=crop_z.dtype)
            patient_z, crop_alpha = self.pool_embeddings(
                crop_z,
                crop_mask,
                pooling=self.bag_pooling,
                query=self.bag_pool_query,
            )
            logits = self.classifier(patient_z)
            if return_aux:
                aux = {
                    "ortho_loss": patient_z.new_zeros(()),
                    "attn": cell_alpha_flat.reshape(batch_size, num_crops, crop_size).unsqueeze(2),
                    "bag_attn": crop_alpha.unsqueeze(1),
                    "patient_embedding": patient_z,
                }
                return logits, aux
            return logits
        else:
            raise ValueError(f"CellBranchModel expected 3D or 4D input, got shape {tuple(x.shape)}")


@torch.no_grad()
def write_heldout_gene_importance(
    *,
    model: nn.Module,
    x_test: np.ndarray,
    m_test: np.ndarray,
    c_test: np.ndarray,
    y_test: np.ndarray,
    test_instances: Sequence[str],
    feature_names: Sequence[str],
    dataset_name: str,
    label_names: Sequence[str],
    fold: int,
    output_root: str,
    batch_size: int,
    device: torch.device,
) -> None:
    """Write fold-held-out, gene-state probability-drop importance scores.

    The selected Raw-HVG state branch receives source-z-scored HVG features at
    its token input. For each held-out sample and selected HVG, this function
    replaces that feature across all state tokens with zero, i.e. the training
    fold mean in the standardized feature space, then replays the fitted model.
    No model parameters, HVG selection, cluster assignments, or token ordering
    are refit. Positive scores therefore denote a drop in the true-class
    state-branch probability after feature attenuation.
    """
    if not str(output_root):
        return
    if x_test.ndim != 3:
        raise ValueError(f"Expected a [sample, token, feature] state tensor, got {x_test.shape}.")
    if len(feature_names) != x_test.shape[-1]:
        raise ValueError("Feature-name count does not match the state-tensor feature dimension.")
    if len(test_instances) != x_test.shape[0] or len(y_test) != x_test.shape[0]:
        raise ValueError("Held-out instance identifiers or labels do not match the state tensor.")

    hvg_feature_idx = [
        idx for idx, name in enumerate(feature_names)
        if str(name).startswith("hvg_")
    ]
    if not hvg_feature_idx:
        raise ValueError("No direct HVG features were found for gene-importance attenuation.")

    def predict_probs(x_input: np.ndarray) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for start in range(0, x_input.shape[0], int(batch_size)):
            stop = min(start + int(batch_size), x_input.shape[0])
            x = torch.as_tensor(x_input[start:stop], dtype=torch.float32, device=device)
            m = torch.as_tensor(m_test[start:stop], dtype=torch.float32, device=device)
            c = torch.as_tensor(c_test[start:stop], dtype=torch.float32, device=device)
            logits = model(x, m, c)
            chunks.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    model.eval()
    base_probs = predict_probs(x_test)
    true_idx = np.asarray(y_test, dtype=np.int64)
    base_true_probs = base_probs[np.arange(base_probs.shape[0]), true_idx]
    records: List[pd.DataFrame] = []
    for feature_idx in hvg_feature_idx:
        attenuated = x_test.copy()
        attenuated[:, :, feature_idx] = 0.0
        attenuated_probs = predict_probs(attenuated)
        attenuated_true_probs = attenuated_probs[np.arange(attenuated_probs.shape[0]), true_idx]
        feature_name = str(feature_names[feature_idx])
        records.append(
            pd.DataFrame(
                {
                    "dataset": str(dataset_name),
                    "fold": int(fold),
                    "instance": np.asarray(test_instances, dtype=object),
                    "true_label_index": true_idx,
                    "true_label": [str(label_names[idx]) for idx in true_idx],
                    "gene": feature_name.removeprefix("hvg_"),
                    "baseline_probability": base_true_probs,
                    "attenuated_probability": attenuated_true_probs,
                    "probability_drop": base_true_probs - attenuated_true_probs,
                }
            )
        )

    long_df = pd.concat(records, ignore_index=True)
    summary_df = (
        long_df.groupby(["dataset", "true_label_index", "true_label", "gene"], observed=True)["probability_drop"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .rename(columns={"count": "n_heldout_samples", "mean": "mean_probability_drop", "std": "sd_probability_drop"})
    )
    summary_df["fold"] = int(fold)
    root = Path(output_root) / str(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(root / f"fold_{int(fold)}_gene_importance_long.csv.gz", index=False, compression="gzip")
    summary_df.to_csv(root / f"fold_{int(fold)}_gene_importance_summary.csv", index=False)


@torch.no_grad()
def write_cross_fitted_gene_set_attenuation(
    *,
    model: nn.Module,
    x_train: np.ndarray,
    m_train: np.ndarray,
    x_test: np.ndarray,
    m_test: np.ndarray,
    c_test: np.ndarray,
    y_test: np.ndarray,
    test_instances: Sequence[str],
    feature_names: Sequence[str],
    dataset_name: str,
    label_names: Sequence[str],
    fold: int,
    plan_path: str,
    output_root: str,
    batch_size: int,
    device: torch.device,
) -> None:
    """Evaluate cross-fitted direct-HVG gene-set attenuation on held-out data.

    Selected gene sets are predeclared from the other outer folds.  Each
    matched random set is generated deterministically from *training-fold*
    direct-HVG mean/SD nearest neighbours, with no held-out expression used in
    matching.  This is a state-branch model-sensitivity analysis only.
    """
    if not str(output_root) or not str(plan_path):
        return
    with open(plan_path, "r", encoding="utf-8") as handle:
        plan = json.load(handle)
    fold_plan = plan.get("folds", {}).get(str(int(fold)))
    if not isinstance(fold_plan, dict):
        raise ValueError(f"No gene-set attenuation plan for fold {fold}.")
    doses = [float(value) for value in plan.get("doses", [])]
    if not doses or min(doses) < 0.0 or max(doses) > 1.0:
        raise ValueError("Gene-set attenuation doses must lie in [0, 1].")
    top_k = int(plan.get("top_k", 0))
    n_random_sets = int(plan.get("n_random_sets", 0))
    if top_k < 1 or n_random_sets < 1:
        raise ValueError("Gene-set attenuation plan requires positive top_k and n_random_sets.")
    hvg_indices = [idx for idx, name in enumerate(feature_names) if str(name).startswith("hvg_")]
    if not hvg_indices:
        raise ValueError("No direct HVG features were found for gene-set attenuation.")
    gene_to_index = {str(feature_names[idx]).removeprefix("hvg_"): idx for idx in hvg_indices}
    valid_train = np.asarray(m_train, dtype=bool)
    if valid_train.shape != x_train.shape[:2] or not bool(valid_train.any()):
        raise ValueError("Training state mask does not align with direct-HVG inputs.")
    train_values = np.asarray(x_train[valid_train][:, hvg_indices], dtype=np.float64)
    train_mean = train_values.mean(axis=0)
    train_sd = train_values.std(axis=0)
    stat = np.column_stack((train_mean, np.log(np.maximum(train_sd, 1e-8))))
    stat_scale = np.maximum(stat.std(axis=0), 1e-8)
    normalized_stat = (stat - stat.mean(axis=0)) / stat_scale
    hvg_indices_array = np.asarray(hvg_indices, dtype=np.int64)
    position_by_index = {int(index): pos for pos, index in enumerate(hvg_indices_array.tolist())}

    def make_random_sets(selected_indices: list[int], excluded_indices: set[int], label_index: int) -> list[list[int]]:
        pool = np.asarray([index for index in hvg_indices if index not in excluded_indices], dtype=np.int64)
        if pool.size < top_k:
            raise ValueError(f"Gene random pool too small for fold {fold} label {label_index}.")
        rng = np.random.default_rng(int(plan.get("random_seed", 0)) + 1009 * int(fold) + int(label_index))
        sets: list[list[int]] = []
        for _ in range(n_random_sets):
            used: set[int] = set()
            matched: list[int] = []
            for selected_index in selected_indices:
                source_pos = position_by_index[int(selected_index)]
                candidates = np.asarray([index for index in pool.tolist() if int(index) not in used], dtype=np.int64)
                candidate_pos = np.asarray([position_by_index[int(index)] for index in candidates], dtype=np.int64)
                distance = ((normalized_stat[candidate_pos] - normalized_stat[source_pos]) ** 2).sum(axis=1)
                nearest = candidates[np.argsort(distance, kind="stable")[: min(32, candidates.size)]]
                choice = int(rng.choice(nearest))
                used.add(choice)
                matched.append(choice)
            sets.append(matched)
        return sets

    selected_by_label: dict[int, list[int]] = {}
    for label_index, label in enumerate(label_names):
        entry = fold_plan.get(str(label))
        if not isinstance(entry, dict):
            continue
        genes = [str(value) for value in entry.get("selected_genes", [])]
        indices = [gene_to_index[gene] for gene in genes if gene in gene_to_index]
        if len(indices) != len(genes) or len(indices) != top_k:
            raise ValueError(f"Invalid selected gene set for {label}, fold {fold}.")
        selected_by_label[int(label_index)] = indices
    all_selected = set(index for indices in selected_by_label.values() for index in indices)

    def predict_probs(x_input: np.ndarray, m_input: np.ndarray, c_input: np.ndarray) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for start in range(0, x_input.shape[0], max(1, int(batch_size))):
            stop = min(start + max(1, int(batch_size)), x_input.shape[0])
            x = torch.as_tensor(x_input[start:stop], dtype=torch.float32, device=device)
            m = torch.as_tensor(m_input[start:stop], dtype=torch.float32, device=device)
            c = torch.as_tensor(c_input[start:stop], dtype=torch.float32, device=device)
            chunks.append(torch.softmax(model(x, m, c), dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    model.eval()
    base_probs = predict_probs(x_test, m_test, c_test)
    records: list[dict[str, object]] = []
    for label_index, selected_indices in selected_by_label.items():
        take = np.flatnonzero(np.asarray(y_test, dtype=np.int64) == int(label_index))
        if take.size == 0:
            continue
        random_sets = make_random_sets(selected_indices, all_selected, label_index)
        candidates: list[tuple[str, str, list[int]]] = [("selected", "selected", selected_indices)]
        candidates.extend(("random", f"random_{index + 1:02d}", values) for index, values in enumerate(random_sets))
        x_group, m_group, c_group = x_test[take], m_test[take], c_test[take]
        base_true = base_probs[take, int(label_index)]
        for dose in doses:
            variants = np.repeat(x_group[None, :, :, :], len(candidates), axis=0)
            for candidate_index, (_, _, feature_indices) in enumerate(candidates):
                variants[candidate_index, :, :, feature_indices] *= float(1.0 - dose)
            attenuated = predict_probs(
                variants.reshape(-1, x_group.shape[1], x_group.shape[2]),
                np.repeat(m_group[None, :, :], len(candidates), axis=0).reshape(-1, m_group.shape[1]),
                np.repeat(c_group[None, :, :], len(candidates), axis=0).reshape(-1, c_group.shape[1]),
            ).reshape(len(candidates), take.size, -1)
            for candidate_index, (kind, set_id, feature_indices) in enumerate(candidates):
                attenuated_true = attenuated[candidate_index, :, int(label_index)]
                genes = ";".join(str(feature_names[index]).removeprefix("hvg_") for index in feature_indices)
                for local_index, sample_index in enumerate(take.tolist()):
                    records.append({
                        "dataset": str(dataset_name), "fold": int(fold), "instance": str(test_instances[sample_index]),
                        "true_label_index": int(label_index), "true_label": str(label_names[int(label_index)]),
                        "set_kind": kind, "set_id": set_id, "set_size": int(len(feature_indices)), "genes": genes,
                        "dose": float(dose), "baseline_probability": float(base_true[local_index]),
                        "attenuated_probability": float(attenuated_true[local_index]),
                        "probability_drop": float(base_true[local_index] - attenuated_true[local_index]),
                        "random_matching": "training_hvg_mean_sd_nearest_neighbour",
                    })
    frame = pd.DataFrame.from_records(records)
    root = Path(output_root) / str(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / f"fold_{int(fold)}_gene_set_attenuation_long.csv.gz", index=False, compression="gzip")
    if not frame.empty:
        summary = frame.groupby(["dataset", "fold", "true_label_index", "true_label", "set_kind", "set_id", "set_size", "genes", "dose", "random_matching"], observed=True).agg(n_heldout_samples=("instance", "nunique"), mean_probability_drop=("probability_drop", "mean"), sd_probability_drop=("probability_drop", "std")).reset_index()
        summary.to_csv(root / f"fold_{int(fold)}_gene_set_attenuation_summary.csv", index=False)


def train_one_fold(
    current_fold: int,
    x_train: np.ndarray,
    m_train: np.ndarray,
    c_train: np.ndarray,
    global_x_train: np.ndarray | None,
    global_mask_train: np.ndarray | None,
    y_train: np.ndarray,
    train_groups: np.ndarray,
    cell_branch_train: CellBranchDatasetArrays | None,
    x_test: np.ndarray,
    m_test: np.ndarray,
    c_test: np.ndarray,
    global_x_test: np.ndarray | None,
    global_mask_test: np.ndarray | None,
    y_test: np.ndarray,
    test_groups: np.ndarray | None,
    cell_branch_test: CellBranchDatasetArrays | None,
    celltypes: Sequence[str],
    args: argparse.Namespace,
    test_instances: Sequence[str] | None = None,
    feature_names: Sequence[str] | None = None,
    cell_branch_regulons: Sequence[str] | None = None,
    dataset_name: str | None = None,
    label_names: Sequence[str] | None = None,
    ) -> Tuple[Dict[str, float], pd.DataFrame]:
    tr_idx, val_idx, use_val_split = split_grouped_train_val(
        y_train=y_train,
        train_groups=train_groups,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    n_classes = int(np.max(np.concatenate((y_train, y_test), axis=0))) + 1
    x_train_core, m_train_core, c_train_core, y_train_core_ds, global_x_train_core, global_mask_train_core = prepare_training_arrays(
        x_src=x_train[tr_idx],
        m_src=m_train[tr_idx],
        c_src=c_train[tr_idx],
        global_x_src=(global_x_train[tr_idx] if global_x_train is not None else None),
        global_mask_src=(global_mask_train[tr_idx] if global_mask_train is not None else None),
        y_src=y_train[tr_idx],
        n_classes=n_classes,
        args=args,
        seed=args.seed,
    )

    tr_ds = PatientTensorDataset(
        x_train_core,
        m_train_core,
        y_train_core_ds,
        c_train_core,
        global_x_train_core,
        global_mask_train_core,
    )
    te_ds = PatientTensorDataset(
        x_test,
        m_test,
        y_test,
        c_test,
        global_x_test,
        global_mask_test,
    )

    val_ds = None
    if use_val_split and val_idx is not None:
        val_ds = PatientTensorDataset(
            x_train[val_idx],
            m_train[val_idx],
            y_train[val_idx],
            c_train[val_idx],
            (global_x_train[val_idx] if global_x_train is not None else None),
            (global_mask_train[val_idx] if global_mask_train is not None else None),
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_group_names = np.unique(train_groups[tr_idx].astype(str))
    val_group_names = np.unique(train_groups[val_idx].astype(str)) if use_val_split and val_idx is not None else None
    cell_branch_train_split = subset_cell_branch_dataset_by_groups(cell_branch_train, train_group_names)
    cell_branch_val_split = subset_cell_branch_dataset_by_groups(cell_branch_train, val_group_names)
    cell_branch_train_fit = (
        group_cell_branch_dataset_by_patient(cell_branch_train_split)
        if args.cell_branch_bag_training
        else cell_branch_train_split
    )
    cell_branch_val_fit = (
        group_cell_branch_dataset_by_patient(cell_branch_val_split)
        if args.cell_branch_bag_training
        else cell_branch_val_split
    )
    cell_branch_test_fit = (
        group_cell_branch_dataset_by_patient(cell_branch_test)
        if args.cell_branch_bag_training
        else cell_branch_test
    )

    class_counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    class_counts[class_counts == 0.0] = 1.0
    weights = class_counts.sum() / class_counts
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        lambda logits, target: classification_loss(
            logits,
            target,
            class_weights,
            label_smoothing=args.label_smoothing,
        )
    )
    def supervised_loss(
        logits: torch.Tensor,
        target: torch.Tensor,
        domain_y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bool(args.source_domain_balanced_loss):
            return source_domain_balanced_loss(
                logits,
                target,
                domain_y,
                class_weights,
                label_smoothing=args.label_smoothing,
                balance_weight=args.source_domain_balanced_loss_weight,
            )
        if float(args.source_domain_vrex_weight) > 0.0:
            return source_domain_vrex_loss(
                logits,
                target,
                domain_y,
                class_weights,
                label_smoothing=args.label_smoothing,
                penalty_weight=args.source_domain_vrex_weight,
            )
        return loss_fn(logits, target)

    train_cohort_domain_y, train_cohort_domain_map = cohort_labels_from_groups(train_groups)
    use_source_domain_labels = (
        bool(args.source_domain_balanced_loss)
        or bool(args.source_domain_balanced_sampler)
        or float(args.source_domain_vrex_weight) > 0.0
        or float(args.cohort_adversarial_weight) > 0.0
    )
    n_cohort_domains = (
        len(train_cohort_domain_map)
        if float(args.cohort_adversarial_weight) > 0.0
        else 0
    )

    def build_domain_labels(indices: np.ndarray, target_len: int) -> np.ndarray | None:
        if not use_source_domain_labels or len(train_cohort_domain_map) <= 1:
            return None
        base = train_cohort_domain_y[np.asarray(indices, dtype=np.int64)]
        if int(target_len) == int(base.shape[0]):
            return base.astype(np.int64, copy=False)
        if int(target_len) > int(base.shape[0]):
            extra = np.full((int(target_len) - int(base.shape[0]),), -1, dtype=np.int64)
            return np.concatenate((base.astype(np.int64, copy=False), extra), axis=0)
        return base[: int(target_len)].astype(np.int64, copy=False)

    fusion_alpha_candidates = [
        float(x)
        for x in str(args.global_cell_late_fusion_alphas).split(",")
        if str(x).strip() != ""
    ]
    if not fusion_alpha_candidates:
        fusion_alpha_candidates = [0.0]
    cell_branch_alpha_candidates = [
        float(x)
        for x in str(args.cell_branch_late_fusion_alphas).split(",")
        if str(x).strip() != ""
    ]
    if not cell_branch_alpha_candidates:
        cell_branch_alpha_candidates = [0.0]
    def fit_candidate(
        train_x: np.ndarray,
        train_m: np.ndarray,
        train_c: np.ndarray,
        train_global_x: np.ndarray | None,
        train_global_mask: np.ndarray | None,
        train_y_ds: np.ndarray,
        train_domain_y: np.ndarray | None,
        val_x: np.ndarray | None,
        val_m: np.ndarray | None,
        val_c: np.ndarray | None,
        val_global_x: np.ndarray | None,
        val_global_mask: np.ndarray | None,
        val_y: np.ndarray | None,
        candidate_view_weight: float,
        candidate_seed_offset: int,
        candidate_use_global_dual_view: bool,
    ) -> Tuple[nn.Module, float]:
        if not candidate_use_global_dual_view:
            train_global_x = None
            train_global_mask = None
            val_global_x = None
            val_global_mask = None
        set_seed(args.seed + candidate_seed_offset)
        tr_generator = torch.Generator()
        tr_generator.manual_seed(args.seed + candidate_seed_offset)
        tr_ds_local = PatientTensorDataset(
            train_x,
            train_m,
            train_y_ds,
            train_c,
            train_global_x,
            train_global_mask,
        )
        if train_domain_y is not None:
            tr_ds_local = PatientTensorDomainDataset(tr_ds_local, train_domain_y)
        tr_sampler = (
            make_source_domain_balanced_sampler(
                train_domain_y,
                seed=args.seed + candidate_seed_offset,
            )
            if bool(args.source_domain_balanced_sampler)
            else None
        )
        tr_loader = DataLoader(
            tr_ds_local,
            batch_size=args.batch_size,
            shuffle=tr_sampler is None,
            sampler=tr_sampler,
            num_workers=0,
            generator=tr_generator,
        )
        val_loader = (
            DataLoader(
                PatientTensorDataset(val_x, val_m, val_y, val_c, val_global_x, val_global_mask),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
            )
            if val_x is not None and val_m is not None and val_c is not None and val_y is not None
            else None
        )

        model = HITModel(
            input_dim=x_train.shape[-1],
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            n_classes=n_classes,
            celltypes=celltypes,
            dropout=args.dropout,
            celltype_embed_dim=args.celltype_embed_dim,
            celltype_embed_init=args.celltype_embed_init,
            celltype_embed_init_std=args.celltype_embed_init_std,
            composition_dim=c_train.shape[1] if args.composition_hidden_dim > 0 else 0,
            composition_hidden_dim=args.composition_hidden_dim,
            global_input_dim=(train_global_x.shape[1] if train_global_x is not None and candidate_use_global_dual_view else 0),
            global_hidden_dim=args.global_cell_hidden_dim,
            use_global_dual_view=candidate_use_global_dual_view,
            global_gate_bias=args.global_cell_gate_bias,
            n_cohort_domains=n_cohort_domains,
            cohort_adversarial_hidden_dim=args.cohort_adversarial_hidden_dim,
            token_self_attn_heads=args.token_self_attn_heads,
        ).to(device)
        optimizer = build_optimizer_for_model(model, args)

        best_state = None
        best_val_score = float("-inf")
        patience_ctr = 0
        patience_limit = int(args.patience)

        for _epoch in range(1, args.epochs + 1):
            if int(args.cohort_adversarial_warmup_epochs) > 0:
                cohort_adv_factor = min(
                    1.0,
                    max(0.0, float(_epoch - 1) / float(args.cohort_adversarial_warmup_epochs)),
                )
            else:
                cohort_adv_factor = 1.0
            effective_cohort_adv_weight = float(args.cohort_adversarial_weight) * cohort_adv_factor
            effective_cohort_grl_scale = float(args.cohort_adversarial_grl_scale) * cohort_adv_factor
            model.train()
            for batch in tr_loader:
                if len(batch) == 7:
                    x, m, comp, global_x, global_mask, y, domain_y = batch
                else:
                    x, m, comp, global_x, global_mask, y = batch
                    domain_y = None
                x = x.to(device)
                m = m.to(device)
                comp = comp.to(device)
                global_x = global_x.to(device)
                global_mask = global_mask.to(device)
                y = y.to(device)
                if domain_y is not None:
                    domain_y = domain_y.to(device)

                if args.patient_mixup_alpha > 0.0 and x.shape[0] > 1 and np.random.random() < args.patient_mixup_prob:
                    x_in, m_in, comp_in, global_x_in, global_mask_in, target = apply_patient_token_mixup(
                        x=x,
                        mask=m,
                        composition=comp,
                        global_x=global_x,
                        global_mask=global_mask,
                        y=y,
                        n_classes=n_classes,
                        alpha=args.patient_mixup_alpha,
                        pairing=args.patient_mixup_pairing,
                    )
                else:
                    x_in, m_in, comp_in = x, m, comp
                    global_x_in, global_mask_in = global_x, global_mask
                    target = y

                optimizer.zero_grad(set_to_none=True)
                logits, aux = model(
                    x_in,
                    m_in,
                    comp_in,
                    global_x=global_x_in,
                    global_mask=global_mask_in,
                    domain_grl_scale=effective_cohort_grl_scale,
                    return_aux=True,
                )
                loss = supervised_loss(logits, target, domain_y) + aux["ortho_loss"]
                if (
                    effective_cohort_adv_weight > 0.0
                    and domain_y is not None
                    and "cohort_domain_logits" in aux
                    and getattr(target, "ndim", 1) == 1
                ):
                    domain_mask = domain_y >= 0
                    if bool(domain_mask.any()):
                        domain_loss = F.cross_entropy(
                            aux["cohort_domain_logits"][domain_mask],
                            domain_y[domain_mask],
                        )
                        loss = loss + effective_cohort_adv_weight * domain_loss
                if candidate_view_weight > 0.0:
                    x_view, m_view, comp_view = build_token_dropout_view(
                        x=x_in,
                        mask=m_in,
                        composition=comp_in,
                        keep_prob=args.view_consistency_keep_prob,
                        min_keep_tokens=args.view_consistency_min_keep_tokens,
                    )
                    logits_view, aux_view = model(
                        x_view,
                        m_view,
                        comp_view,
                        global_x=global_x_in,
                        global_mask=global_mask_in,
                        return_aux=True,
                    )
                    view_loss = supervised_loss(logits_view, target, domain_y)
                    consistency = prediction_consistency_loss(
                        logits,
                        logits_view,
                        mode=args.view_consistency_loss,
                    )
                    loss = (
                        0.5 * (loss + view_loss + aux_view["ortho_loss"])
                        + float(candidate_view_weight) * consistency
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            if val_loader is not None:
                val_metrics = evaluate_model(
                    model=model,
                    loader=val_loader,
                    device=device,
                    criterion=loss_fn,
                    n_classes=n_classes,
                )[0]
                val_score = early_stop_score(val_metrics, args.early_stop_metric)
                if val_score > best_val_score + 1e-6:
                    best_val_score = val_score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience_ctr = 0
                else:
                    patience_ctr += 1
                if patience_ctr >= patience_limit:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_val_score

    def fit_model_with_view_selection(
        candidate_use_global_dual_view: bool,
    ) -> Tuple[nn.Module, float, float, str, Dict[str, float]]:
        selected_weight = float(args.view_consistency_weight)
        selection_mode = str(args.view_consistency_select)
        local_candidate_scores: Dict[str, float] = {}

        if args.view_consistency_select == "auto":
            if val_ds is None:
                warnings.warn(
                    "view_consistency_select=auto requested but no validation split was available; falling back to consistency off for this fold.",
                    RuntimeWarning,
                )
                selected_weight = 0.0
                selection_mode = "auto_no_val_fallback_off"
                model, best_val_score = fit_candidate(
                    train_x=x_train_core,
                    train_m=m_train_core,
                    train_c=c_train_core,
                    train_global_x=global_x_train_core,
                    train_global_mask=global_mask_train_core,
                    train_y_ds=y_train_core_ds,
                    train_domain_y=build_domain_labels(tr_idx, len(y_train_core_ds)),
                    val_x=x_train[val_idx] if val_idx is not None else None,
                    val_m=m_train[val_idx] if val_idx is not None else None,
                    val_c=c_train[val_idx] if val_idx is not None else None,
                    val_global_x=(global_x_train[val_idx] if global_x_train is not None and val_idx is not None else None),
                    val_global_mask=(global_mask_train[val_idx] if global_mask_train is not None and val_idx is not None else None),
                    val_y=y_train[val_idx] if val_idx is not None else None,
                    candidate_view_weight=selected_weight,
                    candidate_seed_offset=0,
                    candidate_use_global_dual_view=candidate_use_global_dual_view,
                )
                local_candidate_scores["off"] = best_val_score
                return model, best_val_score, selected_weight, selection_mode, local_candidate_scores
        elif args.view_consistency_select == "inner_cv":
            inner_splits = build_grouped_inner_cv_splits(
                y_train=y_train,
                train_groups=train_groups,
                n_splits=args.view_consistency_inner_folds,
                seed=args.seed,
            )
            if not inner_splits:
                warnings.warn(
                    "view_consistency_select=inner_cv requested but grouped inner CV was unavailable; falling back to consistency off for this fold.",
                    RuntimeWarning,
                )
                selected_weight = 0.0
                selection_mode = "inner_cv_unavailable_fallback_off"
            else:
                candidate_specs = [
                    ("off", 0.0, 0),
                    ("on", float(args.view_consistency_auto_weight), 0),
                ]
                candidate_inner_scores: Dict[str, List[float]] = {name: [] for name, _, _ in candidate_specs}
                for candidate_name, candidate_weight, seed_offset in candidate_specs:
                    for inner_fold_idx, (inner_tr_idx, inner_val_idx) in enumerate(inner_splits):
                        inner_train_x, inner_train_m, inner_train_c, inner_train_y_ds, inner_train_global_x, inner_train_global_mask = prepare_training_arrays(
                            x_src=x_train[inner_tr_idx],
                            m_src=m_train[inner_tr_idx],
                            c_src=c_train[inner_tr_idx],
                            global_x_src=(global_x_train[inner_tr_idx] if global_x_train is not None else None),
                            global_mask_src=(global_mask_train[inner_tr_idx] if global_mask_train is not None else None),
                            y_src=y_train[inner_tr_idx],
                            n_classes=n_classes,
                            args=args,
                            seed=args.seed + inner_fold_idx,
                        )
                        candidate_model, candidate_score = fit_candidate(
                            train_x=inner_train_x,
                            train_m=inner_train_m,
                            train_c=inner_train_c,
                            train_global_x=inner_train_global_x,
                            train_global_mask=inner_train_global_mask,
                            train_y_ds=inner_train_y_ds,
                            train_domain_y=build_domain_labels(inner_tr_idx, len(inner_train_y_ds)),
                            val_x=x_train[inner_val_idx],
                            val_m=m_train[inner_val_idx],
                            val_c=c_train[inner_val_idx],
                            val_global_x=(global_x_train[inner_val_idx] if global_x_train is not None else None),
                            val_global_mask=(global_mask_train[inner_val_idx] if global_mask_train is not None else None),
                            val_y=y_train[inner_val_idx],
                            candidate_view_weight=candidate_weight,
                            candidate_seed_offset=seed_offset,
                            candidate_use_global_dual_view=candidate_use_global_dual_view,
                        )
                        candidate_inner_scores[candidate_name].append(float(candidate_score))
                        del candidate_model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                for candidate_name, scores in candidate_inner_scores.items():
                    if scores:
                        local_candidate_scores[candidate_name] = float(np.mean(scores))
                if not local_candidate_scores:
                    selected_weight = 0.0
                    selection_mode = "inner_cv_no_scores_fallback_off"
                else:
                    best_candidate_name = max(local_candidate_scores.items(), key=lambda kv: kv[1])[0]
                    selected_weight = 0.0 if best_candidate_name == "off" else float(args.view_consistency_auto_weight)
                    selection_mode = f"inner_cv_selected_{best_candidate_name}"

        model, best_val_score = fit_candidate(
            train_x=x_train_core,
            train_m=m_train_core,
            train_c=c_train_core,
            train_global_x=global_x_train_core,
            train_global_mask=global_mask_train_core,
            train_y_ds=y_train_core_ds,
            train_domain_y=build_domain_labels(tr_idx, len(y_train_core_ds)),
            val_x=x_train[val_idx] if val_idx is not None else None,
            val_m=m_train[val_idx] if val_idx is not None else None,
            val_c=c_train[val_idx] if val_idx is not None else None,
            val_global_x=(global_x_train[val_idx] if global_x_train is not None and val_idx is not None else None),
            val_global_mask=(global_mask_train[val_idx] if global_mask_train is not None and val_idx is not None else None),
            val_y=y_train[val_idx] if val_idx is not None else None,
            candidate_view_weight=selected_weight,
            candidate_seed_offset=0,
            candidate_use_global_dual_view=candidate_use_global_dual_view,
        )
        if args.view_consistency_select == "manual":
            if selected_weight > 0.0:
                local_candidate_scores["manual_on"] = best_val_score
            else:
                local_candidate_scores["manual_off"] = best_val_score
        return model, best_val_score, selected_weight, selection_mode, local_candidate_scores

    def fit_cell_branch_model(
        train_data: CellBranchDatasetArrays | None,
        val_data: CellBranchDatasetArrays | None,
    ) -> Tuple[nn.Module, float]:
        return fit_cell_branch_model_impl(
            train_data=train_data,
            val_data=val_data,
            args=args,
            device=device,
            loss_fn=loss_fn,
            n_classes=n_classes,
            cell_branch_model_cls=CellBranchModel,
            set_seed=set_seed,
            apply_cell_branch_crop_mixup=apply_cell_branch_crop_mixup,
            evaluate_model_fn=evaluate_model,
            early_stop_score_fn=early_stop_score,
            patient_tensor_dataset_cls=PatientTensorDataset,
            data_loader_cls=DataLoader,
            source_domain_balanced_loss_fn=supervised_loss,
        )

    def fit_gene_state_model_manual(
        x_local: np.ndarray,
        m_local: np.ndarray,
        c_local: np.ndarray,
        global_x_local: np.ndarray | None,
        global_mask_local: np.ndarray | None,
        y_local: np.ndarray,
        groups_local: np.ndarray,
        seed_base: int,
    ) -> Tuple[nn.Module, float]:
        tr_idx_local, val_idx_local, use_val_local = split_grouped_train_val(
            y_train=y_local,
            train_groups=groups_local,
            val_fraction=args.val_fraction,
            seed=seed_base,
        )
        (
            x_local_core,
            m_local_core,
            c_local_core,
            y_local_core_ds,
            global_x_local_core,
            global_mask_local_core,
        ) = prepare_training_arrays(
            x_src=x_local[tr_idx_local],
            m_src=m_local[tr_idx_local],
            c_src=c_local[tr_idx_local],
            global_x_src=(global_x_local[tr_idx_local] if global_x_local is not None else None),
            global_mask_src=(global_mask_local[tr_idx_local] if global_mask_local is not None else None),
            y_src=y_local[tr_idx_local],
            n_classes=n_classes,
            args=args,
            seed=seed_base,
        )
        model, best_val_score = fit_candidate(
            train_x=x_local_core,
            train_m=m_local_core,
            train_c=c_local_core,
            train_global_x=global_x_local_core,
            train_global_mask=global_mask_local_core,
            train_y_ds=y_local_core_ds,
            train_domain_y=None,
            val_x=(x_local[val_idx_local] if use_val_local and val_idx_local is not None else None),
            val_m=(m_local[val_idx_local] if use_val_local and val_idx_local is not None else None),
            val_c=(c_local[val_idx_local] if use_val_local and val_idx_local is not None else None),
            val_global_x=(
                global_x_local[val_idx_local]
                if use_val_local and val_idx_local is not None and global_x_local is not None
                else None
            ),
            val_global_mask=(
                global_mask_local[val_idx_local]
                if use_val_local and val_idx_local is not None and global_mask_local is not None
                else None
            ),
            val_y=(y_local[val_idx_local] if use_val_local and val_idx_local is not None else None),
            candidate_view_weight=float(args.view_consistency_weight),
            candidate_seed_offset=max(0, int(seed_base - args.seed)),
            candidate_use_global_dual_view=False,
        )
        return model, best_val_score

    def select_cell_branch_fusion_with_inner_cv() -> Tuple[float, float, Dict[str, float], float, float, Dict[str, float], Dict[str, float], str]:
        return select_cell_branch_fusion_with_inner_cv_impl(
            x_train=x_train,
            m_train=m_train,
            c_train=c_train,
            global_x_train=global_x_train,
            global_mask_train=global_mask_train,
            y_train=y_train,
            train_groups=train_groups,
            cell_branch_train=cell_branch_train,
            args=args,
            n_classes=n_classes,
            cell_branch_alpha_candidates=cell_branch_alpha_candidates,
            fit_gene_state_model_manual=fit_gene_state_model_manual,
            fit_cell_branch_model=fit_cell_branch_model,
            build_grouped_inner_cv_splits=build_grouped_inner_cv_splits,
            patient_tensor_dataset_cls=PatientTensorDataset,
            data_loader_cls=DataLoader,
            collect_loader_predictions=collect_loader_predictions,
            aggregate_group_predictions=aggregate_group_predictions,
            subset_cell_branch_dataset_by_groups=subset_cell_branch_dataset_by_groups,
            group_cell_branch_dataset_by_patient=group_cell_branch_dataset_by_patient,
            collect_grouped_loader_predictions=collect_grouped_loader_predictions,
            align_grouped_prediction_matrices=align_grouped_prediction_matrices,
            fit_temperature_from_probs=fit_temperature_from_probs,
            apply_temperature_to_probs=apply_temperature_to_probs,
            select_best_prob_fusion_alpha=select_best_prob_fusion_alpha,
            device=device,
            loss_fn=loss_fn,
        )

    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0) if val_ds is not None else None

    if args.cell_branch_late_fusion:
        return run_cell_branch_late_fusion_impl(
            args=args,
            use_val_split=use_val_split,
            val_loader=val_loader,
            te_loader=te_loader,
            device=device,
            loss_fn=loss_fn,
            n_classes=n_classes,
            test_groups=test_groups,
            val_idx=val_idx,
            train_groups=train_groups,
            cell_branch_train_fit=cell_branch_train_fit,
            cell_branch_val_fit=cell_branch_val_fit,
            cell_branch_test_fit=cell_branch_test_fit,
            cell_branch_alpha_candidates=cell_branch_alpha_candidates,
            fit_model_with_view_selection=fit_model_with_view_selection,
            fit_cell_branch_model=fit_cell_branch_model,
            select_cell_branch_fusion_with_inner_cv=select_cell_branch_fusion_with_inner_cv,
            patient_tensor_dataset_cls=PatientTensorDataset,
            data_loader_cls=DataLoader,
            collect_loader_predictions=collect_loader_predictions,
            aggregate_group_predictions=aggregate_group_predictions,
            collect_grouped_loader_predictions=collect_grouped_loader_predictions,
            align_grouped_prediction_matrices=align_grouped_prediction_matrices,
            select_best_prob_fusion_alpha=select_best_prob_fusion_alpha,
            apply_temperature_to_probs=apply_temperature_to_probs,
            build_prediction_dataframe_from_probs=build_prediction_dataframe_from_probs,
            dataset_name=dataset_name,
            label_names=list(label_names) if label_names is not None else None,
            fold=int(current_fold),
            cell_branch_regulons=(list(cell_branch_regulons) if cell_branch_regulons is not None else None),
        )

    if args.global_cell_late_fusion:
        gene_state_model, gene_state_val_score, gene_state_view_weight, gene_state_view_mode, gene_state_candidate_scores = fit_model_with_view_selection(False)
        dual_model, dual_val_score, dual_view_weight, dual_view_mode, dual_candidate_scores = fit_model_with_view_selection(True)

        if val_loader is not None:
            val_gene_state_probs, val_y, _ = collect_loader_predictions(gene_state_model, val_loader, device, loss_fn)
            val_dual_probs, val_y_dual, _ = collect_loader_predictions(dual_model, val_loader, device, loss_fn)
            if not np.array_equal(val_y, val_y_dual):
                raise RuntimeError("Late fusion validation labels did not align between gene-state and dual-view models.")
            selected_alpha, selected_alpha_score, alpha_scores = select_best_prob_fusion_alpha(
                y_true=val_y,
                probs_a=val_gene_state_probs,
                probs_b=val_dual_probs,
                n_classes=n_classes,
                alphas=fusion_alpha_candidates,
                metric_name=args.early_stop_metric,
            )
        else:
            selected_alpha = 0.0
            selected_alpha_score = float("-inf")
            alpha_scores = {"0.000": 0.0}

        test_gene_state_probs, test_y, test_gene_state_losses = collect_loader_predictions(gene_state_model, te_loader, device, loss_fn)
        test_dual_probs, test_y_dual, test_dual_losses = collect_loader_predictions(dual_model, te_loader, device, loss_fn)
        if not np.array_equal(test_y, test_y_dual):
            raise RuntimeError("Late fusion test labels did not align between gene-state and dual-view models.")
        blended_probs = (1.0 - selected_alpha) * test_gene_state_probs + selected_alpha * test_dual_probs
        test_metrics, test_pred_df = build_prediction_dataframe_from_probs(
            probs=blended_probs,
            y_true=test_y,
            n_classes=n_classes,
            groups=test_groups,
        )
        true_probs = blended_probs[np.arange(blended_probs.shape[0]), test_y.astype(np.int64)]
        test_metrics["loss"] = float(-np.log(np.clip(true_probs, 1e-8, 1.0)).mean())
        test_metrics["selected_pooling_mode"] = "late_fusion_prob"
        test_metrics["selected_fusion_alpha"] = float(selected_alpha)
        test_metrics["selected_fusion_val_score"] = float(selected_alpha_score) if np.isfinite(selected_alpha_score) else float("nan")
        test_metrics["gene_state_selected_view_consistency_weight"] = float(gene_state_view_weight)
        test_metrics["dual_selected_view_consistency_weight"] = float(dual_view_weight)
        test_metrics["gene_state_view_consistency_selection_mode"] = str(gene_state_view_mode)
        test_metrics["dual_view_consistency_selection_mode"] = str(dual_view_mode)
        test_metrics["gene_state_selected_val_score"] = float(gene_state_val_score) if np.isfinite(gene_state_val_score) else float("nan")
        test_metrics["dual_selected_val_score"] = float(dual_val_score) if np.isfinite(dual_val_score) else float("nan")
        test_metrics["gene_state_test_loss"] = float(np.mean(test_gene_state_losses)) if test_gene_state_losses else float("nan")
        test_metrics["dual_test_loss"] = float(np.mean(test_dual_losses)) if test_dual_losses else float("nan")
        for key, value in gene_state_candidate_scores.items():
            test_metrics[f"gene_state_view_consistency_val_{key}"] = float(value)
        for key, value in dual_candidate_scores.items():
            test_metrics[f"dual_view_consistency_val_{key}"] = float(value)
        for key, value in alpha_scores.items():
            test_metrics[f"late_fusion_alpha_val_{key}"] = float(value)
        return test_metrics, test_pred_df

    model, best_val_score, selected_view_weight, view_selection_mode, candidate_val_scores = fit_model_with_view_selection(
        bool(args.global_cell_dual_view),
    )
    test_metrics, test_pred_df = evaluate_model(
        model=model,
        loader=te_loader,
        device=device,
        criterion=loss_fn,
        n_classes=n_classes,
        groups=test_groups,
    )
    test_metrics["selected_pooling_mode"] = "dot"
    test_metrics["selected_view_consistency_weight"] = float(selected_view_weight)
    test_metrics["view_consistency_selection_mode"] = str(view_selection_mode)
    for key, value in candidate_val_scores.items():
        test_metrics[f"view_consistency_val_{key}"] = float(value)
    if use_val_split and np.isfinite(best_val_score):
        test_metrics["selected_val_score"] = float(best_val_score)
    # Only outer held-out folds receive instance metadata. Inner CV is used
    # solely for state-view selection and must never emit importance scores.
    if (
        test_instances is not None
        and feature_names is not None
        and dataset_name is not None
        and label_names is not None
    ):
        write_heldout_gene_importance(
            model=model,
            x_test=x_test,
            m_test=m_test,
            c_test=c_test,
            y_test=y_test,
            test_instances=test_instances,
            feature_names=feature_names,
            dataset_name=dataset_name,
            label_names=label_names,
            fold=current_fold,
            output_root=str(args.gene_importance_output_dir),
            batch_size=int(args.gene_importance_batch_size),
            device=device,
        )
        if str(args.gene_set_attenuation_output_dir) and str(args.gene_set_attenuation_plan):
            write_cross_fitted_gene_set_attenuation(
                model=model, x_train=x_train, m_train=m_train, x_test=x_test, m_test=m_test, c_test=c_test,
                y_test=y_test, test_instances=test_instances, feature_names=feature_names, dataset_name=dataset_name,
                label_names=label_names, fold=current_fold, plan_path=str(args.gene_set_attenuation_plan),
                output_root=str(args.gene_set_attenuation_output_dir), batch_size=int(args.gene_set_attenuation_batch_size), device=device,
            )
    return test_metrics, test_pred_df


def run_dataset(cfg: DatasetConfig, args: argparse.Namespace) -> Dict[str, object]:
    args = argparse.Namespace(**vars(args))
    print(f"\n===== Dataset: {cfg.name} =====")
    print(f"Loading {cfg.path}")
    use_external_manifest = str(cfg.path).endswith(".json")
    use_minimal_h5_path = cfg.name.startswith("Allen_RA_") and args.state_source != "scgpt"
    obs_names_ref = None
    if use_external_manifest:
        (
            cell_expr,
            cell_meta,
            genes,
            patient_label,
            patient_fold,
            valid_idx,
            resolved_celltype_col,
            n_obs_total,
            obs_names_ref,
        ) = load_external_manifest_parts(cfg.path, args)
        print(f"Using external manifest celltype column: {resolved_celltype_col}")
    elif use_minimal_h5_path:
        obs_columns = get_obs_columns_h5(cfg.path)
        resolved_celltype_col = resolve_celltype_column(cfg, obs_columns, args)
        print(f"Using celltype column: {resolved_celltype_col}")
        required_obs_cols = [
            cfg.instance_col,
            cfg.split_group_col,
            resolved_celltype_col,
            cfg.label_col,
            cfg.fold_col,
        ]
        seen_cols = set()
        obs_cols = []
        for col in required_obs_cols:
            if col not in seen_cols:
                seen_cols.add(col)
                obs_cols.append(col)

        x_sparse, obs_df, genes = load_minimal_h5ad_parts(cfg.path, obs_cols=obs_cols)
        if args.max_cells > 0 and x_sparse.shape[0] > args.max_cells:
            rng = np.random.default_rng(args.seed)
            idx = np.sort(rng.choice(x_sparse.shape[0], size=args.max_cells, replace=False))
            x_sparse = x_sparse[idx]
            obs_df = obs_df.iloc[idx].reset_index(drop=True)
            print(f"Subsampled to {x_sparse.shape[0]} cells for smoke/debug.")
        n_obs_total = int(x_sparse.shape[0])
        cell_expr, cell_meta, genes, patient_label, patient_fold, valid_idx = build_cell_level_data_from_parts(
            x_sparse,
            obs_df,
            genes,
            cfg,
            celltype_col=resolved_celltype_col,
        )
        del obs_df
    else:
        adata = ad.read_h5ad(cfg.path, backed="r")
        resolved_celltype_col = resolve_celltype_column(cfg, list(adata.obs.columns), args)
        print(f"Using celltype column: {resolved_celltype_col}")

        if args.max_cells > 0 and adata.n_obs > args.max_cells:
            rng = np.random.default_rng(args.seed)
            idx = np.sort(rng.choice(adata.n_obs, size=args.max_cells, replace=False))
            adata = adata[idx].to_memory()
            print(f"Subsampled to {adata.n_obs} cells for smoke/debug.")

        n_obs_total = int(adata.n_obs)
        obs_names_ref = np.asarray(adata.obs_names.astype(str), dtype=object)
        cell_expr, cell_meta, genes, patient_label, patient_fold, valid_idx = build_cell_level_data(
            adata,
            cfg,
            celltype_col=resolved_celltype_col,
        )

    # Preserve stable cell identifiers for optional post-hoc cell-level XAI.
    # They are metadata only and are never passed into either predictor.
    cell_meta = cell_meta.copy()
    if obs_names_ref is not None and int(np.max(valid_idx, initial=-1)) < len(obs_names_ref):
        cell_meta["cell_id"] = np.asarray(obs_names_ref, dtype=object)[valid_idx].astype(str)
    else:
        cell_meta["cell_id"] = np.asarray(
            [f"{cfg.name}::cell_{idx}" for idx in range(cell_meta.shape[0])],
            dtype=object,
        )

    all_celltypes = sorted(cell_meta["celltype"].unique().tolist())
    all_instances = sorted(patient_label.index.tolist())
    labels = sorted(patient_label.astype(str).unique().tolist())
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    use_variance = str(args.pseudobulk_stats) == "mean_var"

    state_feature_mode, state_top_genes, state_high_quantile = get_effective_state_hparams(cfg.name, args)
    effective_state_split_bins = get_effective_state_split_bins(state_feature_mode, args)
    cell_branch_cfg = get_effective_cell_branch_hparams(cfg.name, args)
    args.cell_branch_crop_size = int(cell_branch_cfg["crop_size"])
    args.cell_branch_train_crops = int(cell_branch_cfg["train_crops"])
    args.cell_branch_test_crops = int(cell_branch_cfg["test_crops"])
    args.cell_branch_sampling = str(cell_branch_cfg["sampling"])
    args.cell_branch_hybrid_stratified_frac = float(cell_branch_cfg["hybrid_stratified_frac"])
    args.cell_branch_early_stop_metric = str(cell_branch_cfg["early_stop_metric"])
    args.cell_branch_default_profile = str(cell_branch_cfg["profile"])
    state_selection_candidates = (
        build_state_selection_candidates(args)
        if str(args.state_select_mode) in {"inner_cv", "train_patient_gate"}
        else []
    )
    scgpt_state_expr = None
    if (
        args.state_source == "scgpt"
        and (
            state_feature_mode != "none"
            or any(candidate.state_feature_mode != "none" for candidate in state_selection_candidates)
        )
    ):
        scgpt_state_expr = load_scgpt_state_matrix(
            cfg=cfg,
            n_obs_expected=n_obs_total,
            valid_idx=valid_idx,
            ref_obs_names=obs_names_ref,
        )
    if not use_minimal_h5_path and not use_external_manifest:
        try:
            adata.file.close()
        except Exception:
            pass
        del adata

    def prepare_fold_arrays(
        train_patients_local: Sequence[str],
        test_patients_local: Sequence[str],
        *,
        fold_state_feature_mode: str,
        fold_state_high_quantile: float,
        fold_state_label_orient: bool,
        fold_test_multicrop_views: int,
        seed_train: int,
        seed_test: int,
    ) -> PreparedFoldArrays:
        fold_effective_state_split_bins = get_effective_state_split_bins(fold_state_feature_mode, args)

        tr_cell_mask = cell_meta["instance"].isin(train_patients_local).to_numpy()
        te_cell_mask = cell_meta["instance"].isin(test_patients_local).to_numpy()

        tr_cell_expr = cell_expr[tr_cell_mask]
        te_cell_expr = cell_expr[te_cell_mask]
        tr_state_input = scgpt_state_expr[tr_cell_mask] if scgpt_state_expr is not None else tr_cell_expr
        te_state_input = scgpt_state_expr[te_cell_mask] if scgpt_state_expr is not None else te_cell_expr
        tr_cell_meta = cell_meta.loc[tr_cell_mask].reset_index(drop=True)
        te_cell_meta = cell_meta.loc[te_cell_mask].reset_index(drop=True)
        tr_cell_weights = None
        te_cell_weights = None
        tr_group_scalars = None
        te_group_scalars = None
        cell_branch_train_data = None
        cell_branch_test_data = None
        cell_branch_regulons: List[str] = []

        if fold_state_feature_mode != "none":
            state_models = fit_celltype_state_models(
                x_cells=tr_state_input,
                cell_df=tr_cell_meta,
                top_genes=state_top_genes,
                min_cells=args.state_min_cells,
                high_quantile=fold_state_high_quantile,
                split_bins=fold_effective_state_split_bins if fold_effective_state_split_bins > 1 else 2,
                patient_label=patient_label.loc[list(train_patients_local)],
                label_orient=fold_state_label_orient,
            )
            tr_state_features = compute_celltype_state_cell_features(
                tr_state_input,
                tr_cell_meta,
                state_models,
            )
            te_state_features = compute_celltype_state_cell_features(
                te_state_input,
                te_cell_meta,
                state_models,
            )
            if fold_state_feature_mode == "pc1_highfrac":
                tr_group_scalars = {
                    "state_high_frac": tr_state_features["state_high"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_features["state_high"],
                }
            elif fold_state_feature_mode == "pc1_dualstats":
                tr_group_scalars = {
                    "state_high_frac": tr_state_features["state_high"],
                    "state_high_score_mean": tr_state_features["state_high_score"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_features["state_high"],
                    "state_high_score_mean": te_state_features["state_high_score"],
                }
            elif fold_state_feature_mode in {"pc1_dualstats_topmean", "pc1_dualstats_topmean_proto_margin"}:
                tr_group_scalars = {
                    "state_high_frac": tr_state_features["state_high"],
                    "state_high_raw_mean": tr_state_features["state_high_raw_score"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_features["state_high"],
                    "state_high_raw_mean": te_state_features["state_high_raw_score"],
                }
            elif fold_state_feature_mode in {"pc1_dualstats_topmean_signal_topk", "pc1_dualstats_topmean_signal_softtopk"}:
                celltype_weights = build_state_signal_celltype_weights(
                    cell_df=tr_cell_meta,
                    state_models=state_models,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[list(train_patients_local)],
                    top_k=args.state_signal_topk,
                    min_patients=args.state_signal_min_patients,
                    weighting="binary" if fold_state_feature_mode == "pc1_dualstats_topmean_signal_topk" else "soft",
                )
                tr_state_weighted = apply_state_signal_weights(tr_cell_meta, tr_state_features, celltype_weights)
                te_state_weighted = apply_state_signal_weights(te_cell_meta, te_state_features, celltype_weights)
                tr_group_scalars = {
                    "state_high_frac": tr_state_weighted["state_high"],
                    "state_high_raw_mean": tr_state_weighted["state_high_raw_score"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_weighted["state_high"],
                    "state_high_raw_mean": te_state_weighted["state_high_raw_score"],
                }
            elif fold_state_feature_mode == "pc1_state_split":
                tr_cell_meta = apply_state_split_celltypes(tr_cell_meta, tr_state_features)
                te_cell_meta = apply_state_split_celltypes(te_cell_meta, te_state_features)
            elif fold_state_feature_mode == "pc1_state_split_topk":
                split_celltypes = select_state_split_celltypes(
                    tr_cell_meta,
                    state_models,
                    top_k=args.state_split_topk,
                    min_patients=args.state_split_min_patients,
                    selection_mode=args.state_split_select_mode,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[list(train_patients_local)],
                )
                tr_cell_meta = apply_state_split_celltypes(
                    tr_cell_meta,
                    tr_state_features,
                    split_celltypes=split_celltypes,
                )
                te_cell_meta = apply_state_split_celltypes(
                    te_cell_meta,
                    te_state_features,
                    split_celltypes=split_celltypes,
                )
            elif fold_state_feature_mode == "pc1_state_multisplit_topk":
                split_celltypes = select_state_split_celltypes(
                    tr_cell_meta,
                    state_models,
                    top_k=args.state_split_topk,
                    min_patients=args.state_split_min_patients,
                    selection_mode=args.state_split_select_mode,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[list(train_patients_local)],
                )
                tr_cell_meta = apply_state_split_celltypes(
                    tr_cell_meta,
                    tr_state_features,
                    split_celltypes=split_celltypes,
                    split_bins=fold_effective_state_split_bins,
                )
                te_cell_meta = apply_state_split_celltypes(
                    te_cell_meta,
                    te_state_features,
                    split_celltypes=split_celltypes,
                    split_bins=fold_effective_state_split_bins,
                )
            elif fold_state_feature_mode in {"shared_prototype", "shared_prototype_dualstats_topmean"}:
                if fold_state_feature_mode == "shared_prototype_dualstats_topmean":
                    tr_group_scalars = {
                        "state_high_frac": tr_state_features["state_high"],
                        "state_high_raw_mean": tr_state_features["state_high_raw_score"],
                    }
                    te_group_scalars = {
                        "state_high_frac": te_state_features["state_high"],
                        "state_high_raw_mean": te_state_features["state_high_raw_score"],
                    }
                shared_proto_model = fit_shared_prototype_model(
                    x_cells=tr_state_input,
                    top_features=args.shared_prototype_top_features,
                    max_fit_cells=args.shared_prototype_fit_max_cells,
                    n_prototypes=args.shared_prototype_k,
                    pca_dim=args.shared_prototype_pca_dim,
                    seed=seed_train,
                )
                if not shared_proto_model:
                    raise RuntimeError(
                        "Failed to fit shared prototype model. "
                        "Try reducing --shared-prototype-k or increasing the available training cells."
                    )
                tr_shared_proto_features = compute_shared_prototype_cell_features(
                    tr_state_input,
                    shared_proto_model,
                )
                te_shared_proto_features = compute_shared_prototype_cell_features(
                    te_state_input,
                    shared_proto_model,
                )
                tr_cell_meta = apply_shared_prototype_labels(
                    tr_cell_meta,
                    tr_shared_proto_features,
                    token_prefix=args.shared_prototype_token_prefix,
                )
                te_cell_meta = apply_shared_prototype_labels(
                    te_cell_meta,
                    te_shared_proto_features,
                    token_prefix=args.shared_prototype_token_prefix,
                )
            elif fold_state_feature_mode in {"prototype_split_topk", "prototype_split_topk_dualstats_topmean"}:
                if fold_state_feature_mode == "prototype_split_topk_dualstats_topmean":
                    tr_group_scalars = {
                        "state_high_frac": tr_state_features["state_high"],
                        "state_high_raw_mean": tr_state_features["state_high_raw_score"],
                    }
                    te_group_scalars = {
                        "state_high_frac": te_state_features["state_high"],
                        "state_high_raw_mean": te_state_features["state_high_raw_score"],
                    }
                prototype_celltypes = select_state_split_celltypes(
                    tr_cell_meta,
                    state_models,
                    top_k=args.prototype_topk,
                    min_patients=args.prototype_min_patients,
                    selection_mode=args.prototype_select_mode,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[list(train_patients_local)],
                )
                prototype_models = fit_celltype_prototype_models(
                    x_cells=tr_state_input,
                    cell_df=tr_cell_meta,
                    selected_celltypes=prototype_celltypes,
                    top_genes=args.prototype_top_genes,
                    min_cells=args.prototype_min_cells,
                    n_prototypes=args.prototype_k,
                    pca_dim=args.prototype_pca_dim,
                    seed=seed_train,
                )
                modeled_prototype_celltypes = set(map(str, prototype_models.keys()))
                tr_prototype_features = compute_celltype_prototype_cell_features(
                    tr_state_input,
                    tr_cell_meta,
                    prototype_models,
                )
                te_prototype_features = compute_celltype_prototype_cell_features(
                    te_state_input,
                    te_cell_meta,
                    prototype_models,
                )
                tr_cell_meta = apply_prototype_split_celltypes(
                    tr_cell_meta,
                    tr_prototype_features,
                    split_celltypes=modeled_prototype_celltypes,
                )
                te_cell_meta = apply_prototype_split_celltypes(
                    te_cell_meta,
                    te_prototype_features,
                    split_celltypes=modeled_prototype_celltypes,
                )

        if str(args.gene_state_mode) != "none":
            tr_cell_meta, te_cell_meta, tr_gene_state_features, te_gene_state_features = apply_shared_state_tokenization(
                train_state_input=tr_state_input,
                test_state_input=te_state_input,
                train_cell_meta=tr_cell_meta,
                test_cell_meta=te_cell_meta,
                args=args,
                seed=seed_train,
                select_top_variable_genes_fn=_select_top_variable_genes,
            )
            if fold_state_feature_mode == "pc1_dualstats_topmean_proto_margin":
                if not tr_gene_state_features or not te_gene_state_features:
                    raise RuntimeError("Prototype margin features requested, but gene-state features were unavailable.")
                if tr_group_scalars is None:
                    tr_group_scalars = {}
                if te_group_scalars is None:
                    te_group_scalars = {}
                tr_group_scalars = dict(tr_group_scalars)
                te_group_scalars = dict(te_group_scalars)
                tr_group_scalars["prototype_margin_mean"] = np.asarray(
                    tr_gene_state_features["prototype_margin"],
                    dtype=np.float32,
                )
                te_group_scalars["prototype_margin_mean"] = np.asarray(
                    te_gene_state_features["prototype_margin"],
                    dtype=np.float32,
                )
            tr_gene_state_weights = compute_gene_state_cell_weights(tr_gene_state_features, args)
            te_gene_state_weights = compute_gene_state_cell_weights(te_gene_state_features, args)
            if tr_gene_state_weights is not None:
                tr_cell_weights = np.asarray(tr_gene_state_weights, dtype=np.float32)
            if te_gene_state_weights is not None:
                te_cell_weights = np.asarray(te_gene_state_weights, dtype=np.float32)

        cell_branch_train_data, cell_branch_test_data, cell_branch_regulons = prepare_cell_branch_fold_datasets(
            enabled=bool(args.cell_branch_late_fusion),
            tr_cell_expr=tr_cell_expr,
            te_cell_expr=te_cell_expr,
            tr_cell_meta=tr_cell_meta,
            te_cell_meta=te_cell_meta,
            genes=genes,
            label_to_idx=label_to_idx,
            args=args,
            seed_train=seed_train,
            seed_test=seed_test,
            build_cell_level_regulon_features=build_cell_level_regulon_features,
            build_cell_level_raw_hvg_features=build_cell_level_raw_hvg_features,
            build_cell_branch_dataset=build_cell_branch_dataset,
        )

        if args.train_resample_mode != "none" and args.train_resample_k > 0:
            tr_mean_expr, tr_var_expr, tr_meta = build_train_resampled_pseudobulk(
                x_cells=tr_cell_expr,
                cell_df=tr_cell_meta,
                mode=args.train_resample_mode,
                fraction=args.train_resample_fraction,
                num_variants=args.train_resample_k,
                seed=seed_train,
                keep_original=args.train_keep_original,
                resample_scope=args.resample_scope,
                hybrid_min_cells=args.resample_hybrid_min_cells,
                hybrid_patient_min_cells=args.resample_hybrid_patient_min_cells,
                hybrid_min_train_patients=args.resample_hybrid_min_train_patients,
                include_variance=use_variance,
                cell_weights=tr_cell_weights,
                group_scalar_values=tr_group_scalars,
            )
        else:
            tr_mean_expr, tr_var_expr, tr_meta = aggregate_pseudobulk_from_cells(
                tr_cell_expr,
                tr_cell_meta,
                include_variance=use_variance,
                cell_weights=tr_cell_weights,
                group_scalar_values=tr_group_scalars,
            )

        if fold_test_multicrop_views > 1:
            te_mean_expr, te_var_expr, te_meta = build_test_multicrop_pseudobulk(
                x_cells=te_cell_expr,
                cell_df=te_cell_meta,
                fraction=args.test_multicrop_fraction,
                num_views=fold_test_multicrop_views,
                seed=seed_test,
                keep_original=args.test_multicrop_keep_original,
                resample_scope=args.resample_scope,
                hybrid_min_cells=args.resample_hybrid_min_cells,
                hybrid_patient_min_cells=args.resample_hybrid_patient_min_cells,
                hybrid_min_train_patients=args.resample_hybrid_min_train_patients,
                include_variance=use_variance,
                cell_weights=te_cell_weights,
                group_scalar_values=te_group_scalars,
            )
        else:
            te_mean_expr, te_var_expr, te_meta = aggregate_pseudobulk_from_cells(
                te_cell_expr,
                te_cell_meta,
                include_variance=use_variance,
                cell_weights=te_cell_weights,
                group_scalar_values=te_group_scalars,
            )

        if fold_state_feature_mode in {
            "pc1_dualstats_topmean",
            "pc1_dualstats_topmean_proto_margin",
            "pc1_dualstats_topmean_signal_topk",
            "pc1_dualstats_topmean_signal_softtopk",
            "shared_prototype_dualstats_topmean",
        }:
            for meta_df in (tr_meta, te_meta):
                if "state_high_frac" in meta_df.columns and "state_high_raw_mean" in meta_df.columns:
                    frac = meta_df["state_high_frac"].to_numpy(dtype=np.float32)
                    raw = meta_df["state_high_raw_mean"].to_numpy(dtype=np.float32)
                    top_mean = np.zeros_like(frac)
                    valid = frac > 1e-6
                    top_mean[valid] = raw[valid] / frac[valid]
                    meta_df["state_top_quantile_mean"] = top_mean

        tr_mean_expr, tr_var_expr, tr_meta = filter_pseudobulk_by_min_cells(
            tr_mean_expr,
            tr_var_expr,
            tr_meta,
            min_cells=args.min_cells_per_pseudobulk,
        )
        te_mean_expr, te_var_expr, te_meta = filter_pseudobulk_by_min_cells(
            te_mean_expr,
            te_var_expr,
            te_meta,
            min_cells=args.min_cells_per_pseudobulk,
        )

        if str(args.feature_backbone) == "raw_hvg":
            tr_feat, te_feat = build_stat_enhanced_raw_hvg_features(
                train_mean_expr=tr_mean_expr,
                test_mean_expr=te_mean_expr,
                train_var_expr=tr_var_expr,
                test_var_expr=te_var_expr,
                genes=genes,
                top_genes=args.raw_hvg_top_genes,
                normalization=args.raw_hvg_normalization,
            )
        else:
            tr_feat, te_feat = build_stat_enhanced_regulon_features(
                train_mean_expr=tr_mean_expr,
                test_mean_expr=te_mean_expr,
                train_var_expr=tr_var_expr,
                test_var_expr=te_var_expr,
                genes=genes,
                dorothea_levels=args.dorothea_levels,
                tmin=args.tmin,
                top_regulons=args.top_regulons,
            )
        state_cols = [
            col for col in state_feature_columns(fold_state_feature_mode)
            if col in tr_meta.columns and col in te_meta.columns
        ]
        if state_cols:
            tr_state = tr_meta[state_cols].to_numpy(dtype=np.float32)
            te_state = te_meta[state_cols].to_numpy(dtype=np.float32)
            state_mu = tr_state.mean(axis=0, keepdims=True)
            state_sigma = tr_state.std(axis=0, keepdims=True)
            state_sigma[state_sigma < 1e-6] = 1.0
            tr_state = (tr_state - state_mu) / state_sigma
            te_state = (te_state - state_mu) / state_sigma
            tr_state = apply_state_feature_count_shrinkage(
                tr_state,
                tr_meta,
                prior_cells=args.state_feature_count_shrinkage_prior,
            )
            te_state = apply_state_feature_count_shrinkage(
                te_state,
                te_meta,
                prior_cells=args.state_feature_count_shrinkage_prior,
            )
            tr_feat = pd.concat(
                [tr_feat.reset_index(drop=True), pd.DataFrame(tr_state, columns=state_cols)],
                axis=1,
            )
            te_feat = pd.concat(
                [te_feat.reset_index(drop=True), pd.DataFrame(te_state, columns=state_cols)],
                axis=1,
            )

        global_x_tr = None
        global_mask_tr = None
        global_x_te = None
        global_mask_te = None
        if args.append_global_cell_token or args.global_cell_dual_view or args.global_cell_late_fusion:
            raise NotImplementedError("state_select_mode currently supports the gene-state celltype-token path only.")

        tr_unit_label = tr_meta.groupby("instance", observed=True)["label"].agg(majority_vote)
        te_unit_label = te_meta.groupby("instance", observed=True)["label"].agg(majority_vote)
        tr_pat_order = sorted(tr_unit_label.index.tolist())
        te_pat_order = sorted(te_unit_label.index.tolist())
        fold_celltypes = sorted(set(tr_meta["celltype"]).union(set(te_meta["celltype"])))

        x_tr, m_tr, c_tr = build_patient_tensors(
            tr_feat,
            tr_meta,
            tr_pat_order,
            fold_celltypes,
        )
        x_te, m_te, c_te = build_patient_tensors(
            te_feat,
            te_meta,
            te_pat_order,
            fold_celltypes,
        )

        y_tr = np.asarray([label_to_idx[tr_unit_label[p]] for p in tr_pat_order], dtype=np.int64)
        y_te = np.asarray([label_to_idx[te_unit_label[p]] for p in te_pat_order], dtype=np.int64)
        tr_unit_base = tr_meta.groupby("instance", observed=True)["base_instance"].agg(majority_vote)
        te_unit_base = te_meta.groupby("instance", observed=True)["base_instance"].agg(majority_vote)
        train_groups = np.asarray([str(tr_unit_base[p]) for p in tr_pat_order], dtype=object)
        test_groups = np.asarray([str(te_unit_base[p]) for p in te_pat_order], dtype=object)

        tr_valid = m_tr.sum(axis=1) > 0.0
        te_valid = m_te.sum(axis=1) > 0.0
        test_instances = np.asarray(te_pat_order, dtype=object)[te_valid]
        feature_names = tr_feat.columns.astype(str).tolist()
        x_tr, m_tr, c_tr, y_tr, train_groups = x_tr[tr_valid], m_tr[tr_valid], c_tr[tr_valid], y_tr[tr_valid], train_groups[tr_valid]
        x_te, m_te, c_te, y_te, test_groups = x_te[te_valid], m_te[te_valid], c_te[te_valid], y_te[te_valid], test_groups[te_valid]
        if cell_branch_train_data is not None:
            cell_branch_train_data = subset_cell_branch_dataset_by_groups(
                cell_branch_train_data,
                np.unique(train_groups.astype(str)),
            )
        if cell_branch_test_data is not None:
            cell_branch_test_data = subset_cell_branch_dataset_by_groups(
                cell_branch_test_data,
                np.unique(test_groups.astype(str)),
            )

        return PreparedFoldArrays(
            x_train=x_tr,
            m_train=m_tr,
            c_train=c_tr,
            y_train=y_tr,
            train_groups=train_groups,
            x_test=x_te,
            m_test=m_te,
            c_test=c_te,
            y_test=y_te,
            test_groups=test_groups,
            celltypes=fold_celltypes,
            global_x_train=global_x_tr,
            global_mask_train=global_mask_tr,
            global_x_test=global_x_te,
            global_mask_test=global_mask_te,
            cell_branch_train=cell_branch_train_data,
            cell_branch_test=cell_branch_test_data,
            cell_branch_regulons=cell_branch_regulons,
            state_feature_mode=str(fold_state_feature_mode),
            state_top_genes=int(state_top_genes),
            state_high_quantile=float(fold_state_high_quantile),
            state_label_orient=bool(fold_state_label_orient),
            test_multicrop_views=int(fold_test_multicrop_views),
            effective_state_split_bins=int(fold_effective_state_split_bins),
        )

    def select_state_candidate_with_inner_cv(
        train_patients_local: Sequence[str],
        *,
        outer_fold: int,
        outer_fold_seed: int,
    ) -> Tuple[StateSelectionCandidate, Dict[str, float], str]:
        selection_metric = resolve_selection_metric(args.state_select_metric, args)
        train_patients_seq = [str(x) for x in train_patients_local]
        inner_labels = np.asarray(
            [label_to_idx[str(patient_label.loc[patient])] for patient in train_patients_seq],
            dtype=np.int64,
        )
        inner_groups = np.asarray(train_patients_seq, dtype=object)
        inner_splits = build_grouped_inner_cv_splits(
            y_train=inner_labels,
            train_groups=inner_groups,
            n_splits=args.state_select_inner_folds,
            seed=outer_fold_seed,
        )
        if not inner_splits:
            return (
                StateSelectionCandidate(
                    state_feature_mode=str(args.state_feature_mode),
                    state_high_quantile=float(args.state_high_quantile),
                    state_label_orient=bool(args.state_label_orient),
                    test_multicrop_views=int(args.test_multicrop_views),
                ),
                {},
                "inner_cv_unavailable_fallback_manual",
            )

        candidate_scores: Dict[str, float] = {}
        for candidate in state_selection_candidates:
            inner_fold_scores: List[float] = []
            candidate_seed_offset = stable_state_candidate_seed_offset(candidate)
            for inner_fold_idx, (inner_tr_idx, inner_val_idx) in enumerate(inner_splits):
                inner_train_patients = [train_patients_seq[i] for i in inner_tr_idx]
                inner_val_patients = [train_patients_seq[i] for i in inner_val_idx]
                seed_base = int(outer_fold_seed) + int(candidate_seed_offset) + 1000 * (inner_fold_idx + 1)
                prepared = prepare_fold_arrays(
                    inner_train_patients,
                    inner_val_patients,
                    fold_state_feature_mode=candidate.state_feature_mode,
                    fold_state_high_quantile=candidate.state_high_quantile,
                    fold_state_label_orient=candidate.state_label_orient,
                    fold_test_multicrop_views=candidate.test_multicrop_views,
                    seed_train=seed_base,
                    seed_test=seed_base + 10000,
                )
                if len(np.unique(prepared.y_train)) < 2 or len(np.unique(prepared.y_test)) < 2:
                    continue
                inner_args = argparse.Namespace(**vars(args))
                inner_args.seed = int(outer_fold_seed) + 200000 + int(candidate_seed_offset) + inner_fold_idx
                metrics, _ = train_one_fold(
                    current_fold=int(outer_fold),
                    x_train=prepared.x_train,
                    m_train=prepared.m_train,
                    c_train=prepared.c_train,
                    global_x_train=prepared.global_x_train,
                    global_mask_train=prepared.global_mask_train,
                    y_train=prepared.y_train,
                    train_groups=prepared.train_groups,
                    cell_branch_train=prepared.cell_branch_train,
                    x_test=prepared.x_test,
                    m_test=prepared.m_test,
                    c_test=prepared.c_test,
                    global_x_test=prepared.global_x_test,
                    global_mask_test=prepared.global_mask_test,
                    y_test=prepared.y_test,
                    test_groups=prepared.test_groups,
                    cell_branch_test=prepared.cell_branch_test,
                    celltypes=prepared.celltypes,
                    args=inner_args,
                )
                inner_fold_scores.append(float(early_stop_score(metrics, selection_metric)))
                del prepared, metrics
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if inner_fold_scores:
                candidate_scores[candidate.short_name()] = float(np.mean(inner_fold_scores))

        if not candidate_scores:
            return (
                StateSelectionCandidate(
                    state_feature_mode=str(args.state_feature_mode),
                    state_high_quantile=float(args.state_high_quantile),
                    state_label_orient=bool(args.state_label_orient),
                    test_multicrop_views=int(args.test_multicrop_views),
                ),
                {},
                "inner_cv_no_scores_fallback_manual",
            )

        best_candidate = max(
            state_selection_candidates,
            key=lambda candidate: candidate_scores.get(candidate.short_name(), float("-inf")),
        )
        return best_candidate, candidate_scores, f"inner_cv_selected_{best_candidate.short_name()}"

    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    fold_metrics: List[Dict[str, float]] = []

    for fold in folds:
        # Re-seed every outer fold so single-fold runs and full 5-fold runs
        # share the same stochastic path for that fold.
        fold_seed = int(args.seed) + int(fold)
        set_seed(fold_seed)
        print(f"\n--- Fold {fold} ---")
        print(f"Fold {fold} seed: {fold_seed}")
        test_patients = patient_fold[patient_fold == fold].index.tolist()
        train_patients = patient_fold[patient_fold != fold].index.tolist()

        if len(test_patients) == 0 or len(train_patients) == 0:
            print(f"Skip fold {fold}: empty split")
            continue

        selected_candidate = StateSelectionCandidate(
            state_feature_mode=str(state_feature_mode),
            state_high_quantile=float(state_high_quantile),
            state_label_orient=bool(args.state_label_orient),
            test_multicrop_views=int(args.test_multicrop_views),
        )
        state_selection_scores: Dict[str, float] = {}
        state_selection_mode = "manual"
        state_select_mode = str(args.state_select_mode)
        use_inner_cv_state_selector = state_select_mode == "inner_cv"
        if state_select_mode == "train_patient_gate":
            threshold = int(args.state_select_train_patient_threshold)
            if threshold <= 0:
                raise ValueError("--state-select-train-patient-threshold must be positive when using train_patient_gate.")
            if len(train_patients) < threshold:
                state_selection_mode = (
                    f"train_patient_gate_manual_lt_{threshold}"
                    f"|train_patients={len(train_patients)}"
                )
                print(
                    f"Fold {fold} state selector: {state_selection_mode}, "
                    f"selected={selected_candidate.short_name()}"
                )
            else:
                use_inner_cv_state_selector = True
                print(
                    f"Fold {fold} state selector: train_patient_gate_inner_cv_ge_{threshold}"
                    f"|train_patients={len(train_patients)}"
                )
        if use_inner_cv_state_selector:
            selected_candidate, state_selection_scores, state_selection_mode = select_state_candidate_with_inner_cv(
                train_patients,
                outer_fold=int(fold),
                outer_fold_seed=fold_seed,
            )
            if state_select_mode == "train_patient_gate":
                state_selection_mode = (
                    f"train_patient_gate_{state_selection_mode}"
                    f"|train_patients={len(train_patients)}"
                )
            print(
                f"Fold {fold} state selector: {state_selection_mode}, "
                f"selected={selected_candidate.short_name()}"
            )
            if state_selection_scores:
                print(
                    "Fold "
                    f"{fold} state selector scores: "
                    + ", ".join(
                        f"{key}={value:.4f}"
                        for key, value in sorted(state_selection_scores.items(), key=lambda kv: kv[1], reverse=True)
                    )
                )

        # Inner-CV candidate training consumes torch/numpy/random RNG state.
        # Re-seed before the outer-fold build/train path so a selected candidate
        # reproduces the same stochastic path as a direct single-fold run.
        set_seed(fold_seed)
        fold_state_feature_mode = str(selected_candidate.state_feature_mode)
        fold_state_high_quantile = float(selected_candidate.state_high_quantile)
        fold_state_label_orient = bool(selected_candidate.state_label_orient)
        fold_test_multicrop_views = int(selected_candidate.test_multicrop_views)
        fold_effective_state_split_bins = get_effective_state_split_bins(fold_state_feature_mode, args)

        tr_cell_mask = cell_meta["instance"].isin(train_patients).to_numpy()
        te_cell_mask = cell_meta["instance"].isin(test_patients).to_numpy()

        tr_cell_expr = cell_expr[tr_cell_mask]
        te_cell_expr = cell_expr[te_cell_mask]
        tr_state_input = scgpt_state_expr[tr_cell_mask] if scgpt_state_expr is not None else tr_cell_expr
        te_state_input = scgpt_state_expr[te_cell_mask] if scgpt_state_expr is not None else te_cell_expr
        tr_cell_meta = cell_meta.loc[tr_cell_mask].reset_index(drop=True)
        te_cell_meta = cell_meta.loc[te_cell_mask].reset_index(drop=True)
        tr_cell_weights = None
        te_cell_weights = None
        tr_group_scalars = None
        te_group_scalars = None
        cell_branch_train_data = None
        cell_branch_test_data = None
        cell_branch_regulons: List[str] = []
        if fold_state_feature_mode != "none":
            state_models = fit_celltype_state_models(
                x_cells=tr_state_input,
                cell_df=tr_cell_meta,
                top_genes=state_top_genes,
                min_cells=args.state_min_cells,
                high_quantile=fold_state_high_quantile,
                split_bins=fold_effective_state_split_bins if fold_effective_state_split_bins > 1 else 2,
                patient_label=patient_label.loc[train_patients],
                label_orient=fold_state_label_orient,
            )
            tr_state_features = compute_celltype_state_cell_features(
                tr_state_input,
                tr_cell_meta,
                state_models,
            )
            te_state_features = compute_celltype_state_cell_features(
                te_state_input,
                te_cell_meta,
                state_models,
            )
            if fold_state_feature_mode == "pc1_highfrac":
                tr_group_scalars = {
                    "state_high_frac": tr_state_features["state_high"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_features["state_high"],
                }
            elif fold_state_feature_mode == "pc1_dualstats":
                tr_group_scalars = {
                    "state_high_frac": tr_state_features["state_high"],
                    "state_high_score_mean": tr_state_features["state_high_score"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_features["state_high"],
                    "state_high_score_mean": te_state_features["state_high_score"],
                }
            elif fold_state_feature_mode in {"pc1_dualstats_topmean", "pc1_dualstats_topmean_proto_margin"}:
                tr_group_scalars = {
                    "state_high_frac": tr_state_features["state_high"],
                    "state_high_raw_mean": tr_state_features["state_high_raw_score"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_features["state_high"],
                    "state_high_raw_mean": te_state_features["state_high_raw_score"],
                }
            elif fold_state_feature_mode in {"pc1_dualstats_topmean_signal_topk", "pc1_dualstats_topmean_signal_softtopk"}:
                celltype_weights = build_state_signal_celltype_weights(
                    cell_df=tr_cell_meta,
                    state_models=state_models,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[train_patients],
                    top_k=args.state_signal_topk,
                    min_patients=args.state_signal_min_patients,
                    weighting="binary" if fold_state_feature_mode == "pc1_dualstats_topmean_signal_topk" else "soft",
                )
                tr_state_weighted = apply_state_signal_weights(tr_cell_meta, tr_state_features, celltype_weights)
                te_state_weighted = apply_state_signal_weights(te_cell_meta, te_state_features, celltype_weights)
                tr_group_scalars = {
                    "state_high_frac": tr_state_weighted["state_high"],
                    "state_high_raw_mean": tr_state_weighted["state_high_raw_score"],
                }
                te_group_scalars = {
                    "state_high_frac": te_state_weighted["state_high"],
                    "state_high_raw_mean": te_state_weighted["state_high_raw_score"],
                }
            elif fold_state_feature_mode == "pc1_state_split":
                tr_cell_meta = apply_state_split_celltypes(tr_cell_meta, tr_state_features)
                te_cell_meta = apply_state_split_celltypes(te_cell_meta, te_state_features)
            elif fold_state_feature_mode == "pc1_state_split_topk":
                split_celltypes = select_state_split_celltypes(
                    tr_cell_meta,
                    state_models,
                    top_k=args.state_split_topk,
                    min_patients=args.state_split_min_patients,
                    selection_mode=args.state_split_select_mode,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[train_patients],
                )
                tr_cell_meta = apply_state_split_celltypes(
                    tr_cell_meta,
                    tr_state_features,
                    split_celltypes=split_celltypes,
                )
                te_cell_meta = apply_state_split_celltypes(
                    te_cell_meta,
                    te_state_features,
                    split_celltypes=split_celltypes,
                )
            elif fold_state_feature_mode == "pc1_state_multisplit_topk":
                split_celltypes = select_state_split_celltypes(
                    tr_cell_meta,
                    state_models,
                    top_k=args.state_split_topk,
                    min_patients=args.state_split_min_patients,
                    selection_mode=args.state_split_select_mode,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[train_patients],
                )
                tr_cell_meta = apply_state_split_celltypes(
                    tr_cell_meta,
                    tr_state_features,
                    split_celltypes=split_celltypes,
                    split_bins=fold_effective_state_split_bins,
                )
                te_cell_meta = apply_state_split_celltypes(
                    te_cell_meta,
                    te_state_features,
                    split_celltypes=split_celltypes,
                    split_bins=fold_effective_state_split_bins,
                )
            elif fold_state_feature_mode in {"shared_prototype", "shared_prototype_dualstats_topmean"}:
                if fold_state_feature_mode == "shared_prototype_dualstats_topmean":
                    tr_group_scalars = {
                        "state_high_frac": tr_state_features["state_high"],
                        "state_high_raw_mean": tr_state_features["state_high_raw_score"],
                    }
                    te_group_scalars = {
                        "state_high_frac": te_state_features["state_high"],
                        "state_high_raw_mean": te_state_features["state_high_raw_score"],
                    }
                shared_proto_model = fit_shared_prototype_model(
                    x_cells=tr_state_input,
                    top_features=args.shared_prototype_top_features,
                    max_fit_cells=args.shared_prototype_fit_max_cells,
                    n_prototypes=args.shared_prototype_k,
                    pca_dim=args.shared_prototype_pca_dim,
                    seed=args.seed + fold,
                )
                if not shared_proto_model:
                    raise RuntimeError(
                        "Failed to fit shared prototype model. "
                        "Try reducing --shared-prototype-k or increasing the available training cells."
                    )
                tr_shared_proto_features = compute_shared_prototype_cell_features(
                    tr_state_input,
                    shared_proto_model,
                )
                te_shared_proto_features = compute_shared_prototype_cell_features(
                    te_state_input,
                    shared_proto_model,
                )
                tr_cell_meta = apply_shared_prototype_labels(
                    tr_cell_meta,
                    tr_shared_proto_features,
                    token_prefix=args.shared_prototype_token_prefix,
                    token_mode=args.shared_prototype_token_mode,
                )
                te_cell_meta = apply_shared_prototype_labels(
                    te_cell_meta,
                    te_shared_proto_features,
                    token_prefix=args.shared_prototype_token_prefix,
                    token_mode=args.shared_prototype_token_mode,
                )
                print(
                    f"Fold {fold} shared prototype tokenization: k={int(args.shared_prototype_k)}, "
                    f"fit_cells={int(shared_proto_model['n_fit_cells'])}, "
                    f"token_prefix={args.shared_prototype_token_prefix}, "
                    f"token_mode={args.shared_prototype_token_mode}"
                )
            elif fold_state_feature_mode in {"prototype_split_topk", "prototype_split_topk_dualstats_topmean"}:
                if fold_state_feature_mode == "prototype_split_topk_dualstats_topmean":
                    tr_group_scalars = {
                        "state_high_frac": tr_state_features["state_high"],
                        "state_high_raw_mean": tr_state_features["state_high_raw_score"],
                    }
                    te_group_scalars = {
                        "state_high_frac": te_state_features["state_high"],
                        "state_high_raw_mean": te_state_features["state_high_raw_score"],
                    }
                prototype_celltypes = select_state_split_celltypes(
                    tr_cell_meta,
                    state_models,
                    top_k=args.prototype_topk,
                    min_patients=args.prototype_min_patients,
                    selection_mode=args.prototype_select_mode,
                    state_features=tr_state_features,
                    patient_label=patient_label.loc[train_patients],
                )
                prototype_models = fit_celltype_prototype_models(
                    x_cells=tr_state_input,
                    cell_df=tr_cell_meta,
                    selected_celltypes=prototype_celltypes,
                    top_genes=args.prototype_top_genes,
                    min_cells=args.prototype_min_cells,
                    n_prototypes=args.prototype_k,
                    pca_dim=args.prototype_pca_dim,
                    seed=args.seed + fold,
                )
                modeled_prototype_celltypes = set(map(str, prototype_models.keys()))
                tr_prototype_features = compute_celltype_prototype_cell_features(
                    tr_state_input,
                    tr_cell_meta,
                    prototype_models,
                )
                te_prototype_features = compute_celltype_prototype_cell_features(
                    te_state_input,
                    te_cell_meta,
                    prototype_models,
                )
                tr_cell_meta = apply_prototype_split_celltypes(
                    tr_cell_meta,
                    tr_prototype_features,
                    split_celltypes=modeled_prototype_celltypes,
                )
                te_cell_meta = apply_prototype_split_celltypes(
                    te_cell_meta,
                    te_prototype_features,
                    split_celltypes=modeled_prototype_celltypes,
                )
                print(
                    f"Fold {fold} prototype split: selected={len(prototype_celltypes)}, "
                    f"modeled={len(modeled_prototype_celltypes)}, k={int(args.prototype_k)}, "
                    f"select_mode={args.prototype_select_mode}"
                )

        if str(args.gene_state_mode) != "none":
            tr_cell_meta, te_cell_meta, tr_gene_state_features, te_gene_state_features = apply_shared_state_tokenization(
                train_state_input=tr_state_input,
                test_state_input=te_state_input,
                train_cell_meta=tr_cell_meta,
                test_cell_meta=te_cell_meta,
                args=args,
                seed=args.seed + fold,
                select_top_variable_genes_fn=_select_top_variable_genes,
            )
            if fold_state_feature_mode == "pc1_dualstats_topmean_proto_margin":
                if not tr_gene_state_features or not te_gene_state_features:
                    raise RuntimeError("Prototype margin features requested, but gene-state features were unavailable.")
                if tr_group_scalars is None:
                    tr_group_scalars = {}
                if te_group_scalars is None:
                    te_group_scalars = {}
                tr_group_scalars = dict(tr_group_scalars)
                te_group_scalars = dict(te_group_scalars)
                tr_group_scalars["prototype_margin_mean"] = np.asarray(
                    tr_gene_state_features["prototype_margin"],
                    dtype=np.float32,
                )
                te_group_scalars["prototype_margin_mean"] = np.asarray(
                    te_gene_state_features["prototype_margin"],
                    dtype=np.float32,
                )
            tr_gene_state_weights = compute_gene_state_cell_weights(tr_gene_state_features, args)
            te_gene_state_weights = compute_gene_state_cell_weights(te_gene_state_features, args)
            if tr_gene_state_weights is not None:
                tr_cell_weights = np.asarray(tr_gene_state_weights, dtype=np.float32)
            if te_gene_state_weights is not None:
                te_cell_weights = np.asarray(te_gene_state_weights, dtype=np.float32)
            print(
                f"Fold {fold} gene-state branch: mode={args.gene_state_mode}, "
                f"k={int(args.shared_prototype_k)}, token_prefix={args.shared_prototype_token_prefix}"
            )

        cell_branch_train_data, cell_branch_test_data, cell_branch_regulons = prepare_cell_branch_fold_datasets(
            enabled=bool(args.cell_branch_late_fusion),
            tr_cell_expr=tr_cell_expr,
            te_cell_expr=te_cell_expr,
            tr_cell_meta=tr_cell_meta,
            te_cell_meta=te_cell_meta,
            genes=genes,
            label_to_idx=label_to_idx,
            args=args,
            seed_train=args.seed + fold,
            seed_test=args.seed + 10000 + fold,
            build_cell_level_regulon_features=build_cell_level_regulon_features,
            build_cell_level_raw_hvg_features=build_cell_level_raw_hvg_features,
            build_cell_branch_dataset=build_cell_branch_dataset,
        )

        if args.train_resample_mode != "none" and args.train_resample_k > 0:
            tr_mean_expr, tr_var_expr, tr_meta = build_train_resampled_pseudobulk(
                x_cells=tr_cell_expr,
                cell_df=tr_cell_meta,
                mode=args.train_resample_mode,
                fraction=args.train_resample_fraction,
                num_variants=args.train_resample_k,
                seed=args.seed + fold,
                keep_original=args.train_keep_original,
                resample_scope=args.resample_scope,
                hybrid_min_cells=args.resample_hybrid_min_cells,
                hybrid_patient_min_cells=args.resample_hybrid_patient_min_cells,
                hybrid_min_train_patients=args.resample_hybrid_min_train_patients,
                include_variance=use_variance,
                cell_weights=tr_cell_weights,
                group_scalar_values=tr_group_scalars,
            )
        else:
            tr_mean_expr, tr_var_expr, tr_meta = aggregate_pseudobulk_from_cells(
                tr_cell_expr,
                tr_cell_meta,
                include_variance=use_variance,
                cell_weights=tr_cell_weights,
                group_scalar_values=tr_group_scalars,
            )
        if fold_test_multicrop_views > 1:
            te_mean_expr, te_var_expr, te_meta = build_test_multicrop_pseudobulk(
                x_cells=te_cell_expr,
                cell_df=te_cell_meta,
                fraction=args.test_multicrop_fraction,
                num_views=fold_test_multicrop_views,
                seed=args.seed + 10000 + fold,
                keep_original=args.test_multicrop_keep_original,
                resample_scope=args.resample_scope,
                hybrid_min_cells=args.resample_hybrid_min_cells,
                hybrid_patient_min_cells=args.resample_hybrid_patient_min_cells,
                hybrid_min_train_patients=args.resample_hybrid_min_train_patients,
                include_variance=use_variance,
                cell_weights=te_cell_weights,
                group_scalar_values=te_group_scalars,
            )
        else:
            te_mean_expr, te_var_expr, te_meta = aggregate_pseudobulk_from_cells(
                te_cell_expr,
                te_cell_meta,
                include_variance=use_variance,
                cell_weights=te_cell_weights,
                group_scalar_values=te_group_scalars,
            )

        if fold_state_feature_mode in {
            "pc1_dualstats_topmean",
            "pc1_dualstats_topmean_proto_margin",
            "pc1_dualstats_topmean_signal_topk",
            "pc1_dualstats_topmean_signal_softtopk",
            "shared_prototype_dualstats_topmean",
        }:
            for meta_df in (tr_meta, te_meta):
                if "state_high_frac" in meta_df.columns and "state_high_raw_mean" in meta_df.columns:
                    frac = meta_df["state_high_frac"].to_numpy(dtype=np.float32)
                    raw = meta_df["state_high_raw_mean"].to_numpy(dtype=np.float32)
                    top_mean = np.zeros_like(frac)
                    valid = frac > 1e-6
                    top_mean[valid] = raw[valid] / frac[valid]
                    meta_df["state_top_quantile_mean"] = top_mean

        tr_mean_expr, tr_var_expr, tr_meta = filter_pseudobulk_by_min_cells(
            tr_mean_expr,
            tr_var_expr,
            tr_meta,
            min_cells=args.min_cells_per_pseudobulk,
        )
        te_mean_expr, te_var_expr, te_meta = filter_pseudobulk_by_min_cells(
            te_mean_expr,
            te_var_expr,
            te_meta,
            min_cells=args.min_cells_per_pseudobulk,
        )

        if str(args.feature_backbone) == "raw_hvg":
            tr_feat, te_feat = build_stat_enhanced_raw_hvg_features(
                train_mean_expr=tr_mean_expr,
                test_mean_expr=te_mean_expr,
                train_var_expr=tr_var_expr,
                test_var_expr=te_var_expr,
                genes=genes,
                top_genes=args.raw_hvg_top_genes,
                normalization=args.raw_hvg_normalization,
            )
        else:
            tr_feat, te_feat = build_stat_enhanced_regulon_features(
                train_mean_expr=tr_mean_expr,
                test_mean_expr=te_mean_expr,
                train_var_expr=tr_var_expr,
                test_var_expr=te_var_expr,
                genes=genes,
                dorothea_levels=args.dorothea_levels,
                tmin=args.tmin,
                top_regulons=args.top_regulons,
            )
        state_cols = [
            col for col in state_feature_columns(fold_state_feature_mode)
            if col in tr_meta.columns and col in te_meta.columns
        ]
        state_mu = None
        state_sigma = None
        if state_cols:
            tr_state = tr_meta[state_cols].to_numpy(dtype=np.float32)
            te_state = te_meta[state_cols].to_numpy(dtype=np.float32)
            state_mu = tr_state.mean(axis=0, keepdims=True)
            state_sigma = tr_state.std(axis=0, keepdims=True)
            state_sigma[state_sigma < 1e-6] = 1.0
            tr_state = (tr_state - state_mu) / state_sigma
            te_state = (te_state - state_mu) / state_sigma
            tr_state = apply_state_feature_count_shrinkage(
                tr_state,
                tr_meta,
                prior_cells=args.state_feature_count_shrinkage_prior,
            )
            te_state = apply_state_feature_count_shrinkage(
                te_state,
                te_meta,
                prior_cells=args.state_feature_count_shrinkage_prior,
            )
            tr_feat = pd.concat(
                [tr_feat.reset_index(drop=True), pd.DataFrame(tr_state, columns=state_cols)],
                axis=1,
            )
            te_feat = pd.concat(
                [te_feat.reset_index(drop=True), pd.DataFrame(te_state, columns=state_cols)],
                axis=1,
            )

        global_tr_feat_dual = None
        global_te_feat_dual = None
        global_tr_meta_dual = None
        global_te_meta_dual = None
        if args.append_global_cell_token or args.global_cell_dual_view or args.global_cell_late_fusion:
            global_tr_cell_meta = build_global_cell_token_meta(
                tr_cell_meta,
                token_name=args.global_cell_token_name,
            )
            global_te_cell_meta = build_global_cell_token_meta(
                te_cell_meta,
                token_name=args.global_cell_token_name,
            )

            if args.train_resample_mode != "none" and args.train_resample_k > 0:
                global_tr_mean_expr, global_tr_var_expr, global_tr_meta = build_train_resampled_pseudobulk(
                    x_cells=tr_cell_expr,
                    cell_df=global_tr_cell_meta,
                    mode=args.train_resample_mode,
                    fraction=args.train_resample_fraction,
                    num_variants=args.train_resample_k,
                    seed=args.seed + fold,
                    keep_original=args.train_keep_original,
                    resample_scope=args.resample_scope,
                    hybrid_min_cells=args.resample_hybrid_min_cells,
                    hybrid_patient_min_cells=args.resample_hybrid_patient_min_cells,
                    hybrid_min_train_patients=args.resample_hybrid_min_train_patients,
                    include_variance=use_variance,
                    cell_weights=tr_cell_weights,
                    group_scalar_values=tr_group_scalars,
                )
            else:
                global_tr_mean_expr, global_tr_var_expr, global_tr_meta = aggregate_pseudobulk_from_cells(
                    tr_cell_expr,
                    global_tr_cell_meta,
                    include_variance=use_variance,
                    cell_weights=tr_cell_weights,
                    group_scalar_values=tr_group_scalars,
                )

            if fold_test_multicrop_views > 1:
                global_te_mean_expr, global_te_var_expr, global_te_meta = build_test_multicrop_pseudobulk(
                    x_cells=te_cell_expr,
                    cell_df=global_te_cell_meta,
                    fraction=args.test_multicrop_fraction,
                    num_views=fold_test_multicrop_views,
                    seed=args.seed + 1000 + fold,
                    keep_original=args.test_multicrop_keep_original,
                    resample_scope=args.resample_scope,
                    hybrid_min_cells=args.resample_hybrid_min_cells,
                    hybrid_patient_min_cells=args.resample_hybrid_patient_min_cells,
                    hybrid_min_train_patients=args.resample_hybrid_min_train_patients,
                    include_variance=use_variance,
                    cell_weights=te_cell_weights,
                    group_scalar_values=te_group_scalars,
                )
            else:
                global_te_mean_expr, global_te_var_expr, global_te_meta = aggregate_pseudobulk_from_cells(
                    te_cell_expr,
                    global_te_cell_meta,
                    include_variance=use_variance,
                    cell_weights=te_cell_weights,
                    group_scalar_values=te_group_scalars,
                )

            global_tr_mean_expr, global_tr_var_expr, global_tr_meta = filter_pseudobulk_by_min_cells(
                global_tr_mean_expr,
                global_tr_var_expr,
                global_tr_meta,
                min_cells=args.min_cells_per_pseudobulk,
            )
            global_te_mean_expr, global_te_var_expr, global_te_meta = filter_pseudobulk_by_min_cells(
                global_te_mean_expr,
                global_te_var_expr,
                global_te_meta,
                min_cells=args.min_cells_per_pseudobulk,
            )

            if fold_state_feature_mode in {
                "pc1_dualstats_topmean",
                "pc1_dualstats_topmean_signal_topk",
                "pc1_dualstats_topmean_signal_softtopk",
                "prototype_split_topk_dualstats_topmean",
                "shared_prototype_dualstats_topmean",
            }:
                for meta_df in (global_tr_meta, global_te_meta):
                    if "state_high_frac" in meta_df.columns and "state_high_raw_mean" in meta_df.columns:
                        frac = meta_df["state_high_frac"].to_numpy(dtype=np.float32)
                        raw = meta_df["state_high_raw_mean"].to_numpy(dtype=np.float32)
                        top_mean = np.zeros_like(frac)
                        valid = frac > 1e-6
                        top_mean[valid] = raw[valid] / frac[valid]
                        meta_df["state_top_quantile_mean"] = top_mean

            global_tr_feat_full, global_te_feat_full = build_stat_enhanced_regulon_features(
                train_mean_expr=global_tr_mean_expr,
                test_mean_expr=global_te_mean_expr,
                train_var_expr=global_tr_var_expr,
                test_var_expr=global_te_var_expr,
                genes=genes,
                dorothea_levels=args.dorothea_levels,
                tmin=args.tmin,
                top_regulons=(
                    0
                    if args.append_global_cell_token and not (args.global_cell_dual_view or args.global_cell_late_fusion)
                    else args.top_regulons
                ),
            )
            if args.global_cell_dual_view or args.global_cell_late_fusion:
                global_tr_feat = global_tr_feat_full.reset_index(drop=True).astype(np.float32)
                global_te_feat = global_te_feat_full.reset_index(drop=True).astype(np.float32)
                global_state_cols = [
                    col for col in state_feature_columns(fold_state_feature_mode)
                    if col in global_tr_meta.columns and col in global_te_meta.columns
                ]
                if global_state_cols:
                    global_tr_state = global_tr_meta[global_state_cols].to_numpy(dtype=np.float32)
                    global_te_state = global_te_meta[global_state_cols].to_numpy(dtype=np.float32)
                    global_state_mu = global_tr_state.mean(axis=0, keepdims=True)
                    global_state_sigma = global_tr_state.std(axis=0, keepdims=True)
                    global_state_sigma[global_state_sigma < 1e-6] = 1.0
                    global_tr_state = (global_tr_state - global_state_mu) / global_state_sigma
                    global_te_state = (global_te_state - global_state_mu) / global_state_sigma
                    global_tr_state = apply_state_feature_count_shrinkage(
                        global_tr_state,
                        global_tr_meta,
                        prior_cells=args.state_feature_count_shrinkage_prior,
                    )
                    global_te_state = apply_state_feature_count_shrinkage(
                        global_te_state,
                        global_te_meta,
                        prior_cells=args.state_feature_count_shrinkage_prior,
                    )
                    global_tr_feat = pd.concat(
                        [global_tr_feat, pd.DataFrame(global_tr_state, columns=global_state_cols)],
                        axis=1,
                    ).astype(np.float32)
                    global_te_feat = pd.concat(
                        [global_te_feat, pd.DataFrame(global_te_state, columns=global_state_cols)],
                        axis=1,
                    ).astype(np.float32)
                global_tr_feat_dual = global_tr_feat
                global_te_feat_dual = global_te_feat
                global_tr_meta_dual = global_tr_meta.reset_index(drop=True)
                global_te_meta_dual = global_te_meta.reset_index(drop=True)

            if args.append_global_cell_token:
                feature_cols_no_state = [col for col in tr_feat.columns if col not in state_cols]
                global_tr_feat = global_tr_feat_full.reindex(columns=feature_cols_no_state, fill_value=0.0)
                global_te_feat = global_te_feat_full.reindex(columns=feature_cols_no_state, fill_value=0.0)

                if state_cols and state_mu is not None and state_sigma is not None:
                    global_tr_state = global_tr_meta[state_cols].to_numpy(dtype=np.float32)
                    global_te_state = global_te_meta[state_cols].to_numpy(dtype=np.float32)
                    global_tr_state = (global_tr_state - state_mu) / state_sigma
                    global_te_state = (global_te_state - state_mu) / state_sigma
                    global_tr_feat = pd.concat(
                        [global_tr_feat.reset_index(drop=True), pd.DataFrame(global_tr_state, columns=state_cols)],
                        axis=1,
                    )
                    global_te_feat = pd.concat(
                        [global_te_feat.reset_index(drop=True), pd.DataFrame(global_te_state, columns=state_cols)],
                        axis=1,
                    )

                global_tr_feat = global_tr_feat.reindex(columns=tr_feat.columns, fill_value=0.0).astype(np.float32)
                global_te_feat = global_te_feat.reindex(columns=te_feat.columns, fill_value=0.0).astype(np.float32)

                tr_feat = pd.concat([tr_feat.reset_index(drop=True), global_tr_feat.reset_index(drop=True)], axis=0, ignore_index=True)
                te_feat = pd.concat([te_feat.reset_index(drop=True), global_te_feat.reset_index(drop=True)], axis=0, ignore_index=True)
                tr_meta = pd.concat([tr_meta.reset_index(drop=True), global_tr_meta.reset_index(drop=True)], axis=0, ignore_index=True)
                te_meta = pd.concat([te_meta.reset_index(drop=True), global_te_meta.reset_index(drop=True)], axis=0, ignore_index=True)

        fold_celltypes = sorted(
            set(tr_meta["celltype"].astype(str).tolist())
            | set(te_meta["celltype"].astype(str).tolist())
        )
        tr_unit_label = tr_meta.groupby("instance", observed=True)["label"].agg(majority_vote)
        te_unit_label = te_meta.groupby("instance", observed=True)["label"].agg(majority_vote)
        tr_unit_base = tr_meta.groupby("instance", observed=True)["base_instance"].agg(majority_vote)

        tr_pat_order = sorted(tr_unit_label.index.tolist())
        te_pat_order = sorted(te_unit_label.index.tolist())

        x_tr, m_tr, c_tr = build_patient_tensors(
            tr_feat,
            tr_meta,
            tr_pat_order,
            fold_celltypes,
        )
        x_te, m_te, c_te = build_patient_tensors(
            te_feat,
            te_meta,
            te_pat_order,
            fold_celltypes,
        )
        global_x_tr = None
        global_mask_tr = None
        global_x_te = None
        global_mask_te = None
        if (args.global_cell_dual_view or args.global_cell_late_fusion) and global_tr_feat_dual is not None and global_te_feat_dual is not None:
            global_x_tr, global_mask_tr = build_single_token_patient_matrix(
                global_tr_feat_dual,
                global_tr_meta_dual,
                tr_pat_order,
            )
            global_x_te, global_mask_te = build_single_token_patient_matrix(
                global_te_feat_dual,
                global_te_meta_dual,
                te_pat_order,
            )

        y_tr = np.asarray([label_to_idx[tr_unit_label[p]] for p in tr_pat_order], dtype=np.int64)
        y_te = np.asarray([label_to_idx[te_unit_label[p]] for p in te_pat_order], dtype=np.int64)
        train_groups = np.asarray([str(tr_unit_base[p]) for p in tr_pat_order], dtype=object)
        te_unit_base = te_meta.groupby("instance", observed=True)["base_instance"].agg(majority_vote)
        test_groups = np.asarray([str(te_unit_base[p]) for p in te_pat_order], dtype=object)

        tr_valid = m_tr.sum(axis=1) > 0.0
        te_valid = m_te.sum(axis=1) > 0.0
        # Preserve outer held-out instance IDs and the aligned Raw-HVG feature
        # names before filtering empty bags. These are only passed to the
        # post-hoc outer-fold gene-importance replay below.
        test_instances = np.asarray(te_pat_order, dtype=object)[te_valid]
        feature_names = tr_feat.columns.astype(str).tolist()
        x_tr, m_tr, c_tr, y_tr, train_groups = x_tr[tr_valid], m_tr[tr_valid], c_tr[tr_valid], y_tr[tr_valid], train_groups[tr_valid]
        x_te, m_te, c_te, y_te, test_groups = x_te[te_valid], m_te[te_valid], c_te[te_valid], y_te[te_valid], test_groups[te_valid]
        if cell_branch_train_data is not None:
            cell_branch_train_data = subset_cell_branch_dataset_by_groups(
                cell_branch_train_data,
                np.unique(train_groups.astype(str)),
            )
        if cell_branch_test_data is not None:
            cell_branch_test_data = subset_cell_branch_dataset_by_groups(
                cell_branch_test_data,
                np.unique(test_groups.astype(str)),
            )
        if global_x_tr is not None and global_mask_tr is not None:
            global_x_tr = global_x_tr[tr_valid]
            global_mask_tr = global_mask_tr[tr_valid]
        if global_x_te is not None and global_mask_te is not None:
            global_x_te = global_x_te[te_valid]
            global_mask_te = global_mask_te[te_valid]

        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            print(f"Skip fold {fold}: not enough classes after filtering.")
            continue

        print(
            f"Fold {fold} config: expert_mode=shared, "
            f"use_transformer=False (removed_from_mainline), "
            f"feature_backbone={args.feature_backbone}, raw_hvg_top_genes={args.raw_hvg_top_genes}, "
            f"raw_hvg_normalization={args.raw_hvg_normalization}, "
            f"pseudobulk_stats={args.pseudobulk_stats}, train_resample={args.train_resample_mode}, "
            f"resample_k={args.train_resample_k}, resample_fraction={args.train_resample_fraction}, "
            f"resample_scope={args.resample_scope}, hybrid_min_cells={args.resample_hybrid_min_cells}, "
            f"hybrid_patient_min_cells={args.resample_hybrid_patient_min_cells}, "
            f"hybrid_min_train_patients={args.resample_hybrid_min_train_patients}, "
            f"keep_original={args.train_keep_original}, celltype_column={resolved_celltype_col}, "
            f"min_cells_per_pseudobulk={args.min_cells_per_pseudobulk}, "
            f"hidden_dim={args.hidden_dim}, embed_dim={args.embed_dim}, "
            f"token_self_attn_heads={args.token_self_attn_heads}, "
            f"celltype_embed_dim={args.celltype_embed_dim}, "
            f"composition_hidden_dim={args.composition_hidden_dim}, "
            f"label_smoothing={args.label_smoothing:.3f}, "
            f"cohort_adversarial_weight={args.cohort_adversarial_weight:.4f}, "
            f"cohort_adversarial_grl_scale={args.cohort_adversarial_grl_scale:.4f}, "
            f"cohort_adversarial_warmup_epochs={args.cohort_adversarial_warmup_epochs}, "
            f"patient_mixup_alpha={args.patient_mixup_alpha}, patient_mixup_prob={args.patient_mixup_prob}, "
            f"patient_mixup_pairing={args.patient_mixup_pairing}, state_feature_mode={fold_state_feature_mode}, "
            f"token_mixup_aug_samples={args.token_mixup_aug_samples}, "
            f"token_mixup_aug_alpha={args.token_mixup_aug_alpha}, "
            f"token_mixup_aug_pairing={args.token_mixup_aug_pairing}, "
            f"append_global_cell_token={args.append_global_cell_token}, "
            f"global_cell_dual_view={args.global_cell_dual_view}, "
            f"global_cell_late_fusion={args.global_cell_late_fusion}, "
            f"cell_branch_late_fusion={args.cell_branch_late_fusion}, "
            f"cell_branch_feature_backbone={args.cell_branch_feature_backbone}, "
            f"cell_branch_raw_hvg_top_genes={args.cell_branch_raw_hvg_top_genes}, "
            f"cell_branch_top_regulons={args.cell_branch_top_regulons}, "
            f"cell_branch_crop_size={args.cell_branch_crop_size}, "
            f"cell_branch_train_crops={args.cell_branch_train_crops}, "
            f"cell_branch_test_crops={args.cell_branch_test_crops}, "
            f"cell_branch_sampling={args.cell_branch_sampling}, "
            f"cell_branch_hybrid_stratified_frac={args.cell_branch_hybrid_stratified_frac}, "
            f"cell_branch_default_profile={args.cell_branch_default_profile}, "
            f"cell_branch_regulon_normalization={args.cell_branch_regulon_normalization}, "
            f"cell_branch_celltype_norm_min_cells={args.cell_branch_celltype_norm_min_cells}, "
            f"cell_branch_pooling={args.cell_branch_pooling}, "
            f"cell_branch_bag_training={args.cell_branch_bag_training}, "
            f"cell_branch_bag_pooling={args.cell_branch_bag_pooling}, "
            f"cell_branch_mixup_alpha={args.cell_branch_mixup_alpha}, "
            f"cell_branch_mixup_prob={args.cell_branch_mixup_prob}, "
            f"cell_branch_mixup_pairing={args.cell_branch_mixup_pairing}, "
            f"cell_branch_early_stop_metric={args.cell_branch_early_stop_metric}, "
            f"cell_branch_fusion_metric={args.cell_branch_fusion_metric}, "
            f"cell_branch_fusion_tie_break={args.cell_branch_fusion_tie_break}, "
            f"cell_branch_fusion_select={args.cell_branch_fusion_select}, "
            f"cell_branch_fusion_inner_folds={args.cell_branch_fusion_inner_folds}, "
            f"cell_branch_fusion_default_alpha={args.cell_branch_fusion_default_alpha}, "
            f"cell_branch_fusion_calibrate={args.cell_branch_fusion_calibrate}, "
            f"global_cell_hidden_dim={args.global_cell_hidden_dim}, "
            f"global_cell_gate_bias={args.global_cell_gate_bias}, "
            f"view_consistency_select={args.view_consistency_select}, "
            f"view_consistency_inner_folds={args.view_consistency_inner_folds}, "
            f"view_consistency_auto_weight={args.view_consistency_auto_weight}, "
            f"view_consistency_weight={args.view_consistency_weight}, "
            f"view_consistency_keep_prob={args.view_consistency_keep_prob}, "
            f"view_consistency_loss={args.view_consistency_loss}, "
            f"fold_token_count={len(fold_celltypes)}, "
            f"state_source={args.state_source}, state_top_genes={state_top_genes}, "
            f"state_split_select_mode={args.state_split_select_mode}, "
            f"state_signal_topk={args.state_signal_topk}, "
            f"state_signal_min_patients={args.state_signal_min_patients}, "
            f"prototype_topk={args.prototype_topk}, prototype_k={args.prototype_k}, "
            f"prototype_select_mode={args.prototype_select_mode}, "
            f"prototype_top_genes={args.prototype_top_genes}, prototype_min_cells={args.prototype_min_cells}, "
            f"prototype_min_patients={args.prototype_min_patients}, prototype_pca_dim={args.prototype_pca_dim}, "
            f"shared_prototype_k={args.shared_prototype_k}, "
            f"shared_prototype_top_features={args.shared_prototype_top_features}, "
            f"shared_prototype_fit_max_cells={args.shared_prototype_fit_max_cells}, "
            f"shared_prototype_pca_dim={args.shared_prototype_pca_dim}, "
            f"shared_prototype_token_prefix={args.shared_prototype_token_prefix}, "
            f"shared_prototype_token_mode={args.shared_prototype_token_mode}, "
            f"gene_state_mode={args.gene_state_mode}, "
            f"state_high_quantile={fold_state_high_quantile:.2f}, test_multicrop_views={fold_test_multicrop_views}, "
            f"test_multicrop_fraction={args.test_multicrop_fraction}, test_multicrop_keep_original={args.test_multicrop_keep_original}"
        )
        print(
            f"Fold {fold} train units: {len(y_tr)} from {len(np.unique(train_groups))} patients; "
            f"test units: {len(y_te)}"
        )

        metrics, pred_df = train_one_fold(
            current_fold=int(fold),
            x_train=x_tr,
            m_train=m_tr,
            c_train=c_tr,
            global_x_train=global_x_tr,
            global_mask_train=global_mask_tr,
            y_train=y_tr,
            train_groups=train_groups,
            cell_branch_train=cell_branch_train_data,
            x_test=x_te,
            m_test=m_te,
            c_test=c_te,
            global_x_test=global_x_te,
            global_mask_test=global_mask_te,
            y_test=y_te,
            test_groups=test_groups,
            cell_branch_test=cell_branch_test_data,
            celltypes=fold_celltypes,
            test_instances=test_instances,
            feature_names=feature_names,
            cell_branch_regulons=cell_branch_regulons,
            dataset_name=cfg.name,
            label_names=labels,
            args=args,
        )
        metrics["fold"] = fold
        metrics["feature_backbone"] = str(args.feature_backbone)
        metrics["raw_hvg_top_genes"] = int(args.raw_hvg_top_genes)
        metrics["raw_hvg_normalization"] = str(args.raw_hvg_normalization)
        metrics["pseudobulk_stats"] = str(args.pseudobulk_stats)
        metrics["state_feature_mode"] = str(fold_state_feature_mode)
        metrics["state_top_genes"] = int(state_top_genes)
        metrics["state_high_quantile"] = float(fold_state_high_quantile)
        metrics["state_source"] = str(args.state_source)
        metrics["state_label_orient"] = bool(fold_state_label_orient)
        metrics["test_multicrop_views"] = int(fold_test_multicrop_views)
        metrics["state_select_mode"] = str(args.state_select_mode)
        metrics["state_select_train_patient_threshold"] = int(args.state_select_train_patient_threshold)
        metrics["state_select_train_patients"] = int(len(train_patients))
        metrics["state_select_selection_mode"] = str(state_selection_mode)
        metrics["state_select_metric"] = str(resolve_selection_metric(args.state_select_metric, args))
        metrics["state_select_selected_candidate"] = str(selected_candidate.short_name())
        metrics["append_global_cell_token"] = bool(args.append_global_cell_token)
        metrics["global_cell_dual_view"] = bool(args.global_cell_dual_view)
        metrics["global_cell_late_fusion"] = bool(args.global_cell_late_fusion)
        metrics["cell_branch_late_fusion"] = bool(args.cell_branch_late_fusion)
        metrics["cell_branch_feature_backbone"] = str(args.cell_branch_feature_backbone)
        metrics["cell_branch_raw_hvg_top_genes"] = int(args.cell_branch_raw_hvg_top_genes)
        metrics["cell_branch_top_regulons"] = int(args.cell_branch_top_regulons)
        metrics["cell_branch_crop_size"] = int(args.cell_branch_crop_size)
        metrics["cell_branch_train_crops"] = int(args.cell_branch_train_crops)
        metrics["cell_branch_test_crops"] = int(args.cell_branch_test_crops)
        metrics["cell_branch_sampling"] = str(args.cell_branch_sampling)
        metrics["cell_branch_hybrid_stratified_frac"] = float(args.cell_branch_hybrid_stratified_frac)
        metrics["cell_branch_default_profile"] = str(args.cell_branch_default_profile)
        metrics["cell_branch_regulon_normalization"] = str(args.cell_branch_regulon_normalization)
        metrics["cell_branch_celltype_norm_min_cells"] = int(args.cell_branch_celltype_norm_min_cells)
        metrics["cell_branch_pooling"] = str(args.cell_branch_pooling)
        metrics["cell_branch_bag_training"] = bool(args.cell_branch_bag_training)
        metrics["cell_branch_bag_pooling"] = str(args.cell_branch_bag_pooling)
        metrics["cell_branch_mixup_alpha"] = float(args.cell_branch_mixup_alpha)
        metrics["cell_branch_mixup_prob"] = float(args.cell_branch_mixup_prob)
        metrics["cell_branch_mixup_pairing"] = str(args.cell_branch_mixup_pairing)
        metrics["cell_branch_early_stop_metric"] = str(args.cell_branch_early_stop_metric)
        metrics["cell_branch_fusion_metric"] = str(args.cell_branch_fusion_metric)
        metrics["cell_branch_fusion_tie_break"] = str(args.cell_branch_fusion_tie_break)
        metrics["cell_branch_fusion_select"] = str(args.cell_branch_fusion_select)
        metrics["cell_branch_fusion_inner_folds"] = int(args.cell_branch_fusion_inner_folds)
        metrics["cell_branch_fusion_default_alpha"] = float(args.cell_branch_fusion_default_alpha)
        metrics["cell_branch_fusion_calibrate"] = bool(args.cell_branch_fusion_calibrate)
        metrics["cell_branch_regulon_dim"] = int(len(cell_branch_regulons))
        metrics["fold_token_count"] = int(len(fold_celltypes))
        metrics["state_split_bins"] = int(fold_effective_state_split_bins)
        metrics["state_split_select_mode"] = str(args.state_split_select_mode)
        metrics["state_signal_topk"] = int(args.state_signal_topk)
        metrics["state_signal_min_patients"] = int(args.state_signal_min_patients)
        metrics["prototype_topk"] = int(args.prototype_topk)
        metrics["prototype_k"] = int(args.prototype_k)
        metrics["prototype_min_cells"] = int(args.prototype_min_cells)
        metrics["prototype_min_patients"] = int(args.prototype_min_patients)
        metrics["prototype_select_mode"] = str(args.prototype_select_mode)
        metrics["prototype_top_genes"] = int(args.prototype_top_genes)
        metrics["prototype_pca_dim"] = int(args.prototype_pca_dim)
        metrics["shared_prototype_k"] = int(args.shared_prototype_k)
        metrics["shared_prototype_top_features"] = int(args.shared_prototype_top_features)
        metrics["shared_prototype_fit_max_cells"] = int(args.shared_prototype_fit_max_cells)
        metrics["shared_prototype_pca_dim"] = int(args.shared_prototype_pca_dim)
        metrics["shared_prototype_token_prefix"] = str(args.shared_prototype_token_prefix)
        metrics["shared_prototype_token_mode"] = str(args.shared_prototype_token_mode)
        metrics["gene_state_mode"] = str(args.gene_state_mode)
        for key, value in state_selection_scores.items():
            metrics[f"state_select_inner_cv_{key}"] = float(value)
        fold_metrics.append(metrics)

        out_dir = Path(args.output_dir) / cfg.name
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_df = pred_df.copy()
        pred_df.insert(0, "fold", int(fold))
        pred_df.to_csv(out_dir / f"fold_{fold}_predictions.csv", index=False)
        if args.cell_branch_late_fusion:
            with open(out_dir / f"fold_{fold}_cell_branch_regulons.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "fold": int(fold),
                        "dataset": cfg.name,
                        "feature_backbone": str(args.cell_branch_feature_backbone),
                        "features": list(map(str, cell_branch_regulons)),
                        "raw_hvg_top_genes": int(args.cell_branch_raw_hvg_top_genes),
                        "top_regulons": int(args.cell_branch_top_regulons),
                        "crop_size": int(args.cell_branch_crop_size),
                        "train_crops": int(args.cell_branch_train_crops),
                        "test_crops": int(args.cell_branch_test_crops),
                        "sampling": str(args.cell_branch_sampling),
                        "hybrid_stratified_frac": float(args.cell_branch_hybrid_stratified_frac),
                        "default_profile": str(args.cell_branch_default_profile),
                        "regulon_normalization": str(args.cell_branch_regulon_normalization),
                        "celltype_norm_min_cells": int(args.cell_branch_celltype_norm_min_cells),
                        "pooling": str(args.cell_branch_pooling),
                        "bag_training": bool(args.cell_branch_bag_training),
                        "bag_pooling": str(args.cell_branch_bag_pooling),
                        "mixup_alpha": float(args.cell_branch_mixup_alpha),
                        "mixup_prob": float(args.cell_branch_mixup_prob),
                        "mixup_pairing": str(args.cell_branch_mixup_pairing),
                        "early_stop_metric": str(args.cell_branch_early_stop_metric),
                        "fusion_metric": str(args.cell_branch_fusion_metric),
                        "fusion_tie_break": str(args.cell_branch_fusion_tie_break),
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

        print(
            f"Fold {fold}: AUROC={metrics['auroc']:.4f}, "
            f"BACC={metrics['balanced_acc']:.4f}, MacroF1={metrics['macro_f1']:.4f}"
        )

        # Drop fold-local arrays aggressively so sequential multi-fold runs do not
        # retain the previous fold's cell/regulon tensors into the next fold.
        del pred_df, metrics
        del x_tr, m_tr, c_tr, x_te, m_te, c_te, y_tr, y_te, train_groups, test_groups
        del tr_feat, te_feat, tr_mean_expr, te_mean_expr, tr_cell_expr, te_cell_expr
        del tr_state_input, te_state_input, tr_cell_meta, te_cell_meta
        del tr_valid, te_valid, tr_unit_label, te_unit_label, tr_unit_base, te_unit_base
        del tr_pat_order, te_pat_order, fold_celltypes, test_instances, feature_names
        del cell_branch_train_data, cell_branch_test_data, cell_branch_regulons
        if global_x_tr is not None:
            del global_x_tr
        if global_mask_tr is not None:
            del global_mask_tr
        if global_x_te is not None:
            del global_x_te
        if global_mask_te is not None:
            del global_mask_te
        if tr_var_expr is not None:
            del tr_var_expr
        if te_var_expr is not None:
            del te_var_expr
        if "tr_cell_regulon" in locals():
            del tr_cell_regulon
        if "te_cell_regulon" in locals():
            del te_cell_regulon
        if "state_models" in locals():
            del state_models
        if "tr_state_features" in locals():
            del tr_state_features
        if "te_state_features" in locals():
            del te_state_features
        if "tr_group_scalars" in locals():
            del tr_group_scalars
        if "te_group_scalars" in locals():
            del te_group_scalars
        if "global_tr_feat_dual" in locals():
            del global_tr_feat_dual
        if "global_te_feat_dual" in locals():
            del global_te_feat_dual
        if "global_tr_meta_dual" in locals():
            del global_tr_meta_dual
        if "global_te_meta_dual" in locals():
            del global_te_meta_dual
        if "global_tr_mean_expr" in locals():
            del global_tr_mean_expr
        if "global_te_mean_expr" in locals():
            del global_te_mean_expr
        if "global_tr_var_expr" in locals():
            del global_tr_var_expr
        if "global_te_var_expr" in locals():
            del global_te_var_expr
        if "global_tr_meta" in locals():
            del global_tr_meta
        if "global_te_meta" in locals():
            del global_te_meta
        if "global_tr_feat_full" in locals():
            del global_tr_feat_full
        if "global_te_feat_full" in locals():
            del global_te_feat_full
        cleanup_after_fold()

    if not fold_metrics:
        raise RuntimeError(f"No valid fold results for {cfg.name}.")

    df = pd.DataFrame(fold_metrics)
    out_dir = Path(args.output_dir) / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "fold_metrics.csv", index=False)

    summary = {
        "dataset": cfg.name,
        "n_instances": int(len(all_instances)),
        "n_celltypes": int(len(all_celltypes)),
        "n_labels": int(len(labels)),
        "labels": labels,
        "celltype_column": str(resolved_celltype_col),
        "cohort_robust_mode": bool(args.cohort_robust_mode),
        "external_manifest": str(args.external_manifest),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "patience": int(args.patience),
        "val_fraction": float(args.val_fraction),
        "early_stop_metric": str(args.early_stop_metric),
        "hidden_dim": int(args.hidden_dim),
        "embed_dim": int(args.embed_dim),
        "token_self_attn_heads": int(args.token_self_attn_heads),
        "dropout": float(args.dropout),
        "weight_decay": float(args.weight_decay),
        "feature_backbone": str(args.feature_backbone),
        "raw_hvg_top_genes": int(args.raw_hvg_top_genes),
        "raw_hvg_normalization": str(args.raw_hvg_normalization),
        "pseudobulk_stats": str(args.pseudobulk_stats),
        "train_resample_mode": str(args.train_resample_mode),
        "train_resample_fraction": float(args.train_resample_fraction),
        "train_resample_k": int(args.train_resample_k),
        "train_keep_original": bool(args.train_keep_original),
        "test_multicrop_views": int(args.test_multicrop_views),
        "test_multicrop_fraction": float(args.test_multicrop_fraction),
        "test_multicrop_keep_original": bool(args.test_multicrop_keep_original),
        "resample_scope": str(args.resample_scope),
        "resample_hybrid_min_cells": int(args.resample_hybrid_min_cells),
        "resample_hybrid_patient_min_cells": int(args.resample_hybrid_patient_min_cells),
        "resample_hybrid_min_train_patients": int(args.resample_hybrid_min_train_patients),
        "celltype_embed_dim": int(args.celltype_embed_dim),
        "composition_hidden_dim": int(args.composition_hidden_dim),
        "label_smoothing": float(args.label_smoothing),
        "cohort_adversarial_weight": float(args.cohort_adversarial_weight),
        "cohort_adversarial_grl_scale": float(args.cohort_adversarial_grl_scale),
        "cohort_adversarial_warmup_epochs": int(args.cohort_adversarial_warmup_epochs),
        "cohort_adversarial_hidden_dim": int(args.cohort_adversarial_hidden_dim),
        "patient_mixup_alpha": float(args.patient_mixup_alpha),
        "patient_mixup_prob": float(args.patient_mixup_prob),
        "patient_mixup_pairing": str(args.patient_mixup_pairing),
        "token_mixup_aug_samples": int(args.token_mixup_aug_samples),
        "token_mixup_aug_alpha": float(args.token_mixup_aug_alpha),
        "token_mixup_aug_pairing": str(args.token_mixup_aug_pairing),
        "append_global_cell_token": bool(args.append_global_cell_token),
        "global_cell_dual_view": bool(args.global_cell_dual_view),
        "global_cell_late_fusion": bool(args.global_cell_late_fusion),
        "cell_branch_late_fusion": bool(args.cell_branch_late_fusion),
        "cell_branch_feature_backbone": str(args.cell_branch_feature_backbone),
        "cell_branch_raw_hvg_top_genes": int(args.cell_branch_raw_hvg_top_genes),
        "cell_branch_top_regulons": int(args.cell_branch_top_regulons),
        "cell_branch_crop_size": int(args.cell_branch_crop_size),
        "cell_branch_train_crops": int(args.cell_branch_train_crops),
        "cell_branch_test_crops": int(args.cell_branch_test_crops),
        "cell_branch_sampling": str(args.cell_branch_sampling),
        "cell_branch_hybrid_stratified_frac": float(args.cell_branch_hybrid_stratified_frac),
        "cell_branch_default_profile": str(args.cell_branch_default_profile),
        "cell_branch_score_chunk_size": int(args.cell_branch_score_chunk_size),
        "cell_branch_regulon_normalization": str(args.cell_branch_regulon_normalization),
        "cell_branch_celltype_norm_min_cells": int(args.cell_branch_celltype_norm_min_cells),
        "cell_branch_embed_dim": int(args.cell_branch_embed_dim),
        "cell_branch_hidden_dim": int(args.cell_branch_hidden_dim),
        "cell_branch_attn_heads": int(args.cell_branch_attn_heads),
        "cell_branch_pooling": str(args.cell_branch_pooling),
        "cell_branch_bag_training": bool(args.cell_branch_bag_training),
        "cell_branch_bag_pooling": str(args.cell_branch_bag_pooling),
        "cell_branch_mixup_alpha": float(args.cell_branch_mixup_alpha),
        "cell_branch_mixup_prob": float(args.cell_branch_mixup_prob),
        "cell_branch_mixup_pairing": str(args.cell_branch_mixup_pairing),
        "cell_branch_early_stop_metric": str(args.cell_branch_early_stop_metric),
        "cell_branch_fusion_metric": str(args.cell_branch_fusion_metric),
        "cell_branch_fusion_tie_break": str(args.cell_branch_fusion_tie_break),
        "cell_branch_fusion_select": str(args.cell_branch_fusion_select),
        "cell_branch_fusion_inner_folds": int(args.cell_branch_fusion_inner_folds),
        "cell_branch_fusion_default_alpha": float(args.cell_branch_fusion_default_alpha),
        "cell_branch_fusion_calibrate": bool(args.cell_branch_fusion_calibrate),
        "global_cell_token_name": str(args.global_cell_token_name),
        "global_cell_hidden_dim": int(args.global_cell_hidden_dim),
        "global_cell_gate_bias": float(args.global_cell_gate_bias),
        "view_consistency_select": str(args.view_consistency_select),
        "view_consistency_inner_folds": int(args.view_consistency_inner_folds),
        "view_consistency_auto_weight": float(args.view_consistency_auto_weight),
        "view_consistency_weight": float(args.view_consistency_weight),
        "view_consistency_keep_prob": float(args.view_consistency_keep_prob),
        "view_consistency_min_keep_tokens": int(args.view_consistency_min_keep_tokens),
        "view_consistency_loss": str(args.view_consistency_loss),
        "state_feature_mode": str(state_feature_mode),
        "state_top_genes": int(state_top_genes),
        "state_high_quantile": float(state_high_quantile),
        "state_source": str(args.state_source),
        "state_split_bins": int(effective_state_split_bins),
        "state_split_select_mode": str(args.state_split_select_mode),
        "state_signal_topk": int(args.state_signal_topk),
        "state_signal_min_patients": int(args.state_signal_min_patients),
        "state_label_orient": bool(args.state_label_orient),
        "state_feature_count_shrinkage_prior": float(args.state_feature_count_shrinkage_prior),
        "state_select_mode": str(args.state_select_mode),
        "state_select_train_patient_threshold": int(args.state_select_train_patient_threshold),
        "state_select_inner_folds": int(args.state_select_inner_folds),
        "state_select_metric": str(args.state_select_metric),
        "state_select_candidate_modes": str(args.state_select_candidate_modes),
        "state_select_candidate_quantiles": str(args.state_select_candidate_quantiles),
        "state_select_candidate_label_orient": str(args.state_select_candidate_label_orient),
        "state_select_candidate_multicrop_views": str(args.state_select_candidate_multicrop_views),
        "prototype_topk": int(args.prototype_topk),
        "prototype_k": int(args.prototype_k),
        "prototype_min_cells": int(args.prototype_min_cells),
        "prototype_min_patients": int(args.prototype_min_patients),
        "prototype_select_mode": str(args.prototype_select_mode),
        "prototype_top_genes": int(args.prototype_top_genes),
        "prototype_pca_dim": int(args.prototype_pca_dim),
        "shared_prototype_k": int(args.shared_prototype_k),
        "shared_prototype_top_features": int(args.shared_prototype_top_features),
        "shared_prototype_fit_max_cells": int(args.shared_prototype_fit_max_cells),
        "shared_prototype_pca_dim": int(args.shared_prototype_pca_dim),
        "shared_prototype_token_prefix": str(args.shared_prototype_token_prefix),
        "shared_prototype_token_mode": str(args.shared_prototype_token_mode),
        "gene_state_mode": str(args.gene_state_mode),
        "fold_metrics": fold_metrics,
        "auroc_mean": float(df["auroc"].mean()),
        "auroc_std": float(df["auroc"].std(ddof=1) if len(df) > 1 else 0.0),
        "balanced_acc_mean": float(df["balanced_acc"].mean()),
        "macro_f1_mean": float(df["macro_f1"].mean()),
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"\n{cfg.name} summary: AUROC mean={summary['auroc_mean']:.4f} "
        f"(+/- {summary['auroc_std']:.4f})"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HIT mainline training (fine celltypes + mixup + dot attention)")
    parser.add_argument("--dataset", type=str, default="all")
    parser.add_argument(
        "--dataset-registry",
        type=str,
        default="",
        help="Portable JSON dataset registry; required unless --external-manifest is provided.",
    )
    parser.add_argument(
        "--external-manifest",
        type=str,
        default="",
        help="Optional external-cohort manifest JSON. When provided, --dataset names the manifest-backed dataset.",
    )
    parser.add_argument(
        "--cohort-robust-mode",
        action="store_true",
        help="External/deployment mode marker for cohort-aware validation; default training behavior is unchanged.",
    )
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated fold IDs.")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument(
        "--gene-importance-output-dir",
        type=str,
        default="",
        help="Optional root for held-out Raw-HVG feature-attenuation importance files; empty disables this post-hoc analysis.",
    )
    parser.add_argument(
        "--gene-importance-batch-size",
        type=int,
        default=32,
        help="Inference batch size for held-out gene-importance attenuation when enabled.",
    )
    parser.add_argument(
        "--gene-set-attenuation-plan",
        type=str,
        default="",
        help="JSON plan of cross-fitted direct-HVG gene sets for held-out attenuation sensitivity; empty disables this analysis.",
    )
    parser.add_argument(
        "--gene-set-attenuation-output-dir",
        type=str,
        default="",
        help="Optional root for held-out cross-fitted direct-HVG gene-set attenuation files.",
    )
    parser.add_argument(
        "--gene-set-attenuation-batch-size",
        type=int,
        default=32,
        help="Inference batch size for held-out direct-HVG gene-set attenuation when enabled.",
    )
    parser.add_argument(
        "--cell-importance-output-dir",
        type=str,
        default="",
        help="Optional root for held-out cell and cell-population masking importance files; empty disables this post-hoc analysis.",
    )
    parser.add_argument(
        "--cell-importance-batch-size",
        type=int,
        default=32,
        help="Inference batch size for held-out cell-masking importance when enabled.",
    )
    parser.add_argument(
        "--cell-importance-max-cells-per-patient",
        type=int,
        default=0,
        help="Optional deterministic cap on distinct sampled cells attributed per patient; 0 evaluates all sampled cells.",
    )
    parser.add_argument(
        "--regulon-set-attenuation-plan",
        type=str,
        default="",
        help="JSON plan of predeclared, cross-fitted regulon sets for held-out attenuation sensitivity; empty disables this analysis.",
    )
    parser.add_argument(
        "--regulon-set-attenuation-output-dir",
        type=str,
        default="",
        help="Optional root for held-out cross-fitted regulon-set attenuation files.",
    )
    parser.add_argument(
        "--regulon-set-attenuation-batch-size",
        type=int,
        default=128,
        help="Inference batch size for held-out regulon-set attenuation when enabled.",
    )
    parser.add_argument(
        "--joint-cell-regulon-attenuation-plan",
        type=str,
        default="",
        help="JSON plan of cross-fitted cell-population and regulon sets for aligned joint cell-branch attenuation.",
    )
    parser.add_argument(
        "--joint-cell-regulon-attenuation-output-dir",
        type=str,
        default="",
        help="Optional root for held-out joint cell-population/regulon conditional probabilities.",
    )
    parser.add_argument(
        "--joint-cell-regulon-attenuation-batch-size",
        type=int,
        default=32,
        help="Inference batch size for held-out joint cell-population/regulon attenuation when enabled.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cells", type=int, default=0, help="Debug only: random subsample of cells.")
    parser.add_argument(
        "--external-max-cells-per-patient",
        type=int,
        default=0,
        help="External-manifest only: deterministic per-patient cell cap applied before gene alignment; 0 disables.",
    )
    parser.add_argument(
        "--celltype-column",
        type=str,
        default="celltypist_fine_label",
        help="Celltype column used for pseudo-bulk grouping.",
    )
    parser.add_argument(
        "--min-cells-per-pseudobulk",
        type=int,
        default=5,
        help="Drop patient x celltype pseudo-bulk groups with fewer than this many cells.",
    )
    parser.add_argument(
        "--pseudobulk-stats",
        type=str,
        default="mean",
        choices=["mean", "mean_var"],
        help="Pseudo-bulk statistics used before regulon scoring.",
    )
    parser.add_argument(
        "--train-resample-mode",
        type=str,
        default="subsample",
        choices=["none", "subsample", "bootstrap"],
        help="Augment training patients by resampling cells before pseudo-bulk/regulon.",
    )
    parser.add_argument(
        "--train-resample-fraction",
        type=float,
        default=0.8,
        help="Fraction of each training patient's cells used for each resampled variant.",
    )
    parser.add_argument(
        "--train-resample-k",
        type=int,
        default=4,
        help="Number of additional resampled variants per training patient.",
    )
    parser.add_argument(
        "--resample-scope",
        type=str,
        default="patient",
        choices=["patient", "celltype", "hybrid"],
        help="Whether resampling draws cells from the full patient pool, within each celltype, or only within abundant celltypes while keeping rare celltypes intact.",
    )
    parser.add_argument(
        "--resample-hybrid-min-cells",
        type=int,
        default=12,
        help="When resample_scope=hybrid, patient x celltype groups smaller than this are kept intact instead of being resampled.",
    )
    parser.add_argument(
        "--resample-hybrid-patient-min-cells",
        type=int,
        default=0,
        help="When resample_scope=hybrid, patients with fewer than this many total cells fall back to patient-level resampling; 0 disables the fallback.",
    )
    parser.add_argument(
        "--resample-hybrid-min-train-patients",
        type=int,
        default=0,
        help="When resample_scope=hybrid, folds with fewer than this many training patients fall back to patient-level resampling for the whole fold; 0 disables the fallback.",
    )
    parser.add_argument(
        "--train-keep-original",
        action="store_true",
        default=True,
        help="Keep the original full-cell training patient alongside resampled variants.",
    )
    parser.add_argument(
        "--test-multicrop-views",
        type=int,
        default=1,
        help="Number of additional test-time subsampled views per patient; <=1 disables multi-crop voting.",
    )
    parser.add_argument(
        "--test-multicrop-fraction",
        type=float,
        default=0.8,
        help="Fraction of each test patient's cells used for each multi-crop view.",
    )
    parser.add_argument(
        "--test-multicrop-keep-original",
        action="store_true",
        default=False,
        help="Include the original full-cell test patient together with the subsampled views before prediction averaging.",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument(
        "--patient-mixup-alpha",
        type=float,
        default=0.4,
        help="Apply ScRAT-inspired patient token mixup during training when >0.",
    )
    parser.add_argument(
        "--patient-mixup-prob",
        type=float,
        default=0.5,
        help="Probability of applying patient token mixup to a training batch.",
    )
    parser.add_argument(
        "--patient-mixup-pairing",
        type=str,
        default="any",
        choices=["any", "same_label"],
        help="Whether patient mixup can pair across labels or only within the same label.",
    )
    parser.add_argument(
        "--token-mixup-aug-samples",
        type=int,
        default=0,
        help="Generate this many offline token-space pseudo-samples from the training split each fold; 0 disables the augmentation.",
    )
    parser.add_argument(
        "--token-mixup-aug-alpha",
        type=float,
        default=0.4,
        help="Beta(alpha, alpha) parameter for offline token-space pseudo-sample mixup.",
    )
    parser.add_argument(
        "--token-mixup-aug-pairing",
        type=str,
        default="any",
        choices=["any", "same_label"],
        help="Pairing policy for offline token-space pseudo-sample mixup.",
    )
    parser.add_argument(
        "--append-global-cell-token",
        action="store_true",
        help="Append one extra all-cells pseudo-bulk token per patient on top of the celltype tokens.",
    )
    parser.add_argument(
        "--global-cell-token-name",
        type=str,
        default="__GLOBAL_CELL__",
        help="Celltype name used for the appended all-cells global token.",
    )
    parser.add_argument(
        "--global-cell-dual-view",
        action="store_true",
        help="Build a separate all-cells branch and fuse it with the gene-state patient embedding instead of appending it as a standard token.",
    )
    parser.add_argument(
        "--global-cell-late-fusion",
        action="store_true",
        help="Train gene-state and dual-view models separately, then select a probability-level fusion alpha on the fold validation split.",
    )
    parser.add_argument(
        "--global-cell-late-fusion-alphas",
        type=str,
        default="0.0,0.1,0.2,0.3,0.5",
        help="Comma-separated alpha candidates used when global_cell_late_fusion is enabled.",
    )
    parser.add_argument(
        "--global-cell-hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension used by the global-cell dual-view branch encoder.",
    )
    parser.add_argument(
        "--global-cell-gate-bias",
        type=float,
        default=-2.0,
        help="Initial bias for the dual-view fusion gate; negative values keep the gene-state branch dominant at initialization.",
    )
    parser.add_argument(
        "--cell-branch-late-fusion",
        action="store_true",
        help="Train a separate cell-level regulon branch on fixed-size cell crops and fuse it with gene-state probabilities on the validation split.",
    )
    parser.add_argument(
        "--cell-branch-late-fusion-alphas",
        type=str,
        default="0.0,0.1,0.2,0.3,0.5,0.7,1.0",
        help="Comma-separated alpha candidates used when cell_branch_late_fusion is enabled.",
    )
    parser.add_argument(
        "--cell-branch-feature-backbone",
        type=str,
        default="regulon",
        choices=["regulon", "raw_hvg"],
        help="Cell-level feature backbone: regulon activities or training-cell-selected raw HVGs.",
    )
    parser.add_argument(
        "--cell-branch-raw-hvg-top-genes",
        type=int,
        default=512,
        help="Number of training-cell HVGs kept when --cell-branch-feature-backbone raw_hvg is used.",
    )
    parser.add_argument(
        "--cell-branch-top-regulons",
        type=int,
        default=0,
        help="Number of training-variance-ranked regulons kept for the cell-level branch (<=0 keeps all available regulons).",
    )
    parser.add_argument(
        "--cell-branch-crop-size",
        type=int,
        default=256,
        help="Number of cells per fixed-size crop for the cell-level branch.",
    )
    parser.add_argument(
        "--cell-branch-train-crops",
        type=int,
        default=12,
        help="Number of random crops generated per training patient for the cell-level branch.",
    )
    parser.add_argument(
        "--cell-branch-test-crops",
        type=int,
        default=24,
        help="Number of random crops generated per test patient for the cell-level branch.",
    )
    parser.add_argument(
        "--cell-branch-sampling",
        type=str,
        default="hybrid",
        choices=["celltype_stratified", "uniform", "hybrid"],
        help="How fixed-size cell crops are sampled within each patient for the cell-level branch.",
    )
    parser.add_argument(
        "--cell-branch-hybrid-stratified-frac",
        type=float,
        default=0.5,
        help="When cell_branch_sampling=hybrid, fraction of each crop allocated to celltype-stratified sampling before filling the remainder uniformly.",
    )
    parser.add_argument(
        "--cell-branch-score-chunk-size",
        type=int,
        default=4096,
        help="Chunk size used when computing cell-level regulon scores for the cell branch.",
    )
    parser.add_argument(
        "--cell-branch-regulon-normalization",
        type=str,
        default="global",
        choices=["global", "celltype_zscore", "concat_celltype_zscore"],
        help="How to normalize cell-level regulon scores before crop construction; default keeps the existing global z-score behavior.",
    )
    parser.add_argument(
        "--cell-branch-celltype-norm-min-cells",
        type=int,
        default=20,
        help="Minimum number of training cells required for a cell type to receive its own regulon normalization statistics in the cell branch.",
    )
    parser.add_argument(
        "--cell-branch-embed-dim",
        type=int,
        default=96,
        help="Embedding size for the lightweight cell-level attention branch.",
    )
    parser.add_argument(
        "--cell-branch-hidden-dim",
        type=int,
        default=128,
        help="Hidden dimension for the cell-level regulon branch encoder.",
    )
    parser.add_argument(
        "--cell-branch-attn-heads",
        type=int,
        default=4,
        help="Number of self-attention heads used by the cell-level branch.",
    )
    parser.add_argument(
        "--cell-branch-pooling",
        type=str,
        default="mean",
        choices=["mean", "attention"],
        help="Pooling used after the lightweight cell-level self-attention block.",
    )
    parser.add_argument(
        "--cell-branch-bag-training",
        action="store_true",
        help="Train the cell branch at the patient level by grouping multiple fixed-size crops into one bag per patient.",
    )
    parser.add_argument(
        "--cell-branch-bag-pooling",
        type=str,
        default="mean",
        choices=["mean", "attention"],
        help="Pooling used to aggregate multiple crop embeddings into one patient embedding when cell_branch_bag_training is enabled.",
    )
    parser.add_argument(
        "--cell-branch-mixup-alpha",
        type=float,
        default=0.4,
        help="Beta(alpha, alpha) parameter for ScRAT-style crop mixup in the cell branch; <=0 disables it.",
    )
    parser.add_argument(
        "--cell-branch-mixup-prob",
        type=float,
        default=0.5,
        help="Probability of applying ScRAT-style crop mixup to each cell-branch training batch.",
    )
    parser.add_argument(
        "--cell-branch-mixup-pairing",
        type=str,
        default="same_label",
        choices=["same_label", "any"],
        help="Pairing policy for cell-branch crop mixup.",
    )
    parser.add_argument(
        "--cell-branch-early-stop-metric",
        type=str,
        default="same_as_early_stop",
        choices=["same_as_early_stop", "balanced_acc", "auroc", "macro_f1", "loss"],
        help="Validation metric used for cell-branch early stopping; by default it follows --early-stop-metric.",
    )
    parser.add_argument(
        "--cell-branch-fusion-metric",
        type=str,
        default="auroc",
        choices=["same_as_early_stop", "balanced_acc", "auroc", "macro_f1", "loss"],
        help="Validation metric used to choose the cell-branch late-fusion alpha.",
    )
    parser.add_argument(
        "--cell-branch-fusion-tie-break",
        type=str,
        default="smallest_nonzero",
        choices=["smallest", "smallest_nonzero", "largest", "closest_to_half"],
        help="How to break ties between equally scoring cell-branch fusion alphas.",
    )
    parser.add_argument(
        "--cell-branch-fusion-select",
        type=str,
        default="val_split",
        choices=["val_split", "inner_cv_calibrated"],
        help="How to choose the cell-branch late-fusion alpha: the legacy validation split or a stricter inner-CV path that only uses outer-train patients.",
    )
    parser.add_argument(
        "--cell-branch-fusion-inner-folds",
        type=int,
        default=3,
        help="Number of grouped inner folds used when cell_branch_fusion_select=inner_cv_calibrated.",
    )
    parser.add_argument(
        "--cell-branch-fusion-default-alpha",
        type=float,
        default=0.5,
        help="Symmetric fallback alpha used when no validation or inner-CV selection is available.",
    )
    parser.add_argument(
        "--cell-branch-fusion-temperature-grid",
        type=str,
        default="0.5,0.75,1.0,1.25,1.5,2.0,3.0",
        help="Comma-separated temperature candidates used to calibrate gene-state and cell-branch probabilities before fair fusion.",
    )
    parser.add_argument(
        "--no-cell-branch-fusion-calibration",
        dest="cell_branch_fusion_calibrate",
        action="store_false",
        help="Disable branch-wise temperature scaling before fair cell-branch fusion.",
    )
    parser.set_defaults(cell_branch_fusion_calibrate=True)
    parser.add_argument(
        "--view-consistency-weight",
        type=float,
        default=0.1,
        help="Weight for multi-view consistency training; set to 0 to disable the auxiliary loss.",
    )
    parser.add_argument(
        "--view-consistency-select",
        type=str,
        default="manual",
        choices=["manual", "auto", "inner_cv"],
        help="Whether to use the configured consistency weight directly or choose off/on via the inner validation split.",
    )
    parser.add_argument(
        "--view-consistency-inner-folds",
        type=int,
        default=3,
        help="Number of grouped inner folds used when view_consistency_select=inner_cv.",
    )
    parser.add_argument(
        "--view-consistency-auto-weight",
        type=float,
        default=0.1,
        help="Consistency weight used for the 'on' candidate when view_consistency_select=auto.",
    )
    parser.add_argument(
        "--view-consistency-keep-prob",
        type=float,
        default=0.8,
        help="Per-token keep probability when building the second training view.",
    )
    parser.add_argument(
        "--view-consistency-min-keep-tokens",
        type=int,
        default=2,
        help="Always keep at least this many valid tokens in the second training view.",
    )
    parser.add_argument(
        "--view-consistency-loss",
        type=str,
        default="js",
        choices=["js", "sym_kl", "mse"],
        help="Consistency loss used between the two training views.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Apply label smoothing to hard-label cross-entropy; soft targets from mixup are left unchanged.",
    )
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--early-stop-metric",
        type=str,
        default="balanced_acc",
        choices=["balanced_acc", "auroc", "macro_f1", "loss"],
        help="Validation metric for early stopping.",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument(
        "--token-self-attn-heads",
        type=int,
        default=0,
        help=(
            "Optional tiny self-attention block over HIT patient tokens before dot pooling; "
            "0 preserves the original dot-attention-only branch."
        ),
    )
    parser.add_argument(
        "--celltype-embed-dim",
        type=int,
        default=0,
        help="Append a learnable low-dimensional celltype embedding to each token before the shared encoder.",
    )
    parser.add_argument(
        "--celltype-embed-init",
        type=str,
        default="normal",
        choices=["normal", "zero"],
        help="Initialization used for the learnable celltype embedding table.",
    )
    parser.add_argument(
        "--celltype-embed-init-std",
        type=float,
        default=0.02,
        help="Standard deviation used when celltype_embed_init=normal.",
    )
    parser.add_argument(
        "--celltype-embed-no-weight-decay",
        action="store_true",
        default=True,
        help="Exclude the celltype embedding table from AdamW weight decay.",
    )
    parser.add_argument(
        "--composition-hidden-dim",
        type=int,
        default=0,
        help="Project patient-level celltype-fraction composition into a small side channel and concatenate it before classification; 0 disables it.",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--source-domain-balanced-loss",
        action="store_true",
        help=(
            "Average supervised training loss across source cohorts within each mini-batch. "
            "This source-only robustness option is disabled by default."
        ),
    )
    parser.add_argument(
        "--source-domain-balanced-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Blend weight for source-domain-balanced loss when enabled. "
            "0.0 keeps ordinary ERM loss; 1.0 matches the previous hard domain-balanced replacement."
        ),
    )
    parser.add_argument(
        "--source-domain-balanced-sampler",
        action="store_true",
        help=(
            "Use inverse-source-cohort weighted sampling during source training while keeping ordinary supervised loss. "
            "This source-only robustness option is disabled by default."
        ),
    )
    parser.add_argument(
        "--source-domain-vrex-weight",
        type=float,
        default=0.0,
        help=(
            "Optional VREx-style source risk variance penalty weight. "
            "0 disables it; small values such as 0.01 keep ordinary ERM as the main objective."
        ),
    )
    parser.add_argument(
        "--cohort-adversarial-weight",
        type=float,
        default=0.0,
        help="Optional source-cohort adversarial loss weight on the HIT patient embedding. 0 disables it.",
    )
    parser.add_argument(
        "--cohort-adversarial-grl-scale",
        type=float,
        default=1.0,
        help="Gradient reversal scale for the optional cohort adversarial head.",
    )
    parser.add_argument(
        "--cohort-adversarial-warmup-epochs",
        type=int,
        default=0,
        help=(
            "Linearly ramp cohort adversarial weight and GRL scale from 0 to their target values "
            "over this many epochs. 0 keeps the fixed-weight behavior."
        ),
    )
    parser.add_argument(
        "--cohort-adversarial-hidden-dim",
        type=int,
        default=64,
        help="Hidden dimension for the optional cohort adversarial classifier.",
    )
    parser.add_argument(
        "--state-feature-mode",
        type=str,
        default="pc1_dualstats_topmean",
        choices=[
            "none",
            "pc1_highfrac",
            "pc1_dualstats",
            "pc1_dualstats_topmean",
            "pc1_dualstats_topmean_proto_margin",
            "pc1_dualstats_topmean_signal_topk",
            "pc1_dualstats_topmean_signal_softtopk",
            "pc1_state_split",
            "pc1_state_split_topk",
            "pc1_state_multisplit_topk",
            "prototype_split_topk",
            "prototype_split_topk_dualstats_topmean",
            "shared_prototype",
            "shared_prototype_dualstats_topmean",
        ],
        help="Training-fold celltype-state enhancement: append one/two state stats or split selected celltypes into binary, multi-bin, or prototype tokens.",
    )
    parser.add_argument(
        "--state-source",
        type=str,
        default="scgpt",
        choices=["expr", "scgpt"],
        help="Source used to fit celltype state axes: raw expression or precomputed scGPT cell embeddings.",
    )
    parser.add_argument(
        "--state-top-genes",
        type=int,
        default=64,
        help="Number of variable genes used to fit each celltype state axis.",
    )
    parser.add_argument(
        "--state-min-cells",
        type=int,
        default=50,
        help="Minimum training cells required to fit a celltype state axis.",
    )
    parser.add_argument(
        "--state-high-quantile",
        type=float,
        default=0.70,
        help="Training-score quantile for the high-activity state, shared across all datasets.",
    )
    parser.add_argument(
        "--state-split-topk",
        type=int,
        default=5,
        help="For state split top-k modes, split only the top-k modeled celltypes selected by the configured split-selection rule.",
    )
    parser.add_argument(
        "--state-split-select-mode",
        type=str,
        default="coverage",
        choices=["coverage", "signal"],
        help="How to choose which modeled celltypes get split: by training patient coverage or by training-fold label-associated state signal.",
    )
    parser.add_argument(
        "--state-split-bins",
        type=int,
        default=3,
        help="For pc1_state_multisplit_topk, number of within-celltype state bins learned from training-fold quantiles.",
    )
    parser.add_argument(
        "--state-split-min-patients",
        type=int,
        default=10,
        help="For state split top-k modes, require at least this many training patients before splitting a celltype.",
    )
    parser.add_argument(
        "--state-signal-topk",
        type=int,
        default=4,
        help="For signal-aware dualstats modes, keep or emphasize only the top-k training-fold signal-ranked celltypes (<=0 keeps all eligible).",
    )
    parser.add_argument(
        "--state-signal-min-patients",
        type=int,
        default=10,
        help="For signal-aware dualstats modes, require at least this many training patients before a celltype can contribute state signal.",
    )
    parser.add_argument(
        "--state-feature-count-shrinkage-prior",
        type=float,
        default=0.0,
        help="Shrink z-scored state features toward zero for low-cell-count tokens using sqrt(cell_count / (cell_count + prior)).",
    )
    parser.add_argument(
        "--state-label-orient",
        action="store_true",
        help="Orient each training-fold celltype state axis toward the patient-label-separating tail before deriving high-state features.",
    )
    parser.add_argument(
        "--state-select-mode",
        type=str,
        default="inner_cv",
        choices=["manual", "inner_cv", "train_patient_gate"],
        help="Whether to use the configured state/test-multicrop settings directly or choose from a small train-only candidate grid via grouped inner CV.",
    )
    parser.add_argument(
        "--state-select-train-patient-threshold",
        type=int,
        default=0,
        help=(
            "When state_select_mode=train_patient_gate, use the configured manual state "
            "candidate if the outer-fold training patient count is below this threshold; "
            "otherwise run the standard inner-CV state selector."
        ),
    )
    parser.add_argument(
        "--state-select-inner-folds",
        type=int,
        default=2,
        help="Number of grouped inner folds used when state_select_mode=inner_cv.",
    )
    parser.add_argument(
        "--state-select-metric",
        type=str,
        default="same_as_early_stop",
        choices=["same_as_early_stop", "balanced_acc", "auroc", "macro_f1", "loss"],
        help="Metric used to rank state-selection candidates on inner CV; by default it follows --early-stop-metric.",
    )
    parser.add_argument(
        "--state-select-candidate-modes",
        type=str,
        default="none",
        help="Comma-separated state_feature_mode candidates considered when state_select_mode=inner_cv; the manual config is always included.",
    )
    parser.add_argument(
        "--state-select-candidate-quantiles",
        type=str,
        default="0.70",
        help="Comma-separated state_high_quantile candidates considered for non-'none' state candidates during inner-CV state selection.",
    )
    parser.add_argument(
        "--state-select-candidate-label-orient",
        type=str,
        default="false",
        help="Comma-separated boolean candidates for state_label_orient considered during inner-CV state selection.",
    )
    parser.add_argument(
        "--state-select-candidate-multicrop-views",
        type=str,
        default="1",
        help="Comma-separated test_multicrop_views candidates considered during inner-CV state selection.",
    )
    parser.add_argument(
        "--prototype-topk",
        type=int,
        default=4,
        help="For prototype_split_topk, split only the top-k signal/coverage-ranked training celltypes (<=0 keeps all eligible).",
    )
    parser.add_argument(
        "--prototype-k",
        type=int,
        default=3,
        help="For prototype_split_topk, number of within-celltype prototypes to learn per selected celltype.",
    )
    parser.add_argument(
        "--prototype-top-genes",
        type=int,
        default=64,
        help="For prototype_split_topk, number of variable features used to fit each celltype prototype model.",
    )
    parser.add_argument(
        "--prototype-min-cells",
        type=int,
        default=80,
        help="For prototype_split_topk, minimum training cells required before fitting prototypes for a celltype.",
    )
    parser.add_argument(
        "--prototype-min-patients",
        type=int,
        default=10,
        help="For prototype_split_topk, require at least this many training patients before a celltype can be selected.",
    )
    parser.add_argument(
        "--prototype-select-mode",
        type=str,
        default="signal",
        choices=["coverage", "signal"],
        help="How to choose which celltypes receive prototype tokenization: by training patient coverage or by training-fold label-associated state signal.",
    )
    parser.add_argument(
        "--prototype-pca-dim",
        type=int,
        default=8,
        help="For prototype_split_topk, PCA dimension used before KMeans within each selected celltype.",
    )
    parser.add_argument(
        "--gene-state-mode",
        "--middle-branch-mode",
        dest="gene_state_mode",
        type=str,
        default="shared_prototype",
        choices=["none", "shared_prototype"],
        help="Gene-state branch tokenization mode. The legacy --middle-branch-mode spelling remains accepted for compatibility.",
    )
    parser.add_argument(
        "--shared-prototype-k",
        type=int,
        default=24,
        help="For shared_prototype modes, number of training-fold shared prototypes learned over all training cells.",
    )
    parser.add_argument(
        "--shared-prototype-top-features",
        type=int,
        default=128,
        help="For shared_prototype modes, number of variable expression or embedding dimensions used to fit the shared codebook.",
    )
    parser.add_argument(
        "--shared-prototype-fit-max-cells",
        type=int,
        default=120000,
        help="For shared_prototype modes, maximum number of training cells subsampled when fitting the shared KMeans codebook; <=0 keeps all cells.",
    )
    parser.add_argument(
        "--shared-prototype-pca-dim",
        type=int,
        default=16,
        help="For shared_prototype modes, PCA dimension used before KMeans on the shared training-fold codebook fit.",
    )
    parser.add_argument(
        "--shared-prototype-token-prefix",
        type=str,
        default="__GENE_STATE__",
        help="Token prefix used when replacing patient x celltype groups with shared prototype groups.",
    )
    parser.add_argument(
        "--shared-prototype-token-mode",
        type=str,
        default="prototype_only",
        choices=["prototype_only", "celltype_intersection"],
        help="Whether shared prototype tokenization replaces tokens with pure prototype ids or intersects prototypes with the original celltype labels.",
    )
    parser.add_argument(
        "--gene-state-weight-mode",
        "--middle-branch-weight-mode",
        dest="gene_state_weight_mode",
        type=str,
        default="none",
        choices=["none", "prototype_margin_sigmoid"],
        help="Optional per-cell weighting for gene-state aggregation. prototype_margin_sigmoid downweights ambiguous prototype assignments before token aggregation.",
    )
    parser.add_argument(
        "--gene-state-weight-temperature",
        "--middle-branch-weight-temperature",
        dest="gene_state_weight_temperature",
        type=float,
        default=1.0,
        help="Temperature used when converting prototype margins into sigmoid aggregation weights.",
    )
    parser.add_argument(
        "--gene-state-weight-floor",
        "--middle-branch-weight-floor",
        dest="gene_state_weight_floor",
        type=float,
        default=0.25,
        help="Minimum retained weight fraction for weighted gene-state aggregation.",
    )
    parser.add_argument(
        "--gene-state-weight-normalize",
        "--middle-branch-weight-normalize",
        dest="gene_state_weight_normalize",
        type=str,
        default="mean1",
        choices=["none", "mean1"],
        help="How to normalize gene-state cell weights after conversion from prototype margins.",
    )
    parser.add_argument("--dorothea-levels", type=str, default="ABC")
    parser.add_argument("--tmin", type=int, default=5)
    parser.add_argument(
        "--feature-backbone",
        type=str,
        default="regulon",
        choices=["regulon", "raw_hvg"],
        help="Patient-token feature backbone: regulon scores for the main model or train-fold-selected raw HVGs for ablation.",
    )
    parser.add_argument(
        "--raw-hvg-top-genes",
        type=int,
        default=512,
        help="Number of train-fold variable genes kept when --feature-backbone raw_hvg is used.",
    )
    parser.add_argument(
        "--raw-hvg-normalization",
        type=str,
        default="source_zscore",
        choices=["source_zscore", "row_zscore"],
        help="Raw-HVG patient-token normalization; row_zscore reduces cross-cohort global expression shifts.",
    )
    parser.add_argument(
        "--top-regulons",
        type=int,
        default=300,
        help="Keep top-N variable regulons per fold per statistic block (<=0 keeps all).",
    )
    parser.set_defaults(state_label_orient=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.gene_state_mode) != "none" and str(args.state_feature_mode).startswith("shared_prototype"):
        raise ValueError("Use either --gene-state-mode shared_prototype or the legacy shared_prototype state mode, not both.")
    if str(args.state_feature_mode) == "pc1_dualstats_topmean_proto_margin" and str(args.gene_state_mode) != "shared_prototype":
        raise ValueError("pc1_dualstats_topmean_proto_margin requires --gene-state-mode shared_prototype.")
    if args.append_global_cell_token and args.global_cell_dual_view:
        raise ValueError("--append-global-cell-token and --global-cell-dual-view are mutually exclusive.")
    if args.append_global_cell_token and args.global_cell_late_fusion:
        raise ValueError("--append-global-cell-token and --global-cell-late-fusion are mutually exclusive.")
    if args.global_cell_dual_view and args.global_cell_late_fusion:
        raise ValueError("--global-cell-dual-view and --global-cell-late-fusion are mutually exclusive.")
    if args.cell_branch_late_fusion and (
        args.append_global_cell_token or args.global_cell_dual_view or args.global_cell_late_fusion
    ):
        raise ValueError("--cell-branch-late-fusion is mutually exclusive with the existing global-cell branch flags.")
    set_seed(args.seed)

    if args.external_manifest:
        manifest = json.loads(Path(args.external_manifest).read_text())
        selected_configs = [
            DatasetConfig(
                name=str(args.dataset if args.dataset != "all" else manifest["dataset_name"]),
                path=str(args.external_manifest),
                instance_col="external_instance",
                split_group_col="external_split_group",
                label_col="external_label",
                fold_col="external_fold",
                celltype_col="external_celltype",
            )
        ]
    else:
        if not args.dataset_registry:
            raise ValueError("Provide --dataset-registry for within-dataset training.")
        datasets = load_dataset_registry(args.dataset_registry)
        selected = list(datasets.keys()) if args.dataset == "all" else [args.dataset]
        missing = [name for name in selected if name not in datasets]
        if missing:
            raise KeyError(f"Unknown dataset(s) without --external-manifest: {missing}")
        selected_configs = [datasets[name] for name in selected]
    all_summaries = []
    for cfg in selected_configs:
        summary = run_dataset(cfg, args)
        all_summaries.append(summary)

    if len(all_summaries) > 1:
        out_path = Path(args.output_dir) / "all_datasets_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
