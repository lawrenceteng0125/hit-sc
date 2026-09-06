"""Patient-by-celltype aggregation used to construct branch input tokens."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hit_mainline.io_utils import majority_vote


def _compute_group_summary_matrices(
    group_mat: sp.csr_matrix,
    x_cells: sp.csr_matrix,
    include_variance: bool,
    cell_weights: np.ndarray | None = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix | None, np.ndarray, np.ndarray]:
    raw_counts = np.asarray(group_mat.sum(axis=1)).ravel().astype(np.float32)
    raw_counts[raw_counts == 0.0] = 1.0

    if cell_weights is None:
        weight_totals = raw_counts.copy()
        weighted_group_mat = group_mat
    else:
        w = np.asarray(cell_weights, dtype=np.float32).reshape(-1)
        if w.shape[0] != x_cells.shape[0]:
            raise ValueError("cell_weights length does not match number of cells")
        weight_totals = np.asarray(group_mat @ w).ravel().astype(np.float32)
        weight_totals[weight_totals <= 0.0] = 1.0
        weighted_group_mat = group_mat @ sp.diags(w, offsets=0, format="csr")

    weighted_sum = (weighted_group_mat @ x_cells).tocsr()
    mean_expr = weighted_sum.multiply(1.0 / weight_totals[:, None]).tocsr()

    var_expr = None
    if include_variance:
        sq_cells = x_cells.copy().tocsr().astype(np.float32)
        if sq_cells.nnz:
            sq_cells.data **= 2
        weighted_sq_sum = (weighted_group_mat @ sq_cells).tocsr()
        mean_sq = weighted_sq_sum.multiply(1.0 / weight_totals[:, None]).tocsr()
        var_expr = (mean_sq - mean_expr.multiply(mean_expr)).tocsr()
        if var_expr.nnz:
            var_expr.data = np.maximum(var_expr.data, 0.0)
            var_expr.eliminate_zeros()
    return mean_expr, var_expr, raw_counts, weight_totals


def _aggregate_group_scalar_means(
    group_mat: sp.csr_matrix,
    values: np.ndarray,
    weight_totals: np.ndarray,
    cell_weights: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if arr.shape[0] != group_mat.shape[1]:
        raise ValueError("group scalar values length does not match number of cells")
    if cell_weights is not None:
        w = np.asarray(cell_weights, dtype=np.float32).reshape(-1)
        if w.shape[0] != arr.shape[0]:
            raise ValueError("cell_weights length does not match scalar values")
        arr = arr * w
    sums = np.asarray(group_mat @ arr).ravel().astype(np.float32)
    denom = np.asarray(weight_totals, dtype=np.float32).reshape(-1).copy()
    denom[denom <= 0.0] = 1.0
    return sums / denom


def aggregate_pseudobulk_from_cells(
    x_cells: sp.csr_matrix,
    cell_df: pd.DataFrame,
    include_variance: bool = False,
    cell_weights: np.ndarray | None = None,
    group_scalar_values: Dict[str, np.ndarray] | None = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix | None, pd.DataFrame]:
    work_df = cell_df.reset_index(drop=True).copy()
    if "base_instance" not in work_df.columns:
        work_df["base_instance"] = work_df["instance"].astype(str)

    pair_sep = "__PAIRSEP__"
    pair_key = work_df["instance"] + pair_sep + work_df["celltype"]
    group_ids, pair_uniques = pd.factorize(pair_key, sort=True)

    n_cells = work_df.shape[0]
    n_groups = len(pair_uniques)
    rows = group_ids.astype(np.int64)
    cols = np.arange(n_cells, dtype=np.int64)
    vals = np.ones(n_cells, dtype=np.float32)
    group_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_groups, n_cells), dtype=np.float32)

    mean_expr, var_expr, counts, weight_totals = _compute_group_summary_matrices(
        group_mat,
        x_cells,
        include_variance,
        cell_weights=cell_weights,
    )

    instance_label = work_df.groupby("instance", observed=True)["label"].agg(majority_vote)
    instance_fold = work_df.groupby("instance", observed=True)["fold"].agg(
        lambda x: int(pd.to_numeric(x, errors="coerce").mode().iloc[0])
    )
    instance_base = work_df.groupby("instance", observed=True)["base_instance"].agg(majority_vote)

    split_cols = pd.Series(pair_uniques).str.split(pair_sep, n=1, expand=True, regex=False)
    meta = pd.DataFrame(
        {
            "instance": split_cols.iloc[:, 0].astype(str).values,
            "celltype": split_cols.iloc[:, 1].astype(str).values,
            "cell_count": counts.astype(np.float32),
            "weight_sum": weight_totals.astype(np.float32),
        }
    )
    meta["base_instance"] = meta["instance"].map(instance_base)
    meta["label"] = meta["instance"].map(instance_label)
    meta["fold"] = meta["instance"].map(instance_fold)
    if group_scalar_values:
        for col_name, values in group_scalar_values.items():
            meta[col_name] = _aggregate_group_scalar_means(
                group_mat,
                values,
                weight_totals=weight_totals,
                cell_weights=cell_weights,
            )
    keep = meta["label"].notna() & meta["fold"].notna() & meta["base_instance"].notna()
    if not bool(keep.all()):
        mask = keep.to_numpy()
        meta = meta.loc[keep].reset_index(drop=True)
        mean_expr = mean_expr[mask]
        if var_expr is not None:
            var_expr = var_expr[mask]
    else:
        meta = meta.reset_index(drop=True)
    meta["base_instance"] = meta["base_instance"].astype(str)
    meta["fold"] = meta["fold"].astype(int)
    inst_totals = meta.groupby("instance", observed=True)["cell_count"].transform("sum").astype(np.float32)
    inst_totals = inst_totals.clip(lower=1.0)
    meta["cell_fraction"] = meta["cell_count"].astype(np.float32) / inst_totals
    return mean_expr, var_expr, meta


def sample_patient_rows_by_scope(
    patient_rows: np.ndarray,
    patient_celltypes: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
    replace: bool,
    resample_scope: str,
    hybrid_min_cells: int,
    hybrid_patient_min_cells: int,
) -> np.ndarray:
    if resample_scope == "patient":
        sample_size = max(1, int(round(patient_rows.shape[0] * fraction)))
        return rng.choice(patient_rows, size=sample_size, replace=replace).astype(np.int64, copy=False)

    if resample_scope not in {"celltype", "hybrid"}:
        raise ValueError(f"Unsupported resample_scope: {resample_scope}")

    if (
        resample_scope == "hybrid"
        and int(hybrid_patient_min_cells) > 0
        and int(patient_rows.shape[0]) < int(hybrid_patient_min_cells)
    ):
        sample_size = max(1, int(round(patient_rows.shape[0] * fraction)))
        return rng.choice(patient_rows, size=sample_size, replace=replace).astype(np.int64, copy=False)

    sampled_parts: List[np.ndarray] = []
    unique_ct, inv = np.unique(patient_celltypes, return_inverse=True)
    for local_idx, _ in enumerate(unique_ct):
        ct_rows = patient_rows[inv == local_idx]
        if resample_scope == "hybrid" and ct_rows.shape[0] < int(hybrid_min_cells):
            sampled_ct_rows = ct_rows.astype(np.int64, copy=False)
        else:
            ct_sample_size = max(1, int(round(ct_rows.shape[0] * fraction)))
            sampled_ct_rows = rng.choice(ct_rows, size=ct_sample_size, replace=replace).astype(np.int64, copy=False)
        sampled_parts.append(sampled_ct_rows)
    if not sampled_parts:
        return np.zeros((0,), dtype=np.int64)
    return np.concatenate(sampled_parts, axis=0)


def build_train_resampled_pseudobulk(
    x_cells: sp.csr_matrix,
    cell_df: pd.DataFrame,
    mode: str,
    fraction: float,
    num_variants: int,
    seed: int,
    keep_original: bool,
    resample_scope: str = "patient",
    hybrid_min_cells: int = 12,
    hybrid_patient_min_cells: int = 0,
    hybrid_min_train_patients: int = 0,
    include_variance: bool = False,
    cell_weights: np.ndarray | None = None,
    group_scalar_values: Dict[str, np.ndarray] | None = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix | None, pd.DataFrame]:
    if mode == "none" or num_variants <= 0:
        return aggregate_pseudobulk_from_cells(
            x_cells,
            cell_df,
            include_variance=include_variance,
            cell_weights=cell_weights,
            group_scalar_values=group_scalar_values,
        )
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError(f"train_resample_fraction must be in (0, 1], got {fraction}")

    work_df = cell_df.reset_index(drop=True).copy()
    if "base_instance" not in work_df.columns:
        work_df["base_instance"] = work_df["instance"].astype(str)

    rng = np.random.default_rng(seed)
    patient_to_idx = work_df.groupby("instance", observed=True).indices
    effective_resample_scope = str(resample_scope)
    if (
        effective_resample_scope == "hybrid"
        and int(hybrid_min_train_patients) > 0
        and len(patient_to_idx) < int(hybrid_min_train_patients)
    ):
        effective_resample_scope = "patient"
    patient_label = work_df.groupby("instance", observed=True)["label"].agg(majority_vote)
    patient_fold = work_df.groupby("instance", observed=True)["fold"].agg(
        lambda x: int(pd.to_numeric(x, errors="coerce").mode().iloc[0])
    )
    celltypes = work_df["celltype"].to_numpy(dtype=object)
    use_weights = None if cell_weights is None else np.asarray(cell_weights, dtype=np.float32).reshape(-1)

    row_parts: List[np.ndarray] = []
    col_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    meta_rows: List[Dict[str, object]] = []
    group_idx = 0

    for patient in sorted(patient_to_idx):
        patient_rows = np.asarray(patient_to_idx[patient], dtype=np.int64)
        patient_ct = celltypes[patient_rows]
        variant_specs: List[Tuple[str, np.ndarray]] = []

        if keep_original:
            variant_specs.append((str(patient), patient_rows))

        for aug_idx in range(num_variants):
            sampled_rows = sample_patient_rows_by_scope(
                patient_rows,
                patient_celltypes=patient_ct,
                fraction=fraction,
                rng=rng,
                replace=(mode == "bootstrap"),
                resample_scope=effective_resample_scope,
                hybrid_min_cells=hybrid_min_cells,
                hybrid_patient_min_cells=hybrid_patient_min_cells,
            )
            variant_specs.append((f"{patient}__{mode}{aug_idx + 1}", sampled_rows))

        for variant_id, sampled_rows in variant_specs:
            sampled_ct = celltypes[sampled_rows]
            uniq_ct, inv = np.unique(sampled_ct, return_inverse=True)
            ct_counts = np.bincount(inv)
            for local_idx, celltype in enumerate(uniq_ct):
                ct_rows = sampled_rows[inv == local_idx]
                row_parts.append(np.full(ct_rows.shape[0], group_idx, dtype=np.int64))
                col_parts.append(ct_rows)
                val_parts.append(np.ones(ct_rows.shape[0], dtype=np.float32))
                meta_rows.append(
                    {
                        "instance": str(variant_id),
                        "base_instance": str(patient),
                        "celltype": str(celltype),
                        "cell_count": np.float32(ct_counts[local_idx]),
                        "label": str(patient_label.loc[patient]),
                        "fold": int(patient_fold.loc[patient]),
                    }
                )
                group_idx += 1

    if group_idx == 0:
        raise RuntimeError("No resampled pseudo-bulk groups were generated.")

    rows = np.concatenate(row_parts, axis=0)
    cols = np.concatenate(col_parts, axis=0)
    vals = np.concatenate(val_parts, axis=0)
    group_mat = sp.csr_matrix((vals, (rows, cols)), shape=(group_idx, x_cells.shape[0]), dtype=np.float32)

    mean_expr, var_expr, counts, weight_totals = _compute_group_summary_matrices(
        group_mat,
        x_cells,
        include_variance,
        cell_weights=use_weights,
    )

    meta = pd.DataFrame(meta_rows)
    meta["cell_count"] = counts.astype(np.float32)
    meta["weight_sum"] = weight_totals.astype(np.float32)
    if group_scalar_values:
        for col_name, values in group_scalar_values.items():
            meta[col_name] = _aggregate_group_scalar_means(
                group_mat,
                values,
                weight_totals=weight_totals,
                cell_weights=use_weights,
            )
    inst_totals = meta.groupby("instance", observed=True)["cell_count"].transform("sum").astype(np.float32)
    inst_totals = inst_totals.clip(lower=1.0)
    meta["cell_fraction"] = meta["cell_count"].astype(np.float32) / inst_totals
    return mean_expr, var_expr, meta


def build_test_multicrop_pseudobulk(
    x_cells: sp.csr_matrix,
    cell_df: pd.DataFrame,
    fraction: float,
    num_views: int,
    seed: int,
    keep_original: bool,
    resample_scope: str = "patient",
    hybrid_min_cells: int = 12,
    hybrid_patient_min_cells: int = 0,
    hybrid_min_train_patients: int = 0,
    include_variance: bool = False,
    cell_weights: np.ndarray | None = None,
    group_scalar_values: Dict[str, np.ndarray] | None = None,
) -> Tuple[sp.csr_matrix, sp.csr_matrix | None, pd.DataFrame]:
    return build_train_resampled_pseudobulk(
        x_cells=x_cells,
        cell_df=cell_df,
        mode="subsample",
        fraction=fraction,
        num_variants=num_views,
        seed=seed,
        keep_original=keep_original,
        resample_scope=resample_scope,
        hybrid_min_cells=hybrid_min_cells,
        hybrid_patient_min_cells=hybrid_patient_min_cells,
        hybrid_min_train_patients=hybrid_min_train_patients,
        include_variance=include_variance,
        cell_weights=cell_weights,
        group_scalar_values=group_scalar_values,
    )


def filter_pseudobulk_by_min_cells(
    mean_expr: sp.csr_matrix,
    var_expr: sp.csr_matrix | None,
    meta: pd.DataFrame,
    min_cells: int,
) -> Tuple[sp.csr_matrix, sp.csr_matrix | None, pd.DataFrame]:
    min_cells = int(min_cells)
    if min_cells <= 1:
        return mean_expr, var_expr, meta.reset_index(drop=True)

    keep = meta["cell_count"].astype(np.float32) >= float(min_cells)
    if bool(keep.all()):
        return mean_expr, var_expr, meta.reset_index(drop=True)

    if int(keep.sum()) == 0:
        raise RuntimeError(
            f"All pseudo-bulk groups were filtered out by min_cells_per_pseudobulk={min_cells}."
        )

    mask = keep.to_numpy()
    filtered_mean = mean_expr[mask]
    filtered_var = var_expr[mask] if var_expr is not None else None
    filtered_meta = meta.loc[keep].reset_index(drop=True)
    inst_totals = filtered_meta.groupby("instance", observed=True)["cell_count"].transform("sum").astype(np.float32)
    inst_totals = inst_totals.clip(lower=1.0)
    filtered_meta["cell_fraction"] = filtered_meta["cell_count"].astype(np.float32) / inst_totals
    return filtered_mean, filtered_var, filtered_meta


def transform_variance_expr(expr: sp.csr_matrix) -> sp.csr_matrix:
    out = expr.copy().tocsr().astype(np.float32)
    if out.nnz:
        out.data = np.log1p(np.maximum(out.data, 0.0))
        out.eliminate_zeros()
    return out
