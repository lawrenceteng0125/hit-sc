from __future__ import annotations

import argparse
from typing import Dict, List, Sequence, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from hit_mainline.config import DatasetConfig


FALLBACK_CELLTYPE_COLUMN = "__constant_unknown_celltype__"
FALLBACK_CELLTYPE_LABEL = "unknown"


def clean_obs_value(v: object) -> str | None:
    if pd.isna(v):
        return None

    s = str(v)
    for _ in range(4):
        if s.startswith('b"') and s.endswith('"'):
            s = s[2:-1]
        if s.startswith("b'") and s.endswith("'"):
            s = s[2:-1]

    s = s.strip()
    if s == "" or s.lower() in {"nan", "none", "nat"}:
        return None
    return s


def resolve_celltype_column(
    cfg: DatasetConfig,
    obs_columns: Sequence[str],
    args: argparse.Namespace,
) -> str:
    if args.celltype_column:
        if args.celltype_column == FALLBACK_CELLTYPE_COLUMN:
            return FALLBACK_CELLTYPE_COLUMN
        if args.celltype_column not in obs_columns:
            preview = ", ".join(sorted(map(str, obs_columns))[:20])
            raise ValueError(
                f"Requested celltype column '{args.celltype_column}' was not found in {cfg.name}. "
                f"Available columns include: {preview}"
            )
        return str(args.celltype_column)
    cfg_celltype_col = str(cfg.celltype_col)
    if cfg_celltype_col == FALLBACK_CELLTYPE_COLUMN:
        return FALLBACK_CELLTYPE_COLUMN
    if cfg_celltype_col not in obs_columns:
        preview = ", ".join(sorted(map(str, obs_columns))[:20])
        raise ValueError(
            f"Configured celltype column '{cfg_celltype_col}' was not found in {cfg.name}. "
            f"Available columns include: {preview}"
        )
    return cfg_celltype_col


def get_celltype_series(obs: pd.DataFrame, celltype_col: str) -> pd.Series:
    if celltype_col == FALLBACK_CELLTYPE_COLUMN:
        return pd.Series(FALLBACK_CELLTYPE_LABEL, index=obs.index)
    return obs[celltype_col].map(clean_obs_value)


def decode_to_str_array(arr: np.ndarray) -> np.ndarray:
    if arr.dtype.kind == "S":
        return np.array([x.decode("utf-8", errors="ignore") for x in arr], dtype=object)
    if arr.dtype.kind == "O":
        out = np.empty(arr.shape[0], dtype=object)
        for i, x in enumerate(arr):
            if isinstance(x, (bytes, bytearray)):
                out[i] = x.decode("utf-8", errors="ignore")
            else:
                out[i] = str(x)
        return out
    if arr.dtype.kind == "U":
        return arr.astype(object)
    return arr.astype(object)


def read_h5ad_axis_column(axis_group: h5py.Group, col: str) -> np.ndarray:
    obj = axis_group[col]
    if isinstance(obj, h5py.Dataset):
        return obj[...]
    if "categories" in obj and "codes" in obj:
        categories = decode_to_str_array(obj["categories"][...])
        codes = obj["codes"][...]
        out = np.empty(codes.shape[0], dtype=object)
        missing = codes < 0
        out[missing] = None
        valid_codes = codes[~missing].astype(np.int64, copy=False)
        out[~missing] = categories[valid_codes]
        return out
    raise ValueError(f"Unsupported h5ad axis column encoding for '{col}'")


def get_obs_columns_h5(path: str) -> List[str]:
    with h5py.File(path, "r") as f:
        return list(map(str, f["obs"].keys()))


def load_minimal_h5ad_parts(
    path: str,
    *,
    obs_cols: Sequence[str],
) -> Tuple[sp.csr_matrix, pd.DataFrame, np.ndarray]:
    with h5py.File(path, "r") as f:
        obs_group = f["obs"]
        obs_data: Dict[str, np.ndarray] = {}
        for col in obs_cols:
            arr = np.asarray(read_h5ad_axis_column(obs_group, str(col)))
            if arr.dtype.kind in {"S", "O", "U"}:
                arr = decode_to_str_array(arr)
            obs_data[str(col)] = arr

        var_group = f["var"]
        if "_index" in var_group:
            base_names = decode_to_str_array(np.asarray(read_h5ad_axis_column(var_group, "_index")))
        elif "index" in var_group:
            base_names = decode_to_str_array(np.asarray(read_h5ad_axis_column(var_group, "index")))
        else:
            raise KeyError("Could not find var index column ('_index' or 'index') in h5ad.")

        if "feature_name" in var_group:
            feature_names = decode_to_str_array(np.asarray(read_h5ad_axis_column(var_group, "feature_name")))
            final_gene_names = []
            for base, alt in zip(base_names, feature_names):
                alt = clean_obs_value(alt)
                final_gene_names.append(str(alt) if alt is not None else str(base))
            gene_names = np.asarray(final_gene_names, dtype=object)
        else:
            gene_names = np.asarray([str(x) for x in base_names], dtype=object)

        x_group = f["X"]
        if isinstance(x_group, h5py.Dataset):
            x_dense = np.asarray(x_group[...], dtype=np.float32)
            x_sparse = sp.csr_matrix(x_dense)
        else:
            shape = tuple(int(x) for x in x_group.attrs["shape"])
            x_sparse = sp.csr_matrix(
                (
                    np.asarray(x_group["data"][...]),
                    np.asarray(x_group["indices"][...], dtype=np.int32),
                    np.asarray(x_group["indptr"][...], dtype=np.int64),
                ),
                shape=shape,
            )

    return x_sparse, pd.DataFrame(obs_data), gene_names


def majority_vote(series: pd.Series) -> str:
    vc = series.value_counts(dropna=False)
    return str(vc.index[0])


def coerce_sparse_matrix(x: object) -> sp.csr_matrix:
    if sp.issparse(x):
        return x.tocsr(copy=False)
    if hasattr(x, "to_memory"):
        out = x.to_memory()
        if sp.issparse(out):
            return out.tocsr(copy=False)
        return sp.csr_matrix(np.asarray(out, dtype=np.float32))
    arr = np.asarray(x, dtype=np.float32)
    return sp.csr_matrix(arr)


def compute_instance_metadata(obs_df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    fold_nunique = obs_df.groupby("instance", observed=True)["fold"].nunique(dropna=False)
    unstable_instances = fold_nunique[fold_nunique > 1]
    if not unstable_instances.empty:
        preview = ", ".join(map(str, unstable_instances.index[:5].tolist()))
        raise ValueError(
            "Found instances with mixed fold_id across cells. "
            f"Examples: {preview}"
        )

    instance_label = obs_df.groupby("instance", observed=True)["label"].agg(majority_vote)
    instance_fold = obs_df.groupby("instance", observed=True)["fold"].agg(
        lambda x: int(pd.to_numeric(x, errors="coerce").mode().iloc[0])
    )
    return instance_label, instance_fold


def build_cell_level_data(
    adata: ad.AnnData,
    cfg: DatasetConfig,
    celltype_col: str | None = None,
) -> Tuple[sp.csr_matrix, pd.DataFrame, np.ndarray, pd.Series, pd.Series, np.ndarray]:
    obs = adata.obs
    resolved_celltype_col = str(celltype_col or cfg.celltype_col)
    df = pd.DataFrame(
        {
            "instance": obs[cfg.instance_col].map(clean_obs_value),
            "split_group": obs[cfg.split_group_col].map(clean_obs_value),
            "celltype": get_celltype_series(obs, resolved_celltype_col),
            "label": obs[cfg.label_col].map(clean_obs_value),
            "fold": pd.to_numeric(obs[cfg.fold_col], errors="coerce"),
        }
    )

    valid = (
        df["instance"].notna()
        & df["celltype"].notna()
        & df["label"].notna()
        & df["split_group"].notna()
        & df["fold"].notna()
    )
    valid_mask = valid.to_numpy()
    df = df.loc[valid].reset_index(drop=True)
    for col in ("instance", "split_group", "celltype", "label"):
        df[col] = df[col].astype(str)
    df["base_instance"] = df["instance"]
    valid_idx = np.flatnonzero(valid_mask)

    group_fold = df.groupby("split_group", observed=True)["fold"].nunique(dropna=False)
    unstable_groups = group_fold[group_fold > 1]
    if not unstable_groups.empty:
        preview = ", ".join(map(str, unstable_groups.index[:5].tolist()))
        raise ValueError(
            "Detected split_group with mixed fold_id. "
            f"Examples: {preview}"
        )

    instance_label, instance_fold = compute_instance_metadata(df)

    x_sparse = coerce_sparse_matrix(adata.X)
    x_sel = x_sparse if bool(valid_mask.all()) else x_sparse[valid_idx]

    base_genes = adata.var_names.to_series().astype(str)
    if "feature_name" in adata.var.columns:
        alt_genes = adata.var.get("feature_name").astype(str).map(clean_obs_value)
        use_alt = alt_genes.notna() & (alt_genes.astype(str) != "") & (alt_genes.astype(str).str.lower() != "nan")
        final_genes = base_genes.where(~use_alt, alt_genes.astype(str))
    else:
        final_genes = base_genes

    gene_names = np.asarray(final_genes.astype(str), dtype=object)
    return x_sel, df, gene_names, instance_label, instance_fold, valid_idx


def build_cell_level_data_from_parts(
    x_sparse: sp.csr_matrix,
    obs_df: pd.DataFrame,
    gene_names: np.ndarray,
    cfg: DatasetConfig,
    celltype_col: str | None = None,
) -> Tuple[sp.csr_matrix, pd.DataFrame, np.ndarray, pd.Series, pd.Series, np.ndarray]:
    resolved_celltype_col = str(celltype_col or cfg.celltype_col)
    df = pd.DataFrame(
        {
            "instance": obs_df[cfg.instance_col].map(clean_obs_value),
            "split_group": obs_df[cfg.split_group_col].map(clean_obs_value),
            "celltype": get_celltype_series(obs_df, resolved_celltype_col),
            "label": obs_df[cfg.label_col].map(clean_obs_value),
            "fold": pd.to_numeric(obs_df[cfg.fold_col], errors="coerce"),
        }
    )

    valid = (
        df["instance"].notna()
        & df["celltype"].notna()
        & df["label"].notna()
        & df["split_group"].notna()
        & df["fold"].notna()
    )
    valid_mask = valid.to_numpy()
    df = df.loc[valid].reset_index(drop=True)
    for col in ("instance", "split_group", "celltype", "label"):
        df[col] = df[col].astype(str)
    df["base_instance"] = df["instance"]
    valid_idx = np.flatnonzero(valid_mask)

    group_fold = df.groupby("split_group", observed=True)["fold"].nunique(dropna=False)
    unstable_groups = group_fold[group_fold > 1]
    if not unstable_groups.empty:
        preview = ", ".join(map(str, unstable_groups.index[:5].tolist()))
        raise ValueError(
            "Detected split_group with mixed fold_id. "
            f"Examples: {preview}"
        )

    instance_label, instance_fold = compute_instance_metadata(df)

    x_sel = x_sparse if bool(valid_mask.all()) else x_sparse[valid_idx]
    gene_names_arr = np.asarray(gene_names, dtype=object)
    if gene_names_arr.ndim != 1:
        gene_names_arr = gene_names_arr.reshape(-1)
    gene_names_arr = np.asarray([str(x) for x in gene_names_arr], dtype=object)
    return x_sel, df, gene_names_arr, instance_label, instance_fold, valid_idx


def load_scgpt_state_matrix(
    cfg: DatasetConfig,
    n_obs_expected: int,
    valid_idx: np.ndarray,
    ref_obs_names: Sequence[str] | None = None,
) -> np.ndarray:
    if not cfg.scgpt_path:
        raise ValueError(f"No scGPT embedding path configured for {cfg.name}")

    scgpt_adata = ad.read_h5ad(cfg.scgpt_path)
    if scgpt_adata.n_obs != int(n_obs_expected):
        raise ValueError(
            f"scGPT embedding cell count mismatch for {cfg.name}: "
            f"expected {n_obs_expected}, got {scgpt_adata.n_obs}"
        )

    if ref_obs_names is not None and len(ref_obs_names) == scgpt_adata.n_obs:
        ref_head = list(map(str, ref_obs_names[: min(100, len(ref_obs_names))]))
        emb_head = list(map(str, scgpt_adata.obs_names[: min(100, scgpt_adata.n_obs)]))
        ref_tail = list(map(str, ref_obs_names[-min(100, len(ref_obs_names)):]))
        emb_tail = list(map(str, scgpt_adata.obs_names[-min(100, scgpt_adata.n_obs):]))
        if not ((ref_head == emb_head) and (ref_tail == emb_tail)):
            import warnings

            warnings.warn(
                f"scGPT embedding obs_names do not exactly match the primary h5ad for {cfg.name}; assuming row order is aligned.",
                RuntimeWarning,
            )

    x = scgpt_adata.X
    if sp.issparse(x):
        x = x.toarray()
    x = np.asarray(x, dtype=np.float32)
    x = x[np.asarray(valid_idx, dtype=np.int64)]
    return x
