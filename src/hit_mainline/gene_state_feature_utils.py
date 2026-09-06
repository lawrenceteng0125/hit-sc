"""Gene-state feature construction and state-informed celltype partitioning."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score


def compute_state_signal_celltype_stats(
    cell_df: pd.DataFrame,
    state_models: Dict[str, Dict[str, np.ndarray | float]],
    state_features: Dict[str, np.ndarray] | None,
    patient_label: pd.Series | None,
    min_patients: int,
) -> list[tuple[str, float, int, int]]:
    if state_features is None or patient_label is None:
        return []

    label_map = patient_label.astype(str).to_dict()
    modeled = set(map(str, state_models.keys()))
    stats: list[tuple[str, float, int, int]] = []
    grouped = cell_df.groupby("celltype", observed=True)
    high_frac = np.asarray(state_features.get("state_high", np.zeros(cell_df.shape[0], dtype=np.float32)), dtype=np.float32)
    raw_score = np.asarray(state_features.get("state_high_raw_score", np.zeros(cell_df.shape[0], dtype=np.float32)), dtype=np.float32)

    for celltype, group in grouped:
        ct = str(celltype)
        if ct not in modeled:
            continue
        patient_ids = group["instance"].astype(str).to_numpy(copy=False)
        labels = np.asarray([label_map.get(pid) for pid in patient_ids], dtype=object)
        valid = labels != None
        if not bool(np.any(valid)):
            continue
        label_values = labels[valid]
        n_patients = int(pd.Series(patient_ids[valid]).nunique())
        n_cells = int(np.sum(valid))
        if n_patients < int(min_patients):
            continue

        row_idx = group.index.to_numpy(dtype=np.int64, copy=False)[valid]
        feature_scores = []
        for values in (raw_score[row_idx], high_frac[row_idx]):
            per_class_scores = []
            for lab in np.unique(label_values):
                y_bin = (label_values == lab).astype(np.int32, copy=False)
                if y_bin.min() == y_bin.max():
                    continue
                try:
                    auc = float(roc_auc_score(y_bin, values))
                except ValueError:
                    continue
                per_class_scores.append(max(auc, 1.0 - auc))
            if per_class_scores:
                feature_scores.append(float(np.mean(per_class_scores)))
        if not feature_scores:
            continue
        stats.append((ct, max(feature_scores), n_patients, n_cells))

    stats.sort(key=lambda x: (-x[1], -x[2], -x[3], x[0]))
    return stats


def fit_celltype_prototype_models(
    x_cells: sp.csr_matrix | np.ndarray,
    cell_df: pd.DataFrame,
    selected_celltypes: set[str] | None,
    top_genes: int,
    min_cells: int,
    n_prototypes: int,
    pca_dim: int,
    seed: int,
    select_top_variable_genes_fn,
) -> Dict[str, Dict[str, np.ndarray | float]]:
    models: Dict[str, Dict[str, np.ndarray | float]] = {}
    if int(n_prototypes) < 2:
        return models

    allowed = None if selected_celltypes is None else set(map(str, selected_celltypes))
    grouped = cell_df.groupby("celltype", observed=True).indices
    min_required = max(int(min_cells), int(n_prototypes) * 8, 8)

    for celltype, rows_idx in grouped.items():
        ct = str(celltype)
        if allowed is not None and ct not in allowed:
            continue

        rows = np.asarray(rows_idx, dtype=np.int64)
        if rows.shape[0] < min_required:
            continue

        top_idx = select_top_variable_genes_fn(x_cells[rows], top_genes)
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

        n_comp = min(int(max(2, pca_dim)), int(x_std.shape[0] - 1), int(x_std.shape[1]))
        if n_comp < 2:
            continue

        try:
            pca = PCA(n_components=n_comp, random_state=seed)
            z = pca.fit_transform(x_std).astype(np.float32, copy=False)
        except (ValueError, np.linalg.LinAlgError):
            continue

        if z.shape[1] < 2 or z.shape[0] < int(n_prototypes):
            continue

        try:
            kmeans = KMeans(n_clusters=int(n_prototypes), n_init=20, random_state=seed)
            labels = kmeans.fit_predict(z).astype(np.int64, copy=False)
        except ValueError:
            continue

        centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
        d2 = np.sum((z[:, None, :] - centers[None, :, :]) ** 2, axis=2, dtype=np.float32)
        own_d2 = d2[np.arange(d2.shape[0]), labels]
        positive = own_d2[own_d2 > 1e-6]
        if positive.size > 0:
            distance_scale = float(np.median(positive))
        else:
            distance_scale = float(np.mean(own_d2)) if own_d2.size > 0 else 1.0
        distance_scale = max(distance_scale, 1e-3)

        models[ct] = {
            "gene_idx": gene_idx.astype(np.int64, copy=False),
            "mu": mu.astype(np.float32, copy=False),
            "sigma": sigma.astype(np.float32, copy=False),
            "pca_components": np.asarray(pca.components_, dtype=np.float32),
            "pca_mean": np.asarray(pca.mean_, dtype=np.float32),
            "centers": centers,
            "distance_scale": np.float32(distance_scale),
        }

    return models


def compute_celltype_prototype_cell_features(
    x_cells: sp.csr_matrix | np.ndarray,
    cell_df: pd.DataFrame,
    prototype_models: Dict[str, Dict[str, np.ndarray | float]],
) -> Dict[str, np.ndarray]:
    n_cells = x_cells.shape[0]
    prototype_bin = np.full(n_cells, -1, dtype=np.int64)
    prototype_margin = np.zeros(n_cells, dtype=np.float32)
    prototype_modeled = np.zeros(n_cells, dtype=np.float32)

    if not prototype_models:
        return {
            "prototype_bin": prototype_bin,
            "prototype_margin": prototype_margin,
            "prototype_modeled": prototype_modeled,
        }

    grouped = cell_df.groupby("celltype", observed=True).indices
    for celltype, rows_idx in grouped.items():
        model = prototype_models.get(str(celltype))
        if model is None:
            continue

        rows = np.asarray(rows_idx, dtype=np.int64)
        gene_idx = np.asarray(model["gene_idx"], dtype=np.int64)
        mu = np.asarray(model["mu"], dtype=np.float32)
        sigma = np.asarray(model["sigma"], dtype=np.float32)
        pca_components = np.asarray(model["pca_components"], dtype=np.float32)
        pca_mean = np.asarray(model["pca_mean"], dtype=np.float32)
        centers = np.asarray(model["centers"], dtype=np.float32)
        distance_scale = max(float(model.get("distance_scale", 1.0)), 1e-3)

        x_block = x_cells[rows][:, gene_idx]
        x_dense = x_block.toarray().astype(np.float32, copy=False) if sp.issparse(x_block) else np.asarray(x_block, dtype=np.float32)
        x_std = (x_dense - mu[None, :]) / sigma[None, :]
        z = (x_std - pca_mean[None, :]) @ pca_components.T
        d2 = np.sum((z[:, None, :] - centers[None, :, :]) ** 2, axis=2, dtype=np.float32)
        best = np.argmin(d2, axis=1).astype(np.int64, copy=False)
        best_d2 = d2[np.arange(d2.shape[0]), best]
        if d2.shape[1] > 1:
            second_d2 = np.partition(d2, kth=1, axis=1)[:, 1]
            margin = (second_d2 - best_d2) / distance_scale
        else:
            margin = np.zeros(d2.shape[0], dtype=np.float32)

        prototype_bin[rows] = best
        prototype_margin[rows] = margin.astype(np.float32, copy=False)
        prototype_modeled[rows] = 1.0

    return {
        "prototype_bin": prototype_bin,
        "prototype_margin": prototype_margin,
        "prototype_modeled": prototype_modeled,
    }


def apply_prototype_split_celltypes(
    cell_df: pd.DataFrame,
    prototype_features: Dict[str, np.ndarray],
    split_celltypes: set[str] | None = None,
) -> pd.DataFrame:
    work_df = cell_df.copy()
    modeled = np.asarray(
        prototype_features.get("prototype_modeled", np.zeros(work_df.shape[0], dtype=np.float32))
    ) > 0.5
    prototype_bin = np.asarray(
        prototype_features.get("prototype_bin", np.full(work_df.shape[0], -1, dtype=np.int64)),
        dtype=np.int64,
    )
    if not bool(np.any(modeled)):
        return work_df

    celltypes = work_df["celltype"].astype(str).to_numpy(dtype=object, copy=True)
    if split_celltypes is not None:
        allow = np.asarray([ct in split_celltypes for ct in celltypes], dtype=bool)
        modeled = modeled & allow

    idx = np.where(modeled & (prototype_bin >= 0))[0]
    if idx.size == 0:
        return work_df

    repl = [f"{celltypes[i]}__proto_{int(prototype_bin[i])}" for i in idx]
    celltypes[idx] = np.asarray(repl, dtype=object)
    work_df["celltype"] = celltypes
    return work_df


def select_state_split_celltypes(
    cell_df: pd.DataFrame,
    state_models: Dict[str, Dict[str, np.ndarray | float]],
    top_k: int,
    min_patients: int,
    selection_mode: str = "coverage",
    state_features: Dict[str, np.ndarray] | None = None,
    patient_label: pd.Series | None = None,
) -> set[str]:
    modeled = set(map(str, state_models.keys()))
    if not modeled:
        return set()

    selection_mode = str(selection_mode)

    if selection_mode == "signal" and state_features is not None and patient_label is not None:
        stats = compute_state_signal_celltype_stats(
            cell_df=cell_df,
            state_models=state_models,
            state_features=state_features,
            patient_label=patient_label,
            min_patients=min_patients,
        )
        if stats:
            if top_k > 0:
                stats = stats[: int(top_k)]
            return {ct for ct, _, _, _ in stats}

    stats = []
    grouped = cell_df.groupby("celltype", observed=True)
    for celltype, group in grouped:
        ct = str(celltype)
        if ct not in modeled:
            continue
        n_patients = int(group["instance"].nunique())
        n_cells = int(group.shape[0])
        if n_patients < int(min_patients):
            continue
        stats.append((ct, n_patients, n_cells))

    stats.sort(key=lambda x: (-x[1], -x[2], x[0]))
    if top_k > 0:
        stats = stats[: int(top_k)]
    return {ct for ct, _, _ in stats}


def build_state_signal_celltype_weights(
    cell_df: pd.DataFrame,
    state_models: Dict[str, Dict[str, np.ndarray | float]],
    state_features: Dict[str, np.ndarray] | None,
    patient_label: pd.Series | None,
    top_k: int,
    min_patients: int,
    weighting: str,
) -> Dict[str, float]:
    stats = compute_state_signal_celltype_stats(
        cell_df=cell_df,
        state_models=state_models,
        state_features=state_features,
        patient_label=patient_label,
        min_patients=min_patients,
    )
    if not stats:
        return {}

    selected = stats if int(top_k) <= 0 else stats[: int(top_k)]
    if not selected:
        return {}

    weighting = str(weighting)
    if weighting == "binary":
        return {ct: 1.0 for ct, _, _, _ in selected}

    if weighting != "soft":
        raise ValueError(f"Unsupported state signal weighting: {weighting}")

    strengths = np.asarray([max(float(score) - 0.5, 0.0) for _, score, _, _ in selected], dtype=np.float32)
    max_strength = float(np.max(strengths)) if strengths.size > 0 else 0.0
    if max_strength <= 1e-8:
        return {ct: 1.0 for ct, _, _, _ in selected}
    return {
        ct: float(max(float(score) - 0.5, 0.0) / max_strength)
        for ct, score, _, _ in selected
    }


def apply_state_signal_weights(
    cell_df: pd.DataFrame,
    state_features: Dict[str, np.ndarray],
    celltype_weights: Dict[str, float] | None,
) -> Dict[str, np.ndarray]:
    if not celltype_weights:
        return {key: np.asarray(value).copy() for key, value in state_features.items()}

    weights = np.asarray(
        [float(celltype_weights.get(str(ct), 0.0)) for ct in cell_df["celltype"].astype(str).to_numpy(copy=False)],
        dtype=np.float32,
    )
    out = {key: np.asarray(value).copy() for key, value in state_features.items()}
    for key in ("state_high", "state_high_score", "state_high_raw_score"):
        if key in out:
            out[key] = np.asarray(out[key], dtype=np.float32) * weights
    out["state_signal_weight"] = weights
    return out


def apply_state_split_celltypes(
    cell_df: pd.DataFrame,
    state_features: Dict[str, np.ndarray],
    split_celltypes: set[str] | None = None,
    split_bins: int = 2,
) -> pd.DataFrame:
    work_df = cell_df.copy()
    modeled = np.asarray(state_features.get("state_modeled", np.zeros(work_df.shape[0], dtype=np.float32))) > 0.5
    high = np.asarray(state_features.get("state_high", np.zeros(work_df.shape[0], dtype=np.float32))) > 0.5
    state_bin = np.asarray(state_features.get("state_bin", np.zeros(work_df.shape[0], dtype=np.int64)), dtype=np.int64)
    split_bins = int(max(2, split_bins))
    if not bool(np.any(modeled)):
        return work_df

    celltypes = work_df["celltype"].astype(str).to_numpy(dtype=object, copy=True)
    if split_celltypes is not None:
        allow = np.asarray([ct in split_celltypes for ct in celltypes], dtype=bool)
        modeled = modeled & allow
    idx = np.where(modeled)[0]
    if idx.size == 0:
        return work_df
    if split_bins <= 2:
        repl = [f"{celltypes[i]}__state_{'high' if high[i] else 'low'}" for i in idx]
    else:
        repl = [f"{celltypes[i]}__state_bin_{int(state_bin[i])}" for i in idx]
    celltypes[idx] = np.asarray(repl, dtype=object)
    work_df["celltype"] = celltypes
    return work_df
