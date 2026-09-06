"""Shared expression-state tokenization for the gene-state branch."""

from __future__ import annotations

import argparse
from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def fit_shared_prototype_model(
    x_cells: sp.csr_matrix | np.ndarray,
    top_features: int,
    max_fit_cells: int,
    n_prototypes: int,
    pca_dim: int,
    seed: int,
    select_top_variable_genes_fn,
) -> Dict[str, np.ndarray | float]:
    if int(n_prototypes) < 2:
        return {}

    n_cells = int(x_cells.shape[0])
    min_required = max(int(n_prototypes) * 32, 256)
    if n_cells < min_required:
        return {}

    rng = np.random.default_rng(seed)
    if int(max_fit_cells) > 0 and n_cells > int(max_fit_cells):
        fit_rows = np.sort(rng.choice(n_cells, size=int(max_fit_cells), replace=False)).astype(np.int64, copy=False)
    else:
        fit_rows = np.arange(n_cells, dtype=np.int64)

    top_idx = select_top_variable_genes_fn(x_cells[fit_rows], top_features)
    if top_idx.shape[0] < 2:
        return {}

    x_block = x_cells[fit_rows][:, top_idx]
    x_dense = x_block.toarray().astype(np.float32, copy=False) if sp.issparse(x_block) else np.asarray(x_block, dtype=np.float32)
    mu = x_dense.mean(axis=0).astype(np.float32, copy=False)
    sigma = x_dense.std(axis=0).astype(np.float32, copy=False)
    keep = sigma >= 1e-6
    if int(np.sum(keep)) < 2:
        return {}

    mu = mu[keep]
    sigma = sigma[keep]
    sigma[sigma < 1e-6] = 1.0
    feature_idx = top_idx[keep]
    x_std = (x_dense[:, keep] - mu[None, :]) / sigma[None, :]

    n_comp = min(int(max(2, pca_dim)), int(x_std.shape[0] - 1), int(x_std.shape[1]))
    if n_comp < 2:
        return {}

    try:
        pca = PCA(n_components=n_comp, random_state=seed)
        z = pca.fit_transform(x_std).astype(np.float32, copy=False)
    except (ValueError, np.linalg.LinAlgError):
        return {}

    if z.shape[0] < int(n_prototypes):
        return {}

    try:
        kmeans = KMeans(n_clusters=int(n_prototypes), n_init=20, random_state=seed)
        labels = kmeans.fit_predict(z).astype(np.int64, copy=False)
    except ValueError:
        return {}

    centers = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    d2 = np.sum((z[:, None, :] - centers[None, :, :]) ** 2, axis=2, dtype=np.float32)
    own_d2 = d2[np.arange(d2.shape[0]), labels]
    positive = own_d2[own_d2 > 1e-6]
    if positive.size > 0:
        distance_scale = float(np.median(positive))
    else:
        distance_scale = float(np.mean(own_d2)) if own_d2.size > 0 else 1.0
    distance_scale = max(distance_scale, 1e-3)

    return {
        "feature_idx": feature_idx.astype(np.int64, copy=False),
        "mu": mu.astype(np.float32, copy=False),
        "sigma": sigma.astype(np.float32, copy=False),
        "pca_components": np.asarray(pca.components_, dtype=np.float32),
        "pca_mean": np.asarray(pca.mean_, dtype=np.float32),
        "centers": centers,
        "distance_scale": np.float32(distance_scale),
        "n_fit_cells": np.int64(fit_rows.shape[0]),
    }


def compute_shared_prototype_cell_features(
    x_cells: sp.csr_matrix | np.ndarray,
    prototype_model: Dict[str, np.ndarray | float],
) -> Dict[str, np.ndarray]:
    n_cells = int(x_cells.shape[0])
    prototype_bin = np.full(n_cells, -1, dtype=np.int64)
    prototype_margin = np.zeros(n_cells, dtype=np.float32)
    prototype_modeled = np.zeros(n_cells, dtype=np.float32)

    if not prototype_model:
        return {
            "prototype_bin": prototype_bin,
            "prototype_margin": prototype_margin,
            "prototype_modeled": prototype_modeled,
        }

    feature_idx = np.asarray(prototype_model["feature_idx"], dtype=np.int64)
    mu = np.asarray(prototype_model["mu"], dtype=np.float32)
    sigma = np.asarray(prototype_model["sigma"], dtype=np.float32)
    pca_components = np.asarray(prototype_model["pca_components"], dtype=np.float32)
    pca_mean = np.asarray(prototype_model["pca_mean"], dtype=np.float32)
    centers = np.asarray(prototype_model["centers"], dtype=np.float32)
    distance_scale = max(float(prototype_model.get("distance_scale", 1.0)), 1e-3)

    x_block = x_cells[:, feature_idx]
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

    prototype_bin[:] = best
    prototype_margin[:] = margin.astype(np.float32, copy=False)
    prototype_modeled[:] = 1.0
    return {
        "prototype_bin": prototype_bin,
        "prototype_margin": prototype_margin,
        "prototype_modeled": prototype_modeled,
    }


def apply_shared_prototype_labels(
    cell_df: pd.DataFrame,
    prototype_features: Dict[str, np.ndarray],
    token_prefix: str,
    token_mode: str = "prototype_only",
) -> pd.DataFrame:
    work_df = cell_df.copy()
    modeled = np.asarray(
        prototype_features.get("prototype_modeled", np.zeros(work_df.shape[0], dtype=np.float32))
    ) > 0.5
    prototype_bin = np.asarray(
        prototype_features.get("prototype_bin", np.full(work_df.shape[0], -1, dtype=np.int64)),
        dtype=np.int64,
    )
    idx = np.where(modeled & (prototype_bin >= 0))[0]
    if idx.size == 0:
        return work_df

    token_mode = str(token_mode)
    base_labels = work_df["celltype"].astype(str).to_numpy(dtype=object, copy=True)
    labels = base_labels.copy()
    if token_mode == "prototype_only":
        repl = [f"{str(token_prefix)}_{int(prototype_bin[i])}" for i in idx]
    elif token_mode == "celltype_intersection":
        repl = [f"{str(base_labels[i])}__{str(token_prefix)}_{int(prototype_bin[i])}" for i in idx]
    else:
        raise ValueError(f"Unsupported shared prototype token_mode: {token_mode}")
    labels[idx] = np.asarray(repl, dtype=object)
    work_df["celltype"] = labels
    return work_df


def apply_shared_state_tokenization(
    train_state_input: sp.csr_matrix | np.ndarray,
    test_state_input: sp.csr_matrix | np.ndarray,
    train_cell_meta: pd.DataFrame,
    test_cell_meta: pd.DataFrame,
    args: argparse.Namespace,
    seed: int,
    select_top_variable_genes_fn,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    mode = str(getattr(args, "gene_state_mode", "none"))
    if mode == "none":
        return train_cell_meta, test_cell_meta, {}, {}
    if mode != "shared_prototype":
        raise ValueError(f"Unsupported gene_state_mode: {mode}")

    shared_proto_model = fit_shared_prototype_model(
        x_cells=train_state_input,
        top_features=args.shared_prototype_top_features,
        max_fit_cells=args.shared_prototype_fit_max_cells,
        n_prototypes=args.shared_prototype_k,
        pca_dim=args.shared_prototype_pca_dim,
        seed=seed,
        select_top_variable_genes_fn=select_top_variable_genes_fn,
    )
    if not shared_proto_model:
        raise RuntimeError(
            "Failed to fit the gene-state shared prototype model. "
            "Try reducing --shared-prototype-k or increasing the available training cells."
        )

    train_proto_features = compute_shared_prototype_cell_features(
        train_state_input,
        shared_proto_model,
    )
    test_proto_features = compute_shared_prototype_cell_features(
        test_state_input,
        shared_proto_model,
    )
    train_meta = apply_shared_prototype_labels(
        train_cell_meta,
        train_proto_features,
        token_prefix=args.shared_prototype_token_prefix,
        token_mode=args.shared_prototype_token_mode,
    )
    test_meta = apply_shared_prototype_labels(
        test_cell_meta,
        test_proto_features,
        token_prefix=args.shared_prototype_token_prefix,
        token_mode=args.shared_prototype_token_mode,
    )
    return train_meta, test_meta, train_proto_features, test_proto_features
