from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import decoupler as dc
import numpy as np
import pandas as pd
import scipy.sparse as sp

from hit_mainline.patient_celltype_aggregation_utils import transform_variance_expr


DOROTHEA_CACHE_DIR = Path(os.environ.get("HIT_CACHE_DIR", ".cache/hit"))
_DOROTHEA_NET_CACHE: Dict[str, pd.DataFrame] = {}


def load_dorothea_network_cached(
    dorothea_levels: str,
    max_retries: int = 5,
    retry_sleep_sec: float = 3.0,
) -> pd.DataFrame:
    levels_key = "".join(sorted(set(str(dorothea_levels))))
    if levels_key in _DOROTHEA_NET_CACHE:
        return _DOROTHEA_NET_CACHE[levels_key].copy()

    DOROTHEA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DOROTHEA_CACHE_DIR / f"dorothea_human_levels_{levels_key}.csv.gz"

    if cache_path.exists():
        net = pd.read_csv(cache_path)
        _DOROTHEA_NET_CACHE[levels_key] = net
        return net.copy()

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            net = dc.op.dorothea(organism="human", levels=list(levels_key), verbose=False)
            net.to_csv(cache_path, index=False, compression="gzip")
            _DOROTHEA_NET_CACHE[levels_key] = net
            return net.copy()
        except Exception as exc:
            last_err = exc
            if cache_path.exists():
                net = pd.read_csv(cache_path)
                _DOROTHEA_NET_CACHE[levels_key] = net
                return net.copy()
            if attempt < max_retries:
                time.sleep(retry_sleep_sec * attempt)

    raise RuntimeError(
        f"Failed to load DoRothEA network for levels={levels_key} after {max_retries} attempts. "
        f"Last error: {last_err}"
    ) from last_err


def score_regulons_ulm(
    train_expr: sp.csr_matrix,
    test_expr: sp.csr_matrix,
    genes: Sequence[str],
    dorothea_levels: str,
    tmin: int,
    top_regulons: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_dense = train_expr.toarray().astype(np.float32)
    test_dense = test_expr.toarray().astype(np.float32)

    mu = train_dense.mean(axis=0, keepdims=True)
    sigma = train_dense.std(axis=0, keepdims=True)
    sigma[sigma < 1e-6] = 1.0

    train_norm = (train_dense - mu) / sigma
    test_norm = (test_dense - mu) / sigma

    train_df = pd.DataFrame(train_norm, columns=np.asarray(genes, dtype=str))
    test_df = pd.DataFrame(test_norm, columns=np.asarray(genes, dtype=str))

    if train_df.columns.duplicated().any() or test_df.columns.duplicated().any():
        train_df = train_df.T.groupby(level=0).mean().T
        test_df = test_df.T.groupby(level=0).mean().T

    shared_genes = train_df.columns.intersection(test_df.columns)
    train_df = train_df.loc[:, shared_genes]
    test_df = test_df.loc[:, shared_genes]

    net = load_dorothea_network_cached(dorothea_levels=dorothea_levels)
    net = net.loc[net["target"].isin(set(shared_genes))].copy()

    if net.empty:
        raise RuntimeError("DoRothEA network is empty after gene intersection.")

    try:
        train_scores, _ = dc.mt.ulm(data=train_df, net=net, tmin=tmin, verbose=False)
        test_scores, _ = dc.mt.ulm(data=test_df, net=net, tmin=tmin, verbose=False)
    except AssertionError:
        reduced_tmin = max(1, tmin // 2)
        train_scores, _ = dc.mt.ulm(data=train_df, net=net, tmin=reduced_tmin, verbose=False)
        test_scores, _ = dc.mt.ulm(data=test_df, net=net, tmin=reduced_tmin, verbose=False)

    common = train_scores.columns.intersection(test_scores.columns)
    train_scores = train_scores.loc[:, common]
    test_scores = test_scores.loc[:, common]

    if top_regulons > 0 and train_scores.shape[1] > top_regulons:
        vars_ = train_scores.var(axis=0).sort_values(ascending=False)
        keep = vars_.head(top_regulons).index
        train_scores = train_scores.loc[:, keep]
        test_scores = test_scores.loc[:, keep]

    return train_scores.astype(np.float32), test_scores.astype(np.float32)


def build_stat_enhanced_regulon_features(
    train_mean_expr: sp.csr_matrix,
    test_mean_expr: sp.csr_matrix,
    train_var_expr: sp.csr_matrix | None,
    test_var_expr: sp.csr_matrix | None,
    genes: Sequence[str],
    dorothea_levels: str,
    tmin: int,
    top_regulons: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tr_mean_scores, te_mean_scores = score_regulons_ulm(
        train_expr=train_mean_expr,
        test_expr=test_mean_expr,
        genes=genes,
        dorothea_levels=dorothea_levels,
        tmin=tmin,
        top_regulons=top_regulons,
    )
    tr_blocks = [tr_mean_scores.reset_index(drop=True)]
    te_blocks = [te_mean_scores.reset_index(drop=True)]

    if train_var_expr is not None and test_var_expr is not None:
        tr_var_scores, te_var_scores = score_regulons_ulm(
            train_expr=transform_variance_expr(train_var_expr),
            test_expr=transform_variance_expr(test_var_expr),
            genes=genes,
            dorothea_levels=dorothea_levels,
            tmin=tmin,
            top_regulons=top_regulons,
        )
        tr_blocks.append(tr_var_scores.add_prefix("var_").reset_index(drop=True))
        te_blocks.append(te_var_scores.add_prefix("var_").reset_index(drop=True))

    return pd.concat(tr_blocks, axis=1).astype(np.float32), pd.concat(te_blocks, axis=1).astype(np.float32)


def build_stat_enhanced_raw_hvg_features(
    train_mean_expr: sp.csr_matrix,
    test_mean_expr: sp.csr_matrix,
    train_var_expr: sp.csr_matrix | None,
    test_var_expr: sp.csr_matrix | None,
    genes: Sequence[str],
    top_genes: int,
    normalization: str = "source_zscore",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build a train-fold-selected raw HVG feature backbone for ablation.

    ``row_zscore`` is a cross-cohort robustness option: after source-fold
    feature standardization, normalize each pseudo-bulk profile across its
    selected HVGs.  This removes sample-wide expression scale/offset shifts
    while retaining relative gene-program structure.
    """
    if normalization not in {"source_zscore", "row_zscore"}:
        raise ValueError(f"Unsupported raw-HVG normalization: {normalization!r}")
    collapse, gene_names = build_gene_collapse_matrix(genes)
    train_mean = apply_gene_collapse_matrix(train_mean_expr, collapse)
    test_mean = apply_gene_collapse_matrix(test_mean_expr, collapse)
    _, sigma = compute_sparse_feature_mean_std(train_mean)
    top_k = int(top_genes)
    if top_k > 0 and top_k < train_mean.shape[1]:
        keep_idx = np.argpartition(sigma, -top_k)[-top_k:]
        keep_idx = keep_idx[np.argsort(gene_names[keep_idx].astype(str))]
    else:
        keep_idx = np.arange(train_mean.shape[1])

    def dense_norm_frames(
        train_expr: sp.csr_matrix,
        test_expr: sp.csr_matrix,
        prefix: str,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train_dense = train_expr[:, keep_idx].toarray().astype(np.float32, copy=False)
        test_dense = test_expr[:, keep_idx].toarray().astype(np.float32, copy=False)
        mu = train_dense.mean(axis=0, keepdims=True)
        sd = train_dense.std(axis=0, keepdims=True)
        sd[sd < 1e-6] = 1.0
        train_dense = (train_dense - mu) / sd
        test_dense = (test_dense - mu) / sd
        if normalization == "row_zscore":
            for dense in (train_dense, test_dense):
                row_mu = dense.mean(axis=1, keepdims=True)
                row_sd = dense.std(axis=1, keepdims=True)
                row_sd[row_sd < 1e-6] = 1.0
                dense -= row_mu
                dense /= row_sd
        cols = [f"{prefix}{gene_names[i]}" for i in keep_idx]
        return pd.DataFrame(train_dense, columns=cols), pd.DataFrame(test_dense, columns=cols)

    tr_mean_frame, te_mean_frame = dense_norm_frames(train_mean, test_mean, "hvg_")
    tr_blocks = [tr_mean_frame.reset_index(drop=True)]
    te_blocks = [te_mean_frame.reset_index(drop=True)]

    if train_var_expr is not None and test_var_expr is not None:
        train_var = apply_gene_collapse_matrix(transform_variance_expr(train_var_expr), collapse)
        test_var = apply_gene_collapse_matrix(transform_variance_expr(test_var_expr), collapse)
        tr_var_frame, te_var_frame = dense_norm_frames(train_var, test_var, "var_hvg_")
        tr_blocks.append(tr_var_frame.reset_index(drop=True))
        te_blocks.append(te_var_frame.reset_index(drop=True))

    return pd.concat(tr_blocks, axis=1).astype(np.float32), pd.concat(te_blocks, axis=1).astype(np.float32)


def build_cell_level_raw_hvg_features(
    train_cells_expr: sp.csr_matrix,
    test_cells_expr: sp.csr_matrix,
    genes: Sequence[str],
    top_genes: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build train-fold-selected, globally standardized raw-HVG cell features.

    This is intentionally separate from ``build_stat_enhanced_raw_hvg_features``:
    the latter operates on patient pseudo-bulk summaries, whereas this function
    retains one feature vector per cell for the cell-crop branch.  Gene ranking
    and normalization use training cells only, so outer-fold test cells never
    influence the raw-gene representation.
    """
    collapse, gene_names = build_gene_collapse_matrix(genes)
    train_expr = apply_gene_collapse_matrix(train_cells_expr, collapse)
    test_expr = apply_gene_collapse_matrix(test_cells_expr, collapse)
    gene_names = np.asarray(gene_names, dtype=object)

    gene_mu, gene_sigma = compute_sparse_feature_mean_std(train_expr)
    # ``compute_sparse_feature_mean_std`` floors near-zero standard deviations
    # for safe normalization.  Rank on the unfloored variance instead, so an
    # all-zero gene cannot be promoted above genuinely variable low-count genes.
    squared = train_expr.copy().tocsr().astype(np.float32)
    if squared.nnz:
        squared.data **= 2
    gene_var = np.maximum(
        np.asarray(squared.mean(axis=0)).ravel().astype(np.float32) - gene_mu**2,
        0.0,
    )
    top_k = int(top_genes)
    if top_k > 0 and top_k < train_expr.shape[1]:
        keep_idx = np.argpartition(gene_var, -top_k)[-top_k:]
        # A deterministic gene-name order avoids arbitrary feature column
        # permutations when variance values tie across platforms.
        keep_idx = keep_idx[np.argsort(gene_names[keep_idx].astype(str))]
    else:
        keep_idx = np.arange(train_expr.shape[1], dtype=np.int64)

    train_dense = train_expr[:, keep_idx].toarray().astype(np.float32, copy=False)
    test_dense = test_expr[:, keep_idx].toarray().astype(np.float32, copy=False)
    mu = gene_mu[keep_idx][None, :]
    sigma = gene_sigma[keep_idx][None, :]
    train_dense = ((train_dense - mu) / sigma).astype(np.float32, copy=False)
    test_dense = ((test_dense - mu) / sigma).astype(np.float32, copy=False)
    feature_names = [f"hvg_{gene_names[idx]}" for idx in keep_idx.tolist()]
    return train_dense, test_dense, feature_names


def build_gene_collapse_matrix(genes: Sequence[str]) -> Tuple[sp.csr_matrix | None, np.ndarray]:
    gene_names = np.asarray([str(x) for x in genes], dtype=object)
    if pd.Index(gene_names).is_unique:
        return None, gene_names

    codes, uniques = pd.factorize(gene_names, sort=False)
    rows = np.arange(gene_names.shape[0], dtype=np.int64)
    cols = codes.astype(np.int64, copy=False)
    vals = np.ones(gene_names.shape[0], dtype=np.float32)
    collapse = sp.csr_matrix(
        (vals, (rows, cols)),
        shape=(gene_names.shape[0], len(uniques)),
        dtype=np.float32,
    )
    return collapse, np.asarray(uniques, dtype=object)


def apply_gene_collapse_matrix(
    x_cells: sp.csr_matrix,
    collapse: sp.csr_matrix | None,
) -> sp.csr_matrix:
    if collapse is None:
        return x_cells.tocsr().astype(np.float32, copy=False)
    return (x_cells @ collapse).tocsr().astype(np.float32, copy=False)


def compute_sparse_feature_mean_std(x_cells: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(x_cells.mean(axis=0)).ravel().astype(np.float32)
    sq = x_cells.copy().tocsr().astype(np.float32)
    if sq.nnz:
        sq.data **= 2
    mean_sq = np.asarray(sq.mean(axis=0)).ravel().astype(np.float32)
    var = np.maximum(mean_sq - mean**2, 0.0)
    sigma = np.sqrt(var, dtype=np.float32)
    sigma[sigma < 1e-6] = 1.0
    return mean, sigma


def resolve_regulon_weight_column(net: pd.DataFrame) -> str | None:
    for col in ("weight", "mor"):
        if col in net.columns:
            return col
    return None


def compute_linear_regulon_scores_chunked(
    x_cells: sp.csr_matrix,
    weight_mat: sp.csc_matrix,
    bias: np.ndarray,
    scale: np.ndarray,
    chunk_size: int,
    collect_matrix: bool,
) -> Tuple[np.ndarray | None, np.ndarray]:
    n_cells = int(x_cells.shape[0])
    n_regulons = int(weight_mat.shape[1])
    chunk_size = max(128, int(chunk_size))

    sums = np.zeros(n_regulons, dtype=np.float64)
    sumsq = np.zeros(n_regulons, dtype=np.float64)
    out = np.zeros((n_cells, n_regulons), dtype=np.float32) if collect_matrix else None

    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        block = x_cells[start:end] @ weight_mat
        if sp.issparse(block):
            block_scores = block.toarray().astype(np.float32, copy=False)
        else:
            block_scores = np.asarray(block, dtype=np.float32)
        block_scores -= bias[None, :]
        block_scores /= scale[None, :]
        sums += block_scores.sum(axis=0, dtype=np.float64)
        sumsq += np.square(block_scores, dtype=np.float32).sum(axis=0, dtype=np.float64)
        if out is not None:
            out[start:end, :] = block_scores

    denom = max(1, n_cells)
    means = sums / float(denom)
    variances = np.maximum((sumsq / float(denom)) - np.square(means), 0.0).astype(np.float32)
    return out, variances


def build_cell_level_regulon_features(
    train_cells_expr: sp.csr_matrix,
    test_cells_expr: sp.csr_matrix,
    genes: Sequence[str],
    train_celltypes: Sequence[str] | np.ndarray,
    test_celltypes: Sequence[str] | np.ndarray,
    dorothea_levels: str,
    tmin: int,
    top_regulons: int,
    chunk_size: int,
    regulon_normalization: str,
    celltype_norm_min_cells: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    collapse, gene_names = build_gene_collapse_matrix(genes)
    train_expr = apply_gene_collapse_matrix(train_cells_expr, collapse)
    test_expr = apply_gene_collapse_matrix(test_cells_expr, collapse)
    gene_names = np.asarray(gene_names, dtype=object)

    net = load_dorothea_network_cached(dorothea_levels=dorothea_levels)
    net = net.copy()
    net["source"] = net["source"].astype(str)
    net["target"] = net["target"].astype(str)
    net = net.loc[net["target"].isin(set(gene_names.astype(str)))].copy()
    if net.empty:
        raise RuntimeError("Cell branch regulon network is empty after gene intersection.")

    target_counts = net.groupby("source", observed=True)["target"].nunique()
    keep_sources = target_counts[target_counts >= max(1, int(tmin))].index.astype(str)
    net = net.loc[net["source"].isin(set(keep_sources))].copy()
    if net.empty:
        raise RuntimeError("Cell branch regulon network is empty after minimum target filtering.")

    weight_col = resolve_regulon_weight_column(net)
    gene_to_idx = {gene: idx for idx, gene in enumerate(gene_names.astype(str).tolist())}
    sources = sorted(net["source"].astype(str).unique().tolist())
    source_to_idx = {src: idx for idx, src in enumerate(sources)}

    rows = net["target"].map(gene_to_idx).to_numpy(dtype=np.int64, copy=False)
    cols = net["source"].map(source_to_idx).to_numpy(dtype=np.int64, copy=False)
    vals = (
        np.ones(net.shape[0], dtype=np.float32)
        if weight_col is None
        else net[weight_col].to_numpy(dtype=np.float32, copy=False)
    )
    keep_nonzero = np.abs(vals) > 1e-8
    rows = rows[keep_nonzero]
    cols = cols[keep_nonzero]
    vals = vals[keep_nonzero]
    weight_mat = sp.csc_matrix(
        (vals, (rows, cols)),
        shape=(gene_names.shape[0], len(sources)),
        dtype=np.float32,
    )
    if weight_mat.shape[1] == 0:
        raise RuntimeError("Cell branch regulon weight matrix is empty.")

    gene_mu, gene_sigma = compute_sparse_feature_mean_std(train_expr)
    inv_sigma = 1.0 / gene_sigma
    weight_mat = weight_mat.multiply(inv_sigma[:, None]).tocsc()
    bias = np.asarray(weight_mat.T @ gene_mu.reshape(-1, 1), dtype=np.float32).ravel()
    target_scale = np.sqrt(np.maximum(np.diff(weight_mat.indptr), 1)).astype(np.float32)

    _, train_var = compute_linear_regulon_scores_chunked(
        x_cells=train_expr,
        weight_mat=weight_mat,
        bias=bias,
        scale=target_scale,
        chunk_size=chunk_size,
        collect_matrix=False,
    )
    if top_regulons > 0 and train_var.shape[0] > int(top_regulons):
        keep_idx = np.argpartition(train_var, -int(top_regulons))[-int(top_regulons):]
        keep_idx = keep_idx[np.argsort(train_var[keep_idx])[::-1]]
    else:
        keep_idx = np.argsort(train_var)[::-1]
    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    weight_mat = weight_mat[:, keep_idx].tocsc()
    bias = bias[keep_idx].astype(np.float32, copy=False)
    target_scale = target_scale[keep_idx].astype(np.float32, copy=False)
    regulon_names = [sources[i] for i in keep_idx.tolist()]

    train_scores, _ = compute_linear_regulon_scores_chunked(
        x_cells=train_expr,
        weight_mat=weight_mat,
        bias=bias,
        scale=target_scale,
        chunk_size=chunk_size,
        collect_matrix=True,
    )
    test_scores, _ = compute_linear_regulon_scores_chunked(
        x_cells=test_expr,
        weight_mat=weight_mat,
        bias=bias,
        scale=target_scale,
        chunk_size=chunk_size,
        collect_matrix=True,
    )
    if train_scores is None or test_scores is None:
        raise RuntimeError("Failed to materialize cell branch regulon scores.")

    score_mu = train_scores.mean(axis=0, keepdims=True)
    score_sigma = train_scores.std(axis=0, keepdims=True)
    score_sigma[score_sigma < 1e-6] = 1.0
    train_scores = ((train_scores - score_mu) / score_sigma).astype(np.float32, copy=False)
    test_scores = ((test_scores - score_mu) / score_sigma).astype(np.float32, copy=False)

    normalization_mode = str(regulon_normalization)
    if normalization_mode == "global":
        return train_scores, test_scores, regulon_names

    train_celltypes = np.asarray(train_celltypes, dtype=object)
    test_celltypes = np.asarray(test_celltypes, dtype=object)
    min_cells = int(max(1, celltype_norm_min_cells))
    fallback_mu = np.zeros((train_scores.shape[1],), dtype=np.float32)
    fallback_sigma = np.ones((train_scores.shape[1],), dtype=np.float32)
    per_celltype_stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for ct in np.unique(train_celltypes):
        ct_mask = train_celltypes == ct
        if int(np.sum(ct_mask)) < min_cells:
            continue
        ct_scores = train_scores[ct_mask]
        ct_mu = ct_scores.mean(axis=0, dtype=np.float64).astype(np.float32, copy=False)
        ct_sigma = ct_scores.std(axis=0, dtype=np.float64).astype(np.float32, copy=False)
        ct_sigma[ct_sigma < 1e-6] = 1.0
        per_celltype_stats[str(ct)] = (ct_mu, ct_sigma)

    def transform_within_celltype(scores: np.ndarray, celltypes: np.ndarray) -> np.ndarray:
        out = np.empty_like(scores, dtype=np.float32)
        for ct in np.unique(celltypes):
            ct_mask = celltypes == ct
            mu, sigma = per_celltype_stats.get(str(ct), (fallback_mu, fallback_sigma))
            out[ct_mask] = (scores[ct_mask] - mu[None, :]) / sigma[None, :]
        return out.astype(np.float32, copy=False)

    train_residual = transform_within_celltype(train_scores, train_celltypes)
    test_residual = transform_within_celltype(test_scores, test_celltypes)

    if normalization_mode == "celltype_zscore":
        return train_residual, test_residual, regulon_names
    if normalization_mode == "concat_celltype_zscore":
        concat_names = list(regulon_names) + [f"{name}__ctz" for name in regulon_names]
        train_concat = np.concatenate((train_scores, train_residual), axis=1).astype(np.float32, copy=False)
        test_concat = np.concatenate((test_scores, test_residual), axis=1).astype(np.float32, copy=False)
        return train_concat, test_concat, concat_names
    raise ValueError(f"Unsupported cell branch regulon normalization mode: {normalization_mode}")
