from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np
import pandas as pd


def state_feature_columns(state_feature_mode: str) -> List[str]:
    if state_feature_mode == "pc1_highfrac":
        return ["state_high_frac"]
    if state_feature_mode == "pc1_dualstats":
        return ["state_high_frac", "state_high_score_mean"]
    if state_feature_mode in {
        "pc1_dualstats_topmean",
        "pc1_dualstats_topmean_signal_topk",
        "pc1_dualstats_topmean_signal_softtopk",
        "prototype_split_topk_dualstats_topmean",
        "shared_prototype_dualstats_topmean",
    }:
        return ["state_high_frac", "state_top_quantile_mean"]
    if state_feature_mode == "pc1_dualstats_topmean_proto_margin":
        return ["state_high_frac", "state_top_quantile_mean", "prototype_margin_mean"]
    return []


def compute_gene_state_cell_weights(
    gene_state_features: Dict[str, np.ndarray],
    args: argparse.Namespace,
) -> np.ndarray | None:
    weight_mode = str(getattr(args, "gene_state_weight_mode", "none"))
    if weight_mode == "none":
        return None
    if weight_mode != "prototype_margin_sigmoid":
        raise ValueError(f"Unsupported gene_state_weight_mode: {weight_mode}")

    margin = np.asarray(
        gene_state_features.get("prototype_margin", np.zeros((0,), dtype=np.float32)),
        dtype=np.float32,
    ).reshape(-1)
    modeled = np.asarray(
        gene_state_features.get("prototype_modeled", np.zeros(margin.shape[0], dtype=np.float32)),
        dtype=np.float32,
    ).reshape(-1) > 0.5
    if margin.shape[0] == 0 or modeled.shape[0] != margin.shape[0]:
        return None

    temperature = float(max(1e-3, getattr(args, "gene_state_weight_temperature", 1.0)))
    floor = float(np.clip(getattr(args, "gene_state_weight_floor", 0.25), 0.0, 1.0))
    weights = 1.0 / (1.0 + np.exp(-margin / temperature))
    weights = floor + (1.0 - floor) * weights
    weights = np.asarray(weights, dtype=np.float32)
    weights[~modeled] = 1.0

    normalize = str(getattr(args, "gene_state_weight_normalize", "mean1"))
    if normalize == "mean1":
        denom = float(np.mean(weights[modeled])) if bool(np.any(modeled)) else float(np.mean(weights))
        if denom > 1e-6:
            weights = weights / denom
    elif normalize != "none":
        raise ValueError(f"Unsupported gene_state_weight_normalize: {normalize}")

    return np.clip(weights, 1e-3, None).astype(np.float32, copy=False)


def apply_state_feature_count_shrinkage(
    state_array: np.ndarray,
    meta_df: pd.DataFrame,
    prior_cells: float,
) -> np.ndarray:
    prior = float(prior_cells)
    if prior <= 0.0 or state_array.size == 0:
        return state_array
    if "cell_count" not in meta_df.columns:
        return state_array

    counts = meta_df["cell_count"].to_numpy(dtype=np.float32, copy=False).reshape(-1, 1)
    counts = np.maximum(counts, 0.0)
    # Shrink low-cell-count tokens toward the training mean (zero after z-score).
    scale = np.sqrt(counts / (counts + prior)).astype(np.float32, copy=False)
    return state_array * scale
