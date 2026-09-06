from __future__ import annotations

import argparse
from typing import Dict


def get_effective_state_hparams(cfg_name: str, args: argparse.Namespace) -> tuple[str, int, float]:
    del cfg_name
    mode = str(args.state_feature_mode)
    top_genes = int(args.state_top_genes)
    high_quantile = float(args.state_high_quantile)
    return mode, top_genes, high_quantile


def get_effective_state_split_bins(state_feature_mode: str, args: argparse.Namespace) -> int:
    if state_feature_mode == "pc1_state_multisplit_topk":
        return int(max(2, args.state_split_bins))
    if state_feature_mode in {"pc1_state_split", "pc1_state_split_topk"}:
        return 2
    return 0


def get_effective_cell_branch_hparams(
    cfg_name: str,
    args: argparse.Namespace,
) -> Dict[str, object]:
    del cfg_name
    out: Dict[str, object] = {
        "crop_size": int(args.cell_branch_crop_size),
        "train_crops": int(args.cell_branch_train_crops),
        "test_crops": int(args.cell_branch_test_crops),
        "sampling": str(args.cell_branch_sampling),
        "hybrid_stratified_frac": float(args.cell_branch_hybrid_stratified_frac),
        "early_stop_metric": str(args.cell_branch_early_stop_metric),
        "profile": "unified_manual",
    }
    return out
