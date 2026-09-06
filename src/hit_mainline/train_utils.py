from __future__ import annotations

import argparse
import gc
import warnings
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split


def cleanup_after_fold() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def split_grouped_train_val(
    y_train: np.ndarray,
    train_groups: np.ndarray,
    val_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray | None, bool]:
    train_idx = np.arange(len(y_train))
    train_groups = np.asarray(train_groups, dtype=object)
    unique_groups, first_idx = np.unique(train_groups.astype(str), return_index=True)
    group_labels = y_train[first_idx]

    use_val_split = False
    tr_idx = train_idx
    val_idx = None
    if val_fraction > 0.0 and len(np.unique(group_labels)) > 1 and len(unique_groups) >= 12:
        try:
            tr_groups, val_groups = train_test_split(
                unique_groups,
                test_size=val_fraction,
                random_state=seed,
                stratify=group_labels,
            )
            tr_mask = np.isin(train_groups, tr_groups)
            val_mask = np.isin(train_groups, val_groups)
            if (
                tr_mask.any()
                and val_mask.any()
                and len(np.unique(y_train[tr_mask])) > 1
                and len(np.unique(y_train[val_mask])) > 1
            ):
                tr_idx = train_idx[tr_mask]
                val_idx = train_idx[val_mask]
                use_val_split = True
            else:
                warnings.warn(
                    "Grouped validation split produced a degenerate validation set; training without early stopping for this fold.",
                    RuntimeWarning,
                )
        except ValueError:
            warnings.warn(
                "Validation split failed; training without early stopping for this fold.",
                RuntimeWarning,
            )
    else:
        warnings.warn(
            "Validation split skipped due to limited training patients; training without early stopping for this fold.",
            RuntimeWarning,
        )
    return tr_idx, val_idx, use_val_split


def build_grouped_inner_cv_splits(
    y_train: np.ndarray,
    train_groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    train_idx = np.arange(len(y_train))
    train_groups = np.asarray(train_groups, dtype=object)
    unique_groups, first_idx = np.unique(train_groups.astype(str), return_index=True)
    group_labels = y_train[first_idx]

    if unique_groups.shape[0] < 6 or len(np.unique(group_labels)) < 2:
        return []

    _, counts = np.unique(group_labels, return_counts=True)
    max_splits = int(min(counts.min(), unique_groups.shape[0]))
    n_splits_eff = int(min(max(2, n_splits), max_splits))
    if n_splits_eff < 2:
        return []

    splitter = StratifiedKFold(n_splits=n_splits_eff, shuffle=True, random_state=seed)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for grp_tr_idx, grp_val_idx in splitter.split(unique_groups, group_labels):
        tr_groups = unique_groups[grp_tr_idx]
        val_groups = unique_groups[grp_val_idx]
        tr_mask = np.isin(train_groups, tr_groups)
        val_mask = np.isin(train_groups, val_groups)
        if not tr_mask.any() or not val_mask.any():
            continue
        if len(np.unique(y_train[tr_mask])) < 2 or len(np.unique(y_train[val_mask])) < 2:
            continue
        out.append((train_idx[tr_mask], train_idx[val_mask]))
    return out


def build_optimizer_for_model(
    model: nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    if args.celltype_embed_dim > 0 and getattr(model, "celltype_embedding", None) is not None and args.celltype_embed_no_weight_decay:
        embed_param = model.celltype_embedding.weight
        decay_params = []
        no_decay_params = [embed_param]
        for param in model.parameters():
            if not param.requires_grad:
                continue
            if param is embed_param:
                continue
            decay_params.append(param)
        return torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": args.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=args.lr,
        )
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
