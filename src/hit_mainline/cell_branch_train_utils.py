from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from hit_mainline.config import CellBranchDatasetArrays


def _cohort_labels_from_groups(groups: np.ndarray) -> np.ndarray:
    names = []
    for group in np.asarray(groups, dtype=object):
        text = str(group)
        names.append(text.split("::", 1)[0] if "::" in text else text)
    unique = {name: idx for idx, name in enumerate(sorted(set(names)))}
    return np.asarray([unique[name] for name in names], dtype=np.int64)


class _PatientTensorDomainDataset(Dataset):
    def __init__(self, base: Dataset, domain_y: np.ndarray):
        if len(base) != int(domain_y.shape[0]):
            raise ValueError("Domain labels must align with the cell branch dataset.")
        self.base = base
        self.domain_y = torch.from_numpy(domain_y.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        return (*self.base[idx], self.domain_y[idx])


def _make_source_domain_balanced_sampler(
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


def fit_cell_branch_model_impl(
    *,
    train_data: CellBranchDatasetArrays | None,
    val_data: CellBranchDatasetArrays | None,
    args: argparse.Namespace,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    n_classes: int,
    cell_branch_model_cls: type[nn.Module],
    set_seed: Callable[[int], None],
    apply_cell_branch_crop_mixup: Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    evaluate_model_fn: Callable[..., Tuple[Dict[str, float], object]],
    early_stop_score_fn: Callable[[Dict[str, float], str], float],
    patient_tensor_dataset_cls,
    data_loader_cls,
    source_domain_balanced_loss_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], torch.Tensor] | None = None,
) -> Tuple[nn.Module, float]:
    if train_data is None or train_data.x.shape[0] == 0:
        raise RuntimeError("Cell branch training data is empty.")

    set_seed(args.seed)
    tr_generator = torch.Generator()
    tr_generator.manual_seed(args.seed)
    tr_ds_local = patient_tensor_dataset_cls(
        train_data.x,
        train_data.mask,
        train_data.y,
    )
    train_domain_y = (
        _cohort_labels_from_groups(train_data.groups)
        if (
            bool(getattr(args, "source_domain_balanced_loss", False))
            or bool(getattr(args, "source_domain_balanced_sampler", False))
            or float(getattr(args, "source_domain_vrex_weight", 0.0)) > 0.0
        )
        else None
    )
    if train_domain_y is not None:
        tr_ds_local = _PatientTensorDomainDataset(
            tr_ds_local,
            train_domain_y,
        )
    tr_sampler = (
        _make_source_domain_balanced_sampler(train_domain_y, seed=args.seed)
        if bool(getattr(args, "source_domain_balanced_sampler", False))
        else None
    )
    tr_loader = data_loader_cls(
        tr_ds_local,
        batch_size=args.batch_size,
        shuffle=tr_sampler is None,
        sampler=tr_sampler,
        num_workers=0,
        generator=tr_generator,
    )
    val_loader_local = (
        data_loader_cls(
            patient_tensor_dataset_cls(
                val_data.x,
                val_data.mask,
                val_data.y,
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        if val_data is not None
        else None
    )

    model = cell_branch_model_cls(
        input_dim=train_data.x.shape[-1],
        embed_dim=args.cell_branch_embed_dim,
        hidden_dim=args.cell_branch_hidden_dim,
        n_classes=n_classes,
        n_heads=args.cell_branch_attn_heads,
        dropout=args.dropout,
        pooling=args.cell_branch_pooling,
        bag_pooling=args.cell_branch_bag_pooling,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state = None
    best_val_score = float("-inf")
    patience_ctr = 0
    patience_limit = int(args.patience)

    for _epoch in range(1, args.epochs + 1):
        model.train()
        for batch in tr_loader:
            if len(batch) == 7:
                x, m, comp, global_x, global_mask, y, domain_y = batch
            else:
                x, m, comp, global_x, global_mask, y = batch
                domain_y = None
            del comp, global_x, global_mask
            x = x.to(device)
            m = m.to(device)
            y = y.to(device)
            if domain_y is not None:
                domain_y = domain_y.to(device)

            if (
                args.cell_branch_mixup_alpha > 0.0
                and x.shape[0] > 1
                and x.ndim == 3
                and np.random.random() < args.cell_branch_mixup_prob
            ):
                x_in, m_in, target = apply_cell_branch_crop_mixup(
                    x=x,
                    mask=m,
                    y=y,
                    n_classes=n_classes,
                    alpha=args.cell_branch_mixup_alpha,
                    pairing=args.cell_branch_mixup_pairing,
                )
            else:
                x_in, m_in = x, m
                target = y

            optimizer.zero_grad(set_to_none=True)
            logits, aux = model(x_in, m_in, return_aux=True)
            if source_domain_balanced_loss_fn is not None:
                loss = source_domain_balanced_loss_fn(logits, target, domain_y) + aux["ortho_loss"]
            else:
                loss = loss_fn(logits, target) + aux["ortho_loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if val_loader_local is not None and val_data is not None:
            val_metrics = evaluate_model_fn(
                model=model,
                loader=val_loader_local,
                device=device,
                criterion=loss_fn,
                n_classes=n_classes,
                groups=val_data.groups,
            )[0]
            val_score = early_stop_score_fn(
                val_metrics,
                (
                    args.early_stop_metric
                    if args.cell_branch_early_stop_metric == "same_as_early_stop"
                    else args.cell_branch_early_stop_metric
                ),
            )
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


def select_cell_branch_fusion_with_inner_cv_impl(
    *,
    x_train: np.ndarray,
    m_train: np.ndarray,
    c_train: np.ndarray,
    global_x_train: np.ndarray | None,
    global_mask_train: np.ndarray | None,
    y_train: np.ndarray,
    train_groups: np.ndarray,
    cell_branch_train: CellBranchDatasetArrays | None,
    args: argparse.Namespace,
    n_classes: int,
    cell_branch_alpha_candidates: List[float],
    fit_gene_state_model_manual: Callable[..., Tuple[nn.Module, float]],
    fit_cell_branch_model: Callable[..., Tuple[nn.Module, float]],
    build_grouped_inner_cv_splits: Callable[..., List[Tuple[np.ndarray, np.ndarray]]],
    patient_tensor_dataset_cls,
    data_loader_cls,
    collect_loader_predictions: Callable[..., Tuple[np.ndarray, np.ndarray, List[float]]],
    aggregate_group_predictions: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray]],
    subset_cell_branch_dataset_by_groups: Callable[..., CellBranchDatasetArrays | None],
    group_cell_branch_dataset_by_patient: Callable[..., CellBranchDatasetArrays | None],
    collect_grouped_loader_predictions: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]],
    align_grouped_prediction_matrices: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    fit_temperature_from_probs: Callable[..., Tuple[float, Dict[str, float]]],
    apply_temperature_to_probs: Callable[..., np.ndarray],
    select_best_prob_fusion_alpha: Callable[..., Tuple[float, float, Dict[str, float]]],
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Tuple[float, float, Dict[str, float], float, float, Dict[str, float], Dict[str, float], str]:
    inner_splits = build_grouped_inner_cv_splits(
        y_train=y_train,
        train_groups=train_groups,
        n_splits=args.cell_branch_fusion_inner_folds,
        seed=args.seed,
    )
    if not inner_splits:
        fallback_alpha = float(np.clip(args.cell_branch_fusion_default_alpha, 0.0, 1.0))
        return (
            fallback_alpha,
            float("nan"),
            {f"{fallback_alpha:.3f}": float("nan")},
            1.0,
            1.0,
            {"1.000": 0.0},
            {"1.000": 0.0},
            "inner_cv_unavailable_fallback_default_alpha",
        )

    inner_y_parts: List[np.ndarray] = []
    inner_gene_state_parts: List[np.ndarray] = []
    inner_cell_parts: List[np.ndarray] = []
    for inner_fold_idx, (inner_tr_idx, inner_val_idx) in enumerate(inner_splits):
        inner_seed = int(args.seed) + 1000 + int(inner_fold_idx)
        gene_state_inner_model, _ = fit_gene_state_model_manual(
            x_local=x_train[inner_tr_idx],
            m_local=m_train[inner_tr_idx],
            c_local=c_train[inner_tr_idx],
            global_x_local=(global_x_train[inner_tr_idx] if global_x_train is not None else None),
            global_mask_local=(global_mask_train[inner_tr_idx] if global_mask_train is not None else None),
            y_local=y_train[inner_tr_idx],
            groups_local=train_groups[inner_tr_idx],
            seed_base=inner_seed,
        )
        inner_val_loader = data_loader_cls(
            patient_tensor_dataset_cls(
                x_train[inner_val_idx],
                m_train[inner_val_idx],
                y_train[inner_val_idx],
                c_train[inner_val_idx],
                (global_x_train[inner_val_idx] if global_x_train is not None else None),
                (global_mask_train[inner_val_idx] if global_mask_train is not None else None),
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        inner_gene_state_probs_raw, inner_gene_state_y_raw, _ = collect_loader_predictions(
            gene_state_inner_model,
            inner_val_loader,
            device,
            loss_fn,
        )
        inner_gene_state_probs, inner_gene_state_y, inner_gene_state_groups = aggregate_group_predictions(
            inner_gene_state_probs_raw,
            inner_gene_state_y_raw,
            train_groups[inner_val_idx],
        )

        inner_train_group_names = np.unique(train_groups[inner_tr_idx].astype(str))
        inner_val_group_names = np.unique(train_groups[inner_val_idx].astype(str))
        inner_cell_train = subset_cell_branch_dataset_by_groups(cell_branch_train, inner_train_group_names)
        inner_cell_val = subset_cell_branch_dataset_by_groups(cell_branch_train, inner_val_group_names)
        inner_cell_train_fit = (
            group_cell_branch_dataset_by_patient(inner_cell_train)
            if args.cell_branch_bag_training
            else inner_cell_train
        )
        inner_cell_val_fit = (
            group_cell_branch_dataset_by_patient(inner_cell_val)
            if args.cell_branch_bag_training
            else inner_cell_val
        )
        if inner_cell_train_fit is None or inner_cell_val_fit is None:
            continue
        cell_inner_model, _ = fit_cell_branch_model(
            train_data=inner_cell_train_fit,
            val_data=inner_cell_val_fit,
        )
        inner_cell_loader = data_loader_cls(
            patient_tensor_dataset_cls(
                inner_cell_val_fit.x,
                inner_cell_val_fit.mask,
                inner_cell_val_fit.y,
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        inner_cell_probs, inner_cell_y, inner_cell_groups, _ = collect_grouped_loader_predictions(
            model=cell_inner_model,
            loader=inner_cell_loader,
            device=device,
            criterion=loss_fn,
            groups=inner_cell_val_fit.groups,
        )
        inner_y, inner_gene_state_probs_aligned, inner_cell_probs_aligned, _ = align_grouped_prediction_matrices(
            probs_a=inner_gene_state_probs,
            y_a=inner_gene_state_y,
            groups_a=inner_gene_state_groups,
            probs_b=inner_cell_probs,
            y_b=inner_cell_y,
            groups_b=inner_cell_groups,
        )
        inner_y_parts.append(inner_y.astype(np.int64, copy=False))
        inner_gene_state_parts.append(inner_gene_state_probs_aligned.astype(np.float32, copy=False))
        inner_cell_parts.append(inner_cell_probs_aligned.astype(np.float32, copy=False))
        del gene_state_inner_model, cell_inner_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not inner_y_parts:
        fallback_alpha = float(np.clip(args.cell_branch_fusion_default_alpha, 0.0, 1.0))
        return (
            fallback_alpha,
            float("nan"),
            {f"{fallback_alpha:.3f}": float("nan")},
            1.0,
            1.0,
            {"1.000": 0.0},
            {"1.000": 0.0},
            "inner_cv_no_inner_predictions_fallback_default_alpha",
        )

    inner_y_all = np.concatenate(inner_y_parts, axis=0)
    inner_gene_state_all = np.concatenate(inner_gene_state_parts, axis=0)
    inner_cell_all = np.concatenate(inner_cell_parts, axis=0)

    gene_state_temp = 1.0
    cell_temp = 1.0
    gene_state_temp_scores = {"1.000": 0.0}
    cell_temp_scores = {"1.000": 0.0}
    if args.cell_branch_fusion_calibrate:
        temp_grid = [
            float(x)
            for x in str(args.cell_branch_fusion_temperature_grid).split(",")
            if str(x).strip() != ""
        ]
        gene_state_temp, gene_state_temp_scores = fit_temperature_from_probs(inner_y_all, inner_gene_state_all, temp_grid)
        cell_temp, cell_temp_scores = fit_temperature_from_probs(inner_y_all, inner_cell_all, temp_grid)

    inner_gene_state_cal = apply_temperature_to_probs(inner_gene_state_all, gene_state_temp)
    inner_cell_cal = apply_temperature_to_probs(inner_cell_all, cell_temp)
    selected_alpha, selected_alpha_score, alpha_scores = select_best_prob_fusion_alpha(
        y_true=inner_y_all,
        probs_a=inner_gene_state_cal,
        probs_b=inner_cell_cal,
        n_classes=n_classes,
        alphas=cell_branch_alpha_candidates,
        metric_name=(
            args.early_stop_metric
            if args.cell_branch_fusion_metric == "same_as_early_stop"
            else args.cell_branch_fusion_metric
        ),
        tie_break=args.cell_branch_fusion_tie_break,
        secondary_metric_name="auroc",
    )
    return (
        selected_alpha,
        selected_alpha_score,
        alpha_scores,
        float(gene_state_temp),
        float(cell_temp),
        gene_state_temp_scores,
        cell_temp_scores,
        "inner_cv_calibrated" if args.cell_branch_fusion_calibrate else "inner_cv_uncalibrated",
    )
