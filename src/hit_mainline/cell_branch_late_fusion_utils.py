from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

from hit_mainline.cell_branch_xai_utils import (
    write_cross_fitted_regulon_set_attenuation,
    write_heldout_cell_branch_masking_importance,
    write_joint_cell_population_regulon_attenuation,
)


def run_cell_branch_late_fusion_impl(
    *,
    args,
    use_val_split: bool,
    val_loader,
    te_loader,
    device: torch.device,
    loss_fn,
    n_classes: int,
    test_groups,
    val_idx,
    train_groups: np.ndarray,
    cell_branch_train_fit,
    cell_branch_val_fit,
    cell_branch_test_fit,
    cell_branch_alpha_candidates: List[float],
    fit_model_with_view_selection: Callable[..., Tuple[torch.nn.Module, float, float, str, Dict[str, float]]],
    fit_cell_branch_model: Callable[..., Tuple[torch.nn.Module, float]],
    select_cell_branch_fusion_with_inner_cv: Callable[[], Tuple[float, float, Dict[str, float], float, float, Dict[str, float], Dict[str, float], str]],
    patient_tensor_dataset_cls,
    data_loader_cls,
    collect_loader_predictions: Callable[..., Tuple[np.ndarray, np.ndarray, List[float]]],
    aggregate_group_predictions: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray]],
    collect_grouped_loader_predictions: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]],
    align_grouped_prediction_matrices: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    select_best_prob_fusion_alpha: Callable[..., Tuple[float, float, Dict[str, float]]],
    apply_temperature_to_probs: Callable[..., np.ndarray],
    build_prediction_dataframe_from_probs: Callable[..., Tuple[Dict[str, float], object]],
    dataset_name: str | None = None,
    label_names: List[str] | None = None,
    fold: int | None = None,
    cell_branch_regulons: List[str] | None = None,
) -> Tuple[Dict[str, float], object]:
    if cell_branch_train_fit is None or cell_branch_test_fit is None:
        raise RuntimeError("Cell branch late fusion requested but cell branch datasets were not built.")

    pure_cell_branch_only = bool(cell_branch_alpha_candidates) and all(
        abs(float(alpha) - 1.0) <= 1e-9
        for alpha in cell_branch_alpha_candidates
    )
    gene_state_model = None
    gene_state_val_score = float("nan")
    gene_state_view_weight = 0.0
    gene_state_view_mode = "skipped_pure_cell_branch"
    gene_state_candidate_scores: Dict[str, float] = {}
    need_gene_state_model_for_selection = bool(
        (not pure_cell_branch_only)
        and args.cell_branch_fusion_select != "inner_cv_calibrated"
    )
    need_gene_state_model_for_test = bool(not pure_cell_branch_only)
    if need_gene_state_model_for_selection or need_gene_state_model_for_test:
        gene_state_model, gene_state_val_score, gene_state_view_weight, gene_state_view_mode, gene_state_candidate_scores = fit_model_with_view_selection(False)
    cell_model, cell_val_score = fit_cell_branch_model(
        train_data=cell_branch_train_fit,
        val_data=cell_branch_val_fit if use_val_split else None,
    )

    if pure_cell_branch_only:
        selected_alpha = 1.0
        selected_alpha_score = float(cell_val_score) if np.isfinite(cell_val_score) else float("nan")
        alpha_scores = {"1.000": float(selected_alpha_score) if np.isfinite(selected_alpha_score) else float("nan")}
        gene_state_temp = 1.0
        cell_temp = 1.0
        gene_state_temp_scores = {"1.000": 0.0}
        cell_temp_scores = {"1.000": 0.0}
        fusion_selection_mode = "pure_cell_branch_only"
    elif args.cell_branch_fusion_select == "inner_cv_calibrated":
        (
            selected_alpha,
            selected_alpha_score,
            alpha_scores,
            gene_state_temp,
            cell_temp,
            gene_state_temp_scores,
            cell_temp_scores,
            fusion_selection_mode,
        ) = select_cell_branch_fusion_with_inner_cv()
    elif val_loader is not None and cell_branch_val_fit is not None:
        val_gene_state_probs_raw, val_gene_state_y_raw, _ = collect_loader_predictions(gene_state_model, val_loader, device, loss_fn)
        val_gene_state_probs, val_gene_state_y, val_gene_state_groups = aggregate_group_predictions(
            val_gene_state_probs_raw,
            val_gene_state_y_raw,
            train_groups[val_idx],
        )
        val_cell_loader = data_loader_cls(
            patient_tensor_dataset_cls(
                cell_branch_val_fit.x,
                cell_branch_val_fit.mask,
                cell_branch_val_fit.y,
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        val_cell_probs, val_cell_y, val_cell_groups, _ = collect_grouped_loader_predictions(
            model=cell_model,
            loader=val_cell_loader,
            device=device,
            criterion=loss_fn,
            groups=cell_branch_val_fit.groups,
        )
        val_y, val_gene_state_probs_aligned, val_cell_probs_aligned, _ = align_grouped_prediction_matrices(
            probs_a=val_gene_state_probs,
            y_a=val_gene_state_y,
            groups_a=val_gene_state_groups,
            probs_b=val_cell_probs,
            y_b=val_cell_y,
            groups_b=val_cell_groups,
        )
        selected_alpha, selected_alpha_score, alpha_scores = select_best_prob_fusion_alpha(
            y_true=val_y,
            probs_a=val_gene_state_probs_aligned,
            probs_b=val_cell_probs_aligned,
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
        gene_state_temp = 1.0
        cell_temp = 1.0
        gene_state_temp_scores = {"1.000": 0.0}
        cell_temp_scores = {"1.000": 0.0}
        fusion_selection_mode = "val_split"
    else:
        selected_alpha = float(np.clip(args.cell_branch_fusion_default_alpha, 0.0, 1.0))
        selected_alpha_score = float("nan")
        alpha_scores = {f"{selected_alpha:.3f}": float("nan")}
        gene_state_temp = 1.0
        cell_temp = 1.0
        gene_state_temp_scores = {"1.000": 0.0}
        cell_temp_scores = {"1.000": 0.0}
        fusion_selection_mode = "no_val_fallback_default_alpha"

    test_cell_loader = data_loader_cls(
        patient_tensor_dataset_cls(
            cell_branch_test_fit.x,
            cell_branch_test_fit.mask,
            cell_branch_test_fit.y,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_cell_probs, test_cell_y, test_cell_groups, test_cell_losses = collect_grouped_loader_predictions(
        model=cell_model,
        loader=test_cell_loader,
        device=device,
        criterion=loss_fn,
        groups=cell_branch_test_fit.groups,
    )
    if (
        str(getattr(args, "cell_importance_output_dir", ""))
        and dataset_name is not None
        and label_names is not None
        and fold is not None
    ):
        write_heldout_cell_branch_masking_importance(
            model=cell_model,
            data=cell_branch_test_fit,
            label_names=label_names,
            dataset_name=dataset_name,
            fold=int(fold),
            output_root=str(args.cell_importance_output_dir),
            batch_size=int(args.cell_importance_batch_size),
            max_cells_per_patient=int(args.cell_importance_max_cells_per_patient),
            regulon_names=cell_branch_regulons,
            device=device,
        )
    if (
        str(getattr(args, "regulon_set_attenuation_output_dir", ""))
        and str(getattr(args, "regulon_set_attenuation_plan", ""))
        and dataset_name is not None
        and label_names is not None
        and fold is not None
    ):
        write_cross_fitted_regulon_set_attenuation(
            model=cell_model,
            data=cell_branch_test_fit,
            label_names=label_names,
            dataset_name=dataset_name,
            fold=int(fold),
            plan_path=str(args.regulon_set_attenuation_plan),
            output_root=str(args.regulon_set_attenuation_output_dir),
            batch_size=int(args.regulon_set_attenuation_batch_size),
            regulon_names=cell_branch_regulons,
            device=device,
        )
    if (
        str(getattr(args, "joint_cell_regulon_attenuation_output_dir", ""))
        and str(getattr(args, "joint_cell_regulon_attenuation_plan", ""))
        and dataset_name is not None
        and label_names is not None
        and fold is not None
    ):
        write_joint_cell_population_regulon_attenuation(
            model=cell_model,
            data=cell_branch_test_fit,
            label_names=label_names,
            dataset_name=dataset_name,
            fold=int(fold),
            plan_path=str(args.joint_cell_regulon_attenuation_plan),
            output_root=str(args.joint_cell_regulon_attenuation_output_dir),
            batch_size=int(args.joint_cell_regulon_attenuation_batch_size),
            regulon_names=cell_branch_regulons,
            device=device,
        )
    if pure_cell_branch_only:
        test_y_aligned = test_cell_y
        test_group_order = test_cell_groups
        blended_probs = apply_temperature_to_probs(test_cell_probs, cell_temp)
        test_gene_state_losses: List[float] = []
    else:
        test_gene_state_probs_raw, test_gene_state_y_raw, test_gene_state_losses = collect_loader_predictions(
            gene_state_model,
            te_loader,
            device,
            loss_fn,
        )
        test_gene_state_probs, test_gene_state_y, test_gene_state_groups = aggregate_group_predictions(
            test_gene_state_probs_raw,
            test_gene_state_y_raw,
            test_groups,
        )
        test_y_aligned, test_gene_state_probs_aligned, test_cell_probs_aligned, test_group_order = align_grouped_prediction_matrices(
            probs_a=test_gene_state_probs,
            y_a=test_gene_state_y,
            groups_a=test_gene_state_groups,
            probs_b=test_cell_probs,
            y_b=test_cell_y,
            groups_b=test_cell_groups,
        )
        test_gene_state_probs_aligned = apply_temperature_to_probs(test_gene_state_probs_aligned, gene_state_temp)
        test_cell_probs_aligned = apply_temperature_to_probs(test_cell_probs_aligned, cell_temp)
        blended_probs = (1.0 - selected_alpha) * test_gene_state_probs_aligned + selected_alpha * test_cell_probs_aligned
    test_metrics, test_pred_df = build_prediction_dataframe_from_probs(
        probs=blended_probs,
        y_true=test_y_aligned,
        n_classes=n_classes,
        groups=test_group_order,
    )
    true_probs = blended_probs[np.arange(blended_probs.shape[0]), test_y_aligned.astype(np.int64)]
    test_metrics["loss"] = float(-np.log(np.clip(true_probs, 1e-8, 1.0)).mean())
    test_metrics["selected_pooling_mode"] = (
        "cell_branch_only_prob"
        if pure_cell_branch_only
        else "cell_branch_late_fusion_prob"
    )
    test_metrics["selected_fusion_alpha"] = float(selected_alpha)
    test_metrics["selected_fusion_val_score"] = float(selected_alpha_score) if np.isfinite(selected_alpha_score) else float("nan")
    test_metrics["gene_state_selected_view_consistency_weight"] = float(gene_state_view_weight)
    test_metrics["gene_state_view_consistency_selection_mode"] = str(gene_state_view_mode)
    test_metrics["gene_state_selected_val_score"] = float(gene_state_val_score) if np.isfinite(gene_state_val_score) else float("nan")
    test_metrics["cell_branch_selected_val_score"] = float(cell_val_score) if np.isfinite(cell_val_score) else float("nan")
    test_metrics["cell_branch_fusion_selection_mode"] = str(fusion_selection_mode)
    test_metrics["cell_branch_fusion_gene_state_temperature"] = float(gene_state_temp)
    test_metrics["cell_branch_fusion_cell_temperature"] = float(cell_temp)
    test_metrics["gene_state_test_loss"] = float(np.mean(test_gene_state_losses)) if test_gene_state_losses else float("nan")
    test_metrics["cell_branch_test_loss"] = float(np.mean(test_cell_losses)) if test_cell_losses else float("nan")
    for key, value in gene_state_candidate_scores.items():
        test_metrics[f"gene_state_view_consistency_val_{key}"] = float(value)
    for key, value in alpha_scores.items():
        test_metrics[f"cell_branch_late_fusion_alpha_val_{key}"] = float(value)
    for key, value in gene_state_temp_scores.items():
        test_metrics[f"cell_branch_fusion_gene_state_temp_nll_{key}"] = float(value)
    for key, value in cell_temp_scores.items():
        test_metrics[f"cell_branch_fusion_cell_temp_nll_{key}"] = float(value)
    return test_metrics, test_pred_df
