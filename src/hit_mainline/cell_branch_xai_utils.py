from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from hit_mainline.config import CellBranchDatasetArrays


@torch.no_grad()
def write_cross_fitted_regulon_set_attenuation(
    *,
    model: nn.Module,
    data: CellBranchDatasetArrays,
    label_names: Sequence[str],
    dataset_name: str,
    fold: int,
    plan_path: str,
    output_root: str,
    batch_size: int,
    regulon_names: Sequence[str] | None,
    device: torch.device,
) -> None:
    """Evaluate predeclared cross-fitted regulon-set attenuation curves.

    The plan is constructed before this replay and stores, for every outer
    fold, class-specific feature sets chosen exclusively from the other outer
    folds.  For each held-out patient of that class, the selected or matched
    random set is progressively moved from its observed standardized activity
    to the training-fold reference value (zero).  This is a model-sensitivity
    analysis, not a biological intervention or causal validation.
    """
    if not str(output_root) or not str(plan_path):
        return
    if data.x.ndim != 3 or data.mask.ndim != 2:
        raise ValueError("Regulon-set attenuation requires fixed 3D cell crops and masks.")
    if not regulon_names or len(regulon_names) != data.x.shape[-1]:
        raise ValueError("Regulon-set attenuation requires names matching the cell-branch feature dimension.")
    with open(plan_path, "r", encoding="utf-8") as handle:
        plan = json.load(handle)
    fold_plan = plan.get("folds", {}).get(str(int(fold)))
    if not isinstance(fold_plan, dict):
        raise ValueError(f"No cross-fitted attenuation plan for fold {fold}.")
    doses = [float(value) for value in plan.get("doses", [])]
    if not doses or min(doses) < 0.0 or max(doses) > 1.0:
        raise ValueError("Attenuation plan doses must be non-empty and lie in [0, 1].")
    name_to_index = {str(name): index for index, name in enumerate(regulon_names)}

    def predict_probs(x_input: np.ndarray, mask_input: np.ndarray) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for start in range(0, x_input.shape[0], max(1, int(batch_size))):
            stop = min(start + max(1, int(batch_size)), x_input.shape[0])
            x = torch.as_tensor(x_input[start:stop], dtype=torch.float32, device=device)
            mask = torch.as_tensor(mask_input[start:stop], dtype=torch.float32, device=device)
            chunks.append(torch.softmax(model(x, mask), dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def resolve_sets(label: str) -> list[tuple[str, str, list[int], list[str]]]:
        entry = fold_plan.get(str(label))
        if not isinstance(entry, dict):
            return []
        raw_sets = [("selected", "selected", entry.get("selected_regulons", []))]
        raw_sets.extend(("random", f"random_{index + 1:02d}", values) for index, values in enumerate(entry.get("random_regulon_sets", [])))
        resolved: list[tuple[str, str, list[int], list[str]]] = []
        for kind, set_id, values in raw_sets:
            names = [str(value) for value in values]
            indices = [name_to_index[name] for name in names if name in name_to_index]
            if len(indices) != len(names) or not indices:
                raise ValueError(f"Invalid regulon set {set_id} for {label} fold {fold}.")
            resolved.append((kind, set_id, indices, names))
        return resolved

    model.eval()
    records: List[dict] = []
    groups = np.asarray(data.groups, dtype=object).astype(str)
    labels = np.asarray(data.y, dtype=np.int64)
    for label_index, label in enumerate(label_names):
        candidates = resolve_sets(str(label))
        if not candidates:
            continue
        for group in pd.unique(groups[labels == int(label_index)]):
            take = groups == str(group)
            x_group = np.asarray(data.x[take], dtype=np.float32)
            mask_group = np.asarray(data.mask[take], dtype=np.float32)
            if not bool(np.all(labels[take] == int(label_index))):
                raise ValueError(f"Mixed labels in held-out cell crops for {group}.")
            base_probability = float(predict_probs(x_group, mask_group).mean(axis=0)[int(label_index)])
            for dose in doses:
                variant = np.repeat(x_group[None, :, :, :], len(candidates), axis=0)
                for index, (_, _, feature_indices, _) in enumerate(candidates):
                    variant[index, :, :, feature_indices] *= float(1.0 - dose)
                masked = predict_probs(
                    variant.reshape(-1, x_group.shape[1], x_group.shape[2]),
                    np.repeat(mask_group[None, :, :], len(candidates), axis=0).reshape(-1, mask_group.shape[1]),
                ).reshape(len(candidates), x_group.shape[0], -1).mean(axis=1)
                for index, (kind, set_id, feature_indices, feature_names) in enumerate(candidates):
                    attenuated_probability = float(masked[index, int(label_index)])
                    records.append(
                        {
                            "dataset": str(dataset_name),
                            "fold": int(fold),
                            "instance": str(group),
                            "true_label_index": int(label_index),
                            "true_label": str(label),
                            "set_kind": kind,
                            "set_id": set_id,
                            "set_size": int(len(feature_indices)),
                            "regulons": ";".join(feature_names),
                            "dose": float(dose),
                            "n_test_crops": int(x_group.shape[0]),
                            "baseline_probability": base_probability,
                            "attenuated_probability": attenuated_probability,
                            "probability_drop": float(base_probability - attenuated_probability),
                        }
                    )
    frame = pd.DataFrame.from_records(records)
    root = Path(output_root) / str(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / f"fold_{int(fold)}_regulon_set_attenuation_long.csv.gz", index=False, compression="gzip")
    if not frame.empty:
        summary = (
            frame.groupby(["dataset", "fold", "true_label_index", "true_label", "set_kind", "set_id", "set_size", "regulons", "dose"], observed=True)
            .agg(
                n_heldout_samples=("instance", "nunique"),
                mean_probability_drop=("probability_drop", "mean"),
                sd_probability_drop=("probability_drop", "std"),
            )
            .reset_index()
        )
        summary.to_csv(root / f"fold_{int(fold)}_regulon_set_attenuation_summary.csv", index=False)


@torch.no_grad()
def write_joint_cell_population_regulon_attenuation(
    *,
    model: nn.Module,
    data: CellBranchDatasetArrays,
    label_names: Sequence[str],
    dataset_name: str,
    fold: int,
    plan_path: str,
    output_root: str,
    batch_size: int,
    regulon_names: Sequence[str] | None,
    device: torch.device,
) -> None:
    """Write aligned cell-branch probabilities for joint two-factor masking.

    Cell-population and regulon-set masks are applied together to the *same*
    held-out cell-branch crops.  The output is intentionally component-level:
    a separate audit fuses these conditional probabilities with aligned
    gene-state probabilities before calculating final-model ``Delta p``.
    """
    if not str(output_root) or not str(plan_path):
        return
    if data.x.ndim != 3 or data.mask.ndim != 2 or data.celltypes is None:
        raise ValueError("Joint attenuation requires 3D cell crops, masks, and cell-type provenance.")
    if not regulon_names or len(regulon_names) != data.x.shape[-1]:
        raise ValueError("Joint attenuation requires regulon names matching cell-branch features.")
    with open(plan_path, "r", encoding="utf-8") as handle:
        plan = json.load(handle)
    fold_plan = plan.get("folds", {}).get(str(int(fold)))
    if not isinstance(fold_plan, dict):
        raise ValueError(f"No joint attenuation plan for fold {fold}.")
    n_random = int(plan.get("n_random_sets", 0))
    if n_random < 1:
        raise ValueError("Joint attenuation plan requires at least one matched random set.")
    name_to_index = {str(name): index for index, name in enumerate(regulon_names)}

    def predict_probs(x_input: np.ndarray, mask_input: np.ndarray) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for start in range(0, x_input.shape[0], max(1, int(batch_size))):
            stop = min(start + max(1, int(batch_size)), x_input.shape[0])
            x = torch.as_tensor(x_input[start:stop], dtype=torch.float32, device=device)
            mask = torch.as_tensor(mask_input[start:stop], dtype=torch.float32, device=device)
            chunks.append(torch.softmax(model(x, mask), dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def resolve_candidates(label: str) -> list[tuple[str, str, list[str], list[int], list[str]]]:
        entry = fold_plan.get(str(label))
        if not isinstance(entry, dict):
            raise ValueError(f"No joint attenuation entry for {label}, fold {fold}.")
        raw = [
            ("selected", "selected", entry.get("selected_cell_populations", []), entry.get("selected_regulons", [])),
        ]
        random_populations = entry.get("random_cell_population_sets", [])
        random_regulons = entry.get("random_regulon_sets", [])
        if len(random_populations) != n_random or len(random_regulons) != n_random:
            raise ValueError(f"Unexpected random-set count for {label}, fold {fold}.")
        raw.extend(
            ("random", f"random_{index + 1:02d}", random_populations[index], random_regulons[index])
            for index in range(n_random)
        )
        resolved: list[tuple[str, str, list[str], list[int], list[str]]] = []
        for kind, set_id, populations, regulons in raw:
            pop_names = [str(value) for value in populations]
            reg_names = [str(value) for value in regulons]
            indices = [name_to_index[name] for name in reg_names if name in name_to_index]
            if not pop_names or len(indices) != len(reg_names) or not indices:
                raise ValueError(f"Invalid joint set {set_id} for {label}, fold {fold}.")
            resolved.append((kind, str(set_id), pop_names, indices, reg_names))
        return resolved

    model.eval()
    records: List[dict] = []
    groups = np.asarray(data.groups, dtype=object).astype(str)
    labels = np.asarray(data.y, dtype=np.int64)
    conditions = [(0, 0), (1, 0), (0, 1), (1, 1)]
    for label_index, label in enumerate(label_names):
        candidates = resolve_candidates(str(label))
        for group in pd.unique(groups[labels == int(label_index)]):
            take = groups == str(group)
            x_group = np.asarray(data.x[take], dtype=np.float32)
            mask_group = np.asarray(data.mask[take], dtype=np.float32)
            types_group = np.asarray(data.celltypes[take], dtype=object)
            if not bool(np.all(labels[take] == int(label_index))):
                raise ValueError(f"Mixed labels in held-out crops for {group}.")
            for kind, set_id, populations, feature_indices, reg_names in candidates:
                variant_x = np.repeat(x_group[None, :, :, :], len(conditions), axis=0)
                variant_mask = np.repeat(mask_group[None, :, :], len(conditions), axis=0)
                population_mask = np.isin(types_group.astype(str), np.asarray(populations, dtype=object))
                for condition_index, (population_applied, regulon_applied) in enumerate(conditions):
                    if population_applied:
                        variant_mask[condition_index][population_mask] = 0.0
                    if regulon_applied:
                        variant_x[condition_index, :, :, feature_indices] = 0.0
                probs = predict_probs(
                    variant_x.reshape(-1, x_group.shape[1], x_group.shape[2]),
                    variant_mask.reshape(-1, mask_group.shape[1]),
                ).reshape(len(conditions), x_group.shape[0], -1).mean(axis=1)
                for condition_index, (population_applied, regulon_applied) in enumerate(conditions):
                    records.append(
                        {
                            "dataset": str(dataset_name), "fold": int(fold), "instance": str(group),
                            "true_label_index": int(label_index), "true_label": str(label),
                            "set_kind": kind, "set_id": set_id,
                            "cell_populations": ";".join(populations), "regulons": ";".join(reg_names),
                            "cell_population_applied": int(population_applied),
                            "regulon_set_applied": int(regulon_applied),
                            "n_test_crops": int(x_group.shape[0]),
                            "n_masked_crop_positions": int((population_mask & (mask_group > 0.0)).sum()),
                            "cell_branch_probability": float(probs[condition_index, int(label_index)]),
                        }
                    )
    frame = pd.DataFrame.from_records(records)
    root = Path(output_root) / str(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / f"fold_{int(fold)}_joint_cell_population_regulon_attenuation_long.csv.gz", index=False, compression="gzip")
    if not frame.empty:
        summary = (
            frame.groupby(
                ["dataset", "fold", "true_label_index", "true_label", "set_kind", "set_id", "cell_populations", "regulons", "cell_population_applied", "regulon_set_applied"],
                observed=True,
            )
            .agg(n_heldout_samples=("instance", "nunique"), mean_cell_branch_probability=("cell_branch_probability", "mean"))
            .reset_index()
        )
        summary.to_csv(root / f"fold_{int(fold)}_joint_cell_population_regulon_attenuation_summary.csv", index=False)


@torch.no_grad()
def write_heldout_cell_branch_masking_importance(
    *,
    model: nn.Module,
    data: CellBranchDatasetArrays,
    label_names: Sequence[str],
    dataset_name: str,
    fold: int,
    output_root: str,
    batch_size: int,
    max_cells_per_patient: int,
    regulon_names: Sequence[str] | None,
    device: torch.device,
) -> None:
    """Write held-out cell, cell-population, and regulon probability drops.

    For each held-out patient and candidate cell (or annotated cell population),
    all of its occurrences in the fixed test crops are masked simultaneously.
    The score is the resulting drop in the true-class *cell-branch* probability,
    after the usual mean aggregation across test crops.  It is therefore an
    attribution, not a pooling coefficient or a self-attention weight. For
    each regulon, its standardized cell-level activity is set to zero across
    the fixed test crops before the same replay.
    """
    if not str(output_root):
        return
    if data.x.ndim != 3 or data.cell_ids is None or data.celltypes is None:
        raise ValueError("Cell masking importance requires 3D crops with cell-ID and cell-type provenance.")
    if data.cell_ids.shape != data.mask.shape or data.celltypes.shape != data.mask.shape:
        raise ValueError("Cell XAI provenance must align with the crop mask.")
    if regulon_names is not None and len(regulon_names) != data.x.shape[-1]:
        raise ValueError("Regulon-name count does not match the cell-branch feature dimension.")

    def predict_probs(x_input: np.ndarray, mask_input: np.ndarray) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for start in range(0, x_input.shape[0], max(1, int(batch_size))):
            stop = min(start + max(1, int(batch_size)), x_input.shape[0])
            x = torch.as_tensor(x_input[start:stop], dtype=torch.float32, device=device)
            mask = torch.as_tensor(mask_input[start:stop], dtype=torch.float32, device=device)
            chunks.append(torch.softmax(model(x, mask), dim=1).cpu().numpy())
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def score_candidates(
        *,
        x_group: np.ndarray,
        mask_group: np.ndarray,
        candidate_values: np.ndarray,
        candidate_kind: str,
        group: str,
        label_idx: int,
        base_probability: float,
    ) -> List[dict]:
        valid = mask_group > 0.0
        candidates = pd.unique(candidate_values[valid].astype(str))
        candidates = np.asarray(sorted(str(value) for value in candidates if str(value)), dtype=object)
        if candidate_kind == "cell" and int(max_cells_per_patient) > 0 and candidates.shape[0] > int(max_cells_per_patient):
            # Deterministic coverage limit for exceptionally large patients.
            keep = np.linspace(0, candidates.shape[0] - 1, num=int(max_cells_per_patient), dtype=np.int64)
            candidates = candidates[keep]
        rows: List[dict] = []
        candidate_batch = max(1, int(batch_size) // max(1, x_group.shape[0]))
        for start in range(0, candidates.shape[0], candidate_batch):
            current = candidates[start : start + candidate_batch]
            n_current = current.shape[0]
            x_variant = np.repeat(x_group[None, :, :, :], n_current, axis=0)
            mask_variant = np.repeat(mask_group[None, :, :], n_current, axis=0)
            for idx, candidate in enumerate(current.tolist()):
                mask_variant[idx][candidate_values.astype(str) == str(candidate)] = 0.0
            masked_probs = predict_probs(
                x_variant.reshape(-1, x_group.shape[1], x_group.shape[2]),
                mask_variant.reshape(-1, mask_group.shape[1]),
            ).reshape(n_current, x_group.shape[0], -1).mean(axis=1)
            for idx, candidate in enumerate(current.tolist()):
                candidate_mask = (candidate_values.astype(str) == str(candidate)) & valid
                rows.append(
                    {
                        "dataset": str(dataset_name),
                        "fold": int(fold),
                        "instance": str(group),
                        "true_label_index": int(label_idx),
                        "true_label": str(label_names[int(label_idx)]),
                        "level": str(candidate_kind),
                        "element": str(candidate),
                        "n_masked_crop_positions": int(candidate_mask.sum()),
                        "n_test_crops": int(x_group.shape[0]),
                        "baseline_probability": float(base_probability),
                        "masked_probability": float(masked_probs[idx, int(label_idx)]),
                        "probability_drop": float(base_probability - masked_probs[idx, int(label_idx)]),
                    }
                )
        return rows

    def score_regulons(
        *,
        x_group: np.ndarray,
        mask_group: np.ndarray,
        group: str,
        label_idx: int,
        base_probability: float,
    ) -> List[dict]:
        if not regulon_names:
            return []
        rows: List[dict] = []
        candidate_batch = max(1, int(batch_size) // max(1, x_group.shape[0]))
        for start in range(0, len(regulon_names), candidate_batch):
            feature_idx = np.arange(start, min(start + candidate_batch, len(regulon_names)), dtype=np.int64)
            x_variant = np.repeat(x_group[None, :, :, :], feature_idx.shape[0], axis=0)
            for out_idx, idx in enumerate(feature_idx.tolist()):
                x_variant[out_idx, :, :, idx] = 0.0
            masked_probs = predict_probs(
                x_variant.reshape(-1, x_group.shape[1], x_group.shape[2]),
                np.repeat(mask_group[None, :, :], feature_idx.shape[0], axis=0).reshape(-1, mask_group.shape[1]),
            ).reshape(feature_idx.shape[0], x_group.shape[0], -1).mean(axis=1)
            for out_idx, idx in enumerate(feature_idx.tolist()):
                rows.append(
                    {
                        "dataset": str(dataset_name),
                        "fold": int(fold),
                        "instance": str(group),
                        "true_label_index": int(label_idx),
                        "true_label": str(label_names[int(label_idx)]),
                        "level": "regulon",
                        "element": str(regulon_names[idx]),
                        "n_masked_crop_positions": int(mask_group.sum()),
                        "n_test_crops": int(x_group.shape[0]),
                        "baseline_probability": float(base_probability),
                        "masked_probability": float(masked_probs[out_idx, int(label_idx)]),
                        "probability_drop": float(base_probability - masked_probs[out_idx, int(label_idx)]),
                    }
                )
        return rows

    model.eval()
    records: List[dict] = []
    groups = np.asarray(data.groups, dtype=object).astype(str)
    for group in pd.unique(groups):
        take = groups == str(group)
        x_group = np.asarray(data.x[take], dtype=np.float32)
        mask_group = np.asarray(data.mask[take], dtype=np.float32)
        ids_group = np.asarray(data.cell_ids[take], dtype=object)
        celltypes_group = np.asarray(data.celltypes[take], dtype=object)
        labels = np.unique(np.asarray(data.y[take], dtype=np.int64))
        if labels.shape[0] != 1:
            raise ValueError(f"Mixed labels in held-out cell crops for {group}.")
        label_idx = int(labels[0])
        base_probs = predict_probs(x_group, mask_group).mean(axis=0)
        base_probability = float(base_probs[label_idx])
        records.extend(
            score_candidates(
                x_group=x_group,
                mask_group=mask_group,
                candidate_values=ids_group,
                candidate_kind="cell",
                group=str(group),
                label_idx=label_idx,
                base_probability=base_probability,
            )
        )
        records.extend(
            score_regulons(
                x_group=x_group,
                mask_group=mask_group,
                group=str(group),
                label_idx=label_idx,
                base_probability=base_probability,
            )
        )
        records.extend(
            score_candidates(
                x_group=x_group,
                mask_group=mask_group,
                candidate_values=celltypes_group,
                candidate_kind="cell_population",
                group=str(group),
                label_idx=label_idx,
                base_probability=base_probability,
            )
        )

    frame = pd.DataFrame.from_records(records)
    root = Path(output_root) / str(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / f"fold_{int(fold)}_cell_masking_importance_long.csv.gz", index=False, compression="gzip")
    if not frame.empty:
        summary = (
            frame.groupby(["dataset", "fold", "true_label_index", "true_label", "level", "element"], observed=True)
            .agg(
                n_heldout_samples=("instance", "nunique"),
                mean_probability_drop=("probability_drop", "mean"),
                sd_probability_drop=("probability_drop", "std"),
            )
            .reset_index()
        )
        summary.to_csv(root / f"fold_{int(fold)}_cell_masking_importance_summary.csv", index=False)
