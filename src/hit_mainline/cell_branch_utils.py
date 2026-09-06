from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from hit_mainline.config import CellBranchDatasetArrays
from hit_mainline.io_utils import majority_vote


def allocate_stratified_crop_counts(
    counts: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    crop_size = int(max(1, crop_size))
    alloc = np.zeros_like(counts, dtype=np.int64)
    present = np.flatnonzero(counts > 0)
    if present.size == 0:
        return alloc

    if crop_size >= present.size:
        alloc[present] = 1
        remaining = crop_size - int(present.size)
        if remaining > 0:
            probs = counts[present].astype(np.float64)
            probs = probs / probs.sum()
            alloc[present] += rng.multinomial(remaining, probs).astype(np.int64, copy=False)
        return alloc

    probs = counts[present].astype(np.float64)
    probs = probs / probs.sum()
    chosen = rng.choice(present, size=crop_size, replace=False, p=probs)
    alloc[chosen] = 1
    return alloc


def sample_rows_with_optional_replacement(
    rows: np.ndarray,
    take: int,
    rng: np.random.Generator,
) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    take = int(max(0, take))
    if take == 0:
        return np.zeros((0,), dtype=np.int64)
    if rows.shape[0] == 0:
        raise RuntimeError("Cannot sample rows from an empty pool.")
    replace = rows.shape[0] < take
    return rng.choice(rows, size=take, replace=replace).astype(np.int64, copy=False)


def sample_cell_branch_crop_rows(
    patient_rows: np.ndarray,
    patient_celltypes: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
    sampling_mode: str,
    hybrid_stratified_frac: float = 0.5,
) -> np.ndarray:
    crop_size = int(max(1, crop_size))
    patient_rows = np.asarray(patient_rows, dtype=np.int64)
    if patient_rows.shape[0] == 0:
        raise RuntimeError("Cannot sample a cell branch crop from an empty patient.")

    if sampling_mode == "uniform":
        return sample_rows_with_optional_replacement(patient_rows, crop_size, rng)

    if sampling_mode == "hybrid":
        stratified_frac = float(np.clip(hybrid_stratified_frac, 0.0, 1.0))
        stratified_take = int(round(crop_size * stratified_frac))
        stratified_take = min(crop_size, max(0, stratified_take))
        uniform_take = int(crop_size - stratified_take)
        sampled_parts: List[np.ndarray] = []
        if stratified_take > 0:
            sampled_parts.append(
                sample_cell_branch_crop_rows(
                    patient_rows=patient_rows,
                    patient_celltypes=patient_celltypes,
                    crop_size=stratified_take,
                    rng=rng,
                    sampling_mode="celltype_stratified",
                    hybrid_stratified_frac=1.0,
                )
            )
        if uniform_take > 0:
            sampled_parts.append(sample_rows_with_optional_replacement(patient_rows, uniform_take, rng))
        sampled = np.concatenate(sampled_parts, axis=0)
        rng.shuffle(sampled)
        if sampled.shape[0] != crop_size:
            raise RuntimeError(
                f"Cell branch hybrid crop size mismatch: expected {crop_size}, got {sampled.shape[0]}."
            )
        return sampled

    if sampling_mode != "celltype_stratified":
        raise ValueError(f"Unsupported cell branch sampling mode: {sampling_mode}")

    unique_ct, inv = np.unique(patient_celltypes.astype(object), return_inverse=True)
    ct_counts = np.bincount(inv, minlength=unique_ct.shape[0]).astype(np.int64, copy=False)
    alloc = allocate_stratified_crop_counts(ct_counts, crop_size, rng)
    sampled_parts: List[np.ndarray] = []
    for ct_idx, ct_take in enumerate(alloc.tolist()):
        if ct_take <= 0:
            continue
        ct_rows = patient_rows[inv == ct_idx]
        sampled_parts.append(sample_rows_with_optional_replacement(ct_rows, int(ct_take), rng))
    if not sampled_parts:
        return sample_rows_with_optional_replacement(patient_rows, crop_size, rng)

    sampled = np.concatenate(sampled_parts, axis=0)
    rng.shuffle(sampled)
    if sampled.shape[0] != crop_size:
        raise RuntimeError(
            f"Cell branch crop size mismatch: expected {crop_size}, got {sampled.shape[0]}."
        )
    return sampled


def build_cell_branch_dataset(
    cell_features: np.ndarray,
    cell_meta: pd.DataFrame,
    label_to_idx: Dict[str, int],
    crop_size: int,
    num_crops: int,
    sampling_mode: str,
    hybrid_stratified_frac: float,
    seed: int,
) -> CellBranchDatasetArrays:
    crop_size = int(max(1, crop_size))
    num_crops = int(max(1, num_crops))
    rng = np.random.default_rng(seed)
    patient_to_rows = cell_meta.groupby("instance", observed=True).indices
    patient_label = cell_meta.groupby("instance", observed=True)["label"].agg(majority_vote)
    celltypes = cell_meta["celltype"].astype(str).to_numpy(dtype=object, copy=False)

    total_crops = len(patient_to_rows) * num_crops
    x = np.zeros((total_crops, crop_size, cell_features.shape[1]), dtype=np.float32)
    mask = np.ones((total_crops, crop_size), dtype=np.float32)
    y = np.zeros((total_crops,), dtype=np.int64)
    groups = np.empty((total_crops,), dtype=object)
    source_cell_ids = (
        cell_meta["cell_id"].astype(str).to_numpy(dtype=object, copy=False)
        if "cell_id" in cell_meta.columns
        else np.asarray([f"row_{idx}" for idx in range(cell_meta.shape[0])], dtype=object)
    )
    crop_cell_ids = np.empty((total_crops, crop_size), dtype=object)
    crop_celltypes = np.empty((total_crops, crop_size), dtype=object)

    out_idx = 0
    for patient in sorted(patient_to_rows):
        rows = np.asarray(patient_to_rows[patient], dtype=np.int64)
        patient_celltypes = celltypes[rows]
        label_idx = int(label_to_idx[str(patient_label.loc[patient])])
        for _crop_idx in range(num_crops):
            sampled_rows = sample_cell_branch_crop_rows(
                patient_rows=rows,
                patient_celltypes=patient_celltypes,
                crop_size=crop_size,
                rng=rng,
                sampling_mode=sampling_mode,
                hybrid_stratified_frac=hybrid_stratified_frac,
            )
            x[out_idx, :, :] = cell_features[sampled_rows, :]
            crop_cell_ids[out_idx, :] = source_cell_ids[sampled_rows]
            crop_celltypes[out_idx, :] = celltypes[sampled_rows]
            y[out_idx] = label_idx
            groups[out_idx] = str(patient)
            out_idx += 1

    return CellBranchDatasetArrays(
        x=x,
        mask=mask,
        y=y,
        groups=groups,
        cell_ids=crop_cell_ids,
        celltypes=crop_celltypes,
    )


def subset_cell_branch_dataset_by_groups(
    data: CellBranchDatasetArrays | None,
    allowed_groups: Sequence[str] | np.ndarray | None,
) -> CellBranchDatasetArrays | None:
    if data is None or allowed_groups is None:
        return data
    allow = set(map(str, np.asarray(allowed_groups, dtype=object).tolist()))
    keep = np.asarray([str(g) in allow for g in data.groups.astype(object)], dtype=bool)
    if not bool(keep.any()):
        return None
    return CellBranchDatasetArrays(
        x=data.x[keep],
        mask=data.mask[keep],
        y=data.y[keep],
        groups=data.groups[keep],
        cell_ids=(data.cell_ids[keep] if data.cell_ids is not None else None),
        celltypes=(data.celltypes[keep] if data.celltypes is not None else None),
    )


def group_cell_branch_dataset_by_patient(
    data: CellBranchDatasetArrays | None,
) -> CellBranchDatasetArrays | None:
    if data is None:
        return None
    if data.x.shape[0] == 0:
        return data

    groups = np.asarray(data.groups, dtype=object)
    group_order = pd.unique(groups.astype(str))
    x_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []
    y_parts: List[int] = []
    out_groups: List[str] = []
    cell_id_parts: List[np.ndarray] = []
    celltype_parts: List[np.ndarray] = []
    n_crops_expected: int | None = None

    for group in group_order.tolist():
        keep = groups.astype(str) == str(group)
        if not bool(np.any(keep)):
            continue
        x_group = data.x[keep]
        mask_group = data.mask[keep]
        y_group = np.asarray(data.y[keep], dtype=np.int64)
        if x_group.shape[0] == 0:
            continue
        if n_crops_expected is None:
            n_crops_expected = int(x_group.shape[0])
        elif int(x_group.shape[0]) != int(n_crops_expected):
            raise RuntimeError(
                "Cell branch bag training expects each patient to have the same number of crops. "
                f"Observed {x_group.shape[0]} vs expected {n_crops_expected} for patient {group}."
            )
        if len(np.unique(y_group)) != 1:
            raise RuntimeError(f"Cell branch bag training saw mixed labels within patient {group}.")
        x_parts.append(x_group)
        mask_parts.append(mask_group)
        y_parts.append(int(y_group[0]))
        out_groups.append(str(group))
        if data.cell_ids is not None:
            cell_id_parts.append(data.cell_ids[keep])
        if data.celltypes is not None:
            celltype_parts.append(data.celltypes[keep])

    if not x_parts:
        return None

    return CellBranchDatasetArrays(
        x=np.stack(x_parts, axis=0).astype(np.float32, copy=False),
        mask=np.stack(mask_parts, axis=0).astype(np.float32, copy=False),
        y=np.asarray(y_parts, dtype=np.int64),
        groups=np.asarray(out_groups, dtype=object),
        cell_ids=(np.stack(cell_id_parts, axis=0) if cell_id_parts else None),
        celltypes=(np.stack(celltype_parts, axis=0) if celltype_parts else None),
    )


def align_grouped_prediction_matrices(
    probs_a: np.ndarray,
    y_a: np.ndarray,
    groups_a: np.ndarray,
    probs_b: np.ndarray,
    y_b: np.ndarray,
    groups_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups_a = np.asarray(groups_a, dtype=object)
    groups_b = np.asarray(groups_b, dtype=object)
    if groups_a.shape[0] != probs_a.shape[0] or groups_b.shape[0] != probs_b.shape[0]:
        raise ValueError("Group arrays must align with prediction matrices.")

    order_a = [str(g) for g in groups_a.tolist()]
    set_a = set(order_a)
    set_b = set(map(str, groups_b.tolist()))
    if set_a != set_b:
        missing_a = sorted(set_a - set_b)
        missing_b = sorted(set_b - set_a)
        raise RuntimeError(
            "Grouped predictions did not cover the same patients. "
            f"Only in A: {missing_a[:5]}; only in B: {missing_b[:5]}"
        )
    lookup_b = {str(g): i for i, g in enumerate(groups_b.tolist())}
    idx_b = np.asarray([lookup_b[g] for g in order_a], dtype=np.int64)
    y_b_aligned = y_b[idx_b]
    if not np.array_equal(y_a.astype(np.int64), y_b_aligned.astype(np.int64)):
        raise RuntimeError("Grouped prediction labels did not align across branches.")
    return y_a.astype(np.int64), probs_a, probs_b[idx_b], np.asarray(order_a, dtype=object)


def build_patient_tensors(
    score_df: pd.DataFrame,
    score_meta: pd.DataFrame,
    patient_order: Sequence[str],
    celltype_order: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_patients = len(patient_order)
    n_celltypes = len(celltype_order)
    n_feat = score_df.shape[1]

    x = np.zeros((n_patients, n_celltypes, n_feat), dtype=np.float32)
    mask = np.zeros((n_patients, n_celltypes), dtype=np.float32)
    composition = np.zeros((n_patients, n_celltypes), dtype=np.float32)

    p_to_i = {p: i for i, p in enumerate(patient_order)}
    c_to_i = {c: i for i, c in enumerate(celltype_order)}
    values = score_df.to_numpy(dtype=np.float32)
    fractions = score_meta["cell_fraction"].to_numpy(dtype=np.float32)

    for row_idx, (patient, celltype) in enumerate(zip(score_meta["instance"].values, score_meta["celltype"].values)):
        pi = p_to_i.get(str(patient))
        ci = c_to_i.get(str(celltype))
        if pi is None or ci is None:
            continue
        x[pi, ci, :] = values[row_idx]
        mask[pi, ci] = 1.0
        composition[pi, ci] = fractions[row_idx]

    return x, mask, composition


def build_global_cell_token_meta(
    cell_df: pd.DataFrame,
    token_name: str,
) -> pd.DataFrame:
    work_df = cell_df.copy()
    work_df["celltype"] = str(token_name)
    return work_df


def build_single_token_patient_matrix(
    score_df: pd.DataFrame,
    score_meta: pd.DataFrame,
    patient_order: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    n_patients = len(patient_order)
    n_feat = score_df.shape[1]

    x = np.zeros((n_patients, n_feat), dtype=np.float32)
    mask = np.zeros((n_patients,), dtype=np.float32)

    p_to_i = {p: i for i, p in enumerate(patient_order)}
    values = score_df.to_numpy(dtype=np.float32)
    for row_idx, patient in enumerate(score_meta["instance"].values):
        pi = p_to_i.get(str(patient))
        if pi is None:
            continue
        x[pi, :] = values[row_idx]
        mask[pi] = 1.0

    return x, mask


class PatientTensorDataset(Dataset):
    def __init__(
        self,
        x: np.ndarray,
        mask: np.ndarray,
        y: np.ndarray,
        composition: np.ndarray | None = None,
        global_x: np.ndarray | None = None,
        global_mask: np.ndarray | None = None,
    ):
        self.x = torch.from_numpy(x)
        self.mask = torch.from_numpy(mask)
        if y.ndim == 1:
            self.y = torch.from_numpy(y.astype(np.int64))
        else:
            self.y = torch.from_numpy(y.astype(np.float32))
        self.composition = (
            torch.from_numpy(composition.astype(np.float32))
            if composition is not None
            else torch.zeros((x.shape[0], 0), dtype=torch.float32)
        )
        self.global_x = (
            torch.from_numpy(global_x.astype(np.float32))
            if global_x is not None
            else torch.zeros((x.shape[0], 0), dtype=torch.float32)
        )
        self.global_mask = (
            torch.from_numpy(global_mask.astype(np.float32))
            if global_mask is not None
            else torch.zeros((x.shape[0],), dtype=torch.float32)
        )

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return (
            self.x[idx],
            self.mask[idx],
            self.composition[idx],
            self.global_x[idx],
            self.global_mask[idx],
            self.y[idx],
        )
