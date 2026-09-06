from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def build_label_aware_permutation(y: torch.Tensor, pairing: str) -> torch.Tensor:
    if pairing == "any":
        return torch.randperm(y.shape[0], device=y.device)
    if pairing != "same_label":
        raise ValueError(f"Unsupported patient_mixup_pairing: {pairing}")

    perm = torch.arange(y.shape[0], device=y.device)
    for cls in torch.unique(y):
        idx = torch.nonzero(y == cls, as_tuple=False).squeeze(1)
        if idx.numel() <= 1:
            continue
        perm[idx] = idx[torch.randperm(idx.numel(), device=y.device)]
    return perm


def mix_patient_token_tensors(
    x: torch.Tensor,
    mask: torch.Tensor,
    composition: torch.Tensor,
    y_soft: torch.Tensor,
    perm: torch.Tensor,
    lam: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lam_x = lam.view(-1, 1, 1)
    lam_comp = lam.view(-1, 1)
    lam_y = lam.view(-1, 1)

    x_peer = x[perm]
    mask_peer = mask[perm]
    composition_peer = composition[perm]
    y_peer = y_soft[perm]

    self_valid = mask > 0.0
    peer_valid = mask_peer > 0.0
    both_valid = self_valid & peer_valid
    only_self = self_valid & (~peer_valid)
    only_peer = peer_valid & (~self_valid)

    mixed_x = torch.zeros_like(x)
    mixed_x = mixed_x + both_valid.unsqueeze(-1) * (lam_x * x + (1.0 - lam_x) * x_peer)
    mixed_x = mixed_x + only_self.unsqueeze(-1) * x
    mixed_x = mixed_x + only_peer.unsqueeze(-1) * x_peer
    mixed_mask = torch.maximum(mask, mask_peer)
    mixed_composition = lam_comp * composition + (1.0 - lam_comp) * composition_peer
    mixed_y = lam_y * y_soft + (1.0 - lam_y) * y_peer
    return mixed_x, mixed_mask, mixed_composition, mixed_y


def mix_single_token_vectors(
    x: torch.Tensor,
    mask: torch.Tensor,
    perm: torch.Tensor,
    lam: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lam_x = lam.view(-1, 1)
    x_peer = x[perm]
    mask_peer = mask[perm]

    self_valid = mask > 0.0
    peer_valid = mask_peer > 0.0
    both_valid = self_valid & peer_valid
    only_self = self_valid & (~peer_valid)
    only_peer = peer_valid & (~self_valid)

    mixed_x = torch.zeros_like(x)
    mixed_x = mixed_x + both_valid.unsqueeze(1) * (lam_x * x + (1.0 - lam_x) * x_peer)
    mixed_x = mixed_x + only_self.unsqueeze(1) * x
    mixed_x = mixed_x + only_peer.unsqueeze(1) * x_peer
    mixed_mask = torch.maximum(mask, mask_peer)
    return mixed_x, mixed_mask


def apply_patient_token_mixup(
    x: torch.Tensor,
    mask: torch.Tensor,
    composition: torch.Tensor,
    global_x: torch.Tensor | None,
    global_mask: torch.Tensor | None,
    y: torch.Tensor,
    n_classes: int,
    alpha: float,
    pairing: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    if y.ndim == 2:
        target = y.to(dtype=x.dtype)
        label_ids = torch.argmax(y, dim=1).to(dtype=torch.long)
    else:
        label_ids = y.to(dtype=torch.long)
        target = F.one_hot(label_ids, num_classes=n_classes).to(dtype=x.dtype)

    if alpha <= 0.0 or x.shape[0] < 2:
        return x, mask, composition, global_x, global_mask, target

    perm = build_label_aware_permutation(label_ids, pairing)
    if torch.equal(perm, torch.arange(label_ids.shape[0], device=label_ids.device)):
        return x, mask, composition, global_x, global_mask, target

    beta = torch.distributions.Beta(float(alpha), float(alpha))
    lam = beta.sample((x.shape[0],)).to(device=x.device, dtype=x.dtype)
    mixed_x, mixed_mask, mixed_composition, mixed_y = mix_patient_token_tensors(
        x=x,
        mask=mask,
        composition=composition,
        y_soft=target,
        perm=perm,
        lam=lam,
    )
    mixed_global_x = global_x
    mixed_global_mask = global_mask
    if global_x is not None and global_mask is not None and global_x.shape[1] > 0:
        mixed_global_x, mixed_global_mask = mix_single_token_vectors(
            x=global_x,
            mask=global_mask,
            perm=perm,
            lam=lam,
        )
    return mixed_x, mixed_mask, mixed_composition, mixed_global_x, mixed_global_mask, mixed_y


def generate_patient_token_mixup_augmented_samples(
    x: np.ndarray,
    mask: np.ndarray,
    composition: np.ndarray,
    global_x: np.ndarray | None,
    global_mask: np.ndarray | None,
    y: np.ndarray,
    n_classes: int,
    alpha: float,
    pairing: str,
    n_augmented: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    if alpha <= 0.0 or n_augmented <= 0 or x.shape[0] < 2:
        return (
            np.zeros((0, *x.shape[1:]), dtype=np.float32),
            np.zeros((0, *mask.shape[1:]), dtype=np.float32),
            np.zeros((0, *composition.shape[1:]), dtype=np.float32),
            np.zeros((0, n_classes), dtype=np.float32),
            (np.zeros((0, *global_x.shape[1:]), dtype=np.float32) if global_x is not None else None),
            (np.zeros((0, *global_mask.shape[1:]), dtype=np.float32) if global_mask is not None else None),
        )

    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.int64)
    base_idx = rng.integers(0, x.shape[0], size=int(n_augmented), endpoint=False)
    if pairing == "same_label":
        label_to_idx = {int(lbl): np.where(y == int(lbl))[0] for lbl in np.unique(y)}
        peer_idx = []
        for idx in base_idx:
            candidates = label_to_idx[int(y[idx])]
            if candidates.shape[0] <= 1:
                peer_idx.append(int(idx))
                continue
            sampled = int(rng.choice(candidates))
            if sampled == int(idx):
                others = candidates[candidates != int(idx)]
                sampled = int(rng.choice(others)) if others.shape[0] > 0 else int(idx)
            peer_idx.append(sampled)
        peer_idx = np.asarray(peer_idx, dtype=np.int64)
    elif pairing == "any":
        peer_idx = rng.integers(0, x.shape[0], size=int(n_augmented), endpoint=False)
    else:
        raise ValueError(f"Unsupported patient_mixup_pairing: {pairing}")

    same_mask = peer_idx == base_idx
    if bool(np.all(same_mask)):
        return (
            np.zeros((0, *x.shape[1:]), dtype=np.float32),
            np.zeros((0, *mask.shape[1:]), dtype=np.float32),
            np.zeros((0, *composition.shape[1:]), dtype=np.float32),
            np.zeros((0, n_classes), dtype=np.float32),
            (np.zeros((0, *global_x.shape[1:]), dtype=np.float32) if global_x is not None else None),
            (np.zeros((0, *global_mask.shape[1:]), dtype=np.float32) if global_mask is not None else None),
        )

    base_idx = base_idx[~same_mask]
    peer_idx = peer_idx[~same_mask]
    if base_idx.size == 0:
        return (
            np.zeros((0, *x.shape[1:]), dtype=np.float32),
            np.zeros((0, *mask.shape[1:]), dtype=np.float32),
            np.zeros((0, *composition.shape[1:]), dtype=np.float32),
            np.zeros((0, n_classes), dtype=np.float32),
            (np.zeros((0, *global_x.shape[1:]), dtype=np.float32) if global_x is not None else None),
            (np.zeros((0, *global_mask.shape[1:]), dtype=np.float32) if global_mask is not None else None),
        )

    beta = rng.beta(float(alpha), float(alpha), size=base_idx.shape[0]).astype(np.float32)
    lam_t = torch.from_numpy(beta.astype(np.float32))
    lam_x = lam_t.view(-1, 1, 1)
    lam_comp = lam_t.view(-1, 1)
    lam_y = lam_t.view(-1, 1)

    x_base = torch.from_numpy(np.asarray(x[base_idx], dtype=np.float32))
    x_peer = torch.from_numpy(np.asarray(x[peer_idx], dtype=np.float32))
    mask_base = torch.from_numpy(np.asarray(mask[base_idx], dtype=np.float32))
    mask_peer = torch.from_numpy(np.asarray(mask[peer_idx], dtype=np.float32))
    comp_base = torch.from_numpy(np.asarray(composition[base_idx], dtype=np.float32))
    comp_peer = torch.from_numpy(np.asarray(composition[peer_idx], dtype=np.float32))
    y_base = torch.from_numpy(np.eye(n_classes, dtype=np.float32)[y[base_idx]])
    y_peer = torch.from_numpy(np.eye(n_classes, dtype=np.float32)[y[peer_idx]])

    self_valid = mask_base > 0.0
    peer_valid = mask_peer > 0.0
    both_valid = self_valid & peer_valid
    only_self = self_valid & (~peer_valid)
    only_peer = peer_valid & (~self_valid)

    mixed_x = torch.zeros_like(x_base)
    mixed_x = mixed_x + both_valid.unsqueeze(-1) * (lam_x * x_base + (1.0 - lam_x) * x_peer)
    mixed_x = mixed_x + only_self.unsqueeze(-1) * x_base
    mixed_x = mixed_x + only_peer.unsqueeze(-1) * x_peer
    mixed_mask = torch.maximum(mask_base, mask_peer)
    mixed_comp = lam_comp * comp_base + (1.0 - lam_comp) * comp_peer
    mixed_y = lam_y * y_base + (1.0 - lam_y) * y_peer
    mixed_global_x = None
    mixed_global_mask = None
    if global_x is not None and global_mask is not None and global_x.shape[1] > 0:
        g_base = torch.from_numpy(np.asarray(global_x[base_idx], dtype=np.float32))
        g_peer = torch.from_numpy(np.asarray(global_x[peer_idx], dtype=np.float32))
        gm_base = torch.from_numpy(np.asarray(global_mask[base_idx], dtype=np.float32))
        gm_peer = torch.from_numpy(np.asarray(global_mask[peer_idx], dtype=np.float32))
        both_valid_g = (gm_base > 0.0) & (gm_peer > 0.0)
        only_self_g = (gm_base > 0.0) & ~(gm_peer > 0.0)
        only_peer_g = (gm_peer > 0.0) & ~(gm_base > 0.0)
        mixed_global_x = torch.zeros_like(g_base)
        mixed_global_x = mixed_global_x + both_valid_g.unsqueeze(1) * (lam_comp * g_base + (1.0 - lam_comp) * g_peer)
        mixed_global_x = mixed_global_x + only_self_g.unsqueeze(1) * g_base
        mixed_global_x = mixed_global_x + only_peer_g.unsqueeze(1) * g_peer
        mixed_global_mask = torch.maximum(gm_base, gm_peer)
    return (
        mixed_x.numpy().astype(np.float32, copy=False),
        mixed_mask.numpy().astype(np.float32, copy=False),
        mixed_comp.numpy().astype(np.float32, copy=False),
        mixed_y.numpy().astype(np.float32, copy=False),
        (mixed_global_x.numpy().astype(np.float32, copy=False) if mixed_global_x is not None else None),
        (mixed_global_mask.numpy().astype(np.float32, copy=False) if mixed_global_mask is not None else None),
    )


def sample_masked_cell_positions(valid_idx: torch.Tensor, take: int) -> torch.Tensor:
    take = int(max(0, take))
    if take == 0:
        return valid_idx[:0]
    if valid_idx.numel() == 0:
        raise RuntimeError("Cannot sample masked cell positions from an empty set.")
    if valid_idx.numel() >= take:
        return valid_idx[torch.randperm(valid_idx.numel(), device=valid_idx.device)[:take]]
    return valid_idx[torch.randint(valid_idx.numel(), (take,), device=valid_idx.device)]


def apply_cell_branch_crop_mixup(
    x: torch.Tensor,
    mask: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    alpha: float,
    pairing: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if y.ndim == 2:
        target = y.to(dtype=x.dtype)
        label_ids = torch.argmax(y, dim=1).to(dtype=torch.long)
    else:
        label_ids = y.to(dtype=torch.long)
        target = F.one_hot(label_ids, num_classes=n_classes).to(dtype=x.dtype)

    if alpha <= 0.0 or x.shape[0] < 2:
        return x, mask, target

    perm = build_label_aware_permutation(label_ids, pairing)
    if torch.equal(perm, torch.arange(label_ids.shape[0], device=label_ids.device)):
        return x, mask, target

    beta = torch.distributions.Beta(float(alpha), float(alpha))
    lam = beta.sample((x.shape[0],)).to(device=x.device, dtype=x.dtype)

    mixed_x = torch.zeros_like(x)
    mixed_mask = torch.zeros_like(mask)
    crop_size = int(x.shape[1])
    for row_idx in range(x.shape[0]):
        peer_idx = int(perm[row_idx].item())
        self_valid = torch.nonzero(mask[row_idx] > 0.0, as_tuple=False).squeeze(1)
        peer_valid = torch.nonzero(mask[peer_idx] > 0.0, as_tuple=False).squeeze(1)
        if self_valid.numel() == 0 and peer_valid.numel() == 0:
            continue
        if self_valid.numel() == 0:
            take_self = 0
            take_peer = crop_size
        elif peer_valid.numel() == 0:
            take_self = crop_size
            take_peer = 0
        else:
            take_self = int(round(float(lam[row_idx].item()) * crop_size))
            take_self = max(1, min(crop_size - 1, take_self))
            take_peer = crop_size - take_self

        chunks: List[torch.Tensor] = []
        if take_self > 0:
            self_sel = sample_masked_cell_positions(self_valid, take_self)
            chunks.append(x[row_idx, self_sel, :])
        if take_peer > 0:
            peer_sel = sample_masked_cell_positions(peer_valid, take_peer)
            chunks.append(x[peer_idx, peer_sel, :])
        mixed_cells = torch.cat(chunks, dim=0)
        if mixed_cells.shape[0] != crop_size:
            raise RuntimeError(
                f"Cell branch crop mixup produced {mixed_cells.shape[0]} cells for crop_size={crop_size}."
            )
        order = torch.randperm(mixed_cells.shape[0], device=mixed_cells.device)
        mixed_x[row_idx] = mixed_cells[order]
        mixed_mask[row_idx, :mixed_cells.shape[0]] = 1.0

    lam_y = lam.view(-1, 1)
    mixed_y = lam_y * target + (1.0 - lam_y) * target[perm]
    return mixed_x, mixed_mask, mixed_y


def classification_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor | None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    if target.dtype in (torch.int32, torch.int64, torch.long) and target.ndim == 1:
        return F.cross_entropy(
            logits,
            target,
            weight=class_weights,
            label_smoothing=float(max(0.0, label_smoothing)),
        )

    target = target.to(dtype=logits.dtype)
    log_probs = F.log_softmax(logits, dim=1)
    if class_weights is not None:
        weighted_target = target * class_weights.unsqueeze(0)
        weighted_target = weighted_target / weighted_target.sum(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        weighted_target = target
    return -(weighted_target * log_probs).sum(dim=1).mean()


def build_token_dropout_view(
    x: torch.Tensor,
    mask: torch.Tensor,
    composition: torch.Tensor,
    keep_prob: float,
    min_keep_tokens: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keep_prob = float(np.clip(keep_prob, 0.0, 1.0))
    min_keep_tokens = int(max(1, min_keep_tokens))
    if keep_prob >= 0.999:
        return x, mask, composition

    valid = mask > 0.0
    keep = valid & (torch.rand_like(mask) < keep_prob)

    for i in range(keep.shape[0]):
        valid_idx = torch.nonzero(valid[i], as_tuple=False).squeeze(1)
        if valid_idx.numel() == 0:
            continue
        if keep[i].sum().item() >= min_keep_tokens:
            continue
        n_keep = min(int(valid_idx.numel()), min_keep_tokens)
        perm = torch.randperm(valid_idx.numel(), device=valid_idx.device)[:n_keep]
        keep_idx = valid_idx[perm]
        keep[i, keep_idx] = True

    keep_f = keep.to(dtype=x.dtype)
    x_view = x * keep_f.unsqueeze(-1)
    mask_view = keep.to(dtype=mask.dtype)

    if composition.ndim == 2 and composition.shape[1] == mask.shape[1]:
        comp_view = composition * keep_f
        comp_sum = comp_view.sum(dim=1, keepdim=True)
        comp_view = torch.where(
            comp_sum > 1e-8,
            comp_view / comp_sum.clamp_min(1e-8),
            composition,
        )
    else:
        comp_view = composition
    return x_view, mask_view, comp_view


def prediction_consistency_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    mode = str(mode)
    if mode == "mse":
        probs_a = torch.softmax(logits_a, dim=1)
        probs_b = torch.softmax(logits_b, dim=1)
        return F.mse_loss(probs_a, probs_b)

    log_probs_a = F.log_softmax(logits_a, dim=1)
    log_probs_b = F.log_softmax(logits_b, dim=1)
    probs_a = log_probs_a.exp()
    probs_b = log_probs_b.exp()

    if mode == "sym_kl":
        kl_ab = F.kl_div(log_probs_a, probs_b, reduction="batchmean")
        kl_ba = F.kl_div(log_probs_b, probs_a, reduction="batchmean")
        return 0.5 * (kl_ab + kl_ba)

    if mode == "js":
        mean_probs = 0.5 * (probs_a + probs_b)
        loss_a = F.kl_div(log_probs_a, mean_probs, reduction="batchmean")
        loss_b = F.kl_div(log_probs_b, mean_probs, reduction="batchmean")
        return 0.5 * (loss_a + loss_b)

    raise ValueError(f"Unsupported view consistency loss: {mode}")
