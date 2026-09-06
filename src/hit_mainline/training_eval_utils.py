from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from hit_mainline.augment_utils import generate_patient_token_mixup_augmented_samples
from hit_mainline.metrics_utils import aggregate_group_predictions, compute_auroc


def collect_loader_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    model.eval()
    all_probs: List[np.ndarray] = []
    all_y: List[np.ndarray] = []
    losses: List[float] = []

    with torch.no_grad():
        for x, m, comp, global_x, global_mask, y in loader:
            x = x.to(device)
            m = m.to(device)
            comp = comp.to(device)
            global_x = global_x.to(device)
            global_mask = global_mask.to(device)
            y = y.to(device)
            logits = model(x, m, comp, global_x=global_x, global_mask=global_mask)
            loss = criterion(logits, y)
            probs = torch.softmax(logits, dim=1)

            losses.append(float(loss.detach().cpu().item()))
            all_probs.append(probs.cpu().numpy())
            all_y.append(y.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    return probs_np, y_np, losses


def collect_grouped_loader_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    groups: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    probs_np, y_np, losses = collect_loader_predictions(model, loader, device, criterion)
    probs_eval, y_eval, group_eval = aggregate_group_predictions(probs_np, y_np, groups)
    return probs_eval, y_eval, group_eval, losses


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    n_classes: int,
    groups: np.ndarray | None = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    probs_np, y_np, losses = collect_loader_predictions(model, loader, device, criterion)
    probs_eval, y_eval, group_eval = aggregate_group_predictions(probs_np, y_np, groups)
    y_pred = probs_eval.argmax(axis=1)

    from sklearn.metrics import balanced_accuracy_score, f1_score

    auroc = compute_auroc(y_eval, probs_eval, n_classes)
    bacc = float(balanced_accuracy_score(y_eval, y_pred))
    f1 = float(f1_score(y_eval, y_pred, average="macro"))
    metrics = {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "auroc": auroc,
        "balanced_acc": bacc,
        "macro_f1": f1,
    }
    pred_df = pd.DataFrame(
        {
            "group": group_eval.astype(str),
            "y_true": y_eval.astype(np.int64),
            "y_pred": y_pred.astype(np.int64),
        }
    )
    for cls_idx in range(n_classes):
        pred_df[f"prob_{cls_idx}"] = probs_eval[:, cls_idx].astype(np.float32)
    return metrics, pred_df


def prepare_training_arrays(
    x_src: np.ndarray,
    m_src: np.ndarray,
    c_src: np.ndarray,
    global_x_src: np.ndarray | None,
    global_mask_src: np.ndarray | None,
    y_src: np.ndarray,
    n_classes: int,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    x_train_core = x_src
    m_train_core = m_src
    c_train_core = c_src
    global_x_train_core = global_x_src
    global_mask_train_core = global_mask_src
    y_train_core = y_src
    if args.token_mixup_aug_samples > 0:
        x_aug, m_aug, c_aug, y_aug, global_x_aug, global_mask_aug = generate_patient_token_mixup_augmented_samples(
            x=x_train_core,
            mask=m_train_core,
            composition=c_train_core,
            global_x=global_x_train_core,
            global_mask=global_mask_train_core,
            y=y_train_core,
            n_classes=n_classes,
            alpha=args.token_mixup_aug_alpha,
            pairing=args.token_mixup_aug_pairing,
            n_augmented=args.token_mixup_aug_samples,
            seed=seed,
        )
        if x_aug.shape[0] > 0:
            y_train_soft = np.eye(n_classes, dtype=np.float32)[y_train_core]
            x_train_core = np.concatenate((x_train_core, x_aug), axis=0)
            m_train_core = np.concatenate((m_train_core, m_aug), axis=0)
            c_train_core = np.concatenate((c_train_core, c_aug), axis=0)
            if global_x_train_core is not None and global_mask_train_core is not None:
                if global_x_aug is None or global_mask_aug is None:
                    raise RuntimeError("Global dual-view augmentation expected global mixup outputs.")
                global_x_train_core = np.concatenate((global_x_train_core, global_x_aug), axis=0)
                global_mask_train_core = np.concatenate((global_mask_train_core, global_mask_aug), axis=0)
            y_train_core_ds = np.concatenate((y_train_soft, y_aug), axis=0)
        else:
            y_train_core_ds = y_train_core
    else:
        y_train_core_ds = y_train_core
    return (
        x_train_core,
        m_train_core,
        c_train_core,
        y_train_core_ds,
        global_x_train_core,
        global_mask_train_core,
    )
