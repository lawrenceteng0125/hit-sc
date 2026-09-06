from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def compute_auroc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    uniq = np.unique(y_true)
    if uniq.shape[0] < 2:
        return float("nan")
    if n_classes == 2:
        return float(roc_auc_score(y_true, probs[:, 1]))

    aucs: List[float] = []
    for cls in range(n_classes):
        y_bin = (y_true == cls).astype(np.int32)
        if y_bin.min() == y_bin.max():
            continue
        aucs.append(float(roc_auc_score(y_bin, probs[:, cls])))
    return float(np.mean(aucs)) if aucs else float("nan")


def aggregate_group_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    groups: np.ndarray | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if groups is None:
        auto_groups = np.asarray([str(i) for i in range(probs.shape[0])], dtype=object)
        return probs, y_true, auto_groups
    groups = np.asarray(groups, dtype=object)
    if groups.shape[0] != probs.shape[0]:
        raise ValueError("groups length does not match number of predictions")
    if len(np.unique(groups.astype(str))) == probs.shape[0]:
        return probs, y_true, groups.astype(str)

    out_probs: List[np.ndarray] = []
    out_y: List[int] = []
    out_groups: List[str] = []
    for g in pd.unique(groups.astype(str)):
        mask = groups.astype(str) == g
        grp_probs = probs[mask]
        grp_y = y_true[mask]
        if grp_probs.shape[0] == 0:
            continue
        out_probs.append(grp_probs.mean(axis=0))
        vals, counts = np.unique(grp_y, return_counts=True)
        out_y.append(int(vals[np.argmax(counts)]))
        out_groups.append(str(g))
    return (
        np.asarray(out_probs, dtype=np.float32),
        np.asarray(out_y, dtype=np.int64),
        np.asarray(out_groups, dtype=object),
    )


def compute_metrics_from_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    y_pred = probs.argmax(axis=1)
    true_probs = probs[np.arange(probs.shape[0]), y_true.astype(np.int64)]
    return {
        "loss": float(-np.log(np.clip(true_probs, 1e-8, 1.0)).mean()),
        "auroc": compute_auroc(y_true, probs, n_classes),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def build_prediction_dataframe_from_probs(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    groups: np.ndarray | None = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    probs_eval, y_eval, group_eval = aggregate_group_predictions(probs, y_true, groups)
    metrics = compute_metrics_from_probs(y_eval, probs_eval, n_classes)
    y_pred = probs_eval.argmax(axis=1)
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


def apply_temperature_to_probs(
    probs: np.ndarray,
    temperature: float,
) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    t = float(max(1e-4, temperature))
    log_probs = np.log(np.clip(probs, 1e-8, 1.0)) / t
    log_probs = log_probs - np.max(log_probs, axis=1, keepdims=True)
    exp_probs = np.exp(log_probs)
    exp_probs /= np.clip(exp_probs.sum(axis=1, keepdims=True), 1e-8, None)
    return exp_probs.astype(np.float32)


def fit_temperature_from_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    grid: Sequence[float],
) -> Tuple[float, Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float32)
    candidate_grid = [float(x) for x in grid if float(x) > 0.0]
    if not candidate_grid:
        candidate_grid = [1.0]
    best_temp = 1.0
    best_loss = float("inf")
    scores: Dict[str, float] = {}
    for temp in candidate_grid:
        calibrated = apply_temperature_to_probs(probs, temp)
        true_probs = calibrated[np.arange(calibrated.shape[0]), y_true.astype(np.int64)]
        loss = float(-np.log(np.clip(true_probs, 1e-8, 1.0)).mean())
        scores[f"{temp:.3f}"] = loss
        if loss + 1e-9 < best_loss:
            best_loss = loss
            best_temp = float(temp)
    return float(best_temp), scores


def early_stop_score(metrics: Dict[str, float], metric_name: str) -> float:
    if metric_name == "loss":
        # maximize negative loss
        return -float(metrics.get("loss", float("inf")))
    if metric_name == "auroc":
        v = float(metrics.get("auroc", float("nan")))
        if np.isnan(v):
            return float(metrics.get("balanced_acc", float("-inf")))
        return v
    if metric_name == "balanced_acc":
        return float(metrics.get("balanced_acc", float("-inf")))
    if metric_name == "macro_f1":
        return float(metrics.get("macro_f1", float("-inf")))
    raise ValueError(f"Unsupported early stop metric: {metric_name}")


def select_best_prob_fusion_alpha(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    n_classes: int,
    alphas: Sequence[float],
    metric_name: str,
    tie_break: str = "smallest",
    secondary_metric_name: str | None = None,
) -> Tuple[float, float, Dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.int64)
    probs_a = np.asarray(probs_a, dtype=np.float32)
    probs_b = np.asarray(probs_b, dtype=np.float32)
    alpha_scores: Dict[str, float] = {}
    best_alpha = 0.0
    best_score = float("-inf")
    best_secondary = float("-inf")

    def prefer_candidate_alpha(candidate_alpha: float, current_alpha: float) -> bool:
        tol = 1e-9
        mode = str(tie_break)
        if mode == "largest":
            return candidate_alpha > current_alpha + tol
        if mode == "smallest_nonzero":
            candidate_eff = candidate_alpha if candidate_alpha > tol else float("inf")
            current_eff = current_alpha if current_alpha > tol else float("inf")
            if candidate_eff + tol < current_eff:
                return True
            if current_eff + tol < candidate_eff:
                return False
            return candidate_alpha > current_alpha + tol
        if mode == "closest_to_half":
            cand_dist = abs(candidate_alpha - 0.5)
            curr_dist = abs(current_alpha - 0.5)
            if cand_dist + tol < curr_dist:
                return True
            if curr_dist + tol < cand_dist:
                return False
            return candidate_alpha < current_alpha - tol
        if mode != "smallest":
            raise ValueError(f"Unsupported fusion alpha tie-break mode: {tie_break}")
        return candidate_alpha < current_alpha - tol

    for alpha in alphas:
        a = float(np.clip(alpha, 0.0, 1.0))
        probs = (1.0 - a) * probs_a + a * probs_b
        metrics = compute_metrics_from_probs(y_true, probs, n_classes)
        score = early_stop_score(metrics, metric_name)
        secondary_score = (
            early_stop_score(metrics, secondary_metric_name)
            if secondary_metric_name is not None
            else float("-inf")
        )
        alpha_scores[f"{a:.3f}"] = float(score)
        if score > best_score + 1e-9:
            best_score = float(score)
            best_alpha = a
            best_secondary = float(secondary_score)
        elif abs(score - best_score) <= 1e-9:
            if secondary_metric_name is not None and secondary_score > best_secondary + 1e-9:
                best_alpha = a
                best_secondary = float(secondary_score)
            elif secondary_metric_name is not None and abs(secondary_score - best_secondary) <= 1e-9:
                if prefer_candidate_alpha(a, best_alpha):
                    best_alpha = a
            elif secondary_metric_name is None and prefer_candidate_alpha(a, best_alpha):
                best_alpha = a
    return best_alpha, best_score, alpha_scores
