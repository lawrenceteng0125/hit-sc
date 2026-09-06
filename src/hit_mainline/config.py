from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    path: str
    instance_col: str
    label_col: str
    split_group_col: str
    fold_col: str = "fold_id"
    celltype_col: str = "celltype_coarse_harmonized_v1"
    scgpt_path: str | None = None


@dataclass(frozen=True)
class CellBranchDatasetArrays:
    x: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    # Optional crop-level provenance used only for post-hoc XAI replay.
    # These arrays align with x.shape[:-1] and are intentionally excluded from
    # optimization and prediction code paths.
    cell_ids: np.ndarray | None = None
    celltypes: np.ndarray | None = None


@dataclass(frozen=True)
class StateSelectionCandidate:
    state_feature_mode: str
    state_high_quantile: float
    state_label_orient: bool
    test_multicrop_views: int

    def key(self) -> Tuple[str, float, bool, int]:
        return (
            str(self.state_feature_mode),
            round(float(self.state_high_quantile), 6),
            bool(self.state_label_orient),
            int(self.test_multicrop_views),
        )

    def short_name(self) -> str:
        orient = "orient" if self.state_label_orient else "plain"
        return (
            f"{self.state_feature_mode}"
            f"|q={float(self.state_high_quantile):.2f}"
            f"|{orient}"
            f"|mc={int(self.test_multicrop_views)}"
        )


@dataclass
class PreparedFoldArrays:
    x_train: np.ndarray
    m_train: np.ndarray
    c_train: np.ndarray
    y_train: np.ndarray
    train_groups: np.ndarray
    x_test: np.ndarray
    m_test: np.ndarray
    c_test: np.ndarray
    y_test: np.ndarray
    test_groups: np.ndarray
    celltypes: List[str]
    global_x_train: np.ndarray | None
    global_mask_train: np.ndarray | None
    global_x_test: np.ndarray | None
    global_mask_test: np.ndarray | None
    cell_branch_train: CellBranchDatasetArrays | None
    cell_branch_test: CellBranchDatasetArrays | None
    cell_branch_regulons: List[str]
    state_feature_mode: str
    state_top_genes: int
    state_high_quantile: float
    state_label_orient: bool
    test_multicrop_views: int
    effective_state_split_bins: int


def load_dataset_registry(path: str | Path) -> Dict[str, DatasetConfig]:
    """Load a portable dataset registry without embedding local paths in code.

    The JSON document must contain a ``datasets`` mapping (or be that mapping)
    whose entries provide ``path``, ``instance_col``, ``split_group_col``, and
    ``label_col``.  Optional ``fold_col``, ``celltype_col``, and ``scgpt_path``
    override the corresponding defaults in :class:`DatasetConfig`.
    """
    registry_path = Path(path)
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = payload.get("datasets", payload)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Dataset registry must contain a non-empty 'datasets' mapping.")
    required = {"path", "instance_col", "split_group_col", "label_col"}
    registry: Dict[str, DatasetConfig] = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Dataset entry {name!r} must be an object.")
        missing = required.difference(entry)
        if missing:
            raise ValueError(f"Dataset entry {name!r} is missing: {sorted(missing)}")
        registry[str(name)] = DatasetConfig(
            name=str(entry.get("name", name)),
            path=str(entry["path"]),
            instance_col=str(entry["instance_col"]),
            split_group_col=str(entry["split_group_col"]),
            label_col=str(entry["label_col"]),
            fold_col=str(entry.get("fold_col", "fold_id")),
            celltype_col=str(entry.get("celltype_col", "celltype_coarse_harmonized_v1")),
            scgpt_path=str(entry["scgpt_path"]) if entry.get("scgpt_path") else None,
        )
    return registry
