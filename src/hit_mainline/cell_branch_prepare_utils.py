from __future__ import annotations

from typing import List, Tuple


def prepare_cell_branch_fold_datasets(
    *,
    enabled: bool,
    tr_cell_expr,
    te_cell_expr,
    tr_cell_meta,
    te_cell_meta,
    genes,
    label_to_idx,
    args,
    seed_train: int,
    seed_test: int,
    build_cell_level_regulon_features,
    build_cell_level_raw_hvg_features,
    build_cell_branch_dataset,
) -> Tuple[object, object, List[str]]:
    cell_branch_train_data = None
    cell_branch_test_data = None
    cell_branch_regulons: List[str] = []

    if not enabled:
        return cell_branch_train_data, cell_branch_test_data, cell_branch_regulons

    if str(args.cell_branch_feature_backbone) == "raw_hvg":
        tr_cell_features, te_cell_features, cell_branch_regulons = build_cell_level_raw_hvg_features(
            train_cells_expr=tr_cell_expr,
            test_cells_expr=te_cell_expr,
            genes=genes,
            top_genes=args.cell_branch_raw_hvg_top_genes,
        )
    else:
        tr_cell_features, te_cell_features, cell_branch_regulons = build_cell_level_regulon_features(
            train_cells_expr=tr_cell_expr,
            test_cells_expr=te_cell_expr,
            genes=genes,
            train_celltypes=tr_cell_meta["celltype"].astype(str).to_numpy(dtype=object, copy=False),
            test_celltypes=te_cell_meta["celltype"].astype(str).to_numpy(dtype=object, copy=False),
            dorothea_levels=args.dorothea_levels,
            tmin=args.tmin,
            top_regulons=args.cell_branch_top_regulons,
            chunk_size=args.cell_branch_score_chunk_size,
            regulon_normalization=args.cell_branch_regulon_normalization,
            celltype_norm_min_cells=args.cell_branch_celltype_norm_min_cells,
        )
    cell_branch_train_data = build_cell_branch_dataset(
        cell_features=tr_cell_features,
        cell_meta=tr_cell_meta,
        label_to_idx=label_to_idx,
        crop_size=args.cell_branch_crop_size,
        num_crops=args.cell_branch_train_crops,
        sampling_mode=args.cell_branch_sampling,
        hybrid_stratified_frac=args.cell_branch_hybrid_stratified_frac,
        seed=seed_train,
    )
    cell_branch_test_data = build_cell_branch_dataset(
        cell_features=te_cell_features,
        cell_meta=te_cell_meta,
        label_to_idx=label_to_idx,
        crop_size=args.cell_branch_crop_size,
        num_crops=args.cell_branch_test_crops,
        sampling_mode=args.cell_branch_sampling,
        hybrid_stratified_frac=args.cell_branch_hybrid_stratified_frac,
        seed=seed_test,
    )
    return cell_branch_train_data, cell_branch_test_data, cell_branch_regulons
