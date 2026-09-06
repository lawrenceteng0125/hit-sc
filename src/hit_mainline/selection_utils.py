from __future__ import annotations

import argparse
import hashlib
from typing import List

from hit_mainline.arg_utils import (
    parse_csv_bool_list,
    parse_csv_float_list,
    parse_csv_int_list,
    parse_csv_str_list,
)
from hit_mainline.config import StateSelectionCandidate


def stable_state_candidate_seed_offset(candidate: StateSelectionCandidate) -> int:
    digest = hashlib.sha1(candidate.short_name().encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100000


def resolve_selection_metric(metric_name: str, args: argparse.Namespace) -> str:
    metric = str(metric_name)
    if metric == "same_as_early_stop":
        return str(args.early_stop_metric)
    return metric


def build_state_selection_candidates(args: argparse.Namespace) -> List[StateSelectionCandidate]:
    manual_candidate = StateSelectionCandidate(
        state_feature_mode=str(args.state_feature_mode),
        state_high_quantile=float(args.state_high_quantile),
        state_label_orient=bool(args.state_label_orient),
        test_multicrop_views=int(args.test_multicrop_views),
    )
    candidates: List[StateSelectionCandidate] = [manual_candidate]
    seen = {manual_candidate.key()}

    for state_mode in parse_csv_str_list(args.state_select_candidate_modes):
        if state_mode == "none":
            for test_multicrop_views in parse_csv_int_list(args.state_select_candidate_multicrop_views):
                candidate = StateSelectionCandidate(
                    state_feature_mode="none",
                    state_high_quantile=float(args.state_high_quantile),
                    state_label_orient=False,
                    test_multicrop_views=int(test_multicrop_views),
                )
                if candidate.key() not in seen:
                    seen.add(candidate.key())
                    candidates.append(candidate)
            continue

        for state_high_quantile in parse_csv_float_list(args.state_select_candidate_quantiles):
            for state_label_orient in parse_csv_bool_list(args.state_select_candidate_label_orient):
                for test_multicrop_views in parse_csv_int_list(args.state_select_candidate_multicrop_views):
                    candidate = StateSelectionCandidate(
                        state_feature_mode=str(state_mode),
                        state_high_quantile=float(state_high_quantile),
                        state_label_orient=bool(state_label_orient),
                        test_multicrop_views=int(test_multicrop_views),
                    )
                    if candidate.key() not in seen:
                        seen.add(candidate.key())
                        candidates.append(candidate)
    return candidates
