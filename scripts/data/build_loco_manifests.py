#!/usr/bin/env python3
"""Build leave-one-cohort-out manifests from portable cohort and label JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-registry", type=Path, required=True)
    parser.add_argument("--label-spec", type=Path, required=True)
    parser.add_argument("--cohorts", required=True, help="Comma-separated cohort names in the registry.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    registry_payload = json.loads(args.dataset_registry.read_text(encoding="utf-8"))
    registry = registry_payload.get("datasets", registry_payload)
    labels = json.loads(args.label_spec.read_text(encoding="utf-8"))
    cohorts = [item.strip() for item in args.cohorts.split(",") if item.strip()]
    if len(cohorts) < 3 or len(set(cohorts)) != len(cohorts):
        raise ValueError("Provide at least three unique cohorts.")
    missing = [name for name in cohorts if name not in registry]
    if missing:
        raise KeyError(f"Cohorts absent from registry: {missing}")
    required_label_fields = {"labels", "label_map"}
    if required_label_fields.difference(labels):
        raise ValueError("Label specification requires 'labels' and 'label_map'.")

    task_dir = args.out_dir / args.task
    task_dir.mkdir(parents=True, exist_ok=True)
    outer_records: list[dict[str, object]] = []
    records = [{"name": name, **registry[name]} for name in cohorts]
    base = {
        "task": args.task,
        "cohorts": records,
        "labels": labels["labels"],
        "label_map": labels["label_map"],
        "exclude_labels": labels.get("exclude_labels", []),
        "celltype_fallback": "unknown",
    }
    for heldout in cohorts:
        train = [name for name in cohorts if name != heldout]
        dataset_name = f"{args.task}_outer_{heldout}"
        manifest = {
            **base,
            "dataset_name": dataset_name,
            "train_cohorts": train,
            "test_cohorts": [heldout],
        }
        path = task_dir / f"{dataset_name}.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        inner_records: list[dict[str, object]] = []
        # The calibration rule is fitted by holding out each source cohort in
        # turn.  These two manifests are essential: using the final outer
        # cohort here would leak held-out labels into policy selection.
        for inner_heldout in train:
            inner_train = [name for name in train if name != inner_heldout]
            inner_name = f"{dataset_name}__inner_{inner_heldout}"
            inner_manifest = {
                **base,
                "dataset_name": inner_name,
                "train_cohorts": inner_train,
                "test_cohorts": [inner_heldout],
            }
            inner_path = task_dir / f"{inner_name}.json"
            inner_path.write_text(json.dumps(inner_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            inner_records.append({"dataset_name": inner_name, "manifest": str(inner_path)})
        outer_records.append({
            "heldout_cohort": heldout,
            "dataset_name": dataset_name,
            "manifest": str(path),
            "train_cohorts": train,
            "inner": inner_records,
        })
    # Keep the task key as the top-level namespace consumed by the nested
    # fusion utility, matching the archived audit-plan contract.
    plan = {args.task: {"task": args.task, "outer": outer_records}}
    (task_dir / "loco_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {len(outer_records)} leave-one-cohort-out manifests to {task_dir}")


if __name__ == "__main__":
    main()
