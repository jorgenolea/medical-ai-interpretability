"""Pool Kaggle Training+Testing, cluster by pHash <= T, and create stratified cluster split.

Implements PROTOCOL.md Section 3.
By default runs in `--draft` mode (writes `data/splits/split_draft.csv`, unlogged draft).
Pass `--final` only once MLflow tracking is active to write `data/splits/split_v1.csv`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.hashing import compute_phashes, discover_kaggle_images
from src.data.splitting import (
    build_clusters,
    build_split_rows,
    compute_split_summary,
    separate_conflicting_clusters,
    stratified_cluster_split,
    write_split_csv,
)
from src.utils.tracking import log_metrics_and_artifacts, mlflow_run_context


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare deduplicated cluster-level data split.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to data config YAML.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Write frozen split_v1.csv and log to MLflow (requires MLFLOW_TRACKING_URI).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="brain-tumor-uq-data-prep",
        help="MLflow experiment name used in --final mode.",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    threshold = cfg["deduplication"]["phash_threshold"]
    if threshold is None:
        raise ValueError("deduplication.phash_threshold is null in config; choose T first.")
    threshold = int(threshold)

    kaggle_root = Path(cfg["paths"]["kaggle_root"]).expanduser().resolve()
    classes = list(cfg["classes"])
    phash_size = int(cfg["deduplication"]["phash_size"])
    seed = int(cfg["splitting"]["seed"])
    ratios = {k: float(v) for k, v in cfg["splitting"]["ratios"].items()}

    is_final = bool(args.final)
    output_csv = Path(cfg["paths"]["split_csv"] if is_final else cfg["paths"]["draft_split_csv"])
    summary_dir = Path(cfg["paths"]["inspection_images_dir"])
    summary_name = "split_v1_summary.json" if is_final else "split_draft_summary.json"
    summary_json = summary_dir / summary_name

    if is_final and output_csv.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen split file: {output_csv} (PROTOCOL.md Section 3.6)"
        )

    print(f"Mode: {'FINAL (MLflow logged)' if is_final else 'UNLOGGED DRAFT'}")
    print(f"Discovering Kaggle images in {kaggle_root} ...")
    records = discover_kaggle_images(kaggle_root, classes)
    print(f"Found {len(records)} images. Computing {phash_size * phash_size}-bit pHashes ...")
    hashes = compute_phashes(records, hash_size=phash_size)

    print(f"Clustering with pHash threshold T={threshold} ...")
    all_clusters = build_clusters(records, hashes, threshold=threshold)
    clean_clusters, conflicting_clusters = separate_conflicting_clusters(all_clusters)
    cluster_to_split = stratified_cluster_split(clean_clusters, ratios=ratios, seed=seed)

    rows = build_split_rows(records, clean_clusters, cluster_to_split, compute_checksums=True)
    summary = compute_split_summary(
        records, all_clusters, clean_clusters, conflicting_clusters, cluster_to_split
    )
    summary["status"] = "mlflow_logged" if is_final else "unlogged_draft"
    summary["mlflow_logged"] = is_final
    summary["phash_threshold"] = threshold
    summary["seed"] = seed

    run_params = {
        "phash_size": phash_size,
        "phash_threshold": threshold,
        "seed": seed,
        "ratio_train": ratios["train"],
        "ratio_val": ratios["val"],
        "ratio_test": ratios["test"],
        "resize_policy": cfg["preprocessing"]["resize_policy"],
    }

    with mlflow_run_context(
        experiment_name=args.experiment_name,
        run_name="prepare_split_v1" if is_final else "prepare_split_draft",
        enabled=is_final,
        params=run_params,
    ) as run:
        write_split_csv(rows, output_csv, allow_overwrite=not is_final)
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        with summary_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        log_metrics_and_artifacts(
            run,
            metrics={
                "total_images_before": summary["total_images_before"],
                "total_images_after": summary["total_images_after"],
                "removed_conflict_images": summary["removed_conflict_images"],
                "num_duplicate_clusters": summary["num_duplicate_clusters"],
                "num_cross_folder_duplicate_clusters": summary[
                    "num_cross_folder_duplicate_clusters"
                ],
                "num_conflicting_clusters": summary["num_conflicting_clusters"],
            },
            artifacts=[output_csv, summary_json, args.config],
        )

    print(f"\nWrote split CSV to {output_csv} ({len(rows)} rows)")
    print(f"Wrote summary JSON to {summary_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
