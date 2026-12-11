"""Cluster-level deduplication and stratified splitting (PROTOCOL.md Section 3)."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.data.hashing import (
    ImageRecord,
    cluster_from_pairs,
    collect_pairs_up_to_distance,
    compute_sha256,
)

SPLIT_COLUMNS = ["relative_path", "label", "split", "cluster_id", "sha256"]


@dataclass(frozen=True)
class ClusterInfo:
    """A connected-component cluster of duplicate/near-duplicate images."""

    cluster_id: int
    member_indices: tuple[int, ...]
    labels: tuple[str, ...]
    original_splits: tuple[str, ...]

    @property
    def is_conflicting(self) -> bool:
        return len(set(self.labels)) > 1

    @property
    def crosses_original_splits(self) -> bool:
        return len(set(self.original_splits)) > 1

    @property
    def label(self) -> str:
        unique = set(self.labels)
        if len(unique) != 1:
            raise ValueError(f"Cluster {self.cluster_id} has conflicting labels: {sorted(unique)}")
        return next(iter(unique))


def build_clusters(
    records: list[ImageRecord],
    hashes: np.ndarray,
    threshold: int,
) -> list[ClusterInfo]:
    """Cluster images by pHash Hamming distance <= `threshold` using connected components."""
    _, pairs_by_dist = collect_pairs_up_to_distance(hashes, max_distance=threshold)
    edges: list[tuple[int, int]] = []
    for d in range(threshold + 1):
        edges.extend(pairs_by_dist[d])

    cids = cluster_from_pairs(len(records), edges)
    grouped: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cids):
        grouped[cid].append(idx)

    clusters: list[ClusterInfo] = []
    for cid in sorted(grouped):
        idxs = tuple(sorted(grouped[cid]))
        clusters.append(
            ClusterInfo(
                cluster_id=cid,
                member_indices=idxs,
                labels=tuple(records[i].label for i in idxs),
                original_splits=tuple(records[i].original_split for i in idxs),
            )
        )
    return clusters


def separate_conflicting_clusters(
    clusters: list[ClusterInfo],
) -> tuple[list[ClusterInfo], list[ClusterInfo]]:
    """Separate clean single-label clusters from conflicting-label clusters."""
    clean = [c for c in clusters if not c.is_conflicting]
    conflicting = [c for c in clusters if c.is_conflicting]
    return clean, conflicting


def stratified_cluster_split(
    clean_clusters: list[ClusterInfo],
    ratios: dict[str, float],
    seed: int,
) -> dict[int, str]:
    """Assign each clean cluster to `train`, `val`, or `test`, stratified by class.

    Within each class, clusters are shuffled deterministically from `seed` and greedily
    assigned to the split with the largest relative remaining image deficit so per-class
    image proportions closely match `ratios` while keeping every cluster intact.
    """
    split_names = ("train", "val", "test")
    ratio_vals = [float(ratios[s]) for s in split_names]
    if not np.isclose(sum(ratio_vals), 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    by_class: dict[str, list[ClusterInfo]] = defaultdict(list)
    for c in clean_clusters:
        by_class[c.label].append(c)

    rng = np.random.default_rng(seed)
    cluster_to_split: dict[int, str] = {}

    for cls in sorted(by_class):
        cls_clusters = sorted(by_class[cls], key=lambda c: c.cluster_id)
        perm = rng.permutation(len(cls_clusters))
        shuffled = [cls_clusters[int(i)] for i in perm]

        total_imgs = sum(len(c.member_indices) for c in shuffled)
        targets = {s: ratios[s] * total_imgs for s in split_names}
        counts = {s: 0 for s in split_names}

        for c in shuffled:
            # Pick split with largest relative deficit (target - count) / target
            best_split = max(
                split_names,
                key=lambda s: (targets[s] - counts[s]) / targets[s] if targets[s] > 0 else -1e9,
            )
            cluster_to_split[c.cluster_id] = best_split
            counts[best_split] += len(c.member_indices)

    return cluster_to_split


def build_split_rows(
    records: list[ImageRecord],
    clean_clusters: list[ClusterInfo],
    cluster_to_split: dict[int, str],
    *,
    compute_checksums: bool = True,
) -> list[dict[str, str | int]]:
    """Build rows matching PROTOCOL.md Section 3.6 columns."""
    rows: list[dict[str, str | int]] = []
    for c in sorted(clean_clusters, key=lambda x: x.cluster_id):
        split_name = cluster_to_split[c.cluster_id]
        for idx in c.member_indices:
            rec = records[idx]
            sha = compute_sha256(rec.abs_path) if compute_checksums else ""
            rows.append(
                {
                    "relative_path": rec.relative_path,
                    "label": rec.label,
                    "split": split_name,
                    "cluster_id": c.cluster_id,
                    "sha256": sha,
                }
            )
    rows.sort(key=lambda r: str(r["relative_path"]))
    return rows


def write_split_csv(
    rows: list[dict[str, str | int]],
    output_path: Path | str,
    *,
    allow_overwrite: bool = False,
) -> None:
    """Write split CSV with a no-overwrite guard for frozen splits (PROTOCOL.md Section 3.6)."""
    out = Path(output_path)
    if out.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite frozen split file: {out} (PROTOCOL.md Section 3.6)"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def compute_split_summary(
    records: list[ImageRecord],
    all_clusters: list[ClusterInfo],
    clean_clusters: list[ClusterInfo],
    conflicting_clusters: list[ClusterInfo],
    cluster_to_split: dict[int, str],
) -> dict[str, Any]:
    """Compute all PROTOCOL.md Section 3.4 summary statistics."""
    dup_clusters = [c for c in all_clusters if len(c.member_indices) >= 2]
    cross_folder_dup_clusters = [c for c in dup_clusters if c.crosses_original_splits]

    conflict_details = [
        {
            "cluster_id": c.cluster_id,
            "members": [
                {
                    "relative_path": records[i].relative_path,
                    "label": records[i].label,
                    "original_split": records[i].original_split,
                }
                for i in c.member_indices
            ],
        }
        for c in conflicting_clusters
    ]

    per_split_images: dict[str, int] = defaultdict(int)
    per_split_clusters: dict[str, int] = defaultdict(int)
    per_split_per_class_images: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for c in clean_clusters:
        s = cluster_to_split[c.cluster_id]
        per_split_clusters[s] += 1
        per_split_images[s] += len(c.member_indices)
        per_split_per_class_images[s][c.label] += len(c.member_indices)

    return {
        "total_images_before": len(records),
        "total_images_after": sum(len(c.member_indices) for c in clean_clusters),
        "removed_conflict_images": sum(len(c.member_indices) for c in conflicting_clusters),
        "total_clusters_before": len(all_clusters),
        "num_duplicate_clusters": len(dup_clusters),
        "num_cross_folder_duplicate_clusters": len(cross_folder_dup_clusters),
        "num_conflicting_clusters": len(conflicting_clusters),
        "conflicting_clusters": conflict_details,
        "per_split_images": dict(per_split_images),
        "per_split_clusters": dict(per_split_clusters),
        "per_split_per_class_images": {
            s: dict(cls_counts) for s, cls_counts in per_split_per_class_images.items()
        },
    }
