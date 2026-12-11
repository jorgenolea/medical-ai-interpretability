"""Unit tests for pHash computation, pairwise distances, clustering, and pair sampling."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.hashing import (
    ImageRecord,
    cluster_from_pairs,
    collect_pairs_up_to_distance,
    compute_phash_uint64,
    sample_pairs_for_inspection,
    summarize_candidate_thresholds,
    write_inspection_csv,
)


def test_compute_phash_identical_images_have_distance_zero(tmp_path: Path) -> None:
    arr = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    p1 = tmp_path / "a.jpg"
    p2 = tmp_path / "b.png"
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)

    h1 = compute_phash_uint64(p1)
    h2 = compute_phash_uint64(p2)
    assert int(bin(int(h1 ^ h2)).count("1")) == 0


def test_collect_pairs_matches_bruteforce_hamming() -> None:
    hashes = np.array([0b0000, 0b0000, 0b0001, 0b0011, 0b1111], dtype=np.uint64)
    counts, pairs_by_dist = collect_pairs_up_to_distance(hashes, max_distance=2, chunk_size=2)

    assert counts[0] == 1
    assert pairs_by_dist[0] == [(0, 1)]
    assert counts[1] == 3  # (0,2), (1,2), (2,3)
    assert sorted(pairs_by_dist[1]) == [(0, 2), (1, 2), (2, 3)]
    assert counts[2] == 3  # (0,3), (1,3), (3,4)
    assert sorted(pairs_by_dist[2]) == [(0, 3), (1, 3), (3, 4)]


def test_cluster_from_pairs_keeps_chains_together() -> None:
    # Chain 0 ~ 1 ~ 2, plus isolated node 3 and pair 4 ~ 5
    cids = cluster_from_pairs(6, [(0, 1), (1, 2), (4, 5)])
    assert cids[0] == cids[1] == cids[2]
    assert cids[4] == cids[5]
    assert len({cids[0], cids[3], cids[4]}) == 3


def test_summarize_candidate_thresholds_tracks_cluster_metrics(tmp_path: Path) -> None:
    records = [
        ImageRecord("Training/glioma/0.jpg", tmp_path / "0.jpg", "glioma", "Training"),
        ImageRecord("Testing/glioma/1.jpg", tmp_path / "1.jpg", "glioma", "Testing"),
        ImageRecord("Training/glioma/2.jpg", tmp_path / "2.jpg", "glioma", "Training"),
        ImageRecord("Testing/glioma/3.jpg", tmp_path / "3.jpg", "glioma", "Testing"),
    ]
    counts = {0: 1, 1: 1, 2: 0}
    pairs_by_dist = {0: [(0, 1)], 1: [(1, 2)], 2: []}
    rows = summarize_candidate_thresholds(records, counts, pairs_by_dist, max_distance=2)
    assert rows[0]["largest_cluster_size"] == 2
    assert rows[0]["largest_cluster_share"] == 0.5
    assert rows[0]["cross_folder_clusters"] == 1
    assert rows[1]["largest_cluster_size"] == 3
    assert rows[1]["largest_cluster_share"] == 0.75
    assert rows[1]["cross_folder_clusters"] == 1
    assert rows[1]["cumulative_pairs_le_T"] == 2


def test_sample_pairs_reproducible_and_includes_cross_and_same_folder(tmp_path: Path) -> None:
    records = [
        ImageRecord(f"Training/glioma/{i}.jpg", tmp_path / f"{i}.jpg", "glioma", "Training")
        for i in range(4)
    ] + [
        ImageRecord(f"Testing/glioma/{i}.jpg", tmp_path / f"{i}.jpg", "glioma", "Testing")
        for i in range(4, 8)
    ]
    # Build both same-folder and cross-folder pairs at distance 1
    pairs_by_dist = {
        0: [],
        1: [(0, 1), (0, 2), (1, 2), (0, 4), (1, 5), (2, 6)],
    }

    s1, e1 = sample_pairs_for_inspection(
        records, pairs_by_dist, 1, pairs_per_distance=4, seed=0, extra_pairs_by_distance={1: 2}
    )
    s2, e2 = sample_pairs_for_inspection(
        records, pairs_by_dist, 1, pairs_per_distance=4, seed=0, extra_pairs_by_distance={1: 2}
    )
    assert s1 == s2
    assert e1 == e2
    assert len(s1) == 4
    assert len(e1[1]) == 2
    assert e1[1][0]["pair_id"] == "d01_05"
    splits_seen = {
        (r["path_a"].split("/")[0], r["path_b"].split("/")[0]) for r in s1  # type: ignore[union-attr]
    }
    assert ("Training", "Testing") in splits_seen
    assert ("Training", "Training") in splits_seen


def test_write_inspection_csv_schema_and_empty_decisions(tmp_path: Path) -> None:
    out = tmp_path / "phash_inspection.csv"
    rows = [
        {
            "pair_id": "d00_01",
            "path_a": "Training/glioma/a.jpg",
            "path_b": "Testing/glioma/b.jpg",
            "distance": 0,
            "decision": "",
            "reason": "",
        }
    ]
    write_inspection_csv(rows, out)
    with out.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected_cols = ["pair_id", "path_a", "path_b", "distance", "decision", "reason"]
        assert reader.fieldnames == expected_cols
        data = list(reader)
    assert len(data) == 1
    assert data[0]["decision"] == ""
    assert data[0]["reason"] == ""
