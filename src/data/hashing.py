"""Perceptual hashing (pHash), pairwise distances, clustering, and pair inspection."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class ImageRecord:
    """Metadata for a single Kaggle image."""

    relative_path: str
    abs_path: Path
    label: str
    original_split: str


def discover_kaggle_images(kaggle_root: Path | str, classes: list[str]) -> list[ImageRecord]:
    """Pool all images from Kaggle `Training/` and `Testing/` folders in deterministic order."""
    root = Path(kaggle_root).expanduser().resolve()
    records: list[ImageRecord] = []
    for orig_split in ("Training", "Testing"):
        for label in sorted(classes):
            folder = root / orig_split / label
            if not folder.is_dir():
                raise FileNotFoundError(f"Expected class folder not found: {folder}")
            for img_path in sorted(folder.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    rel = img_path.relative_to(root).as_posix()
                    records.append(
                        ImageRecord(
                            relative_path=rel,
                            abs_path=img_path,
                            label=label,
                            original_split=orig_split,
                        )
                    )
    return records


def compute_sha256(path: Path | str) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash_uint64(path: Path | str, hash_size: int = 8) -> np.uint64:
    """Read image as grayscale and compute its 64-bit pHash packed into uint64."""
    if hash_size != 8:
        raise ValueError("uint64 packing requires hash_size=8 (64-bit pHash)")
    with Image.open(path) as im:
        gray = im.convert("L")
        ph = imagehash.phash(gray, hash_size=hash_size)
    bits = np.packbits(ph.hash.astype(np.uint8).ravel())
    return np.uint64(int.from_bytes(bits.tobytes(), byteorder="big"))


def compute_phashes(records: list[ImageRecord], hash_size: int = 8) -> np.ndarray:
    """Compute uint64 pHashes for all image records."""
    hashes = np.empty(len(records), dtype=np.uint64)
    for idx, rec in enumerate(records):
        hashes[idx] = compute_phash_uint64(rec.abs_path, hash_size=hash_size)
    return hashes


def collect_pairs_up_to_distance(
    hashes: np.ndarray,
    max_distance: int,
    chunk_size: int = 256,
) -> tuple[dict[int, int], dict[int, list[tuple[int, int]]]]:
    """Compute pair counts and index pairs `(i, j)` (`i < j`) for distances `0..max_distance`.

    Uses a chunked vectorized XOR + byte popcount lookup table for speed and low memory.
    """
    n = len(hashes)
    counts: dict[int, int] = {d: 0 for d in range(max_distance + 1)}
    pairs_by_dist: dict[int, list[tuple[int, int]]] = {d: [] for d in range(max_distance + 1)}

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        # Compare rows [start:end] against all columns [start:n]
        left = hashes[start:end, None]  # (C, 1)
        right = hashes[None, start:n]  # (1, M)
        xor = np.bitwise_xor(left, right)
        xor_bytes = xor.view(np.uint8).reshape(end - start, n - start, 8)
        dists = _POPCOUNT_LUT[xor_bytes].sum(axis=2, dtype=np.uint8)

        # Mask out lower triangle and diagonal (only keep global i < j)
        row_idx = np.arange(start, end)[:, None]
        col_idx = np.arange(start, n)[None, :]
        valid_mask = (col_idx > row_idx) & (dists <= max_distance)

        r_local, c_local = np.nonzero(valid_mask)
        matched_dists = dists[r_local, c_local]
        global_i = r_local + start
        global_j = c_local + start

        for d in range(max_distance + 1):
            mask_d = matched_dists == d
            c_d = int(mask_d.sum())
            if c_d > 0:
                counts[d] += c_d
                pairs_by_dist[d].extend(
                    zip(global_i[mask_d].tolist(), global_j[mask_d].tolist(), strict=True)
                )

    return counts, pairs_by_dist


class UnionFind:
    """Disjoint-set union for connected-components clustering."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def cluster_from_pairs(n_items: int, pairs: list[tuple[int, int]]) -> list[int]:
    """Assign connected-component cluster IDs (0..K-1) from a list of `(i, j)` edges."""
    uf = UnionFind(n_items)
    for i, j in pairs:
        uf.union(i, j)

    root_to_cid: dict[int, int] = {}
    cluster_ids: list[int] = []
    for i in range(n_items):
        r = uf.find(i)
        if r not in root_to_cid:
            root_to_cid[r] = len(root_to_cid)
        cluster_ids.append(root_to_cid[r])
    return cluster_ids


def summarize_candidate_thresholds(
    n_items: int,
    counts: dict[int, int],
    pairs_by_dist: dict[int, list[tuple[int, int]]],
    max_distance: int,
) -> list[dict[str, int]]:
    """Compute pair counts and largest cluster size at each candidate `T = 0..max_distance`."""
    uf = UnionFind(n_items)
    rows: list[dict[str, int]] = []
    cumulative_pairs = 0

    for t in range(max_distance + 1):
        for i, j in pairs_by_dist[t]:
            uf.union(i, j)
        cumulative_pairs += counts[t]

        cluster_sizes: dict[int, int] = {}
        for idx in range(n_items):
            r = uf.find(idx)
            cluster_sizes[r] = cluster_sizes.get(r, 0) + 1

        largest_cluster = max(cluster_sizes.values()) if cluster_sizes else 0
        n_clusters = len(cluster_sizes)
        n_dup_clusters = sum(1 for sz in cluster_sizes.values() if sz >= 2)
        rows.append(
            {
                "distance_or_T": t,
                "pairs_at_distance": counts[t],
                "cumulative_pairs_le_T": cumulative_pairs,
                "num_clusters": n_clusters,
                "num_duplicate_clusters": n_dup_clusters,
                "largest_cluster_size": largest_cluster,
            }
        )
    return rows


def sample_pairs_for_inspection(
    records: list[ImageRecord],
    pairs_by_dist: dict[int, list[tuple[int, int]]],
    max_distance: int,
    pairs_per_distance: int,
    seed: int,
) -> list[dict[str, str | int]]:
    """Sample up to `pairs_per_distance` pairs per distance, balancing cross/same-folder pairs."""
    rng = np.random.default_rng(seed)
    sampled_rows: list[dict[str, str | int]] = []

    for d in range(max_distance + 1):
        all_pairs = pairs_by_dist.get(d, [])
        if not all_pairs:
            continue

        cross_folder: list[tuple[int, int]] = []
        same_folder: list[tuple[int, int]] = []
        for i, j in all_pairs:
            if records[i].original_split != records[j].original_split:
                cross_folder.append((i, j))
            else:
                same_folder.append((i, j))

        target_cross = pairs_per_distance // 2
        target_same = pairs_per_distance - target_cross

        n_cross = min(len(cross_folder), target_cross)
        n_same = min(len(same_folder), target_same)

        # Fill any shortfall from the other category so we reach pairs_per_distance if available
        rem = pairs_per_distance - (n_cross + n_same)
        if rem > 0 and len(cross_folder) > n_cross:
            add = min(rem, len(cross_folder) - n_cross)
            n_cross += add
            rem -= add
        if rem > 0 and len(same_folder) > n_same:
            add = min(rem, len(same_folder) - n_same)
            n_same += add

        chosen: list[tuple[int, int]] = []
        if n_cross > 0:
            idx_c = rng.choice(len(cross_folder), size=n_cross, replace=False)
            chosen.extend(cross_folder[int(k)] for k in sorted(idx_c))
        if n_same > 0:
            idx_s = rng.choice(len(same_folder), size=n_same, replace=False)
            chosen.extend(same_folder[int(k)] for k in sorted(idx_s))

        for local_idx, (i, j) in enumerate(chosen, start=1):
            sampled_rows.append(
                {
                    "pair_id": f"d{d:02d}_{local_idx:02d}",
                    "path_a": records[i].relative_path,
                    "path_b": records[j].relative_path,
                    "distance": d,
                    "decision": "",
                    "reason": "",
                }
            )
    return sampled_rows


def write_inspection_csv(rows: list[dict[str, str | int]], output_path: Path | str) -> None:
    """Write the pHash inspection CSV with empty `decision` and `reason` columns."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["pair_id", "path_a", "path_b", "distance", "decision", "reason"]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(rows: list[dict[str, int]], output_path: Path | str) -> None:
    """Write the per-distance pair counts and candidate-T cluster-size summary CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "distance_or_T",
        "pairs_at_distance",
        "cumulative_pairs_le_T",
        "num_clusters",
        "num_duplicate_clusters",
        "largest_cluster_size",
    ]
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
