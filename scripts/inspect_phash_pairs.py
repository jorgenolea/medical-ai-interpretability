"""Compute Kaggle pHashes, summarize distances 0-10, and generate pair contact sheets.

Implements PROTOCOL.md Section 3.1 and Section 3.2.
All parameters are read from `configs/data.yaml`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.hashing import (
    collect_pairs_up_to_distance,
    compute_phashes,
    discover_kaggle_images,
    sample_pairs_for_inspection,
    summarize_candidate_thresholds,
    write_inspection_csv,
    write_summary_csv,
)


def render_contact_sheet(
    kaggle_root: Path,
    rows: list[dict[str, str | int]],
    distance: int,
    output_path: Path,
) -> None:
    """Render a contact sheet of sampled image pairs for a single Hamming distance."""
    n_pairs = len(rows)
    if n_pairs == 0:
        return

    # 2 pair columns per row -> 4 image columns (A1, B1, A2, B2)
    pair_cols = 2
    n_rows = (n_pairs + pair_cols - 1) // pair_cols
    fig, axes = plt.subplots(
        n_rows,
        pair_cols * 2,
        figsize=(16, max(3.0 * n_rows, 3.5)),
        squeeze=False,
    )
    fig.suptitle(f"Kaggle pHash pairs — Hamming distance = {distance} (n={n_pairs})", fontsize=14)

    for ax_row in axes:
        for ax in ax_row:
            ax.axis("off")

    for idx, row in enumerate(rows):
        r = idx // pair_cols
        c = (idx % pair_cols) * 2
        path_a = kaggle_root / str(row["path_a"])
        path_b = kaggle_root / str(row["path_b"])
        pair_id = str(row["pair_id"])

        with Image.open(path_a) as im_a:
            axes[r][c].imshow(im_a.convert("L"), cmap="gray")
        axes[r][c].set_title(f"{pair_id} (d={distance})\nA: {row['path_a']}", fontsize=7)

        with Image.open(path_b) as im_b:
            axes[r][c + 1].imshow(im_b.convert("L"), cmap="gray")
        axes[r][c + 1].set_title(f"B: {row['path_b']}", fontsize=7)

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Kaggle pHash pairs for choosing T.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to data config YAML.",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    kaggle_root = Path(cfg["paths"]["kaggle_root"]).expanduser().resolve()
    classes = list(cfg["classes"])
    phash_size = int(cfg["deduplication"]["phash_size"])
    max_distance = int(cfg["deduplication"]["inspection_max_distance"])
    pairs_per_distance = int(cfg["deduplication"]["pairs_per_distance"])
    seed = int(cfg["splitting"]["seed"])

    inspection_csv = Path(cfg["paths"]["phash_inspection_csv"])
    summary_csv = Path(cfg["paths"]["phash_summary_csv"])
    images_dir = Path(cfg["paths"]["inspection_images_dir"])

    print(f"Discovering Kaggle images in {kaggle_root} ...")
    records = discover_kaggle_images(kaggle_root, classes)
    print(f"Found {len(records)} images across Training and Testing.")

    print(f"Computing {phash_size * phash_size}-bit pHashes (grayscale read) ...")
    hashes = compute_phashes(records, hash_size=phash_size)

    print(f"Computing pairwise Hamming distances up to {max_distance} ...")
    counts, pairs_by_dist = collect_pairs_up_to_distance(hashes, max_distance=max_distance)

    summary_rows = summarize_candidate_thresholds(
        n_items=len(records),
        counts=counts,
        pairs_by_dist=pairs_by_dist,
        max_distance=max_distance,
    )
    write_summary_csv(summary_rows, summary_csv)

    print("\nPair counts per distance and largest cluster size per candidate T:")
    header = (
        f"{'T/d':>4} | {'Pairs at d':>10} | {'Cum pairs <=T':>13} | "
        f"{'Clusters':>8} | {'Dup clusters':>12} | {'Largest cluster':>15}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['distance_or_T']:>4} | {row['pairs_at_distance']:>10} | "
            f"{row['cumulative_pairs_le_T']:>13} | {row['num_clusters']:>8} | "
            f"{row['num_duplicate_clusters']:>12} | {row['largest_cluster_size']:>15}"
        )

    sampled = sample_pairs_for_inspection(
        records=records,
        pairs_by_dist=pairs_by_dist,
        max_distance=max_distance,
        pairs_per_distance=pairs_per_distance,
        seed=seed,
    )
    write_inspection_csv(sampled, inspection_csv)
    print(f"\nWrote {len(sampled)} sampled pairs to {inspection_csv}")
    print(f"Wrote distance/cluster summary to {summary_csv}")

    for d in range(max_distance + 1):
        rows_d = [r for r in sampled if int(r["distance"]) == d]
        out_png = images_dir / f"phash_distance_{d:02d}.png"
        render_contact_sheet(kaggle_root, rows_d, d, out_png)
    print(f"Wrote contact sheets to {images_dir}/ (git-ignored)")


if __name__ == "__main__":
    main()
