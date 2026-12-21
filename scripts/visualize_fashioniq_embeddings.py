"""Compute t-SNE & UMAP projections and category cluster diagnostics on UniFashion embeddings.

CPU only (requires scikit-learn and umap-learn). Reads
`embeddings/fashioniq_val_embeddings.npz` produced by
`scripts/extract_fashioniq_error_embeddings.py`, computes exact 256-D cosine cluster
metrics (Silhouette, leave-one-out k-NN accuracy & 3x3 confusion matrix, centroid
similarity, shirt∩toptee overlap placement), projects into 2D via both t-SNE and UMAP,
and writes publication-ready PNG figures + CSV/JSON evidence.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.fashioniq_error_analysis import (
    CATEGORIES,
    classify_overlap_items,
    cosine_cluster_statistics,
    cosine_knn_evaluation,
    sha256_file,
    terminal_log,
)

CAT_STYLE = {
    "dress": {"color": "#2563eb", "label": "dress (n=1.000)", "marker": "o"},
    "shirt": {"color": "#059669", "label": "shirt (n=1.000)", "marker": "o"},
    "toptee": {"color": "#d97706", "label": "toptee (n=1.000)", "marker": "o"},
}


def draw_scatter(ax, coords, categories, groups, title, subtitle):
    ex_mask = groups == "stratified_exclusive"
    ov_mask = groups == "category_overlap"

    for cat in CATEGORIES:
        mask = ex_mask & (categories == cat)
        st = CAT_STYLE[cat]
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=11, alpha=0.58, linewidths=0,
            color=st["color"], label=f"{cat} (n={int(mask.sum())})",
        )
    if ov_mask.any():
        ax.scatter(
            coords[ov_mask, 0], coords[ov_mask, 1],
            s=28, alpha=0.88, marker="x", linewidths=1.0,
            color="#111827", label=f"shirt ∩ toptee (n={int(ov_mask.sum())})",
        )

    ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, pad=8)
    ax.set_xlabel("Chiều 1", fontsize=9)
    ax.set_ylabel("Chiều 2", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.22)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=8.5, markerscale=1.4, loc="best")


def plot_single_projection(coords, categories, groups, title, subtitle, out_path):
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=220)
    draw_scatter(ax, coords, categories, groups, title, subtitle)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_side_by_side(tsne_xy, umap_xy, categories, groups, metrics, out_path):
    sil = metrics["cluster_stats"]["silhouette_overall"]
    acc15 = 100.0 * metrics["knn"]["15"]["accuracy"]
    tw_tsne = metrics["trustworthiness"]["tsne"]
    tw_umap = metrics["trustworthiness"]["umap"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.0), dpi=220)
    draw_scatter(
        ax1, tsne_xy, categories, groups,
        "t-SNE (cosine, perplexity=30)",
        f"Trustworthiness@15 = {tw_tsne:.3f}",
    )
    draw_scatter(
        ax2, umap_xy, categories, groups,
        "UMAP (cosine, n_neighbors=15, min_dist=0.1)",
        f"Trustworthiness@15 = {tw_umap:.3f}",
    )
    fig.suptitle(
        f"Không gian embedding UniFashion step 90.000 trên FashionIQ val theo danh mục "
        f"(256-D cosine Silhouette = {sil:.3f} | 15-NN Acc = {acc15:.2f}%)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_knn_confusion(cm, acc, out_path):
    cm = np.asarray(cm, dtype=np.float64)
    row_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=220)
    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Tỷ lệ dự đoán theo hàng (%)", fontsize=9)

    ax.set_xticks(range(len(CATEGORIES)))
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_xticklabels(CATEGORIES, fontsize=10)
    ax.set_yticklabels(CATEGORIES, fontsize=10)
    ax.set_xlabel("Danh mục dự đoán bởi 15-NN (cosine, 256-D)", fontsize=9.5)
    ax.set_ylabel("Danh mục chuẩn (FashionIQ exclusive val)", fontsize=9.5)
    ax.set_title(f"Ma trận nhầm lẫn danh mục trong không gian embedding\n(15-NN LOO Accuracy = {100 * acc:.2f}%)",
                 fontsize=10.5, pad=8)

    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            val = row_pct[i, j]
            cnt = int(cm[i, j])
            color = "white" if val >= 55 else "#0f172a"
            ax.text(j, i, f"{val:.1f}%\n({cnt})", ha="center", va="center",
                    fontsize=9.5, fontweight="bold" if i == j else "normal", color=color)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def visualize(args):
    from sklearn.manifold import TSNE, trustworthiness
    import umap

    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    npz_path = args.embeddings / "fashioniq_val_embeddings.npz"
    manifest_path = args.embeddings / "extraction_manifest.json"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing extracted embeddings: {npz_path}")
    extraction = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(npz_path) != extraction["embeddings_sha256"]:
        raise ValueError("fashioniq_val_embeddings.npz SHA-256 differs from extraction_manifest.json")

    data = np.load(npz_path, allow_pickle=True)
    asins = data["asins"].astype(str)
    categories = data["categories"].astype(str)
    groups = data["sample_groups"].astype(str)
    vectors = data["embeddings"].astype(np.float32)

    # Filter to visualization set: 3,000 stratified exclusive items + 121 shirt∩toptee overlaps.
    viz_mask = np.isin(groups, ["stratified_exclusive", "category_overlap"])
    ex_mask = groups == "stratified_exclusive"
    ov_mask = groups == "category_overlap"

    print(f"Loaded {len(asins)} embeddings dim={vectors.shape[1]} | "
          f"exclusive={int(ex_mask.sum())} | overlap={int(ov_mask.sum())}", flush=True)

    # 1) Exact 256-D cosine cluster statistics on the 3,000 exclusive items
    ex_vecs = vectors[ex_mask]
    ex_cats = categories[ex_mask]
    cluster_stats = cosine_cluster_statistics(ex_vecs, ex_cats, class_order=CATEGORIES)
    knn_raw = cosine_knn_evaluation(ex_vecs, ex_cats, ks=(1, 5, 15), class_order=CATEGORIES)
    knn_results = {str(k): v for k, v in knn_raw.items()}
    overlap_analysis = classify_overlap_items(ex_vecs, ex_cats, vectors[ov_mask], k=15, class_order=CATEGORIES)

    print(f"256-D Cosine Silhouette: overall={cluster_stats['silhouette_overall']:.4f} | "
          f"by_cat={cluster_stats['silhouette_by_category']}", flush=True)
    for k_str, res in knn_results.items():
        print(f"LOO {k_str}-NN accuracy={100 * res['accuracy']:.2f}% | per_class={res['per_class_accuracy']}", flush=True)
    print(f"Overlap (shirt∩toptee, n={overlap_analysis['count']}): 15-NN={overlap_analysis['knn_counts']} | "
          f"centroid={overlap_analysis['nearest_centroid_counts']}", flush=True)

    # 2) Fit t-SNE and UMAP on all viz items (exclusive + overlap)
    viz_vecs = vectors[viz_mask]
    viz_cats = categories[viz_mask]
    viz_groups = groups[viz_mask]
    viz_asins = asins[viz_mask]

    print(f"Running t-SNE (perplexity={args.tsne_perplexity}, metric=cosine, seed={args.seed})...", flush=True)
    tsne_kwargs = dict(
        n_components=2,
        perplexity=args.tsne_perplexity,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=args.seed,
    )
    tsne_xy = TSNE(**tsne_kwargs).fit_transform(viz_vecs)

    print(f"Running UMAP (n_neighbors={args.umap_neighbors}, min_dist={args.umap_min_dist}, metric=cosine, seed={args.seed})...", flush=True)
    umap_xy = umap.UMAP(
        n_components=2,
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        metric="cosine",
        random_state=args.seed,
    ).fit_transform(viz_vecs)

    # Trustworthiness on the 3,000 exclusive items
    ex_in_viz = viz_groups == "stratified_exclusive"
    tw_tsne = float(trustworthiness(viz_vecs[ex_in_viz], tsne_xy[ex_in_viz], n_neighbors=15, metric="cosine"))
    tw_umap = float(trustworthiness(viz_vecs[ex_in_viz], umap_xy[ex_in_viz], n_neighbors=15, metric="cosine"))
    print(f"2D Trustworthiness (k=15, cosine): t-SNE={tw_tsne:.4f} | UMAP={tw_umap:.4f}", flush=True)

    # 3) Save coordinates & structured tables
    coords_df = pd.DataFrame({
        "asin": viz_asins,
        "category": viz_cats,
        "sample_group": viz_groups,
        "tsne_x": tsne_xy[:, 0],
        "tsne_y": tsne_xy[:, 1],
        "umap_x": umap_xy[:, 0],
        "umap_y": umap_xy[:, 1],
    })
    coords_df.to_csv(out / "embedding_coordinates.csv", index=False)

    sil_rows = [
        {
            "category": cat,
            "silhouette_cosine": cluster_stats["silhouette_by_category"][cat],
            "intra_category_cosine": cluster_stats["intra_category_cosine_by_category"][cat],
            "knn1_accuracy": knn_results["1"]["per_class_accuracy"][cat],
            "knn5_accuracy": knn_results["5"]["per_class_accuracy"][cat],
            "knn15_accuracy": knn_results["15"]["per_class_accuracy"][cat],
        }
        for cat in CATEGORIES
    ]
    sil_rows.append({
        "category": "overall",
        "silhouette_cosine": cluster_stats["silhouette_overall"],
        "intra_category_cosine": cluster_stats["intra_category_cosine_mean"],
        "knn1_accuracy": knn_results["1"]["accuracy"],
        "knn5_accuracy": knn_results["5"]["accuracy"],
        "knn15_accuracy": knn_results["15"]["accuracy"],
    })
    pd.DataFrame(sil_rows).to_csv(out / "embedding_silhouette_by_category.csv", index=False)

    cm15 = knn_results["15"]["confusion_matrix"]
    cm_df = pd.DataFrame(cm15, index=[f"true_{c}" for c in CATEGORIES], columns=[f"pred_{c}" for c in CATEGORIES])
    cm_df.to_csv(out / "embedding_knn_confusion.csv")

    metrics = {
        "task": "Week 19 (calendar week 51): FashionIQ embedding visualization (t-SNE / UMAP)",
        "extraction": {
            "checkpoint": extraction["checkpoint"],
            "checkpoint_sha256": extraction["checkpoint_sha256"],
            "embeddings_sha256": extraction["embeddings_sha256"],
            "embedding_dim": extraction["encoder"]["embedding_dim"],
            "exclusive_items": int(ex_mask.sum()),
            "overlap_items": int(ov_mask.sum()),
        },
        "projection_params": {
            "seed": int(args.seed),
            "tsne_perplexity": float(args.tsne_perplexity),
            "umap_neighbors": int(args.umap_neighbors),
            "umap_min_dist": float(args.umap_min_dist),
            "metric": "cosine",
        },
        "cluster_stats": cluster_stats,
        "knn": knn_results,
        "overlap_analysis": overlap_analysis,
        "trustworthiness": {"k": 15, "tsne": tw_tsne, "umap": tw_umap},
    }
    (out / "embedding_cluster_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # 4) Render figures
    plot_single_projection(
        tsne_xy, viz_cats, viz_groups,
        "Trực quan hóa t-SNE không gian embedding UniFashion step 90.000 (FashionIQ val)",
        f"256-D cosine | perplexity={args.tsne_perplexity} | Silhouette={cluster_stats['silhouette_overall']:.3f} | "
        f"15-NN={100 * knn_results['15']['accuracy']:.1f}% | Trustworthiness={tw_tsne:.3f}",
        out / "tsne_by_category.png",
    )
    plot_single_projection(
        umap_xy, viz_cats, viz_groups,
        "Trực quan hóa UMAP không gian embedding UniFashion step 90.000 (FashionIQ val)",
        f"256-D cosine | n_neighbors={args.umap_neighbors}, min_dist={args.umap_min_dist} | "
        f"Silhouette={cluster_stats['silhouette_overall']:.3f} | 15-NN={100 * knn_results['15']['accuracy']:.1f}% | "
        f"Trustworthiness={tw_umap:.3f}",
        out / "umap_by_category.png",
    )
    plot_side_by_side(tsne_xy, umap_xy, viz_cats, viz_groups, metrics, out / "tsne_umap_by_category.png")
    plot_knn_confusion(cm15, knn_results["15"]["accuracy"], out / "embedding_category_confusion.png")
    print("Wrote t-SNE/UMAP figures and cluster metrics to", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", type=Path, default=ROOT / "logs/week51_fashioniq_error_analysis/embeddings")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week51_fashioniq_error_analysis")
    p.add_argument("--tsne-perplexity", type=float, default=30.0)
    p.add_argument("--umap-neighbors", type=int, default=15)
    p.add_argument("--umap-min-dist", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    with terminal_log(args.output / "terminal_logs", "ex3-visualize-embeddings"):
        visualize(args)


if __name__ == "__main__":
    main()
