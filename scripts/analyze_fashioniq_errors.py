"""Analyze FashionIQ retrieval errors for fine-tuned UniFashion (step 90,000).

CPU only. Reads the verified step-90,000 per-query rankings on all 6,016 FashionIQ
validation queries, computes error breakdowns by category, rank bucket, attribute
family, and rule-based proxy taxonomy, and renders publication-ready visual grids
for the 8 visually verified annotated error cases (Reference, Labeled Target, Top-1..3).
"""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.fashioniq_error_analysis import (
    ANNOTATED_ERROR_CASES,
    CATEGORIES,
    ERROR_TYPE_LABELS_VI,
    EmbeddingLookup,
    classify_misses_proxy,
    gallery_overlap_summary,
    load_galleries,
    rank_bucket,
    sha256_file,
    summarize_errors_by_attribute,
    summarize_errors_by_category,
    terminal_log,
)

ATTR_LABELS_VI = {
    "vague_subjective": "Mơ hồ / Chủ quan",
    "negation": "Phủ định (no/not/less)",
    "fabric_material": "Chất liệu / Bề mặt",
    "subcategory_garment": "Tiểu danh mục / Loại áo-váy",
    "fit_style": "Kiểu dáng / Độ ôm",
    "neckline_collar": "Cổ áo / Cổ váy",
    "pattern_graphic": "Họa tiết / Hình in",
    "length": "Độ dài",
    "color": "Màu sắc",
    "sleeve": "Tay áo / Dây vai",
}

PROXY_LABELS_VI = {
    "wrong_subcategory_proxy": "Tín hiệu sai tiểu danh mục",
    "visually_similar_ref_inertia_proxy": "Giống ảnh tham chiếu (bám ảnh gốc)",
    "visually_similar_plausible_alt_proxy": "Giống target (ứng viên thay thế hợp lý)",
    "wrong_attribute_proxy": "Truy vấn sửa thuộc tính (miss@10)",
    "ambiguous_or_other_proxy": "Mơ hồ / khác",
}

ERROR_TYPE_COLORS = {
    "wrong_subcategory": "#b91c1c",
    "wrong_attribute": "#b45309",
    "visually_similar_wrong": "#1d4ed8",
}


def vn(x, digits=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}".replace(".", ",")


def load_image_from_source(asin, manifest, images_dir=None, data_zip=None):
    rel = manifest[asin]["file"]
    if images_dir is not None and (images_dir / rel).is_file():
        with Image.open(images_dir / rel) as im:
            return im.convert("RGB")
    if data_zip is not None:
        raw = data_zip.read("images/" + rel)
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")
    raise FileNotFoundError(f"Cannot locate image for ASIN {asin} ({rel})")


def pad_thumb(im, size=(220, 260)):
    copy = im.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (248, 248, 248))
    canvas.paste(copy, ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2))
    return canvas


def plot_rank_distribution(df_img, out_path):
    buckets = ["1-10 (Hit@10)", "11-50", "51-200", "201-1000", ">1000"]
    df = df_img.assign(bucket=df_img["target_rank"].map(rank_bucket))
    x = np.arange(len(buckets))
    width = 0.25
    colors = {"dress": "#2563eb", "shirt": "#059669", "toptee": "#d97706"}

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
    for idx, cat in enumerate(CATEGORIES):
        sub = df[df["category"] == cat]
        pcts = [100.0 * float((sub["bucket"] == b).mean()) for b in buckets]
        bars = ax.bar(x + (idx - 1) * width, pcts, width=width, label=cat, color=colors[cat], alpha=0.9)
        for bar, val in zip(bars, pcts):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.1f}%",
                    ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(buckets, fontsize=9.5)
    ax.set_ylabel("Tỷ lệ truy vấn (%)", fontsize=10)
    ax.set_title("Phân bố thứ hạng target của UniFashion step 90.000 theo danh mục (image_score, n = 6.016)",
                 fontsize=11, pad=10)
    ax.set_ylim(0, 62)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_error_by_attribute(attr_df, out_path):
    df = attr_df.sort_values("miss_at_10_pct", ascending=True).reset_index(drop=True)
    labels = [f"{ATTR_LABELS_VI.get(a, a)} (n={n})" for a, n in zip(df["attribute_group"], df["queries"])]
    y = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0), dpi=200, sharey=True)
    bars1 = ax1.barh(y, df["miss_at_10_pct"], color="#dc2626", alpha=0.82, label="Miss@10 (%)")
    ax1.barh(y, df["miss_at_50_pct"], color="#7f1d1d", alpha=0.85, height=0.45, label="Miss@50 (%)")
    for bar, v10, v50 in zip(bars1, df["miss_at_10_pct"], df["miss_at_50_pct"]):
        ax1.text(v10 + 0.8, bar.get_y() + bar.get_height() / 2, f"{v10:.1f}% / {v50:.1f}%",
                 va="center", fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Tỷ lệ lỗi (%) — Miss@10 / Miss@50", fontsize=9.5)
    ax1.set_xlim(0, 95)
    ax1.set_title("Tỷ lệ lỗi theo nhóm thuộc tính trong câu chỉnh sửa", fontsize=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", fontsize=8.5)

    bars2 = ax2.barh(y, df["median_rank_miss10"], color="#2563eb", alpha=0.82)
    for bar, val in zip(bars2, df["median_rank_miss10"]):
        ax2.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"rank {val:.0f}",
                 va="center", fontsize=8)
    ax2.set_xlabel("Trung vị thứ hạng target (nhóm Miss@10)", fontsize=9.5)
    ax2.set_xlim(0, float(df["median_rank_miss10"].max()) * 1.25)
    ax2.set_title("Mức độ trượt sâu khi bỏ lỡ Top-10", fontsize=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Phân tích lỗi UniFashion step 90.000 theo thuộc tính yêu cầu (FashionIQ val, image_score)",
                 fontsize=11.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_annotated_case_panel(cases_rows, manifest, out_path, title, images_dir=None, data_zip=None):
    n = len(cases_rows)
    fig = plt.figure(figsize=(13.6, 4.15 * n + 0.7), dpi=180, facecolor="white")
    outer = fig.add_gridspec(n, 1, hspace=0.22, top=0.955, bottom=0.015, left=0.02, right=0.98)

    for row_i, row in enumerate(cases_rows):
        inner = outer[row_i].subgridspec(3, 5, height_ratios=[0.30, 1.0, 0.24], hspace=0.24, wspace=0.08)

        # Row 0: dedicated header + caption band (well clear of subplot titles below)
        ax_head = fig.add_subplot(inner[0, :])
        ax_head.axis("off")
        err_label = ERROR_TYPE_LABELS_VI[row["error_type"]]
        err_color = ERROR_TYPE_COLORS[row["error_type"]]
        sim_note = ""
        if np.isfinite(row.get("sim_ref_top1", float("nan"))) and np.isfinite(row.get("sim_tgt_top1", float("nan"))):
            sim_note = (
                f" | cos({row['sim_source']}: ref–top1={row['sim_ref_top1']:.2f}, "
                f"tgt–top1={row['sim_tgt_top1']:.2f})"
            )
        header = (
            f"[{row['case_id']}] {err_label} — {row['error_subtype']}  |  "
            f"{row['category']} / {row['triplet_id']} (rank_img={row['target_rank_image_score']}, "
            f"rank_cap={row['target_rank_image_caption_score']}){sim_note}"
        )
        caption_line = f"Mô tả chỉnh sửa: \"{row['text']}\""
        ax_head.text(0.0, 0.98, header, fontsize=9.3, fontweight="bold", color=err_color, va="top", transform=ax_head.transAxes)
        ax_head.text(0.0, 0.56, caption_line, fontsize=8.6, style="italic", color="#0f172a", va="top", transform=ax_head.transAxes)

        # Row 1: 5 product images (Ref, Labeled Target, Top-1, Top-2, Top-3)
        top3 = json.loads(row["top3_json"])
        cols = [
            ("Ảnh tham chiếu", row["candidate"], "#334155"),
            (f"Target chuẩn (rank {row['target_rank_image_score']})", row["target"], "#15803d"),
            ("Top-1 truy xuất", top3[0], "#b91c1c"),
            ("Top-2 truy xuất", top3[1], "#475569"),
            ("Top-3 truy xuất", top3[2], "#475569"),
        ]
        for col_i, (col_title, asin, color) in enumerate(cols):
            ax = fig.add_subplot(inner[1, col_i])
            im = pad_thumb(load_image_from_source(asin, manifest, images_dir=images_dir, data_zip=data_zip))
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.2 if col_i in (1, 2) else 1.0)
            ax.set_title(f"{col_title}\n({asin})", fontsize=8.3, color=color, pad=3)

        # Row 2: dedicated Vietnamese diagnosis band + subtle divider line
        ax_foot = fig.add_subplot(inner[2, :])
        ax_foot.axis("off")
        wrapped = "\n".join(textwrap.wrap("Nhận xét: " + row["diagnosis_vi"], width=136))
        ax_foot.text(0.0, 0.90, wrapped, fontsize=8.4, color="#1e293b", va="top", transform=ax_foot.transAxes)
        if row_i < n - 1:
            ax_foot.axhline(y=0.05, color="#cbd5e1", linewidth=0.9)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def write_weekly_report(output_dir, summary, cat_df, attr_df, proxy_summary, cases_df,
                        embed_metrics=None, report_date="18/12/2026"):
    blob = "https://github.com/okok0814/khoaluantotnghiep/blob/main/"
    overall = cat_df[cat_df["category"] == "overall"].iloc[0]

    cat_lines = []
    for _, r in cat_df.iterrows():
        label = "Tổng cộng (6.016)" if r["category"] == "overall" else r["category"]
        cat_lines.append(
            f"| {label} | {int(r['queries'])} | {int(r['miss_at_10'])} ({vn(r['miss_at_10_pct'])}%) | "
            f"{int(r['miss_at_50'])} ({vn(r['miss_at_50_pct'])}%) | {vn(r['median_rank_miss10'], 1)} | "
            f"{int(r['cap_miss_at_10'])} ({vn(r['cap_miss_at_10_pct'])}%) | {int(r['both_miss_at_10'])} |"
        )

    attr_lines = []
    for _, r in attr_df.iterrows():
        attr_lines.append(
            f"| {ATTR_LABELS_VI.get(r['attribute_group'], r['attribute_group'])} | {int(r['queries'])} "
            f"({vn(r['query_share_pct'], 1)}%) | {vn(r['miss_at_10_pct'])}% | {vn(r['miss_at_50_pct'])}% | "
            f"{vn(r['median_rank_miss10'], 1)} | {vn(r['dress_miss10_pct'], 1)}% / {vn(r['shirt_miss10_pct'], 1)}% / "
            f"{vn(r['toptee_miss10_pct'], 1)}% |"
        )

    proxy_lines = []
    for rec in proxy_summary:
        proxy_lines.append(
            f"| {PROXY_LABELS_VI.get(rec['bucket'], rec['bucket'])} | {rec['count']} | {vn(rec['share_pct'])}% |"
        )

    case_lines = []
    for _, r in cases_df.iterrows():
        case_lines.append(
            f"| {r['case_id']} | {r['category']} | `{r['triplet_id']}` | {ERROR_TYPE_LABELS_VI[r['error_type']]} | "
            f"{int(r['target_rank_image_score'])} / {int(r['target_rank_image_caption_score'])} | "
            f"`{r['text']}` | {r['error_subtype']} |"
        )

    if embed_metrics is not None:
        sil = embed_metrics["cluster_stats"]["silhouette_by_category"]
        sil_all = embed_metrics["cluster_stats"]["silhouette_overall"]
        knn1 = embed_metrics["knn"]["1"]
        knn15 = embed_metrics["knn"]["15"]
        cm15 = knn15["confusion_matrix"]
        ov = embed_metrics["overlap_analysis"]
        tw = embed_metrics["trustworthiness"]
        embed_section = f"""## 4. Trực quan hóa embedding UniFashion step 90.000 bằng t-SNE & UMAP theo danh mục

Trích xuất đặc trưng ảnh mục tiêu (`extract_target_features`, trung bình 32 token Q-Former rồi chuẩn hóa L2 thành vector 256 chiều) trên mẫu phân tầng cố định **3.000 ảnh validation độc quyền** (1.000 `dress`, 1.000 `shirt`, 1.000 `toptee`, seed 42) cùng toàn bộ **121 ảnh giao nhau `shirt ∩ toptee`** bằng đúng checkpoint UniFashion gốc step 90.000 (SHA-256 `{embed_metrics['extraction']['checkpoint_sha256']}`).

- **Độ tách cụm trong không gian 256 chiều (cosine):**
  - Silhouette tổng thể: **{vn(sil_all, 3)}** (`dress`: **{vn(sil['dress'], 3)}**, `shirt`: **{vn(sil['shirt'], 3)}**, `toptee`: **{vn(sil['toptee'], 3)}**).
  - Độ chính xác phân loại danh mục leave-one-out cosine k-NN: **k = 1 đạt {vn(100 * knn1['accuracy'])}%**, **k = 15 đạt {vn(100 * knn15['accuracy'])}%** (`dress`: {vn(100 * knn15['per_class_accuracy']['dress'])}%, `shirt`: {vn(100 * knn15['per_class_accuracy']['shirt'])}%, `toptee`: {vn(100 * knn15['per_class_accuracy']['toptee'])}%).
  - Độ bảo toàn lân cận 2D (Trustworthiness, k = 15): t-SNE = **{vn(tw['tsne'], 3)}**, UMAP = **{vn(tw['umap'], 3)}**.
- **Ma trận nhầm lẫn danh mục trong không gian embedding (15-NN cosine, 1.000 ảnh/nhóm):**

| Danh mục thật \\ Dự đoán 15-NN | `dress` | `shirt` | `toptee` |
|---|---:|---:|---:|
| `dress` | {cm15[0][0]} | {cm15[0][1]} | {cm15[0][2]} |
| `shirt` | {cm15[1][0]} | {cm15[1][1]} | {cm15[1][2]} |
| `toptee` | {cm15[2][0]} | {cm15[2][1]} | {cm15[2][2]} |

- **Vị trí 121 ảnh giao nhau `shirt ∩ toptee`:** theo 15-NN cosine trong không gian 3.000 ảnh độc quyền, có **{ov['knn_counts']['shirt']} ảnh** rơi về cụm `shirt`, **{ov['knn_counts']['toptee']} ảnh** rơi về cụm `toptee` và chỉ **{ov['knn_counts']['dress']} ảnh** gần `dress` — khẳng định ranh giới ngữ nghĩa mờ giữa `shirt` và `toptee` trong FashionIQ, trong khi `dress` tách biệt rõ rệt.

![tsne_umap_by_category.png](tsne_umap_by_category.png)
![embedding_category_confusion.png](embedding_category_confusion.png)
"""
    else:
        embed_section = """## 4. Trực quan hóa embedding UniFashion step 90.000 bằng t-SNE & UMAP theo danh mục

> **Trạng thái:** Chưa có tệp `embeddings/fashioniq_val_embeddings.npz` từ lượt trích xuất GPU Colab. Chạy notebook `notebooks/51_5_FashionIQ_Error_Analysis_tSNE_UMAP.ipynb` trên Colab GPU rồi giải nén minh chứng vào `logs/week51_fashioniq_error_analysis/` để bổ sung số liệu Silhouette, ma trận nhầm lẫn k-NN và hình t-SNE/UMAP.
"""

    ov_counts = summary["gallery_overlaps"]["overlap_counts"]
    text = f"""# Báo cáo tuần 19 (tuần lịch 51) — Phân tích lỗi FashionIQ và trực quan hóa embedding bằng t-SNE / UMAP

**Nhiệm vụ (Diệu):** Phân loại các trường hợp lỗi trên FashionIQ (sai danh mục, sai thuộc tính, giống hình ảnh nhưng sai); trực quan hóa embedding bằng t-SNE/UMAP theo danh mục.
**Sản phẩm bàn giao:** Notebook phân tích lỗi + 8 trường hợp lỗi có chú giải trực quan + biểu đồ phân tích lỗi + hình t-SNE/UMAP theo danh mục.
**Ngày tổng hợp:** {report_date}. **Mô hình phân tích:** UniFashion gốc fine-tune trên FashionIQ, step 90.000 (6.016 truy vấn validation).

## 1. Tổng quan tỷ lệ lỗi trên FashionIQ validation

| Danh mục | Tổng truy vấn | Miss@10 (`image_score`) | Miss@50 (`image_score`) | Trung vị rank (Miss@10) | Miss@10 (`image_caption_score`) | Cả 2 cách đều Miss@10 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cat_lines)}

- Trên phương thức chính `image_score` (không dùng caption gallery lúc suy luận), mô hình bỏ lỡ Top-10 ở **{int(overall['miss_at_10'])} / {int(overall['queries'])} truy vấn ({vn(overall['miss_at_10_pct'])}%)** và bỏ lỡ Top-50 ở **{int(overall['miss_at_50'])} truy vấn ({vn(overall['miss_at_50_pct'])}%)**.
- Trong 3 danh mục, `dress` có tỷ lệ Miss@10 cao nhất (**{vn(cat_df[cat_df.category=='dress'].iloc[0]['miss_at_10_pct'])}%**), tiếp theo là `toptee` (**{vn(cat_df[cat_df.category=='toptee'].iloc[0]['miss_at_10_pct'])}%**) và `shirt` (**{vn(cat_df[cat_df.category=='shirt'].iloc[0]['miss_at_10_pct'])}%**).
- **Lưu ý quan trọng về giao thức đối với lỗi "sai danh mục":** Giao thức FashionIQ chuẩn xếp hạng từng truy vấn trong gallery riêng của chính danh mục đó (`dress`: 3.817 ảnh, `shirt`: 6.346 ảnh, `toptee`: 5.373 ảnh; tổng 15.415 ảnh duy nhất), do đó lỗi nhầm danh mục lớn (`dress` ↔ `shirt`/`toptee`) bị loại trừ về mặt cấu trúc khi chấm Recall@K — ngoại trừ **{ov_counts['shirt__toptee']} ảnh xuất hiện đồng thời trong cả `shirt` và `toptee`** (`dress ∩ shirt = {ov_counts['dress__shirt']}`, `dress ∩ toptee = {ov_counts['dress__toptee']}`). Vì vậy, lỗi *sai danh mục* được phân tích ở hai mức: **(i) sai tiểu danh mục / loại trang phục** ngay trong kết quả truy xuất (ví dụ `night-gown` → đầm dạ hội, `button down` → áo thun in hình) và **(ii) nhầm lẫn danh mục lớn trong không gian embedding hợp nhất** (Mục 4).

![rank_distribution_by_category.png](rank_distribution_by_category.png)

## 2. Định lượng lỗi theo nhóm thuộc tính yêu cầu và phân loại sơ bộ toàn bộ 3.301 lỗi Miss@10

### 2.1. Tỷ lệ lỗi theo nhóm thuộc tính xuất hiện trong câu chỉnh sửa

| Nhóm thuộc tính yêu cầu | Số truy vấn (tỷ lệ) | Miss@10 | Miss@50 | Trung vị rank (Miss@10) | Miss@10 theo danh mục (dress / shirt / toptee) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(attr_lines)}

![error_rate_by_attribute.png](error_rate_by_attribute.png)

### 2.2. Phân loại tự động sơ bộ trên toàn bộ {int(overall['miss_at_10'])} lỗi Miss@10 (tín hiệu proxy, không thay thế kiểm định mắt người)

Sử dụng độ tương đồng ảnh từ **{summary['visual_similarity_source']}** (ngưỡng cosine ≥ 0,85) kết hợp đối chiếu từ khóa tiểu danh mục và thuộc tính giữa câu chỉnh sửa với mô tả gallery của Top-1:

| Nhóm tín hiệu lỗi (ưu tiên loại trừ nhau) | Số truy vấn Miss@10 | Tỷ lệ trên Miss@10 |
|---|---:|---:|
{chr(10).join(proxy_lines)}

## 3. 8 trường hợp lỗi tiêu biểu đã kiểm định trực quan bằng ảnh gốc

Toàn bộ 8 trường hợp dưới đây được chọn từ nhóm **cả `image_score` và `image_caption_score` đều Miss@10**, xuất ảnh thật từ `unifashion_week8_data.zip` và kiểm tra trực tiếp từng bộ 5 ảnh (Ảnh tham chiếu, Target chuẩn, Top-1, Top-2, Top-3):

| Mã | Danh mục | Triplet ID | Loại lỗi chính | Rank (`img` / `cap`) | Câu chỉnh sửa | Cơ chế lỗi quan sát được |
|---|---|---|---|---:|---|---|
{chr(10).join(case_lines)}

![annotated_error_cases_part1.png](annotated_error_cases_part1.png)
![annotated_error_cases_part2.png](annotated_error_cases_part2.png)

{embed_section}

## 5. Giới hạn và ghi nhận chất lượng dữ liệu

- Phân loại tự động ở Mục 2.2 chỉ là **tín hiệu proxy** (dựa trên từ khóa và ngưỡng cosine), không có nhãn lỗi thủ công cho toàn bộ 3.301 truy vấn; kết luận định tính về cơ chế lỗi dựa trên **8 trường hợp đã kiểm định trực quan bằng ảnh thật** ở Mục 3.
- Trong quá trình rà soát ảnh FashionIQ, ghi nhận thêm hai nguồn nhiễu dữ liệu cần nêu rõ trong phần thảo luận khóa luận: (1) một số ảnh danh mục là logo thương hiệu giữ chỗ thay vì ảnh sản phẩm (ví dụ `cap.dress.val_600`, ảnh tham chiếu `B00BG4M4BM` là chữ *"JONES NEW YORK"*), và (2) một số truy vấn có hai câu mô tả mâu thuẫn nhau do người gán nhãn mô tả nhầm ảnh tham chiếu (ví dụ `cap.shirt.val_698`: *"is button-up and plaid. is t shirts with no buttons."*).
- FashionIQ chỉ gán đúng 1 ASIN làm target cho mỗi truy vấn, nên nhiều dự đoán hợp lý về mặt thị giác và văn bản (như trường hợp `E08`) vẫn bị tính là lỗi.

## 6. Tệp minh chứng và cách tái hiện

- Mã nguồn: [src/fashioniq_error_analysis.py]({blob}src/fashioniq_error_analysis.py), [scripts/analyze_fashioniq_errors.py]({blob}scripts/analyze_fashioniq_errors.py), [scripts/extract_fashioniq_error_embeddings.py]({blob}scripts/extract_fashioniq_error_embeddings.py), [scripts/visualize_fashioniq_embeddings.py]({blob}scripts/visualize_fashioniq_embeddings.py), [tests/test_fashioniq_error_analysis.py]({blob}tests/test_fashioniq_error_analysis.py).
- Notebook Colab: [notebooks/51_5_FashionIQ_Error_Analysis_tSNE_UMAP.ipynb]({blob}notebooks/51_5_FashionIQ_Error_Analysis_tSNE_UMAP.ipynb).
- Dữ liệu kết quả: [error_summary_by_category.csv](error_summary_by_category.csv), [error_by_attribute_type.csv](error_by_attribute_type.csv), [error_taxonomy_proxy.csv](error_taxonomy_proxy.csv), [annotated_error_cases.csv](annotated_error_cases.csv), [error_summary.json](error_summary.json), log chạy trong [terminal_logs/](terminal_logs/).

Chạy lại kiểm thử và phân tích lỗi trên CPU:

```powershell
.venv/Scripts/python.exe -B -m pytest tests/test_fashioniq_error_analysis.py -q
.venv/Scripts/python.exe -B scripts/analyze_fashioniq_errors.py --report-date {report_date}
```
"""
    (output_dir / "weekly_report.md").write_text(text, encoding="utf-8")


def run_analysis(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    df_img = pd.read_csv(args.image_score_csv)
    df_cap = pd.read_csv(args.caption_score_csv)
    gallery_captions = json.loads(args.gallery_captions.read_text(encoding="utf-8"))
    galleries = load_galleries(args.galleries_dir)
    overlaps = gallery_overlap_summary(galleries)

    print(f"Loaded image_score ({len(df_img)}) & image_caption_score ({len(df_cap)}) queries", flush=True)
    print(f"Gallery counts: {overlaps['counts']} | unique={overlaps['unique_total']} | overlaps={overlaps['overlap_counts']}", flush=True)

    # Prefer fine-tuned UniFashion embeddings if extracted; otherwise fall back to local CLIP embeddings for proxy similarities.
    visual_bank, sim_source = None, "none"
    if args.unifashion_embeddings is not None and args.unifashion_embeddings.is_file():
        visual_bank = EmbeddingLookup.from_npz(args.unifashion_embeddings, key_field="asins", vec_field="embeddings")
        sim_source = "UniFashion step 90.000 (256-D Q-Former mean)"
    elif args.clip_embeddings is not None and args.clip_embeddings.is_file():
        visual_bank = EmbeddingLookup.from_npz(args.clip_embeddings, key_field="ids", vec_field="embeddings")
        sim_source = "CLIP ViT image embeddings (local fallback)"
    print(f"Visual similarity bank: {sim_source} ({len(visual_bank.keys) if visual_bank else 0} items)", flush=True)

    cat_df = summarize_errors_by_category(df_img, df_cap)
    attr_df = summarize_errors_by_attribute(df_img)
    misses_df = classify_misses_proxy(df_img, gallery_captions, visual_bank=visual_bank)

    cat_df.to_csv(out / "error_summary_by_category.csv", index=False)
    attr_df.to_csv(out / "error_by_attribute_type.csv", index=False)

    proxy_counts = misses_df["primary_proxy_bucket"].value_counts()
    proxy_summary = []
    for bucket, count in proxy_counts.items():
        proxy_summary.append({
            "bucket": bucket,
            "count": int(count),
            "share_pct": 100.0 * float(count) / len(misses_df),
        })
    pd.DataFrame(proxy_summary).to_csv(out / "error_taxonomy_proxy.csv", index=False)

    # Assemble verified 8 annotated error cases from real CSV rows
    img_by_tid = df_img.set_index("triplet_id")
    cap_by_tid = df_cap.set_index("triplet_id")
    case_rows = []
    for spec in ANNOTATED_ERROR_CASES:
        tid = spec["triplet_id"]
        ri = img_by_tid.loc[tid]
        rc = cap_by_tid.loc[tid]
        if ri["category"] != spec["category"] or int(ri["hit@10"]) != 0:
            raise ValueError(f"Annotated case {tid} mismatch with per-query CSV")
        top50 = json.loads(ri["top50"])
        top3 = top50[:3]
        s_rt1 = visual_bank.cosine(ri["candidate"], top3[0]) if visual_bank else float("nan")
        s_tt1 = visual_bank.cosine(ri["target"], top3[0]) if visual_bank else float("nan")
        s_rt = visual_bank.cosine(ri["candidate"], ri["target"]) if visual_bank else float("nan")
        case_rows.append({
            **spec,
            "candidate": ri["candidate"],
            "target": ri["target"],
            "text": ri["text"],
            "target_rank_image_score": int(ri["target_rank"]),
            "target_rank_image_caption_score": int(rc["target_rank"]),
            "top1_image_score": top3[0],
            "top2_image_score": top3[1],
            "top3_image_score": top3[2],
            "top3_json": json.dumps(top3),
            "sim_source": "UniFashion" if "UniFashion" in sim_source else ("CLIP" if visual_bank else "none"),
            "sim_ref_top1": s_rt1,
            "sim_tgt_top1": s_tt1,
            "sim_ref_tgt": s_rt,
        })
    cases_df = pd.DataFrame(case_rows)
    cases_df.drop(columns=["top3_json"]).to_csv(out / "annotated_error_cases.csv", index=False)

    # Charts
    plot_rank_distribution(df_img, out / "rank_distribution_by_category.png")
    plot_error_by_attribute(attr_df, out / "error_rate_by_attribute.png")

    # Visual case strips (4 cases per figure for readability in thesis)
    z = None
    try:
        if args.images_dir is not None and (args.images_dir.parent / "data/images_manifest.json").is_file():
            manifest = json.loads((args.images_dir.parent / "data/images_manifest.json").read_text(encoding="utf-8"))
        elif args.images_manifest is not None and args.images_manifest.is_file():
            manifest = json.loads(args.images_manifest.read_text(encoding="utf-8"))
        else:
            z = zipfile.ZipFile(args.data_zip)
            manifest = json.loads(z.read("data/images_manifest.json"))
        if z is None and args.images_dir is None:
            z = zipfile.ZipFile(args.data_zip)

        render_annotated_case_panel(
            case_rows[:4], manifest, out / "annotated_error_cases_part1.png",
            "Trường hợp lỗi tiêu biểu trên FashionIQ — Phần 1 (E01–E04: Sai tiểu danh mục & Sai thuộc tính)",
            images_dir=args.images_dir, data_zip=z,
        )
        render_annotated_case_panel(
            case_rows[4:], manifest, out / "annotated_error_cases_part2.png",
            "Trường hợp lỗi tiêu biểu trên FashionIQ — Phần 2 (E05–E08: Sai thuộc tính tinh & Giống hình ảnh nhưng sai)",
            images_dir=args.images_dir, data_zip=z,
        )
    finally:
        if z is not None:
            z.close()

    embed_metrics = None
    embed_metrics_path = out / "embedding_cluster_metrics.json"
    if embed_metrics_path.is_file():
        embed_metrics = json.loads(embed_metrics_path.read_text(encoding="utf-8"))

    summary = {
        "task": "Week 19 (calendar week 51): FashionIQ error analysis",
        "report_date": args.report_date,
        "inputs": {
            "image_score_csv": str(args.image_score_csv.relative_to(ROOT)) if args.image_score_csv.is_relative_to(ROOT) else str(args.image_score_csv),
            "image_score_sha256": sha256_file(args.image_score_csv),
            "caption_score_sha256": sha256_file(args.caption_score_csv),
        },
        "visual_similarity_source": sim_source,
        "gallery_overlaps": {
            "counts": overlaps["counts"],
            "unique_total": overlaps["unique_total"],
            "overlap_counts": overlaps["overlap_counts"],
        },
        "by_category": cat_df.to_dict(orient="records"),
        "proxy_taxonomy_miss10": proxy_summary,
        "annotated_cases_count": len(case_rows),
        "annotated_cases_by_type": cases_df["error_type"].value_counts().to_dict(),
    }
    (out / "error_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_weekly_report(out, summary, cat_df, attr_df, proxy_summary, cases_df,
                        embed_metrics=embed_metrics, report_date=args.report_date)

    print("ERROR ANALYSIS SUMMARY:", flush=True)
    for _, r in cat_df.iterrows():
        print(f"  {r['category']:7s} | miss@10={int(r['miss_at_10']):4d}/{int(r['queries'])} ({r['miss_at_10_pct']:.2f}%) | "
              f"miss@50={r['miss_at_50_pct']:.2f}% | median_rank_miss10={r['median_rank_miss10']:.1f}", flush=True)
    print("PROXY TAXONOMY (Miss@10):", {d["bucket"]: d["count"] for d in proxy_summary}, flush=True)
    print("Wrote error analysis artifacts to", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--image-score-csv",
        type=Path,
        default=ROOT / "logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_score_per_query.csv",
    )
    p.add_argument(
        "--caption-score-csv",
        type=Path,
        default=ROOT / "logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_caption_score_per_query.csv",
    )
    p.add_argument(
        "--gallery-captions",
        type=Path,
        default=ROOT / "logs/week41_fashioniq_evaluation/evaluation_data/gallery_captions.json",
    )
    p.add_argument("--galleries-dir", type=Path, default=ROOT / "checkpoints/week8_data/galleries")
    p.add_argument("--images-manifest", type=Path, default=ROOT / "checkpoints/week8_data/images_manifest.json")
    p.add_argument("--images-dir", type=Path, default=None, help="Optional extracted FashionIQ images directory")
    p.add_argument("--data-zip", type=Path, default=ROOT / "checkpoints/unifashion_week8_data.zip")
    p.add_argument("--unifashion-embeddings", type=Path,
                   default=ROOT / "logs/week51_fashioniq_error_analysis/embeddings/fashioniq_val_embeddings.npz")
    p.add_argument("--clip-embeddings", type=Path, default=ROOT / "logs/clip_image_embeddings.npz")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week51_fashioniq_error_analysis")
    p.add_argument("--report-date", default="18/12/2026")
    args = p.parse_args()
    with terminal_log(args.output / "terminal_logs", "ex1-error-analysis"):
        run_analysis(args)


if __name__ == "__main__":
    main()
