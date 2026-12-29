"""Analyze correlation between UniFashion / FashionCLIP embeddings and real H&M purchases.

CPU only. Reads the compact extracted artifacts written by scripts/extract_hm_embeddings.py
(`embeddings/hm_article_embeddings.npz`, `hm_active_articles.csv`, `hm_copurchase_pairs.csv`,
`hm_control_*_pairs.csv`, `hm_temporal_eval_customers.csv`), computes all pair-separation,
PMI/Jaccard rank-correlation, decile-lift, and zero-shot temporal next-week affinity metrics,
renders 3 Vietnamese thesis figures, and writes `weekly_report.md`.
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

from src.hm_embedding_correlation import (
    PAIR_TYPE_LABELS_VI,
    PAIR_TYPE_ORDER,
    REPRESENTATION_LABELS_VI,
    evaluate_representation_on_pairs,
    evaluate_temporal_next_week_affinity,
    l2_normalize,
    sha256_file,
    terminal_log,
)


def vn(x, digits=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}".replace(".", ",")


def p_text(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    if p < 1e-4:
        return "< 0,0001"
    if p < 0.001:
        return "< 0,001"
    return vn(p, 4)


def load_representations(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    article_ids = [str(a) for a in data["article_ids"].tolist()]
    reps = {}
    if "unifashion_image" in data:
        reps["unifashion_image"] = l2_normalize(data["unifashion_image"])
    if "unifashion_text" in data:
        reps["unifashion_text"] = l2_normalize(data["unifashion_text"])
    if "unifashion_image" in reps and "unifashion_text" in reps:
        reps["unifashion_multimodal"] = l2_normalize(reps["unifashion_image"] + reps["unifashion_text"])
    if "fashionclip_image" in data:
        reps["fashionclip_image"] = l2_normalize(data["fashionclip_image"])
    if "fashionclip_text" in data:
        reps["fashionclip_text"] = l2_normalize(data["fashionclip_text"])
    if "fashionclip_image" in reps and "fashionclip_text" in reps:
        reps["fashionclip_multimodal"] = l2_normalize(reps["fashionclip_image"] + reps["fashionclip_text"])
    return article_ids, reps


def plot_similarity_by_pair_type(group_df, out_path):
    reps = [r for r in (
        "unifashion_multimodal", "unifashion_image", "unifashion_text",
        "fashionclip_multimodal", "fashionclip_image", "fashionclip_text",
    ) if r in set(group_df["representation"])]
    short_pair = {
        "same_product_variant": "Cùng mã SP\n(biến thể)",
        "same_group_distinct": "Cùng nhóm\n(khác mã SP)",
        "cross_group_complement": "Khác nhóm\n(mua kèm chéo)",
        "random_same_group": "Ngẫu nhiên\ncùng nhóm",
        "random_global": "Ngẫu nhiên\ntoàn tập",
    }
    colors = {
        "unifashion_multimodal": "#1d4ed8",
        "unifashion_image": "#3b82f6",
        "unifashion_text": "#93c5fd",
        "fashionclip_multimodal": "#047857",
        "fashionclip_image": "#10b981",
        "fashionclip_text": "#6ee7b7",
    }
    x = np.arange(len(PAIR_TYPE_ORDER))
    w = 0.80 / max(len(reps), 1)

    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=200)
    for idx, rep in enumerate(reps):
        sub = group_df[group_df["representation"] == rep].set_index("pair_type")
        vals = [float(sub.loc[pt, "mean_cosine"]) if pt in sub.index else np.nan for pt in PAIR_TYPE_ORDER]
        offset = (idx - (len(reps) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, label=REPRESENTATION_LABELS_VI.get(rep, rep),
                      color=colors.get(rep, "#64748b"), alpha=0.92)
        if rep in ("unifashion_multimodal", "fashionclip_multimodal") or len(reps) <= 2:
            for bar, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}",
                            ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([short_pair[pt] for pt in PAIR_TYPE_ORDER], fontsize=9.5)
    ax.set_ylabel("Độ tương đồng cosine trung bình", fontsize=10)
    ax.set_title("Độ tương đồng embedding theo loại cặp sản phẩm trên H&M (mua cùng giỏ vs đối chứng ngẫu nhiên)",
                 fontsize=11, fontweight="bold", pad=10)
    ax.set_ylim(0, min(1.08, float(group_df["mean_cosine"].max()) + 0.12))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", ncol=2, fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_copurchase_lift_and_correlation(lift_df, corr_df, out_path):
    reps = [r for r in (
        "unifashion_multimodal", "unifashion_image", "unifashion_text",
        "fashionclip_multimodal", "fashionclip_image", "fashionclip_text",
    ) if r in set(lift_df["representation"])]
    styles = {
        "unifashion_multimodal": ("#1d4ed8", "-", "o", 2.2),
        "unifashion_image": ("#3b82f6", "--", "s", 1.5),
        "unifashion_text": ("#60a5fa", ":", "^", 1.5),
        "fashionclip_multimodal": ("#047857", "-", "D", 2.2),
        "fashionclip_image": ("#10b981", "--", "v", 1.5),
        "fashionclip_text": ("#34d399", ":", "P", 1.5),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=200)
    for rep in reps:
        sub = lift_df[lift_df["representation"] == rep].sort_values("decile")
        col, ls, mk, lw = styles.get(rep, ("#475569", "-", "o", 1.5))
        ax1.plot(sub["decile"], sub["lift_vs_base"], color=col, linestyle=ls, marker=mk,
                 linewidth=lw, markersize=5, label=REPRESENTATION_LABELS_VI.get(rep, rep))
    ax1.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=1.0, label="Ngẫu nhiên (Lift = 1,0×)")
    ax1.set_xticks(range(1, 11))
    ax1.set_xlabel("Thập phân vị độ tương đồng cosine (1 = thấp nhất, 10 = cao nhất)", fontsize=9.5)
    ax1.set_ylabel("Hệ số nâng tỷ lệ mua cùng giỏ (Lift vs cơ sở)", fontsize=9.5)
    ax1.set_title("Tỷ lệ mua cùng giỏ theo độ tương đồng (cặp khác mã sản phẩm)", fontsize=10.2)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(frameon=True, facecolor="white", fontsize=7.8, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, -0.18))

    # Right panel: Spearman rho (cosine vs PMI) all vs distinct products
    cdf = corr_df.set_index("representation").loc[reps].reset_index()
    y = np.arange(len(cdf))
    h = 0.36
    ax2.barh(y + h / 2, cdf["spearman_pmi_all"], height=h, color="#2563eb", alpha=0.88,
             label="Toàn bộ cặp mua cùng giỏ")
    ax2.barh(y - h / 2, cdf["spearman_pmi_distinct"], height=h, color="#d97706", alpha=0.88,
             label="Chỉ cặp khác mã SP (bỏ biến thể màu)")
    for i, r in cdf.iterrows():
        ax2.text(max(r["spearman_pmi_all"], 0) + 0.008, i + h / 2, f"{r['spearman_pmi_all']:.3f}",
                 va="center", fontsize=8)
        ax2.text(max(r["spearman_pmi_distinct"], 0) + 0.008, i - h / 2, f"{r['spearman_pmi_distinct']:.3f}",
                 va="center", fontsize=8)
    ax2.axvline(0.0, color="#334155", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels([REPRESENTATION_LABELS_VI.get(r, r) for r in cdf["representation"]], fontsize=8.3)
    ax2.set_xlabel("Hệ số tương quan hạng Spearman ρ (cosine vs PMI)", fontsize=9.5)
    ax2.set_xlim(min(-0.02, float(cdf[["spearman_pmi_all", "spearman_pmi_distinct"]].min().min()) - 0.04),
                 max(0.45, float(cdf[["spearman_pmi_all", "spearman_pmi_distinct"]].max().max()) + 0.14))
    ax2.set_title("Tương quan Spearman giữa cosine và sức mạnh đồng mua (PMI)", fontsize=10.2)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.legend(frameon=True, facecolor="white", fontsize=8, ncol=1,
               loc="upper center", bbox_to_anchor=(0.5, -0.18))

    fig.suptitle("Khám phá tương quan không gian embedding với hành vi đồng mua H&M",
                 fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_temporal_affinity(temp_df, out_path):
    reps = [r for r in (
        "unifashion_multimodal", "unifashion_image", "unifashion_text",
        "fashionclip_multimodal", "fashionclip_image", "fashionclip_text",
    ) if r in set(temp_df["representation"])]
    u_df = temp_df[temp_df["negative_sampling"] == "uniform_random"].set_index("representation").loc[reps]
    p_df = temp_df[temp_df["negative_sampling"] == "popularity_matched"].set_index("representation").loc[reps]

    y = np.arange(len(reps))
    h = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=200, sharey=True)

    ax1.barh(y + h / 2, 100.0 * u_df["pairwise_auc"], height=h, color="#2563eb", alpha=0.88,
             label="Đối chứng ngẫu nhiên đều (100 mẫu âm)")
    ax1.barh(y - h / 2, 100.0 * p_df["pairwise_auc"], height=h, color="#059669", alpha=0.88,
             label="Đối chứng theo độ phổ biến (100 mẫu âm)")
    ax1.axvline(50.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Mức ngẫu nhiên (50%)")
    for i, rep in enumerate(reps):
        ax1.text(100.0 * u_df.loc[rep, "pairwise_auc"] + 0.6, i + h / 2,
                 f"{100.0 * u_df.loc[rep, 'pairwise_auc']:.1f}%", va="center", fontsize=8)
        ax1.text(100.0 * p_df.loc[rep, "pairwise_auc"] + 0.6, i - h / 2,
                 f"{100.0 * p_df.loc[rep, 'pairwise_auc']:.1f}%", va="center", fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([REPRESENTATION_LABELS_VI.get(r, r) for r in reps], fontsize=8.6)
    ax1.set_xlabel("Pairwise Win Rate / AUC (%)", fontsize=9.5)
    ax1.set_xlim(40, max(88.0, 100.0 * float(temp_df["pairwise_auc"].max()) + 10.0))
    ax1.set_title("Xếp hạng sản phẩm mua mới ở Tuần 4 (Pairwise AUC)", fontsize=10.2)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.legend(frameon=True, facecolor="white", fontsize=8, ncol=1,
               loc="upper center", bbox_to_anchor=(0.5, -0.18))

    ax2.barh(y + h / 2, u_df["hit_at_10_pct"], height=h, color="#2563eb", alpha=0.88)
    ax2.barh(y - h / 2, p_df["hit_at_10_pct"], height=h, color="#059669", alpha=0.88)
    rand_h10 = float(u_df["random_hit_at_10_pct"].iloc[0])
    n_cand = int(u_df["n_negatives"].iloc[0]) + 1
    ax2.axvline(rand_h10, color="#dc2626", linestyle="--", linewidth=1.1, label=f"Mức ngẫu nhiên ({rand_h10:.1f}%)")
    for i, rep in enumerate(reps):
        ax2.text(u_df.loc[rep, "hit_at_10_pct"] + 0.5, i + h / 2,
                 f"{u_df.loc[rep, 'hit_at_10_pct']:.1f}%", va="center", fontsize=8)
        ax2.text(p_df.loc[rep, "hit_at_10_pct"] + 0.5, i - h / 2,
                 f"{p_df.loc[rep, 'hit_at_10_pct']:.1f}%", va="center", fontsize=8)
    ax2.set_xlabel(f"Zero-shot Hit@10 trên {n_cand} ứng viên (%)", fontsize=9.5)
    ax2.set_xlim(0, max(45.0, float(temp_df["hit_at_10_pct"].max()) + 10.0))
    ax2.set_title("Zero-shot Hit@10 (không huấn luyện trên H&M)", fontsize=10.2)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)
    ax2.legend(frameon=True, facecolor="white", fontsize=8,
               loc="upper center", bbox_to_anchor=(0.5, -0.18))

    fig.suptitle("Kiểm chứng theo thời gian: tâm lịch sử mua Tuần 1–3 → sản phẩm mua mới Tuần 4",
                 fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_weekly_report(output_dir, ds_summary, extraction, corr_df, group_df, lift_df, temp_df, report_date):
    blob = "https://github.com/okok0814/khoaluantotnghiep/blob/main/"
    win = ds_summary["window"]
    bask = ds_summary["baskets"]
    ptypes = ds_summary["pair_type_counts"]

    primary_rep = "unifashion_multimodal" if "unifashion_multimodal" in set(corr_df["representation"]) else "unifashion_text"
    prim_c = corr_df[corr_df["representation"] == primary_rep].iloc[0]
    prim_t_u = temp_df[(temp_df["representation"] == primary_rep) & (temp_df["negative_sampling"] == "uniform_random")].iloc[0]
    prim_t_p = temp_df[(temp_df["representation"] == primary_rep) & (temp_df["negative_sampling"] == "popularity_matched")].iloc[0]

    # Table 1: cosine similarity by pair type for primary + FashionCLIP control
    piv = group_df.pivot(index="representation", columns="pair_type", values="mean_cosine")
    rep_order = [r for r in (
        "unifashion_multimodal", "unifashion_image", "unifashion_text",
        "fashionclip_multimodal", "fashionclip_image", "fashionclip_text",
    ) if r in piv.index]
    sim_lines = []
    for rep in rep_order:
        vals = [vn(piv.loc[rep, pt], 3) if pt in piv.columns else "—" for pt in PAIR_TYPE_ORDER]
        sim_lines.append(f"| {REPRESENTATION_LABELS_VI.get(rep, rep)} | " + " | ".join(vals) + " |")

    # Table 2: separation AUC & Spearman rho
    corr_lines = []
    for rep in rep_order:
        r = corr_df[corr_df["representation"] == rep].iloc[0]
        corr_lines.append(
            f"| {REPRESENTATION_LABELS_VI.get(rep, rep)} | "
            f"{vn(r['auc_all_vs_random_global'], 3)} [{vn(r['auc_all_vs_random_global_ci95_low'], 3)}; {vn(r['auc_all_vs_random_global_ci95_high'], 3)}] | "
            f"{vn(r['auc_same_group_distinct_vs_same_group_rand'], 3)} | "
            f"{vn(r['auc_cross_group_vs_random_global'], 3)} | "
            f"{vn(r['spearman_pmi_all'], 3)} ({p_text(r['spearman_pmi_all_p'])}) | "
            f"{vn(r['spearman_pmi_distinct'], 3)} ({p_text(r['spearman_pmi_distinct_p'])}) |"
        )

    # Table 3: temporal next-week affinity
    temp_lines = []
    for rep in rep_order:
        ru = temp_df[(temp_df["representation"] == rep) & (temp_df["negative_sampling"] == "uniform_random")].iloc[0]
        rp = temp_df[(temp_df["representation"] == rep) & (temp_df["negative_sampling"] == "popularity_matched")].iloc[0]
        temp_lines.append(
            f"| {REPRESENTATION_LABELS_VI.get(rep, rep)} | "
            f"{vn(100 * ru['pairwise_auc'], 2)}% / {vn(ru['hit_at_10_pct'], 2)}% | "
            f"{vn(100 * rp['pairwise_auc'], 2)}% / {vn(rp['hit_at_10_pct'], 2)}% | "
            f"+{vn(rp['mean_delta'], 3)} ({p_text(rp['wilcoxon_p'])}) |"
        )

    top_lift_prim = lift_df[(lift_df["representation"] == primary_rep) & (lift_df["decile"] == 10)].iloc[0]["lift_vs_base"]
    bot_lift_prim = lift_df[(lift_df["representation"] == primary_rep) & (lift_df["decile"] == 1)].iloc[0]["lift_vs_base"]

    mode_str = "đa phương thức (ảnh 256×256 + mô tả thuộc tính)" if extraction.get("multimodal_images_used") else "văn bản từ metadata sản phẩm"

    text = f"""# Ghi chú khám phá tuần 20 (tuần lịch 52) — Tương quan giữa không gian embedding và dữ liệu mua hàng thực tế trên Dataset 5 (H&M)

**Nhiệm vụ (Diệu):** Ghi chú khám phá ngắn trên Dataset 5 (*H&M Personalized Fashion Recommendations*) — kiểm tra xem không gian embedding đã fine-tune của khóa luận có tương quan với dữ liệu mua hàng thực tế hay không.  
**Phạm vi:** Đây là **phát hiện bổ sung ngắn mang tính khám phá** (*zero-shot*, không huấn luyện trên H&M), **KHÔNG PHẢI** xây dựng hệ gợi ý cá nhân hóa đầy đủ.  
**Ngày tổng hợp:** {report_date}.  
**Mô hình kiểm chứng:** Checkpoint UniFashion gốc fine-tune trên FashionIQ, step 90.000 (SHA-256 `{extraction['checkpoint_sha256']}`), đối chứng với FashionCLIP 2.0 đóng băng (`{extraction['fashionclip_control']['revision'][:12]}`), ở chế độ {mode_str}.

---

## 1. Dữ liệu và thiết lập thực nghiệm khám phá

- **Cửa sổ thời gian thực tế ({win['window_days']} ngày gần nhất của H&M):** từ **{win['start_date']}** đến **{win['end_date']}** (chia theo thời gian: lịch sử **Tuần 1–3** trước `{win['split_date']}` và mục tiêu **Tuần 4** từ `{win['split_date']}` trở đi; không rò rỉ tương lai).
- **Tập sản phẩm khảo sát:** **{win['selected_articles']:,}** mã sản phẩm (`article_id`) hoạt động mạnh nhất trong cửa sổ 28 ngày ({win['window_transactions']:,} giao dịch từ {win['unique_customers_window']:,} khách hàng).
- **Cặp đồng mua trong cùng giỏ hàng (cùng khách hàng, cùng ngày `t_dat`, loại giỏ > {bask['max_basket_size']} món):** từ {bask['n_baskets_total']:,} giỏ hợp lệ ({bask['n_baskets_multi_item']:,} giỏ ≥ 2 món), thu được **{bask['filtered_copurchased_pairs']:,} cặp đồng mua có tần suất ≥ {bask['min_co_count']}**, tách rõ 3 nhóm hành vi:
  1. **Cùng mã sản phẩm (`same_product_variant`):** {ptypes.get('same_product_variant', 0):,} cặp (cùng mẫu áo/quần khác màu hoặc phiên bản).
  2. **Cùng nhóm trang phục, khác mã sản phẩm (`same_group_distinct`):** {ptypes.get('same_group_distinct', 0):,} cặp (hành vi mua sản phẩm thay thế / cùng gu).
  3. **Khác nhóm trang phục (`cross_group_complement`):** {ptypes.get('cross_group_complement', 0):,} cặp (hành vi mua kèm chéo nhóm, ví dụ áo + quần).
- **Hai tập đối chứng không đồng mua:** {ds_summary['control_global_pairs']:,} cặp ngẫu nhiên toàn tập (`random_global`) và {ds_summary['control_same_group_pairs']:,} cặp ngẫu nhiên **trong cùng nhóm trang phục khác mã SP** (`random_same_group`) để loại trừ yếu tố trùng danh mục tầm thường.

---

## 2. Độ tương đồng cosine theo nhóm hành vi đồng mua

| Biểu diễn embedding | Cùng mã SP (biến thể) | Cùng nhóm (khác mã SP) | Khác nhóm (chéo nhóm) | Ngẫu nhiên cùng nhóm | Ngẫu nhiên toàn tập |
|---|---:|---:|---:|---:|---:|
{chr(10).join(sim_lines)}

![Độ tương đồng embedding theo nhóm cặp trên H&M](hm_similarity_by_pair_type.png)

---

## 3. Kiểm định phân tách đồng mua & tương quan hạng (Spearman ρ với PMI)

| Biểu diễn embedding | AUC đồng mua vs ngẫu nhiên [KTC 95%] | AUC cùng nhóm (khác SP) vs ngẫu nhiên cùng nhóm | AUC chéo nhóm vs ngẫu nhiên toàn tập | Spearman ρ vs PMI (toàn bộ cặp) | Spearman ρ vs PMI (bỏ biến thể cùng mã SP) |
|---|---:|---:|---:|---:|---:|
{chr(10).join(corr_lines)}

- Trên biểu diễn chính **{REPRESENTATION_LABELS_VI.get(primary_rep, primary_rep)}**:
  - Phân biệt cặp đồng mua thực tế so với cặp ngẫu nhiên đạt **ROC-AUC = {vn(prim_c['auc_all_vs_random_global'], 3)}** (KTC 95% [{vn(prim_c['auc_all_vs_random_global_ci95_low'], 3)}; {vn(prim_c['auc_all_vs_random_global_ci95_high'], 3)}], Cohen's d = {vn(prim_c['cohens_d_all_vs_global'], 3)}, Mann–Whitney p {p_text(prim_c['mwu_p_all_vs_global'])}).
  - **Kiểm soát chặt cùng nhóm trang phục (khác mã sản phẩm):** vẫn đạt **ROC-AUC = {vn(prim_c['auc_same_group_distinct_vs_same_group_rand'], 3)}** (p {p_text(prim_c['mwu_p_same_group_distinct'])}), chứng tỏ tương quan **không chỉ đến từ trùng danh mục lớn**.
  - **Tương quan sức mạnh đồng mua (PMI):** đạt **Spearman ρ = {vn(prim_c['spearman_pmi_all'], 3)}** (p {p_text(prim_c['spearman_pmi_all_p'])}) trên toàn bộ cặp và vẫn còn **ρ = {vn(prim_c['spearman_pmi_distinct'], 3)}** (p {p_text(prim_c['spearman_pmi_distinct_p'])}) khi loại hoàn toàn các cặp biến thể màu cùng `product_code`.
  - **Hệ số nâng theo thập phân vị (cặp khác mã SP):** nhóm 10% cặp có độ tương đồng cosine cao nhất (thập phân vị 10) có tỷ lệ đồng mua cao gấp **{vn(top_lift_prim, 2)}×** mức cơ sở, so với **{vn(bot_lift_prim, 2)}×** ở thập phân vị 1.

![Hệ số nâng đồng mua và tương quan Spearman](hm_copurchase_lift_and_correlation.png)

---

## 4. Kiểm chứng nhanh theo thời gian (Lịch sử Tuần 1–3 → Sản phẩm mua mới Tuần 4)

Đánh giá *zero-shot* trên **{int(prim_t_u['customers']):,} khách hàng** (mỗi khách hàng có ≥ 1 giao dịch ở Tuần 1–3 và ≥ 1 sản phẩm **chưa từng mua trong Tuần 1–3** ở Tuần 4), đối chiếu tâm embedding lịch sử với sản phẩm mua mới thực tế cùng **100 sản phẩm âm** (hai chế độ: ngẫu nhiên đều và lấy mẫu theo độ phổ biến Tuần 1–3; mức ngẫu nhiên: AUC = 50,00%, Hit@10 = 9,90%):

| Biểu diễn embedding | Ngẫu nhiên đều (AUC / Hit@10) | Theo độ phổ biến (AUC / Hit@10) | Chênh lệch cosine TB (vs phổ biến, Wilcoxon p) |
|---|---:|---:|---:|
{chr(10).join(temp_lines)}

![Kiểm chứng theo thời gian trên H&M](hm_temporal_next_purchase_affinity.png)

---

## 5. Thảo luận ngắn và giới hạn (liên kết với mạch nghiên cứu của khóa luận)

1. **Có tương quan thực chất nhưng mang tính *tương đồng thị giác–ngữ nghĩa* mạnh hơn là *phối đồ bổ trợ*:** Không gian embedding UniFashion step 90.000 (và FashionCLIP) cho tín hiệu mạnh nhất với các **biến thể cùng mẫu** (`same_product_variant`) và **sản phẩm thay thế cùng gu trong cùng nhóm** (`same_group_distinct`), nhưng yếu hơn rõ rệt ở **mua kèm chéo nhóm** (`cross_group_complement`). Phát hiện này nhất quán hoàn toàn với kết quả Tuần 18 (Tuần 50): embedding tối ưu cho *tìm kiếm tương đồng có điều kiện* chưa tự động giải quyết bài toán *phối đồ bổ trợ* (complementary compatibility) mà cần tín hiệu cộng tác/phối đồ chuyên biệt.
2. **Giá trị thực tiễn cho hướng phát triển:** Ngay cả ở chế độ *zero-shot* không huấn luyện trên H&M và kiểm soát theo độ phổ biến, tâm embedding lịch sử Tuần 1–3 của **{REPRESENTATION_LABELS_VI.get(primary_rep, primary_rep)}** vẫn xếp hạng sản phẩm mua mới ở Tuần 4 cao hơn ngẫu nhiên rõ rệt (**AUC = {vn(100 * prim_t_p['pairwise_auc'], 2)}%**, **Hit@10 = {vn(prim_t_p['hit_at_10_pct'], 2)}%** so với mức ngẫu nhiên 9,90%, Wilcoxon p {p_text(prim_t_p['wilcoxon_p'])}). Điều này gợi ý biểu diễn đa phương thức của khóa luận có thể dùng làm đặc trưng nội dung cho bài toán cold-start khi kết hợp với tín hiệu cộng tác trong tương lai.
3. **Giới hạn:** Chỉ khảo sát cửa sổ 28 ngày gần nhất và top {win['selected_articles']:,} sản phẩm hoạt động mạnh nhất; đây là kiểm chứng tương quan *zero-shot*, không thay thế đánh giá hệ gợi ý cá nhân hóa (MAP@12 trên toàn bộ 105k sản phẩm) và không phải mục tiêu chính của khóa luận.

---

## 6. Mã nguồn và bằng chứng kiểm chứng

- Mã nguồn: [src/hm_embedding_correlation.py]({blob}src/hm_embedding_correlation.py), [scripts/extract_hm_embeddings.py]({blob}scripts/extract_hm_embeddings.py) (GPU), [scripts/analyze_hm_correlation.py]({blob}scripts/analyze_hm_correlation.py) (CPU), [tests/test_hm_embedding_correlation.py]({blob}tests/test_hm_embedding_correlation.py).
- Notebook Colab: [notebooks/52_4_HM_Embedding_Purchase_Correlation.ipynb]({blob}notebooks/52_4_HM_Embedding_Purchase_Correlation.ipynb).
- Minh chứng số liệu: [pair_group_similarity.csv](pair_group_similarity.csv), [copurchase_correlation_summary.csv](copurchase_correlation_summary.csv), [similarity_lift_bins.csv](similarity_lift_bins.csv), [temporal_next_week_affinity.csv](temporal_next_week_affinity.csv), [correlation_summary.json](correlation_summary.json), [embeddings/extraction_manifest.json](embeddings/extraction_manifest.json), log sống trong [terminal_logs/](terminal_logs/).

Lệnh chạy lại phần phân tích trên CPU (từ embedding và bảng giao dịch rút gọn đã lưu):

```powershell
.venv/Scripts/python.exe -B -m pytest tests/test_hm_embedding_correlation.py -q
.venv/Scripts/python.exe -B scripts/analyze_hm_correlation.py --report-date {report_date}
```

---

## 7. Đoạn tóm tắt dùng cho biểu mẫu báo cáo tuần

Trong tuần 52 (tuần 20 kế hoạch), đã thực hiện ghi chú khám phá ngắn trên Dataset 5 (*H&M Personalized Fashion Recommendations*) nhằm kiểm tra xem không gian embedding đã fine-tune của khóa luận (UniFashion step 90.000, đối chứng với FashionCLIP 2.0 đóng băng) có tương quan với hành vi mua hàng thực tế hay không, mà không huấn luyện hệ gợi ý cá nhân hóa. Trên cửa sổ 28 ngày gần nhất (`{win['start_date']}`–`{win['end_date']}`) gồm {win['selected_articles']:,} sản phẩm hoạt động mạnh nhất và {bask['filtered_copurchased_pairs']:,} cặp đồng mua cùng giỏ (tần suất ≥ {bask['min_co_count']}), biểu diễn **{REPRESENTATION_LABELS_VI.get(primary_rep, primary_rep)}** phân biệt rõ cặp đồng mua so với cặp ngẫu nhiên (**ROC-AUC = {vn(prim_c['auc_all_vs_random_global'], 3)}**, p {p_text(prim_c['mwu_p_all_vs_global'])}), giữ vững tín hiệu ngay cả khi kiểm soát trong cùng nhóm trang phục khác mã sản phẩm (**AUC = {vn(prim_c['auc_same_group_distinct_vs_same_group_rand'], 3)}**), và có tương quan dương có ý nghĩa với sức mạnh đồng mua PMI (**Spearman ρ = {vn(prim_c['spearman_pmi_all'], 3)}** trên toàn bộ cặp; **ρ = {vn(prim_c['spearman_pmi_distinct'], 3)}** khi loại biến thể cùng mã sản phẩm). Ở kiểm chứng theo thời gian (*zero-shot* Tuần 1–3 → sản phẩm mua mới Tuần 4 trên {int(prim_t_p['customers']):,} khách hàng với đối chứng theo độ phổ biến), tâm embedding lịch sử đạt **Pairwise AUC = {vn(100 * prim_t_p['pairwise_auc'], 2)}%** và **Hit@10 = {vn(prim_t_p['hit_at_10_pct'], 2)}%** (so với ngẫu nhiên 9,90%, Wilcoxon p {p_text(prim_t_p['wilcoxon_p'])}). Tương quan tập trung mạnh nhất ở sản phẩm thay thế/cùng gu trong cùng danh mục và yếu hơn ở mua kèm chéo nhóm, phù hợp với phát hiện về giới hạn phối đồ bổ trợ ở tuần 18.
"""
    (output_dir / "weekly_report.md").write_text(text, encoding="utf-8")


def analyze(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    npz_path = args.embeddings / "hm_article_embeddings.npz"
    manifest_path = args.embeddings / "extraction_manifest.json"
    extraction = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(npz_path) != extraction["embeddings_sha256"]:
        raise ValueError("hm_article_embeddings.npz SHA-256 differs from extraction_manifest.json")

    article_ids, reps = load_representations(npz_path)
    art_df = pd.read_csv(out / "hm_active_articles.csv", dtype={"article_id": str, "product_code": str})
    copurchase_df = pd.read_csv(out / "hm_copurchase_pairs.csv", dtype={"article_a": str, "article_b": str})
    ctrl_global_df = pd.read_csv(out / "hm_control_global_pairs.csv", dtype={"article_a": str, "article_b": str})
    ctrl_same_group_df = pd.read_csv(out / "hm_control_same_group_pairs.csv", dtype={"article_a": str, "article_b": str})
    temporal_df = pd.read_csv(out / "hm_temporal_eval_customers.csv", dtype={"customer_id": str, "target_article": str})
    ds_summary = json.loads((out / "hm_dataset_summary.json").read_text(encoding="utf-8"))

    if art_df["article_id"].tolist() != article_ids:
        raise ValueError("Article ID order mismatch between hm_active_articles.csv and hm_article_embeddings.npz")

    print(f"Loaded {len(article_ids)} articles, {len(reps)} representations: {list(reps)}", flush=True)
    print(f"Pairs: co-purchased={len(copurchase_df)}, global_ctrl={len(ctrl_global_df)}, "
          f"same_group_ctrl={len(ctrl_same_group_df)} | temporal_customers={len(temporal_df)}", flush=True)

    pop_weights = np.maximum(art_df["tx_count_hist_21d"].values.astype(np.float64), 1.0)

    corr_rows, group_rows, lift_rows, temp_rows = [], [], [], []
    for rep_name, vecs in reps.items():
        summary, g_rows, l_rows = evaluate_representation_on_pairs(
            rep_name, vecs, article_ids, copurchase_df, ctrl_global_df, ctrl_same_group_df,
            n_boot=args.bootstrap_replicates, seed=args.seed,
        )
        t_rows = evaluate_temporal_next_week_affinity(
            rep_name, vecs, article_ids, temporal_df, pop_weights,
            n_negatives=args.temporal_negatives, seed=args.seed,
        )
        corr_rows.append(summary)
        group_rows.extend(g_rows)
        lift_rows.extend(l_rows)
        temp_rows.extend(t_rows)
        print(
            f"  {rep_name:22s} | AUC(all)={summary['auc_all_vs_random_global']:.3f} | "
            f"AUC(same_grp)={summary['auc_same_group_distinct_vs_same_group_rand']:.3f} | "
            f"rho_PMI(all/dist)={summary['spearman_pmi_all']:.3f}/{summary['spearman_pmi_distinct']:.3f} | "
            f"temp_AUC(pop)={100 * t_rows[1]['pairwise_auc']:.1f}%",
            flush=True,
        )

    corr_df = pd.DataFrame(corr_rows)
    group_df = pd.DataFrame(group_rows)
    lift_df = pd.DataFrame(lift_rows)
    temp_df = pd.DataFrame(temp_rows)

    corr_df.to_csv(out / "copurchase_correlation_summary.csv", index=False)
    group_df.to_csv(out / "pair_group_similarity.csv", index=False)
    lift_df.to_csv(out / "similarity_lift_bins.csv", index=False)
    temp_df.to_csv(out / "temporal_next_week_affinity.csv", index=False)

    plot_similarity_by_pair_type(group_df, out / "hm_similarity_by_pair_type.png")
    plot_copurchase_lift_and_correlation(lift_df, corr_df, out / "hm_copurchase_lift_and_correlation.png")
    plot_temporal_affinity(temp_df, out / "hm_temporal_next_purchase_affinity.png")

    full_json = {
        "task": "Week 20 (calendar week 52): H&M embedding-purchase correlation note",
        "report_date": args.report_date,
        "dataset_summary": ds_summary,
        "extraction": {
            "checkpoint": extraction["checkpoint"],
            "checkpoint_sha256": extraction["checkpoint_sha256"],
            "embeddings_sha256": extraction["embeddings_sha256"],
            "multimodal_images_used": extraction["multimodal_images_used"],
            "fashionclip_control": extraction["fashionclip_control"],
        },
        "copurchase_correlation": corr_rows,
        "temporal_next_week_affinity": temp_rows,
    }
    (out / "correlation_summary.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")
    write_weekly_report(out, ds_summary, extraction, corr_df, group_df, lift_df, temp_df, args.report_date)
    print("Wrote H&M correlation analysis artifacts and weekly_report.md to", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeddings", type=Path, default=ROOT / "logs/week52_hm_embedding_correlation/embeddings")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week52_hm_embedding_correlation")
    p.add_argument("--bootstrap-replicates", type=int, default=400)
    p.add_argument("--temporal-negatives", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-date", default="29/12/2026")
    args = p.parse_args()
    with terminal_log(args.output / "terminal_logs", "ex2-analyze-hm-correlation"):
        analyze(args)


if __name__ == "__main__":
    main()
