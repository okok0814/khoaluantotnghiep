"""CPU unit tests for Week 20 (Week 52) H&M embedding-purchase correlation analysis."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hm_embedding_correlation import (
    build_copurchase_pairs,
    build_hm_article_text,
    build_temporal_eval_table,
    evaluate_representation_on_pairs,
    evaluate_temporal_next_week_affinity,
    index_hm_images,
    l2_normalize,
    mann_whitney_u_test,
    normalize_article_id,
    roc_auc_score_binary,
    sample_control_pairs,
    select_active_hm_window,
    sha256_file,
    spearman_rho_with_p,
    wilcoxon_signed_rank_p,
)


def test_normalize_article_id_and_image_indexing(tmp_path):
    assert normalize_article_id(108775015) == "0108775015"
    assert normalize_article_id("0108775015") == "0108775015"
    assert normalize_article_id("108775015.0") == "0108775015"

    sub = tmp_path / "010"
    sub.mkdir()
    (sub / "0108775015.jpg").write_bytes(b"fake")
    (tmp_path / "108775044.png").write_bytes(b"fake")
    (tmp_path / "readme.txt").write_text("ignore")
    idx = index_hm_images(tmp_path)
    assert set(idx.keys()) == {"0108775015", "0108775044"}


def test_build_hm_article_text_handles_missing_detail():
    row = {
        "article_id": "0108775015",
        "index_group_name": "Ladieswear",
        "colour_group_name": "Black",
        "graphical_appearance_name": "Solid",
        "product_type_name": "Vest top",
        "prod_name": "Strap top",
        "detail_desc": float("nan"),
    }
    txt = build_hm_article_text(row)
    assert "Ladieswear Black Solid Vest top" in txt
    assert "Strap top" in txt
    assert "nan" not in txt.lower()


def test_pure_numpy_statistics_match_known_values():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    rho, p = spearman_rho_with_p(x, y)
    assert np.isclose(rho, 1.0)
    assert p == 0.0

    pos = np.array([0.8, 0.9, 0.85, 0.95])
    neg = np.array([0.1, 0.2, 0.15, 0.3])
    assert np.isclose(roc_auc_score_binary(pos, neg), 1.0)
    res = mann_whitney_u_test(pos, neg)
    assert np.isclose(res["auc"], 1.0)
    assert res["cohens_d"] > 3.0
    assert res["p_value"] < 0.05

    wp = wilcoxon_signed_rank_p(np.array([0.2, 0.3, 0.15, 0.25, 0.1, 0.18, 0.22, 0.19, 0.14, 0.21]))
    assert wp < 0.01


def test_window_selection_copurchase_controls_and_temporal_no_leakage():
    articles = pd.DataFrame([
        {"article_id": 1001, "product_code": 10, "prod_name": "A", "product_type_name": "T-shirt",
         "product_group_name": "Garment Upper body", "graphical_appearance_name": "Solid",
         "colour_group_name": "Black", "index_group_name": "Ladieswear", "section_name": "S",
         "garment_group_name": "Jersey", "detail_desc": "Black tee"},
        {"article_id": 1002, "product_code": 10, "prod_name": "A white", "product_type_name": "T-shirt",
         "product_group_name": "Garment Upper body", "graphical_appearance_name": "Solid",
         "colour_group_name": "White", "index_group_name": "Ladieswear", "section_name": "S",
         "garment_group_name": "Jersey", "detail_desc": "White tee"},
        {"article_id": 1003, "product_code": 11, "prod_name": "B", "product_type_name": "Blouse",
         "product_group_name": "Garment Upper body", "graphical_appearance_name": "Stripe",
         "colour_group_name": "Blue", "index_group_name": "Ladieswear", "section_name": "S",
         "garment_group_name": "Blouses", "detail_desc": "Blue blouse"},
        {"article_id": 2001, "product_code": 20, "prod_name": "C", "product_type_name": "Trousers",
         "product_group_name": "Garment Lower body", "graphical_appearance_name": "Solid",
         "colour_group_name": "Black", "index_group_name": "Ladieswear", "section_name": "S",
         "garment_group_name": "Trousers", "detail_desc": "Black trousers"},
    ])
    tx_rows = []
    # History dates: 2020-09-01..2020-09-14 (within 28d window ending 2020-09-22)
    for c in range(1, 6):
        tx_rows.append({"t_dat": "2020-09-05", "customer_id": f"u{c}", "article_id": 1001})
        tx_rows.append({"t_dat": "2020-09-05", "customer_id": f"u{c}", "article_id": 1002})  # same_product_variant
        tx_rows.append({"t_dat": "2020-09-06", "customer_id": f"u{c}", "article_id": 1001})
        tx_rows.append({"t_dat": "2020-09-06", "customer_id": f"u{c}", "article_id": 1003})  # same_group_distinct
        tx_rows.append({"t_dat": "2020-09-07", "customer_id": f"u{c}", "article_id": 1001})
        tx_rows.append({"t_dat": "2020-09-07", "customer_id": f"u{c}", "article_id": 2001})  # cross_group_complement
    # Future date: 2020-09-22 (u1 buys repeat 1001 + novel 2001? u1 already bought 2001, so test u6)
    tx_rows.append({"t_dat": "2020-09-05", "customer_id": "u6", "article_id": 1001})
    tx_rows.append({"t_dat": "2020-09-22", "customer_id": "u6", "article_id": 1001})  # repeat (must be skipped)
    tx_rows.append({"t_dat": "2020-09-22", "customer_id": "u6", "article_id": 1003})  # novel target!
    tx = pd.DataFrame(tx_rows)

    art_sub, tx_sub, hist_tx, fut_tx, meta = select_active_hm_window(
        tx, articles, image_index=None, window_days=28, future_days=7, top_n=10, require_images=False,
    )
    assert meta["selected_articles"] == 4
    assert hist_tx["t_dat"].max() < pd.Timestamp(meta["split_date"])
    assert fut_tx["t_dat"].min() >= pd.Timestamp(meta["split_date"])

    pairs, all_set, stats = build_copurchase_pairs(tx_sub, art_sub, min_co_count=3)
    assert set(pairs["pair_type"]) == {"same_product_variant", "same_group_distinct", "cross_group_complement"}
    assert stats["filtered_copurchased_pairs"] == 3

    temp_df = build_temporal_eval_table(hist_tx, fut_tx, max_customers=10, seed=42)
    assert list(temp_df["customer_id"]) == ["u6"]
    assert list(temp_df["target_article"]) == ["0000001003"]  # repeat 1001 excluded!


def test_end_to_end_cpu_analysis_script_with_synthetic_hm_bundle(tmp_path):
    rng = np.random.default_rng(42)
    n_items = 120
    ids = [f"{100000000 + i:010d}" for i in range(n_items)]
    groups = ["Garment Upper body" if i < 60 else "Garment Lower body" for i in range(n_items)]
    pcodes = [str(i // 2) for i in range(n_items)]

    # Structured embeddings: upper vs lower clusters + pairs sharing product_code very close
    base = np.zeros((n_items, 32), dtype=np.float32)
    for i in range(n_items):
        cluster = 0 if i < 60 else 1
        base[i, cluster * 8:(cluster + 1) * 8] = 2.0
        base[i, 16 + ((i // 2) % 16)] = 1.5
    uf_img = l2_normalize(base + rng.normal(0, 0.2, size=base.shape).astype(np.float32))
    uf_txt = l2_normalize(base + rng.normal(0, 0.25, size=base.shape).astype(np.float32))
    fc_img = l2_normalize(base + rng.normal(0, 0.22, size=base.shape).astype(np.float32))
    fc_txt = l2_normalize(base + rng.normal(0, 0.28, size=base.shape).astype(np.float32))

    art_df = pd.DataFrame({
        "article_id": ids,
        "product_code": pcodes,
        "prod_name": [f"Prod {i}" for i in range(n_items)],
        "product_type_name": ["Top" if i < 60 else "Trousers" for i in range(n_items)],
        "product_group_name": groups,
        "tx_count_28d": rng.integers(20, 200, size=n_items),
        "tx_count_hist_21d": rng.integers(15, 150, size=n_items),
        "description": [f"Ladieswear Black Solid {g}" for g in groups],
    })
    # Co-purchase pairs biased toward nearby items so positive correlation is detected
    co_rows = []
    co_set = set()
    for i in range(0, n_items - 2, 2):
        # Variant pair (high co_count & PMI)
        a, b = ids[i], ids[i + 1]
        co_set.add((a, b))
        co_rows.append({
            "article_a": a, "article_b": b, "co_count": 15, "basket_count_a": 50, "basket_count_b": 50,
            "jaccard": 15 / 85, "pmi": 4.5, "log_co_count": np.log1p(15),
            "same_product_code": 1, "same_product_group": 1, "pair_type": "same_product_variant",
        })
        # Same-group distinct pair
        if i + 2 < (60 if i < 60 else n_items):
            a2, b2 = ids[i], ids[i + 2]
            co_set.add((a2, b2))
            co_rows.append({
                "article_a": a2, "article_b": b2, "co_count": 6, "basket_count_a": 50, "basket_count_b": 50,
                "jaccard": 6 / 94, "pmi": 2.5, "log_co_count": np.log1p(6),
                "same_product_code": 0, "same_product_group": 1, "pair_type": "same_group_distinct",
            })
        # Cross-group complement pair
        if i < 60:
            a3, b3 = ids[i], ids[60 + i]
            co_set.add((a3, b3))
            co_rows.append({
                "article_a": a3, "article_b": b3, "co_count": 4, "basket_count_a": 50, "basket_count_b": 50,
                "jaccard": 4 / 96, "pmi": 1.2, "log_co_count": np.log1p(4),
                "same_product_code": 0, "same_product_group": 0, "pair_type": "cross_group_complement",
            })
    co_df = pd.DataFrame(co_rows)
    ctrl_g, ctrl_sg = sample_control_pairs(art_df, co_set, n_global=200, n_same_group=200, seed=42)

    temp_rows = []
    for c in range(40):
        base_i = (c % 25) * 2
        temp_rows.append({
            "customer_id": f"cust_{c:03d}",
            "history_articles": f"{ids[base_i]}|{ids[base_i + 1]}",
            "history_count": 2,
            "target_article": ids[base_i + 2],
            "novel_future_count": 1,
        })
    temp_df = pd.DataFrame(temp_rows)

    out_dir = tmp_path / "hm_run"
    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True)
    npz_path = emb_dir / "hm_article_embeddings.npz"
    np.savez_compressed(
        npz_path,
        article_ids=np.array(ids),
        unifashion_image=uf_img,
        unifashion_text=uf_txt,
        fashionclip_image=fc_img,
        fashionclip_text=fc_txt,
    )
    (emb_dir / "extraction_manifest.json").write_text(json.dumps({
        "checkpoint": "best_recall_step90000.pt",
        "checkpoint_sha256": "1b41d1f442785030c51148b0538097b17fd1aec8b3d7653c0b4829adf448b9e5",
        "fashionclip_control": {"model": "patrickjohncyh/fashion-clip", "revision": "7e3ba62ce16b379a1ab479346b66f192e76f51b7"},
        "multimodal_images_used": True,
        "embeddings_sha256": sha256_file(npz_path),
    }), encoding="utf-8")
    art_df.to_csv(out_dir / "hm_active_articles.csv", index=False)
    co_df.to_csv(out_dir / "hm_copurchase_pairs.csv", index=False)
    ctrl_g.to_csv(out_dir / "hm_control_global_pairs.csv", index=False)
    ctrl_sg.to_csv(out_dir / "hm_control_same_group_pairs.csv", index=False)
    temp_df.to_csv(out_dir / "hm_temporal_eval_customers.csv", index=False)
    (out_dir / "hm_dataset_summary.json").write_text(json.dumps({
        "raw_articles": 105542, "raw_transactions": 100000, "indexed_images": 120,
        "window": {"window_days": 28, "future_days": 7, "start_date": "2020-08-26", "split_date": "2020-09-16",
                   "end_date": "2020-09-22", "selected_articles": n_items, "window_transactions": 5000,
                   "unique_customers_window": 1000},
        "baskets": {"n_baskets_total": 2000, "n_baskets_multi_item": 600, "max_basket_size": 20,
                    "min_co_count": 3, "filtered_copurchased_pairs": len(co_df)},
        "pair_type_counts": co_df["pair_type"].value_counts().to_dict(),
        "control_global_pairs": len(ctrl_g), "control_same_group_pairs": len(ctrl_sg),
        "temporal_eval_customers": len(temp_df),
    }), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/analyze_hm_correlation.py"),
         "--embeddings", str(emb_dir), "--output", str(out_dir),
         "--bootstrap-replicates", "40", "--temporal-negatives", "30", "--report-date", "29/12/2026"],
        capture_output=True, text=True, check=True,
    )
    assert "Wrote H&M correlation analysis artifacts" in proc.stdout
    for fname in (
        "copurchase_correlation_summary.csv",
        "pair_group_similarity.csv",
        "similarity_lift_bins.csv",
        "temporal_next_week_affinity.csv",
        "correlation_summary.json",
        "hm_similarity_by_pair_type.png",
        "hm_copurchase_lift_and_correlation.png",
        "hm_temporal_next_purchase_affinity.png",
        "weekly_report.md",
    ):
        assert (out_dir / fname).is_file(), f"Missing {fname}"
    corr_out = pd.read_csv(out_dir / "copurchase_correlation_summary.csv").set_index("representation")
    assert corr_out.loc["unifashion_multimodal", "auc_all_vs_random_global"] > 0.70
    assert corr_out.loc["unifashion_multimodal", "spearman_pmi_all"] > 0.30
