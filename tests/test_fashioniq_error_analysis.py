"""CPU unit tests for Week 19 (Week 51) FashionIQ error analysis and embedding diagnostics."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fashioniq_error_analysis import (
    ANNOTATED_ERROR_CASES,
    CATEGORIES,
    EmbeddingLookup,
    build_embedding_sample_table,
    classify_misses_proxy,
    classify_overlap_items,
    cosine_cluster_statistics,
    cosine_knn_evaluation,
    extract_explicit_colors,
    extract_requested_attributes,
    gallery_overlap_summary,
    load_galleries,
    summarize_errors_by_attribute,
    summarize_errors_by_category,
)


def test_build_embedding_sample_table_is_deterministic_and_disjoint():
    galleries = {
        "dress": [f"D{i:03d}" for i in range(15)],
        "shirt": [f"S{i:03d}" for i in range(15)] + ["OV001", "OV002"],
        "toptee": [f"T{i:03d}" for i in range(15)] + ["OV001", "OV002"],
    }
    t1 = build_embedding_sample_table(galleries, per_category=10, seed=42, extra_case_asins={"D014": "dress"})
    t2 = build_embedding_sample_table(galleries, per_category=10, seed=42, extra_case_asins={"D014": "dress"})
    assert t1.equals(t2)
    ex = t1[t1["sample_group"] == "stratified_exclusive"]
    assert len(ex) == 30
    assert ex["category"].value_counts().to_dict() == {"dress": 10, "shirt": 10, "toptee": 10}
    assert set(ex["asin"]).isdisjoint({"OV001", "OV002"})
    ov = t1[t1["sample_group"] == "category_overlap"]
    assert set(ov["asin"]) == {"OV001", "OV002"}
    assert "D014" in set(t1["asin"])
    assert len(t1["asin"]) == len(set(t1["asin"]))


def test_attribute_and_color_extraction():
    attrs = extract_requested_attributes("is blue and has no sleeves, shorter length with floral print")
    assert {"color", "sleeve", "length", "pattern_graphic", "negation"}.issubset(set(attrs))
    assert extract_explicit_colors("is grey and blue with no red") == ["blue", "gray", "red"]


def test_cosine_cluster_metrics_and_knn_on_separated_clusters():
    rng = np.random.default_rng(7)
    centers = np.eye(3, 6, dtype=np.float32)
    vecs, labels = [], []
    for idx, cat in enumerate(CATEGORIES):
        pts = centers[idx] + rng.normal(0.0, 0.05, size=(20, 6)).astype(np.float32)
        vecs.append(pts)
        labels.extend([cat] * 20)
    vecs = np.concatenate(vecs, axis=0)
    stats = cosine_cluster_statistics(vecs, labels)
    assert stats["silhouette_overall"] > 0.85
    assert stats["separation_margin"] > 0.85
    knn = cosine_knn_evaluation(vecs, labels, ks=(1, 5))
    assert knn[1]["accuracy"] == 1.0
    assert knn[5]["accuracy"] == 1.0
    assert knn[5]["confusion_matrix"] == [[20, 0, 0], [0, 20, 0], [0, 0, 20]]

    # Midpoint overlap between shirt and toptee should never land in dress
    ov = np.array([centers[1] + centers[2] + np.array([0, 0.05, 0, 0, 0, 0], dtype=np.float32)])
    ov_res = classify_overlap_items(vecs, labels, ov, k=5)
    assert ov_res["count"] == 1
    assert ov_res["knn_counts"]["dress"] == 0
    assert ov_res["knn_counts"]["shirt"] == 1


def test_error_summary_and_proxy_classifier_on_synthetic_data():
    df_img = pd.DataFrame([
        {"triplet_id": "q1", "category": "dress", "candidate": "R1", "target": "T1",
         "text": "is blue and shorter", "target_rank": 5, "hit@10": 1, "hit@50": 1, "top50": json.dumps(["T1"])},
        {"triplet_id": "q2", "category": "shirt", "candidate": "R2", "target": "T2",
         "text": "is red and has no graphic", "target_rank": 120, "hit@10": 0, "hit@50": 0, "top50": json.dumps(["P2"])},
        {"triplet_id": "q3", "category": "toptee", "candidate": "R3", "target": "T3",
         "text": "is white with collar", "target_rank": 25, "hit@10": 0, "hit@50": 1, "top50": json.dumps(["P3"])},
    ])
    cat_df = summarize_errors_by_category(df_img)
    overall = cat_df[cat_df["category"] == "overall"].iloc[0]
    assert int(overall["miss_at_10"]) == 2
    assert int(overall["miss_at_50"]) == 1

    attr_df = summarize_errors_by_attribute(df_img)
    assert "color" in set(attr_df["attribute_group"])

    bank = EmbeddingLookup(
        ["R2", "T2", "P2", "R3", "T3", "P3"],
        np.array([
            [1.0, 0.0], [0.0, 1.0], [0.99, 0.14],  # P2 almost identical to R2 (inertia)
            [0.2, 0.98], [0.99, 0.1], [0.98, 0.15],  # P3 almost identical to T3 (plausible alt)
        ], dtype=np.float32),
    )
    gc = {
        "shirt": {"T2": "plain red shirt", "P2": "black graphic shirt"},
        "toptee": {"T3": "white collared top", "P3": "white collared top"},
    }
    misses = classify_misses_proxy(df_img, gc, visual_bank=bank)
    assert list(misses["primary_proxy_bucket"]) == [
        "visually_similar_ref_inertia_proxy",
        "visually_similar_plausible_alt_proxy",
    ]


def test_annotated_cases_match_verified_step90k_csv():
    csv_path = ROOT / "logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_score_per_query.csv"
    if not csv_path.is_file():
        return
    df = pd.read_csv(csv_path).set_index("triplet_id")
    assert 5 <= len(ANNOTATED_ERROR_CASES) <= 8
    seen_types = set()
    seen_cats = set()
    for spec in ANNOTATED_ERROR_CASES:
        row = df.loc[spec["triplet_id"]]
        assert row["category"] == spec["category"]
        assert int(row["hit@10"]) == 0
        seen_types.add(spec["error_type"])
        seen_cats.add(spec["category"])
    assert seen_types == {"wrong_subcategory", "wrong_attribute", "visually_similar_wrong"}
    assert seen_cats == set(CATEGORIES)


def test_official_gallery_overlap_counts_if_present():
    gdir = ROOT / "checkpoints/week8_data/galleries"
    if not gdir.is_dir():
        gdir = ROOT / "data/galleries"
    if not gdir.is_dir():
        return
    ov = gallery_overlap_summary(load_galleries(gdir))
    assert ov["counts"] == {"dress": 3817, "shirt": 6346, "toptee": 5373}
    assert ov["overlap_counts"] == {"dress__shirt": 0, "dress__toptee": 0, "shirt__toptee": 121}
