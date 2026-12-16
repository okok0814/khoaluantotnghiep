"""CPU tests for the week-18 compatibility scorer (no checkpoint or GPU needed)."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.compatibility_model import (CompatibilityModel, ItemBank, LogisticModel, ThresholdModel,
                                     binomial_two_sided_p, build_item_table, classification_metrics,
                                     describe_item, load_locked_pairs, mcnemar_exact, pair_similarities,
                                     roc_auc, wilson_interval)

PAIRS = ROOT / "logs/week50_compatibility_evaluation"


def test_descriptions_use_only_the_garment_role():
    shape = {"img.jpg": [3, 3, 0, 0, 0, 0, 0, 0, 0, 2, 1, 1]}
    fabric = {"img.jpg": [1, 0, 7]}
    pattern = {"img.jpg": [2, 3, 7]}
    top, n_top = describe_item("top", "Blouses_Shirts", "WOMEN", "img.jpg", shape, fabric, pattern)
    bottom, n_bottom = describe_item("bottom", "Pants", "MEN", "img.jpg", shape, fabric, pattern)
    assert top == "women's long-sleeve blouse or shirt with striped pattern and cotton fabric, round neckline"
    assert bottom == "men's long pants with pure-color pattern and denim fabric"
    assert (n_top, n_bottom) == (4, 3)
    assert describe_item("bottom", "Shorts", "MEN", "missing.jpg", shape, fabric, pattern) == ("men's shorts", 0)


def test_logistic_reaches_regularised_optimum():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X @ [1.5, -1, 0.5, 0] + rng.normal(scale=0.8, size=60) > 0).astype(int)
    m = LogisticModel(C=1.0).fit(X, y)
    p = m.predict_proba(X)
    grad_w = m.coef_ + X.T @ (p - y)
    assert np.abs(grad_w).max() < 1e-6 and abs((p - y).sum()) < 1e-6
    again = LogisticModel.from_dict(json.loads(json.dumps(m.to_dict())))
    assert np.allclose(again.predict_proba(X), p)


def test_threshold_and_statistics():
    t = ThresholdModel().fit([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert 0.2 < t.threshold_ < 0.8
    assert roc_auc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)
    low, high = wilson_interval(53, 100)
    assert low == pytest.approx(0.4325, abs=1e-3) and high == pytest.approx(0.6252, abs=1e-3)
    assert binomial_two_sided_p(53, 100) == pytest.approx(0.6173, abs=1e-3)
    assert mcnemar_exact([1, 1, 1, 0], [0, 0, 1, 0]) == (2, 0, 0.5)
    m = classification_metrics([1, 1, 0, 0], [0.9, 0.2, 0.7, 0.1], [1, 0, 1, 0])
    assert (m["tp"], m["fn"], m["fp"], m["tn"], m["accuracy"]) == (1, 1, 1, 1, 50.0)


def test_pair_similarities_follow_unifashion_max_token_rule():
    tokens = np.zeros((2, 2, 3))
    tokens[0, 0] = [1, 0, 0]
    tokens[0, 1] = [0, 1, 0]
    tokens[1, 0] = [0, 0, 1]
    tokens[1, 1] = [0, 1, 0]
    text = np.array([[0, 0, 1.0], [1.0, 0, 0]])
    bank = ItemBank(["a", "b"], tokens, text)
    s = pair_similarities(bank, ["a"], ["b"])[0]
    assert s[0] == pytest.approx(0.5)      # mean-token cosine
    assert s[1] == pytest.approx(0.0)      # text-text
    assert s[2] == pytest.approx(1.0)      # text_a vs tokens of b
    assert s[3] == pytest.approx(1.0)      # text_b vs tokens of a


def test_locked_pairs_and_item_table_match_teammate_files():
    pairs = load_locked_pairs(PAIRS)
    assert len(pairs["calibration"]) == 40 and len(pairs["held-out"]) == 100
    review = pd.read_csv(PAIRS / "crop_review.csv", dtype={"product_id": str})
    items = build_item_table(pairs, review)
    assert len(items) == 163 and items.key.is_unique
    assert set(items.role) == {"top", "bottom"} and (items.n_attributes == 0).all()


def test_model_fit_save_load_and_recommend(tmp_path):
    rng = np.random.default_rng(1)
    keys = [f"k{i}" for i in range(20)]
    bank = ItemBank(keys, rng.normal(size=(20, 4, 8)), rng.normal(size=(20, 8)))
    a, b = keys[:10] * 2, keys[10:] + keys[10:][::-1]
    y = np.array([1, 0] * 10)
    for method in ("multimodal_logistic", "image_cosine", "text_cosine", "image_pair_logistic"):
        model = CompatibilityModel(method).fit(bank, a, b, y)
        model.save(tmp_path / f"{method}.json")
        loaded = CompatibilityModel.load(tmp_path / f"{method}.json")
        assert np.allclose(loaded.score(bank, a, b), model.score(bank, a, b))
    top3 = model.recommend(bank, "k0", keys[10:], k=3)
    assert len(top3) == 3 and top3[0][1] >= top3[1][1] >= top3[2][1]


def test_evaluation_script_end_to_end_on_synthetic_embeddings(tmp_path):
    """Pipeline check only; synthetic outputs are written to a temporary folder, never to logs/."""
    pairs = load_locked_pairs(PAIRS)
    review = pd.read_csv(PAIRS / "crop_review.csv", dtype={"product_id": str})
    items = build_item_table(pairs, review)
    emb = tmp_path / "embeddings"
    emb.mkdir()
    rng = np.random.default_rng(2)
    np.savez_compressed(emb / "item_embeddings.npz", keys=np.array(items.key.tolist()),
                        image_tokens=rng.normal(size=(len(items), 32, 16)).astype(np.float32),
                        text=rng.normal(size=(len(items), 16)).astype(np.float32))
    items.to_csv(emb / "items.csv", index=False)
    from src.compatibility_model import sha256_file
    (emb / "extraction_manifest.json").write_text(json.dumps({
        "task": "synthetic", "checkpoint_sha256": "synthetic", "optimizer_steps": 0,
        "descriptions": "synthetic", "embeddings_sha256": sha256_file(emb / "item_embeddings.npz"),
        "pair_files_sha256_lf": {}}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-B", str(ROOT / "scripts/evaluate_compatibility_scoring.py"),
                    "--embeddings", str(emb), "--output", str(out)], check=True, cwd=ROOT)
    metrics = pd.read_csv(out / "metrics.csv", index_col="method")
    assert metrics.loc["fashionclip_logistic_baseline", "accuracy"] == pytest.approx(53.0)
    assert (metrics["n"] == 100).all()
    assert (out / "weekly_report.md").is_file() and list((out / "terminal_logs").glob("*-ex2-*.txt"))
