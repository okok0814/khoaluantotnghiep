"""Exploratory analysis of embedding–purchase correlation on Dataset 5 (H&M).

Week 20 (calendar week 52) optional exploratory note:
  Does the thesis's fine-tuned UniFashion (step 90,000) embedding space correlate
  with real-world H&M customer purchasing behavior?

Scope: short, reproducible exploratory correlation study (NOT a full personalized
recommender system; zero training on H&M transactions). Evaluates:
  1. Same-day co-purchase pair similarity vs global random & same-category random
     controls, split into same-product variants, distinct same-group substitutes,
     and cross-group complements.
  2. Rank correlation (Spearman rho & Pearson r) between embedding cosine similarity
     and behavioral co-purchase strength (PMI, Jaccard, log co-count), both overall
     and strictly excluding same-product_code color variants.
  3. Co-purchase probability & lift across cosine similarity deciles.
  4. Lightweight zero-shot temporal affinity probe (Weeks 1-3 history centroid ->
     novel Week-4 purchase vs uniform random and popularity-matched negatives).
"""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PAIR_TYPE_ORDER = (
    "same_product_variant",
    "same_group_distinct",
    "cross_group_complement",
    "random_same_group",
    "random_global",
)

PAIR_TYPE_LABELS_VI = {
    "same_product_variant": "Cùng mã sản phẩm (biến thể màu/phiên bản)",
    "same_group_distinct": "Cùng nhóm trang phục (khác mã SP)",
    "cross_group_complement": "Khác nhóm trang phục (mua kèm chéo nhóm)",
    "random_same_group": "Ngẫu nhiên cùng nhóm (đối chứng)",
    "random_global": "Ngẫu nhiên toàn tập (đối chứng)",
}

REPRESENTATION_LABELS_VI = {
    "unifashion_image": "UniFashion step90k — Ảnh",
    "unifashion_text": "UniFashion step90k — Văn bản",
    "unifashion_multimodal": "UniFashion step90k — Đa phương thức (Ảnh + Văn bản)",
    "fashionclip_image": "FashionCLIP 2.0 (đóng băng) — Ảnh",
    "fashionclip_text": "FashionCLIP 2.0 (đóng băng) — Văn bản",
    "fashionclip_multimodal": "FashionCLIP 2.0 (đóng băng) — Đa phương thức",
}


def sha256_file(path, normalize_newlines=False):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk.replace(b"\r\n", b"\n") if normalize_newlines else chunk)
    return h.hexdigest()


class _Tee:
    def __init__(self, stream, file_obj):
        self._stream, self._file = stream, file_obj

    def write(self, text):
        self._stream.write(text)
        self._file.write(text)
        return len(text)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def close(self):
        self.flush()


@contextmanager
def terminal_log(directory, stem):
    """Mirror stdout and stderr to <directory>/<YYYYMMDD-HHMMSS>-<stem>.txt."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{stem}.txt"
    with path.open("w", encoding="utf-8") as log_file:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(old_out, log_file), _Tee(old_err, log_file)
        try:
            print(f"# log: {path.name}", flush=True)
            yield path
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout, sys.stderr = old_out, old_err


def normalize_article_id(value):
    """Normalize any H&M article_id (int, numeric str, or stem) to 10-digit zero-padded string."""
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        raise ValueError(f"Invalid H&M article_id: {value!r}")
    return f"{int(digits):010d}"


def index_hm_images(images_root):
    """Recursively index H&M image files (.jpg/.jpeg/.png) by canonical 10-digit article_id."""
    if images_root is None:
        return {}
    root = Path(images_root)
    if not root.exists():
        return {}
    valid_ext = {".jpg", ".jpeg", ".png"}
    mapping = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in valid_ext:
            stem = path.stem.strip()
            if stem.isdigit():
                aid = f"{int(stem):010d}"
                mapping.setdefault(aid, path)
    return mapping


def _clean_field(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = " ".join(str(val).strip().split())
    if s.lower() in {"nan", "none", "unknown", "other", "undefined", "n/a"}:
        return ""
    return s


def build_hm_article_text(row):
    """Build a deterministic, concise English product description from H&M metadata."""
    idx_grp = _clean_field(row.get("index_group_name"))
    colour = _clean_field(row.get("colour_group_name"))
    pattern = _clean_field(row.get("graphical_appearance_name"))
    ptype = _clean_field(row.get("product_type_name"))
    pname = _clean_field(row.get("prod_name"))
    detail = _clean_field(row.get("detail_desc"))

    parts = []
    header_bits = [b for b in (idx_grp, colour, pattern, ptype) if b]
    if header_bits:
        parts.append(" ".join(header_bits))
    if pname and pname.lower() not in (" ".join(header_bits)).lower():
        parts.append(pname)
    if detail:
        parts.append(detail)
    text = ". ".join(parts).strip()
    return text if text else f"fashion product {row.get('article_id', '')}"


def l2_normalize(vectors):
    vecs = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    return vecs / np.maximum(norms, 1e-12)


def select_active_hm_window(
    transactions_df,
    articles_df,
    image_index=None,
    window_days=28,
    future_days=7,
    top_n=2000,
    require_images=True,
):
    """Filter transactions to the latest `window_days`, select top-N active articles, and split temporally.

    Returns (articles_subset_df, window_tx_df, history_tx_df, future_tx_df, window_meta).
    History = first (window_days - future_days) days; Future = last future_days days.
    """
    tx = transactions_df[["t_dat", "customer_id", "article_id"]].copy()
    tx["t_dat"] = pd.to_datetime(tx["t_dat"])
    max_date = tx["t_dat"].max()
    start_date = max_date - pd.Timedelta(days=window_days - 1)
    split_date = max_date - pd.Timedelta(days=future_days - 1)

    tx = tx[tx["t_dat"] >= start_date].copy()
    tx["article_id"] = tx["article_id"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(10)
    tx["customer_id"] = tx["customer_id"].astype(str)

    art = articles_df.copy()
    art["article_id"] = art["article_id"].map(normalize_article_id)
    art["product_code"] = art["product_code"].astype(str)
    art = art.drop_duplicates(subset=["article_id"]).copy()

    if require_images and image_index:
        art = art[art["article_id"].isin(image_index)].copy()
    valid_ids = set(art["article_id"])
    tx = tx[tx["article_id"].isin(valid_ids)].copy()

    counts = tx["article_id"].value_counts()
    chosen_ids = counts.head(top_n).index.tolist()
    chosen_set = set(chosen_ids)

    tx_sub = tx[tx["article_id"].isin(chosen_set)].copy()
    art_sub = art[art["article_id"].isin(chosen_set)].copy()
    art_sub["tx_count_28d"] = art_sub["article_id"].map(counts).astype(int)
    art_sub = art_sub.sort_values(["tx_count_28d", "article_id"], ascending=[False, True]).reset_index(drop=True)
    art_sub["description"] = [build_hm_article_text(r) for r in art_sub.to_dict(orient="records")]

    hist_tx = tx_sub[tx_sub["t_dat"] < split_date].copy()
    fut_tx = tx_sub[tx_sub["t_dat"] >= split_date].copy()

    meta = {
        "window_days": int(window_days),
        "future_days": int(future_days),
        "start_date": start_date.strftime("%Y-%m-%d"),
        "split_date": split_date.strftime("%Y-%m-%d"),
        "end_date": max_date.strftime("%Y-%m-%d"),
        "selected_articles": int(len(art_sub)),
        "require_images": bool(require_images and bool(image_index)),
        "window_transactions": int(len(tx_sub)),
        "history_transactions": int(len(hist_tx)),
        "future_transactions": int(len(fut_tx)),
        "unique_customers_window": int(tx_sub["customer_id"].nunique()),
    }
    return art_sub, tx_sub, hist_tx, fut_tx, meta


def build_copurchase_pairs(window_tx, articles_sub, min_co_count=3, max_basket_size=20):
    """Build exact same-day customer basket co-purchase pairs with PMI, Jaccard, and pair type."""
    art_idx = articles_sub.set_index("article_id")
    pcode_map = art_idx["product_code"].to_dict()
    pgroup_map = art_idx["product_group_name"].to_dict()

    baskets_df = window_tx[["customer_id", "t_dat", "article_id"]].drop_duplicates()
    grouped = baskets_df.groupby(["customer_id", "t_dat"])["article_id"].apply(list)

    n_baskets_total = 0
    n_baskets_multi = 0
    n_baskets_skipped_large = 0
    item_basket_counts = {}
    pair_counts = {}

    for items in grouped:
        k = len(items)
        if k > max_basket_size:
            n_baskets_skipped_large += 1
            continue
        n_baskets_total += 1
        uniq = sorted(items)
        for a in uniq:
            item_basket_counts[a] = item_basket_counts.get(a, 0) + 1
        if k >= 2:
            n_baskets_multi += 1
            for i in range(len(uniq)):
                ai = uniq[i]
                for j in range(i + 1, len(uniq)):
                    key = (ai, uniq[j])
                    pair_counts[key] = pair_counts.get(key, 0) + 1

    rows = []
    for (a, b), c_ab in pair_counts.items():
        if c_ab < min_co_count:
            continue
        c_a = item_basket_counts[a]
        c_b = item_basket_counts[b]
        jaccard = c_ab / (c_a + c_b - c_ab)
        pmi = math.log2((c_ab * n_baskets_total) / (c_a * c_b))
        same_pcode = int(pcode_map[a] == pcode_map[b])
        same_pgroup = int(pgroup_map[a] == pgroup_map[b])
        if same_pcode:
            pair_type = "same_product_variant"
        elif same_pgroup:
            pair_type = "same_group_distinct"
        else:
            pair_type = "cross_group_complement"
        rows.append({
            "article_a": a,
            "article_b": b,
            "co_count": int(c_ab),
            "basket_count_a": int(c_a),
            "basket_count_b": int(c_b),
            "jaccard": float(jaccard),
            "pmi": float(pmi),
            "log_co_count": float(math.log1p(c_ab)),
            "same_product_code": same_pcode,
            "same_product_group": same_pgroup,
            "pair_type": pair_type,
        })

    pairs_df = pd.DataFrame(rows)
    if len(pairs_df):
        pairs_df = pairs_df.sort_values(["co_count", "pmi", "article_a", "article_b"],
                                        ascending=[False, False, True, True]).reset_index(drop=True)
    basket_stats = {
        "n_baskets_total": int(n_baskets_total),
        "n_baskets_multi_item": int(n_baskets_multi),
        "n_baskets_skipped_gt_max": int(n_baskets_skipped_large),
        "max_basket_size": int(max_basket_size),
        "min_co_count": int(min_co_count),
        "total_unique_copurchased_pairs_ge1": int(len(pair_counts)),
        "filtered_copurchased_pairs": int(len(pairs_df)),
    }
    return pairs_df, set(pair_counts.keys()), basket_stats


def build_temporal_eval_table(history_tx, future_tx, max_customers=2000, seed=42):
    """Build deterministic customer evaluation table: Weeks 1-3 history -> novel Week-4 purchase."""
    hist_by_cust = history_tx.groupby("customer_id")["article_id"].apply(lambda s: sorted(set(s))).to_dict()
    fut_sorted = future_tx.sort_values(["customer_id", "t_dat", "article_id"])
    fut_by_cust = fut_sorted.groupby("customer_id")["article_id"].apply(list).to_dict()

    candidates = []
    for cust in sorted(set(hist_by_cust) & set(fut_by_cust)):
        h_set = set(hist_by_cust[cust])
        novel = [a for a in fut_by_cust[cust] if a not in h_set]
        if novel:
            candidates.append({
                "customer_id": cust,
                "history_articles": "|".join(hist_by_cust[cust]),
                "history_count": len(hist_by_cust[cust]),
                "target_article": novel[0],
                "novel_future_count": len(set(novel)),
            })

    df = pd.DataFrame(candidates)
    if len(df) > max_customers:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(df), size=max_customers, replace=False))
        df = df.iloc[keep].reset_index(drop=True)
    return df


def sample_control_pairs(articles_sub, excluded_pairs_set, n_global=20000, n_same_group=20000, seed=42):
    """Sample non-co-purchased control pairs (both global random and within-product-group random)."""
    rng = np.random.default_rng(seed)
    ids = articles_sub["article_id"].tolist()
    n = len(ids)
    pcode = dict(zip(articles_sub["article_id"], articles_sub["product_code"]))
    pgroup = dict(zip(articles_sub["article_id"], articles_sub["product_group_name"]))

    def _canonical(a, b):
        return (a, b) if a < b else (b, a)

    # 1) Global random non-co-purchased pairs
    global_seen, global_rows = set(), []
    max_attempts = max(n_global * 20, 50000)
    attempts = 0
    while len(global_rows) < n_global and attempts < max_attempts:
        attempts += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j:
            continue
        pair = _canonical(ids[i], ids[j])
        if pair in excluded_pairs_set or pair in global_seen:
            continue
        global_seen.add(pair)
        global_rows.append({"article_a": pair[0], "article_b": pair[1], "pair_type": "random_global"})

    # 2) Same product_group_name, different product_code, non-co-purchased pairs
    by_group = {}
    for aid in ids:
        by_group.setdefault(pgroup[aid], []).append(aid)
    eligible_groups = [(g, g_ids) for g, g_ids in sorted(by_group.items()) if len(g_ids) >= 2]
    weights = np.array([len(g_ids) * (len(g_ids) - 1) / 2.0 for _, g_ids in eligible_groups], dtype=np.float64)
    weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(eligible_groups)) / max(len(eligible_groups), 1)

    sg_seen, sg_rows = set(), []
    attempts = 0
    while len(sg_rows) < n_same_group and attempts < max_attempts and len(eligible_groups) > 0:
        attempts += 1
        gi = int(rng.choice(len(eligible_groups), p=weights))
        g_ids = eligible_groups[gi][1]
        i = int(rng.integers(0, len(g_ids)))
        j = int(rng.integers(0, len(g_ids)))
        if i == j:
            continue
        a, b = _canonical(g_ids[i], g_ids[j])
        if pcode[a] == pcode[b]:
            continue
        if (a, b) in excluded_pairs_set or (a, b) in sg_seen:
            continue
        sg_seen.add((a, b))
        sg_rows.append({"article_a": a, "article_b": b, "pair_type": "random_same_group"})

    return pd.DataFrame(global_rows), pd.DataFrame(sg_rows)


# ---- Pure-NumPy statistical primitives (no SciPy dependency required) ----

def _average_ranks(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def pearson_r(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    return float(np.dot(xm, ym) / denom) if denom > 0 else float("nan")


def spearman_rho_with_p(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rho = pearson_r(rx, ry)
    if not np.isfinite(rho):
        return float("nan"), float("nan")
    if abs(rho) >= 1.0 - 1e-12:
        return float(rho), 0.0
    # Normal/Fisher-z two-sided p-value (accurate for large n >= 30; t-like correction for smaller n)
    z = 0.5 * math.log((1.0 + rho) / (1.0 - rho)) * math.sqrt(max(n - 3, 1))
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return float(rho), float(p)


def roc_auc_score_binary(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    combined = np.concatenate([pos, neg])
    ranks = _average_ranks(combined)
    u = float(ranks[:n1].sum()) - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0)


def mann_whitney_u_test(pos_scores, neg_scores):
    """Two-sided normal-approximation Mann-Whitney U test with tie correction + ROC-AUC + Cohen's d."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return {"auc": float("nan"), "cohens_d": float("nan"), "p_value": float("nan")}
    combined = np.concatenate([pos, neg])
    ranks = _average_ranks(combined)
    u = float(ranks[:n1].sum()) - n1 * (n1 + 1) / 2.0
    auc = u / (n1 * n0)

    n = n1 + n0
    _, counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(counts.astype(np.float64) ** 3 - counts.astype(np.float64)))
    var_u = (n1 * n0 / 12.0) * ((n + 1.0) - tie_term / max(n * (n - 1.0), 1.0))
    mu_u = 0.5 * n1 * n0
    z = (u - mu_u) / math.sqrt(var_u) if var_u > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2.0))

    s1 = float(pos.var(ddof=1)) if n1 > 1 else 0.0
    s0 = float(neg.var(ddof=1)) if n0 > 1 else 0.0
    pooled_sd = math.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / max(n1 + n0 - 2, 1))
    cohens_d = float((pos.mean() - neg.mean()) / pooled_sd) if pooled_sd > 0 else 0.0
    return {"auc": float(auc), "cohens_d": float(cohens_d), "p_value": float(p_value)}


def wilcoxon_signed_rank_p(diffs):
    """Two-sided normal-approximation Wilcoxon signed-rank p-value on paired differences."""
    d = np.asarray(diffs, dtype=np.float64)
    nz = d[d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks = _average_ranks(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    mu = 0.25 * n * (n + 1)
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_plus - mu) / sigma if sigma > 0 else 0.0
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def bootstrap_ci(fn, arrays, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    if n < 2:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(fn(*[a[idx] for a in arrays]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_auc_ci(pos_scores, neg_scores, n_boot=500, seed=42):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) < 2 or len(neg) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        p_idx = rng.integers(0, len(pos), size=len(pos))
        n_idx = rng.integers(0, len(neg), size=len(neg))
        vals.append(roc_auc_score_binary(pos[p_idx], neg[n_idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def pair_cosines(vectors, id_to_idx, pairs_df):
    if len(pairs_df) == 0:
        return np.array([], dtype=np.float32)
    idx_a = np.array([id_to_idx[a] for a in pairs_df["article_a"]], dtype=np.int64)
    idx_b = np.array([id_to_idx[b] for b in pairs_df["article_b"]], dtype=np.int64)
    return np.sum(vectors[idx_a] * vectors[idx_b], axis=1).astype(np.float32)


def evaluate_representation_on_pairs(
    rep_name,
    vectors,
    article_ids,
    copurchase_df,
    control_global_df,
    control_same_group_df,
    n_boot=400,
    seed=42,
):
    """Evaluate pair-similarity separation, rank correlations, and decile lift for one embedding space."""
    vecs = l2_normalize(vectors)
    id_to_idx = {aid: i for i, aid in enumerate(article_ids)}

    co_sims = pair_cosines(vecs, id_to_idx, copurchase_df)
    g_sims = pair_cosines(vecs, id_to_idx, control_global_df)
    sg_sims = pair_cosines(vecs, id_to_idx, control_same_group_df)

    # 1) Distribution stats per pair type
    group_rows = []
    co_types = copurchase_df["pair_type"].values if len(copurchase_df) else np.array([])
    for ptype in ("same_product_variant", "same_group_distinct", "cross_group_complement"):
        arr = co_sims[co_types == ptype]
        if len(arr) > 0:
            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            group_rows.append({
                "representation": rep_name,
                "pair_type": ptype,
                "count": int(len(arr)),
                "mean_cosine": float(arr.mean()),
                "std_cosine": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "median_cosine": float(q50),
                "iqr_cosine": float(q75 - q25),
            })
    for ptype, arr in (("random_same_group", sg_sims), ("random_global", g_sims)):
        if len(arr) > 0:
            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            group_rows.append({
                "representation": rep_name,
                "pair_type": ptype,
                "count": int(len(arr)),
                "mean_cosine": float(arr.mean()),
                "std_cosine": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                "median_cosine": float(q50),
                "iqr_cosine": float(q75 - q25),
            })

    # 2) Separation tests (co-purchased vs controls)
    all_vs_global = mann_whitney_u_test(co_sims, g_sims)
    all_auc_lo, all_auc_hi = bootstrap_auc_ci(co_sims, g_sims, n_boot=n_boot, seed=seed)

    distinct_mask = (copurchase_df["same_product_code"].values == 0) if len(copurchase_df) else np.array([], dtype=bool)
    sg_pos = co_sims[co_types == "same_group_distinct"]
    cg_pos = co_sims[co_types == "cross_group_complement"]

    sg_vs_sg = mann_whitney_u_test(sg_pos, sg_sims)
    sg_auc_lo, sg_auc_hi = bootstrap_auc_ci(sg_pos, sg_sims, n_boot=n_boot, seed=seed + 1)

    cg_vs_global = mann_whitney_u_test(cg_pos, g_sims)
    cg_auc_lo, cg_auc_hi = bootstrap_auc_ci(cg_pos, g_sims, n_boot=n_boot, seed=seed + 2)

    # 3) Rank correlations between cosine similarity and behavioral affinity (PMI, Jaccard, log co_count)
    pmi = copurchase_df["pmi"].values.astype(np.float64)
    jacc = copurchase_df["jaccard"].values.astype(np.float64)
    lcnt = copurchase_df["log_co_count"].values.astype(np.float64)

    rho_pmi_all, p_pmi_all = spearman_rho_with_p(co_sims, pmi)
    rho_pmi_lo, rho_pmi_hi = bootstrap_ci(lambda a, b: spearman_rho_with_p(a, b)[0], (co_sims, pmi), n_boot=n_boot, seed=seed + 3)
    rho_jacc_all, p_jacc_all = spearman_rho_with_p(co_sims, jacc)
    rho_cnt_all, p_cnt_all = spearman_rho_with_p(co_sims, lcnt)
    r_pmi_all = pearson_r(co_sims, pmi)

    # Strictly distinct products (excluding same_product_code color variants)
    rho_pmi_dist, p_pmi_dist = spearman_rho_with_p(co_sims[distinct_mask], pmi[distinct_mask])
    rho_pmi_dist_lo, rho_pmi_dist_hi = bootstrap_ci(
        lambda a, b: spearman_rho_with_p(a, b)[0],
        (co_sims[distinct_mask], pmi[distinct_mask]),
        n_boot=n_boot,
        seed=seed + 4,
    )
    rho_jacc_dist, p_jacc_dist = spearman_rho_with_p(co_sims[distinct_mask], jacc[distinct_mask])

    summary = {
        "representation": rep_name,
        "copurchased_pairs": int(len(co_sims)),
        "distinct_copurchased_pairs": int(distinct_mask.sum()),
        "auc_all_vs_random_global": all_vs_global["auc"],
        "auc_all_vs_random_global_ci95_low": all_auc_lo,
        "auc_all_vs_random_global_ci95_high": all_auc_hi,
        "cohens_d_all_vs_global": all_vs_global["cohens_d"],
        "mwu_p_all_vs_global": all_vs_global["p_value"],
        "auc_same_group_distinct_vs_same_group_rand": sg_vs_sg["auc"],
        "auc_same_group_distinct_ci95_low": sg_auc_lo,
        "auc_same_group_distinct_ci95_high": sg_auc_hi,
        "cohens_d_same_group_distinct": sg_vs_sg["cohens_d"],
        "mwu_p_same_group_distinct": sg_vs_sg["p_value"],
        "auc_cross_group_vs_random_global": cg_vs_global["auc"],
        "auc_cross_group_ci95_low": cg_auc_lo,
        "auc_cross_group_ci95_high": cg_auc_hi,
        "cohens_d_cross_group": cg_vs_global["cohens_d"],
        "mwu_p_cross_group": cg_vs_global["p_value"],
        "spearman_pmi_all": rho_pmi_all,
        "spearman_pmi_all_ci95_low": rho_pmi_lo,
        "spearman_pmi_all_ci95_high": rho_pmi_hi,
        "spearman_pmi_all_p": p_pmi_all,
        "pearson_pmi_all": r_pmi_all,
        "spearman_jaccard_all": rho_jacc_all,
        "spearman_jaccard_all_p": p_jacc_all,
        "spearman_log_cocount_all": rho_cnt_all,
        "spearman_log_cocount_all_p": p_cnt_all,
        "spearman_pmi_distinct": rho_pmi_dist,
        "spearman_pmi_distinct_ci95_low": rho_pmi_dist_lo,
        "spearman_pmi_distinct_ci95_high": rho_pmi_dist_hi,
        "spearman_pmi_distinct_p": p_pmi_dist,
        "spearman_jaccard_distinct": rho_jacc_dist,
        "spearman_jaccard_distinct_p": p_jacc_dist,
    }

    # 4) Decile lift curve on combined (distinct co-purchased + random global) candidate pool
    pool_sims = np.concatenate([co_sims[distinct_mask], g_sims])
    pool_labels = np.concatenate([np.ones(int(distinct_mask.sum()), dtype=np.int32), np.zeros(len(g_sims), dtype=np.int32)])
    base_rate = float(pool_labels.mean()) if len(pool_labels) else 0.0
    edges = np.quantile(pool_sims, np.linspace(0.0, 1.0, 11))
    lift_rows = []
    for b in range(10):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (pool_sims >= lo) & (pool_sims <= hi if b == 9 else pool_sims < hi)
        rate = float(pool_labels[mask].mean()) if mask.any() else 0.0
        lift_rows.append({
            "representation": rep_name,
            "decile": b + 1,
            "sim_min": lo,
            "sim_max": hi,
            "sim_mean": float(pool_sims[mask].mean()) if mask.any() else float("nan"),
            "pairs": int(mask.sum()),
            "copurchase_rate": rate,
            "lift_vs_base": rate / base_rate if base_rate > 0 else float("nan"),
        })

    return summary, group_rows, lift_rows


def evaluate_temporal_next_week_affinity(
    rep_name,
    vectors,
    article_ids,
    eval_customers_df,
    popularity_weights,
    n_negatives=100,
    seed=42,
):
    """Zero-shot temporal affinity probe: Weeks 1-3 customer centroid -> novel Week-4 purchase."""
    vecs = l2_normalize(vectors)
    id_to_idx = {aid: i for i, aid in enumerate(article_ids)}
    n_items = len(article_ids)
    pop_probs = np.asarray(popularity_weights, dtype=np.float64)
    pop_probs = pop_probs / pop_probs.sum()

    rng = np.random.default_rng(seed)
    results = {}

    for neg_mode in ("uniform_random", "popularity_matched"):
        pos_sims, neg_mean_sims, aucs, hits10, mrrs = [], [], [], [], []
        for row in eval_customers_df.itertuples(index=False):
            hist_ids = str(row.history_articles).split("|")
            hist_idx = [id_to_idx[a] for a in hist_ids if a in id_to_idx]
            tgt_idx = id_to_idx.get(str(row.target_article))
            if not hist_idx or tgt_idx is None:
                continue
            profile = vecs[hist_idx].mean(axis=0)
            profile = profile / max(float(np.linalg.norm(profile)), 1e-12)
            forbidden = set(hist_idx) | {tgt_idx}

            # Sample n_negatives items excluding history and target
            negs = []
            while len(negs) < n_negatives:
                batch = (
                    rng.integers(0, n_items, size=n_negatives * 2)
                    if neg_mode == "uniform_random"
                    else rng.choice(n_items, size=n_negatives * 2, replace=True, p=pop_probs)
                )
                for c in batch:
                    ci = int(c)
                    if ci not in forbidden:
                        negs.append(ci)
                        forbidden.add(ci)
                        if len(negs) == n_negatives:
                            break
            neg_idx = np.array(negs, dtype=np.int64)
            s_pos = float(np.dot(profile, vecs[tgt_idx]))
            s_neg = vecs[neg_idx] @ profile

            pos_sims.append(s_pos)
            neg_mean_sims.append(float(s_neg.mean()))
            # Pairwise win rate (with 0.5 for exact ties)
            aucs.append(float((np.sum(s_pos > s_neg) + 0.5 * np.sum(s_pos == s_neg)) / n_negatives))
            rank = 1 + int(np.sum(s_neg > s_pos))
            hits10.append(1.0 if rank <= 10 else 0.0)
            mrrs.append(1.0 / rank)

        pos_arr = np.array(pos_sims, dtype=np.float64)
        neg_arr = np.array(neg_mean_sims, dtype=np.float64)
        deltas = pos_arr - neg_arr
        results[neg_mode] = {
            "representation": rep_name,
            "negative_sampling": neg_mode,
            "customers": int(len(pos_arr)),
            "n_negatives": int(n_negatives),
            "mean_sim_actual": float(pos_arr.mean()) if len(pos_arr) else float("nan"),
            "mean_sim_negative": float(neg_arr.mean()) if len(neg_arr) else float("nan"),
            "mean_delta": float(deltas.mean()) if len(deltas) else float("nan"),
            "wilcoxon_p": wilcoxon_signed_rank_p(deltas),
            "pairwise_auc": float(np.mean(aucs)) if aucs else float("nan"),
            "hit_at_10_pct": 100.0 * float(np.mean(hits10)) if hits10 else float("nan"),
            "random_hit_at_10_pct": 100.0 * 10.0 / (n_negatives + 1),
            "mrr": float(np.mean(mrrs)) if mrrs else float("nan"),
        }
    return list(results.values())
