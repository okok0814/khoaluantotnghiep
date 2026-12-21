"""FashionIQ error analysis and embedding-space category diagnostics for Week 19 (Week 51).

Analyzes fine-tuned UniFashion step-90,000 retrieval failures on all 6,016 FashionIQ
validation queries across the three thesis error categories:
  1. wrong_category_subcategory (sai danh mục / tiểu danh mục)
  2. wrong_attribute (sai thuộc tính)
  3. visually_similar_wrong (giống hình ảnh nhưng sai: reference inertia & plausible alternative)

Also provides deterministic stratified gallery sampling and pure-NumPy cosine-space
cluster diagnostics (k-NN confusion matrix, Silhouette score, centroid similarity)
to accompany t-SNE and UMAP visualizations by category (dress, shirt, toptee).
"""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

CATEGORIES = ("dress", "shirt", "toptee")
CATEGORY_LABELS_VI = {
    "dress": "Dress (Đầm/Váy)",
    "shirt": "Shirt (Áo sơ mi / Áo nam)",
    "toptee": "Toptee (Áo kiểu / Áo thun nữ)",
}
ERROR_TYPE_LABELS_VI = {
    "wrong_subcategory": "Sai danh mục / tiểu danh mục",
    "wrong_attribute": "Sai thuộc tính",
    "visually_similar_wrong": "Giống hình ảnh nhưng sai",
}

# Attribute families detected in FashionIQ modification captions.
ATTRIBUTE_PATTERNS = {
    "color": re.compile(
        r"\b(black|white|red|blue|green|yellow|pink|purple|orange|brown|grey|gray|"
        r"beige|tan|navy|maroon|burgundy|gold|silver|teal|turquoise|cream|ivory|"
        r"darker|lighter|brighter|colorful|color|colour|solid|monochrome|shade|tone)\b",
        re.I,
    ),
    "sleeve": re.compile(
        r"\b(sleeveless|no sleeves?|without sleeves?|long[- ]?sleeved?|short[- ]?sleeved?|"
        r"sleeves?|three[- ]?quarter|3/4|half[- ]?sleeved?|cap[- ]?sleeved?|strapless|straps?)\b",
        re.I,
    ),
    "pattern_graphic": re.compile(
        r"\b(striped?|stripes?|stipes?|floral|flower\w*|plaid|checkered?|checked|polka|dot\w*|"
        r"print\w*|pattern\w*|graphic\w*|logo\w*|lettering|text|picture|design\w*|plain|solid)\b",
        re.I,
    ),
    "length": re.compile(
        r"\b(shorter|longer|short|long|mini|midi|maxi|knee[- ]?length|floor[- ]?length|"
        r"full[- ]?length|cropped|crop|ankle)\b",
        re.I,
    ),
    "neckline_collar": re.compile(
        r"\b(v[- ]?neck|crew[- ]?neck|round[- ]?neck|scoop[- ]?neck|turtle[- ]?neck|"
        r"collar\w*|neck\w*|off[- ]?the[- ]?shoulder|one[- ]?shoulder|halter|lapel|hood\w*)\b",
        re.I,
    ),
    "fit_style": re.compile(
        r"\b(tight\w*|loose\w*|fitted|slim\w*|baggy|flare\w*|flowing|flowy|casual|formal|"
        r"revealing|modest|sexy|conservative|sporty|elegant|ruffle\w*|frilly|pleat\w*|belted|belt)\b",
        re.I,
    ),
    "subcategory_garment": re.compile(
        r"\b(tank[- ]?top|polo|blouse|sweater|hoodie|cardigan|blazer|vest|turtleneck|"
        r"button[- ]?(?:up|down)|buttoned|buttons?|gown|night[- ]?gown|sundress|tunic|"
        r"jersey|camisole|crop[- ]?top|sweatshirt|pullover|t[- ]?shirt|tee|jacket|coat)\b",
        re.I,
    ),
    "fabric_material": re.compile(
        r"\b(lace|cotton|denim|silk|satin|leather|velvet|mesh|sheer|chiffon|wool|knit|sequin\w*|shiny|matte)\b",
        re.I,
    ),
    "negation": re.compile(
        r"\b(no|not|without|less|instead of|rather than|non[- ])\b",
        re.I,
    ),
    "vague_subjective": re.compile(
        r"\b(more attractive|nicer|prettier|better|cooler|cuter|different|unique|interesting|n/a)\b",
        re.I,
    ),
}

# Explicit color words for deterministic attribute-contradiction checks against gallery captions.
EXPLICIT_COLORS = (
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple",
    "orange", "brown", "grey", "gray", "silver", "gold",
)

# Explicit garment sub-categories and mutually contrasting garment terms in gallery captions.
SUBCATEGORY_CONTRASTS = (
    ("night-gown", ("gown", "evening", "sequin", "prom"), ("nightgown", "sleep")),
    ("button", ("button", "collared", "dress shirt", "plaid shirt"), ("t-shirt", "tee", "graphic")),
    ("polo", ("polo", "collar"), ("t-shirt", "tee", "hoodie")),
    ("tank top", ("tank", "sleeveless"), ("long-sleeve", "button", "sweater", "hoodie")),
    ("sweater", ("sweater", "knit", "pullover"), ("t-shirt", "sleeveless", "tank")),
    ("hoodie", ("hoodie", "hooded"), ("t-shirt", "button", "polo")),
    ("turtleneck", ("turtleneck",), ("v-neck", "scoop", "sleeveless")),
    ("blouse", ("blouse",), ("t-shirt", "graphic", "hoodie")),
)

# 8 visually verified FashionIQ validation failure cases of UniFashion step-90,000 (image_score).
# Every case was directly inspected from checkpoints/unifashion_week8_data.zip (Reference, Target, Top-1..3).
ANNOTATED_ERROR_CASES = (
    {
        "case_id": "E01",
        "triplet_id": "cap.dress.val_659",
        "category": "dress",
        "error_type": "wrong_subcategory",
        "error_subtype": "Nhầm tiểu danh mục theo từ khóa (night-gown → evening gown)",
        "diagnosis_vi": (
            "Mô tả yêu cầu váy cổ thoáng hơn và giống áo ngủ ('more like a night-gown'). "
            "Từ khóa 'gown' khiến mô hình truy xuất 3 đầm dạ hội dài đính sequin ở Top-1..3 "
            "thay vì váy ngủ trắng đơn giản (target đứng hạng 1.165)."
        ),
        "diagnosis_en": (
            "Caption asks for 'more like a night-gown', but the token 'gown' triggers formal "
            "floor-length sequined evening gowns in Top-1..3 instead of the simple white sleep slip."
        ),
    },
    {
        "case_id": "E02",
        "triplet_id": "cap.shirt.val_2017",
        "category": "shirt",
        "error_type": "wrong_subcategory",
        "error_subtype": "Nhầm tiểu danh mục (sơ mi cài nút → áo thun in hình ban nhạc)",
        "diagnosis_vi": (
            "Mô tả yêu cầu chuyển từ áo thun Beatles màu tối sang sơ mi cài nút sáng màu, ít họa tiết "
            "('button down', 'less casual and less design'). Mô hình chỉ làm sáng màu nhưng vẫn giữ "
            "tiểu danh mục áo thun in hình ban nhạc ở cả Top-1..3 (target đứng hạng 641)."
        ),
        "diagnosis_en": (
            "Caption requests a brighter, less-casual button-down shirt with less design, yet UniFashion "
            "retains the band graphic T-shirt sub-category across Top-1..3."
        ),
    },
    {
        "case_id": "E03",
        "triplet_id": "cap.shirt.val_401",
        "category": "shirt",
        "error_type": "wrong_attribute",
        "error_subtype": "Sai phạm vi gán màu sắc (màu áo vs màu logo)",
        "diagnosis_vi": (
            "Ảnh tham chiếu là áo thun đen có logo tròn phát sáng màu xanh lá; mô tả yêu cầu áo xanh dương "
            "có logo khác ('is blue with a cool logo'). Mô hình giữ nền áo đen và chỉ đổi logo tròn "
            "sang màu xanh dương ở Top-1 và Top-3 (lỗi gắn thuộc tính màu vào chi tiết thay vì nền áo)."
        ),
        "diagnosis_en": (
            "Reference is a black tee with a glowing green circular logo; caption asks for a blue shirt "
            "with a different logo, but Top-1 and Top-3 remain black tees with a glowing blue circular emblem."
        ),
    },
    {
        "case_id": "E04",
        "triplet_id": "cap.toptee.val_149",
        "category": "toptee",
        "error_type": "wrong_attribute",
        "error_subtype": "Sai phạm vi họa tiết & độ dài tay áo (sọc tay lỡ → sọc toàn thân tay ngắn)",
        "diagnosis_vi": (
            "Mô tả yêu cầu áo kiểu football cổ chữ V tay lỡ 3/4 màu đen có sọc xám ở tay áo "
            "('three quarter sleeve', 'gray stripe sleeve detail'). Top-1 và Top-2 áp dụng sọc ngang "
            "lên toàn bộ thân áo và rút thành tay ngắn, bỏ qua chi tiết tay lỡ đặc thù."
        ),
        "diagnosis_en": (
            "Caption specifies a 3/4-sleeve black V-neck football shirt with gray striped sleeve detail, "
            "but Top-1 and Top-2 apply stripes globally across the torso on short-sleeve tees."
        ),
    },
    {
        "case_id": "E05",
        "triplet_id": "cap.dress.val_836",
        "category": "dress",
        "error_type": "wrong_attribute",
        "error_subtype": "Sai thuộc tính cấu trúc tinh (1 vai → 2 dây vai)",
        "diagnosis_vi": (
            "Ảnh tham chiếu là đầm đen dài lệch một vai; cả hai câu mô tả đều nhấn mạnh đổi sang "
            "hai dây/tay trên hai vai ('two straps on the shoulders'). Tuy nhiên Top-1 và Top-2 vẫn "
            "là đầm đen dài lệch một vai, cho thấy mô hình bỏ sót chỉnh sửa cấu trúc nhỏ."
        ),
        "diagnosis_en": (
            "Reference is a one-shoulder long black dress; both captions explicitly request two shoulder "
            "straps, yet Top-1 and Top-2 remain one-shoulder long black dresses."
        ),
    },
    {
        "case_id": "E06",
        "triplet_id": "cap.shirt.val_911",
        "category": "shirt",
        "error_type": "visually_similar_wrong",
        "error_subtype": "Bám sát ảnh tham chiếu & bỏ qua phủ định ('has no graphic')",
        "diagnosis_vi": (
            "Ảnh tham chiếu là áo thun đen in hình con ong vàng '00892-B'; mô tả yêu cầu áo trơn không in hình "
            "('is more plain. has no graphic on it'). Cả Top-1..3 đều là các sản phẩm gần như trùng khớp "
            "với chính áo in hình con ong vàng tham chiếu (target trơn đứng hạng 690)."
        ),
        "diagnosis_en": (
            "Reference is a black tee with a yellow bee graphic; despite explicit negation ('has no graphic'), "
            "Top-1..3 are near-duplicate listings of the exact same yellow bee graphic tee."
        ),
    },
    {
        "case_id": "E07",
        "triplet_id": "cap.toptee.val_1043",
        "category": "toptee",
        "error_type": "visually_similar_wrong",
        "error_subtype": "Bám sát ảnh tham chiếu (bản sao trùng lặp trong gallery)",
        "diagnosis_vi": (
            "Ảnh tham chiếu là áo thun tối màu tay ngắn 'IRISH PUB BOXING'; mô tả yêu cầu áo không tay "
            "sáng màu hơn ('has no sleeves and is brigther'). Top-1 là một ASIN gần như giống hệt ảnh "
            "tham chiếu và Top-2/3 vẫn giữ chủ đề Irish/pub màu tối."
        ),
        "diagnosis_en": (
            "Caption asks for a brighter sleeveless top, but Top-1 is a pixel-identical duplicate ASIN "
            "of the dark short-sleeve reference tee, and Top-2/3 retain the Irish pub motif."
        ),
    },
    {
        "case_id": "E08",
        "triplet_id": "cap.toptee.val_906",
        "category": "toptee",
        "error_type": "visually_similar_wrong",
        "error_subtype": "Sản phẩm thay thế hợp lý (nhiễu đánh giá đơn mục tiêu)",
        "diagnosis_vi": (
            "Ảnh tham chiếu là áo trắng tay lỡ có họa tiết hoa; mô tả yêu cầu bỏ họa tiết và thêm cổ áo "
            "('has no pattern on it. a collar.'). Top-1..3 đều là áo trắng trơn tay lỡ đúng yêu cầu "
            "(Top-2 và Top-3 thậm chí có cổ rõ hơn target), nhưng vẫn bị tính sai do FashionIQ chỉ gán 1 target."
        ),
        "diagnosis_en": (
            "Top-1..3 are all plain white 3/4-sleeve tops satisfying 'no pattern' and 'collar' "
            "(Top-2/3 even show clearer collars than the labeled target), illustrating FashionIQ's single-target false-negative bias."
        ),
    },
)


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


def load_galleries(galleries_dir):
    """Load official FashionIQ validation gallery ID lists per category."""
    galleries_dir = Path(galleries_dir)
    out = {}
    for cat in CATEGORIES:
        path = galleries_dir / f"split.{cat}.val.json"
        out[cat] = json.loads(path.read_text(encoding="utf-8"))
    return out


def gallery_overlap_summary(galleries):
    """Summarize gallery sizes and cross-category ASIN overlaps."""
    sets = {cat: set(ids) for cat, ids in galleries.items()}
    overlaps = {}
    for i, a in enumerate(CATEGORIES):
        for b in CATEGORIES[i + 1:]:
            overlaps[f"{a}__{b}"] = sorted(sets[a] & sets[b])
    unique_total = len(set().union(*sets.values()))
    return {
        "counts": {cat: len(ids) for cat, ids in galleries.items()},
        "unique_total": unique_total,
        "overlap_counts": {k: len(v) for k, v in overlaps.items()},
        "overlap_ids": overlaps,
    }


def build_embedding_sample_table(
    galleries,
    per_category=1000,
    seed=42,
    extra_case_asins=None,
    include_overlaps=True,
):
    """Build a deterministic stratified FashionIQ validation image table for GPU encoding.

    Exclusive category items (not belonging to more than one FashionIQ category) are
    sampled equally across dress, shirt, and toptee for unbiased t-SNE/UMAP and cluster
    metrics. Cross-category overlap items (shirt ∩ toptee) and annotated error-case items
    are tagged separately via `sample_group` so they never leak into the exclusive metrics.
    """
    sets = {cat: set(ids) for cat, ids in galleries.items()}
    membership = {}
    for cat in CATEGORIES:
        for asin in sets[cat]:
            membership.setdefault(asin, []).append(cat)

    rng = np.random.default_rng(seed)
    rows = []
    seen = set()

    for cat in CATEGORIES:
        exclusive = sorted(asin for asin in sets[cat] if len(membership[asin]) == 1)
        if len(exclusive) < per_category:
            raise ValueError(f"Requested {per_category} exclusive items for {cat}, only {len(exclusive)} available")
        chosen_idx = np.sort(rng.choice(len(exclusive), size=per_category, replace=False))
        for idx in chosen_idx:
            asin = exclusive[int(idx)]
            rows.append({
                "asin": asin,
                "category": cat,
                "sample_group": "stratified_exclusive",
                "categories": cat,
            })
            seen.add(asin)

    if include_overlaps:
        overlap_asins = sorted(asin for asin, cats in membership.items() if len(cats) > 1)
        for asin in overlap_asins:
            if asin not in seen:
                rows.append({
                    "asin": asin,
                    "category": "+".join(membership[asin]),
                    "sample_group": "category_overlap",
                    "categories": "+".join(membership[asin]),
                })
                seen.add(asin)

    if extra_case_asins:
        for asin, cat in sorted(extra_case_asins.items()):
            if asin not in seen:
                cats = "+".join(membership.get(asin, [cat]))
                rows.append({
                    "asin": asin,
                    "category": membership[asin][0] if asin in membership and len(membership[asin]) == 1 else cats,
                    "sample_group": "error_case_extra",
                    "categories": cats,
                })
                seen.add(asin)

    return pd.DataFrame(rows)


def extract_requested_attributes(text):
    """Return sorted list of attribute groups mentioned in a FashionIQ modification caption."""
    text = "" if text is None else str(text)
    return [name for name, pattern in ATTRIBUTE_PATTERNS.items() if pattern.search(text)]


def extract_explicit_colors(text):
    text = "" if text is None else str(text).lower()
    found = []
    for color in EXPLICIT_COLORS:
        if re.search(rf"\b{color}\b", text):
            found.append("gray" if color == "grey" else color)
    return sorted(set(found))


def rank_bucket(rank):
    rank = int(rank)
    if rank <= 10:
        return "1-10 (Hit@10)"
    if rank <= 50:
        return "11-50"
    if rank <= 200:
        return "51-200"
    if rank <= 1000:
        return "201-1000"
    return ">1000"


def summarize_errors_by_category(df_img, df_cap=None):
    """Compute miss@10, miss@50, and rank statistics overall and per category."""
    rows = []
    merged = None
    if df_cap is not None:
        merged = df_img[["triplet_id", "category", "hit@10", "hit@50", "target_rank"]].merge(
            df_cap[["triplet_id", "hit@10", "hit@50", "target_rank"]],
            on="triplet_id",
            suffixes=("_img", "_cap"),
        )
    groups = [(cat, df_img[df_img["category"] == cat]) for cat in CATEGORIES] + [("overall", df_img)]
    for name, sub in groups:
        miss10 = sub[sub["hit@10"] == 0]
        miss50 = sub[sub["hit@50"] == 0]
        rec = {
            "category": name,
            "queries": int(len(sub)),
            "hit_at_10": int((sub["hit@10"] == 1).sum()),
            "miss_at_10": int(len(miss10)),
            "miss_at_10_pct": 100.0 * len(miss10) / len(sub),
            "miss_at_50": int(len(miss50)),
            "miss_at_50_pct": 100.0 * len(miss50) / len(sub),
            "hit_at_1_pct": 100.0 * float((sub["target_rank"] == 1).mean()),
            "median_rank_all": float(sub["target_rank"].median()),
            "median_rank_miss10": float(miss10["target_rank"].median()) if len(miss10) else float("nan"),
        }
        if merged is not None:
            msub = merged if name == "overall" else merged[merged["category"] == name]
            img_m = msub["hit@10_img"] == 0
            cap_m = msub["hit@10_cap"] == 0
            rec["cap_miss_at_10"] = int(cap_m.sum())
            rec["cap_miss_at_10_pct"] = 100.0 * float(cap_m.mean())
            rec["both_miss_at_10"] = int((img_m & cap_m).sum())
            rec["fixed_by_gallery_caption"] = int((img_m & (~cap_m)).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_errors_by_attribute(df_img):
    """Measure miss@10, miss@50, and median rank across modification caption attribute types."""
    attrs_per_row = [extract_requested_attributes(t) for t in df_img["text"]]
    rows = []
    for attr in ATTRIBUTE_PATTERNS:
        mask = np.array([attr in a for a in attrs_per_row], dtype=bool)
        sub = df_img[mask]
        if len(sub) == 0:
            continue
        miss10 = sub[sub["hit@10"] == 0]
        rec = {
            "attribute_group": attr,
            "queries": int(len(sub)),
            "query_share_pct": 100.0 * len(sub) / len(df_img),
            "miss_at_10": int(len(miss10)),
            "miss_at_10_pct": 100.0 * len(miss10) / len(sub),
            "miss_at_50_pct": 100.0 * float((sub["hit@50"] == 0).mean()),
            "median_rank_all": float(sub["target_rank"].median()),
            "median_rank_miss10": float(miss10["target_rank"].median()) if len(miss10) else float("nan"),
        }
        for cat in CATEGORIES:
            csub = sub[sub["category"] == cat]
            rec[f"{cat}_miss10_pct"] = 100.0 * float((csub["hit@10"] == 0).mean()) if len(csub) else float("nan")
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values("miss_at_10_pct", ascending=False).reset_index(drop=True)
    return out


def classify_misses_proxy(df_img, gallery_captions, visual_bank=None):
    """Rule-based diagnostic breakdown over all miss@10 queries (transparent proxy).

    Tags each miss@10 query with measurable signals (not mutually exclusive, plus a
    priority primary bucket) so the thesis reports both full-dataset statistics and
    visually audited human cases without conflating the two.
    """
    misses = df_img[df_img["hit@10"] == 0].copy().reset_index(drop=True)
    top1_list = [json.loads(s)[0] for s in misses["top50"]]
    misses["top1"] = top1_list

    flags = {
        "subcategory_mismatch_signal": [],
        "color_mismatch_signal": [],
        "attribute_edit_signal": [],
        "visually_similar_ref_signal": [],
        "visually_similar_target_signal": [],
        "sim_ref_top1": [],
        "sim_tgt_top1": [],
        "sim_ref_tgt": [],
        "primary_proxy_bucket": [],
    }

    for row in misses.itertuples(index=False):
        cat = row.category
        txt = str(row.text).lower()
        t1_cap = str(gallery_captions.get(cat, {}).get(row.top1, "")).lower()
        tgt_cap = str(gallery_captions.get(cat, {}).get(row.target, "")).lower()

        # 1) Sub-category / garment type mismatch signal
        sub_mismatch = False
        for req_kw, pos_terms, neg_terms in SUBCATEGORY_CONTRASTS:
            if req_kw in txt:
                if any(t in neg_terms for t in neg_terms if t in t1_cap) and not any(t in t1_cap for t in pos_terms):
                    sub_mismatch = True
                    break
                if req_kw == "night-gown" and any(t in t1_cap for t in ("evening", "gown", "sequin", "formal")):
                    sub_mismatch = True
                    break

        # 2) Explicit color contradiction signal
        req_colors = extract_explicit_colors(txt)
        t1_colors = extract_explicit_colors(t1_cap)
        tgt_colors = extract_explicit_colors(tgt_cap)
        color_mismatch = bool(
            len(req_colors) == 1
            and req_colors[0] in tgt_colors
            and req_colors[0] not in t1_colors
            and len(t1_colors) > 0
        )

        # 3) Explicit attribute edit requested in text
        req_attrs = extract_requested_attributes(txt)
        attr_signal = color_mismatch or bool(
            set(req_attrs) & {"color", "sleeve", "pattern_graphic", "length", "neckline_collar", "fabric_material"}
        )

        # 4) Visual similarity signal (if embeddings are available)
        s_rt1 = s_tt1 = s_rt = float("nan")
        vis_ref = vis_tgt = False
        if visual_bank is not None:
            s_rt1 = visual_bank.cosine(row.candidate, row.top1)
            s_tt1 = visual_bank.cosine(row.target, row.top1)
            s_rt = visual_bank.cosine(row.candidate, row.target)
            if np.isfinite(s_rt1) and np.isfinite(s_rt) and s_rt1 >= 0.85 and (s_rt1 - s_rt) >= 0.08:
                vis_ref = True
            if np.isfinite(s_tt1) and s_tt1 >= 0.85:
                vis_tgt = True

        # Priority primary proxy bucket (mutually exclusive summary for table)
        if sub_mismatch:
            bucket = "wrong_subcategory_proxy"
        elif vis_ref:
            bucket = "visually_similar_ref_inertia_proxy"
        elif vis_tgt:
            bucket = "visually_similar_plausible_alt_proxy"
        elif attr_signal:
            bucket = "wrong_attribute_proxy"
        else:
            bucket = "ambiguous_or_other_proxy"

        flags["subcategory_mismatch_signal"].append(int(sub_mismatch))
        flags["color_mismatch_signal"].append(int(color_mismatch))
        flags["attribute_edit_signal"].append(int(attr_signal))
        flags["visually_similar_ref_signal"].append(int(vis_ref))
        flags["visually_similar_target_signal"].append(int(vis_tgt))
        flags["sim_ref_top1"].append(s_rt1)
        flags["sim_tgt_top1"].append(s_tt1)
        flags["sim_ref_tgt"].append(s_rt)
        flags["primary_proxy_bucket"].append(bucket)

    for k, v in flags.items():
        misses[k] = v
    return misses


class EmbeddingLookup:
    """Fast L2-normalized embedding lookup by ASIN."""

    def __init__(self, keys, vectors):
        keys = [str(k) for k in keys]
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 3:
            vectors = vectors.mean(axis=1)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.maximum(norms, 1e-12)
        self.index = {k: i for i, k in enumerate(keys)}
        self.keys = keys

    @classmethod
    def from_npz(cls, path, key_field="asins", vec_field="embeddings"):
        data = np.load(path, allow_pickle=True)
        if key_field not in data and "ids" in data:
            key_field = "ids"
        return cls(data[key_field].tolist(), data[vec_field])

    def cosine(self, a, b):
        ia, ib = self.index.get(str(a)), self.index.get(str(b))
        if ia is None or ib is None:
            return float("nan")
        return float(np.dot(self.vectors[ia], self.vectors[ib]))


def cosine_knn_evaluation(vectors, labels, ks=(1, 5, 15), class_order=CATEGORIES):
    """Exact leave-one-out cosine k-NN category classification and confusion matrices."""
    vecs = np.asarray(vectors, dtype=np.float32)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    labels = np.asarray(labels)
    class_to_idx = {c: i for i, c in enumerate(class_order)}
    y = np.array([class_to_idx[c] for c in labels], dtype=np.int64)
    n = len(y)

    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -np.inf)

    max_k = max(ks)
    # Partial top-k indices, then sort descending for deterministic tie breaking.
    top_idx = np.argpartition(-sim, kth=max_k - 1, axis=1)[:, :max_k]
    row_arange = np.arange(n)[:, None]
    top_sims = sim[row_arange, top_idx]
    order = np.argsort(-top_sims, axis=1)
    sorted_neighbors = top_idx[row_arange, order]
    neighbor_labels = y[sorted_neighbors]

    results = {}
    for k in ks:
        preds = np.empty(n, dtype=np.int64)
        for i in range(n):
            counts = np.bincount(neighbor_labels[i, :k], minlength=len(class_order))
            preds[i] = int(np.argmax(counts))
        cm = np.zeros((len(class_order), len(class_order)), dtype=np.int64)
        for true_i, pred_i in zip(y, preds):
            cm[true_i, pred_i] += 1
        per_class_acc = {
            c: float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else float("nan")
            for i, c in enumerate(class_order)
        }
        results[int(k)] = {
            "accuracy": float((preds == y).mean()),
            "per_class_accuracy": per_class_acc,
            "confusion_matrix": cm.tolist(),
        }
    return results


def cosine_cluster_statistics(vectors, labels, class_order=CATEGORIES):
    """Pure-NumPy cosine Silhouette score, intra/inter similarity, and centroid similarities."""
    vecs = np.asarray(vectors, dtype=np.float32)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    labels = np.asarray(labels)
    sim = vecs @ vecs.T
    dist = np.clip(1.0 - sim, 0.0, 2.0)

    n = len(labels)
    sil = np.zeros(n, dtype=np.float64)
    masks = {c: (labels == c) for c in class_order}

    for i in range(n):
        ci = labels[i]
        same_mask = masks[ci].copy()
        same_mask[i] = False
        a_i = float(dist[i, same_mask].mean()) if same_mask.any() else 0.0
        b_i = min(float(dist[i, masks[c]].mean()) for c in class_order if c != ci and masks[c].any())
        denom = max(a_i, b_i)
        sil[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    # Centroids & pairwise centroid cosine similarity
    centroids = {}
    for c in class_order:
        mu = vecs[masks[c]].mean(axis=0)
        centroids[c] = mu / max(float(np.linalg.norm(mu)), 1e-12)
    centroid_sim = {
        a: {b: float(np.dot(centroids[a], centroids[b])) for b in class_order}
        for a in class_order
    }

    # Intra-category vs inter-category mean cosine similarity
    intra_vals, inter_vals = [], []
    per_cat_intra = {}
    for c in class_order:
        idx = np.where(masks[c])[0]
        sub_sim = sim[np.ix_(idx, idx)]
        off_diag = sub_sim[~np.eye(len(idx), dtype=bool)]
        per_cat_intra[c] = float(off_diag.mean())
        intra_vals.append(float(off_diag.mean()))
    for i, a in enumerate(class_order):
        for b in class_order[i + 1:]:
            inter_vals.append(float(sim[np.ix_(np.where(masks[a])[0], np.where(masks[b])[0])].mean()))

    return {
        "silhouette_overall": float(sil.mean()),
        "silhouette_by_category": {c: float(sil[masks[c]].mean()) for c in class_order},
        "centroid_cosine_similarity": centroid_sim,
        "intra_category_cosine_mean": float(np.mean(intra_vals)),
        "intra_category_cosine_by_category": per_cat_intra,
        "inter_category_cosine_mean": float(np.mean(inter_vals)),
        "separation_margin": float(np.mean(intra_vals) - np.mean(inter_vals)),
    }


def classify_overlap_items(exclusive_vectors, exclusive_labels, overlap_vectors, k=15, class_order=CATEGORIES):
    """Find where shirt∩toptee overlap items land among exclusive category embeddings."""
    if len(overlap_vectors) == 0:
        return {"count": 0, "knn_counts": {c: 0 for c in class_order}, "nearest_centroid_counts": {c: 0 for c in class_order}}
    ex = np.asarray(exclusive_vectors, dtype=np.float32)
    ex = ex / np.maximum(np.linalg.norm(ex, axis=1, keepdims=True), 1e-12)
    ov = np.asarray(overlap_vectors, dtype=np.float32)
    ov = ov / np.maximum(np.linalg.norm(ov, axis=1, keepdims=True), 1e-12)
    ex_labels = np.asarray(exclusive_labels)
    class_to_idx = {c: i for i, c in enumerate(class_order)}
    y_ex = np.array([class_to_idx[c] for c in ex_labels], dtype=np.int64)

    sim = ov @ ex.T
    top_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    knn_counts = {c: 0 for c in class_order}
    for i in range(len(ov)):
        votes = np.bincount(y_ex[top_idx[i]], minlength=len(class_order))
        knn_counts[class_order[int(np.argmax(votes))]] += 1

    centroids = np.stack([
        ex[ex_labels == c].mean(axis=0) / max(float(np.linalg.norm(ex[ex_labels == c].mean(axis=0))), 1e-12)
        for c in class_order
    ])
    c_preds = np.argmax(ov @ centroids.T, axis=1)
    centroid_counts = {c: int((c_preds == i).sum()) for i, c in enumerate(class_order)}
    return {
        "count": int(len(ov)),
        "knn_k": int(k),
        "knn_counts": knn_counts,
        "nearest_centroid_counts": centroid_counts,
    }
