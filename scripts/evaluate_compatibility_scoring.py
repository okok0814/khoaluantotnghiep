"""Fit compatibility scorers on calibration pairs and evaluate them on the locked held-out set.

CPU only. Inputs: the locked pairs (logs/week50_compatibility_evaluation), the
fine-tuned UniFashion embeddings written by scripts/extract_compatibility_embeddings.py,
and the teammate's frozen-FashionCLIP baseline predictions on the same pairs.
Writes metrics, per-pair predictions, qualitative examples, figures and the
Vietnamese weekly report into --output.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import numpy as np
import pandas as pd

from src.compatibility_model import (METHODS, PAIR_FEATURES, PRIMARY_METHOD, CompatibilityModel, ItemBank,
                                     bootstrap_auc_interval, classification_metrics, load_locked_pairs,
                                     mcnemar_exact, pair_similarities, sha256_file, terminal_log)

BASELINE = "fashionclip_logistic_baseline"
LABEL_VI = {
    "multimodal_logistic": "Đa phương thức (ảnh + mô tả) + logistic — phương pháp chính",
    "image_cosine": "Cosine ảnh (zero-shot, ngưỡng từ calibration)",
    "text_cosine": "Cosine mô tả (zero-shot, ngưỡng từ calibration)",
    "image_pair_logistic": "Logistic trên [abs(a−b), a⊙b] ảnh UniFashion",
    BASELINE: "FashionCLIP đóng băng + logistic (baseline của Hiển)",
}


def vn(x, digits=2):
    """Vietnamese number format used in earlier reports: 57,15."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{digits}f}".replace(".", ",")


def p_text(p):
    return "< 0,001" if p < 0.001 else vn(p, 3)


def evaluate(args):
    out = args.output
    (out / "models").mkdir(parents=True, exist_ok=True)
    pairs = load_locked_pairs(args.pairs_dir)
    cal, test = pairs["calibration"], pairs["held-out"]
    bank = ItemBank.from_npz(args.embeddings / "item_embeddings.npz")
    items = pd.read_csv(args.embeddings / "items.csv", dtype={"product_id": str}).set_index("key")
    extraction = json.loads((args.embeddings / "extraction_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(args.embeddings / "item_embeddings.npz") != extraction["embeddings_sha256"]:
        raise ValueError("item_embeddings.npz differs from its extraction manifest")
    print(f"Calibration {len(cal)} pairs {cal.label.value_counts().to_dict()} | "
          f"held-out {len(test)} pairs {test.label.value_counts().to_dict()} | items {len(bank.keys)}")

    # Teammate's baseline on exactly the same held-out pairs (recomputed from its saved predictions).
    base = pd.read_csv(args.baseline_results, dtype={"pair_id": str}).set_index("pair_id").loc[test.pair_id]
    if not (base.label.values == test.label.values).all():
        raise ValueError("Baseline labels differ from the locked held-out labels")

    rows, predictions, models = [], test[["pair_id", "gender", "id_a", "id_b", "hash_a", "hash_b", "label"]].copy(), {}
    sims = pair_similarities(bank, test.hash_a, test.hash_b)
    for j, name in enumerate(PAIR_FEATURES):
        predictions[name] = sims[:, j]
    for method in METHODS:
        model = CompatibilityModel(method).fit(bank, cal.hash_a, cal.hash_b, cal.label.values)
        model.save(out / "models" / f"{method}.json")
        models[method] = model
        cal_metrics = classification_metrics(cal.label, model.score(bank, cal.hash_a, cal.hash_b),
                                             model.predict(bank, cal.hash_a, cal.hash_b))
        score = model.score(bank, test.hash_a, test.hash_b)
        pred = (score >= model.threshold).astype(int)
        m = classification_metrics(test.label, score, pred)
        m["roc_auc_ci95_low"], m["roc_auc_ci95_high"] = bootstrap_auc_interval(test.label, score)
        m.update(method=method, threshold=model.threshold, calibration_accuracy=cal_metrics["accuracy"])
        rows.append(m)
        predictions[f"{method}_score"], predictions[f"{method}_pred"] = score, pred
    m = classification_metrics(test.label, base.score.values, base.prediction.values)
    m["roc_auc_ci95_low"], m["roc_auc_ci95_high"] = bootstrap_auc_interval(test.label, base.score.values)
    m.update(method=BASELINE, threshold=0.5, calibration_accuracy=float("nan"))
    rows.append(m)
    predictions[f"{BASELINE}_score"], predictions[f"{BASELINE}_pred"] = base.score.values, base.prediction.values

    metrics = pd.DataFrame(rows).set_index("method")
    correct = {k: predictions[f"{k}_pred"].values == predictions.label.values for k in list(METHODS) + [BASELINE]}
    paired = []
    for method in METHODS:
        only_m, only_b, p = mcnemar_exact(correct[method], correct[BASELINE])
        paired.append({"method": method, "versus": BASELINE, "only_method_correct": only_m,
                       "only_baseline_correct": only_b, "mcnemar_exact_p": p})
    paired = pd.DataFrame(paired)
    metrics.to_csv(out / "metrics.csv")
    paired.to_csv(out / "paired_tests.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False)

    # Qualitative examples for the primary scorer (held-out only).
    prim = predictions.assign(score=predictions[f"{PRIMARY_METHOD}_score"], pred=predictions[f"{PRIMARY_METHOD}_pred"])
    picks = [("good_pair_correct", prim[(prim.label == 1) & (prim.pred == 1)].nlargest(3, "score")),
             ("bad_pair_correct", prim[(prim.label == 0) & (prim.pred == 0)].nsmallest(3, "score")),
             ("false_positive", prim[(prim.label == 0) & (prim.pred == 1)].nlargest(2, "score")),
             ("false_negative", prim[(prim.label == 1) & (prim.pred == 0)].nsmallest(2, "score"))]
    qual = pd.concat([f.assign(case=c) for c, f in picks], ignore_index=True)
    qual["top_description"] = [items.loc[k, "description"] for k in qual.hash_a]
    qual["bottom_description"] = [items.loc[k, "description"] for k in qual.hash_b]
    qual["top_image"] = [items.loc[k, "image"] for k in qual.hash_a]
    qual["bottom_image"] = [items.loc[k, "image"] for k in qual.hash_b]
    qual = qual[["case", "pair_id", "gender", "label", "score", "pred", "top_image", "top_description",
                 "bottom_image", "bottom_description", "hash_a", "hash_b"]]
    qual.to_csv(out / "qualitative_examples.csv", index=False)

    # Extension use: rank held-out bottoms of the same gender for three held-out tops.
    rec_rows = []
    test_items = items.loc[sorted(set(test.hash_a) | set(test.hash_b))]
    for gender in ("WOMEN", "MEN"):
        tops = test_items[(test_items.role == "top") & (test_items.gender == gender)].index[:2 if gender == "WOMEN" else 1]
        bottoms = test_items[(test_items.role == "bottom") & (test_items.gender == gender)].index.tolist()
        for top in tops:
            for rank, (key, s) in enumerate(models[PRIMARY_METHOD].recommend(bank, top, bottoms, k=3), 1):
                rec_rows.append({"query_top": top, "query_description": items.loc[top, "description"],
                                 "rank": rank, "bottom": key, "bottom_description": items.loc[key, "description"],
                                 "score": s, "candidates": len(bottoms)})
    pd.DataFrame(rec_rows).to_csv(out / "recommendation_examples.csv", index=False)

    figures = make_figures(out, metrics, predictions, qual, items, args.crops_dir)
    summary = {
        "task": extraction["task"], "primary_method": PRIMARY_METHOD,
        "checkpoint_sha256": extraction["checkpoint_sha256"], "optimizer_steps": extraction.get("optimizer_steps"),
        "descriptions": extraction["descriptions"],
        "calibration_pairs": int(len(cal)), "held_out_pairs": int(len(test)),
        "metrics": json.loads(metrics.reset_index().to_json(orient="records")),
        "paired_tests": json.loads(paired.to_json(orient="records")),
        "inputs_sha256": {"embeddings": extraction["embeddings_sha256"],
                          "baseline_results": sha256_file(args.baseline_results, normalize_newlines=True),
                          **extraction["pair_files_sha256_lf"]},
        "code_sha256": {p.name: sha256_file(p) for p in (Path(__file__), ROOT / "src/compatibility_model.py")},
        "figures": figures,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(metrics[["accuracy", "accuracy_ci95_low", "accuracy_ci95_high", "precision", "recall", "f1",
                   "roc_auc", "calibration_accuracy"]].round(2).to_string())
    print(paired.round(4).to_string(index=False))
    write_report(out, args, summary, metrics, paired, qual, items, extraction, figures)
    print("EVALUATION COMPLETED")


def make_figures(out, metrics, predictions, qual, items, crops_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    names = [PRIMARY_METHOD, "image_cosine", "text_cosine", "image_pair_logistic", BASELINE]
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.1))
    for ax, name in zip(axes, names):
        m = metrics.loc[name]
        grid = np.array([[m.tn, m.fp], [m.fn, m.tp]])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(1, grid.max()))
        for (r, c), v in np.ndenumerate(grid):
            ax.text(c, r, int(v), ha="center", va="center", fontsize=12,
                    color="white" if v > grid.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["Label 0", "Label 1"])
        ax.set_title(f"{name}\nacc {m.accuracy:.1f}%", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    files.append("confusion_matrices.png")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3))
    for ax, name in zip(axes, [f"{PRIMARY_METHOD}_score", *PAIR_FEATURES[:3]]):
        for label, colour in ((0, "tab:red"), (1, "tab:green")):
            ax.hist(predictions.loc[predictions.label == label, name], bins=15, alpha=0.6, color=colour,
                    label=f"label {label}")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "score_distributions.png", dpi=160)
    plt.close(fig)
    files.append("score_distributions.png")

    if crops_dir is not None and Path(crops_dir).is_dir():
        from PIL import Image
        fig, axes = plt.subplots(2, len(qual), figsize=(1.9 * len(qual), 5.2))
        for col, row in enumerate(qual.itertuples()):
            for r, key in enumerate((row.hash_a, row.hash_b)):
                ax = axes[r, col]
                with Image.open(Path(crops_dir) / items.loc[key, "crop_file"]) as im:
                    ax.imshow(im.convert("RGB"))
                ax.axis("off")
            axes[0, col].set_title(f"{row.case}\nlabel {row.label} | {row.score:.2f}", fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "qualitative_pairs.png", dpi=150)
        plt.close(fig)
        files.append("qualitative_pairs.png")
    elif (out / "qualitative_pairs.png").is_file():
        # CPU re-run without crops: keep the Colab-drawn figure (same deterministic selection).
        files.append("qualitative_pairs.png")
    return files


def write_report(out, args, summary, metrics, paired, qual, items, extraction, figures):
    prim, base = metrics.loc[PRIMARY_METHOD], metrics.loc[BASELINE]
    pt = paired.set_index("method").loc[PRIMARY_METHOD]
    coef = json.loads((out / "models" / f"{PRIMARY_METHOD}.json").read_text(encoding="utf-8"))["model"]["coef"]
    n_attr = items.n_attributes.value_counts().sort_index().to_dict()
    blob = "https://github.com/okok0814/khoaluantotnghiep/blob/main/"
    rel = out.resolve().relative_to(ROOT.resolve()).as_posix() if out.resolve().is_relative_to(ROOT.resolve()) else str(out)

    table = ["| Phương pháp | Acc. held-out (%) | KTC 95% (Wilson) | Precision (%) | Recall (%) | F1 (%) | ROC-AUC | Acc. calibration (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in [PRIMARY_METHOD, "image_cosine", "text_cosine", "image_pair_logistic", BASELINE]:
        m = metrics.loc[name]
        table.append(f"| {LABEL_VI[name]} | {vn(m.accuracy)} | [{vn(m.accuracy_ci95_low, 1)}; {vn(m.accuracy_ci95_high, 1)}] | "
                     f"{vn(m.precision)} | {vn(m.recall)} | {vn(m.f1)} | {vn(m.roc_auc, 3)} | {vn(m.calibration_accuracy)} |")
    ptable = ["| Phương pháp | Chỉ phương pháp đúng | Chỉ baseline đúng | p (McNemar chính xác) |", "|---|---:|---:|---:|"]
    for r in paired.itertuples():
        ptable.append(f"| {LABEL_VI[r.method]} | {r.only_method_correct} | {r.only_baseline_correct} | {p_text(r.mcnemar_exact_p)} |")

    chance = ("khác mức ngẫu nhiên 50% có ý nghĩa thống kê (p {} theo kiểm định nhị thức chính xác)"
              if prim.p_value_vs_chance < 0.05 else
              "chưa khác mức ngẫu nhiên 50% có ý nghĩa thống kê (p = {} theo kiểm định nhị thức chính xác)")
    chance = chance.format(p_text(prim.p_value_vs_chance) if prim.p_value_vs_chance >= 0.001 else "< 0,001")
    diff = prim.accuracy - base.accuracy
    versus = ("cao hơn" if diff > 0 else "thấp hơn" if diff < 0 else "bằng")
    signif = ("chênh lệch có ý nghĩa thống kê" if pt.mcnemar_exact_p < 0.05
              else "chênh lệch chưa có ý nghĩa thống kê với cỡ mẫu 100 cặp")
    auc_note = ("Khoảng tin cậy bootstrap của ROC-AUC không chứa 0,5"
                if prim.roc_auc_ci95_low > 0.5 or prim.roc_auc_ci95_high < 0.5
                else "Khoảng tin cậy bootstrap của ROC-AUC vẫn chứa 0,5")
    ip = metrics.loc["image_pair_logistic"]
    gap = ip.calibration_accuracy - ip.accuracy
    overfit = (f" Logistic trên 512 đặc trưng [abs(a−b), a⊙b] đạt {vn(ip.calibration_accuracy)}% trên calibration nhưng {vn(ip.accuracy)}% trên held-out "
               f"(chênh {vn(gap)} điểm), cho thấy hiện tượng học thuộc khi số đặc trưng lớn hơn nhiều số cặp huấn luyện; đây là lý do phương pháp chính chỉ dùng 4 đặc trưng tương đồng."
               if gap > 20 else "")
    qual_lines = []
    for r in qual.itertuples():
        qual_lines.append(f"| {r.case} | {r.label} | {vn(r.score, 3)} | {r.top_description} | {r.bottom_description} |")
    fig_lines = [f"![{f}]({f})" for f in figures]

    text = f"""# Báo cáo tuần 18 (tuần lịch 50) — Chấm điểm tương thích phối đồ bằng embedding UniFashion đã fine-tune

**Nhiệm vụ (Diệu):** Cài đặt phương pháp chấm điểm tương thích lấy cảm hứng từ Chang et al. 2025 dùng embedding đã fine-tune.
**Sản phẩm bàn giao:** `compatibility_model.py` + độ chính xác đánh giá + ví dụ định tính cặp phối đồ tốt/xấu.
**Ngày tổng hợp:** {args.report_date}. **Trạng thái:** hoàn tất trích xuất embedding trên GPU và đánh giá trên tập held-out đã khóa.

## 1. Mục tiêu và phạm vi

Mở rộng hệ thống tìm kiếm bằng một bộ chấm điểm cho biết một áo và một quần/váy có phối được với nhau hay không, tái sử dụng embedding của mô hình chính của khóa luận: checkpoint UniFashion gốc fine-tune trên FashionIQ, step {summary['optimizer_steps']} (SHA-256 `{summary['checkpoint_sha256']}`). Không huấn luyện lại UniFashion. Dữ liệu đánh giá là tập do Hiển xây dựng và khóa trong tuần này ({summary['calibration_pairs']} cặp calibration, {summary['held_out_pairs']} cặp held-out cân bằng nhãn 0/1, cắt từ ảnh DeepFashion-MultiModal); script kiểm tra SHA-256 của hai file cặp so với `evaluation_manifest.json` và kiểm tra hai tập không trùng sản phẩm hay ảnh cắt trước khi chạy.

## 2. Phương pháp (lấy cảm hứng từ Chang et al. 2025)

Ý tưởng tham khảo: mỗi món đồ được biểu diễn bằng cả bằng chứng hình ảnh và văn bản, quyết định tương thích dựa trên cả hai phương thức. Điểm khác so với bài báo: **không gọi mô hình đa phương thức lớn (LMM)**; mô tả văn bản được sinh xác định từ nhãn thuộc tính DeepFashion-MultiModal theo đúng vai trò của món đồ, và cả ảnh lẫn mô tả được mã hóa bằng UniFashion đã fine-tune.

1. **Mô tả món đồ:** áo dùng nhãn thân trên (độ dài tay, chất liệu, họa tiết, cổ áo); quần/váy dùng nhãn thân dưới (độ dài, chất liệu, họa tiết); luôn có giới tính + danh mục. Nhãn NA bị bỏ qua. Số thuộc tính có trong mô tả: {n_attr} (số thuộc tính: số món đồ). Nguồn mô tả: {extraction['descriptions']}.
2. **Embedding:** ảnh cắt → `extract_target_features` (32 token Q-Former đã chiếu, 256 chiều); mô tả → `extract_caption_features` (256 chiều), cùng không gian chiếu với ảnh.
3. **Đặc trưng cặp (top a, bottom b):** `s_image` (cosine ảnh trung bình token), `s_text` (cosine mô tả), `s_image_text` = max<sub>k</sub>⟨text<sub>a</sub>, token<sub>b,k</sub>⟩ và `s_text_image` theo chiều ngược lại (cùng quy tắc max-token như khi UniFashion xếp hạng).
4. **Bộ chấm điểm chính `multimodal_logistic`:** logistic L2 (C = 1, chuẩn hóa đặc trưng) chỉ học từ {summary['calibration_pairs']} cặp calibration, ngưỡng cố định 0,5 đã định trước, không chỉnh theo held-out. Hệ số học được trên đặc trưng chuẩn hóa: {', '.join(f'{n} = {vn(c, 3)}' for n, c in zip(PAIR_FEATURES, coef))}.
5. **Ablation:** cosine ảnh, cosine mô tả (ngưỡng chọn trên calibration), và logistic trên [abs(a−b), a⊙b] ảnh UniFashion (cùng dạng đặc trưng với baseline FashionCLIP của Hiển để so sánh trực tiếp phần embedding).

## 3. Kết quả trên tập held-out ({summary['held_out_pairs']} cặp)

{chr(10).join(table)}

KTC 95% là khoảng tin cậy Wilson của accuracy. ROC-AUC không phụ thuộc ngưỡng. Baseline được tính lại từ file dự đoán của Hiển trên đúng 100 cặp này.

**So sánh ghép cặp với baseline FashionCLIP (cùng 100 cặp):**

{chr(10).join(ptable)}

{chr(10).join(fig_lines)}

## 4. Phân tích

Phương pháp chính đạt accuracy **{vn(prim.accuracy)}%** (KTC 95% [{vn(prim.accuracy_ci95_low, 1)}; {vn(prim.accuracy_ci95_high, 1)}]%), F1 {vn(prim.f1)}%, ROC-AUC {vn(prim.roc_auc, 3)} (bootstrap 95% [{vn(prim.roc_auc_ci95_low, 3)}; {vn(prim.roc_auc_ci95_high, 3)}]). Kết quả này {chance}. So với baseline FashionCLIP + logistic ({vn(base.accuracy)}%), phương pháp chính {versus} {vn(abs(diff))} điểm phần trăm; {signif} (McNemar chính xác p = {p_text(pt.mcnemar_exact_p)}). {auc_note}.{overfit}

Với chỉ {summary['calibration_pairs']} cặp để học và {summary['held_out_pairs']} cặp để đo, khoảng tin cậy rộng khoảng ±10 điểm phần trăm; vì vậy chỉ kết luận ở mức "có/không có bằng chứng" chứ không xếp hạng chắc chắn các phương pháp có accuracy gần nhau. Nhãn phối đồ do một người đánh giá gán chủ quan.

## 5. Ví dụ định tính (phương pháp chính, held-out)

| Trường hợp | Nhãn | Điểm | Mô tả áo | Mô tả quần/váy |
|---|---:|---:|---|---|
{chr(10).join(qual_lines)}

Danh sách đầy đủ kèm tên ảnh gốc: [qualitative_examples.csv](qualitative_examples.csv). Ví dụ dùng bộ chấm điểm để gợi ý top-3 quần/váy cho một áo: [recommendation_examples.csv](recommendation_examples.csv).

## 6. Giới hạn

- Đây là phương pháp **lấy cảm hứng** từ Chang et al. 2025, không tái lập bài báo: không dùng LMM, không dùng Polyvore/bộ dữ liệu của bài báo; mô tả là template từ nhãn thuộc tính.
- UniFashion được fine-tune cho truy xuất ảnh có điều kiện (FashionIQ), không được huấn luyện cho tương thích phối đồ; chưa xác minh ảnh DeepFashion có từng xuất hiện trong dữ liệu pretraining của UniFashion hay không (`cir_source_verified = false` trong manifest của tập held-out).
- Ảnh cắt từ ảnh người mặc, nên áo và quần trong cùng một ảnh gốc không bao giờ ghép thành cặp; cặp gồm hai sản phẩm khác nhau.

## 7. Tệp minh chứng và cách chạy lại

- Mã nguồn: [src/compatibility_model.py]({blob}src/compatibility_model.py), [scripts/extract_compatibility_embeddings.py]({blob}scripts/extract_compatibility_embeddings.py) (GPU), [scripts/evaluate_compatibility_scoring.py]({blob}scripts/evaluate_compatibility_scoring.py) (CPU), [tests/test_compatibility_model.py]({blob}tests/test_compatibility_model.py).
- Notebook Colab: [notebooks/50_6_Compatibility_Scoring_FineTuned_UniFashion.ipynb]({blob}notebooks/50_6_Compatibility_Scoring_FineTuned_UniFashion.ipynb).
- Số liệu: [metrics.csv](metrics.csv), [metrics.json](metrics.json), [paired_tests.csv](paired_tests.csv), [predictions.csv](predictions.csv), [models/](models/), [embeddings/extraction_manifest.json](embeddings/extraction_manifest.json), log chạy trong [terminal_logs/](terminal_logs/).
- Tập cặp đã khóa và baseline: [../week50_compatibility_evaluation/](../week50_compatibility_evaluation/).

Chạy lại phần đánh giá trên CPU từ embedding đã lưu (không cần GPU/checkpoint):

```powershell
.venv/Scripts/python.exe -B -m pytest tests/test_compatibility_model.py -q
.venv/Scripts/python.exe -B scripts/evaluate_compatibility_scoring.py --report-date {args.report_date}
```

Trích xuất lại embedding cần Colab GPU, checkpoint step90000 và thư mục ảnh cắt; xem notebook ở trên.

## 8. Đoạn tóm tắt dùng cho báo cáo tuần

Trong tuần này, đã cài đặt `compatibility_model.py`, bộ chấm điểm tương thích áo – quần/váy lấy cảm hứng từ Chang et al. 2025: mỗi món đồ được biểu diễn bằng ảnh cắt và mô tả sinh từ nhãn thuộc tính DeepFashion-MultiModal, cả hai mã hóa bằng checkpoint UniFashion đã fine-tune trên FashionIQ (step {summary['optimizer_steps']}); bốn độ tương đồng trong và giữa hai phương thức được đưa vào một mô hình logistic chỉ học từ {summary['calibration_pairs']} cặp calibration. Trên {summary['held_out_pairs']} cặp held-out cân bằng do Hiển xây dựng, phương pháp đạt accuracy {vn(prim.accuracy)}% (KTC 95% [{vn(prim.accuracy_ci95_low, 1)}; {vn(prim.accuracy_ci95_high, 1)}]%), F1 {vn(prim.f1)}% và ROC-AUC {vn(prim.roc_auc, 3)}, so với {vn(base.accuracy)}% của baseline FashionCLIP + logistic (McNemar p = {p_text(pt.mcnemar_exact_p)}). Kết quả {chance}. Toàn bộ số liệu được tạo bởi `scripts/evaluate_compatibility_scoring.py` từ embedding đã lưu và có thể chạy lại trên CPU.
"""
    (out / "weekly_report.md").write_text(text, encoding="utf-8")
    print("Wrote", rel + "/weekly_report.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs-dir", type=Path, default=ROOT / "logs/week50_compatibility_evaluation")
    p.add_argument("--embeddings", type=Path, default=ROOT / "logs/week50_compatibility_scoring/embeddings")
    p.add_argument("--baseline-results", type=Path,
                   default=ROOT / "logs/week50_compatibility_evaluation/compatibility_results.csv")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week50_compatibility_scoring")
    p.add_argument("--crops-dir", type=Path, default=None, help="Optional: draw qualitative crop pairs")
    p.add_argument("--report-date", default="16/12/2026")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with terminal_log(args.output / "terminal_logs", "ex2-evaluate-compatibility"):
        evaluate(args)


if __name__ == "__main__":
    main()
